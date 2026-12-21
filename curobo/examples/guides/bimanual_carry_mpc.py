# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real-time bimanual rigid-carry MPC with dynamic obstacle avoidance.

Demonstrates closed-loop Model Predictive Control (MPC) using
:meth:`curobo.model_predictive_control.BimanualCarryCfg.create_mpc_cfg` with
``use_cuda_graph=True`` and live obstacle updates via
``mpc.scene_collision_checker.update_obstacle_pose()``.

Example usage::

    # Headless Dual UR10e benchmark with a moving obstacle (no external assets)
    python -m curobo.examples.guides.bimanual_carry_mpc

    # Headless with geometry-only attached box and upright policy
    python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --policy upright

    # Interactive Viser viewer with draggable goal & moving obstacle gizmos
    python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --visualize
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import yaml

from curobo.examples.guides.bimanual_carry import (
    ATTACHED_LINK_NAME,
    DEFAULT_UR_ROBOT,
    DEFAULT_UR_START_JOINTS,
    DEFAULT_UR_TOOL_FRAMES,
    _box_inertia_in_ref,
    _build_box_between_tcps,
    _quat_wxyz_from_matrix,
    _rotation_matrix_from_quat_wxyz,
    load_robot_config_dict,
    reserve_attachment_link,
)
from curobo.model_predictive_control import BimanualCarryCfg, ModelPredictiveControl
from curobo.scene import Cuboid, Scene
from curobo.servo import JointTargetServo
from curobo.types import JointState, Pose, ToolRelativeTransformTarget
from curobo.viewer import ViserVisualizer

DEFAULT_UR_BOX_DIMS = (0.08, 0.20, 0.06)
DEFAULT_UR_BOX_CENTER_OFFSET = (0.0, 0.0, 0.02)


def _make_state(
    position: torch.Tensor,
    joint_names: list[str],
    velocity: Optional[torch.Tensor] = None,
    acceleration: Optional[torch.Tensor] = None,
) -> JointState:
    """Create a named JointState with explicit zero derivatives when omitted."""
    state = JointState.from_position(position, joint_names=joint_names)
    state.velocity = torch.zeros_like(position) if velocity is None else velocity
    state.acceleration = torch.zeros_like(position) if acceleration is None else acceleration
    return state


def _strip_virtual_box_for_viz(robot_cfg: dict[str, Any]) -> dict[str, Any]:
    """Remove the virtual attachment link so Viser loads the full original URDF."""
    viz_cfg = deepcopy(robot_cfg)
    kin = viz_cfg.get("robot_cfg", viz_cfg).get("kinematics")
    if isinstance(kin, dict):
        for key in (
            "extra_links",
            "extra_collision_spheres",
            "self_collision_buffer",
            "self_collision_ignore",
        ):
            mapping = kin.get(key)
            if isinstance(mapping, dict):
                mapping.pop(ATTACHED_LINK_NAME, None)
        col_links = kin.get("collision_link_names")
        if isinstance(col_links, list) and ATTACHED_LINK_NAME in col_links:
            col_links.remove(ATTACHED_LINK_NAME)
    return viz_cfg


def _step_state_from_result(
    result: Any,
    joint_names: list[str],
    current: JointState,
    servo: JointTargetServo,
) -> JointState:
    """Advance closed-loop state through JointTargetServo to respect physical limits."""
    seq = result.action_sequence
    if seq is None or seq.position.shape[1] == 0:
        return current
    pos = seq.position[:, -1, :].clone()
    vel = seq.velocity[:, -1, :].clone() if seq.velocity is not None else torch.zeros_like(pos)
    acc = (
        seq.acceleration[:, -1, :].clone()
        if seq.acceleration is not None
        else torch.zeros_like(pos)
    )
    target = _make_state(pos, joint_names, vel, acc)
    servo.set_target(target)
    return servo.step(current)


def run_bimanual_carry_mpc(
    *,
    robot: str = DEFAULT_UR_ROBOT,
    tool_frames: tuple[str, str] = DEFAULT_UR_TOOL_FRAMES,
    reference_frame: Optional[str] = None,
    start_joints: Optional[Mapping[str, float]] = None,
    lock_non_arm_joints: bool = False,
    extra_ignore_links: Sequence[str] = (),
    support_bounds: Optional[tuple[float, float, float, float]] = None,
    support_margin: float = 0.0,
    policy: str = "hold",
    attach_box: bool = False,
    payload_mass: float = 0.0,
    optimization_dt: float = 0.025,
    warm_iters: int = 50,
    cold_iters: int = 100,
    steps: int = 120,
    use_graph_seed: bool = False,
    initial_obs_pos: Optional[tuple[float, float, float]] = None,
    goal_offset: tuple[float, float, float] = (0.0, 0.0, -0.10),
    visualize: bool = False,
    port: int = 8080,
) -> None:
    """Run headless or interactive Viser bimanual carry MPC with a moving obstacle."""
    ref = reference_frame or tool_frames[0]
    fol = next(name for name in tool_frames if name != ref)
    is_default_ur = robot == DEFAULT_UR_ROBOT and set(tool_frames) == set(DEFAULT_UR_TOOL_FRAMES)

    robot_cfg = load_robot_config_dict(robot)
    kin_dict = robot_cfg["robot_cfg"]["kinematics"]
    cspace = kin_dict.get("cspace") or {}
    if start_joints and isinstance(cspace.get("joint_names"), list):
        default_pos = list(cspace.get("default_joint_position") or [0.0] * len(cspace["joint_names"]))
        for name, val in start_joints.items():
            if name in cspace["joint_names"]:
                default_pos[cspace["joint_names"].index(name)] = float(val)
        cspace["default_joint_position"] = default_pos
        if lock_non_arm_joints:
            locks = dict(kin_dict.get("lock_joints") or {})
            for name, val in zip(cspace["joint_names"], default_pos):
                if not (name.startswith("Joint") and name.endswith(("_L", "_R"))):
                    locks[name] = float(val)
            kin_dict["lock_joints"] = locks
    if attach_box:
        ignore = list(tool_frames) + list(extra_ignore_links)
        robot_cfg = reserve_attachment_link(robot_cfg, parent_link=ref, ignore_links=ignore)

    obstacle_dims = [0.08, 0.08, 0.08]
    obs_start = (
        list(initial_obs_pos)
        if initial_obs_pos is not None
        else ([0.75, 0.0, 0.78] if is_default_ur else [0.82, 0.0, 1.20])
    )
    scene = Scene(
        cuboid=[
            Cuboid(
                name="dynamic_obstacle",
                dims=obstacle_dims,
                pose=[*obs_start, 1.0, 0.0, 0.0, 0.0],
            )
        ]
    )

    carry_cfg = BimanualCarryCfg(
        tool_frames=tool_frames,
        reference_tool_frame=ref,
        orientation_policy=policy,  # type: ignore[arg-type]
        position_tolerance=0.005,
        orientation_tolerance=0.03,
        symmetric=True,
        support_bounds=support_bounds,
        support_margin=support_margin,
    )
    mpc_cfg = carry_cfg.create_mpc_cfg(
        robot=deepcopy(robot_cfg),
        scene_model=scene,
        collision_cache={"cuboid": 4},
        optimization_dt=optimization_dt,
        interpolation_steps=4,
        warm_start_optimization_num_iters=warm_iters,
        cold_start_optimization_num_iters=cold_iters,
        use_graph_seed=use_graph_seed,
        use_cuda_graph=True,
    )
    mpc = ModelPredictiveControl(mpc_cfg)

    try:
        q0 = mpc.default_joint_position.clone().unsqueeze(0)
        overrides = start_joints if start_joints is not None else (
            DEFAULT_UR_START_JOINTS if is_default_ur else None
        )
        if overrides:
            for name, val in overrides.items():
                if name in mpc.joint_names:
                    q0[0, mpc.joint_names.index(name)] = float(val)
        start = _make_state(q0, mpc.joint_names)
        start_tools = mpc.compute_kinematics(start).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, ref)

        ref_idx = start_tools.tool_frames.index(ref)
        fol_idx = start_tools.tool_frames.index(fol)
        ref_pos = start_tools.position[0, 0, ref_idx].cpu().numpy()
        ref_quat = start_tools.quaternion[0, 0, ref_idx].cpu().numpy()
        fol_pos = start_tools.position[0, 0, fol_idx].cpu().numpy()

        mpc.setup(start, tool_relative_transform_target=relation)
        if use_graph_seed:
            mpc.warmup_graph_seed(num_warmup_iterations=2)

        box_dims = ref_from_box_r = ref_from_box_t = None
        payload_ctx: Any = nullcontext()
        if attach_box:
            box_dims, _, box_spheres_cpu, ref_from_box_r, ref_from_box_t = _build_box_between_tcps(
                ref_pos,
                ref_quat,
                fol_pos,
                box_dims=DEFAULT_UR_BOX_DIMS if is_default_ur else None,
                center_offset=DEFAULT_UR_BOX_CENTER_OFFSET if is_default_ur else (0.0, 0.0, 0.0),
            )
            box_spheres = box_spheres_cpu.to(device=mpc.device_cfg.device, dtype=torch.float32)
            inertia_kwargs: dict[str, Any] = {}
            if payload_mass > 0.0:
                inertia_kwargs = {
                    "mass": payload_mass,
                    "com": torch.tensor(
                        ref_from_box_t.tolist(), device=mpc.device_cfg.device, dtype=torch.float32
                    ),
                    "inertia": _box_inertia_in_ref(
                        payload_mass, box_dims, ref_from_box_r, mpc.device_cfg.device
                    ),
                }
            payload_ctx = mpc.attached_payload(
                ATTACHED_LINK_NAME, start, box_spheres, **inertia_kwargs
            )

        with payload_ctx:
            ref_goal_pose = start_tools.get_link_pose(ref, make_contiguous=True).clone()
            ref_goal_pose.position[:, 0] += float(goal_offset[0])
            ref_goal_pose.position[:, 1] += float(goal_offset[1])
            ref_goal_pose.position[:, 2] += float(goal_offset[2])
            goal = relation.goal_from_reference_pose(ref_goal_pose)
            if use_graph_seed:
                mpc.update_goal_tool_poses_with_graph_seed(goal, current_state=start)
            else:
                mpc.update_goal_tool_poses(goal, run_ik=False)

            if not visualize:
                _run_headless_loop(mpc, start, relation, ref, obs_start, steps)
            else:
                _run_interactive_viser(
                    mpc=mpc,
                    robot_cfg=_strip_virtual_box_for_viz(robot_cfg),
                    start=start,
                    relation=relation,
                    ref=ref,
                    initial_ref_goal=ref_goal_pose,
                    initial_obs_pos=obs_start,
                    obstacle_dims=obstacle_dims,
                    box_dims=box_dims,
                    ref_from_box_r=ref_from_box_r,
                    ref_from_box_t=ref_from_box_t,
                    support_bounds=support_bounds,
                    support_margin=support_margin,
                    port=port,
                )
    finally:
        mpc.destroy()


def _run_headless_loop(
    mpc: ModelPredictiveControl,
    start: JointState,
    relation: ToolRelativeTransformTarget,
    ref: str,
    initial_obs_pos: Sequence[float],
    steps: int,
) -> None:
    """Run a timed headless MPC loop with a sweeping obstacle cuboid."""
    servo = JointTargetServo(
        joint_limits=mpc.kinematics.get_joint_limits(),
        servo_dt_s=mpc.config.optimization_dt,
    )
    current = start.clone()
    servo.reset(current)
    # Warm up one step before timing.
    res = mpc.optimize_action_sequence(current)
    current = _step_state_from_result(res, mpc.joint_names, current, servo)
    torch.cuda.synchronize()

    step_times_ms: list[float] = []
    max_exec_rel_pos_mm = 0.0
    max_exec_rel_rot_deg = 0.0
    decel_steps = 0

    for step in range(steps):
        phase = 2.0 * math.pi * (step / max(1, steps))
        obs_pos = [
            float(initial_obs_pos[0]) - 0.18 * math.sin(phase),
            float(initial_obs_pos[1]) + 0.12 * math.cos(phase),
            float(initial_obs_pos[2]),
        ]
        mpc.scene_collision_checker.update_obstacle_pose(
            "dynamic_obstacle",
            Pose.from_list([*obs_pos, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
        )
        t0 = time.perf_counter()
        result = mpc.optimize_action_sequence(current)
        torch.cuda.synchronize()
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)
        if result.deceleration_triggered:
            decel_steps += 1

        current = _step_state_from_result(result, mpc.joint_names, current, servo)
        exec_tools = mpc.compute_kinematics(current).tool_poses
        exec_rel = ToolRelativeTransformTarget.from_tool_pose(exec_tools, ref)
        exec_pos_mm = float(torch.linalg.norm(exec_rel.position - relation.position).item()) * 1000.0
        q_dot = float(torch.abs((exec_rel.quaternion * relation.quaternion).sum(dim=-1)).clamp(max=1.0).min().item())
        exec_rot_deg = math.degrees(2.0 * math.acos(q_dot))
        max_exec_rel_pos_mm = max(max_exec_rel_pos_mm, exec_pos_mm)
        max_exec_rel_rot_deg = max(max_exec_rel_rot_deg, exec_rot_deg)

        if (step + 1) % 30 == 0 or step == steps - 1:
            pos_err_mm = (
                float(result.pose_task_metrics.terminal_position_error.max().item()) * 1000.0
                if result.pose_task_metrics is not None
                and result.pose_task_metrics.terminal_position_error is not None
                else 0.0
            )
            print(
                f"  step {step + 1:3d}/{steps} | solve={step_times_ms[-1]:5.2f} ms | "
                f"term_pos_err={pos_err_mm:6.2f} mm | exec_rel_pos={exec_pos_mm:5.2f} mm | "
                f"peak_exec_rel={max_exec_rel_pos_mm:5.2f} mm | decel={decel_steps}"
            )

    med_ms = float(np.median(step_times_ms))
    print(
        f"[DONE] {steps} MPC steps | median={med_ms:.2f} ms ({1000.0 / max(med_ms, 1e-3):.1f} Hz) | "
        f"peak_exec_rel_pos={max_exec_rel_pos_mm:.3f} mm | peak_exec_rel_rot={max_exec_rel_rot_deg:.3f} deg | "
        f"decel_steps={decel_steps}"
    )


def _run_interactive_viser(
    *,
    mpc: ModelPredictiveControl,
    robot_cfg: dict[str, Any],
    start: JointState,
    relation: ToolRelativeTransformTarget,
    ref: str,
    initial_ref_goal: Pose,
    initial_obs_pos: Sequence[float],
    obstacle_dims: Sequence[float],
    box_dims: Optional[tuple[float, float, float]],
    ref_from_box_r: Optional[np.ndarray],
    ref_from_box_t: Optional[np.ndarray],
    support_bounds: Optional[tuple[float, float, float, float]],
    support_margin: float,
    port: int,
) -> None:
    """Launch an interactive Viser loop with draggable goal and obstacle gizmos."""
    viz = ViserVisualizer(
        content_path=robot_cfg,
        add_robot_to_scene=True,
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=False,
        visualize_robot_spheres=False,
    )
    server = viz._server

    goal_pos0 = initial_ref_goal.position[0].cpu().numpy()
    goal_quat0 = initial_ref_goal.quaternion[0].cpu().numpy()
    goal_ctrl = server.scene.add_transform_controls(
        "/carry_mpc/goal_ref",
        position=tuple(float(v) for v in goal_pos0),
        wxyz=tuple(float(v) for v in goal_quat0),
        scale=0.15,
    )
    obs_ctrl = server.scene.add_transform_controls(
        "/carry_mpc/dynamic_obstacle_ctrl",
        position=tuple(float(v) for v in initial_obs_pos),
        wxyz=(1.0, 0.0, 0.0, 0.0),
        scale=0.14,
        disable_rotations=True,
    )
    obs_mesh = server.scene.add_box(
        "/carry_mpc/dynamic_obstacle",
        dimensions=tuple(float(v) for v in obstacle_dims),
        color=(215, 70, 55),
        position=tuple(float(v) for v in initial_obs_pos),
    )

    box_mesh = None
    if box_dims is not None:
        box_mesh = server.scene.add_box(
            "/carry_mpc/payload_box",
            dimensions=box_dims,
            color=(120, 165, 210),
            position=(0.0, 0.0, -5.0),
        )

    com_sphere = None
    if support_bounds is not None:
        x0, x1, y0, y1 = (
            support_bounds[0] + support_margin,
            support_bounds[1] - support_margin,
            support_bounds[2] + support_margin,
            support_bounds[3] - support_margin,
        )
        rect = np.array(
            [
                [[x0, y0, 0.005], [x1, y0, 0.005]],
                [[x1, y0, 0.005], [x1, y1, 0.005]],
                [[x1, y1, 0.005], [x0, y1, 0.005]],
                [[x0, y1, 0.005], [x0, y0, 0.005]],
            ],
            dtype=np.float32,
        )
        server.scene.add_line_segments(
            "/carry_mpc/com_support", points=rect, colors=(80, 220, 140), line_width=2.5
        )
        com_sphere = server.scene.add_icosphere(
            "/carry_mpc/com_ground", radius=0.02, color=(80, 220, 140), position=(0.0, 0.0, 0.012)
        )

    with server.gui.add_folder("Bimanual Carry MPC"):
        running = server.gui.add_checkbox("Run MPC", initial_value=True)
        guard_toggle = server.gui.add_checkbox(
            "Safety Guard", initial_value=bool(mpc.config.enable_safety_guard)
        )
        reset_btn = server.gui.add_button("Reset Robot & Targets")
        status_md = server.gui.add_markdown("Initializing...")

    servo = JointTargetServo(
        joint_limits=mpc.kinematics.get_joint_limits(),
        servo_dt_s=mpc.config.optimization_dt,
    )
    current = start.clone()
    servo.reset(current)
    state = {"reset": False}
    last_obs_p: Optional[tuple[float, float, float]] = None
    last_goal_vec: Optional[tuple[float, ...]] = None
    viewer_joint_names = list(viz._viser_joint_names)
    viewer_index_map = [
        (viewer_joint_names.index(name), i)
        for i, name in enumerate(mpc.joint_names)
        if name in viewer_joint_names
    ]
    display_q = torch.zeros(
        (1, len(viewer_joint_names)), device=mpc.device_cfg.device, dtype=torch.float32
    )
    if mpc.kinematics.lock_jointstate is not None:
        lock_js = mpc.kinematics.lock_jointstate
        for i, name in enumerate(lock_js.joint_names):
            if name in viewer_joint_names:
                display_q[0, viewer_joint_names.index(name)] = float(
                    lock_js.position.reshape(-1)[i].item()
                )
    base_display_q = display_q.clone()

    @reset_btn.on_click
    def _on_reset(_: Any) -> None:
        state["reset"] = True

    print(f"Interactive bimanual carry MPC viewer: http://localhost:{port} (Ctrl+C to stop)")
    try:
        while True:
            if state["reset"]:
                state["reset"] = False
                current = start.clone()
                servo.reset(current)
                mpc.reset_robot(current)
                goal_ctrl.position = tuple(float(v) for v in goal_pos0)
                goal_ctrl.wxyz = tuple(float(v) for v in goal_quat0)
                obs_ctrl.position = tuple(float(v) for v in initial_obs_pos)
                last_obs_p = None
                last_goal_vec = None

            obs_p = (float(obs_ctrl.position[0]), float(obs_ctrl.position[1]), float(obs_ctrl.position[2]))
            if last_obs_p is None or any(abs(a - b) > 1e-4 for a, b in zip(obs_p, last_obs_p)):
                last_obs_p = obs_p
                obs_mesh.position = obs_p
                mpc.scene_collision_checker.update_obstacle_pose(
                    "dynamic_obstacle",
                    Pose.from_list([*obs_p, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
                )

            gp = (float(goal_ctrl.position[0]), float(goal_ctrl.position[1]), float(goal_ctrl.position[2]))
            gq = np.asarray(goal_ctrl.wxyz, dtype=np.float32)
            gq = gq / max(float(np.linalg.norm(gq)), 1e-8)
            goal_vec = (*gp, *(float(v) for v in gq))
            if last_goal_vec is None or any(abs(a - b) > 1e-4 for a, b in zip(goal_vec, last_goal_vec)):
                last_goal_vec = goal_vec
                ref_target = Pose.from_list(list(goal_vec), device_cfg=mpc.device_cfg)
                mpc.update_goal_tool_poses(relation.goal_from_reference_pose(ref_target), run_ik=False)

            mpc.config.enable_safety_guard = bool(guard_toggle.value)
            if running.value:
                t0 = time.perf_counter()
                result = mpc.optimize_action_sequence(current)
                torch.cuda.synchronize()
                step_ms = (time.perf_counter() - t0) * 1000.0
                current = _step_state_from_result(result, mpc.joint_names, current, servo)

                display_q.copy_(base_display_q)
                for dst_idx, src_idx in viewer_index_map:
                    display_q[0, dst_idx] = current.position[0, src_idx]
                viz.set_joint_state(JointState.from_position(display_q, joint_names=viewer_joint_names))
                kin_now = mpc.compute_kinematics(current)
                if box_mesh is not None and ref_from_box_r is not None and ref_from_box_t is not None:
                    rp = kin_now.tool_poses.get_link_pose(ref)
                    r_mat = _rotation_matrix_from_quat_wxyz(rp.quaternion[0].cpu().numpy())
                    bp = rp.position[0].cpu().numpy() + r_mat @ ref_from_box_t
                    bq = _quat_wxyz_from_matrix(r_mat @ ref_from_box_r)
                    box_mesh.position = tuple(float(v) for v in bp)
                    box_mesh.wxyz = tuple(float(v) for v in bq)

                com_line = ""
                if support_bounds is not None and com_sphere is not None and kin_now.robot_com is not None:
                    cx, cy = (
                        float(kin_now.robot_com.reshape(-1)[0].item()),
                        float(kin_now.robot_com.reshape(-1)[1].item()),
                    )
                    clear_m = min(
                        cx - (support_bounds[0] + support_margin),
                        (support_bounds[1] - support_margin) - cx,
                        cy - (support_bounds[2] + support_margin),
                        (support_bounds[3] - support_margin) - cy,
                    )
                    com_sphere.position = (cx, cy, 0.012)
                    com_line = f"\n- **CoM clearance**: `{clear_m * 1000.0:.1f} mm`"

                rel_p = rel_r = 0.0
                if result.pose_task_metrics is not None:
                    rel_p = (
                        float(result.pose_task_metrics.max_relative_position_error.max().item())
                        * 1000.0
                    )
                    rel_r = math.degrees(
                        float(result.pose_task_metrics.max_relative_rotation_error.max().item())
                    )
                goal_mm = (
                    float(result.pose_task_metrics.terminal_position_error.max().item()) * 1000.0
                    if result.pose_task_metrics is not None
                    and result.pose_task_metrics.terminal_position_error is not None
                    else 0.0
                )
                guard_label = (
                    "RRT-RESEED"
                    if result.graph_reseed_triggered
                    else "DECEL"
                    if result.deceleration_triggered
                    else "SAFE"
                )
                status_md.content = (
                    f"- **Step**: `{step_ms:.1f} ms` (`{1000.0 / max(step_ms, 1e-3):.1f} Hz`)\n"
                    f"- **Relative pos err**: `{rel_p:.2f} mm`\n"
                    f"- **Relative rot err**: `{rel_r:.2f} deg`\n"
                    f"- **Goal pos err**: `{goal_mm:.2f} mm`\n"
                    f"- **Feasible**: `{bool(result.success.all())}` | **Guard**: `{guard_label}`"
                    f"{com_line}"
                )
            time.sleep(0.001 if running.value else 0.02)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main() -> None:
    """CLI entry point for bimanual rigid-carry MPC."""
    parser = argparse.ArgumentParser(description="Real-time bimanual rigid-carry MPC example.")
    parser.add_argument("--robot", default=DEFAULT_UR_ROBOT, help="Robot YAML path or bundled name.")
    parser.add_argument(
        "--tool-frames", nargs=2, default=list(DEFAULT_UR_TOOL_FRAMES), metavar=("REF", "FOLLOWER")
    )
    parser.add_argument("--policy", choices=("free", "hold", "upright"), default="hold")
    parser.add_argument("--attach-box", action="store_true", help="Attach a carried box.")
    parser.add_argument(
        "--payload-mass", type=float, default=0.0, help="Payload mass in kg (0.0 = geometry-only)."
    )
    parser.add_argument("--dt", type=float, default=0.025, help="MPC optimization_dt in seconds.")
    parser.add_argument("--warm-iters", type=int, default=50, help="Warm-start L-BFGS iterations.")
    parser.add_argument("--cold-iters", type=int, default=100, help="Cold-start L-BFGS iterations.")
    parser.add_argument("--steps", type=int, default=120, help="Headless simulation steps.")
    parser.add_argument(
        "--use-graph-seed", action="store_true", help="Initialize MPC goal with closed-chain RRT."
    )
    parser.add_argument(
        "--start-state-yaml", type=Path, default=None,
        help="Optional YAML mapping joint names to start positions (radians).",
    )
    parser.add_argument(
        "--com-support-yaml", type=Path, default=None,
        help="Optional YAML defining support_bounds and margin (meters).",
    )
    parser.add_argument("--visualize", action="store_true", help="Open interactive Viser viewer.")
    parser.add_argument("--port", type=int, default=8080, help="Viser server port.")
    args = parser.parse_args()

    start_joints = None
    if args.start_state_yaml is not None and args.start_state_yaml.exists():
        start_joints = yaml.safe_load(args.start_state_yaml.read_text(encoding="utf-8"))
    support_bounds = None
    support_margin = 0.0
    if args.com_support_yaml is not None and args.com_support_yaml.exists():
        com_data = yaml.safe_load(args.com_support_yaml.read_text(encoding="utf-8"))
        support_bounds = tuple(float(v) for v in com_data["support_bounds"])  # type: ignore[assignment]
        support_margin = float(com_data.get("margin", 0.0))

    run_bimanual_carry_mpc(
        robot=args.robot,
        tool_frames=(args.tool_frames[0], args.tool_frames[1]),
        start_joints=start_joints,
        support_bounds=support_bounds,
        support_margin=support_margin,
        policy=args.policy,
        attach_box=args.attach_box,
        payload_mass=args.payload_mass,
        optimization_dt=args.dt,
        warm_iters=args.warm_iters,
        cold_iters=args.cold_iters,
        steps=args.steps,
        use_graph_seed=args.use_graph_seed,
        visualize=args.visualize,
        port=args.port,
    )


if __name__ == "__main__":
    main()
