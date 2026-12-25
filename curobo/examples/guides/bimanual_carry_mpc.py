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

    # Two complete blockages during the obstacle sweep, followed by recovery
    python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --stress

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
from curobo.model_predictive_control import (
    BimanualCarryCfg,
    ModelPredictiveControl,
    MPCFailureReason,
)
from curobo.scene import Cuboid, Scene
from curobo.servo import JointTargetServo
from curobo.types import GoalToolPose, JointState, Pose, ToolPose, ToolRelativeTransformTarget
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


def _set_carry_goal(
    mpc: ModelPredictiveControl, goal: GoalToolPose, current: JointState
) -> None:
    """Seed a changed goal from feedback, retaining Cartesian tracking if IK fails."""
    if mpc.graph_planner is not None:
        mpc.update_goal_tool_poses_with_graph_seed(goal, current_state=current)
    else:
        mpc.update_current_state(current)
        if not mpc.update_goal_tool_poses(goal):
            mpc.update_goal_tool_poses(goal, run_ik=False)


def _command_tracking_errors(
    planned: ToolPose, executed: ToolPose, grasp: ToolRelativeTransformTarget, start: int,
) -> torch.Tensor:
    """Compare a single carry command with all corresponding servo samples.

    Returns peak planned and executed grasp errors, their tracking difference
    (all in meters in the reference tool frame), and executed rotation error (rad).
    """
    window = slice(start, start + executed.horizon)
    # Treat individual ticks as batch entries to evaluate both traces in one FK frame.
    poses = ToolPose(
        executed.tool_frames,
        torch.cat((planned.position[:, window], executed.position), dim=1).transpose(0, 1),
        torch.cat((planned.quaternion[:, window], executed.quaternion), dim=1).transpose(0, 1),
    )
    relative = ToolRelativeTransformTarget.from_tool_pose(poses, grasp.reference_tool_frame)
    predicted, actual = relative.position.chunk(2)
    q = relative.quaternion[executed.horizon:]
    chord = torch.minimum((q - grasp.quaternion).norm(dim=-1), (q + grasp.quaternion).norm(dim=-1))
    return torch.stack((
        (predicted - grasp.position).norm(dim=-1).amax(),
        (actual - grasp.position).norm(dim=-1).amax(),
        (actual - predicted).norm(dim=-1).amax(),
        4.0 * torch.asin((0.5 * chord.amax()).clamp_max(1.0)),
    ))


def _carry_feedback(
    samples: JointState, targets: torch.Tensor, noise: torch.Tensor, dt: float,
    delay_ticks: int, *, raw: bool,
) -> JointState:
    """Estimate the current state from delayed servo telemetry [batch, ticks, dof].

    Position measurements are noisy. Velocity and acceleration are assumed accurate
    at the packet timestamp. Only issued velocity targets cover the missing ticks.
    """
    received = samples.position.shape[1] - delay_ticks
    positions = samples.position[:, :received] + noise[:, :received]
    velocities = samples.velocity[:, :received]
    velocity = velocities[:, -1]
    acceleration = samples.acceleration[:, received - 1]
    if raw:
        return _make_state(positions[:, -1], samples.joint_names, velocity, acceleration)

    # The servo updates position using the velocity at the end of each tick.
    displacement = (velocities * dt).cumsum(dim=1)
    position = (positions + (displacement[:, -1:] - displacement)).mean(dim=1)
    for target in targets[:, received:].unbind(dim=1):
        acceleration = (target - velocity) / dt
        velocity = target
        position = position + dt * velocity
    return _make_state(position, samples.joint_names, velocity, acceleration)


def _step_state_from_result(
    result: Any,
    joint_names: list[str],
    current: JointState,
    servo: JointTargetServo,
    samples: Optional[JointState] = None,
    sent_velocity: Optional[torch.Tensor] = None,
) -> JointState:
    """Advance closed-loop state through JointTargetServo to respect physical limits."""
    seq = result.action_sequence
    if seq is None or seq.position.shape[1] == 0:
        return current
    # The servo integrates a constant velocity over each tick. Average the
    # interval endpoints, anchoring the first interval at measured velocity.
    # Preserve the independently validated stop profile, including zero speed.
    velocity = seq.velocity
    if not result.deceleration_triggered:
        previous = torch.cat((current.velocity[:, None], velocity[:, :-1]), dim=1)
        velocity = 0.5 * (previous + velocity)
    if sent_velocity is not None:
        sent_velocity.copy_(velocity)
    for index in range(seq.position.shape[1]):
        target = _make_state(seq.position[:, index], joint_names, velocity[:, index])
        servo.set_target(target)
        current = servo.step(current)
        if samples is not None:
            samples.position[:, index].copy_(current.position)
            samples.velocity[:, index].copy_(current.velocity)
            samples.acceleration[:, index].copy_(current.acceleration)
    # Feed back measured q, v and a. The servo's backward difference jerk
    # describes the previous tick and must not be extrapolated over the next knot.
    return _make_state(current.position, joint_names, current.velocity, current.acceleration)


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
    zmp_plane_height: Optional[float] = None,
    zmp_weight: float = 0.0,
    zmp_activation_distance: float = 0.05,
    policy: str = "hold",
    attach_box: bool = False,
    payload_mass: float = 0.0,
    optimization_dt: float = 0.025,
    solve_timeout_s: Optional[float] = None,
    warm_iters: int = 50,
    cold_iters: int = 100,
    steps: int = 120,
    stress: bool = False,
    feedback_delay_ticks: int = 0,
    feedback_noise_std: float = 0.0,
    raw_feedback: bool = False,
    use_graph_seed: bool = False,
    initial_obs_pos: Optional[tuple[float, float, float]] = None,
    goal_offset: tuple[float, float, float] = (0.0, 0.0, -0.10),
    visualize: bool = False,
    port: int = 8080,
) -> None:
    """Run headless or interactive Viser bimanual carry MPC with a moving obstacle."""
    if not math.isfinite(payload_mass) or payload_mass < 0 or (payload_mass and not attach_box):
        raise ValueError("Use a finite nonnegative payload mass and attach the box for nonzero mass")
    if stress and (visualize or steps < 35):
        raise ValueError("Stress mode requires headless operation and at least 35 steps")
    interpolation_steps = 4
    if not isinstance(feedback_delay_ticks, int) or not 0 <= feedback_delay_ticks < interpolation_steps:
        raise ValueError("Feedback delay must be 0 to 3 servo ticks")
    if not math.isfinite(feedback_noise_std) or feedback_noise_std < 0:
        raise ValueError("Feedback noise standard deviation must be finite and nonnegative")
    if visualize and (feedback_delay_ticks or feedback_noise_std or raw_feedback):
        raise ValueError("Feedback perturbations require headless operation")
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

    if stress:
        scene.cuboid.append(
            Cuboid(name="blocker", dims=[0.6, 0.8, 0.6], pose=[3, 0, 1, 1, 0, 0, 0])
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
        zmp_plane_height=zmp_plane_height,
        zmp_weight=zmp_weight,
        zmp_activation_distance=zmp_activation_distance,
        robot=deepcopy(robot_cfg),
        scene_model=scene,
        collision_cache={"cuboid": 4},
        optimization_dt=optimization_dt,
        solve_timeout_s=solve_timeout_s,
        interpolation_steps=interpolation_steps,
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
            _set_carry_goal(mpc, goal, start)

            if not visualize:
                _run_headless_loop(
                    mpc, start, relation, ref, goal, obs_start, steps, stress,
                    support_bounds, support_margin, feedback_delay_ticks, feedback_noise_std, raw_feedback,
                )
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
    goal: GoalToolPose,
    initial_obs_pos: Sequence[float],
    steps: int,
    stress: bool,
    support_bounds: Optional[tuple[float, float, float, float]],
    support_margin: float,
    feedback_delay_ticks: int,
    feedback_noise_std: float,
    raw_feedback: bool,
) -> None:
    """Run a timed headless MPC loop with a sweeping obstacle cuboid."""
    servo = JointTargetServo(
        joint_limits=mpc.kinematics.get_joint_limits(),
        servo_dt_s=mpc.config.optimization_dt,
        kp=0.0,
        kd=0.0,
    )
    current = start.clone()
    servo.reset(current)
    ordered_goal = goal.reorder_links(mpc.tool_frames)
    goal_position = ordered_goal.position[..., 0, :]
    ref_index = mpc.tool_frames.index(ref)
    hold_goal = ordered_goal.quaternion[:, :, ref_index, 0]
    peak_hold = start.position.new_zeros(())
    samples = _make_state(
        start.position.new_empty((1, mpc.interpolation_steps, len(mpc.joint_names))),
        mpc.joint_names,
    )
    sent_velocity = None
    if feedback_delay_ticks or feedback_noise_std:
        sent_velocity = torch.zeros_like(samples.position)
        generator = torch.Generator(device=start.position.device).manual_seed(42)
        noise = torch.empty_like(samples.position)
        peak_feedback = start.position.new_zeros(())
    peak_tracking = start.position.new_zeros(4)
    command_start = mpc.trajectory_execution_manager.command_start_idx
    if support_bounds is not None:
        min_zmp = start.position.new_full((2,), float("inf"))
        lower = start.position.new_tensor(support_bounds[::2]) + support_margin
        upper = start.position.new_tensor(support_bounds[1::2]) - support_margin
        min_clearance = start.position.new_full((2,), float("inf"))

    def advance(result: Any, measured: JointState) -> tuple[JointState, ToolPose, torch.Tensor]:
        """Monitor all predicted and executed samples, including the warmup move."""
        feedback = _step_state_from_result(
            result, mpc.joint_names, measured, servo, samples, sent_velocity,
        )
        state = mpc.compute_kinematics(samples)
        tracking = _command_tracking_errors(
            result.robot_state_sequence.tool_poses, state.tool_poses, relation, command_start,
        )
        peak_tracking.copy_(torch.maximum(peak_tracking, tracking))
        task = result.pose_task_metrics
        if task is not None and task.path_rotation_modes[ref_index] == "hold":
            # Shortest quaternion chord over every servo tick, including warmup.
            q = state.tool_poses.quaternion[:, :, ref_index]
            chord = torch.minimum((q - hold_goal).norm(dim=-1), (q + hold_goal).norm(dim=-1))
            angle = 4.0 * torch.asin((0.5 * chord).clamp_max(1.0))
            peak_hold.copy_(torch.maximum(peak_hold, angle.amax()))
        if support_bounds is None:
            return feedback, state.tool_poses, tracking
        xy = state.robot_com[..., :2]
        executed = torch.minimum(xy - lower, upper - xy).amin()
        predicted = result.com_support_clearance.amin()
        min_clearance.copy_(torch.minimum(min_clearance, torch.stack((predicted, executed))))
        if result.zmp_support_clearance is not None:
            zmp = mpc.compute_zmp(samples)
            actual = torch.minimum(zmp - lower, upper - zmp).amin()
            margins = torch.stack((result.zmp_support_clearance.amin(), actual))
            min_zmp.copy_(torch.minimum(min_zmp, margins))
            if not bool((min_zmp >= 0).all()):
                raise RuntimeError("ZMP support check failed during simulation")
        if not bool((min_clearance >= 0).all()):
            raise RuntimeError("CoM support check failed during simulation")
        return feedback, state.tool_poses, tracking

    # A cold solve can capture CUDA graphs. Discard a late result and retry once
    # from the unchanged, stationary simulation state with the same deadline.
    res = mpc.optimize_action_sequence(current)
    if res.failure_reasons == MPCFailureReason.TIMEOUT:
        print(f"Warmup timeout at {res.total_time * 1000:.2f} ms. Retrying from rest.")
        res = mpc.optimize_action_sequence(current)
    if not res.command_valid:
        print(f"Warmup stopped after {res.total_time * 1000:.2f} ms ({res.failure_reasons.name}).")
        return
    if support_bounds is not None:
        x, y, _, mass = res.robot_state_sequence.robot_com[0, 0].tolist()
        print(
            f"CoM | dof={len(mpc.joint_names)} | total_mass={mass:.3f} kg | "
            f"initial_xy=({1000*x:.3f}, {1000*y:.3f}) mm"
        )
    current, _, _ = advance(res, current)
    if sent_velocity is not None:
        # Warm the feedback kernels without consuming a noise sample or executing motion.
        _carry_feedback(
            samples, sent_velocity, torch.zeros_like(noise), servo.servo_dt_s,
            feedback_delay_ticks, raw=raw_feedback,
        )
    torch.cuda.synchronize()

    step_times_ms: list[float] = []
    latency_by_state: dict[str, list[float]] = {}
    decel_steps = 0
    stopped = False
    stops = recoveries = blocked_commands = blocked_reseeds = 0
    timeouts = longest_timeout_streak = dispatch_timeouts = 0
    if stress:
        center = mpc.compute_kinematics(start).tool_poses.position.mean(dim=2).reshape(3)
        blocked_pose = Pose.from_list([*center.tolist(), 1, 0, 0, 0], device_cfg=mpc.device_cfg)
        clear_pose = Pose.from_list([3, 0, 1, 1, 0, 0, 0], device_cfg=mpc.device_cfg)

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
        blocked = stress and (5 <= step < 20 or 27 <= step < 34)
        if stress:
            mpc.scene_collision_checker.update_obstacle_pose(
                "blocker", blocked_pose if blocked else clear_pose
            )
        # Keep the local servo and FK diagnostics on the simulated plant state.
        # A confirmed independent stop supplies fresh stationary feedback.
        if sent_velocity is not None:
            noise.normal_(0.0, feedback_noise_std, generator=generator)
        t0 = time.perf_counter()
        observation = current
        if sent_velocity is not None and not stopped:
            observation = _carry_feedback(
                samples, sent_velocity, noise, servo.servo_dt_s, feedback_delay_ticks,
                raw=raw_feedback,
            )
        result = mpc.optimize_action_sequence(observation)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        step_times_ms.append(elapsed * 1000.0)
        dispatch_late = (
            result.command_valid and mpc.config.solve_timeout_s is not None
            and elapsed > mpc.config.solve_timeout_s
        )
        if dispatch_late:
            dispatch_timeouts += 1
        if stress:
            phase_name = result.status.value
            if result.stop_required or dispatch_late:
                phase_name = "stopped" if stopped else "stop_entry"
            latency_by_state.setdefault(phase_name, []).append(step_times_ms[-1])
        if sent_velocity is not None and not stopped:
            error = (observation.position - current.position).abs().amax()
            peak_feedback.copy_(torch.maximum(peak_feedback, error))
        if result.failure_reasons & MPCFailureReason.TIMEOUT:
            timeouts += 1
            longest_timeout_streak = max(longest_timeout_streak, result.consecutive_timeouts)
        if blocked and result.graph_reseed_triggered:
            blocked_reseeds += 1
        if not result.command_valid or dispatch_late:
            if not stress:
                reason = "DISPATCH_TIMEOUT" if dispatch_late else result.failure_reasons.name
                print(f"Step {step} stopped ({reason}).")
                return
            # Simulate an independent stop and fresh stationary feedback. Never
            # send a rejected command or reset the solver during the blockage.
            if not stopped:
                stops += 1
                current = _make_state(current.position.clone(), mpc.joint_names)
                servo.reset(current)
                stopped = True
            continue
        if blocked:
            blocked_commands += 1
        if stopped and not result.deceleration_triggered:
            recoveries += 1
            stopped = False
        if result.deceleration_triggered:
            decel_steps += 1

        current, exec_tools, tracking = advance(result, current)
        if (step + 1) % 30 == 0 or step == steps - 1:
            exec_pos_mm = tracking[1].item() * 1000.0
            max_exec_rel_pos_mm = peak_tracking[1].item() * 1000.0
            exec_goal_mm = (exec_tools.position[:, -1:] - goal_position).norm(dim=-1).max().item() * 1000
            pos_err_mm = (
                float(result.pose_task_metrics.terminal_position_error.max().item()) * 1000.0
                if result.pose_task_metrics is not None
                and result.pose_task_metrics.terminal_position_error is not None
                else 0.0
            )
            print(
                f"  step {step + 1:3d}/{steps} | solve={step_times_ms[-1]:5.2f} ms | "
                f"exec_goal_err={exec_goal_mm:.3f} mm | term_pos_err={pos_err_mm:6.2f} mm | exec_rel_pos={exec_pos_mm:5.2f} mm | "
                f"peak_exec_rel={max_exec_rel_pos_mm:5.2f} mm | decel={decel_steps}"
            )

    if support_bounds is not None:
        predicted_mm, executed_mm = (min_clearance * 1000).tolist()
        print(
            f"CoM | horizon={mpc.horizon} | min_predicted={predicted_mm:.3f} mm | "
            f"min_executed={executed_mm:.3f} mm"
        )
        if res.zmp_support_clearance is not None:
            predicted_mm, executed_mm = (min_zmp * 1000).tolist()
            print(
                f"ZMP | min_predicted={predicted_mm:.3f} mm | min_executed={executed_mm:.3f} mm"
            )
    task = res.pose_task_metrics
    if task is not None and task.path_rotation_modes[ref_index] == "hold":
        print(f"Hold | peak_executed={peak_hold.item():.6f} rad")
    planned, executed, gap, rotation = peak_tracking.tolist()
    max_exec_rel_pos_mm = executed * 1000.0
    max_exec_rel_rot_deg = math.degrees(rotation)
    print(
        f"Grasp | peak_command={planned * 1000:.3f} mm | "
        f"peak_executed={max_exec_rel_pos_mm:.3f} mm | peak_tracking_error={gap * 1000:.3f} mm"
    )
    if sent_velocity is not None:
        mode = "raw" if raw_feedback else "compensated"
        print(
            f"Feedback | mode={mode} | delay={feedback_delay_ticks * servo.servo_dt_s * 1000:.2f} ms "
            f"| noise_std={feedback_noise_std:g} | peak_joint_error={peak_feedback.item():.7f}"
        )
    if mpc.config.solve_timeout_s is not None:
        print(
            f"Deadline | limit_ms={1000 * mpc.config.solve_timeout_s:.2f} "
            f"| timeouts={timeouts} | longest_timeout_streak={longest_timeout_streak} "
            f"| dispatch_timeouts={dispatch_timeouts}"
        )
    med_ms = float(np.median(step_times_ms))
    if stress:
        # Compare wall time to one servo tick. This diagnostic never gates commands.
        budget_ms = servo.servo_dt_s * 1000.0
        for name, times in latency_by_state.items():
            over = sum(elapsed > budget_ms for elapsed in times)
            print(
                f"Latency | {name} | n={len(times)} | median={np.median(times):.2f} ms "
                f"| worst={max(times):.2f} ms | over_budget={over} | budget_ms={budget_ms:.2f}"
            )
        p95, p99 = np.percentile(step_times_ms, [95, 99])
        print(
            f"stops={stops} recoveries={recoveries} blocked_commands={blocked_commands} "
            f"blocked_reseeds={blocked_reseeds} p95={p95:.2f} ms p99={p99:.2f} ms worst={max(step_times_ms):.2f} ms"
        )
        if stopped:
            print("Simulation ended while stopped.")
            return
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
            "Safety Guard", initial_value=bool(mpc.config.enable_safety_guard),
            disabled=mpc.config.zmp_plane_height is not None,
        )
        reset_btn = server.gui.add_button("Reset Robot & Targets")
        status_md = server.gui.add_markdown("Initializing...")

    servo = JointTargetServo(
        joint_limits=mpc.kinematics.get_joint_limits(),
        servo_dt_s=mpc.config.optimization_dt,
        kp=0.0,
        kd=0.0,
    )
    current = start.clone()
    servo.reset(current)
    state = {"reset": False}
    stopped = False
    last_obs_p: Optional[tuple[float, float, float]] = None
    last_goal_vec: Optional[tuple[float, ...]] = (*goal_pos0, *goal_quat0)
    ref_target = initial_ref_goal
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
                stopped = False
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
                try:
                    _set_carry_goal(mpc, relation.goal_from_reference_pose(ref_target), current)
                except ValueError as error:
                    running.value = False
                    status_md.content = f"Goal rejected: {error}"
                    continue

            if stopped and not guard_toggle.value:
                status_md.content = "STOP: re-enable the safety guard to resume."
                time.sleep(0.05)
                continue
            mpc.config.enable_safety_guard = bool(guard_toggle.value)
            if running.value:
                t0 = time.perf_counter()
                result = mpc.optimize_action_sequence(current)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                step_ms = elapsed * 1000.0
                timeout = mpc.config.solve_timeout_s
                if not result.command_valid or (timeout is not None and elapsed > timeout):
                    if not stopped:
                        # This viewer simulates an independent stop at the last pose.
                        current = _make_state(current.position.clone(), mpc.joint_names)
                        servo.reset(current)
                        stopped = True
                    reason = "DISPATCH_TIMEOUT" if result.command_valid else result.failure_reasons.name
                    status_md.content = f"STOP ({reason}). Uncheck Run MPC to pause."
                    time.sleep(0.1)
                    continue
                stopped = False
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
                    predicted_mm = result.com_support_clearance.amin().item() * 1000
                    com_line = (
                        f"\n- **CoM clearance**: `{clear_m * 1000.0:.1f} mm`"
                        f"\n- **Min predicted clearance**: `{predicted_mm:.1f} mm`"
                    )

                if result.zmp_support_clearance is not None:
                    zmp_mm = result.zmp_support_clearance.amin().item() * 1000
                    com_line += f"\n- **Min predicted ZMP clearance**: `{zmp_mm:.1f} mm`"

                rel_p = rel_r = 0.0
                if result.pose_task_metrics is not None:
                    rel_p = (
                        float(result.pose_task_metrics.max_relative_position_error.max().item())
                        * 1000.0
                    )
                    rel_r = math.degrees(
                        float(result.pose_task_metrics.max_relative_rotation_error.max().item())
                    )
                executed = kin_now.tool_poses.get_link_pose(ref).position
                goal_mm = (executed - ref_target.position).norm(dim=-1).max().item() * 1000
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
                    f"- **Executed reference TCP error**: `{goal_mm:.2f} mm`\n"
                    f"- **Feasible**: `{bool(result.success.all())}` | **Guard**: `{guard_label}`"
                    f"{com_line}"
                )
            time.sleep(0.001 if running.value else 0.02)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def _add_feedback_options(parser: argparse.ArgumentParser) -> None:
    """Add solve deadlines and feedback options to both carry examples."""
    parser.add_argument(
        "--solve-timeout-ms", type=float, default=None,
        help="Reject late MPC commands, including warmup, after this many milliseconds.",
    )
    parser.add_argument(
        "--feedback-delay-ticks", type=int, default=0, choices=range(4),
        help="Delay MPC feedback by 0 to 3 servo ticks.",
    )
    parser.add_argument(
        "--feedback-noise-std", type=float, default=0.0,
        help="Gaussian joint position noise standard deviation in joint units (seed 42).",
    )
    parser.add_argument(
        "--raw-feedback", action="store_true",
        help="Use the latest received sample without filtering or delay compensation.",
    )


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
    parser.add_argument(
        "--stress", action="store_true",
        help="Headless simulation with two sudden blockages and independent stops (120 steps).",
    )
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
    _add_feedback_options(parser)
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
        solve_timeout_s=None if args.solve_timeout_ms is None else args.solve_timeout_ms / 1000.0,
        warm_iters=args.warm_iters,
        cold_iters=args.cold_iters,
        steps=args.steps,
        stress=args.stress,
        feedback_delay_ticks=args.feedback_delay_ticks,
        feedback_noise_std=args.feedback_noise_std,
        raw_feedback=args.raw_feedback,
        use_graph_seed=args.use_graph_seed,
        visualize=args.visualize,
        port=args.port,
    )


if __name__ == "__main__":
    main()
