# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bimanual rigid carry motion planning example.

Demonstrates how to configure and run a single-problem, fixed-frame rigid
bimanual carry task using only cuRobo's public Python APIs:

- :class:`~curobo.motion_planner.BimanualCarryCfg` to compose symmetric
  relative-transform, attitude-policy (``free`` / ``hold`` / ``upright``), and
  optional CoM support constraints across IK, TrajOpt, metrics, and RRT.
- :class:`~curobo.types.ToolRelativeTransformTarget` to lock the grasp relation
  from measured start FK and derive follower-hand goals.
- :meth:`~curobo.motion_planner.MotionPlanner.attached_payload_from_scene` for
  scoped geometry-only or inertial payload attachment with automatic rollback.
- :class:`~curobo.types.PoseTaskMetrics` for raw physical error reporting.

Defaults to the bundled ``dual_ur10e.yml`` robot. Pass ``--visualize`` to open
a Viser web viewer with trajectory playback at ``http://localhost:8080``.

Example usage::

    python -m curobo.examples.guides.bimanual_carry
    python -m curobo.examples.guides.bimanual_carry --policy upright --yaw-deg 10 --visualize
    python -m curobo.examples.guides.bimanual_carry --attach-box --payload-mass 0.0 --visualize
    python -m curobo.examples.guides.bimanual_carry --attach-box --payload-mass 1.0 --obstacle
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
import yaml

from curobo.content import get_robot_configs_path
from curobo.motion_planner import BimanualCarryCfg, MotionPlanner
from curobo.scene import Cuboid, Scene
from curobo.types import (
    JointState,
    Pose,
    PoseTaskMetrics,
    ToolRelativeTransformTarget,
)
from curobo.viewer import ViserVisualizer

ATTACHED_LINK_NAME = "attached_object"
DEFAULT_UR_ROBOT = "dual_ur10e.yml"
DEFAULT_UR_TOOL_FRAMES = ("tool1", "tool0")
# Named carry posture in radians; places TCPs near world_base_link (0.4, +/-0.2, 0.85) m.
DEFAULT_UR_START_JOINTS: dict[str, float] = {
    "shoulder_pan_joint_1": 2.4203274,
    "shoulder_lift_joint_1": -1.3560426,
    "elbow_joint_1": -1.7245237,
    "wrist_1_joint_1": -1.2997910,
    "wrist_2_joint_1": 1.2141409,
    "wrist_3_joint_1": 0.7901394,
    "shoulder_pan_joint": -2.3673043,
    "shoulder_lift_joint": -1.7297533,
    "elbow_joint": 1.6055536,
    "wrist_1_joint": -1.5245854,
    "wrist_2_joint": -1.4900416,
    "wrist_3_joint": -0.7941967,
}


@dataclass
class CarryVisualizationData:
    """CPU arrays captured once after planning for headless-free Viser playback."""

    robot_cfg: dict[str, Any]
    scene: Optional[Scene]
    joint_names: list[str]
    positions: np.ndarray  # [T, J]
    dt: float
    tool_frames: tuple[str, str]
    reference_frame: str
    tool_positions: np.ndarray  # [T, 2, 3]
    tool_quaternions: np.ndarray  # [T, 2, 4] wxyz
    goal_positions: np.ndarray  # [2, 3]
    goal_quaternions: np.ndarray  # [2, 4] wxyz
    policy: str
    symmetric: bool
    dynamics_enabled: bool
    solve_ms: float
    metrics: Optional[PoseTaskMetrics]
    box_dims: Optional[tuple[float, float, float]] = None
    box_poses: Optional[np.ndarray] = None  # [T, 7] xyz + wxyz
    payload_mass: Optional[float] = None
    com_positions: Optional[np.ndarray] = None  # [T, 3]
    support_bounds: Optional[tuple[float, float, float, float]] = None
    support_margin: float = 0.0


def load_robot_config_dict(robot: str) -> dict[str, Any]:
    """Load a bundled or filesystem robot YAML into a ``{'robot_cfg': ...}`` dict."""
    candidate = Path(robot)
    if not candidate.exists():
        candidate = get_robot_configs_path() / robot
    if not candidate.exists():
        raise FileNotFoundError(
            f"Robot config '{robot}' not found (checked local path and curobo content)."
        )
    data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
    if "robot_cfg" not in data:
        data = {"robot_cfg": data}
    return data


def reserve_attachment_link(
    robot_cfg: dict[str, Any],
    parent_link: str,
    ignore_links: Sequence[str],
    num_spheres: int = 40,
    link_name: str = ATTACHED_LINK_NAME,
) -> dict[str, Any]:
    """Return a copy of ``robot_cfg`` with a fixed zero-mass attachment link and sphere slots."""
    cfg = deepcopy(robot_cfg)
    kin = cfg["robot_cfg"]["kinematics"]
    extra_links = dict(kin.get("extra_links") or {})
    extra_links[link_name] = {
        "parent_link_name": parent_link,
        "link_name": link_name,
        "joint_name": f"{link_name}_joint",
        "joint_type": "FIXED",
        "fixed_transform": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "link_mass": 0.0,
        "link_inertia": [0.0] * 6,
    }
    kin["extra_links"] = extra_links
    extra_spheres = dict(kin.get("extra_collision_spheres") or {})
    extra_spheres[link_name] = int(num_spheres)
    kin["extra_collision_spheres"] = extra_spheres
    collision_links = list(kin.get("collision_link_names") or [])
    if link_name not in collision_links:
        collision_links.append(link_name)
    kin["collision_link_names"] = collision_links
    self_buffer = dict(kin.get("self_collision_buffer") or {})
    self_buffer[link_name] = 0.0
    kin["self_collision_buffer"] = self_buffer
    self_ignore = dict(kin.get("self_collision_ignore") or {})
    existing = set(self_ignore.get(link_name) or [])
    existing.update(ignore_links)
    self_ignore[link_name] = sorted(existing)
    kin["self_collision_ignore"] = self_ignore
    return cfg


def _rotation_matrix_from_quat_wxyz(quat: np.ndarray) -> np.ndarray:
    """Convert a unit wxyz quaternion to a 3x3 rotation matrix."""
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _quat_wxyz_from_matrix(rot: np.ndarray) -> np.ndarray:
    """Convert a 3x3 proper rotation matrix to a unit wxyz quaternion."""
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        q = np.array([0.25 * s, (rot[2, 1] - rot[1, 2]) / s,
                      (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s])
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        q = np.array([(rot[2, 1] - rot[1, 2]) / s, 0.25 * s,
                      (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s])
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        q = np.array([(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s,
                      0.25 * s, (rot[1, 2] + rot[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        q = np.array([(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s,
                      (rot[1, 2] + rot[2, 1]) / s, 0.25 * s])
    return (q / np.linalg.norm(q)).astype(np.float32)


def _quat_from_axis_angle(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    """Return a unit wxyz quaternion rotating by ``angle_rad`` around ``axis``."""
    vec = np.asarray(axis, dtype=np.float64)
    vec = vec / np.linalg.norm(vec)
    half = 0.5 * angle_rad
    return np.array([math.cos(half), *(math.sin(half) * vec)], dtype=np.float32)


def _build_box_between_tcps(
    ref_pos: np.ndarray,
    ref_quat: np.ndarray,
    fol_pos: np.ndarray,
    cross_section: float = 0.10,
    box_dims: Optional[tuple[float, float, float]] = None,
    center_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_spheres: int = 36,
) -> tuple[tuple[float, float, float], Pose, torch.Tensor, np.ndarray, np.ndarray]:
    """Construct a box centered between the two TCPs and return its pose and local spheres.

    Returns ``(dims, world_pose, ref_local_spheres [N,4], ref_from_box_R, ref_from_box_t)``.
    """
    span_vec = fol_pos - ref_pos
    length = max(0.08, float(np.linalg.norm(span_vec)))
    dims = box_dims if box_dims is not None else (cross_section, length, cross_section)
    y_axis = span_vec / np.linalg.norm(span_vec)
    up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(y_axis, up_hint))) > 0.95:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_axis = np.cross(y_axis, up_hint)
    x_axis = x_axis / np.linalg.norm(x_axis)
    z_axis = np.cross(x_axis, y_axis)
    box_rot_w = np.stack((x_axis, y_axis, z_axis), axis=1).astype(np.float32)
    box_pos_w = (0.5 * (ref_pos + fol_pos) + np.asarray(center_offset, dtype=np.float32)).astype(
        np.float32
    )
    box_quat_w = _quat_wxyz_from_matrix(box_rot_w)
    world_pose = Pose.from_list(box_pos_w.tolist() + box_quat_w.tolist())

    # Subdivide into a 2 x ny x 2 circumscribing grid capped by max_spheres.
    ny = max(2, min(max_spheres // 4, int(math.ceil(dims[1] / (0.5 * min(dims[0], dims[2]))))))
    nx, nz = 2, 2
    cell = np.array([dims[0] / nx, dims[1] / ny, dims[2] / nz], dtype=np.float32)
    radius = float(0.5 * np.linalg.norm(cell))
    xs = np.linspace(-0.5 * dims[0] + 0.5 * cell[0], 0.5 * dims[0] - 0.5 * cell[0], nx)
    ys = np.linspace(-0.5 * dims[1] + 0.5 * cell[1], 0.5 * dims[1] - 0.5 * cell[1], ny)
    zs = np.linspace(-0.5 * dims[2] + 0.5 * cell[2], 0.5 * dims[2] - 0.5 * cell[2], nz)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    ref_rot_w = _rotation_matrix_from_quat_wxyz(ref_quat)
    ref_from_box_r = ref_rot_w.T @ box_rot_w
    ref_from_box_t = ref_rot_w.T @ (box_pos_w - ref_pos)
    centers_ref = (grid @ ref_from_box_r.T + ref_from_box_t).astype(np.float32)
    spheres = np.concatenate(
        (centers_ref, np.full((len(centers_ref), 1), radius, dtype=np.float32)), axis=-1
    )
    return dims, world_pose, torch.from_numpy(spheres), ref_from_box_r, ref_from_box_t


def _box_inertia_in_ref(
    mass: float, dims: tuple[float, float, float], ref_from_box_r: np.ndarray, device: torch.device
) -> torch.Tensor:
    """Compute packed centroidal box inertia [xx, yy, zz, xy, xz, yz] in reference-link axes."""
    lx, ly, lz = dims
    diag = np.diag([ly * ly + lz * lz, lx * lx + lz * lz, lx * lx + ly * ly]) * (mass / 12.0)
    rot_i = ref_from_box_r @ diag @ ref_from_box_r.T
    packed = [rot_i[0, 0], rot_i[1, 1], rot_i[2, 2], rot_i[0, 1], rot_i[0, 2], rot_i[1, 2]]
    return torch.tensor(packed, device=device, dtype=torch.float32)


def _apply_start_joints(
    planner: MotionPlanner, start_joints: Optional[Mapping[str, float]]
) -> JointState:
    """Build a [1, dof] named JointState by overriding the model default posture."""
    q = planner.default_joint_state.position.clone().reshape(1, -1)
    if start_joints:
        for name, value in start_joints.items():
            if name in planner.joint_names:
                q[0, planner.joint_names.index(name)] = float(value)
    return JointState.from_position(q, joint_names=planner.joint_names)


def _build_reference_goal(
    ref_pos: np.ndarray,
    ref_quat: np.ndarray,
    offset: Sequence[float],
    yaw_deg: float,
    up_axis: Sequence[float],
    pivot: np.ndarray,
    device: torch.device,
) -> Pose:
    """Translate ``ref`` by ``offset`` and rotate by ``yaw_deg`` about ``up_axis`` through ``pivot``."""
    delta_q = _quat_from_axis_angle(up_axis, math.radians(yaw_deg))
    delta_r = _rotation_matrix_from_quat_wxyz(delta_q)
    ref_r = _rotation_matrix_from_quat_wxyz(ref_quat)
    goal_r = delta_r @ ref_r
    goal_p = pivot + np.asarray(offset, dtype=np.float32) + delta_r @ (ref_pos - pivot)
    goal_q = _quat_wxyz_from_matrix(goal_r)
    return Pose(
        position=torch.tensor([goal_p.tolist()], device=device, dtype=torch.float32),
        quaternion=torch.tensor([goal_q.tolist()], device=device, dtype=torch.float32),
    )


def run_bimanual_carry(
    *,
    robot: str = DEFAULT_UR_ROBOT,
    tool_frames: tuple[str, str] = DEFAULT_UR_TOOL_FRAMES,
    reference_frame: Optional[str] = None,
    start_joints: Optional[Mapping[str, float]] = None,
    policy: str = "hold",
    up_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    offset: tuple[float, float, float] = (0.0, 0.0, 0.08),
    yaw_deg: float = 0.0,
    position_tolerance: float = 0.003,
    orientation_tolerance: float = 0.02,
    symmetric: bool = True,
    attach_box: bool = False,
    payload_mass: float = 0.0,
    box_cross_section: float = 0.10,
    box_dims_override: Optional[tuple[float, float, float]] = None,
    box_center_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    extra_ignore_links: Sequence[str] = (),
    obstacle_cuboid: Optional[tuple[tuple[float, float, float], tuple[float, float, float]]] = None,
    support_bounds: Optional[tuple[float, float, float, float]] = None,
    support_margin: float = 0.0,
    enable_dynamics: bool = False,
    max_attempts: int = 4,
    num_ik_seeds: int = 64,
    num_trajopt_seeds: int = 8,
    outer_iterations: int = 6,
) -> Optional[CarryVisualizationData]:
    """Build a carry planner, execute one planning query, print metrics, and return playback data."""
    ref = reference_frame or tool_frames[0]
    fol = next(name for name in tool_frames if name != ref)
    robot_cfg = load_robot_config_dict(robot)
    if attach_box:
        ignore = list(tool_frames) + list(extra_ignore_links)
        robot_cfg = reserve_attachment_link(robot_cfg, parent_link=ref, ignore_links=ignore)

    carry_cfg = BimanualCarryCfg(
        tool_frames=tool_frames,
        reference_tool_frame=ref,
        orientation_policy=policy,  # type: ignore[arg-type]
        upright_axis=up_axis,
        position_tolerance=position_tolerance,
        orientation_tolerance=orientation_tolerance,
        symmetric=symmetric,
        support_bounds=support_bounds,
        support_margin=support_margin,
    )
    cuboids = []
    if obstacle_cuboid is not None:
        obs_pos, obs_dims = obstacle_cuboid
        cuboids.append(Cuboid(name="obstacle", dims=list(obs_dims), pose=[*obs_pos, 1, 0, 0, 0]))
    if attach_box:
        cuboids.append(Cuboid(name="payload_box", dims=[0.1, 0.1, 0.1], pose=[0, 0, -5, 1, 0, 0, 0]))
    scene = Scene(cuboid=cuboids) if cuboids else None

    planner = MotionPlanner(
        carry_cfg.create_planner_cfg(
            robot=deepcopy(robot_cfg),
            scene_model=scene,
            collision_cache={"cuboid": max(4, len(cuboids))},
            enable_inverse_dynamics=enable_dynamics,
            num_ik_seeds=num_ik_seeds,
            num_trajopt_seeds=num_trajopt_seeds,
            use_cuda_graph=True,
        )
    )
    try:
        start = _apply_start_joints(planner, start_joints)
        start_fk = planner.kinematics.compute_kinematics(start).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_fk, ref)

        ref_idx = start_fk.tool_frames.index(ref)
        fol_idx = start_fk.tool_frames.index(fol)
        ref_pos = start_fk.position[0, 0, ref_idx].cpu().numpy()
        ref_quat = start_fk.quaternion[0, 0, ref_idx].cpu().numpy()
        fol_pos = start_fk.position[0, 0, fol_idx].cpu().numpy()

        pivot = 0.5 * (ref_pos + fol_pos) if attach_box else ref_pos
        ref_goal = _build_reference_goal(
            ref_pos, ref_quat, offset, yaw_deg, up_axis, pivot, planner.device_cfg.device
        )
        goal = relation.goal_from_reference_pose(ref_goal)

        box_dims = ref_from_box_r = ref_from_box_t = None
        box_spheres = None
        if attach_box:
            box_dims, box_world_pose, box_spheres_cpu, ref_from_box_r, ref_from_box_t = (
                _build_box_between_tcps(
                    ref_pos,
                    ref_quat,
                    fol_pos,
                    cross_section=box_cross_section,
                    box_dims=box_dims_override,
                    center_offset=box_center_offset,
                )
            )
            box_spheres = box_spheres_cpu.to(device=planner.device_cfg.device, dtype=torch.float32)
            assert scene is not None
            updated_cuboids = [c for c in scene.cuboid if c.name != "payload_box"]
            bp = box_world_pose.position[0].cpu().tolist()
            bq = box_world_pose.quaternion[0].cpu().tolist()
            updated_cuboids.append(Cuboid(name="payload_box", dims=list(box_dims), pose=bp + bq))
            scene = Scene(cuboid=updated_cuboids)
            planner.update_world(scene)
            planner.reset_seed()

        # Warm up with a matching relative-transform request so CUDA graphs capture
        # the carry goal-buffer layout (planner.warmup() omits relative targets).
        def _warmup_and_solve() -> tuple[Any, float]:
            warmup_ref = _build_reference_goal(
                ref_pos, ref_quat, (0.0, 0.0, 0.01), 0.0, up_axis, ref_pos,
                planner.device_cfg.device,
            )
            warmup_goal = relation.goal_from_reference_pose(warmup_ref)
            planner.plan_pose(
                warmup_goal,
                start,
                tool_relative_transform_target=relation,
                max_attempts=1,
                outer_iterations=outer_iterations,
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            enable_graph_attempt = 0 if obstacle_cuboid is not None else 1
            res = planner.plan_pose(
                goal,
                start,
                tool_relative_transform_target=relation,
                enable_graph_attempt=enable_graph_attempt,
                max_attempts=max_attempts,
                outer_iterations=outer_iterations,
            )
            torch.cuda.synchronize()
            return res, (time.perf_counter() - t0) * 1000.0

        if attach_box:
            assert box_dims is not None and ref_from_box_r is not None and ref_from_box_t is not None
            inertia_kwargs: dict[str, Any] = {}
            if payload_mass > 0.0:
                inertia_kwargs = {
                    "mass": payload_mass,
                    "com": torch.tensor(
                        ref_from_box_t.tolist(), device=planner.device_cfg.device, dtype=torch.float32
                    ),
                    "inertia": _box_inertia_in_ref(
                        payload_mass, box_dims, ref_from_box_r, planner.device_cfg.device
                    ),
                }
            with planner.attached_payload_from_scene(
                ATTACHED_LINK_NAME,
                start,
                ["payload_box"],
                collision_spheres=box_spheres,
                **inertia_kwargs,
            ):
                result, solve_ms = _warmup_and_solve()
        else:
            result, solve_ms = _warmup_and_solve()

        if result is None or not bool(result.success.any()):
            print(f"[FAILED] Bimanual carry failed in {solve_ms:.1f} ms (policy={policy}).")
            return None

        traj = result.get_interpolated_plan()
        assert traj.dt is not None and traj.joint_names is not None
        dt = float(traj.dt.reshape(-1)[0].item())
        positions_t = traj.position.reshape(-1, traj.position.shape[-1])
        duration = (positions_t.shape[0] - 1) * dt
        metrics = result.pose_task_metrics

        print(f"[SUCCESS] policy={policy}, symmetric={symmetric}, dynamics={enable_dynamics}")
        print(f"  steps={positions_t.shape[0]}, dt={dt:.4f} s, duration={duration:.3f} s, solve={solve_ms:.1f} ms")
        if metrics is not None:
            print(f"  max_relative_pos_err = {float(metrics.max_relative_position_error.max()) * 1000:.3f} mm")
            print(f"  max_relative_rot_err = {math.degrees(float(metrics.max_relative_rotation_error.max())):.4f} deg")
            print(f"  terminal_pos_err     = {float(metrics.terminal_position_error.max()) * 1000:.3f} mm")
            if metrics.max_path_rotation_error is not None and policy != "free":
                print(
                    f"  max_path_rot_err     = {math.degrees(float(metrics.max_path_rotation_error.max())):.4f} deg"
                )

        # Compute FK along the returned trajectory for visualization traces.
        active_indices = [traj.joint_names.index(name) for name in planner.joint_names]
        active_js = JointState.from_position(
            positions_t[:, active_indices].contiguous(), joint_names=planner.joint_names
        )
        fk_all = planner.kinematics.compute_kinematics(active_js)
        tp = fk_all.tool_poses
        out_order = [tp.tool_frames.index(ref), tp.tool_frames.index(fol)]
        tool_pos_np = tp.position[:, 0, out_order].cpu().numpy()
        tool_quat_np = tp.quaternion[:, 0, out_order].cpu().numpy()

        goal_reordered = goal.reorder_links(list(tp.tool_frames))
        goal_pos_np = goal_reordered.position[0, -1, out_order, 0].cpu().numpy()
        goal_quat_np = goal_reordered.quaternion[0, -1, out_order, 0].cpu().numpy()

        box_poses_np = None
        if attach_box and ref_from_box_r is not None and ref_from_box_t is not None:
            box_poses_np = np.zeros((len(tool_pos_np), 7), dtype=np.float32)
            for i in range(len(tool_pos_np)):
                rr = _rotation_matrix_from_quat_wxyz(tool_quat_np[i, 0])
                box_poses_np[i, :3] = tool_pos_np[i, 0] + rr @ ref_from_box_t
                box_poses_np[i, 3:] = _quat_wxyz_from_matrix(rr @ ref_from_box_r)

        com_np = None
        if fk_all.robot_com is not None and support_bounds is not None:
            com_np = fk_all.robot_com[:, 0, :3].cpu().numpy()

        # Exclude the static payload box from the scene obstacle overlay since it moves with the TCP.
        vis_scene = None
        if scene is not None:
            static_cuboids = [c for c in scene.cuboid if c.name != "payload_box"]
            if static_cuboids:
                vis_scene = Scene(cuboid=static_cuboids)

        return CarryVisualizationData(
            robot_cfg=robot_cfg,
            scene=vis_scene,
            joint_names=list(traj.joint_names),
            positions=positions_t.cpu().numpy(),
            dt=dt,
            tool_frames=(ref, fol),
            reference_frame=ref,
            tool_positions=tool_pos_np,
            tool_quaternions=tool_quat_np,
            goal_positions=goal_pos_np,
            goal_quaternions=goal_quat_np,
            policy=policy,
            symmetric=symmetric,
            dynamics_enabled=enable_dynamics,
            solve_ms=solve_ms,
            metrics=metrics,
            box_dims=box_dims,
            box_poses=box_poses_np,
            payload_mass=(payload_mass if attach_box else None),
            com_positions=com_np,
            support_bounds=support_bounds,
            support_margin=support_margin,
        )
    finally:
        planner.destroy()


def visualize_bimanual_carry(
    data: CarryVisualizationData,
    port: int = 8080,
    playback_speed: float = 0.5,
) -> None:
    """Open an interactive Viser viewer with English controls matching cuRobo examples."""
    viz = ViserVisualizer(
        content_path=deepcopy(data.robot_cfg),
        add_robot_to_scene=True,
        connect_ip="0.0.0.0",
        connect_port=port,
        add_control_frames=False,
        visualize_robot_spheres=False,
    )
    server = viz._server
    if data.scene is not None:
        viz.add_scene(data.scene)

    box_handle = None
    if data.box_dims is not None and data.box_poses is not None:
        box_handle = server.scene.add_box(
            "/carry/payload_box",
            dimensions=data.box_dims,
            color=(155, 112, 58),
            position=data.box_poses[0, :3],
            wxyz=data.box_poses[0, 3:],
        )

    colors = [(70, 150, 255), (255, 155, 55)]
    for idx, frame in enumerate(data.tool_frames):
        server.scene.add_frame(
            f"/carry/start/{frame}",
            position=data.tool_positions[0, idx],
            wxyz=data.tool_quaternions[0, idx],
            axes_length=0.08,
            axes_radius=0.003,
        )
        server.scene.add_frame(
            f"/carry/goal/{frame}",
            position=data.goal_positions[idx],
            wxyz=data.goal_quaternions[idx],
            axes_length=0.08,
            axes_radius=0.003,
        )
        path = data.tool_positions[:, idx]
        server.scene.add_line_segments(
            f"/carry/path/{frame}",
            points=np.stack((path[:-1], path[1:]), axis=1),
            colors=colors[idx],
            line_width=3.0,
        )

    relation_line = server.scene.add_line_segments(
        "/carry/relation",
        points=data.tool_positions[0:1],
        colors=(160, 160, 160),
        line_width=2.0,
    )

    if data.com_positions is not None and data.support_bounds is not None:
        com_xy = data.com_positions.copy()
        com_xy[:, 2] = 0.005
        server.scene.add_line_segments(
            "/carry/com_path",
            points=np.stack((com_xy[:-1], com_xy[1:]), axis=1),
            colors=(80, 220, 140),
            line_width=3.0,
        )
        xmin, xmax, ymin, ymax = data.support_bounds
        m = data.support_margin
        corners = np.array(
            [
                [xmin + m, ymin + m, 0.005],
                [xmax - m, ymin + m, 0.005],
                [xmax - m, ymax - m, 0.005],
                [xmin + m, ymax - m, 0.005],
            ],
            dtype=np.float32,
        )
        server.scene.add_line_segments(
            "/carry/com_support",
            points=np.stack((corners, np.roll(corners, -1, axis=0)), axis=1),
            colors=(80, 220, 140),
            line_width=2.0,
        )

    duration = (len(data.positions) - 1) * data.dt
    payload_label = "None"
    if data.payload_mass is not None:
        payload_label = "Geometry-only" if data.payload_mass == 0.0 else f"{data.payload_mass:g} kg"
    summary_lines = [
        f"- **Policy**: `{data.policy}`",
        f"- **Reference / Follower**: `{data.tool_frames[0]}` / `{data.tool_frames[1]}`",
        f"- **Symmetric**: `{data.symmetric}`",
        f"- **Dynamics**: `{'single-arm' if data.dynamics_enabled else 'kinematic'}`",
        f"- **CoM Support**: `{'enabled' if data.support_bounds is not None else 'disabled'}`",
        f"- **Payload**: `{payload_label}`",
        f"- **Duration**: `{duration:.3f} s` (`{len(data.positions)}` steps)",
        f"- **Solve Time**: `{data.solve_ms:.1f} ms`",
    ]
    if data.metrics is not None:
        rel_p = float(data.metrics.max_relative_position_error.max()) * 1000.0
        rel_r = math.degrees(float(data.metrics.max_relative_rotation_error.max()))
        summary_lines.append(f"- **Max Rel Pos Error**: `{rel_p:.3f} mm`")
        summary_lines.append(f"- **Max Rel Rot Error**: `{rel_r:.4f} deg`")
        if data.metrics.max_path_rotation_error is not None and data.policy != "free":
            path_r = math.degrees(float(data.metrics.max_path_rotation_error.max()))
            summary_lines.append(f"- **Max Path Rot Error**: `{path_r:.4f} deg`")

    with server.gui.add_folder("Task Summary"):
        server.gui.add_markdown("\n".join(summary_lines))

    with server.gui.add_folder("Playback"):
        gui_frame = server.gui.add_slider(
            "Frame", min=0, max=len(data.positions) - 1, step=1, initial_value=0
        )
        gui_play = server.gui.add_checkbox("Play", initial_value=True)
        gui_loop = server.gui.add_checkbox("Ping-Pong Loop", initial_value=True)
        gui_speed = server.gui.add_slider(
            "Speed", min=0.05, max=2.0, step=0.05, initial_value=playback_speed
        )
        gui_start = server.gui.add_button("Go to Start")
        gui_goal = server.gui.add_button("Go to Goal")
        gui_status = server.gui.add_markdown("Step `0` | `0.000 s`")

    @gui_start.on_click
    def _on_start(_: Any) -> None:
        gui_play.value = False
        gui_frame.value = 0

    @gui_goal.on_click
    def _on_goal(_: Any) -> None:
        gui_play.value = False
        gui_frame.value = len(data.positions) - 1

    render_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _render_frame(idx: int) -> None:
        q = torch.from_numpy(data.positions[idx]).unsqueeze(0).to(device=render_device, dtype=torch.float32)
        viz.set_joint_state(JointState.from_position(q, joint_names=data.joint_names))
        relation_line.points = data.tool_positions[idx : idx + 1]
        if box_handle is not None and data.box_poses is not None:
            box_handle.position = data.box_poses[idx, :3]
            box_handle.wxyz = data.box_poses[idx, 3:]
        gui_status.content = f"Step `{idx}/{len(data.positions) - 1}` | `{idx * data.dt:.3f} s`"

    print(f"Viser viewer: http://localhost:{server.get_port()} (Ctrl+C to stop)")
    _render_frame(0)
    last_idx = 0
    phase = 0.0
    direction = 1.0
    prev_tick = time.monotonic()
    try:
        while True:
            tick = time.monotonic()
            elapsed = tick - prev_tick
            prev_tick = tick
            if gui_play.value and duration > 0.0:
                if gui_frame.value != last_idx:
                    phase = float(gui_frame.value)
                phase += direction * elapsed * gui_speed.value / max(data.dt, 1e-4)
                max_idx = float(len(data.positions) - 1)
                if phase >= max_idx:
                    if gui_loop.value:
                        phase = max_idx
                        direction = -1.0
                    else:
                        phase = 0.0
                elif phase <= 0.0:
                    phase = 0.0
                    direction = 1.0
                gui_frame.value = int(round(phase))
            idx = int(gui_frame.value)
            if idx != last_idx:
                _render_frame(idx)
                last_idx = idx
            time.sleep(0.015)
    except KeyboardInterrupt:
        pass


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the bimanual carry example."""
    parser = argparse.ArgumentParser(description="Bimanual rigid carry motion planning example.")
    parser.add_argument("--robot", type=str, default=DEFAULT_UR_ROBOT, help="Robot YAML name or path.")
    parser.add_argument(
        "--tool-frames", nargs=2, default=list(DEFAULT_UR_TOOL_FRAMES), metavar=("REF", "FOL"),
        help="Two configured TCP frame names (reference and follower).",
    )
    parser.add_argument("--reference-frame", type=str, default=None, help="Override reference TCP.")
    parser.add_argument(
        "--start-state-yaml", type=Path, default=None,
        help="Optional YAML mapping joint names to start positions (radians).",
    )
    parser.add_argument("--policy", choices=("free", "hold", "upright"), default="hold")
    parser.add_argument("--up-axis", nargs=3, type=float, default=[0.0, 0.0, 1.0])
    parser.add_argument("--offset", nargs=3, type=float, default=[0.0, 0.0, 0.08], help="Goal XYZ offset (m).")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Rotation about up-axis (deg).")
    parser.add_argument("--attach-box", action="store_true", help="Attach a box spanning both TCPs.")
    parser.add_argument(
        "--payload-mass", type=float, default=0.0,
        help="Payload mass in kg when --attach-box is set (0.0 = geometry-only attachment).",
    )
    parser.add_argument("--obstacle", action="store_true", help="Add a small cuboid obstacle in the path.")
    parser.add_argument("--enable-dynamics", action="store_true", help="Enable single-arm inverse dynamics.")
    parser.add_argument("--visualize", action="store_true", help="Open interactive Viser viewer.")
    parser.add_argument("--port", type=int, default=8080, help="Viser server port.")
    parser.add_argument("--playback-speed", type=float, default=0.5, help="Initial Viser playback speed.")
    return parser


def main() -> None:
    """Run the dual-arm carry guide example."""
    args = build_arg_parser().parse_args()
    start_joints: Optional[dict[str, float]] = None
    if args.start_state_yaml is not None:
        start_joints = yaml.safe_load(args.start_state_yaml.read_text(encoding="utf-8"))
    elif args.robot == DEFAULT_UR_ROBOT:
        start_joints = DEFAULT_UR_START_JOINTS

    obstacle = None
    offset = tuple(args.offset)
    box_dims_override = None
    box_center_offset = (0.0, 0.0, 0.0)
    if args.robot == DEFAULT_UR_ROBOT and args.attach_box:
        # Match validated dual_ur10e_virtual_carry.yml box dimensions to clear wrist_3_link.
        box_dims_override = (0.08, 0.20, 0.06)
        box_center_offset = (0.0, 0.0, 0.02)
    if args.obstacle:
        obstacle = ((0.40, 0.0, 0.77), (0.04, 0.08, 0.04))
        if args.offset == [0.0, 0.0, 0.08]:
            offset = (0.0, 0.0, -0.20)

    data = run_bimanual_carry(
        robot=args.robot,
        tool_frames=(args.tool_frames[0], args.tool_frames[1]),
        reference_frame=args.reference_frame,
        start_joints=start_joints,
        policy=args.policy,
        up_axis=tuple(args.up_axis),
        offset=offset,  # type: ignore[arg-type]
        yaw_deg=args.yaw_deg,
        attach_box=args.attach_box,
        payload_mass=args.payload_mass,
        box_dims_override=box_dims_override,
        box_center_offset=box_center_offset,
        obstacle_cuboid=obstacle,
        enable_dynamics=args.enable_dynamics,
    )
    if data is not None and args.visualize:
        visualize_bimanual_carry(data, port=args.port, playback_speed=args.playback_speed)


if __name__ == "__main__":
    main()
