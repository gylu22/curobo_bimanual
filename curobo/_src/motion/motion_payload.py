# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scoped payload state on existing fixed-capacity planner models."""

from __future__ import annotations

import math
from contextlib import ExitStack, contextmanager
from typing import TYPE_CHECKING, Any, Callable, Iterator

import torch

from curobo._src.geom.sphere_fit.types import SphereFitType
from curobo._src.robot.types.kinematics_params import KinematicsParams
from curobo._src.state.state_joint import JointState
from curobo._src.types.pose import Pose
from curobo._src.util.logging import log_and_raise

if TYPE_CHECKING:
    from curobo._src.motion.motion_planner import MotionPlanner
    from curobo._src.transition.robot_state_transition import RobotStateTransition


@contextmanager
def scoped_payload_inertia(
    kp: KinematicsParams,
    update: Callable[[str, float, torch.Tensor, torch.Tensor], None],
    reset: Callable[[], None],
    link_name: str,
    mass: float,
    com: torch.Tensor,
    inertia: torch.Tensor,
) -> Iterator[None]:
    """Combine centroidal inertias once and restore the original link on exit."""
    original = kp.get_link_masses_com(link_name).clone()
    original_i = kp.get_link_inertia(link_name).clone()
    if not math.isfinite(mass) or mass <= 0:
        log_and_raise("Payload mass must be finite and positive")
    for value, size in ((com, 3), (inertia, 6)):
        if (not isinstance(value, torch.Tensor) or value.shape != (size,)
                or value.device != original.device or value.dtype != torch.float32
                or not bool(torch.isfinite(value).all())):
            log_and_raise(
                "Expected finite float32 payload CoM [3] and inertia [6] on model device"
            )
    moments = torch.linalg.eigvalsh(inertia[[0, 3, 4, 3, 1, 5, 4, 5, 2]].reshape(3, 3))
    if bool((moments[0] < -1e-7) | (moments[2] > moments[:2].sum() + 1e-7)):
        log_and_raise("Payload inertia must have physically valid principal moments")
    base_mass = float(original[3])
    total = base_mass + mass
    delta = com - original[:3]
    combined = original[:3] + (mass / total) * delta
    shift = delta.square().sum() * torch.eye(3, device=delta.device, dtype=delta.dtype)
    shift -= torch.outer(delta, delta)
    packed = shift[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    combined_i = original_i + inertia + (base_mass * mass / total) * packed
    try:
        update(link_name, total, combined, combined_i)
        reset()
        yield
    finally:
        update(link_name, base_mass, original[:3], original_i)
        reset()


def _shared_payload_models(planner: Any) -> list[RobotStateTransition]:
    """Check shared model storage before mutating geometry or inertial state."""
    rollouts = []
    if hasattr(planner, "ik_solver") and planner.ik_solver is not None:
        rollouts.extend(planner.ik_solver.core.get_all_rollout_instances())
        rollouts.extend(planner.ik_solver.core.additional_metrics_rollouts.values())
    if hasattr(planner, "trajopt_solver") and planner.trajopt_solver is not None:
        rollouts.extend(planner.trajopt_solver.core.get_all_rollout_instances())
        rollouts.extend(planner.trajopt_solver.core.additional_metrics_rollouts.values())
    elif hasattr(planner, "core") and planner.core is not None:
        rollouts.extend(planner.core.get_all_rollout_instances())
        rollouts.extend(planner.core.additional_metrics_rollouts.values())
    if getattr(planner, "graph_planner", None) is not None:
        rollouts.extend(planner.graph_planner.get_all_rollout_instances())
    models = {id(model): model for rollout in rollouts for model in (
        rollout.transition_model, rollout.metrics_transition_model,
    )}
    kp = planner.kinematics.kinematics_config
    for model in models.values():
        other = model.robot_model.kinematics_config
        if any(not isinstance(getattr(kp, name), torch.Tensor)
               or not isinstance(getattr(other, name), torch.Tensor)
               or getattr(kp, name).data_ptr() != getattr(other, name).data_ptr()
               for name in ("link_spheres", "link_masses_com", "link_inertias")):
            log_and_raise("Scoped payload requires shared planner model storage")
    return list(models.values())


def _resolve_optional_inertia(
    mass: float | None,
    com: torch.Tensor | None,
    inertia: torch.Tensor | None,
) -> bool:
    """Return True when inertial parameters should be updated, False for geometry-only."""
    if mass is None and com is None and inertia is None:
        return False
    if (
        mass is not None
        and not isinstance(mass, bool)
        and isinstance(mass, (int, float))
        and math.isfinite(mass)
        and mass == 0.0
        and com is None
        and inertia is None
    ):
        return False
    if mass is None or com is None or inertia is None:
        log_and_raise(
            "Provide mass, com, and inertia together, or omit them for geometry-only attachment"
        )
    return True


@contextmanager
def scoped_attached_payload(
    planner: MotionPlanner,
    link_name: str,
    joint_state: JointState,
    spheres: torch.Tensor | None,
    mass: float | None = None,
    com: torch.Tensor | None = None,
    inertia: torch.Tensor | None = None,
    *,
    attach: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Own one temporary link-local payload without adopting an existing attachment.

    Omit ``mass``, ``com``, and ``inertia`` (or pass ``mass=0.0`` without ``com``/``inertia``)
    for geometry-only attachment that leaves link mass, CoM, and inertia untouched.
    """
    has_inertia = _resolve_optional_inertia(mass, com, inertia)
    manager = planner.attachment_manager
    if manager.attached_link_name is not None:
        log_and_raise("Cannot adopt an existing attachment; detach it with its owner first")
    if joint_state.joint_names is None:
        log_and_raise("Scoped payload joint state must carry joint names")
    models = _shared_payload_models(planner)
    kp = planner.kinematics.kinematics_config
    if kp.num_envs != 1:
        log_and_raise("Scoped payload supports a single robot environment")
    slots = kp.get_sphere_index_from_link_name(link_name)
    saved_spheres = kp.link_spheres[:, slots, :].clone()
    dynamics = {id(model.robot_dynamics): model.robot_dynamics for model in models
                if model.robot_dynamics is not None}

    def update(name: str, value: float, center: torch.Tensor, tensor: torch.Tensor) -> None:
        kp.update_link_mass(name, value)
        kp.update_link_com(name, center)
        kp.update_link_inertia(name, tensor)
        for model in dynamics.values():
            model.update_link_inertial(name, value, center, tensor)

    try:
        if attach is None:
            if spheres is None:
                log_and_raise("Scoped payload requires pre-fitted spheres")
            manager.update(spheres, joint_state, link_name)
        else:
            attach()
        if has_inertia:
            assert mass is not None and com is not None and inertia is not None
            with scoped_payload_inertia(
                kp, update, planner.reset_seed, link_name, mass, com, inertia
            ):
                yield
        else:
            planner.reset_seed()
            yield
    finally:
        try:
            if manager.attached_link_name == link_name:
                manager.detach(link_name, enable_obstacle_names=[] if attach is not None else None)
        finally:
            kp.link_spheres[:, slots, :] = saved_spheres
            planner.reset_seed()


def _payload_link_pose(planner: MotionPlanner, link_name: str, state: JointState) -> Pose:
    """Get a copied link pose from one finite, named measured configuration."""
    if state.joint_names is None:
        log_and_raise("Scene payload joint state must carry joint names")
    ordered = state.reorder(planner.joint_names)
    q = ordered.position
    if (q.shape != (1, len(planner.joint_names)) or q.dtype != torch.float32
            or q.device != planner.device_cfg.device or not bool(torch.isfinite(q).all())):
        log_and_raise("Scene payload state must be finite float32 [1,dof] on the model device")
    value = planner.kinematics.get_link_poses(q, [link_name])
    return Pose(position=value.position[:, 0].clone(), quaternion=value.quaternion[:, 0].clone())


class ScenePayload:
    """Active scene attachment handle; queue release from a named measured joint state."""

    def __init__(
        self, planner: MotionPlanner, link_name: str, link_from_objects: list[Pose],
    ) -> None:
        """Created by MotionPlanner.attached_payload_from_scene, not directly by applications."""
        self._planner = planner
        self._link_name = link_name
        self._link_from_objects = link_from_objects
        self._release_poses: list[Pose] | None = None
        self._active = True

    def release(self, joint_state: JointState) -> None:
        """Queue object release poses from FK; commit only on successful scope exit.

        Takes a named measured [1,dof] state, in radians. A later exception rolls
        back the scene instead. Does not move hardware or alter poses immediately.
        """
        if not self._active:
            log_and_raise("Scene payload scope is closed")
        link = _payload_link_pose(self._planner, self._link_name, joint_state)
        self._release_poses = [link.multiply(offset) for offset in self._link_from_objects]


@contextmanager
def scoped_scene_payload(
    planner: MotionPlanner, link_name: str, joint_state: JointState,
    obstacle_names: list[str],
    mass: float | None = None,
    com: torch.Tensor | None = None,
    inertia: torch.Tensor | None = None,
    num_spheres: int | None = None,
    sphere_fit_type: str = "voxel",
    surface_radius: float = 0.002,
    collision_spheres: torch.Tensor | None = None,
) -> Iterator[ScenePayload]:
    """Attach a named rigid scene assembly and restore or commit its release transaction."""
    _resolve_optional_inertia(mass, com, inertia)
    if planner.attachment_manager.attached_link_name is not None:
        log_and_raise("Cannot adopt an existing attachment; detach it with its owner first")
    names = list(obstacle_names)
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        log_and_raise("Scene payload requires nonempty obstacle names")
    if len(set(names)) != len(names):
        log_and_raise("Scene payload obstacle names must be unique")
    choices = {value.value: value for value in SphereFitType}
    if sphere_fit_type not in choices:
        log_and_raise("Scene payload sphere_fit_type must be voxel, surface or morphit")
    scene = planner.scene_collision_checker
    if scene is None or scene.scene_model is None:
        log_and_raise("Scene payload requires a configured scene")
    if scene.data.num_envs != 1:
        log_and_raise("Scene payload supports a single scene environment")
    before = [scene.get_obstacle_pose(name) for name in names]
    enabled = [scene.is_obstacle_enabled(name) for name in names]
    link = _payload_link_pose(planner, link_name, joint_state)
    payload = ScenePayload(planner, link_name, [link.inverse().multiply(pose) for pose in before])
    kp = planner.kinematics.kinematics_config
    slots = kp.get_sphere_index_from_link_name(link_name)
    count = len(slots) if num_spheres is None else num_spheres
    if collision_spheres is not None and num_spheres is not None:
        log_and_raise("Pre-fitted collision_spheres cannot be combined with num_spheres")
    if isinstance(count, bool) or not isinstance(count, int) or not 0 < count <= len(slots):
        log_and_raise("Scene payload num_spheres must fit the reserved sphere slots")
    if not math.isfinite(surface_radius) or surface_radius <= 0.0:
        log_and_raise("Scene payload surface_radius must be finite and positive")

    def attach() -> None:
        if collision_spheres is None:
            planner.attachment_manager.attach_from_scene(
                joint_state, names, link_name=link_name, num_spheres=count,
                sphere_fit_type=choices[sphere_fit_type], surface_radius=surface_radius,
            )
        else:
            planner.attachment_manager.update(collision_spheres, joint_state, link_name)
            for name in names:
                scene.enable_obstacle(name, False)

    committed = False
    try:
        with scoped_attached_payload(
            planner, link_name, joint_state, None,
            mass, com, inertia, attach=attach,
        ):
            yield payload
            if payload._release_poses is not None:
                for name, pose in zip(names, payload._release_poses):
                    scene.update_obstacle_pose(name, pose)
        for name, active in zip(names, enabled):
            scene.enable_obstacle(name, active)
        planner.reset_seed()
        committed = True
    finally:
        payload._active = False
        # Attempt every restoration even if one of the scene writes raises.
        with ExitStack() as restore:
            if not committed:
                restore.callback(planner.reset_seed)
                for name, active in zip(names, enabled):
                    restore.callback(scene.enable_obstacle, name, active)
                for name, pose in zip(names, before):
                    restore.callback(scene.update_obstacle_pose, name, pose)
