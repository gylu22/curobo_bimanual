# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Preflight strict single-problem pose tasks using the runtime cost kernels."""

from __future__ import annotations

import torch

from curobo._src.cost.cost_tool_pose import ToolPoseCost
from curobo._src.cost.cost_tool_relative_transform import ToolRelativeTransformCost
from curobo._src.robot.kinematics.kinematics import Kinematics
from curobo._src.rollout.rollout_robot import RobotRollout
from curobo._src.state.state_joint import JointState
from curobo._src.types.target_tool_relative_transform import ToolRelativeTransformTarget
from curobo._src.types.tool_pose import GoalToolPose, ToolPose
from curobo._src.util.logging import log_and_raise, log_warn


class PoseTaskValidator:
    """Reuse isolated cost buffers without disturbing captured solver layouts."""

    def __init__(self, rollout: RobotRollout, *, require_relative_target: bool = False) -> None:
        self._require_relative_target = require_relative_target
        self._relative = [
            (cost, ToolRelativeTransformCost(cost.config.clone()))
            for cost in rollout.get_cost_component_by_name("tool_relative_transform")
        ]
        manager = rollout.metrics_convergence_manager
        pose = manager.get_cost("tool_pose") if manager.has_cost("tool_pose") else None
        self._pose = (pose, ToolPoseCost(pose.config.clone())) if pose is not None else None
        for _, check in self._relative:
            check.setup_batch_tensors(1, 3)
        if self._pose is not None:
            self._pose[1].setup_batch_tensors(1, 3)
        self._routes = torch.zeros((1, 1), device=rollout.device_cfg.device, dtype=torch.int32)

    @torch.no_grad()
    def validate(
        self,
        goal: GoalToolPose,
        current_state: JointState,
        target: ToolRelativeTransformTarget | None,
        kinematics: Kinematics,
    ) -> bool:
        """Reject inconsistent goals; return False for a violated start relation/policy.

        Only strict path policies activate this check. Soft relative costs and
        ordinary pose queries retain their existing behavior. Start, goal, goal
        samples let the existing pose kernel check both boundaries as path states.
        """
        if self._require_relative_target:
            if target is None:
                log_and_raise("Bimanual carry requires tool_relative_transform_target")
            if current_state.joint_names != kinematics.joint_names:
                log_and_raise("Carry start joint_names must match the robot joint order")
        relative = [
            (source, check)
            for source, check in self._relative
            if target is not None
            and source.config.enforce_path_tolerance
            and any(
                value.enabled
                for value in source.config.tool_relative_transform_criteria.values()
            )
        ]
        pose = self._pose
        if pose is not None and not any(
            bool(value.enforce_path_tolerance)
            for value in pose[0].config.tool_pose_criteria.values()
        ):
            pose = None
        if not relative and pose is None:
            return True
        if goal.position.shape[:2] != (1, 1) or goal.num_goalset != 1:
            log_and_raise("Strict pose-task preflight requires one problem and one endpoint")
        if len(set(goal.tool_frames)) != len(goal.tool_frames):
            log_and_raise("Strict pose-task goal tool frames must be unique")
        if current_state.joint_names is None or len(set(current_state.joint_names)) != len(
            current_state.joint_names
        ):
            log_and_raise("Strict pose tasks require unique measured joint names")
        current_state = current_state.reorder(kinematics.joint_names)
        self._validate_tensor(current_state.position, kinematics, "joint positions")
        if current_state.position.shape != (1, kinematics.dof):
            log_and_raise("Strict pose-task joint positions must have shape [1,dof]")
        goal = goal.reorder_links(kinematics.tool_frames)
        self._validate_tensor(goal.position, kinematics, "goal position")
        self._validate_tensor(goal.quaternion, kinematics, "goal quaternion", quaternion=True)
        if target is not None and relative:
            target.__post_init__()  # Targets can be updated in place between requests.
            if target.num_target_groups != 1:
                log_and_raise("Strict single-problem pose tasks require one relative target group")
            index = target.tool_frames.index(target.reference_tool_frame)
            if bool((target.position[:, index] != 0.0).any()) or bool(
                (target.quaternion[:, index, 1:] != 0.0).any()
            ):
                log_and_raise("Strict relative target reference slot must be identity")
        start = kinematics.compute_kinematics(current_state).tool_poses
        samples = ToolPose(
            tool_frames=kinematics.tool_frames.copy(),
            position=torch.cat((start.position, goal.position[..., 0, :].repeat(1, 2, 1, 1)), 1),
            quaternion=torch.cat((
                start.quaternion, goal.quaternion[..., 0, :].repeat(1, 2, 1, 1)
            ), 1),
        )
        start_valid = True
        for source, check in relative:
            criteria = source.config.tool_relative_transform_criteria
            active = torch.stack([
                torch.stack([
                    (value.position_axis_scale[:, None] * value.position_projector != 0).any(),
                    (value.rotation_axis_scale[:, None] * value.rotation_projector != 0).any(),
                ]) for value in criteria.values()
            ]).any(0)
            if not source.enabled or bool(((source.config.weight <= 0.0) & active).any()):
                log_and_raise(
                    "Strict relative path checks require positive active component weights"
                )
            check.update_tool_relative_transform_criteria(criteria)
            _, position, rotation = check.forward(samples, target, self._routes)
            valid = check.get_path_feasibility(position, rotation, samples)
            if not bool(valid[0, 1]):
                log_and_raise("Goal tool poses conflict with the fixed relative transform")
            if not bool(valid[0, 0]):
                log_warn("Pose-task start violates the fixed relative transform")
                start_valid = False
        if pose is not None:
            source, check = pose
            if not source.enabled:
                log_and_raise("Strict pose path checks require an enabled pose cost")
            check.update_tool_pose_criteria(source.config.tool_pose_criteria)
            _, position, rotation, _ = check.forward(samples, goal, self._routes)
            valid = check.get_path_feasibility(position, rotation, samples)
            if not bool(valid[0, 0]):
                log_warn("Pose-task start conflicts with the goal's path pose policy")
                start_valid = False
        return start_valid

    @staticmethod
    def _validate_tensor(
        tensor: torch.Tensor, kinematics: Kinematics, name: str, quaternion: bool = False
    ) -> None:
        if tensor.device != kinematics.device_cfg.device or tensor.dtype != torch.float32:
            log_and_raise(f"Pose-task {name} must use float32 on the model device")
        if not bool(torch.isfinite(tensor).all()):
            log_and_raise(f"Pose-task {name} must be finite")
        if quaternion and bool(
            (torch.linalg.vector_norm(tensor, dim=-1) <= torch.finfo(torch.float32).eps).any()
        ):
            log_and_raise(f"Pose-task {name} must be nonzero")
        if quaternion and not torch.allclose(
            tensor.square().sum(-1), torch.ones_like(tensor[..., 0]), atol=1e-5, rtol=1e-5
        ):
            log_and_raise(f"Pose-task {name} must be normalized at the input boundary")
