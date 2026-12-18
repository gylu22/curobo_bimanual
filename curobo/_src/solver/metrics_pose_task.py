# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize dense FK in physical units without deadbands or padded samples."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from curobo._src.cost.criteria_tool_relative_transform import ToolRelativeTransformCriteria
from curobo._src.cost.tool_pose_criteria import PoseErrorFrame, ToolPoseCriteria
from curobo._src.geom.quaternion import quat_multiply
from curobo._src.geom.transform import torch_quaternion_to_matrix
from curobo._src.types.metrics_pose_task import PoseTaskMetrics
from curobo._src.types.target_tool_relative_transform import ToolRelativeTransformTarget
from curobo._src.types.tool_pose import GoalToolPose, ToolPose
from curobo._src.util.logging import log_and_raise

if TYPE_CHECKING:
    from curobo._src.rollout.metrics import RolloutMetrics
    from curobo._src.rollout.rollout_robot import RobotRollout


def summarize_rollout_pose_task(
    rollout: RobotRollout, metrics: RolloutMetrics, valid_steps: torch.Tensor,
    batch_size: int, num_seeds: int,
) -> PoseTaskMetrics | None:
    """Read the active dense validation task and reuse its already-computed FK."""
    relative = next((
        cost for cost in rollout.get_cost_component_by_name("tool_relative_transform")
        if cost.enabled and cost.config.enforce_path_tolerance
    ), None)
    manager = rollout.metrics_convergence_manager
    pose = manager.get_cost("tool_pose") if manager is not None else None
    criteria = pose.config.tool_pose_criteria if pose is not None and pose.enabled else {}
    if relative is None and not any(
        bool(value.enforce_path_tolerance) for value in criteria.values()
    ):
        return None
    goal = rollout._metrics_goal
    if goal is None:
        return None
    return compute_pose_task_metrics(
        metrics.state.tool_poses, valid_steps, batch_size, num_seeds,
        relative_target=goal.tool_relative_transform_target,
        relative_target_indices=goal.idxs_tool_relative_transform_target,
        relative_criteria=(relative.config.tool_relative_transform_criteria if relative else None),
        relative_symmetric=bool(relative and relative.config.symmetric),
        goal_tool_poses=goal.link_goal_poses, goal_indices=goal.idxs_link_pose,
        tool_pose_criteria=criteria,
    )


def _inverse(quaternion: torch.Tensor) -> torch.Tensor:
    """Conjugate a normalized wxyz quaternion tensor."""
    return quaternion * quaternion.new_tensor([1.0, -1.0, -1.0, -1.0])


def _normalize(quaternion: torch.Tensor) -> torch.Tensor:
    """Normalize rotations without host-side branches for invalid padded values."""
    return quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _angle(quaternion: torch.Tensor) -> torch.Tensor:
    """Measure the shortest physical rotation angle without acos cancellation."""
    return 2.0 * torch.atan2(quaternion[..., 1:].norm(dim=-1), quaternion[..., 0].abs())


def _valid_pose(position: torch.Tensor, quaternion: torch.Tensor) -> torch.Tensor:
    """Identify finite poses with nonzero quaternion norm."""
    return (
        torch.isfinite(position).all(-1) & torch.isfinite(quaternion).all(-1)
        & (quaternion.square().sum(-1) > 0.0)
    )


@torch.no_grad()
def compute_pose_task_metrics(
    tool_poses: ToolPose,
    valid_steps: torch.Tensor,
    batch_size: int,
    num_seeds: int,
    *,
    relative_target: ToolRelativeTransformTarget | None = None,
    relative_target_indices: torch.Tensor | None = None,
    relative_criteria: dict[str, ToolRelativeTransformCriteria] | None = None,
    relative_symmetric: bool = False,
    goal_tool_poses: GoalToolPose | None = None,
    goal_indices: torch.Tensor | None = None,
    tool_pose_criteria: dict[str, ToolPoseCriteria] | None = None,
) -> PoseTaskMetrics | None:
    """Reduce raw dense errors to [batch,seeds,tools] on the input tensor device.

    Input FK is [batch*seeds,horizon,tools,3/4]. Routes select per-lane target
    groups. Pose diagnostics use single-goalset goals; time-varying references
    retain endpoint errors but cannot be interpreted as static hold/upright.
    """
    frames = tool_poses.tool_frames
    relative_frames = [
        frame for frame in frames
        if relative_target is not None and relative_criteria is not None
        and frame in relative_criteria and relative_criteria[frame].enabled
        and frame != relative_target.reference_tool_frame
    ]
    pose_criteria = {
        frame: value for frame, value in (tool_pose_criteria or {}).items()
        if bool(value.enforce_path_tolerance)
    }
    if not relative_frames and not pose_criteria:
        return None
    position, raw_quaternion = tool_poses.position, tool_poses.quaternion
    lanes, horizon, links = position.shape[:3]
    if lanes != batch_size * num_seeds or valid_steps.numel() != lanes or horizon < 1:
        log_and_raise("Pose task metrics require matching lane counts and a nonempty horizon")
    if relative_frames and relative_target.tool_frames != frames:
        log_and_raise("Pose task metrics require relative targets in FK tool order")
    counts = valid_steps.reshape(lanes).to(device=position.device, dtype=torch.long)
    count_valid = (counts > 0) & (counts <= horizon)
    samples = torch.arange(horizon, device=position.device)[None] < counts[:, None]
    terminal = (counts - 1).clamp(0, horizon - 1)
    quaternion = _normalize(raw_quaternion)
    finite = _valid_pose(position, raw_quaternion)

    def maximum(error: torch.Tensor) -> torch.Tensor:
        error = torch.nan_to_num(error, nan=torch.inf, posinf=torch.inf, neginf=torch.inf)
        reduced = torch.where(samples[..., None], error, 0.0).amax(dim=1)
        return torch.where(count_valid[:, None], reduced, torch.inf).reshape(
            batch_size, num_seeds, links
        )

    def routed(indices: torch.Tensor | None, groups: int) -> torch.Tensor:
        if indices is None:
            if groups != 1:
                log_and_raise("Pose task metrics require routes for multiple target groups")
            return torch.zeros(lanes, device=position.device, dtype=torch.long)
        return indices.reshape(lanes).to(device=position.device, dtype=torch.long)

    relative_position = relative_rotation = None
    if relative_frames:
        reference = frames.index(relative_target.reference_tool_frame)
        routes = routed(relative_target_indices, relative_target.num_target_groups)
        rotation = torch_quaternion_to_matrix(quaternion[:, :, reference].reshape(-1, 4))
        rotation = rotation.reshape(lanes, horizon, 3, 3)
        actual_position = torch.matmul(
            rotation.transpose(-1, -2)[:, :, None],
            (position - position[:, :, reference:reference + 1]).unsqueeze(-1),
        ).squeeze(-1)
        actual_quaternion = quat_multiply(
            _inverse(quaternion[:, :, reference:reference + 1]).expand_as(quaternion), quaternion,
        )
        target_position = relative_target.position[routes][:, None]
        target_quaternion = relative_target.quaternion[routes][:, None]
        good = finite & finite[:, :, reference, None]
        good = good & _valid_pose(target_position, target_quaternion)
        error_position = torch.where(
            good, (actual_position - target_position).norm(dim=-1), torch.inf
        )
        error_rotation = torch.where(good, _angle(quat_multiply(
            actual_quaternion, _inverse(_normalize(target_quaternion)).expand_as(quaternion),
        )), torch.inf)
        if relative_symmetric:
            actual_inverse_rotation = torch_quaternion_to_matrix(
                _inverse(actual_quaternion).reshape(-1, 4),
            ).reshape(lanes, horizon, links, 3, 3)
            target_inverse_rotation = torch_quaternion_to_matrix(
                _inverse(_normalize(target_quaternion)).reshape(-1, 4),
            ).reshape(lanes, 1, links, 3, 3)
            inverse_actual = -(actual_inverse_rotation @ actual_position[..., None]).squeeze(-1)
            inverse_target = -(target_inverse_rotation @ target_position[..., None]).squeeze(-1)
            inverse_error = (inverse_actual - inverse_target).norm(dim=-1)
            error_position = torch.maximum(error_position, torch.where(good, inverse_error, torch.inf))
        enabled = torch.tensor(
            [frame in relative_frames for frame in frames], device=position.device,
        )
        relative_position = maximum(torch.where(enabled, error_position, 0.0))
        relative_rotation = maximum(torch.where(enabled, error_rotation, 0.0))
        relative_position[..., ~enabled] = 0.0
        relative_rotation[..., ~enabled] = 0.0

    modes = ["disabled"] * links
    endpoint_position = endpoint_rotation = path_rotation = None
    if goal_tool_poses is not None and goal_tool_poses.num_goalset == 1:
        goal = goal_tool_poses.reorder_links(frames)
        routes = routed(goal_indices, goal.batch_size)
        goal_position = goal.position[routes, -1, :, 0]
        goal_quaternion = goal.quaternion[routes, -1, :, 0]
        goal_valid = _valid_pose(goal_position, goal_quaternion)
        goal_quaternion = _normalize(goal_quaternion)
        reference_quaternions = _normalize(goal.quaternion[routes, :, :, 0])
        error_quaternion = quat_multiply(
            quaternion, _inverse(goal_quaternion[:, None]).expand_as(quaternion),
        )
        valid = finite & goal_valid[:, None]
        lane_indices = torch.arange(lanes, device=position.device)
        endpoint_valid = valid[lane_indices, terminal] & count_valid[:, None]
        endpoint_position = torch.where(
            endpoint_valid, (position[lane_indices, terminal] - goal_position).norm(dim=-1),
            torch.inf,
        ).reshape(batch_size, num_seeds, links)
        endpoint_rotation = torch.where(
            endpoint_valid, _angle(error_quaternion[lane_indices, terminal]), torch.inf,
        ).reshape(batch_size, num_seeds, links)
        errors = torch.zeros_like(position[..., 0])
        identity = torch.eye(3, device=position.device, dtype=position.dtype)
        for index, frame in enumerate(frames):
            criterion = pose_criteria.get(frame)
            if criterion is None or not bool(criterion.path_rotation_projector.any()):
                continue
            projector = criterion.path_rotation_projector
            unit_scale = torch.allclose(criterion.path_rotation_axis_scale, identity.new_ones(3))
            full = torch.allclose(projector, identity)
            plane = (
                torch.allclose(projector, projector.T)
                and torch.allclose(projector @ projector, projector, atol=1e-5)
                and torch.allclose(projector.trace(), identity.new_tensor(2.0), atol=1e-5)
            )
            sequence = reference_quaternions[:, :, index]
            final = goal_quaternion[:, None, index].expand_as(sequence)
            sequence = torch.where(
                (sequence * final).sum(-1, keepdim=True) < 0, -sequence, sequence
            )
            constant_rotation = torch.allclose(sequence, final, rtol=0.0, atol=1e-6)
            if not unit_scale or not (full or plane) or not constant_rotation:
                modes[index] = "unsupported"
                errors[..., index] = torch.nan
                continue
            modes[index] = "hold" if full else "upright"
            if full:
                error = _angle(error_quaternion[:, :, index])
            else:
                vector = error_quaternion[:, :, index, 1:]
                if int(criterion.error_frame) == PoseErrorFrame.GOAL:
                    goal_rotation = torch_quaternion_to_matrix(goal_quaternion[:, index])
                    vector = (goal_rotation.transpose(-1, -2)[:, None] @ vector[..., None])[..., 0]
                projected = vector @ projector.T
                sine_half = projected.norm(dim=-1)
                cosine_half = torch.sqrt(
                    error_quaternion[:, :, index, 0].square()
                    + (vector - projected).square().sum(-1)
                )
                error = 2.0 * torch.atan2(sine_half, cosine_half)
            errors[..., index] = torch.where(valid[..., index], error, torch.inf)
        path_rotation = maximum(errors)
        for index, mode in enumerate(modes):
            if mode == "disabled":
                path_rotation[..., index] = 0.0
            elif mode == "unsupported":
                path_rotation[..., index] = torch.nan
    elif pose_criteria:
        modes = ["unsupported" if frame in pose_criteria else "disabled" for frame in frames]
    return PoseTaskMetrics(
        tool_frames=frames.copy(), relative_tool_frames=relative_frames,
        path_rotation_modes=modes, valid_steps=counts.reshape(batch_size, num_seeds).clone(),
        reference_tool_frame=relative_target.reference_tool_frame if relative_frames else None,
        relative_symmetric=relative_symmetric,
        max_relative_position_error=relative_position,
        max_relative_rotation_error=relative_rotation,
        terminal_position_error=endpoint_position, terminal_rotation_error=endpoint_rotation,
        max_path_rotation_error=path_rotation,
    )
