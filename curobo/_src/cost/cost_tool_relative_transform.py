# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cost for transforms relative to one moving tool frame."""

from __future__ import annotations

# Standard Library
from typing import TYPE_CHECKING, Dict, Tuple

# Third Party
import torch

# CuRobo
from curobo._src.geom.transform import torch_quaternion_to_matrix
from curobo._src.cost.cost_base import BaseCost
from curobo._src.cost.criteria_tool_relative_transform import (
    StackedToolRelativeTransformCriteria,
    ToolRelativeTransformCriteria,
)
from curobo._src.cost.wp_tool_relative_transform import ToolRelativeTransformDistance
from curobo._src.types.target_tool_relative_transform import ToolRelativeTransformTarget
from curobo._src.types.tool_pose import ToolPose
from curobo._src.util.logging import log_and_raise

if TYPE_CHECKING:
    # CuRobo
    from curobo._src.cost.cost_tool_relative_transform_cfg import ToolRelativeTransformCostCfg


class ToolRelativeTransformCost(BaseCost):
    """Evaluate a fixed one-reference group of relative tool transforms."""

    def __init__(self, config: ToolRelativeTransformCostCfg) -> None:
        """Initialize fixed topology and device-resident criteria buffers."""
        if config.tool_frames is None or config.reference_tool_frame is None:
            log_and_raise(
                "ToolRelativeTransformCost requires configured tool_frames and "
                "reference_tool_frame"
            )
        self.config = config
        self.tool_frames = config.tool_frames.copy()
        self.num_links = len(self.tool_frames)
        self.reference_tool_frame = config.reference_tool_frame
        self.reference_link_index = config.reference_link_index
        self._reference_counts = None
        self._stacked_criteria = StackedToolRelativeTransformCriteria.from_criteria(
            config.tool_relative_transform_criteria
        )
        self._reverse_cost = None
        if config.symmetric:
            other = next(frame for frame in self.tool_frames if frame != self.reference_tool_frame)
            reverse_config = config.clone()
            reverse_config.symmetric = False
            reverse_config.reference_tool_frame = other
            reverse_config.tool_relative_transform_criteria = {
                self.reference_tool_frame: config.tool_relative_transform_criteria[other].clone(),
                other: ToolRelativeTransformCriteria.disabled(device_cfg=config.device_cfg),
            }
            reverse_config.set_tool_frames(self.tool_frames)
            self._validate_symmetric_criteria(config.tool_relative_transform_criteria)
            self._reverse_cost = ToolRelativeTransformCost(reverse_config)
        super().__init__(config)
        if self._reverse_cost is not None:
            self._reverse_cost._weight = self._weight

    def setup_batch_tensors(self, batch_size: int, horizon: int, **kwargs: object) -> None:
        """Allocate reusable output and fused-gradient buffers."""
        if batch_size != self._batch_size or horizon != self._horizon:
            output_shape = (batch_size, horizon, self.num_links)
            tensor_kwargs = {
                "device": self.device_cfg.device,
                "dtype": torch.float32,
            }
            self._out_cost = torch.zeros(output_shape, **tensor_kwargs)
            self._out_position_distance = torch.zeros(output_shape, **tensor_kwargs)
            self._out_rotation_distance = torch.zeros(output_shape, **tensor_kwargs)
            self._out_position_gradient = torch.zeros((*output_shape, 3), **tensor_kwargs)
            self._out_rotation_gradient = torch.zeros((*output_shape, 4), **tensor_kwargs)
            self._sample_indices = torch.arange(horizon, device=self.device_cfg.device)[None, :]
        if self._reverse_cost is not None:
            self._reverse_cost.setup_batch_tensors(batch_size, horizon)
        super().setup_batch_tensors(batch_size, horizon)

    def forward(
        self,
        current_tool_poses: ToolPose,
        tool_relative_transform_target: ToolRelativeTransformTarget,
        idxs_tool_relative_transform_target: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate aligned relative targets for the selected batch groups."""
        target = tool_relative_transform_target
        if current_tool_poses.tool_frames != self.tool_frames:
            log_and_raise("current_tool_poses tool_frames must match the cost's fixed tool_frames")
        if target.tool_frames != self.tool_frames:
            log_and_raise("target tool_frames must match the cost's fixed tool_frames")
        if target.reference_tool_frame != self.reference_tool_frame:
            log_and_raise(
                "target reference_tool_frame must match the cost's fixed "
                f"reference_tool_frame: {target.reference_tool_frame!r} != "
                f"{self.reference_tool_frame!r}"
            )
        if target.device != self.device_cfg.device or target.dtype != torch.float32:
            log_and_raise(
                "target tensors must use the cost device and float32 dtype: "
                f"got {target.device} and {target.dtype}"
            )
        batch_size, horizon = current_tool_poses.position.shape[:2]
        if batch_size != self._batch_size or horizon != self._horizon:
            log_and_raise(
                "setup_batch_tensors must be called with the current batch size and horizon "
                "before forward"
            )

        result = ToolRelativeTransformDistance.apply(
            current_tool_poses.position,
            current_tool_poses.quaternion,
            target.position,
            target.quaternion,
            idxs_tool_relative_transform_target,
            self._weight,
            self._stacked_criteria.position_projector,
            self._stacked_criteria.rotation_projector,
            self._stacked_criteria.position_axis_scale,
            self._stacked_criteria.rotation_axis_scale,
            self._stacked_criteria.tolerance,
            self._stacked_criteria.relation_enabled,
            self._out_cost,
            self._out_position_distance,
            self._out_rotation_distance,
            self._out_position_gradient,
            self._out_rotation_gradient,
            self.reference_link_index,
        )

        if self._reverse_cost is None:
            return result
        # Original input has already been validated. Build reverse target tensors
        # without dataclass value checks or host synchronization inside capture.
        other = 1 - self.reference_link_index
        quaternion = target.quaternion[:, other]
        quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True)
        inverse = torch.cat((quaternion[:, :1], -quaternion[:, 1:]), dim=-1)
        rotation = torch_quaternion_to_matrix(inverse)
        position = -(rotation @ target.position[:, other, :, None]).squeeze(-1)
        identity = torch.cat((torch.ones_like(inverse[:, :1]), torch.zeros_like(inverse[:, 1:])), -1)
        reverse = object.__new__(ToolRelativeTransformTarget)
        reverse.reference_tool_frame = self.tool_frames[other]
        reverse.tool_frames = self.tool_frames
        reverse.position = torch.stack(
            (position, torch.zeros_like(position)) if other == 1 else
            (torch.zeros_like(position), position), dim=1,
        )
        reverse.quaternion = torch.stack(
            (inverse, identity) if other == 1 else (identity, inverse), dim=1,
        )
        backward = self._reverse_cost.forward(
            current_tool_poses, reverse, idxs_tool_relative_transform_target,
        )
        # Map reverse relation output to the same follower slot as the forward one.
        return (result[0] + backward[0].flip(-1),
                torch.maximum(result[1], backward[1].flip(-1)),
                torch.maximum(result[2], backward[2].flip(-1)))

    def _validate_symmetric_criteria(
        self, criteria: Dict[str, ToolRelativeTransformCriteria],
    ) -> None:
        """Restrict inverse-frame interpretation to full, unit-scaled rigid residuals."""
        if not self.config.symmetric:
            return
        for value in criteria.values():
            if not value.enabled:
                continue
            identity = torch.eye(3, device=self.config.device_cfg.device, dtype=torch.float32)
            if not (torch.equal(value.position_projector, identity)
                    and torch.equal(value.rotation_projector, identity)
                    and bool((value.position_axis_scale == 1).all())
                    and bool((value.rotation_axis_scale == 1).all())):
                log_and_raise("Symmetric relative criteria require full unit-scaled rigid transforms")

    def set_reference_samples(
        self, progress: torch.Tensor, valid_steps: torch.Tensor, padding: int
    ) -> None:
        """Bind ``[batch]`` valid sample counts for dense trajectory validation."""
        self._reference_counts = valid_steps

    def get_path_feasibility(
        self,
        position_error: torch.Tensor,
        rotation_error: torch.Tensor,
        current_tool_poses: ToolPose,
    ) -> torch.Tensor:
        """Return ``[batch,horizon]`` validity of enabled relative deadbands.

        The kernel reports zero distance inside each configured deadband.
        Padding and disabled relations do not affect acceptance.
        """
        if not self.config.enforce_path_tolerance:
            return torch.ones_like(position_error[..., 0], dtype=torch.bool)
        active = self._stacked_criteria.relation_enabled != 0
        finite = torch.isfinite(current_tool_poses.position).all(dim=-1)
        finite = finite & torch.isfinite(current_tool_poses.quaternion).all(dim=-1)
        finite = finite & (current_tool_poses.quaternion.square().sum(dim=-1) > 0.0)
        finite = finite & finite[..., self.reference_link_index, None]
        valid = finite & torch.isfinite(position_error) & torch.isfinite(rotation_error)
        valid = valid & (position_error == 0.0) & (rotation_error == 0.0)
        valid = (valid | ~active).all(dim=-1)
        if self._reference_counts is not None:
            valid = valid | (self._sample_indices >= self._reference_counts[:, None])
        return valid

    def update_tool_relative_transform_criteria(
        self,
        tool_relative_transform_criteria: Dict[str, ToolRelativeTransformCriteria],
    ) -> None:
        """Update selected relation criteria in existing device buffers."""
        reference_criterion = tool_relative_transform_criteria.get(self.reference_tool_frame)
        if reference_criterion is not None and reference_criterion.enabled:
            log_and_raise("The reference slot must remain disabled")
        self._validate_symmetric_criteria(tool_relative_transform_criteria)
        if self._reverse_cost is not None:
            other = self._reverse_cost.reference_tool_frame
            if other in tool_relative_transform_criteria:
                self._reverse_cost.update_tool_relative_transform_criteria({
                    self.reference_tool_frame: tool_relative_transform_criteria[other],
                })
        self._stacked_criteria.update_criteria(tool_relative_transform_criteria)
        for frame, criteria in tool_relative_transform_criteria.items():
            self.config.tool_relative_transform_criteria[frame].copy_(criteria)
