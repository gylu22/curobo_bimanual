# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Differentiable 2D center-of-mass (CoM) support-region cost."""

from __future__ import annotations

# Standard Library
from typing import TYPE_CHECKING, Optional, Sequence

# Third Party
import torch

# CuRobo
from curobo._src.cost.cost_base import BaseCost
from curobo._src.robot.dynamics.dynamics_zmp import ZmpDynamics, zmp_components
from curobo._src.robot.types.kinematics_params import KinematicsParams
from curobo._src.state.state_joint import JointState
from curobo._src.types.tool_pose import ToolPose
from curobo._src.util.logging import log_and_raise

if TYPE_CHECKING:
    from curobo._src.cost.cost_com_support_cfg import ComSupportCostCfg


class ComSupportCost(BaseCost):
    """Penalize 2D robot CoM excursion outside a convex support region.

    Supports axis-aligned boxes, arbitrary convex polygons, and link-derived support hulls
    unified via fixed-shape half-space buffers ``n_k . p <= offset_k`` for full CUDA Graph
    compatibility and smooth ``C^1`` gradients.
    """

    def __init__(
        self, config: ComSupportCostCfg, model: Optional[KinematicsParams] = None
    ) -> None:
        """Initialize fixed GPU half-space buffers from ``config``."""
        self.config: ComSupportCostCfg = config
        if config.edge_normals is None or config.edge_offsets is None or config.resolved_center is None:
            log_and_raise(
                "ComSupportCostCfg half-spaces are not initialized; "
                "call initialize_from_transition_model() first when using support_link_names"
            )
        self._normals = config.edge_normals.clone()
        self._offsets = config.edge_offsets.clone()
        self._center = config.resolved_center.clone()
        self._center_weight = config.device_cfg.to_device([config.center_weight])
        self._config_center_weight = self._center_weight.clone()
        self._support_frame_idx = config.support_frame_idx
        self._terminal_mask: Optional[torch.Tensor] = None
        self._zmp = None
        self._zmp_weight = None
        if config.zmp_weight:
            if model is None:
                log_and_raise("ZMP cost requires the rollout kinematics model")
            self._zmp = ZmpDynamics(model, config.zmp_plane_height, 0)
            self._zmp_weight = config.device_cfg.to_device([config.zmp_weight])
        super().__init__(config)

    def _init_post_config(self) -> None:
        """Initialize weight buffers and enabled state."""
        super()._init_post_config()
        if self._zmp is not None or float(self._config_center_weight.item()) > 0.0:
            self._cost_enabled = True
            if self._zmp_weight is not None:
                self._zmp_weight.fill_(self.config.zmp_weight)

    def disable_cost(self) -> None:
        """Disable CoM and ZMP terms in place."""
        if not self._cost_enabled:
            return
        self._weight *= 0.0
        self._center_weight *= 0.0
        if self._zmp_weight is not None:
            self._zmp_weight.zero_()
        self._cost_enabled = False

    def enable_cost(self) -> None:
        """Restore configured CoM and ZMP weights in place."""
        if self._cost_enabled:
            return
        self._weight.copy_(self.config.weight)
        self._center_weight.copy_(self._config_center_weight)
        if self._zmp_weight is not None:
            self._zmp_weight.fill_(self.config.zmp_weight)
        has_active_weight = (
            float(torch.sum(self._weight).item()) > 0.0
            or float(self._center_weight.item()) > 0.0
        )
        self._cost_enabled = has_active_weight or self._zmp is not None

    def setup_batch_tensors(self, batch_size: int, horizon: int) -> None:
        """Allocate fixed terminal mask buffer when batch size or horizon changes."""
        if batch_size != self._batch_size or horizon != self._horizon:
            if self.config.only_terminal_cost:
                mask = torch.zeros(
                    (1, horizon, 1),
                    device=self.device_cfg.device,
                    dtype=self.device_cfg.dtype,
                )
                mask[:, -1, :] = 1.0
                self._terminal_mask = mask
            else:
                self._terminal_mask = None
        super().setup_batch_tensors(batch_size, horizon)

    def _project_com_2d(
        self,
        robot_com: torch.Tensor,
        tool_poses: Optional[ToolPose] = None,
    ) -> torch.Tensor:
        """Extract 2D CoM ``[batch, horizon, 2]`` in the configured support frame."""
        if self._support_frame_idx < 0:
            return robot_com[..., :2]

        if tool_poses is None:
            log_and_raise(
                "ComSupportCost with support_frame requires tool_poses in forward()"
            )
        frame_pos = tool_poses.position[:, :, self._support_frame_idx, :]
        frame_quat = tool_poses.quaternion[:, :, self._support_frame_idx, :]
        rel = robot_com[..., :3] - frame_pos
        q_w = frame_quat[..., 0:1]
        q_xyz = -frame_quat[..., 1:4]
        t = 2.0 * torch.cross(q_xyz, rel, dim=-1)
        com_local = rel + q_w * t + torch.cross(q_xyz, t, dim=-1)
        return com_local[..., :2]

    def compute_signed_distance(
        self,
        robot_com: torch.Tensor,
        tool_poses: Optional[ToolPose] = None,
    ) -> torch.Tensor:
        """Return max half-space signed distance ``[batch, horizon]`` (``<= 0`` inside)."""
        com_2d = self._project_com_2d(robot_com, tool_poses=tool_poses)
        signed_edges = torch.matmul(com_2d, self._normals.T) - self._offsets
        return signed_edges.amax(dim=-1)

    def _zmp_cost(self, state: JointState) -> torch.Tensor:
        """Squared overturning moments normalized by robot weight, including payload."""
        wrench = self._zmp.wrench(state)
        # Multiply the ZMP half-space inequalities by Fz before evaluation.
        # This stays finite near loss of contact. The guard checks Fz separately.
        xy_force, fz = zmp_components(wrench, self._zmp.height)
        offsets = self._offsets - self.config.zmp_activation_distance
        residual = xy_force @ self._normals.T - fz.unsqueeze(-1) * offsets
        weight = self._zmp.model.link_masses_com[:, 3].sum() * 9.81
        violation = residual.clamp_min(0) / weight.clamp_min(1e-6)
        return self._zmp_weight * violation.square().sum(dim=-1, keepdim=True)

    def forward(
        self,
        robot_com: torch.Tensor,
        tool_poses: Optional[ToolPose] = None,
        joint_state: Optional[JointState] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Evaluate CoM support-region cost with shape ``[batch, horizon, 1]``.

        Args:
            robot_com: Robot center of mass ``[batch, horizon, 4]`` (``x, y, z, mass``)
                or ``[batch, horizon, 3]``.
            tool_poses: Optional link poses required only when ``support_frame`` is set.
            joint_state: Ordered q, qd and qdd samples for the optional ZMP cost.
            kwargs: Ignored rollout data accepted for cost-manager compatibility.

        Returns:
            Cost tensor of shape ``[batch, horizon, 1]``.
        """
        if robot_com is None:
            log_and_raise(
                "ComSupportCost received robot_com=None; ensure compute_com=True on kinematics"
            )
        if robot_com.ndim != 3 or robot_com.shape[-1] < 2:
            log_and_raise(
                f"robot_com must have shape [batch, horizon, >=2], got {tuple(robot_com.shape)}"
            )

        com_2d = self._project_com_2d(robot_com, tool_poses=tool_poses)
        signed_edges = torch.matmul(com_2d, self._normals.T) - self._offsets
        edge_violations = torch.clamp(signed_edges, min=0.0)

        if self.config.convert_to_binary:
            is_violated = (edge_violations.amax(dim=-1, keepdim=True) > 0.0).to(
                dtype=com_2d.dtype
            )
            cost = self._weight * is_violated
        else:
            boundary_sq = torch.sum(edge_violations * edge_violations, dim=-1, keepdim=True)
            center_delta = com_2d - self._center
            center_sq = torch.sum(center_delta * center_delta, dim=-1, keepdim=True)
            cost = self._weight * boundary_sq + self._center_weight * center_sq

        if self._zmp is not None and self.enabled:
            if joint_state is None:
                log_and_raise("ZMP cost requires joint state samples")
            cost = cost + self._zmp_cost(joint_state)
        if self._terminal_mask is not None:
            cost = cost * self._terminal_mask
        return cost

    def update_support_bounds(
        self,
        bounds: Sequence[float],
        margin: Optional[float] = None,
        center: Optional[Sequence[float]] = None,
        center_weight: Optional[float] = None,
    ) -> None:
        """Update axis-aligned support bounds in-place without changing GPU buffer addresses."""
        from curobo._src.cost.cost_com_support_cfg import compute_box_halfspaces

        if self._normals.shape[0] != 4:
            log_and_raise(
                "update_support_bounds requires a 4-edge box support buffer, "
                f"but this cost was initialized with {self._normals.shape[0]} edges"
            )
        use_margin = self.config.margin if margin is None else float(margin)
        normals, offsets, centroid = compute_box_halfspaces(bounds, margin=use_margin)
        self._copy_halfspaces(normals, offsets, center if center is not None else centroid)
        self.config.support_bounds = [float(v) for v in bounds]
        self.config.margin = use_margin
        if center_weight is not None:
            self.update_center_weight(center_weight)

    def update_support_polygon(
        self,
        vertices: Sequence[Sequence[float]],
        margin: Optional[float] = None,
        center: Optional[Sequence[float]] = None,
        center_weight: Optional[float] = None,
    ) -> None:
        """Update convex polygon half-spaces in-place when edge count matches fixed capacity."""
        from curobo._src.cost.cost_com_support_cfg import compute_polygon_halfspaces

        use_margin = self.config.margin if margin is None else float(margin)
        normals, offsets, centroid = compute_polygon_halfspaces(vertices, margin=use_margin)
        if len(normals) != self._normals.shape[0]:
            log_and_raise(
                f"update_support_polygon edge count mismatch: expected {self._normals.shape[0]} "
                f"for CUDA-graph-safe in-place update, got {len(normals)}"
            )
        self._copy_halfspaces(normals, offsets, center if center is not None else centroid)
        self.config.margin = use_margin
        if center_weight is not None:
            self.update_center_weight(center_weight)

    def update_center_weight(self, center_weight: float) -> None:
        """Update soft centering weight in-place without changing tensor addresses."""
        val = float(center_weight)
        if val < 0.0:
            log_and_raise(f"center_weight must be nonnegative, got {val}")
        if self.config.convert_to_binary and val > 0.0:
            log_and_raise("Cannot set center_weight > 0 when convert_to_binary=True")
        self.config.center_weight = val
        self._config_center_weight.fill_(val)
        if self._cost_enabled:
            self._center_weight.fill_(val)

    def _copy_halfspaces(
        self,
        normals: Sequence[Sequence[float]],
        offsets: Sequence[float],
        center: Sequence[float],
    ) -> None:
        """Copy validated half-spaces and center into pre-allocated device buffers."""
        self._normals.copy_(self.device_cfg.to_device(normals))
        self._offsets.copy_(self.device_cfg.to_device(offsets))
        self._center.copy_(self.device_cfg.to_device([float(center[0]), float(center[1])]))
