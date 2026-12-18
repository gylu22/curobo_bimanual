# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose rigid two-tool constraints into the standard motion planner factory."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite, pi
from typing import Any, Literal

from curobo._src.cost.cost_com_support_cfg import (
    compute_box_halfspaces,
    compute_polygon_halfspaces,
)
from curobo._src.cost.criteria_tool_relative_transform import ToolRelativeTransformCriteria
from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
from curobo._src.motion.motion_planner_cfg import MotionPlannerCfg
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.robot import RobotCfg
from curobo._src.util.config_io import load_yaml
from curobo._src.util.logging import log_and_raise
from curobo.content import get_task_configs_path


@dataclass(frozen=True)
class BimanualCarryCfg:
    """Rigid two-tool path policy; all external poses use the planning base frame."""

    #: Exactly two configured TCP frame names, independent of arm naming or joint order.
    tool_frames: tuple[str, str]
    #: Moving reference TCP; None selects the first entry in tool_frames.
    reference_tool_frame: str | None = None
    #: Free assembly rotation, fixed attitude, or rotation about a planning-frame axis.
    orientation_policy: Literal["free", "hold", "upright"] = "free"
    #: Allowed planning-frame rotation axis for upright, not a TCP-local object axis.
    upright_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    #: Relative translation path tolerance in meters, checked on the final trajectory.
    position_tolerance: float = 0.003
    #: Relative and constrained attitude tolerance in radians.
    orientation_tolerance: float = 0.02
    #: Enforce forward and inverse relative residuals for reference-hand parity.
    symmetric: bool = True
    #: Optimizer deadband as a fraction of final acceptance tolerances.
    optimization_tolerance_scale: float = 0.6
    #: Optional independent TCP endpoint tolerance; None follows the scaled position tolerance.
    terminal_position_tolerance: float | None = None
    #: Optional fixed planning-XY support rectangle [xmin,xmax,ymin,ymax], meters.
    support_bounds: tuple[float, float, float, float] | None = None
    #: Optional planning-XY points defining the convex support hull; exclusive with bounds.
    support_polygon: tuple[tuple[float, float], ...] | None = None
    #: Nonnegative inward margin in meters; CoM is disabled when no region is supplied.
    support_margin: float = 0.0

    def __post_init__(self) -> None:
        """Validate frame names, physical tolerances and the fixed path policy."""
        if (
            not isinstance(self.tool_frames, tuple)
            or len(self.tool_frames) != 2
            or any(not isinstance(name, str) or not name.strip() for name in self.tool_frames)
            or len(set(self.tool_frames)) != 2
        ):
            log_and_raise("Bimanual carry requires exactly two distinct tool frames")
        if self.reference_tool_frame is None:
            object.__setattr__(self, "reference_tool_frame", self.tool_frames[0])
        if self.reference_tool_frame not in self.tool_frames:
            log_and_raise("Carry reference_tool_frame must be one of tool_frames")
        if self.orientation_policy not in ("free", "hold", "upright"):
            log_and_raise("Carry orientation_policy must be free, hold or upright")
        if not isfinite(self.position_tolerance) or self.position_tolerance <= 0.0:
            log_and_raise("Carry position_tolerance must be finite and positive")
        if not isfinite(self.orientation_tolerance) or not 0.0 < self.orientation_tolerance <= pi:
            log_and_raise("Carry orientation_tolerance must be in (0, pi] radians")
        if not isfinite(self.optimization_tolerance_scale) or not (
            0.0 < self.optimization_tolerance_scale <= 1.0
        ):
            log_and_raise("Carry optimization_tolerance_scale must be in (0, 1]")
        if (
            len(self.upright_axis) != 3
            or not all(isfinite(value) for value in self.upright_axis)
            or sum(value * value for value in self.upright_axis) <= 1.0e-16
        ):
            log_and_raise("Carry upright_axis must be a finite nonzero 3D vector")
        if not isinstance(self.symmetric, bool):
            log_and_raise("Carry symmetric must be a boolean")
        if self.terminal_position_tolerance is not None and (
            not isfinite(self.terminal_position_tolerance)
            or self.terminal_position_tolerance <= 0.0
        ):
            log_and_raise("Carry terminal_position_tolerance must be finite and positive")
        if not isfinite(self.support_margin) or self.support_margin < 0.0:
            log_and_raise("Carry support_margin must be finite and nonnegative")
        if self.support_bounds is not None and self.support_polygon is not None:
            log_and_raise("Carry support_bounds and support_polygon are mutually exclusive")
        if self.support_bounds is not None:
            compute_box_halfspaces(self.support_bounds, self.support_margin)
        if self.support_polygon is not None:
            compute_polygon_halfspaces(self.support_polygon, self.support_margin)

    def create_planner_cfg(
        self, robot: str | dict[str, Any] | RobotCfg, **planner_options: Any
    ) -> MotionPlannerCfg:
        """Create once, then construct/warm/reuse a standard MotionPlanner.

        Scene, collision, device, timing and sizing options are forwarded to
        MotionPlannerCfg.create. Task rollout overrides and non-RRT graph search
        are rejected. This single-problem policy does not attach geometry or
        change payload inertials. It requires a model with these two tool frames.
        """
        self.__post_init__()
        owned = {
            "ik_optimizer_configs", "trajopt_optimizer_configs", "metrics_rollout",
            "graph_planner_rollout", "ik_metrics_rollout", "trajopt_metrics_rollout",
        }
        if owned.intersection(planner_options):
            log_and_raise(
                "BimanualCarryCfg owns task rollout options; use MotionPlannerCfg for custom tasks"
            )
        if planner_options.get("graph_planner_algorithm", "rrt") != "rrt":
            log_and_raise("Bimanual carry requires graph_planner_algorithm='rrt'")
        if (
            planner_options.get("max_batch_size", 1) != 1
            or planner_options.get("multi_env", False)
        ):
            log_and_raise("Bimanual carry supports a single planning problem")
        device = planner_options.get("device_cfg", DeviceCfg())
        root = get_task_configs_path()
        ik = load_yaml(str(root / "ik/lbfgs_ik.yml"))
        trajopt = load_yaml(str(root / "trajopt/lbfgs_bspline_trajopt.yml"))
        metrics = load_yaml(str(root / "metrics_base.yml"))
        follower = next(name for name in self.tool_frames if name != self.reference_tool_frame)

        def relative(scale: float, weight: list[float]) -> dict[str, Any]:
            return {
                "weight": weight, "reference_tool_frame": self.reference_tool_frame,
                "symmetric": self.symmetric, "enforce_path_tolerance": True,
                "tool_relative_transform_criteria": {
                    follower: ToolRelativeTransformCriteria.rigid(
                        position_tolerance=self.position_tolerance * scale,
                        orientation_tolerance=self.orientation_tolerance * scale,
                        device_cfg=device,
                    ),
                },
            }

        def pose(scale: float) -> dict[str, ToolPoseCriteria]:
            if self.orientation_policy == "free":
                return {}
            return {self.reference_tool_frame: ToolPoseCriteria.hold_orientation(
                position_tolerance=(
                    self.terminal_position_tolerance
                    if self.terminal_position_tolerance is not None
                    else self.position_tolerance * scale
                ),
                orientation_tolerance=self.orientation_tolerance * scale,
                free_rotation_axis=(
                    self.upright_axis if self.orientation_policy == "upright" else None
                ),
                device_cfg=device,
            )}

        for task, weight in ((ik, [10000.0, 1000.0]), (trajopt, [1000000.0, 100000.0])):
            cost = task["rollout"]["cost_cfg"]
            cost["tool_relative_transform_cfg"] = relative(
                self.optimization_tolerance_scale, weight
            )
            cost["tool_pose_cfg"]["tool_pose_criteria"] = pose(self.optimization_tolerance_scale)
        for role in ("constraint_cfg", "convergence_cfg"):
            metrics["rollout"][role]["tool_relative_transform_cfg"] = relative(
                1.0, [10000.0, 1000.0]
            )
        metrics["rollout"]["convergence_cfg"]["tool_pose_cfg"]["tool_pose_criteria"] = pose(1.0)
        graph = deepcopy(metrics)
        if self.orientation_policy != "free":
            graph["rollout"]["constraint_cfg"]["tool_pose_cfg"] = {
                "weight": [10000.0, 10000.0], "tool_pose_criteria": pose(1.0),
            }
        region: dict[str, Any] = {"margin": self.support_margin}
        if self.support_bounds is not None:
            region["support_bounds"] = list(self.support_bounds)
        elif self.support_polygon is not None:
            region["support_polygon"] = [list(point) for point in self.support_polygon]
        if self.support_bounds is not None or self.support_polygon is not None:
            for task, weight, center_weight in (
                (ik, 500000.0, 200.0), (trajopt, 5000000.0, 1000.0),
            ):
                task["rollout"]["cost_cfg"]["com_support_cfg"] = {
                    **deepcopy(region), "weight": weight, "center_weight": center_weight,
                }
            metrics["rollout"]["constraint_cfg"]["com_support_cfg"] = {
                **deepcopy(region), "weight": 5000.0, "center_weight": 0.0,
                "convert_to_binary": True,
            }
            # Smooth projection needs gradients; final acceptance remains binary.
            graph["rollout"]["constraint_cfg"]["com_support_cfg"] = {
                **deepcopy(region), "weight": 5000000.0, "center_weight": 0.0,
                "convert_to_binary": False,
            }
        # Favor faithful geometric fitting over aggressive corner-cutting on tight
        # closed-chain RRT paths; TrajOpt and TimeOpt handle downstream smoothing/timing.
        options = {
            "graph_planner_algorithm": "rrt",
            "num_knots": 24,
            "graph_seed_acceleration_regularization": 0.01,
            "graph_seed_timing_regularization": 0.0,
            "graph_seed_irls_iterations": 1,
            **planner_options,
        }
        return MotionPlannerCfg.create(
            robot=robot, ik_optimizer_configs=[ik], trajopt_optimizer_configs=[trajopt],
            metrics_rollout=metrics, graph_planner_rollout=graph, **options,
        )
