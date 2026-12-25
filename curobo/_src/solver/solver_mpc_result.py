# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

# Standard Library
from dataclasses import dataclass
from enum import Enum, IntFlag, auto
from typing import Optional

import torch

# CuRobo
from curobo._src.solver.solver_base_result import BaseSolverResult
from curobo._src.state.state_joint import JointState
from curobo._src.state.state_robot import RobotState
from curobo._src.types.metrics_pose_task import PoseTaskMetrics


class MPCStatus(str, Enum):
    """Controller decision for the returned command window."""

    TRACKING = "tracking"
    DECELERATING = "decelerating"
    STOP_REQUIRED = "stop_required"
    RECOVERING = "recovering"


class MPCFailureReason(IntFlag):
    """Combined reasons for rejecting motion across the batch."""

    NONE = 0
    INVALID_STATE = auto()
    WORLD_COLLISION = auto()
    SELF_COLLISION = auto()
    JOINT_LIMIT = auto()
    RELATIVE_POSE = auto()
    TOOL_POSE_PATH = auto()
    COM_SUPPORT = auto()
    ZMP_SUPPORT = auto()
    OTHER_CONSTRAINT = auto()
    TIMEOUT = auto()


@dataclass
class MPCSolverResult(BaseSolverResult):
    """Result specific to the MPC solver."""

    next_action: Optional[JointState] = None
    action_sequence: Optional[JointState] = None
    full_action_sequence: Optional[JointState] = None
    robot_state_sequence: Optional[RobotState] = None
    action_buffer: Optional[torch.Tensor] = None
    action_dt: Optional[float] = None
    #: Raw physical relative/path errors when carry task constraints are active.
    pose_task_metrics: Optional[PoseTaskMetrics] = None
    #: The controller must stop independently. No validated motion is available.
    stop_required: bool = False
    #: The guard rejected the optimized command. Check stop_required before execution.
    deceleration_triggered: bool = False
    #: True when consecutive safety-guard triggers invoked an automatic RRT reseed.
    graph_reseed_triggered: bool = False
    #: Clearance to the margin-adjusted support edges in meters [batch, horizon].
    #: Positive inside, negative outside. None without an active support constraint.
    com_support_clearance: Optional[torch.Tensor] = None

    #: Signed ZMP clearance [batch, horizon] in meters, positive inside the support region.
    zmp_support_clearance: Optional[torch.Tensor] = None

    #: Decision shared by all commands from this solve.
    status: MPCStatus = MPCStatus.TRACKING
    #: Rejected optimizer checks and, on stop, failed braking checks.
    failure_reasons: MPCFailureReason = MPCFailureReason.NONE
    #: First-sample goal tolerance checks [batch], independent of feasibility.
    goal_converged: Optional[torch.Tensor] = None

    #: Consecutive late requests, reset by an on-time request or robot reset.
    consecutive_timeouts: int = 0

    @property
    def command_valid(self) -> bool:
        """Whether the configured policy offers a command for this tick."""
        return not self.stop_required and (
            self.next_action is not None or self.action_sequence is not None
        )

    def clone(self) -> MPCSolverResult:
        """Copy the command, diagnostics and guard decision."""
        base_clone = super().clone()
        return MPCSolverResult(
            success=base_clone.success,
            status=self.status,
            consecutive_timeouts=self.consecutive_timeouts,
            failure_reasons=self.failure_reasons,
            goal_converged=self.goal_converged.clone() if self.goal_converged is not None else None,
            solution=base_clone.solution,
            js_solution=base_clone.js_solution,
            position_error=base_clone.position_error,
            rotation_error=base_clone.rotation_error,
            cspace_error=base_clone.cspace_error,
            goalset_index=base_clone.goalset_index,
            solve_time=base_clone.solve_time,
            total_time=base_clone.total_time,
            debug_info=base_clone.debug_info,
            optimized_seeds=base_clone.optimized_seeds,
            metrics=base_clone.metrics,
            position_tolerance=base_clone.position_tolerance,
            orientation_tolerance=base_clone.orientation_tolerance,
            seed_rank=base_clone.seed_rank,
            seed_cost=base_clone.seed_cost,
            batch_size=base_clone.batch_size,
            num_seeds=base_clone.num_seeds,
            total_cost_reshaped=base_clone.total_cost_reshaped,
            solution_state=base_clone.solution_state,
            feasible=base_clone.feasible,
            next_action=self.next_action.clone() if self.next_action is not None else None,
            action_sequence=(
                self.action_sequence.clone() if self.action_sequence is not None else None
            ),
            full_action_sequence=(
                self.full_action_sequence.clone()
                if self.full_action_sequence is not None
                else None
            ),
            robot_state_sequence=(
                self.robot_state_sequence.clone()
                if self.robot_state_sequence is not None
                else None
            ),
            action_buffer=(
                self.action_buffer.clone() if self.action_buffer is not None else None
            ),
            action_dt=self.action_dt,
            pose_task_metrics=(
                self.pose_task_metrics.clone() if self.pose_task_metrics is not None else None
            ),
            stop_required=self.stop_required,
            deceleration_triggered=self.deceleration_triggered,
            graph_reseed_triggered=self.graph_reseed_triggered,
            zmp_support_clearance=(
                self.zmp_support_clearance.clone() if self.zmp_support_clearance is not None else None
            ),
            com_support_clearance=(
                self.com_support_clearance.clone() if self.com_support_clearance is not None else None
            ),
        )

