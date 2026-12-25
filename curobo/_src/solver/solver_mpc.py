# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MPCSolver - Model Predictive Control solver for reaching targets in Cartesian and Joint space."""

from __future__ import annotations

# Standard Library
from contextlib import contextmanager
import math
import time
from typing import Dict, Iterator, List, Optional, Tuple, Union

# Third Party
import torch

from curobo._src import runtime
from curobo._src.collision.attachment_manager import AttachmentManager
from curobo._src.cost.criteria_tool_relative_transform import ToolRelativeTransformCriteria
from curobo._src.cost.criteria_tool_velocity_limit import ToolVelocityLimitCriteria

# CuRobo
from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
from curobo._src.geom.collision.collision_scene import SceneCollision
from curobo._src.geom.types import SceneCfg
from curobo._src.graph_planner.rrt import (
    BiRRTPlanner,
    RRTPlannerResources,
)
from curobo._src.motion.motion_payload import (
    ScenePayload,
    scoped_attached_payload,
    scoped_scene_payload,
)
from curobo._src.motion.validation_pose_task import PoseTaskValidator
from curobo._src.robot.dynamics.dynamics_zmp import ZmpDynamics
from curobo._src.rollout.goal_registry import GoalRegistry
from curobo._src.rollout.metrics import RolloutMetrics
from curobo._src.solver.guard_mpc import braking_sequence, scene_window_valid
from curobo._src.solver.metrics_pose_task import (
    PoseTaskLayout,
    RelativeErrorGraph,
    summarize_rollout_pose_task,
)
from curobo._src.solver.solve_mode import SolveMode
from curobo._src.solver.solve_state import SolveState
from curobo._src.solver.solver_core import SolverCore
from curobo._src.solver.solver_ik import IKSolver
from curobo._src.solver.solver_ik_cfg import IKSolverCfg
from curobo._src.solver.solver_mpc_cfg import MPCSolverCfg
from curobo._src.solver.solver_mpc_result import MPCFailureReason, MPCSolverResult, MPCStatus
from curobo._src.state.state_joint import JointState
from curobo._src.trajectory.trajectory_execution_manager import TrajectoryExecutionManager
from curobo._src.trajectory.trajectory_interpolation import TrajInterpolationType
from curobo._src.trajectory.trajectory_seed_fitter import (
    BSplineTimeOptimalSeedFitter,
)
from curobo._src.types.control_space import ControlSpace
from curobo._src.types.target_tool_relative_transform import ToolRelativeTransformTarget
from curobo._src.types.tool_pose import GoalToolPose, ToolPose
from curobo._src.util.cuda_event_timer import CudaEventTimer
from curobo._src.util.logging import log_and_raise, log_info


class MPCSolver:
    """Implements model predictive control for reaching targets in Cartesian and Joint space."""

    def __init__(
        self,
        config: MPCSolverCfg,
        scene_collision_checker: Optional[SceneCollision] = None,
    ) -> None:
        self.config = config
        self.core = SolverCore(config.core_cfg, scene_collision_checker)

        # Trajectory execution manager
        command_start_idx = 0
        transition_cfg = self.config.metrics_rollout_config.transition_model_cfg
        if (
            transition_cfg is not None
            and transition_cfg.control_space in ControlSpace.bspline_types()
        ):
            command_start_idx = self.config.interpolation_steps
        self.trajectory_execution_manager = TrajectoryExecutionManager(
            self.config.interpolation_steps,
            command_start_idx=command_start_idx,
        )

        self._mpc_setup_complete = False
        self._mpc_initialized = False
        self._mpc_warm_start_available = False
        self._goal_tool_poses = None
        self._carry_start: Optional[JointState] = None
        self._zmp = None
        self._checked_zmp: Optional[tuple[RolloutMetrics, torch.Tensor]] = None
        if config.zmp_plane_height is not None:
            if not config.require_relative_target or not config.enable_safety_guard:
                log_and_raise("ZMP requires guarded bimanual carry MPC")
            self._zmp = ZmpDynamics(
                self.kinematics.kinematics_config, config.zmp_plane_height, self.horizon
            )
        self._carry_validator = (
            PoseTaskValidator(self.metrics_rollout) if config.require_relative_target else None
        )
        self._stop_required = False
        self._consecutive_timeouts = 0
        self._next_command_due: Optional[float] = None
        self._failure_reasons = MPCFailureReason.NONE
        self._guard_checks: list[tuple[MPCFailureReason, torch.Tensor]] = []
        self._recovering = False
        self._relative_graph = RelativeErrorGraph() if config.use_cuda_graph else None
        self._debug = False
        self._debug_counter = 0

        # Create IKSolver for computing IK solutions when updating goal poses
        use_graph_ik = config.rrt_graph_planner_config is not None
        ik_solver_cfg = IKSolverCfg.create(
            robot=config.robot_config,
            scene_model=None,
            num_seeds=1,
            seed_solver_num_seeds=1,
            position_tolerance=config.position_tolerance,
            orientation_tolerance=config.orientation_tolerance,
            use_cuda_graph=config.use_cuda_graph,
            random_seed=config.random_seed,
            optimizer_collision_activation_distance=config.optimizer_collision_activation_distance,
            device_cfg=config.device_cfg,
            self_collision_check=config.self_collision_check,
            store_debug=config.store_debug,
            optimizer_configs=(
                config.ik_optimizer_configs
                if config.ik_optimizer_configs is not None
                else ["ik/lbfgs_ik.yml" if use_graph_ik else "ik/lbfgs_retarget_ik.yml"]
            ),
            metrics_rollout=(
                config.ik_metrics_rollout
                if config.ik_metrics_rollout is not None
                else "metrics_base.yml"
            ),
            transition_model="ik/transition_ik.yml",
        )
        self.ik_solver = IKSolver(ik_solver_cfg, self.core.scene_collision_checker)
        self._graph_relative_transform_constraint_active = False
        self._graph_tool_pose_constraint_active = False
        self._consecutive_guard_failures = 0
        self._last_deceleration_triggered = False
        self._last_graph_reseed_triggered = False
        self.graph_planner = None
        self.graph_seed_fitter = None
        self.last_graph_seed_time = 0.0
        self.last_graph_seed_ik_time = 0.0
        self.last_graph_seed_graph_time = 0.0
        self.last_graph_seed_fit_time = 0.0
        self.last_graph_seed_success = False
        if config.rrt_graph_planner_config is not None:
            if config.num_seeds != 1:
                log_and_raise("MPC graph seeding supports exactly one trajectory seed")
            planner_resources = RRTPlannerResources(
                config.rrt_graph_planner_config.resources_config,
                self.core.scene_collision_checker,
            )
            rrt_config = config.rrt_graph_planner_config.planner_config
            required_lanes = config.max_batch_size
            if required_lanes > rrt_config.max_batched_lanes:
                log_and_raise(
                    "MPC graph seeding requires max_batched_lanes >= "
                    f"max_batch_size ({required_lanes})"
                )
            self.graph_planner = BiRRTPlanner(planner_resources, rrt_config)
            self.graph_seed_fitter = BSplineTimeOptimalSeedFitter.from_transition_model(
                self.transition_model,
                num_lanes=required_lanes,
                use_cuda_graph=config.use_cuda_graph,
                trajectory_dt=config.optimization_dt,
            )
        self._configured_tool_pose_criteria: Dict[str, ToolPoseCriteria] = {}
        conv_mgr = self.metrics_rollout.metrics_convergence_manager
        pose_cost = conv_mgr.get_cost("tool_pose") if conv_mgr is not None else None
        if pose_cost is not None and pose_cost.config.tool_pose_criteria:
            self._configured_tool_pose_criteria = {
                frame: crit.clone()
                for frame, crit in pose_cost.config.tool_pose_criteria.items()
                if crit.enforce_path_tolerance
            }
        # The optimizer starts correcting before the physical acceptance boundary.
        # Keep independent copies because tracking toggles mutate cost buffers in place.
        self._optimizer_path_criteria = [
            (cost, frame, criterion.clone())
            for rollout in self.core.optimizer_rollouts
            for cost in rollout.get_cost_component_by_name("tool_pose")
            for frame, criterion in cost.config.tool_pose_criteria.items()
            if frame in self._configured_tool_pose_criteria and criterion.enforce_path_tolerance
        ]
        self.enable_tool_pose_tracking()
        self.disable_joint_position_tracking()

    # -------------------------------------------------------------------
    # Delegated properties and methods from SolverCore
    # -------------------------------------------------------------------

    @property
    def optimizer(self):
        return self.core.optimizer

    @property
    def metrics_rollout(self):
        return self.core.metrics_rollout

    @property
    def auxiliary_rollout(self):
        return self.core.auxiliary_rollout

    @property
    def additional_metrics_rollouts(self):
        return self.core.additional_metrics_rollouts

    @property
    def kinematics(self):
        return self.core.kinematics

    @property
    def transition_model(self):
        return self.core.transition_model

    @property
    def action_dim(self) -> int:
        return self.core.action_dim

    @property
    def action_horizon(self) -> int:
        return self.core.action_horizon

    @property
    def horizon(self) -> int:
        return self.auxiliary_rollout.horizon

    @property
    def interpolation_steps(self) -> int:
        return self.auxiliary_rollout.transition_model.interpolation_steps

    @property
    def joint_names(self):
        return self.core.joint_names

    @property
    def tool_frames(self):
        return self.core.tool_frames

    @property
    def default_joint_position(self):
        return self.core.default_joint_position

    @property
    def default_joint_state(self):
        return self.core.default_joint_state

    @property
    def device_cfg(self):
        return self.core.device_cfg

    @property
    def scene_collision_checker(self):
        return self.core.scene_collision_checker

    @property
    def attachment_manager(self) -> AttachmentManager:
        """Manager for attaching and detaching grasped geometry on robot links."""
        return self.core.attachment_manager

    def reset_seed(self) -> None:
        """Reset solver and graph sampler after scene or model changes."""
        self.core.reset_seed()
        if self.graph_planner is not None:
            self.graph_planner.reset_seed()

    def update_world(self, scene_cfg: SceneCfg) -> None:
        """Replace the active collision scene within preallocated capacities."""
        if self.core.scene_collision_checker is None:
            log_and_raise("Scene collision checker is not configured on this MPC solver")
        self.core.scene_collision_checker.load_collision_model(scene_cfg)
        self.reset_seed()

    @contextmanager
    def attached_payload(
        self,
        link_name: str,
        joint_state: JointState,
        spheres: torch.Tensor,
        mass: Optional[float] = None,
        com: Optional[torch.Tensor] = None,
        inertia: Optional[torch.Tensor] = None,
    ) -> Iterator[None]:
        """Temporarily attach pre-fitted link-local geometry and optional payload inertia."""
        with scoped_attached_payload(self, link_name, joint_state, spheres, mass, com, inertia):
            yield

    @contextmanager
    def attached_payload_from_scene(
        self,
        link_name: str,
        joint_state: JointState,
        obstacle_names: List[str],
        mass: Optional[float] = None,
        com: Optional[torch.Tensor] = None,
        inertia: Optional[torch.Tensor] = None,
        *,
        num_spheres: Optional[int] = None,
        sphere_fit_type: str = "voxel",
        surface_radius: float = 0.002,
        collision_spheres: Optional[torch.Tensor] = None,
    ) -> Iterator[ScenePayload]:
        """Temporarily attach a scene assembly and optional inertia with automatic rollback."""
        with scoped_scene_payload(
            self,
            link_name,
            joint_state,
            obstacle_names,
            mass,
            com,
            inertia,
            num_spheres,
            sphere_fit_type,
            surface_radius,
            collision_spheres,
        ) as payload:
            yield payload

    @property
    def goal_registry_manager(self):
        return self.core.goal_registry_manager

    @property
    def solve_state(self) -> SolveState:
        return self.core.solve_state

    @property
    def seed_manager(self):
        return self.core.seed_manager

    def get_all_rollout_instances(self, **kwargs):
        return self.core.get_all_rollout_instances(**kwargs)

    def compute_kinematics(self, state):
        """Run forward kinematics and return tool poses and collision spheres."""
        return self.core.compute_kinematics(state)

    def get_active_js(self, full_js):
        return self.core.get_active_js(full_js)

    def get_full_js(self, active_js):
        return self.core.get_full_js(active_js)

    def sample_configs(self, num_samples, rejection_ratio=10):
        return self.core.sample_configs(
            num_samples, rejection_ratio, self.config.optimizer_collision_activation_distance
        )

    def update_link_inertial(self, link_name, mass=None, com=None, inertia=None):
        """Update one link's inertial properties across MPC, IK, and optional RRT."""
        self.ik_solver.update_link_inertial(link_name, mass, com, inertia)
        if self.graph_planner is not None:
            self.graph_planner.update_link_inertial(link_name, mass, com, inertia)
        return self.core.update_link_inertial(link_name, mass, com, inertia)

    def update_links_inertial(self, link_properties):
        """Update multiple links' inertial properties across MPC, IK, and optional RRT."""
        self.ik_solver.update_links_inertial(link_properties)
        if self.graph_planner is not None:
            self.graph_planner.update_links_inertial(link_properties)
        return self.core.update_links_inertial(link_properties)

    def debug_dump(self, file_path):
        return self.core.debug_dump(file_path)

    def prepare_action_seeds(self, batch_size, num_seeds, seed_config=None, current_state=None, seed_traj=None):
        return self.core.prepare_action_seeds(batch_size, num_seeds, seed_config, current_state, seed_traj)

    def prepare_trajectory_seeds(self, batch_size, num_seeds, current_state, seed_config=None, seed_traj=None):
        return self.core.prepare_trajectory_seeds(batch_size, num_seeds, current_state, seed_config, seed_traj)

    def enable_tool_pose_tracking(self, tool_frames=None):
        """Enable tool-pose cost terms while preserving configured path-orientation criteria."""
        self._pose_layout = PoseTaskLayout()
        if not self._configured_tool_pose_criteria:
            self.core.enable_tool_pose_tracking(
                tool_frames, self.config.non_terminal_tool_pose_weight_factor
            )
            return
        target_frames = self.tool_frames if tool_frames is None else tool_frames
        criteria = {
            frame: (
                self._configured_tool_pose_criteria[frame]
                if frame in self._configured_tool_pose_criteria
                else ToolPoseCriteria.track_pose(
                    non_terminal_scale=self.config.non_terminal_tool_pose_weight_factor,
                    device_cfg=self.device_cfg,
                )
            )
            for frame in target_frames
        }
        self.core.update_tool_pose_criteria(criteria)
        for cost, frame, criterion in self._optimizer_path_criteria:
            if frame in criteria:
                cost.update_tool_pose_criteria({frame: criterion})

    def disable_tool_pose_tracking(self, tool_frames=None):
        self._pose_layout = PoseTaskLayout()
        self.core.disable_tool_pose_tracking(tool_frames)

    def enable_joint_position_tracking(self):
        self.core.enable_joint_position_tracking()
        self._joint_tracking_enabled = True

    def disable_joint_position_tracking(self):
        self.core.disable_joint_position_tracking()
        self._joint_tracking_enabled = False

    def reset_shape(self):
        self.core.reset_shape()

    def reset_cuda_graph(self):
        self._relative_graph = RelativeErrorGraph() if self.config.use_cuda_graph else None
        self.core.reset_cuda_graph()
        if self.graph_planner is not None:
            self.graph_planner.reset_cuda_graph()
        if self.graph_seed_fitter is not None:
            self.graph_seed_fitter.reset_cuda_graph()

    def destroy(self):
        self._relative_graph = None
        self._checked_zmp = None
        if self.graph_planner is not None:
            self.graph_planner.reset_cuda_graph()
        if self.graph_seed_fitter is not None:
            self.graph_seed_fitter.destroy()
        self.core.destroy()

    # -------------------------------------------------------------------
    # MPC-specific: tool pose criteria also updates ik_solver
    # -------------------------------------------------------------------

    def update_tool_pose_criteria(self, tool_pose_criteria: Dict[str, ToolPoseCriteria]):
        self._pose_layout = PoseTaskLayout()
        self.ik_solver.update_tool_pose_criteria(tool_pose_criteria)
        self.core.update_tool_pose_criteria(tool_pose_criteria)
        for frame, criterion in self._configured_tool_pose_criteria.items():
            if frame in tool_pose_criteria:
                criterion.copy_(tool_pose_criteria[frame])
        for _, frame, criterion in self._optimizer_path_criteria:
            if frame in tool_pose_criteria:
                criterion.copy_(tool_pose_criteria[frame])

    def update_tool_relative_transform_criteria(
        self, criteria: Dict[str, ToolRelativeTransformCriteria]
    ) -> None:
        self._pose_layout = PoseTaskLayout()
        self.ik_solver.update_tool_relative_transform_criteria(criteria)
        self.core.update_tool_relative_transform_criteria(criteria)

    def update_tool_velocity_limit_criteria(
        self, criteria: Dict[str, ToolVelocityLimitCriteria]
    ) -> None:
        self.core.update_tool_velocity_limit_criteria(criteria)

    # -------------------------------------------------------------------
    # Goal buffer
    # -------------------------------------------------------------------

    def _prepare_goal_buffer(
        self,
        solve_state: SolveState,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState] = None,
        use_implicit_goal: bool = False,
        seed_goal_state: Optional[JointState] = None,
        goal_state: Optional[JointState] = None,
        tool_relative_transform_target: Optional[ToolRelativeTransformTarget] = None,
    ) -> Tuple[GoalRegistry, bool]:
        if current_state is None:
            log_and_raise("current_state is required for MPC")
        goal_buffer, update_reference = self.core.prepare_goal_buffer(
            solve_state=solve_state,
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            use_implicit_goal=use_implicit_goal,
            seed_goal_state=seed_goal_state,
            goal_state=goal_state,
            tool_relative_transform_target=tool_relative_transform_target,
        )
        return goal_buffer, update_reference

    def _update_rollout_params(self, goal_buffer, include_auxiliary_rollout=True):
        self.core.update_rollout_params(goal_buffer, include_auxiliary_rollout)

    @property
    def problem_batch_size(self) -> int:
        return self.solve_state.get_trajopt_batch_size()

    # -------------------------------------------------------------------
    # MPC-specific methods
    # -------------------------------------------------------------------

    def setup(
        self,
        current_state: JointState,
        tool_frames: Optional[List[str]] = None,
        dt: Optional[torch.Tensor] = None,
        tool_relative_transform_target: Optional[ToolRelativeTransformTarget] = None,
    ) -> None:
        """Set up MPC tracking with an optional moving-frame transform target."""
        batch_size = self.config.max_batch_size
        max_goalset = self.config.max_goalset

        if self._carry_validator is not None:
            if tool_frames is not None and tool_frames != self.tool_frames:
                log_and_raise("Carry setup requires both tools in model order")
            if tool_relative_transform_target is None:
                log_and_raise("Bimanual carry requires tool_relative_transform_target")
            if current_state.joint_names != self.joint_names:
                log_and_raise("Carry start joint_names must match the robot joint order")
        self._validate_setup_input(batch_size, current_state, max_goalset, tool_frames, dt)

        if dt is None:
            dt = torch.full(
                (batch_size,),
                self.config.optimization_dt,
                device=current_state.device,
                dtype=current_state.dtype,
            )
        current_state.dt = dt

        if tool_frames is None:
            tool_frames = self.tool_frames
        kin_state = self.compute_kinematics(current_state.clone())
        goal_tool_poses = kin_state.tool_poses.as_goal(tool_frames)
        if self._carry_validator is not None:
            goal_tool_poses = goal_tool_poses.clone()
            if not self._carry_validator.validate(
                goal_tool_poses, current_state, tool_relative_transform_target, self.kinematics
            ):
                log_and_raise("Carry setup violates the grasp or path policy")
            self._carry_start = current_state.clone()

        if batch_size == 1:
            solve_mode = SolveMode.SINGLE
        elif self.config.multi_env:
            solve_mode = SolveMode.MULTI_ENV
        else:
            solve_mode = SolveMode.BATCH

        goal_state = current_state.clone()
        solve_state = SolveState(
            solve_type=solve_mode,
            num_envs=batch_size if self.config.multi_env else 1,
            num_goalset=max_goalset,
            batch_size=batch_size,
            tool_frames=tool_frames,
            num_trajopt_seeds=self.config.num_seeds,
        )

        goal_buffer, update_reference = self._prepare_goal_buffer(
            solve_state=solve_state,
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            use_implicit_goal=False,
            goal_state=goal_state,
            seed_goal_state=goal_state.clone().unsqueeze(1),
            tool_relative_transform_target=tool_relative_transform_target,
        )
        self.optimizer.update_rollout_params(goal=goal_buffer)
        self.metrics_rollout.update_params(goal=goal_buffer)
        seed_trajectory = self.prepare_trajectory_seeds(
            num_seeds=self.solve_state.num_seeds,
            batch_size=self.solve_state.batch_size,
            current_state=current_state.clone(),
        )
        self.trajectory_execution_manager.update_action_buffer(seed_trajectory.clone())
        self.enable_tool_pose_tracking()
        if batch_size > 1:
            self.enable_joint_position_tracking()
        else:
            self.disable_joint_position_tracking()
        initial = self.cold_start_solve(current_state)
        if self.config.enable_safety_guard and not self._last_deceleration_triggered:
            # Capture the validation path before the first emergency stop.
            self._brake_or_stop(
                current_state, initial,
                torch.zeros(batch_size, device=current_state.device, dtype=torch.bool),
            )
        self.reset_robot(current_state)

        self._goal_tool_poses = None
        self._mpc_setup_complete = True

    def _validate_setup_input(
        self,
        n_robots: int,
        current_state: JointState,
        num_goalset: int,
        tool_frames: Optional[List[str]] = None,
        dt: Optional[torch.Tensor] = None,
    ) -> None:
        if not self._finite_state(current_state):
            log_and_raise("MPC setup requires finite feedback")
        if n_robots <= 0:
            log_and_raise(f"n_robots must be greater than 0, got {n_robots}")
        if num_goalset <= 0:
            log_and_raise(f"num_goalset must be greater than 0, got {num_goalset}")
        if tool_frames is not None:
            if tool_frames == []:
                log_and_raise("tool_frames must not be empty list, use None to track all links")
            if not isinstance(tool_frames, list):
                log_and_raise("tool_frames must be a list")
            if not all(isinstance(name, str) for name in tool_frames):
                log_and_raise("tool_frames must be a list of strings")
            if not set(tool_frames).issubset(self.tool_frames):
                log_and_raise(f"tool_frames must be a subset of {self.tool_frames}")
        if current_state.ndim != 2:
            log_and_raise("current_state must be a 2D tensor")
        if current_state.shape[0] != n_robots:
            log_and_raise(f"current_state must have {n_robots} rows, got {current_state.shape[0]}")
        if current_state.shape[1] != self.action_dim:
            log_and_raise(
                f"current_state must have {self.action_dim} columns, got {current_state.shape[1]}"
            )
        if dt is not None:
            if dt.ndim != 1:
                log_and_raise("dt must be a 1D tensor")
            if dt.shape[0] != n_robots:
                log_and_raise(f"dt must have {n_robots} rows, got {dt.shape[0]}")

    def _validate_carry_goal(self, goal: GoalToolPose) -> None:
        """Check finite targets and the original grasp, independent of tracking drift."""
        if not bool(torch.isfinite(goal.position).all() & torch.isfinite(goal.quaternion).all()):
            log_and_raise("MPC tool goals must be finite")
        if self._carry_validator is None:
            return
        if self._carry_start is None:
            log_and_raise("Call setup before updating a carry goal")
        target = self.core._goal_buffer.tool_relative_transform_target
        if target is None or not self._carry_validator.validate(
            goal, self._carry_start, target, self.kinematics
        ):
            log_and_raise("Carry goal conflicts with the grasp or path policy")

    def update_goal_tool_poses(
        self,
        goal_tool_poses: GoalToolPose,
        robot_ids: Optional[torch.Tensor] = None,
        run_ik: bool = True,
        use_ik_goal: bool = True,
        use_best_effort_ik: bool = False,
    ) -> bool:
        """Update the Cartesian goal poses for one or more robots.

        When *robot_ids* is provided, only the poses for those robots are
        overwritten inside the previously stored goal; otherwise the full goal
        is replaced. If *run_ik* is ``True``, an IK solve via
        :attr:`ik_solver` is attempted to obtain a feasible goal joint
        configuration, and joint-position tracking is enabled when
        *use_ik_goal* is also ``True``. When *run_ik* is ``False``,
        joint-position tracking is disabled and only the Cartesian goal is
        updated in the rollout parameters.

        Args:
            goal_tool_poses: Target tool-frame poses. Position shape
                ``[batch, horizon, num_links, num_goalset, 3]``; quaternion
                shape ``[batch, horizon, num_links, num_goalset, 4]``.
            robot_ids: Optional 1-D integer tensor selecting which robots in
                the batch to update. When ``None`` all robots are updated.
            run_ik: If ``True``, run :class:`IKSolver` to compute a feasible
                goal joint state from the target poses.
            use_ik_goal: If ``True`` and IK succeeds, also set the goal joint
                state and enable joint-position tracking.
            use_best_effort_ik: If ``True``, accept the IK result even when
                not all problems converge; otherwise require full success.

        Returns:
            ``True`` if the goal was successfully updated (including IK when
            requested), ``False`` if IK was requested but failed.
        """
        self._validate_carry_goal(goal_tool_poses)
        if self._carry_validator is not None:
            goal_tool_poses = goal_tool_poses.reorder_links(self.tool_frames).clone()
        if robot_ids is not None:
            if self._goal_tool_poses is None:
                log_and_raise(
                    "goal_tool_poses not set, call update_goal_tool_poses without robot_ids first"
                )
            merged = self._goal_tool_poses.clone()
            for i, link_name in enumerate(goal_tool_poses.tool_frames):
                merged.position[robot_ids, :, i, :, :] = (
                    goal_tool_poses.position[robot_ids, :, i, :, :]
                )
                merged.quaternion[robot_ids, :, i, :, :] = (
                    goal_tool_poses.quaternion[robot_ids, :, i, :, :]
                )
            goal_tool_poses = merged

        if run_ik:
            ik_result = self._solve_ik_for_goal(goal_tool_poses, robot_ids)
            if ik_result is not None:
                if use_best_effort_ik or torch.all(ik_result.success):
                    goal_joint_state = JointState.from_position(
                        ik_result.solution.view(-1, self.action_dim), joint_names=self.joint_names
                    )
                    log_info("IK succeeded, updated target joint configuration with IK solution")
                    if use_ik_goal:
                        self.update_goal_state(goal_joint_state)
                        self.enable_joint_position_tracking()
                        if self._carry_validator is not None:
                            self.update_seed_trajectory_from_goal_state(goal_joint_state)
                    new_goal_buffer = self.goal_registry_manager.update_goal_tool_poses(goal_tool_poses)
                    self._goal_tool_poses = goal_tool_poses
                    self._update_rollout_params(new_goal_buffer)
                    self.trajectory_execution_manager.invalidate_commands()
                    return True
            return False
        else:
            self.disable_joint_position_tracking()
            new_goal_buffer = self.goal_registry_manager.update_goal_tool_poses(goal_tool_poses)
            self._goal_tool_poses = goal_tool_poses
            self._update_rollout_params(new_goal_buffer)
            self.trajectory_execution_manager.invalidate_commands()
            return True

    def _solve_ik_for_goal(
        self,
        goal_tool_poses: GoalToolPose,
        robot_ids: Optional[torch.Tensor] = None,
    ):
        if self.core._goal_buffer is not None and self.core._goal_buffer.current_js is not None:
            current_state = self.core._goal_buffer.current_js.clone()
        else:
            current_state = self.default_joint_state.clone().unsqueeze(0)

        if self._carry_validator is not None:
            # Carry IK selects a horizon goal, outside the one-tick velocity bound.
            current_state.dt = None
        batch_size = goal_tool_poses.batch_size
        tool_relative_transform_target = None
        if self.core._goal_buffer is not None:
            tool_relative_transform_target = (
                self.core._goal_buffer.tool_relative_transform_target
            )
        ik_result = self.ik_solver.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=current_state,
            seed_config=current_state.position.view(batch_size, 1, self.action_dim).clone(),
            return_seeds=1,
            tool_relative_transform_target=tool_relative_transform_target,
        )
        return ik_result

    def update_goal_state(self, goal_state: JointState, robot_ids: Optional[torch.Tensor] = None):
        """Update the joint-space goal state used for tracking.

        Replaces the goal joint configuration in the
        :attr:`goal_registry_manager` and propagates the change to all
        rollout instances.

        Args:
            goal_state: Desired goal joint state with position tensor of shape
                ``[batch, dof]``.
            robot_ids: Reserved for future per-robot updates. Currently
                raises an error if not ``None``.
        """
        if robot_ids is not None:
            log_and_raise("robot_ids not supported for update_goal_state")
        if not self._finite_state(goal_state):
            log_and_raise("MPC joint goals must be finite")
        new_goal_buffer = self.goal_registry_manager.update_goal_state(goal_state)
        self._update_rollout_params(new_goal_buffer)
        self.trajectory_execution_manager.invalidate_commands()

    def update_tool_relative_transform_target(
        self,
        target: ToolRelativeTransformTarget,
    ) -> None:
        """Update the moving-frame transform target without rebuilding MPC."""
        if self._carry_validator is not None:
            log_and_raise("Use setup with a new grasp state to change the fixed carry target")
        new_goal_buffer = self.goal_registry_manager.update_tool_relative_transform_target(
            target
        )
        self._update_rollout_params(new_goal_buffer)
        self.trajectory_execution_manager.invalidate_commands()

    def update_current_state(self, current_state: JointState):
        """Update the current robot state in the goal buffer and rollout params.

        If ``current_state.dt`` is ``None``, it is filled with
        :attr:`config.optimization_dt`. The updated state is written to the
        :attr:`goal_registry_manager` and propagated to all rollout
        instances.

        Args:
            current_state: Current joint state with position tensor of shape
                ``[batch, dof]``.
        """
        if current_state.dt is None:
            current_state.dt = torch.full(
                (1,),
                self.config.optimization_dt,
                device=current_state.device,
                dtype=current_state.dtype,
            )
        new_goal_buffer = self.goal_registry_manager.update_current_state(current_state)
        self._update_rollout_params(new_goal_buffer)

    def update_seed_trajectory(self, seed_trajectory: torch.Tensor):
        if seed_trajectory.ndim != 3:
            log_and_raise(f"seed_trajectory must have 3 dimensions, got {seed_trajectory.ndim}")
        if seed_trajectory.shape[0] != self.problem_batch_size:
            log_and_raise(
                f"seed_trajectory must have {self.problem_batch_size} rows, got {seed_trajectory.shape[0]}"
            )
        if seed_trajectory.shape[2] != self.action_dim:
            log_and_raise(
                f"seed_trajectory must have {self.action_dim} columns, got {seed_trajectory.shape[2]}"
            )
        if seed_trajectory.shape[1] != self.action_horizon:
            log_and_raise(
                f"seed_trajectory must have {self.action_horizon} columns, got {seed_trajectory.shape[1]}"
            )
        self.trajectory_execution_manager.update_action_buffer(seed_trajectory.clone())
        self.optimizer.reinitialize(seed_trajectory)

    def update_seed_trajectory_from_goal_state(self, goal_joint_state: JointState) -> None:
        if self.core._goal_buffer is None or self.core._goal_buffer.current_js is None:
            log_and_raise("Current state not available. Call setup first.")

        current_state = self.core._goal_buffer.current_js
        num_seeds = self.solve_state.num_seeds
        batch_size = self.solve_state.batch_size

        goal_config = goal_joint_state.position.unsqueeze(1).repeat(1, num_seeds, 1)
        seed_trajectory = self.prepare_trajectory_seeds(
            num_seeds=num_seeds,
            batch_size=batch_size,
            current_state=current_state.clone(),
            seed_config=goal_config,
        )
        self.update_seed_trajectory(seed_trajectory)

    def _sync_graph_constraints(
        self,
        target: Optional[ToolRelativeTransformTarget],
        goal_tool_poses: Optional[GoalToolPose],
    ) -> None:
        """Propagate strict relative-transform and pose path criteria to MPC's RRT."""
        graph = self.graph_planner
        if graph is None:
            return
        costs = (
            self.metrics_rollout.get_cost_component_by_name("tool_relative_transform")
            if target is not None
            else []
        )
        strict_costs = [
            cost
            for cost in costs
            if cost.config.enforce_path_tolerance
            and any(
                criteria.enabled
                for criteria in cost.config.tool_relative_transform_criteria.values()
            )
        ]
        if strict_costs:
            rel_cfg = strict_costs[0].config
            if rel_cfg.symmetric:
                graph.update_tool_relative_transform_constraint(
                    target, rel_cfg.tool_relative_transform_criteria, symmetric=True
                )
            else:
                graph.update_tool_relative_transform_constraint(
                    target, rel_cfg.tool_relative_transform_criteria
                )
            self._graph_relative_transform_constraint_active = True
        elif self._graph_relative_transform_constraint_active:
            graph.disable_tool_relative_transform_constraint()
            self._graph_relative_transform_constraint_active = False

        manager = (
            self.metrics_rollout.metrics_convergence_manager
            if goal_tool_poses is not None
            else None
        )
        pose_cost = manager.get_cost("tool_pose") if manager is not None else None
        criteria = (
            pose_cost.config.tool_pose_criteria
            if pose_cost is not None and pose_cost.enabled
            else {}
        )
        enforced = {frame: bool(value.enforce_path_tolerance) for frame, value in criteria.items()}
        if any(enforced.values()):
            graph.update_tool_pose_constraint(
                goal_tool_poses.reorder_links(list(criteria)),
                {
                    frame: (
                        value
                        if enforced[frame]
                        else ToolPoseCriteria.disabled(device_cfg=value.device_cfg)
                    )
                    for frame, value in criteria.items()
                },
            )
            self._graph_tool_pose_constraint_active = True
        elif self._graph_tool_pose_constraint_active:
            graph.disable_tool_pose_constraint()
            self._graph_tool_pose_constraint_active = False

    def warmup_graph_seed(self, num_warmup_iterations: int = 2) -> None:
        """Warm IK, RRT, and B-spline fitting used for goal-change reseeding."""
        if self.graph_planner is None or self.graph_seed_fitter is None:
            log_and_raise("Graph seeding is disabled; create MPC with use_graph_seed=True")
        if not self._mpc_setup_complete:
            log_and_raise("MPC problem not setup, call setup first")
        if num_warmup_iterations < 1:
            log_and_raise("num_warmup_iterations must be positive")

        current_state = self.core._goal_buffer.current_js.clone()
        warmup_goal = self.compute_kinematics(current_state).tool_poses.as_goal(self.tool_frames)
        rel_target = self.core._goal_buffer.tool_relative_transform_target
        ik_current_state = current_state.clone()
        ik_current_state.dt = None
        self.ik_solver.solve_pose(
            goal_tool_poses=warmup_goal,
            current_state=ik_current_state,
            return_seeds=1,
            tool_relative_transform_target=rel_target,
        )
        self._sync_graph_constraints(rel_target, warmup_goal)
        lane_count = self.config.max_batch_size
        self.graph_planner.warmup(
            num_warmup_iterations=num_warmup_iterations,
            max_batch_size=lane_count,
        )
        self.graph_seed_fitter.warmup()
        self.graph_planner.reset_seed()
        self.graph_planner.reset_buffer()

    def update_goal_tool_poses_with_graph_seed(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState] = None,
        use_joint_goal: bool = True,
    ) -> bool:
        """Update a Cartesian goal and install an IK + RRT + B-spline MPC seed.

        The method reuses MPC's IK solver, plans one collision-free RRT route
        per batch problem, fits that route directly into MPC's B-spline action
        knots, and installs it through :meth:`update_seed_trajectory`. It does
        not run TrajOpt; the next MPC call refines the seed online.

        Args:
            goal_tool_poses: New Cartesian target with one goal per problem.
            current_state: State from which RRT should plan. When omitted, the
                current state stored by :meth:`setup` or the previous MPC step
                is used.
            use_joint_goal: Also track the IK goal configuration in MPC.

        Returns:
            True when every batch problem receives an RRT seed. When IK or RRT
            fails, the Cartesian goal is still updated but the existing MPC
            seed is retained.
        """
        return self._seed_from_graph(goal_tool_poses, current_state, use_joint_goal)

    def _seed_from_graph(
        self,
        goal_tool_poses: GoalToolPose,
        current_state: Optional[JointState],
        use_joint_goal: Optional[bool],
    ) -> bool:
        """Fit a graph seed. None preserves the active tracking goals during recovery."""
        if self.graph_planner is None or self.graph_seed_fitter is None:
            log_and_raise("Graph seeding is disabled; create MPC with use_graph_seed=True")
        if not self._mpc_setup_complete:
            log_and_raise("MPC problem not setup, call setup first")
        if goal_tool_poses.num_goalset != 1:
            log_and_raise("MPC graph seeding currently requires num_goalset=1")
        if current_state is None:
            current_state = self.core._goal_buffer.current_js.clone()
        if current_state.shape != (self.config.max_batch_size, self.action_dim):
            log_and_raise(
                "current_state must have shape "
                f"({self.config.max_batch_size}, {self.action_dim})"
            )

        self._validate_carry_goal(goal_tool_poses)
        wall_start = time.perf_counter()
        self.last_graph_seed_success = False
        self.last_graph_seed_ik_time = 0.0
        self.last_graph_seed_graph_time = 0.0
        self.last_graph_seed_fit_time = 0.0

        batch_size = self.config.max_batch_size
        # MPC states carry the control timestep in ``dt``. IK interprets that
        # value as a one-step velocity bound, while this solve is selecting a
        # global RRT goal. Remove it from the IK-only clone so distant goals
        # remain reachable without changing the actual graph start state.
        rel_target = self.core._goal_buffer.tool_relative_transform_target
        ik_current_state = current_state.clone()
        ik_current_state.dt = None
        ik_result = self.ik_solver.solve_pose(
            goal_tool_poses=goal_tool_poses,
            current_state=ik_current_state,
            return_seeds=1,
            tool_relative_transform_target=rel_target,
        )
        self.last_graph_seed_ik_time = float(ik_result.total_time)
        ik_success = ik_result.success.reshape(batch_size, -1)[:, 0]
        if not torch.all(ik_success):
            if use_joint_goal is not None:
                self.update_goal_tool_poses(goal_tool_poses, run_ik=False)
            torch.cuda.synchronize(self.device_cfg.device)
            self.last_graph_seed_time = time.perf_counter() - wall_start
            return False

        self._sync_graph_constraints(rel_target, goal_tool_poses)

        goal_position = ik_result.solution.reshape(batch_size, self.action_dim)
        graph_starts = current_state.position.contiguous()
        graph_goals = goal_position.contiguous()
        query_mask = ik_success.clone()
        query_group_id = torch.arange(
            batch_size,
            device=graph_starts.device,
            dtype=torch.int32,
        )
        env_query_idx = query_group_id.clone() if self.config.multi_env else None
        graph_result = self.graph_planner.find_path(
            graph_starts,
            graph_goals,
            query_mask=query_mask,
            query_group_id=query_group_id,
            group_count=batch_size,
            env_query_idx=env_query_idx,
            interpolate_waypoints=True,
            interpolation_steps=self.horizon,
            interpolation_type=TrajInterpolationType.LINEAR,
            validate_interpolated_trajectory=False,
        )
        self.last_graph_seed_graph_time = float(graph_result.solve_time)
        graph_success = graph_result.success.reshape(batch_size) & query_mask
        if graph_result.interpolated_waypoints is None or not torch.all(graph_success):
            if use_joint_goal is not None:
                self.update_goal_tool_poses(goal_tool_poses, run_ik=False)
            if use_joint_goal:
                self.update_goal_state(
                    JointState.from_position(goal_position, joint_names=self.joint_names)
                )
                self.enable_joint_position_tracking()
            torch.cuda.synchronize(self.device_cfg.device)
            self.last_graph_seed_time = time.perf_counter() - wall_start
            return False

        fit_target = graph_result.interpolated_waypoints.reshape(
            batch_size,
            self.horizon,
            self.action_dim,
        )

        fit_timer = CudaEventTimer().start()
        seed_trajectory = self.graph_seed_fitter.fit(
            fit_target.contiguous(),
            current_state,
            graph_goals,
        ).reshape(batch_size, self.action_horizon, self.action_dim)
        self.last_graph_seed_fit_time = fit_timer.stop()

        if use_joint_goal is not None:
            self.update_goal_tool_poses(goal_tool_poses, run_ik=False)
        if use_joint_goal:
            self.update_goal_state(
                JointState.from_position(goal_position, joint_names=self.joint_names)
            )
            self.enable_joint_position_tracking()
        self.update_seed_trajectory(seed_trajectory)
        torch.cuda.synchronize(self.device_cfg.device)
        self.last_graph_seed_time = time.perf_counter() - wall_start
        self.last_graph_seed_success = True
        return True

    @staticmethod
    def _finite_state(state: JointState) -> bool:
        """Check feedback and available derivatives before using any cached command."""
        fields = (state.position, state.velocity, state.acceleration, state.jerk)
        return bool(torch.isfinite(torch.cat([x for x in fields if x is not None], -1)).all())

    def _check_feedback(self, current_state: JointState) -> Optional[MPCSolverResult]:
        """Reject invalid feedback before optimization or cached command retrieval."""
        timeout = self.config.solve_timeout_s
        if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
            log_and_raise("solve_timeout_s must be finite and positive")
        if not self._mpc_setup_complete:
            log_and_raise("MPC problem not setup, call setup first")
        if self._carry_validator is not None and current_state.joint_names != self.joint_names:
            log_and_raise("Carry feedback joint_names must match the robot joint order")
        if current_state.shape != (self.problem_batch_size, self.action_dim):
            log_and_raise("MPC feedback must have shape [batch, dof]")
        if self._finite_state(current_state):
            return None
        self.trajectory_execution_manager.invalidate_commands()
        self._stop_required = True
        self._last_deceleration_triggered = False
        self._last_graph_reseed_triggered = False
        self._failure_reasons = MPCFailureReason.INVALID_STATE
        failed = torch.zeros(self.problem_batch_size, dtype=torch.bool, device=self.device_cfg.device)
        return MPCSolverResult(
            success=failed, feasible=failed, goal_converged=failed,
            status=MPCStatus.STOP_REQUIRED, stop_required=True,
            failure_reasons=self._failure_reasons, debug_info={"converged": failed},
        )

    def _timing_stream(self) -> Optional[torch.cuda.Stream]:
        """Record deadline events on the solver device even if another GPU is current."""
        if self.config.solve_timeout_s is None:
            return None
        return torch.cuda.current_stream(self.device_cfg.device)

    def _finish_step(
        self, result: MPCSolverResult, timer: CudaEventTimer, started: float
    ) -> MPCSolverResult:
        """Finish GPU work and reject late commands, including cached interpolation ticks."""
        manager = self.trajectory_execution_manager
        stream = self._timing_stream()
        result.solve_time = timer.stop(stream=stream)
        timeout = self.config.solve_timeout_s
        if stream is not None and not runtime.cuda_event_timers:
            # With event timing enabled stop() already waits on the stream's end event.
            stream.synchronize()
        finished = time.perf_counter()
        result.total_time = finished - started
        due = self._next_command_due if result.next_action is not None else None
        self._next_command_due = None
        if timeout is not None and (
            finished > started + timeout or (due is not None and finished > due + timeout)
        ):
            self._consecutive_timeouts += 1
            manager.invalidate_commands()
            self._stop_required = True
            self._last_graph_reseed_triggered = False
            self._failure_reasons |= MPCFailureReason.TIMEOUT
            result.failure_reasons |= MPCFailureReason.TIMEOUT
            result.stop_required = True
            result.status = MPCStatus.STOP_REQUIRED
            result.next_action = None
            result.action_sequence = None
            result.action_buffer = None
            result.success = result.feasible = torch.zeros_like(result.success)
        else:
            self._consecutive_timeouts = 0
            if timeout is not None and result.next_action is not None:
                # Anchor to the original solve, so delayed calls cannot extend the window.
                scheduled = started if due is None else due
                self._next_command_due = scheduled + self.config.optimization_dt
        result.consecutive_timeouts = self._consecutive_timeouts
        return result

    def optimize_next_action(self, current_state: JointState) -> MPCSolverResult:
        """Return the next single-step action from the MPC action buffer.

        On the first call after :func:`setup` (or after a reset), a cold-start
        optimization is performed. On subsequent calls the solver checks whether
        the trajectory execution manager still has a valid command; if not, a
        warm-start re-optimization is triggered before the next command is
        extracted.

        Args:
            current_state: Current joint state of the robot with position tensor
                of shape ``[batch, dof]``.

        Returns:
            :class:`MPCSolverResult` with :attr:`~MPCSolverResult.next_action`
            set to the single-step :class:`JointState` command,
            :attr:`~MPCSolverResult.action_buffer` containing the optimizer seed
            when available, and timing information in
            :attr:`~MPCSolverResult.solve_time`. If ``stop_required`` is true the
            command is absent and the caller must invoke its independent stop.

        Raises:
            RuntimeError: If :func:`setup` has not been called.
        """
        started = time.perf_counter()
        timer = CudaEventTimer().start(stream=self._timing_stream())
        result = self._check_feedback(current_state)
        if result is not None:
            return self._finish_step(result, timer, started)
        checked_metrics = None
        if not self._mpc_warm_start_available:
            self.cold_start_solve(current_state)
            self._mpc_warm_start_available = True

        elif (
            self._stop_required
            or not self.trajectory_execution_manager.has_valid_next_command()
            or (
                self.config.solve_timeout_s is not None
                and (
                    self._next_command_due is None
                    or started > self._next_command_due + self.config.solve_timeout_s
                )
            )
        ):
            self.warm_start_solve(current_state)

        elif (self.config.enable_safety_guard or self._zmp is not None) and self._carry_validator is not None:
            # The scene may change between two ticks of the same command buffer.
            manager = self.trajectory_execution_manager
            checked = self.metrics_rollout.compute_metrics_from_state(
                manager.get_robot_state_sequence()
            )
            if bool(self._guard_valid(checked, manager.command_end_idx, allow_escape=False).all()):
                checked_metrics = checked
            else:
                self.warm_start_solve(current_state)

        next_command = (
            None if self._stop_required else self.trajectory_execution_manager.get_next_command()
        )
        if checked_metrics is None:
            checked_metrics = self.trajectory_execution_manager.get_current_metrics()
        result = self._get_result(checked_metrics)

        result.next_action = next_command
        return self._finish_step(result, timer, started)

    def optimize_action_sequence(self, current_state: JointState) -> MPCSolverResult:
        """Re-optimize and return the full action sequence for the planning horizon.

        Unlike :func:`optimize_next_action`, which returns only the immediate
        next command, this method always re-optimizes (cold-start on the first
        call, warm-start thereafter) and returns the complete command sequence
        over the action horizon.

        Args:
            current_state: Current joint state of the robot with position tensor
                of shape ``[batch, dof]``.

        Returns:
            :class:`MPCSolverResult` with
            :attr:`~MPCSolverResult.action_sequence` set to the full
            :class:`JointState` command sequence over the horizon,
            :attr:`~MPCSolverResult.action_buffer` containing the raw planned
            actions when available, and :attr:`~MPCSolverResult.solve_time`.
            Check command_valid before dispatch. A timeout rejects the entire sequence.

        Raises:
            RuntimeError: If :func:`setup` has not been called.
        """
        started = time.perf_counter()
        timer = CudaEventTimer().start(stream=self._timing_stream())
        result = self._check_feedback(current_state)
        if result is not None:
            return self._finish_step(result, timer, started)
        if not self._mpc_warm_start_available:
            self.cold_start_solve(current_state)
            self._mpc_warm_start_available = True
        else:
            self.warm_start_solve(current_state)
        metrics = self.trajectory_execution_manager.get_current_metrics()
        command_sequence = (
            None if self._stop_required else self.trajectory_execution_manager.get_command_sequence()
        )

        result = self._get_result(metrics)
        result.action_sequence = command_sequence
        return self._finish_step(result, timer, started)

    def cold_start_solve(self, current_state: JointState):
        """Run a full optimization from scratch with no warm-start information.

        Uses :attr:`config.cold_start_optimization_num_iters` iterations,
        which is typically larger than the warm-start count, to build an
        initial high-quality trajectory.

        Args:
            current_state: Current joint state with position tensor of shape
                ``[batch, dof]``.

        Returns:
            :class:`RolloutMetrics` from the optimization pass.
        """
        metrics = self._solve_impl(current_state, self.config.cold_start_optimization_num_iters)
        return metrics

    def warm_start_solve(self, current_state: JointState):
        """Run a warm-start optimization reusing the shifted action buffer.

        Uses :attr:`config.warm_start_optimization_num_iters` iterations,
        which is typically fewer than the cold-start count, since the
        previous solution (shifted by one step) provides a good initial
        seed.

        Args:
            current_state: Current joint state with position tensor of shape
                ``[batch, dof]``.

        Returns:
            :class:`RolloutMetrics` from the optimization pass.
        """
        metrics = self._solve_impl(current_state, self.config.warm_start_optimization_num_iters)
        return metrics

    def _solve_impl(self, current_state: JointState, optimization_niters: int):
        if self._carry_validator is not None and current_state.joint_names != self.joint_names:
            log_and_raise("Carry feedback joint_names must match the robot joint order")
        self._checked_zmp = None
        self.update_current_state(current_state)
        self._recovering = self._stop_required
        self._failure_reasons = MPCFailureReason.NONE
        recovering = self._recovering and self._carry_validator is not None
        if recovering and not (self._last_graph_reseed_triggered and self.last_graph_seed_success):
            # During recovery the measured start must be clear. Refresh FK and
            # scene constraints even when feedback has not changed since the stop.
            manager = self.trajectory_execution_manager
            if (
                self.config.enable_safety_guard and self.problem_batch_size == 1
                and manager.command_start_idx >= 2 and self.scene_collision_checker is not None
                and current_state.velocity is not None
                and current_state.acceleration is not None
                and not bool(current_state.velocity.any() | current_state.acceleration.any())
            ):
                # The measured robot is at rest. Rebuild the hold from fresh feedback
                # without evaluating the cubic braking profile at zero derivatives.
                positions = current_state.position[:, None].expand(-1, self.horizon, -1)
                hold = JointState.from_position(positions.contiguous(), self.joint_names)
                hold.dt = positions.new_full((1,), self.config.optimization_dt)
                checked = self._evaluate_brake(hold)
                if self._carry_start_in_collision(checked):
                    self._failure_reasons = MPCFailureReason.WORLD_COLLISION
                    self._last_deceleration_triggered = True
                    self._last_graph_reseed_triggered = False
                    self._consecutive_guard_failures += 1
                    actions = current_state.position[:, None].expand(-1, self.action_horizon, -1)
                    return self._store_solution(checked, actions.contiguous())

            # Rejected actions may diverge while an obstruction persists. Rebuild
            # from feedback without replacing the grasp or the user's goal.
            if self._joint_tracking_enabled:
                self.update_seed_trajectory_from_goal_state(self.core._goal_buffer.goal_js)
            else:
                self.update_seed_trajectory(
                    current_state.position[:, None].expand(-1, self.action_horizon, -1).contiguous()
                )
        self.optimizer.update_niters(optimization_niters)
        seed_trajectory = self.trajectory_execution_manager.get_shifteaction_dim_buffer()
        self.optimizer.shift(shift_steps=1)

        opt_result = self.optimizer.optimize(seed_trajectory)
        best_actions = opt_result.clone()

        metrics_result = self.metrics_rollout.compute_metrics_from_action(opt_result)

        self._last_deceleration_triggered = False
        self._last_graph_reseed_triggered = False
        self._stop_required = False
        if self.config.enable_safety_guard or self._zmp is not None:
            steps = min(self.horizon, self.trajectory_execution_manager.command_end_idx)
            # Once stopped, require a clear window before resuming motion.
            guard_ok = self._guard_valid(metrics_result, steps, allow_escape=not recovering)
            if not bool(guard_ok.all()):
                self._failure_reasons = self._guard_failure_reasons()
                self._consecutive_guard_failures += 1
                self._last_deceleration_triggered = True
                if self.config.max_relative_position_error is not None:
                    task = summarize_rollout_pose_task(
                        self.metrics_rollout, metrics_result, self.horizon, self.problem_batch_size,
                        self.solve_state.num_seeds,
                        relative_only=True, relative_graph=self._relative_graph,
                        layout=self._pose_layout,
                    )
                    if task is not None and task.max_relative_position_error is not None:
                        error = task.max_relative_position_error.amax(-1).reshape(-1)
                        limit = max(self.config.max_relative_position_error * 10, 0.30)
                        reset = ~guard_ok & ((error > limit) | ~torch.isfinite(error))
                        if bool(reset.any()):
                            best_actions[reset] = current_state.position[reset, None]
                            self.optimizer.reinitialize(best_actions)
                # Re-evaluation reuses FK and cost buffers. Keep the optimizer seed
                # separate from the trajectory actually offered to the controller.
                metrics_result = self._brake_or_stop(current_state, metrics_result, guard_ok)
            else:
                self._consecutive_guard_failures = 0

        elif not self._finite_state(metrics_result.state.joint_state):
            self._failure_reasons = MPCFailureReason.INVALID_STATE
            self._stop_required = True

        if self._failure_reasons & MPCFailureReason.INVALID_STATE:
            # Never shift a corrupted optimizer seed into the next solve.
            best_actions = current_state.position[:, None].expand(-1, self.action_horizon, -1).clone()
            self.optimizer.reinitialize(best_actions)

        if (
            self.config.enable_safety_guard
            and self._last_deceleration_triggered
            and self._mpc_setup_complete
            and self.graph_planner is not None
            and self.config.auto_graph_reseed_after_failures > 0
            and self._consecutive_guard_failures >= self.config.auto_graph_reseed_after_failures
            and self._goal_tool_poses is not None
            and not (self._stop_required and self._carry_start_in_collision(metrics_result))
        ):
            self._consecutive_guard_failures = 0
            self._last_graph_reseed_triggered = True
            self._seed_from_graph(self._goal_tool_poses, current_state, use_joint_goal=None)

            if self.last_graph_seed_success:
                best_actions = self.trajectory_execution_manager.get_action_buffer()

        return self._store_solution(metrics_result, best_actions)

    def _store_solution(
        self, metrics_result: RolloutMetrics, best_actions: torch.Tensor,
    ) -> RolloutMetrics:
        """Keep the evaluated trajectory and seed together, including rejected stops."""
        self._next_command_due = None
        self.trajectory_execution_manager.update_robot_state_trajectory(metrics_result.state)
        self.trajectory_execution_manager.update_state_action_metrics_buffers(
            metrics_result.state.joint_state, best_actions, metrics_result
        )
        if self._stop_required:
            self.trajectory_execution_manager.invalidate_commands()
        self._debug_counter += 1
        return metrics_result

    def _carry_start_in_collision(self, metrics: RolloutMetrics) -> bool:
        """Check for scene collision at the first sample of a rejected brake."""
        if self._carry_validator is None:
            return False
        # The rejected brake starts with the measured position. A collision-free
        # graph cannot start here, so retry only after the scene clears.
        constraints = metrics.costs_and_constraints.constraints
        for name, value in zip(constraints.names, constraints.values):
            if name == "scene_collision":
                return not bool((value[:, 0] <= 0).all())
        return False

    def compute_zmp(self, state: JointState) -> torch.Tensor:
        """Compute fixed-base ZMP XY [batch, horizon, 2] in meters, up to one MPC horizon."""
        if self._zmp is None or state.joint_names != self.joint_names:
            log_and_raise("Set zmp_plane_height and supply joint names in MPC order")
        return self._zmp.compute(state)

    def _zmp_clearance(self, state: JointState) -> torch.Tensor:
        support = self.metrics_rollout.metrics_constraint_manager.get_cost("com_support")
        if support is None or not support.enabled:
            log_and_raise("ZMP requires an active CoM support region")
        return -support.compute_signed_distance(self._zmp.compute(state))

    def _guard_valid(
        self, metrics: RolloutMetrics, steps: int, *, allow_escape: bool
    ) -> torch.Tensor:
        """Validate physical constraints separately from the carry tracking bounds."""
        js = metrics.state.joint_state
        valid = torch.isfinite(js.position).all(dim=(1, 2))
        for derivative in (js.velocity, js.acceleration, js.jerk):
            if derivative is not None:
                valid &= torch.isfinite(derivative).all(dim=(1, 2))
        checks = [(MPCFailureReason.INVALID_STATE, valid)]
        if self._zmp is not None:
            margin = self._zmp_clearance(js)
            self._checked_zmp = (metrics, margin)
            inside = (torch.isfinite(margin) & (margin >= 0)).all(dim=1)
            checks.append((MPCFailureReason.ZMP_SUPPORT, inside))
        constraints = metrics.costs_and_constraints.constraints
        reasons = {
            "scene_collision": MPCFailureReason.WORLD_COLLISION,
            "self_collision": MPCFailureReason.SELF_COLLISION,
            "cspace": MPCFailureReason.JOINT_LIMIT,
            "com_support": MPCFailureReason.COM_SUPPORT,
            "tool_relative_transform": MPCFailureReason.RELATIVE_POSE,
        }
        for name, value in zip(constraints.names, constraints.values):
            if name == "scene_collision" and allow_escape and self._carry_validator is not None:
                passed = scene_window_valid(value, steps)
            elif name == "com_support" and self._carry_validator is not None:
                # Support must hold through the tail, including finite CoM coordinates.
                passed = (value <= 0).all(dim=(1, 2))
                passed &= torch.isfinite(metrics.state.robot_com).all(dim=(1, 2))
            else:
                passed = (value[:, :steps] <= 0).all(dim=(1, 2))
            checks.append((reasons.get(name, MPCFailureReason.OTHER_CONSTRAINT), passed))
        for name, value in zip(metrics.convergence.names, metrics.convergence.values):
            if name == "tool_pose_path_valid":
                path = value[:, :min(steps, self.horizon - 1)].reshape(len(valid), -1)
                checks.append((MPCFailureReason.TOOL_POSE_PATH, path.all(-1)))
        pos = self.config.max_relative_position_error
        rot = self.config.max_relative_orientation_error
        if pos is not None or rot is not None:
            task = summarize_rollout_pose_task(
                self.metrics_rollout, metrics, steps, self.problem_batch_size,
                self.solve_state.num_seeds,
                relative_only=True, relative_graph=self._relative_graph,
                layout=self._pose_layout,
            )
            if task is None or task.max_relative_position_error is None:
                checks.append((MPCFailureReason.RELATIVE_POSE, torch.zeros_like(valid)))
            else:
                if pos is not None:
                    passed = task.max_relative_position_error.amax(-1).reshape(-1) <= pos
                    checks.append((MPCFailureReason.RELATIVE_POSE, passed))
                if rot is not None:
                    passed = task.max_relative_rotation_error.amax(-1).reshape(-1) <= rot
                    checks.append((MPCFailureReason.RELATIVE_POSE, passed))
        self._guard_checks = checks
        return torch.stack([passed for _, passed in checks]).all(dim=0)

    def _guard_failure_reasons(self) -> MPCFailureReason:
        """Read individual checks only after a rejected window, before buffers are reused."""
        reasons = MPCFailureReason.NONE
        passed = torch.stack([check for _, check in self._guard_checks]).all(-1).tolist()
        for (reason, _), ok in zip(self._guard_checks, passed):
            if not ok:
                reasons |= reason
        return reasons or MPCFailureReason.OTHER_CONSTRAINT

    def _evaluate_brake(self, candidate: JointState) -> RolloutMetrics:
        """Evaluate a hold or braking trajectory against the current scene."""
        model = self.metrics_rollout.metrics_transition_model
        augmented = model.compute_augmented_state(
            candidate, idxs_env=self.core._goal_buffer.idxs_env.view(-1)
            if self.config.multi_env else None,
        )
        return self.metrics_rollout.compute_metrics_from_state(augmented)

    def _brake_or_stop(
        self, state: JointState, optimized: RolloutMetrics, valid: torch.Tensor
    ) -> RolloutMetrics:
        """Check a synchronized stop through FK, dynamics and the metrics rollout."""
        start = self.trajectory_execution_manager.command_start_idx
        dt = self.config.optimization_dt
        available = min((self.horizon - start - 1) * dt, self.config.max_deceleration_time)
        duration = self.config.deceleration_time
        if duration is None:
            # Start with one knot to limit drift. Longer stops reduce peak jerk.
            duration = self.config.interpolation_steps * dt
        duration = min(duration, available)
        moving = any(
            derivative is not None and bool((derivative != 0).any())
            for derivative in (state.velocity, state.acceleration)
        )
        while True:
            candidate = braking_sequence(state, self.horizon, start, dt, duration)
            original = optimized.state.joint_state
            for field in ("position", "velocity", "acceleration", "jerk"):
                values = getattr(candidate, field)
                source = getattr(original, field)
                if source is not None:
                    values.copy_(torch.where(valid[:, None, None], source, values))
            checked = self._evaluate_brake(candidate)
            passed = self._guard_valid(checked, self.horizon, allow_escape=False)
            if not self.config.use_deceleration_on_failure:
                for derivative in (state.velocity, state.acceleration):
                    if derivative is not None:
                        passed &= (derivative == 0).all(-1)
            if bool((passed | valid).all()):
                self._stop_required = False
                return checked
            # With two fixed feedback samples, even the first swept segment is
            # independent of duration. Keep the rejected candidate for diagnostics.
            if (
                not moving
                or duration >= available
                or self.config.deceleration_time is not None
                or not self.config.use_deceleration_on_failure
                or (start >= 2 and valid.numel() == 1 and self._carry_start_in_collision(checked))
            ):
                self._stop_required = True
                self._failure_reasons |= self._guard_failure_reasons()
                return checked
            duration = min(2 * duration, available)

    def _update_trajectory_execution_manager(self, actions: torch.Tensor):
        metrics_result = self.metrics_rollout.compute_metrics_from_action(actions)
        self.trajectory_execution_manager.update_robot_state_trajectory(metrics_result.state)
        self.trajectory_execution_manager.update_state_action_metrics_buffers(
            metrics_result.state.joint_state, actions, metrics_result
        )

    def prepare_safe_deceleration_trajectory(
        self,
        current_state: JointState,
        failed_mask: torch.Tensor,
        deceleration_time: Optional[float] = None,
        deceleration_profile: Optional[str] = None,
    ) -> torch.Tensor:
        """Build a safe deceleration trajectory for robots that failed feasibility.

        For robots whose optimized trajectory is infeasible (indicated by
        *failed_mask*), this method generates a trajectory that smoothly
        decelerates the robot to a stop. If the robot has negligible velocity
        or deceleration-on-failure is disabled in config, a static hold
        trajectory from :func:`prepare_trajectory_seeds` is returned instead.

        Args:
            current_state: Current joint state with position tensor of shape
                ``[batch, dof]`` and optional velocity tensor of the same
                shape.
            failed_mask: Boolean tensor of shape ``[batch]`` where ``True``
                marks robots that need a safe deceleration fallback.
            deceleration_time: Time in seconds over which to decelerate.
                Defaults to :attr:`config.deceleration_time`, clamped to
                :attr:`config.max_deceleration_time`.
            deceleration_profile: Name of the deceleration profile (e.g.
                ``"linear"``). Defaults to
                :attr:`config.deceleration_profile`.

        Returns:
            Trajectory seed tensor of shape
            ``[batch * num_seeds, action_horizon, dof]`` containing safe
            deceleration actions for the failed robots and unchanged seeds
            for the rest.
        """
        if deceleration_time is None:
            deceleration_time = self.config.deceleration_time
        if deceleration_profile is None:
            deceleration_profile = self.config.deceleration_profile
        if deceleration_time is not None:
            deceleration_time = min(deceleration_time, self.config.max_deceleration_time)

        has_relative_target = (
            self.core._goal_buffer is not None
            and self.core._goal_buffer.tool_relative_transform_target is not None
        )
        # Independent per-joint deceleration breaks closed-chain relative constraints
        # when arms stop at different times; setting all B-spline knots to current_pos
        # brakes all joints synchronously via the B-spline boundary conditions.
        use_deceleration = (
            not has_relative_target
            and self.config.use_deceleration_on_failure
            and current_state.velocity is not None
            and torch.any(torch.abs(current_state.velocity) > 1e-6)
        )

        if use_deceleration:
            safe_trajectory = self.seed_manager.prepare_deceleration_trajectory_seeds(
                num_seeds=self.solve_state.num_seeds,
                batch_size=self.solve_state.batch_size,
                current_state=current_state,
                deceleration_time=deceleration_time,
                deceleration_profile=deceleration_profile,
            )
            jlim = self.kinematics.get_joint_limits().position
            safe_trajectory = torch.clamp(safe_trajectory, min=jlim[0], max=jlim[1])
        else:
            safe_trajectory = self.prepare_trajectory_seeds(
                num_seeds=self.solve_state.num_seeds,
                batch_size=self.solve_state.batch_size,
                current_state=current_state,
            )
        return safe_trajectory

    def _get_result(self, metrics_result: RolloutMetrics) -> MPCSolverResult:
        if self.config.num_seeds > 1:
            log_and_raise("This is only implemented for 1 seed per mpc problem.")

        feasible = metrics_result.costs_and_constraints.get_feasible(
            include_all_hybrid=False, sum_horizon=True
        )

        converge_list = []
        position_list = []
        orientation_list = []
        cspace_list = []
        goalset_index_list = []
        for k in range(len(metrics_result.convergence.names)):
            metric_name = metrics_result.convergence.names[k]
            metric_values = metrics_result.convergence.values[k]
            first_step_values = metric_values[:, :1]

            if metric_name.endswith("_position_tolerance"):
                converged = first_step_values < self.config.position_tolerance
                converge_list.append(converged)
                if metric_name == "tool_pose_position_tolerance":
                    position_list.append(first_step_values)
            elif metric_name.endswith("_orientation_tolerance"):
                converged = first_step_values < self.config.orientation_tolerance
                converge_list.append(converged)
                if metric_name == "tool_pose_orientation_tolerance":
                    orientation_list.append(first_step_values)
            elif "cspace_tolerance" in metric_name:
                cspace_list.append(first_step_values)
                converge_list.append(first_step_values < 0.01)
            elif metric_name == "tool_pose_goalset_index":
                goalset_index_list.append(first_step_values)

        position_error = None
        orientation_error = None
        if len(position_list) > 0:
            position_error = torch.cat(position_list, dim=-1).view(self.problem_batch_size, -1)
        if len(orientation_list) > 0:
            orientation_error = torch.cat(orientation_list, dim=-1).view(
                self.problem_batch_size, -1
            )

        if converge_list:
            converged_all_links = torch.cat(converge_list, dim=-1)
            converged = torch.all(converged_all_links, dim=-1).squeeze(-1)
        else:
            converged = torch.ones_like(feasible)
        goalset_index = torch.cat(goalset_index_list, dim=-1) if goalset_index_list else None

        pose_task_metrics = summarize_rollout_pose_task(
            self.metrics_rollout,
            metrics_result,
            self.horizon,
            self.problem_batch_size,
            self.solve_state.num_seeds,
            relative_graph=self._relative_graph,
            layout=self._pose_layout,
        )

        if self._carry_validator is not None:
            for name, values in zip(
                metrics_result.convergence.names, metrics_result.convergence.values
            ):
                if name == "tool_pose_path_valid":
                    feasible = feasible & values[:, :-1].reshape(self.problem_batch_size, -1).all(-1)
        if self._stop_required:
            feasible = torch.zeros_like(feasible)
        clearance = None
        manager = self.metrics_rollout.metrics_constraint_manager
        if manager is not None and manager.has_cost("com_support"):
            support = manager.get_cost("com_support")
            if support.enabled:
                state = metrics_result.state
                clearance = -support.compute_signed_distance(state.robot_com, state.tool_poses)

        zmp_clearance = None
        if self._zmp is not None:
            checked, self._checked_zmp = self._checked_zmp, None
            # Cached commands may have been rechecked on a different rollout.
            if checked is not None and checked[0] is metrics_result:
                zmp_clearance = checked[1]
            else:
                zmp_clearance = self._zmp_clearance(metrics_result.state.joint_state)

        status = MPCStatus.TRACKING
        if self._stop_required:
            status = MPCStatus.STOP_REQUIRED
        elif self._last_deceleration_triggered:
            status = MPCStatus.DECELERATING
        elif self._recovering:
            status = MPCStatus.RECOVERING

        execution = self.trajectory_execution_manager
        result = MPCSolverResult(
            action_dt=self.config.optimization_dt,
            action_buffer=execution.get_action_buffer(),
            robot_state_sequence=(
                execution.get_robot_state_sequence()
                if execution.has_valid_robot_state_trajectory() else None
            ),
            success=feasible,
            feasible=feasible,
            goal_converged=converged.reshape(-1),
            status=status,
            failure_reasons=self._failure_reasons,
            com_support_clearance=clearance,
            zmp_support_clearance=zmp_clearance,
            stop_required=self._stop_required,
            position_error=(
                torch.max(position_error, dim=-1)[0] if position_error is not None else None
            ),
            rotation_error=(
                torch.max(orientation_error, dim=-1)[0] if orientation_error is not None else None
            ),
            goalset_index=goalset_index,
            solve_time=0.0,
            pose_task_metrics=pose_task_metrics,
            deceleration_triggered=self._last_deceleration_triggered,
            graph_reseed_triggered=self._last_graph_reseed_triggered,
            debug_info={
                "solver": self.optimizer.get_recorded_trace(),
                "seed_idx": None,
                "converged": converged,
            },
        )
        return result

    def set_default_goal_from_current_state(
        self, current_state: JointState, robot_ids: Optional[torch.Tensor] = None
    ) -> None:
        kin_state = self.compute_kinematics(current_state.clone())
        target_links = self.solve_state.tool_frames
        goal_tool_poses = kin_state.tool_poses.as_goal(target_links)
        self.update_goal_tool_poses(goal_tool_poses, robot_ids)

    def reset_robot(self, current_state: JointState) -> None:
        if current_state.ndim != 2:
            log_and_raise("current_state must be a 2D tensor")
        if current_state.shape[0] != self.problem_batch_size:
            log_and_raise(
                f"current_state must have {self.problem_batch_size} rows, got {current_state.shape[0]}"
            )
        if current_state.shape[1] != self.action_dim:
            log_and_raise(
                f"current_state must have {self.action_dim} columns, got {current_state.shape[1]}"
            )
        seed_trajectory = self.prepare_trajectory_seeds(
            num_seeds=self.solve_state.num_seeds,
            batch_size=self.solve_state.batch_size,
            current_state=current_state.clone(),
        )
        self.trajectory_execution_manager.update_action_buffer(seed_trajectory.clone())
        self.optimizer.reinitialize(seed_trajectory)
        self._mpc_warm_start_available = False
        self._stop_required = False
        self._consecutive_timeouts = 0
        self._next_command_due = None
        self._failure_reasons = MPCFailureReason.NONE
        self._recovering = False
        self._consecutive_guard_failures = 0
        self._last_deceleration_triggered = False
        self._last_graph_reseed_triggered = False

    def reset_robot_id(self, current_state: JointState, robot_ids: torch.Tensor) -> None:
        if current_state.ndim != 2:
            log_and_raise("current_state must be a 2D tensor")
        if current_state.shape[0] != self.problem_batch_size:
            log_and_raise(
                f"current_state must have {self.problem_batch_size} rows, got {current_state.shape[0]}"
            )
        if current_state.shape[1] != self.action_dim:
            log_and_raise(
                f"current_state must have {self.action_dim} columns, got {current_state.shape[1]}"
            )
        seed_trajectory = self.prepare_trajectory_seeds(
            num_seeds=self.solve_state.num_seeds,
            batch_size=self.solve_state.batch_size,
            current_state=current_state.clone(),
        )
        current_buffer = self.trajectory_execution_manager.get_action_buffer()
        current_buffer[robot_ids] = seed_trajectory[robot_ids]
        self._update_trajectory_execution_manager(current_buffer)

        mask = torch.zeros(
            self.problem_batch_size, dtype=torch.bool, device=robot_ids.device
        )
        mask[robot_ids] = True
        self.optimizer.reinitialize(current_buffer, mask=mask)
