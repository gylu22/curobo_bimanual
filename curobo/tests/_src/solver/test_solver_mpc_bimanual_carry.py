# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU integration tests for bimanual rigid-carry MPC."""

from __future__ import annotations

import math
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import yaml

from curobo._src.rollout.metrics import RolloutMetrics
from curobo._src.solver.guard_mpc import braking_sequence, scene_window_valid
from curobo._src.geom.quaternion import quat_multiply
from curobo.content import get_robot_configs_path
from curobo.model_predictive_control import (
    BimanualCarryCfg,
    MPCFailureReason,
    MPCStatus,
    ModelPredictiveControl,
    ModelPredictiveControlCfg,
)
from curobo.scene import Cuboid, Scene
from curobo.types import DeviceCfg, JointState, Pose, ToolPose, ToolPoseCriteria, ToolRelativeTransformTarget


def _make_state(position: torch.Tensor, joint_names: list[str]) -> JointState:
    """Create a named JointState with zero velocity and acceleration."""
    state = JointState.from_position(position, joint_names=joint_names)
    state.velocity = torch.zeros_like(position)
    state.acceleration = torch.zeros_like(position)
    return state


def _dual_ur_with_attachment(link_name: str = "carry_box") -> dict:
    """Load bundled dual_ur10e.yml with one reserved fixed attachment link."""
    raw = yaml.safe_load((get_robot_configs_path() / "dual_ur10e.yml").read_text(encoding="utf-8"))
    cfg = deepcopy(raw if "robot_cfg" in raw else {"robot_cfg": raw})
    kin = cfg["robot_cfg"]["kinematics"]
    kin["tool_frames"] = ["tool1", "tool0"]
    extra_links = dict(kin.get("extra_links") or {})
    extra_links[link_name] = {
        "parent_link_name": "tool1",
        "link_name": link_name,
        "joint_name": f"{link_name}_joint",
        "joint_type": "FIXED",
        "fixed_transform": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        "link_mass": 0.0,
        "link_inertia": [0.0] * 6,
    }
    kin["extra_links"] = extra_links
    extra_spheres = dict(kin.get("extra_collision_spheres") or {})
    extra_spheres[link_name] = 8
    kin["extra_collision_spheres"] = extra_spheres
    col_links = list(kin.get("collision_link_names") or [])
    if link_name not in col_links:
        col_links.append(link_name)
    kin["collision_link_names"] = col_links
    self_ignore = dict(kin.get("self_collision_ignore") or {})
    self_ignore[link_name] = ["tool0", "tool1"]
    kin["self_collision_ignore"] = self_ignore
    return cfg


@pytest.mark.parametrize("policy", ["free", "hold", "upright"])
@pytest.mark.parametrize(
    "region",
    [
        {},
        {"support_bounds": (-0.4, 0.4, -0.3, 0.3)},
        {"support_polygon": ((-0.4, -0.3), (0.4, -0.3), (0.0, 0.3))},
    ],
)
def test_create_mpc_cfg_wires_carry_and_com_policies(policy: str, region: dict) -> None:
    """BimanualCarryCfg.create_mpc_cfg installs matching MPC, IK, metrics, and RRT policies."""
    carry = BimanualCarryCfg(
        ("tool1", "tool0"),
        orientation_policy=policy,
        support_margin=0.02,
        **region,
    )
    with patch.object(ModelPredictiveControlCfg, "create") as factory:
        carry.create_mpc_cfg(
            "dual_ur10e.yml",
            use_graph_seed=True,
            device_cfg=DeviceCfg(device=torch.device("cpu")),
        )
    options = factory.call_args.kwargs
    for key in ("optimizer_configs", "ik_optimizer_configs"):
        cost = options[key][0]["rollout"]["cost_cfg"]
        rel = cost["tool_relative_transform_cfg"]
        assert rel["reference_tool_frame"] == "tool1"
        assert rel["symmetric"] and rel["enforce_path_tolerance"]
        grasp = rel["tool_relative_transform_criteria"]["tool0"]
        if key == "optimizer_configs":
            assert torch.count_nonzero(grasp.tolerance) == 0
        else:
            assert grasp.tolerance[0].item() == pytest.approx(
                carry.position_tolerance * carry.optimization_tolerance_scale
            )
        pose_criteria = cost["tool_pose_cfg"]["tool_pose_criteria"]
        assert ("tool1" in pose_criteria) == (policy != "free")
        com = cost.get("com_support_cfg")
        if region:
            assert com is not None and com["weight"] > 0 and com["center_weight"] > 0
        else:
            assert com is None

    optimizer = options["optimizer_configs"][0]["rollout"]["cost_cfg"]
    if policy != "free":
        reference = optimizer["tool_pose_cfg"]["tool_pose_criteria"]["tool1"]
        scale = reference.path_rotation_axis_scale
        assert torch.all(scale > 1.0)
        assert torch.all(scale == scale[0])
        band = reference.path_tolerance[1] / scale[0]
        angle = carry.orientation_tolerance * carry.optimization_tolerance_scale
        assert band.item() == pytest.approx(2 * math.sin(angle / 2))
        ik = options["ik_optimizer_configs"][0]["rollout"]["cost_cfg"]
        ik_reference = ik["tool_pose_cfg"]["tool_pose_criteria"]["tool1"]
        assert ik_reference.path_rotation_axis_scale.tolist() == [1.0] * 3
    assert optimizer["cspace_cfg"]["cspace_non_terminal_weight_factor"] == (
        0.05 if region else 0.0
    )
    for key in ("metrics_rollout", "ik_metrics_rollout", "graph_planner_rollout"):
        constraint = options[key]["rollout"]["constraint_cfg"]
        assert "tool_relative_transform_cfg" in constraint
        com = constraint.get("com_support_cfg")
        if region:
            assert com is not None and com["margin"] == 0.02 and com["center_weight"] == 0.0
            assert com["convert_to_binary"] == (key != "graph_planner_rollout")
        else:
            assert com is None


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"optimizer_configs": ["mpc/lbfgs_mpc.yml"]},
        {"metrics_rollout": "metrics_base.yml"},
        {"ik_optimizer_configs": ["ik/lbfgs_ik.yml"]},
        {"max_batch_size": 2},
        {"multi_env": True},
        {"max_goalset": 2},
        {"num_seeds": 2},
        {"zmp_plane_height": 0.0},
        {"zmp_weight": 1.0},
        {"zmp_weight": -1.0},
        {"zmp_activation_distance": float("nan")},
    ],
)
def test_create_mpc_cfg_rejects_owned_or_batch_overrides(bad_kwargs: dict) -> None:
    """Reject owned rollout overrides and unsupported batch/goalset/seed counts."""
    carry = BimanualCarryCfg(("tool1", "tool0"))
    with pytest.raises(ValueError):
        carry.create_mpc_cfg("dual_ur10e.yml", **bad_kwargs)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_tracks_goal_with_moving_obstacle_cuda_graph() -> None:
    """Closed-loop bimanual carry MPC maintains tight relative error under obstacle motion."""
    carry = BimanualCarryCfg(
        ("tool1", "tool0"),
        reference_tool_frame="tool1",
        orientation_policy="hold",
        position_tolerance=0.005,
        orientation_tolerance=0.03,
        support_bounds=(-1.0, 1.0, -1.0, 1.0),
        support_margin=0.1,
        symmetric=True,
    )
    scene = Scene(
        cuboid=[
            Cuboid(name="moving_box", dims=[0.10, 0.10, 0.10], pose=[0.85, 0.0, 0.85, 1, 0, 0, 0])
        ]
    )
    cfg = carry.create_mpc_cfg(
        robot="dual_ur10e.yml",
        scene_model=scene,
        collision_cache={"cuboid": 4},
        optimization_dt=0.025,
        interpolation_steps=4,
        warm_start_optimization_num_iters=50,
        cold_start_optimization_num_iters=100,
        use_cuda_graph=True,
    )
    mpc = ModelPredictiveControl(cfg)
    try:
        current = _make_state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
        start_tools = mpc.compute_kinematics(current).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "tool1")

        with pytest.raises(ValueError, match="tool_relative_transform_target"):
            mpc.setup(current)
        mpc.setup(current, tool_relative_transform_target=relation)

        # Tracking toggles must not replace the optimizer's corrective band
        # with the wider physical acceptance tolerance.
        mpc.disable_tool_pose_tracking(["tool1"])
        mpc.enable_tool_pose_tracking(["tool1"])
        manager = mpc.metrics_rollout.metrics_convergence_manager
        validation = manager.get_cost("tool_pose").config.tool_pose_criteria["tool1"]
        assert validation.path_tolerance[1].item() == pytest.approx(2 * math.sin(0.03 / 2))
        assert validation.path_rotation_axis_scale.tolist() == [1.0] * 3
        for rollout in mpc.core.optimizer_rollouts:
            pose = rollout.cost_manager.get_cost("tool_pose")
            criterion = pose.config.tool_pose_criteria["tool1"]
            assert torch.all(criterion.path_rotation_axis_scale > 1.0)
            band = criterion.path_tolerance[1] / criterion.path_rotation_axis_scale[0]
            assert band.item() == pytest.approx(2 * math.sin(0.03 * 0.6 / 2))
            assert criterion.terminal_rotation_axis_scale.tolist() == [1.0] * 3

        ref_start = start_tools.get_link_pose("tool1", make_contiguous=True)
        ref_goal = ref_start.clone()
        rotated = ref_goal.clone()
        delta = rotated.quaternion.new_tensor([[0.8, 0.6, 0.0, 0.0]])
        rotated.quaternion = quat_multiply(delta, rotated.quaternion)
        with pytest.raises(ValueError, match="path policy"):
            mpc.update_goal_tool_poses(relation.goal_from_reference_pose(rotated), run_ik=False)
        inconsistent = relation.goal_from_reference_pose(ref_goal)
        inconsistent.position[..., 1, 0, 2] += 0.04
        with pytest.raises(ValueError, match="fixed relative transform"):
            mpc.update_goal_tool_poses(inconsistent, run_ik=False)
        ref_goal.position[:, 2] += 0.06
        goal = relation.goal_from_reference_pose(ref_goal)
        mpc.update_goal_tool_poses(goal, run_ik=False)

        max_rel_pos_err = 0.0
        for step in range(15):
            # Move obstacle in-place without breaking CUDA graph capture.
            obs_x = 0.85 - 0.01 * step
            mpc.scene_collision_checker.update_obstacle_pose(
                "moving_box",
                Pose.from_list([obs_x, 0.0, 0.85, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
            )
            result = mpc.optimize_action_sequence(current)
            assert result.action_sequence is not None
            assert result.pose_task_metrics is not None
            assert result.zmp_support_clearance is None
            com = result.robot_state_sequence.robot_com
            expected = 0.9 - com[..., :2].abs().amax(dim=-1)
            torch.testing.assert_close(result.com_support_clearance, expected)
            assert expected.shape == (1, mpc.horizon)
            if step == 0:
                torch.testing.assert_close(result.clone().com_support_clearance, expected)
                metrics = mpc.trajectory_execution_manager.get_current_metrics()
                constraints = metrics.costs_and_constraints.constraints
                values = constraints.values[constraints.names.index("com_support")]
                assert mpc._guard_valid(metrics, 8, allow_escape=True).all()
                values[:, -1] = 1.0
                assert not mpc._guard_valid(metrics, 8, allow_escape=True).any()
                values[:, -1] = 0.0
                tail = com[:, -1].clone()
                com[:, -1, 0] = torch.nan
                assert not mpc._guard_valid(metrics, 8, allow_escape=True).any()
                com[:, -1] = tail
            rel_err = float(result.pose_task_metrics.max_relative_position_error.max().item())
            max_rel_pos_err = max(max_rel_pos_err, rel_err)

            next_q = result.action_sequence.position[0, -1:, :].clone()
            next_qd = (
                result.action_sequence.velocity[0, -1:, :].clone()
                if result.action_sequence.velocity is not None
                else torch.zeros_like(next_q)
            )
            next_qdd = (
                result.action_sequence.acceleration[0, -1:, :].clone()
                if result.action_sequence.acceleration is not None
                else torch.zeros_like(next_q)
            )
            current = JointState.from_position(next_q, joint_names=mpc.joint_names)
            current.velocity = next_qd
            current.acceleration = next_qdd

        assert max_rel_pos_err < 0.015
        modes = result.pose_task_metrics.path_rotation_modes
        index = result.pose_task_metrics.tool_frames.index("tool1")
        assert modes[index] == "hold"
        # No projector classification on steady ticks. A policy update must refresh it.
        with patch.object(torch, "allclose", wraps=torch.allclose) as compare:
            mpc.optimize_action_sequence(current)
            compare.assert_not_called()
        mpc.update_tool_pose_criteria({
            "tool1": ToolPoseCriteria.hold_orientation(
                orientation_tolerance=0.03, free_rotation_axis=[0.0, 0.0, 1.0],
                device_cfg=mpc.device_cfg,
            )
        })
        updated = mpc.optimize_action_sequence(current)
        assert updated.pose_task_metrics.path_rotation_modes[index] == "upright"
        assert modes[index] == "hold"
    finally:
        mpc.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_scoped_payload_geometry_and_inertia() -> None:
    """MPCSolver supports geometry-only and inertial scoped payloads with rollback."""
    robot_cfg = _dual_ur_with_attachment("carry_box")
    carry = BimanualCarryCfg(
        ("tool1", "tool0"), orientation_policy="hold", support_bounds=(-1.0, 1.0, -1.0, 1.0)
    )
    cfg = carry.create_mpc_cfg(
        robot=robot_cfg,
        zmp_plane_height=0.0,
        zmp_weight=1000.0,
        optimization_dt=0.025,
        interpolation_steps=4,
        warm_start_optimization_num_iters=25,
        cold_start_optimization_num_iters=50,
        use_cuda_graph=False,
    )
    mpc = ModelPredictiveControl(cfg)
    try:
        current = _make_state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
        start_tools = mpc.compute_kinematics(current).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "tool1")
        mpc.setup(current, tool_relative_transform_target=relation)

        kp = mpc.kinematics.kinematics_config
        slots = kp.get_sphere_index_from_link_name("carry_box")
        orig_spheres = kp.link_spheres[:, slots, :].clone()
        orig_mass_com = kp.get_link_masses_com("carry_box").clone()
        unloaded = mpc.compute_kinematics(current).robot_com.clone()
        spheres = torch.tensor(
            [[0.0, 0.0, 0.05, 0.03]], device=mpc.device_cfg.device, dtype=torch.float32
        )

        # 1. Geometry-only attachment (0 kg) leaves mass/CoM unchanged.
        with mpc.attached_payload("carry_box", current, spheres):
            assert float(kp.link_spheres[0, slots[0], 3].item()) == pytest.approx(0.03, abs=1e-5)
            torch.testing.assert_close(kp.get_link_masses_com("carry_box"), orig_mass_com)
        torch.testing.assert_close(kp.link_spheres[:, slots, :], orig_spheres)

        # 2. Inertial attachment updates mass and rolls back on exit.
        com = torch.tensor([0.0, 0.0, 0.05], device=mpc.device_cfg.device, dtype=torch.float32)
        inertia = torch.tensor(
            [0.01, 0.01, 0.01, 0.0, 0.0, 0.0],
            device=mpc.device_cfg.device,
            dtype=torch.float32,
        )
        with mpc.attached_payload("carry_box", current, spheres, mass=1.0, com=com, inertia=inertia):
            loaded = mpc.compute_kinematics(current).robot_com
            torch.testing.assert_close(loaded[..., 3], unloaded[..., 3] + 1.0)
            assert not torch.allclose(loaded[..., :3], unloaded[..., :3])
            # Static balance includes the fixed base and the attached load.
            sample = current.clone().unsqueeze(1)
            xy = mpc.compute_zmp(sample)
            torch.testing.assert_close(xy, loaded[..., :2], atol=2e-6, rtol=1e-5)
            sample.acceleration[..., 1] = 2.0
            assert not torch.allclose(mpc.compute_zmp(sample), xy)
            assert float(kp.get_link_masses_com("carry_box")[3].item()) == pytest.approx(
                float(orig_mass_com[3].item()) + 1.0, abs=1e-5
            )
        with patch.object(mpc, "_zmp_clearance", wraps=mpc._zmp_clearance) as clearance:
            result = mpc.optimize_action_sequence(current)
            assert clearance.call_count == 1
        assert result.zmp_support_clearance.shape == (1, mpc.horizon)
        metrics = mpc.trajectory_execution_manager.get_current_metrics()
        assert mpc._guard_valid(metrics, 8, allow_escape=False).all()
        # Accelerate the last sample only, with unchanged CoM and collision metrics.
        metrics.state.joint_state.acceleration[:, -1, 1] = 1e5
        if bool((mpc._zmp_clearance(metrics.state.joint_state)[:, -1] >= 0).all()):
            metrics.state.joint_state.acceleration[:, -1, 1] = -1e5
        assert not mpc._guard_valid(metrics, 8, allow_escape=False).any()
        torch.testing.assert_close(result.clone().zmp_support_clearance, result.zmp_support_clearance)

        # Keep simultaneous tail violations distinguishable in one rejection.
        constraints = metrics.costs_and_constraints.constraints
        constraints.values[constraints.names.index("com_support")][:, -1] = 1.0
        assert not mpc._guard_valid(metrics, 8, allow_escape=False).any()
        reasons = mpc._guard_failure_reasons()
        assert reasons & MPCFailureReason.COM_SUPPORT
        assert reasons & MPCFailureReason.ZMP_SUPPORT

        # Force a tail violation on both optimizer and brake. Neither may be sent.
        outside = result.zmp_support_clearance.clone()
        outside[:, -1] = -0.001
        with patch.object(mpc, "_zmp_clearance", return_value=outside):
            rejected = mpc.optimize_action_sequence(current)
        torch.testing.assert_close(rejected.zmp_support_clearance, outside)
        assert rejected.deceleration_triggered and rejected.stop_required
        assert rejected.failure_reasons & MPCFailureReason.ZMP_SUPPORT
        assert rejected.action_sequence is None
        assert not mpc.optimize_action_sequence(current).stop_required
        torch.testing.assert_close(mpc.compute_kinematics(current).robot_com, unloaded)
        torch.testing.assert_close(kp.get_link_masses_com("carry_box"), orig_mass_com)
        torch.testing.assert_close(kp.link_spheres[:, slots, :], orig_spheres)
    finally:
        mpc.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_graph_seed_syncs_relative_constraints() -> None:
    """use_graph_seed=True propagates relative-transform and pose constraints to MPC's RRT."""
    carry = BimanualCarryCfg(("tool1", "tool0"), orientation_policy="upright")
    cfg = carry.create_mpc_cfg(
        robot="dual_ur10e.yml",
        use_graph_seed=True,
        optimization_dt=0.025,
        interpolation_steps=4,
        warm_start_optimization_num_iters=25,
        cold_start_optimization_num_iters=50,
        use_cuda_graph=True,
    )
    mpc = ModelPredictiveControl(cfg)
    try:
        current = _make_state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
        start_tools = mpc.compute_kinematics(current).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "tool1")
        mpc.setup(current, tool_relative_transform_target=relation)
        mpc.warmup_graph_seed(num_warmup_iterations=1)

        ref_goal = start_tools.get_link_pose("tool1", make_contiguous=True).clone()
        ref_goal.position[:, 2] += 0.05
        goal = relation.goal_from_reference_pose(ref_goal)
        seeded = mpc.update_goal_tool_poses_with_graph_seed(goal, current_state=current)
        assert isinstance(seeded, bool)
        assert mpc._graph_relative_transform_constraint_active
        assert mpc._graph_tool_pose_constraint_active

        result = mpc.optimize_action_sequence(current)
        assert result.action_sequence is not None
        assert result.pose_task_metrics is not None
    finally:
        mpc.destroy()


def test_create_mpc_cfg_enables_safety_guard_and_validates_thresholds() -> None:
    """create_mpc_cfg enables the safety guard by default and rejects invalid thresholds."""
    carry = BimanualCarryCfg(("tool1", "tool0"), position_tolerance=0.003, orientation_tolerance=0.02)
    with patch.object(ModelPredictiveControlCfg, "create") as factory:
        carry.create_mpc_cfg(
            "dual_ur10e.yml",
            use_graph_seed=True,
            device_cfg=DeviceCfg(device=torch.device("cpu")),
        )
    options = factory.call_args.kwargs
    assert options["enable_safety_guard"] is True
    assert options["max_relative_position_error"] == pytest.approx(0.008)
    assert options["max_relative_orientation_error"] == pytest.approx(0.05)
    assert options["auto_graph_reseed_after_failures"] == 3

    for bad in (
        {"max_relative_position_error": 0.0},
        {"max_relative_position_error": float("inf")},
        {"max_relative_orientation_error": -0.1},
        {"auto_graph_reseed_after_failures": -1},
        {"solve_timeout_s": 0},
        {"solve_timeout_s": -0.01},
        {"solve_timeout_s": float("nan")},
        {"solve_timeout_s": float("inf")},
    ):
        with pytest.raises(ValueError):
            ModelPredictiveControlCfg.create("dual_ur10e.yml", **bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_safety_guard_decelerates_on_collision_and_recovers() -> None:
    """Safety guard triggers safe hold/deceleration on collision and clears once obstacle leaves."""
    carry = BimanualCarryCfg(("tool1", "tool0"), orientation_policy="hold")
    scene = Scene(
        cuboid=[
            Cuboid(name="blocker", dims=[0.60, 0.80, 0.60], pose=[3.0, 0.0, 0.85, 1, 0, 0, 0])
        ]
    )
    cfg = carry.create_mpc_cfg(
        robot="dual_ur10e.yml",
        scene_model=scene,
        collision_cache={"cuboid": 4},
        optimization_dt=0.025,
        interpolation_steps=4,
        warm_start_optimization_num_iters=25,
        cold_start_optimization_num_iters=50,
        use_cuda_graph=True,
    )
    mpc = ModelPredictiveControl(cfg)
    try:
        current = _make_state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
        start_tools = mpc.compute_kinematics(current).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "tool1")
        mpc.setup(current, tool_relative_transform_target=relation)

        ref_goal = start_tools.get_link_pose("tool1", make_contiguous=True).clone()
        ref_goal.position[:, 2] += 0.04
        mpc.update_goal_tool_poses(relation.goal_from_reference_pose(ref_goal), run_ik=False)

        first = mpc.optimize_next_action(current)
        assert first.status == MPCStatus.TRACKING and first.command_valid
        assert first.failure_reasons == MPCFailureReason.NONE
        assert torch.equal(first.feasible, first.success)
        assert torch.equal(first.clone().goal_converged, first.debug_info["converged"])
        invalid_goal = relation.goal_from_reference_pose(ref_goal).clone()
        invalid_goal.quaternion.fill_(torch.nan)
        with pytest.raises(ValueError, match="finite"):
            mpc.update_goal_tool_poses(invalid_goal, run_ik=False)
        assert mpc.trajectory_execution_manager.has_valid_next_command()
        ref_goal.position[:, 2] += 0.01
        mpc.update_goal_tool_poses(relation.goal_from_reference_pose(ref_goal), run_ik=False)
        with patch.object(mpc.optimizer, "optimize", wraps=mpc.optimizer.optimize) as optimize:
            assert mpc.optimize_next_action(current).command_valid
            optimize.assert_called_once()

        for field, value, step in (
            ("position", torch.nan, mpc.optimize_next_action),
            ("velocity", torch.inf, mpc.optimize_action_sequence),
            ("acceleration", -torch.inf, mpc.optimize_next_action),
        ):
            bad = current.clone()
            getattr(bad, field)[0, 0] = value
            with patch.object(mpc.optimizer, "optimize") as optimize:
                invalid = step(bad)
                optimize.assert_not_called()
            assert invalid.status == MPCStatus.STOP_REQUIRED and invalid.stop_required
            assert invalid.failure_reasons == MPCFailureReason.INVALID_STATE
            assert not invalid.command_valid and not invalid.success.any()
            assert not mpc.trajectory_execution_manager.has_valid_next_command()
            recovered = mpc.optimize_next_action(current)
            assert recovered.status == MPCStatus.RECOVERING and recovered.command_valid

        # The obstacle can move between two commands from the same solve.
        assert mpc.optimize_next_action(current).next_action is not None
        # Teleport a large obstacle directly onto tool1 -> must collide and trigger safety guard.
        tool1_pos = start_tools.get_link_pose("tool1").position[0].cpu().tolist()
        mpc.scene_collision_checker.update_obstacle_pose(
            "blocker",
            Pose.from_list([*tool1_pos, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
        )
        interrupted = mpc.optimize_next_action(current)
        assert interrupted.stop_required and interrupted.next_action is None
        assert interrupted.failure_reasons & MPCFailureReason.WORLD_COLLISION
        with patch.object(mpc.config, "solve_timeout_s", 1e-9):
            late = mpc.optimize_action_sequence(current)
        assert late.failure_reasons & MPCFailureReason.WORLD_COLLISION
        assert late.failure_reasons & MPCFailureReason.TIMEOUT
        assert late.stop_required and not late.command_valid
        assert not interrupted.clone().command_valid
        with patch.object(mpc.optimizer, "optimize", wraps=mpc.optimizer.optimize) as optimize:
            stationary = mpc.optimize_action_sequence(current)
            optimize.assert_not_called()
        assert stationary.stop_required and stationary.action_sequence is None
        assert not bool(stationary.success.any())
        hold = stationary.robot_state_sequence.joint_state
        torch.testing.assert_close(hold.position, current.position[:, None].expand_as(hold.position))
        for derivative in (hold.velocity, hold.acceleration, hold.jerk):
            assert torch.count_nonzero(derivative) == 0

        # Longer braking cannot resolve a collision at the measured start.
        moving_blocked = current.clone()
        moving_blocked.velocity[:, 0] = 0.005
        rollout = mpc.metrics_rollout
        with patch.object(
            rollout, "compute_metrics_from_state", wraps=rollout.compute_metrics_from_state,
        ) as evaluate:
            blocked_res = mpc.optimize_action_sequence(moving_blocked)
            evaluate.assert_called_once()
        assert blocked_res.failure_reasons & MPCFailureReason.WORLD_COLLISION
        assert blocked_res.deceleration_triggered is True
        # No command may be returned for the rejected brake.
        assert blocked_res.stop_required and blocked_res.action_sequence is None
        assert not bool(blocked_res.success.any())
        assert blocked_res.clone().stop_required
        assert mpc.optimize_next_action(current).next_action is None

        # Move obstacle far away -> safety guard clears and normal tracking resumes.
        mpc.scene_collision_checker.update_obstacle_pose(
            "blocker",
            Pose.from_list([3.0, 0.0, 0.85, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
        )
        with patch.object(mpc.optimizer, "optimize", wraps=mpc.optimizer.optimize) as optimize:
            clear_res = mpc.optimize_action_sequence(current)
            optimize.assert_called_once()
        assert clear_res.deceleration_triggered is False
        assert not clear_res.stop_required
        assert clear_res.status == MPCStatus.RECOVERING and clear_res.command_valid

        # Reject the optimizer trajectory only. The independently evaluated
        # braking trajectory must preserve motion and end at rest.
        moving = current.clone()
        moving.velocity[:, 0] = 0.005
        rollout = mpc.metrics_rollout
        original = rollout.compute_metrics_from_action

        def violate_limit(actions: torch.Tensor) -> RolloutMetrics:
            metrics = original(actions)
            constraints = metrics.costs_and_constraints.constraints
            limits = constraints.values[constraints.names.index("cspace")]
            limits[:, :8, 0] = 1.0
            return metrics

        with patch.object(rollout, "compute_metrics_from_action", side_effect=violate_limit):
            braking = mpc.optimize_action_sequence(moving)
        assert braking.deceleration_triggered and not braking.stop_required
        assert braking.status == MPCStatus.DECELERATING and braking.command_valid
        assert braking.clone().failure_reasons & MPCFailureReason.JOINT_LIMIT
        assert 0 < braking.action_sequence.velocity[0, 0, 0] < 0.005
        trajectory = braking.robot_state_sequence.joint_state
        assert trajectory.dt.item() == pytest.approx(braking.action_dt)
        assert trajectory.velocity[0, -1, 0] == 0
        assert braking.action_sequence.velocity[0, -1, 0] == 0
        assert braking.pose_task_metrics.max_relative_position_error.max() <= 0.008

        # Force rejection of the first braking candidate as well.
        validate = mpc._guard_valid
        reject_first = True

        def reject_short_stop(
            metrics: RolloutMetrics, steps: int, *, allow_escape: bool
        ) -> torch.Tensor:
            nonlocal reject_first
            valid = validate(metrics, steps, allow_escape=allow_escape)
            if not allow_escape and reject_first:
                reject_first = False
                return torch.zeros_like(valid)
            return valid

        with (
            patch.object(rollout, "compute_metrics_from_action", side_effect=violate_limit),
            patch.object(mpc, "_guard_valid", side_effect=reject_short_stop),
        ):
            retried = mpc.optimize_action_sequence(moving)
        assert not retried.stop_required
        assert retried.action_sequence.velocity[0, -1, 0] > 0
        assert retried.robot_state_sequence.joint_state.velocity[0, -1, 0] == 0
    finally:
        mpc.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_safety_guard_triggers_on_relative_error_and_auto_reseeds() -> None:
    """Strict relative-error guard triggers deceleration and invokes RRT reseed after N failures."""
    carry = BimanualCarryCfg(("tool1", "tool0"), orientation_policy="hold")
    cfg = carry.create_mpc_cfg(
        robot="dual_ur10e.yml",
        use_graph_seed=True,
        optimization_dt=0.025,
        interpolation_steps=4,
        warm_start_optimization_num_iters=25,
        cold_start_optimization_num_iters=50,
        max_relative_position_error=1e-6,
        auto_graph_reseed_after_failures=2,
        use_cuda_graph=True,
    )
    mpc = ModelPredictiveControl(cfg)
    try:
        current = _make_state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
        start_tools = mpc.compute_kinematics(current).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "tool1")
        mpc.setup(current, tool_relative_transform_target=relation)
        mpc.warmup_graph_seed(num_warmup_iterations=1)

        ref_goal = start_tools.get_link_pose("tool1", make_contiguous=True).clone()
        ref_goal.position[:, 2] += 0.08
        mpc.update_goal_tool_poses(relation.goal_from_reference_pose(ref_goal), run_ik=False)

        # Simulate a sudden single-arm tracking slip so immediate relative error exceeds 1e-6 m.
        slipped = current.clone()
        slipped.position[:, 0] += 0.15

        res1 = mpc.optimize_action_sequence(slipped)
        assert res1.deceleration_triggered is True
        assert res1.failure_reasons & MPCFailureReason.RELATIVE_POSE
        assert res1.graph_reseed_triggered is False
        assert res1.stop_required and res1.action_sequence is None

        res2 = mpc.optimize_action_sequence(slipped)
        assert res2.deceleration_triggered is True
        assert res2.graph_reseed_triggered is True
        assert res2.stop_required and res2.action_sequence is None
    finally:
        mpc.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("policy", ["hold", "free"])
def test_bimanual_carry_mpc_actively_dodges_approaching_obstacle(policy: str) -> None:
    """Reject an infeasible overhead dodge and execute a feasible lateral dodge."""
    carry = BimanualCarryCfg(("tool1", "tool0"), orientation_policy=policy)
    scene = Scene(
        cuboid=[
            Cuboid(name="dodger", dims=[0.10, 0.10, 0.10], pose=[3.0, 0.0, 0.85, 1, 0, 0, 0])
        ]
    )
    cfg = carry.create_mpc_cfg(
        robot="dual_ur10e.yml",
        scene_model=scene,
        collision_cache={"cuboid": 4},
        optimization_dt=0.025,
        deceleration_time=0.15 if policy == "free" else None,
        interpolation_steps=4,
        warm_start_optimization_num_iters=50,
        cold_start_optimization_num_iters=100,
        use_cuda_graph=True,
    )
    mpc = ModelPredictiveControl(cfg)
    try:
        current = _make_state(mpc.default_joint_position.clone().unsqueeze(0), mpc.joint_names)
        start_tools = mpc.compute_kinematics(current).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(start_tools, "tool1")
        mpc.setup(current, tool_relative_transform_target=relation)

        ref_start = start_tools.get_link_pose("tool1", make_contiguous=True).clone()
        mpc.update_goal_tool_poses(relation.goal_from_reference_pose(ref_start), run_ik=False)

        # Warm up a few steps in free space before introducing the obstacle.
        for _ in range(3):
            res = mpc.optimize_action_sequence(current)
            assert res.action_sequence is not None
            current = _make_state(res.action_sequence.position[:, -1, :].clone(), mpc.joint_names)

        # The fast overhead intrusion requires violating the hold policy.
        # Approach laterally at 1 mm per control update for the free rotation case.
        tool1_start = ref_start.position[0].clone()
        last_res = None
        for step in range(32 if policy == "hold" else 100):
            z_offset = max(0.02, 0.14 - 0.01 * step)
            x_offset = max(0.10, 0.18 - 0.001 * step)
            obs_pos = [
                float(tool1_start[0].item()) + (x_offset if policy == "free" else 0.0),
                float(tool1_start[1].item()),
                float(tool1_start[2].item()) + (z_offset if policy == "hold" else 0.0),
            ]
            mpc.scene_collision_checker.update_obstacle_pose(
                "dodger",
                Pose.from_list([*obs_pos, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
            )
            last_res = mpc.optimize_action_sequence(current)
            if last_res.stop_required:
                assert policy == "hold"
                assert last_res.deceleration_triggered
                assert last_res.action_sequence is None
                assert not bool(last_res.success.any())
                return
            assert last_res.action_sequence is not None
            seq = last_res.action_sequence
            current = JointState.from_position(
                seq.position[:, -1, :].clone(), joint_names=mpc.joint_names
            )
            current.velocity = (
                seq.velocity[:, -1, :].clone()
                if seq.velocity is not None
                else torch.zeros_like(current.position)
            )
            current.acceleration = (
                seq.acceleration[:, -1, :].clone()
                if seq.acceleration is not None
                else torch.zeros_like(current.position)
            )

        assert policy == "free", "Unsafe overhead escape was never stopped"
        assert last_res is not None
        final_tools = mpc.compute_kinematics(current).tool_poses
        tool1_final = final_tools.get_link_pose("tool1").position[0]
        displacement = float(torch.linalg.norm(tool1_final - tool1_start).item())
        assert last_res.pose_task_metrics is not None
        rel_pos_err = float(last_res.pose_task_metrics.max_relative_position_error.max().item())
        diag = (
            f"disp={displacement * 1000:.2f} mm, success={bool(last_res.success.all())}, "
            f"decel={last_res.deceleration_triggered}, rel_pos={rel_pos_err * 1000:.2f} mm"
        )
        assert displacement > 0.025, f"Expected active dodge > 25 mm ({diag})"
        assert bool(last_res.success.all()), f"MPC failed to reach collision-free dodge ({diag})"
        assert last_res.deceleration_triggered is False, f"Unexpected safety hold ({diag})"
        assert rel_pos_err < 0.008, f"Relative position error exceeded 8 mm ({diag})"
    finally:
        mpc.destroy()

def test_guard_rejects_worsening_and_new_contacts() -> None:
    """A clear prediction endpoint cannot excuse new or deeper penetration."""
    distances = torch.tensor([
        [[2., 0.], [1., 0.], [0., 0.]],
        [[2., 0.], [3., 0.], [0., 0.]],
        [[2., 0.], [0., 1.], [0., 0.]],
        [[0., 0.], [1., 0.], [0., 0.]],
    ], dtype=torch.float32)
    assert scene_window_valid(distances, 2).tolist() == [True, False, False, False]


def test_braking_preserves_initial_derivatives_and_stops() -> None:
    """The braking profile integrates measured acceleration and ends at rest."""
    state = _make_state(torch.zeros((1, 2), dtype=torch.float32), ["a", "b"])
    state.velocity[:] = torch.tensor([[0.1, -0.2]], dtype=torch.float32)
    state.acceleration[:] = 0.01
    seq = braking_sequence(state, 41, 4, 0.005, 0.15)
    torch.testing.assert_close(seq.velocity[:, 3], state.velocity)
    torch.testing.assert_close(seq.acceleration[:, 3], state.acceleration)
    assert 0.0 < seq.velocity[0, 4, 0] < 0.1
    assert torch.all(seq.velocity[:, -1] == 0)
    assert torch.all(seq.acceleration[:, -1] == 0)
    assert torch.all(seq.jerk[:, -1] == 0)
    torch.testing.assert_close(seq.position[:, -1], seq.position[:, -2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_attached_box_closed_loop(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify executed TCP positions after the complete obstacle sweep."""
    from curobo.examples.guides.bimanual_carry_mpc import run_bimanual_carry_mpc

    run_bimanual_carry_mpc(attach_box=True, steps=120)
    output = capsys.readouterr().out
    assert "[DONE] 120 MPC steps" in output, output
    assert float(output.rsplit("exec_goal_err=", 1)[1].split()[0]) < 5.0
    assert float(output.rsplit("peak_exec_rel_pos=", 1)[1].split()[0]) < 8.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("graph", [False, True])
def test_carry_resumes_original_goal_after_repeated_blockage(
    capsys: pytest.CaptureFixture[str], graph: bool
) -> None:
    """Two blockages must not cause restarts in collision or loss of the original goal."""
    from curobo.examples.guides.bimanual_carry_mpc import run_bimanual_carry_mpc

    run_bimanual_carry_mpc(attach_box=True, steps=120, stress=True, use_graph_seed=graph)
    output = capsys.readouterr().out
    assert "[DONE] 120 MPC steps" in output, output
    assert "stops=2 " in output and "recoveries=2 " in output, output
    assert "Latency | stop_entry | n=2 " in output
    assert "Latency | stopped | n=20 " in output
    assert "Latency | recovering | n=2 " in output
    assert "over_budget=" in output and "budget_ms=" in output
    assert "blocked_commands=0 blocked_reseeds=0 " in output, output
    assert float(output.rsplit("exec_goal_err=", 1)[1].split()[0]) < 5.0
    assert float(output.rsplit("peak_exec_rel_pos=", 1)[1].split()[0]) < 8.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_carry_deadline_recovery(capsys: pytest.CaptureFixture[str]) -> None:
    """Reject a cold solve and two consecutive late commands during an obstacle sweep."""
    from curobo.examples.guides.bimanual_carry_mpc import run_bimanual_carry_mpc

    with (
        patch("curobo._src.solver.solver_mpc.time") as clock,
        patch("curobo.examples.guides.bimanual_carry_mpc.time") as app_clock,
    ):
        # Step 55 misses the dispatch budget despite an on-time solver result.
        app_clock.perf_counter.side_effect = [
            value for i in range(120)
            for value in (float(i), i + (0.05 if i in (40, 41, 55) else 0.015))
        ]
        # Two warmup calls followed by 120 steps. Inject late steps 40 and 41.
        clock.perf_counter.side_effect = [
            value for i in range(122)
            for value in (float(i), i + (0.04 if i in (0, 42, 43) else 0.01))
        ]
        run_bimanual_carry_mpc(
            attach_box=True, steps=120, stress=True, solve_timeout_s=0.025,
        )
    output = capsys.readouterr().out
    assert "Warmup timeout" in output and "[DONE] 120 MPC steps" in output, output
    assert "timeouts=2 | longest_timeout_streak=2" in output, output
    assert "dispatch_timeouts=1" in output, output
    assert "stops=4 recoveries=4 blocked_commands=0" in output, output
    assert float(output.rsplit("exec_goal_err=", 1)[1].split()[0]) < 5.0


def test_zmp_plane_and_unloaded_contact() -> None:
    """Check moment translation and invalid vertical support force."""
    from curobo._src.robot.dynamics.dynamics_zmp import zmp_from_wrench

    wrench = torch.tensor([[2, -4, 0, 3, -1, 10]], dtype=torch.float32)
    torch.testing.assert_close(
        zmp_from_wrench(wrench, -0.2), torch.tensor([[0.34, 0.22]], dtype=torch.float32)
    )
    for force in (0.0, -1.0, torch.nan):
        wrench[0, 5] = force
        assert torch.isnan(zmp_from_wrench(wrench, 0.0)).all()


def test_carry_command_errors_include_intermediate_servo_ticks() -> None:
    """Check an interior slip, sign-equivalent rotations and a nonzero command offset."""
    from curobo.examples.guides.bimanual_carry_mpc import _command_tracking_errors

    names = ["other", "ref"]
    q = torch.zeros(1, 6, 2, 4, dtype=torch.float32)
    q[..., 0] = 1.0
    p = torch.zeros(1, 6, 2, 3, dtype=torch.float32)
    p[:, :, 0, 0] = 0.5
    planned = ToolPose(names, p, q)
    grasp = ToolRelativeTransformTarget.from_tool_pose(planned, "ref")
    actual = ToolPose(names, p[:, 2:5].clone(), -q[:, 2:5].clone())
    planned.position[:, 0, 0, 1] = 1.0
    planned.position[:, 3, 0, 1] = 0.002
    actual.position[:, 1, 0, 1] = 0.004
    actual.quaternion[:, 1, 0] = torch.tensor([math.cos(0.01), 0, 0, math.sin(0.01)])
    errors = _command_tracking_errors(planned, actual, grasp, 2)
    torch.testing.assert_close(errors, torch.tensor([0.002, 0.004, 0.002, 0.02]))


@pytest.mark.parametrize("braking", [False, True])
def test_carry_servo_interval_velocity(braking: bool) -> None:
    """The first interval uses measured velocity and braking retains its validated targets."""
    from unittest.mock import Mock

    from curobo.examples.guides.bimanual_carry_mpc import _step_state_from_result

    names = ["joint"]
    current = _make_state(torch.zeros(1, 1, dtype=torch.float32), names)
    current.velocity.fill_(0.2)
    seq = _make_state(torch.zeros(1, 3, 1, dtype=torch.float32), names)
    seq.velocity[0, :, 0] = torch.tensor([0.4, 0.1, 0.0])
    result = Mock(action_sequence=seq, deceleration_triggered=braking)
    servo = Mock()
    servo.step.return_value = current
    _step_state_from_result(result, names, current, servo)
    commands = torch.stack([call.args[0].velocity for call in servo.set_target.call_args_list])
    expected = [0.4, 0.1, 0.0] if braking else [0.3, 0.25, 0.05]
    torch.testing.assert_close(commands.flatten(), torch.tensor(expected, dtype=torch.float32))


def test_delayed_carry_feedback_uses_only_received_ticks_and_sent_targets() -> None:
    """A delayed packet cannot see the subsequent plant states or future noise."""
    from curobo.examples.guides.bimanual_carry_mpc import _carry_feedback

    names = ["joint"]
    q = torch.tensor([[[0.1], [0.3], [torch.nan], [torch.nan]]], dtype=torch.float32)
    samples = _make_state(q, names)
    samples.velocity.copy_(torch.tensor([[[1.0], [2.0], [torch.nan], [torch.nan]]]))
    samples.acceleration[:, 1] = 10.0
    noise = torch.tensor([[[0.01], [-0.01], [torch.nan], [torch.nan]]])
    targets = torch.tensor([[[torch.nan], [torch.nan], [3.0], [1.0]]])
    raw = _carry_feedback(samples, targets, noise, 0.1, 2, raw=True)
    assert raw.position.item() == pytest.approx(0.29)
    assert raw.velocity.item() == 2.0
    estimate = _carry_feedback(samples, targets, noise, 0.1, 2, raw=False)
    assert estimate.position.item() == pytest.approx(0.7)
    assert estimate.velocity.item() == 1.0
    assert estimate.acceleration.item() == pytest.approx(-20.0)
    assert estimate.joint_names == names
    assert samples.position[0, 1, 0].item() == pytest.approx(0.3)


def test_noise_only_carry_feedback_preserves_motion() -> None:
    """Average position noise after transporting samples to the same time."""
    from curobo.examples.guides.bimanual_carry_mpc import _carry_feedback

    q = torch.tensor([[[0.1], [0.3]]], dtype=torch.float32)
    samples = _make_state(q, ["joint"])
    samples.velocity[:, 1] = 2.0
    samples.acceleration[:, 1] = 20.0
    noise = torch.tensor([[[0.01], [-0.01]]], dtype=torch.float32)
    state = _carry_feedback(samples, torch.zeros_like(q), noise, 0.1, 0, raw=False)
    assert state.position.item() == pytest.approx(0.3)
    assert state.velocity.item() == 2.0
    assert state.acceleration.item() == 20.0


@pytest.mark.parametrize("options", [
    {"feedback_delay_ticks": -1},
    {"feedback_delay_ticks": 4},
    {"feedback_noise_std": -0.0001},
    {"feedback_noise_std": float("nan")},
    {"visualize": True, "feedback_delay_ticks": 1},
])
def test_invalid_carry_feedback_options(options: dict) -> None:
    """Reject missing telemetry windows and invalid noise before building a solver."""
    from curobo.examples.guides.bimanual_carry_mpc import run_bimanual_carry_mpc

    with pytest.raises(ValueError, match="Feedback"):
        run_bimanual_carry_mpc(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_carry_recovers_with_delayed_joint_feedback(capsys: pytest.CaptureFixture[str]) -> None:
    """Compensated feedback must resume after each stop without dispatching blocked commands."""
    from curobo.examples.guides.bimanual_carry_mpc import run_bimanual_carry_mpc

    run_bimanual_carry_mpc(
        attach_box=True, steps=120, stress=True,
        feedback_delay_ticks=2, feedback_noise_std=0.0001,
    )
    output = capsys.readouterr().out
    assert "mode=compensated | delay=50.00 ms" in output, output
    assert "stops=2 recoveries=2 blocked_commands=0 blocked_reseeds=0" in output, output
    assert "[DONE] 120 MPC steps" in output, output
    assert float(output.rsplit("exec_goal_err=", 1)[1].split()[0]) < 5.0
