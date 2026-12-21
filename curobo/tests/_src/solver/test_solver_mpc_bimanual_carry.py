# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit and GPU integration tests for bimanual rigid-carry MPC."""

from __future__ import annotations

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
import yaml

from curobo.content import get_robot_configs_path
from curobo.model_predictive_control import (
    BimanualCarryCfg,
    ModelPredictiveControl,
    ModelPredictiveControlCfg,
)
from curobo.scene import Cuboid, Scene
from curobo.types import DeviceCfg, JointState, Pose, ToolRelativeTransformTarget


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
        pose_criteria = cost["tool_pose_cfg"]["tool_pose_criteria"]
        assert ("tool1" in pose_criteria) == (policy != "free")
        com = cost.get("com_support_cfg")
        if region:
            assert com is not None and com["weight"] > 0 and com["center_weight"] > 0
        else:
            assert com is None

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

        mpc.setup(current, tool_relative_transform_target=relation)

        ref_start = start_tools.get_link_pose("tool1", make_contiguous=True)
        ref_goal = ref_start.clone()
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
    finally:
        mpc.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_scoped_payload_geometry_and_inertia() -> None:
    """MPCSolver supports geometry-only and inertial scoped payloads with rollback."""
    robot_cfg = _dual_ur_with_attachment("carry_box")
    carry = BimanualCarryCfg(("tool1", "tool0"), orientation_policy="hold")
    cfg = carry.create_mpc_cfg(
        robot=robot_cfg,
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
            assert float(kp.get_link_masses_com("carry_box")[3].item()) == pytest.approx(
                float(orig_mass_com[3].item()) + 1.0, abs=1e-5
            )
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

        # Teleport a large obstacle directly onto tool1 -> must collide and trigger safety guard.
        tool1_pos = start_tools.get_link_pose("tool1").position[0].cpu().tolist()
        mpc.scene_collision_checker.update_obstacle_pose(
            "blocker",
            Pose.from_list([*tool1_pos, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
        )
        blocked_res = mpc.optimize_action_sequence(current)
        assert blocked_res.deceleration_triggered is True
        assert blocked_res.action_sequence is not None
        # With zero starting velocity, deceleration fallback holds near the current configuration.
        max_delta = float(
            (blocked_res.action_sequence.position[0, -1] - current.position[0]).abs().max().item()
        )
        assert max_delta < 1e-3

        # Move obstacle far away -> safety guard clears and normal tracking resumes.
        mpc.scene_collision_checker.update_obstacle_pose(
            "blocker",
            Pose.from_list([3.0, 0.0, 0.85, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
        )
        clear_res = mpc.optimize_action_sequence(current)
        assert clear_res.deceleration_triggered is False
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
        assert res1.graph_reseed_triggered is False

        res2 = mpc.optimize_action_sequence(slipped)
        assert res2.deceleration_triggered is True
        assert res2.graph_reseed_triggered is True
    finally:
        mpc.destroy()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bimanual_carry_mpc_actively_dodges_approaching_obstacle() -> None:
    """An obstacle grazing tool1 triggers active avoidance while preserving closed-chain carry."""
    carry = BimanualCarryCfg(("tool1", "tool0"), orientation_policy="hold")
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

        # Smoothly approach tool1 from above (0.14 m -> 0.02 m) then hold so both arms
        # must actively dodge together while preserving the closed-chain carry relation.
        tool1_start = ref_start.position[0].clone()
        last_res = None
        for step in range(32):
            z_offset = max(0.02, 0.14 - 0.01 * step)
            obs_pos = [
                float(tool1_start[0].item()),
                float(tool1_start[1].item()),
                float(tool1_start[2].item()) + z_offset,
            ]
            mpc.scene_collision_checker.update_obstacle_pose(
                "dodger",
                Pose.from_list([*obs_pos, 1.0, 0.0, 0.0, 0.0], device_cfg=mpc.device_cfg),
            )
            last_res = mpc.optimize_action_sequence(current)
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
