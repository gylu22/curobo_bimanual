# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contracts for the public rigid-carry configuration composition."""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from curobo.motion_planner import BimanualCarryCfg, MotionPlanner, MotionPlannerCfg
from curobo.types import DeviceCfg, GoalToolPose, JointState, ToolRelativeTransformTarget


@pytest.mark.parametrize("region", [
    {"support_bounds": (-0.5, 0.5, -0.4, 0.4)},
    {"support_polygon": ((-0.5, -0.4), (0.5, -0.4), (0.0, 0.4))},
    {},
])
def test_optional_com_policy_is_consistent(region: dict) -> None:
    """Use smooth projection guidance and strict final acceptance, or omit CoM entirely."""
    carry = BimanualCarryCfg(("a", "b"), support_margin=0.01, **region)
    with patch.object(MotionPlannerCfg, "create") as factory:
        carry.create_planner_cfg("robot.yml", device_cfg=DeviceCfg(device=torch.device("cpu")))
    options = factory.call_args.kwargs
    for name in ("ik_optimizer_configs", "trajopt_optimizer_configs"):
        cost = options[name][0]["rollout"]["cost_cfg"].get("com_support_cfg")
        if not region:
            assert cost is None
        else:
            assert cost["weight"] > 0 and cost["center_weight"] > 0
            assert not cost.get("only_terminal_cost", False)
    for name in ("metrics_rollout", "graph_planner_rollout"):
        cost = options[name]["rollout"]["constraint_cfg"].get("com_support_cfg")
        if not region:
            assert cost is None
        else:
            assert cost["margin"] == 0.01 and cost["center_weight"] == 0
            assert cost["convert_to_binary"] == (name == "metrics_rollout")


@pytest.mark.parametrize("region", [
    {"support_bounds": (1.0, -1.0, -1.0, 1.0)},
    {"support_bounds": (-1.0, 1.0, -1.0, 1.0), "support_margin": 2.0},
    {"support_polygon": ((0.0, 0.0), (1.0, 0.0))},
    {"support_bounds": (-1.0, 1.0, -1.0, 1.0),
     "support_polygon": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))},
    {"support_margin": float("nan")},
    {"terminal_position_tolerance": -0.1},
])
def test_invalid_com_region_is_rejected(region: dict) -> None:
    """Reject invalid support geometry before constructing a solver."""
    with pytest.raises(ValueError):
        BimanualCarryCfg(("a", "b"), **region)


@pytest.mark.parametrize("policy", ["free", "hold", "upright"])
def test_matching_rollout_policies(policy: str) -> None:
    """Install consistent optimizer, acceptance and projection policies."""
    carry = BimanualCarryCfg(("left_tcp", "right_tcp"), orientation_policy=policy)
    with patch.object(MotionPlannerCfg, "create") as factory:
        carry.create_planner_cfg("robot.yml", device_cfg=DeviceCfg(device=torch.device("cpu")))
    options = factory.call_args.kwargs
    assert options["graph_planner_algorithm"] == "rrt"
    for name in ("ik_optimizer_configs", "trajopt_optimizer_configs"):
        cost = options[name][0]["rollout"]["cost_cfg"]
        relative = cost["tool_relative_transform_cfg"]
        assert relative["reference_tool_frame"] == "left_tcp"
        assert relative["symmetric"] and relative["enforce_path_tolerance"]
        assert set(relative["tool_relative_transform_criteria"]) == {"right_tcp"}
        criterion = relative["tool_relative_transform_criteria"]["right_tcp"]
        assert criterion.tolerance.device.type == "cpu"
        assert float(criterion.tolerance[0]) == pytest.approx(0.003 * 0.6)
        assert bool(cost["tool_pose_cfg"]["tool_pose_criteria"]) == (policy != "free")
    metrics = options["metrics_rollout"]["rollout"]
    assert metrics["constraint_cfg"]["tool_relative_transform_cfg"]["enforce_path_tolerance"]
    graph = options["graph_planner_rollout"]["rollout"]
    if policy != "free":
        criteria = graph["constraint_cfg"]["tool_pose_cfg"]["tool_pose_criteria"]["left_tcp"]
        assert bool(criteria.enforce_path_tolerance)
        assert not bool(criteria.path_position_projector.any())


@pytest.mark.parametrize("kwargs", [
    {"tool_frames": ("a", "a")},
    {"tool_frames": ("a",)},
    {"tool_frames": "ab"},
    {"reference_tool_frame": "absent"},
    {"orientation_policy": "invalid"},
    {"position_tolerance": float("nan")},
    {"orientation_tolerance": -1.0},
    {"optimization_tolerance_scale": 1.1},
    {"upright_axis": (0.0, 0.0, 0.0)},
])
def test_invalid_task_configuration(kwargs: dict) -> None:
    """Reject ambiguous frames and invalid physical policies before allocation."""
    options = {"tool_frames": ("a", "b"), **kwargs}
    with pytest.raises(ValueError):
        BimanualCarryCfg(**options)


@pytest.mark.parametrize("options", [
    {"ik_metrics_rollout": "metrics_base.yml"},
    {"max_batch_size": 2},
    {"graph_planner_algorithm": "prm"},
])
def test_custom_rollout_overrides_are_rejected(options: dict) -> None:
    """Do not allow caller overrides to silently remove the carry contract."""
    carry = BimanualCarryCfg(("a", "b"))
    with pytest.raises(ValueError):
        carry.create_planner_cfg("robot.yml", **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("policy", ["free", "hold", "upright"])
@pytest.mark.parametrize("reference", ["tool0", "tool1"])
def test_public_carry_planner_reuses_graph_and_final_acceptance(
    policy: str, reference: str
) -> None:
    """Plan repeated two-tool requests through the original public planner."""
    carry = BimanualCarryCfg(("tool0", "tool1"), reference_tool_frame=reference,
                             orientation_policy=policy)
    config = carry.create_planner_cfg(
        "dual_ur10e.yml", num_ik_seeds=16, num_trajopt_seeds=2,
        use_cuda_graph=True, enable_inverse_dynamics=False,
    )
    planner = MotionPlanner(config)
    try:
        start = JointState.from_position(
            planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
        )
        initial = planner.compute_kinematics(start).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(initial, reference)
        for height in (0.01, 0.02):
            goals = initial.to_dict()
            for pose in goals.values():
                pose.position = pose.position.clone()
                pose.position[:, 2] += height
            with pytest.raises(ValueError, match="tool_relative_transform_target"):
                planner.plan_pose(GoalToolPose.from_poses(goals), start)
            result = planner.plan_pose(
                GoalToolPose.from_poses(goals), start,
                tool_relative_transform_target=relation, max_attempts=2,
                enable_graph_attempt=0 if height == 0.02 else 1,
            )
            assert result is not None and bool(result.success.all())
            assert result.pose_task_metrics is not None
            assert float(result.pose_task_metrics.max_relative_position_error.max()) <= 0.003
            assert float(result.pose_task_metrics.max_relative_rotation_error.max()) <= 0.02
            if policy != "free":
                index = result.pose_task_metrics.tool_frames.index(reference)
                error = result.pose_task_metrics.max_path_rotation_error[..., index]
                assert float(error.max()) <= 0.02
    finally:
        planner.destroy()


def test_carry_defaults_use_faithful_seed_fitting() -> None:
    """Apply tight closed-chain seed fitting defaults while allowing explicit overrides."""
    carry = BimanualCarryCfg(("left_tcp", "right_tcp"))
    with patch.object(MotionPlannerCfg, "create") as factory:
        carry.create_planner_cfg("robot.yml", device_cfg=DeviceCfg(device=torch.device("cpu")))
    options = factory.call_args.kwargs
    assert options["num_knots"] == 24
    assert options["graph_seed_acceleration_regularization"] == pytest.approx(0.01)
    assert options["graph_seed_timing_regularization"] == pytest.approx(0.0)
    assert options["graph_seed_irls_iterations"] == 1

    # Explicit caller overrides still win.
    with patch.object(MotionPlannerCfg, "create") as factory:
        carry.create_planner_cfg(
            "robot.yml",
            device_cfg=DeviceCfg(device=torch.device("cpu")),
            num_knots=16,
            graph_seed_timing_regularization=2.5,
        )
    override_options = factory.call_args.kwargs
    assert override_options["num_knots"] == 16
    assert override_options["graph_seed_timing_regularization"] == pytest.approx(2.5)


@pytest.mark.parametrize("bad_kwargs", [
    {"graph_seed_acceleration_regularization": -0.1},
    {"graph_seed_acceleration_regularization": float("nan")},
    {"graph_seed_acceleration_regularization": float("inf")},
    {"graph_seed_timing_regularization": -1.0},
    {"graph_seed_timing_regularization": True},
    {"graph_seed_irls_iterations": 0},
    {"graph_seed_irls_iterations": -2},
    {"graph_seed_irls_iterations": True},
])
def test_motion_planner_cfg_rejects_invalid_graph_seed_fitter_overrides(bad_kwargs: dict) -> None:
    """Validate optional graph-seed fitter overrides at config construction."""
    with pytest.raises(ValueError):
        MotionPlannerCfg(
            ik_solver_config=object(),
            trajopt_solver_config=object(),
            **bad_kwargs,
        )
