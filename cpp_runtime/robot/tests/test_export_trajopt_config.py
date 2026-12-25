# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check native dense-buffer defaults against the shared Python configuration."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cpp_runtime.robot.tools.export_robot_aot import (
    _validate_native_task_constraints,
    build_ik_tensors,
    build_rrt_tensors,
    build_trajopt_config,
    build_trajopt_tensors,
)
from curobo.types import ContentPath


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("num_knots", [16, 1024])
def test_default_dense_capacity_matches_python(num_knots: int) -> None:
    """Use 1024 samples for small splines and grow to cover larger layouts."""
    robot = Path(ContentPath(robot_config_file="franka.yml").get_robot_configuration_path())
    config, _, _ = build_trajopt_config(robot, max_seeds=4, num_knots=num_knots)

    assert config.interpolation_buffer_size == max(1024, config.minimum_interpolation_buffer_size)
    if num_knots == 16:
        assert config.interpolation_buffer_size == 1024
    else:
        assert config.interpolation_buffer_size > 1024


def test_explicit_dense_capacity_is_preserved() -> None:
    """Allow deployments to reserve a larger buffer explicitly."""
    robot = Path(ContentPath(robot_config_file="franka.yml").get_robot_configuration_path())
    config, _, _ = build_trajopt_config(robot, max_seeds=4, interpolation_buffer_size=2048)

    assert config.interpolation_buffer_size == 2048


def test_dense_capacity_below_layout_minimum_is_rejected() -> None:
    """Reject undersized native artifacts rather than truncating trajectories."""
    robot = Path(ContentPath(robot_config_file="franka.yml").get_robot_configuration_path())
    with pytest.raises(ValueError, match="interpolation buffer needs at least"):
        build_trajopt_config(robot, max_seeds=4, interpolation_buffer_size=2)


def test_export_rejects_symmetric_relative_constraints() -> None:
    """Do not silently drop a Python-only symmetric constraint in native artifacts."""
    relative = SimpleNamespace(symmetric=True)
    rollout = SimpleNamespace(cost_cfg=SimpleNamespace(tool_relative_transform_cfg=relative))
    with pytest.raises(ValueError, match="symmetric"):
        build_trajopt_tensors(None, SimpleNamespace(metrics_rollout_config=None), rollout, None)


@pytest.mark.parametrize("role", ["cost_cfg", "constraint_cfg", "convergence_cfg", "hybrid_cost_constraint_cfg"])
@pytest.mark.parametrize("feature", ["relative", "relative_soft", "pose_path", "com", "zmp"])
@pytest.mark.parametrize("builder", ["ik", "trajopt", "rrt"])
def test_export_rejects_unrepresented_transport_features(
    role: str, feature: str, builder: str
) -> None:
    """Unsupported Python tasks must fail before any deployment tensors are collected."""
    if feature in ("relative", "relative_soft"):
        manager = {"tool_relative_transform_cfg": {
            "symmetric": False, "enforce_path_tolerance": feature == "relative",
            "weight": torch.ones(2, dtype=torch.float32),
        }}
    elif feature == "pose_path":
        manager = {"tool_pose_cfg": {"tool_pose_criteria": {
            "tool": {"enforce_path_tolerance": True},
        }}}
    elif feature == "zmp":
        manager = {"com_support_cfg": {"weight": [0.0], "zmp_weight": 1.0}}
    else:
        manager = {"com_support_cfg": {"weight": torch.ones(1, dtype=torch.float32)}}
    rollout = SimpleNamespace(**{role: SimpleNamespace(**manager)})
    with pytest.raises(ValueError, match="C\\+\\+ export does not support"):
        if builder == "ik":
            build_ik_tensors(None, None, 1, {"rollout": {role: manager}}, None)
        elif builder == "rrt":
            resources = SimpleNamespace(config=SimpleNamespace(rollout_config=rollout))
            build_rrt_tensors(None, resources, None)
        else:
            build_trajopt_tensors(None, SimpleNamespace(metrics_rollout_config=None), rollout, None)


def test_export_rejects_metrics_only_path_criteria() -> None:
    """Validate final acceptance criteria as well as the optimizer objective."""
    criteria = {"enforce_path_tolerance": True}
    metrics = SimpleNamespace(convergence_cfg=SimpleNamespace(
        tool_pose_cfg={"default_tool_pose_criteria": criteria}))
    with pytest.raises(ValueError, match="tool-pose path criteria"):
        build_trajopt_tensors(None, SimpleNamespace(metrics_rollout_config=metrics), None, None)


def test_export_accepts_disabled_transport_costs() -> None:
    """Zero-weight inactive task costs do not prevent ordinary native export."""
    _validate_native_task_constraints({"cost_cfg": {
        "tool_relative_transform_cfg": {
            "symmetric": False, "weight": [0.0, 0.0], "enforce_path_tolerance": False},
        "tool_pose_cfg": {"default_tool_pose_criteria": {"enforce_path_tolerance": False}},
        "com_support_cfg": {"weight": [0.0]},
    }})
