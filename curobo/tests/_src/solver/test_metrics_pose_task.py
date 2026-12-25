# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical task diagnostics use valid samples and remain independent of deadbands."""

from __future__ import annotations

import math

import pytest
import torch

from curobo._src.solver.metrics_pose_task import RelativeErrorGraph, compute_pose_task_metrics
from curobo._src.solver.solver_trajopt_result import TrajOptSolverResult
from curobo.types import (
    DeviceCfg,
    GoalToolPose,
    ToolPose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolRelativeTransformTarget,
)


@pytest.mark.parametrize("allow_tf32", [False, True])
@pytest.mark.parametrize("horizon", [3, 257])
def test_oblique_upright_metrics_preserve_physical_tilt_on_cuda(
    monkeypatch: pytest.MonkeyPatch, allow_tf32: bool, horizon: int,
) -> None:
    """Non-cardinal free axes must remain supported and accurate under runtime TF32 settings."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for TF32 precision regression")
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", allow_tf32)
    device = DeviceCfg(device=torch.device("cuda:0"))
    axis = torch.tensor([1., 2., 3.], **device.as_torch_dict())
    axis /= axis.norm()
    perpendicular = torch.linalg.cross(axis, axis.new_tensor([1., 0., 0.]))
    perpendicular /= perpendicular.norm()
    # A 0.4 rad free turn followed by a perpendicular 0.01 rad tilt.
    v0, v1 = perpendicular * math.sin(0.005), axis * math.sin(0.2)
    w0, w1 = math.cos(0.005), math.cos(0.2)
    quaternion = torch.cat(((w0 * w1 - (v0 * v1).sum()).reshape(1),
                            w0 * v1 + w1 * v0 + torch.linalg.cross(v0, v1)))
    poses = ToolPose(["ref", "other"], torch.zeros((1, horizon, 2, 3), **device.as_torch_dict()),
                     quaternion.reshape(1, 1, 1, 4).repeat(1, horizon, 2, 1))
    goals = GoalToolPose(["ref", "other"], torch.zeros((1, 1, 2, 1, 3), **device.as_torch_dict()),
                        axis.new_tensor([1., 0., 0., 0.]).reshape(1, 1, 1, 1, 4).repeat(1, 1, 2, 1, 1))
    result = compute_pose_task_metrics(
        poses, torch.tensor([horizon], device=axis.device), 1, 1, goal_tool_poses=goals,
        tool_pose_criteria={"ref": ToolPoseCriteria.hold_orientation(
            orientation_tolerance=0.02, free_rotation_axis=(1., 2., 3.), device_cfg=device,
        )},
    )
    assert result.path_rotation_modes == ["upright", "disabled"]
    torch.testing.assert_close(result.max_path_rotation_error[0, 0, 0], axis.new_tensor(0.01),
                               atol=3e-6, rtol=0.)
    assert torch.backends.cuda.matmul.allow_tf32 == allow_tf32


def _task() -> dict:
    """Build two lanes with different valid horizons and nontrivial raw errors."""
    device = DeviceCfg(device=torch.device("cpu"))
    quaternion = torch.zeros(2, 4, 2, 4)
    quaternion[..., 0] = 1.0
    position = torch.zeros(2, 4, 2, 3)
    position[:, :, 1, 0] = 1.0
    position[0, 1, 1, 0] += 0.001  # Nonzero inside a deliberately large deadband.
    quaternion[0, 1, 1] = torch.tensor([math.cos(0.005), 0.0, 0.0, math.sin(0.005)])
    position[0, 3] = torch.nan  # Padding cannot pollute the summary.
    quaternion[0, 3] = torch.nan
    return dict(
        tool_poses=ToolPose(["ref", "other"], position, quaternion),
        valid_steps=torch.tensor([3, 4]), batch_size=1, num_seeds=2,
        relative_target=ToolRelativeTransformTarget(
            "ref", ["ref", "other"],
            torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]]),
            torch.tensor([[[1.0, 0.0, 0.0, 0.0]]]).repeat(1, 2, 1),
        ),
        relative_target_indices=torch.zeros(2, 1, dtype=torch.int32),
        relative_criteria={"other": ToolRelativeTransformCriteria.rigid(
            position_tolerance=0.1, orientation_tolerance=0.1, device_cfg=device,
        )},
    )


def test_raw_errors_ignore_deadbands_padding_and_quaternion_sign() -> None:
    arguments = _task()
    result = compute_pose_task_metrics(**arguments)
    assert result.relative_tool_frames == ["other"]
    torch.testing.assert_close(result.valid_steps, torch.tensor([[3, 4]]))
    torch.testing.assert_close(
        result.max_relative_position_error, torch.tensor([[[0.0, 0.001], [0.0, 0.0]]]),
        atol=1e-7, rtol=1e-5,
    )
    torch.testing.assert_close(
        result.max_relative_rotation_error, torch.tensor([[[0.0, 0.01], [0.0, 0.0]]]),
    )
    arguments["tool_poses"].quaternion.neg_()
    signed = compute_pose_task_metrics(**arguments)
    torch.testing.assert_close(
        signed.max_relative_rotation_error, result.max_relative_rotation_error
    )


@pytest.mark.parametrize("counts", [[0, 4], [5, 4], [3, 0]])
def test_invalid_valid_horizon_reports_infinity(counts: list[int]) -> None:
    arguments = _task()
    arguments["valid_steps"] = torch.tensor(counts)
    result = compute_pose_task_metrics(**arguments)
    invalid = (arguments["valid_steps"] < 1) | (arguments["valid_steps"] > 4)
    assert torch.isinf(result.max_relative_position_error[0, invalid, 1]).all()


@pytest.mark.parametrize("tilt", [0.0, 0.2, math.pi - 1e-4, math.pi])
@pytest.mark.parametrize("axis", [(0.0, 0.0, 1.0), (0.0, 1.0, 1.0)])
def test_upright_reports_tilt_and_not_free_turn(tilt: float, axis: tuple) -> None:
    arguments = _task()
    arguments["relative_criteria"] = None
    arguments["relative_target"] = None
    poses = arguments["tool_poses"]
    poses.position.zero_()
    direction = torch.tensor(axis)
    direction /= direction.norm()
    # A pi turn about the directed axis is free; tilt is about perpendicular X.
    poses.quaternion[..., 0] = 0.0
    poses.quaternion[..., 1:] = direction
    poses.quaternion[:, 1, 0, 1:] = (
        math.cos(tilt / 2) * direction
        + math.sin(tilt / 2) * torch.linalg.cross(torch.tensor([1.0, 0.0, 0.0]), direction)
    )
    arguments.update(
        goal_tool_poses=GoalToolPose(
            ["ref", "other"], torch.zeros(1, 1, 2, 1, 3),
            torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 1, 2, 1, 1),
        ),
        goal_indices=torch.zeros(2, 1, dtype=torch.int32),
        tool_pose_criteria={"ref": ToolPoseCriteria.hold_orientation(
            orientation_tolerance=0.02, free_rotation_axis=axis,
            device_cfg=DeviceCfg(device=torch.device("cpu")),
        )},
    )
    result = compute_pose_task_metrics(**arguments)
    assert result.path_rotation_modes == ["upright", "disabled"]
    torch.testing.assert_close(result.max_path_rotation_error[0, :, 0], torch.full((2,), tilt))
    torch.testing.assert_close(result.terminal_rotation_error[0, :, 0], torch.full((2,), math.pi))


def test_seed_selection_clone_and_batch_copy_keep_corresponding_metrics() -> None:
    result = compute_pose_task_metrics(**_task())
    selected = result.select_seeds(torch.tensor([[1]]))
    torch.testing.assert_close(selected.valid_steps, torch.tensor([[4]]))
    assert selected.max_relative_position_error.shape == (1, 1, 2)
    assert not selected.max_relative_position_error.any()
    cloned = selected.clone()
    selected.max_relative_position_error.fill_(10)
    assert not cloned.max_relative_position_error.any()
    cloned.copy_at_batch_indices(selected, torch.tensor([True]))
    assert (cloned.max_relative_position_error == 10).all()


@pytest.mark.parametrize("steps", [1, 3, 4])
def test_uniform_mpc_window_matches_per_lane_counts(steps: int) -> None:
    """A shared prefix must ignore padding and select the same terminal poses."""
    args = _task()
    args.update(
        goal_tool_poses=GoalToolPose(
            ["ref", "other"], torch.zeros(1, 1, 2, 1, 3),
            torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 1, 2, 1, 1),
        ),
        tool_pose_criteria={"ref": ToolPoseCriteria.hold_orientation(
            orientation_tolerance=0.02, device_cfg=DeviceCfg(device=torch.device("cpu")),
        )},
        valid_steps=torch.full((1, 2), steps, dtype=torch.int32),
    )
    expected = compute_pose_task_metrics(**args)
    args["valid_steps"] = steps
    actual = compute_pose_task_metrics(**args)
    for field in (
        "valid_steps", "max_relative_position_error", "max_relative_rotation_error",
        "max_path_rotation_error", "terminal_position_error", "terminal_rotation_error",
    ):
        torch.testing.assert_close(getattr(actual, field), getattr(expected, field))


def test_expanded_constant_goal_is_a_hold_policy() -> None:
    arguments = _task()
    arguments.update(
        goal_tool_poses=GoalToolPose(
            ["ref", "other"], torch.zeros(1, 4, 2, 1, 3),
            torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(1, 4, 2, 1, 1),
        ),
        tool_pose_criteria={"ref": ToolPoseCriteria.hold_orientation(
            orientation_tolerance=0.02, device_cfg=DeviceCfg(device=torch.device("cpu")),
        )},
    )
    result = compute_pose_task_metrics(**arguments)
    assert result.path_rotation_modes == ["hold", "disabled"]
    assert not result.max_path_rotation_error.any()
    arguments["tool_pose_criteria"]["ref"].path_rotation_axis_scale *= 2
    result = compute_pose_task_metrics(**arguments)
    assert result.path_rotation_modes == ["unsupported", "disabled"]
    assert result.max_path_rotation_error[..., 0].isnan().all()


def test_target_routes_and_result_merges_preserve_each_problem() -> None:
    arguments = _task()
    arguments.update(batch_size=2, num_seeds=1)
    poses = arguments["tool_poses"]
    poses.position.zero_()
    poses.position[0, :, 1, 0] = 2.0
    poses.position[1, :, 1, 0] = 1.0
    poses.quaternion.zero_()
    poses.quaternion[..., 0] = 1.0
    target = arguments["relative_target"]
    target.position = target.position.repeat(2, 1, 1)
    target.position[1, 1, 0] = 2.0
    target.quaternion = target.quaternion.repeat(2, 1, 1)
    arguments["relative_target_indices"] = torch.tensor([[1], [0]], dtype=torch.int32)
    metrics = compute_pose_task_metrics(**arguments)
    assert not metrics.max_relative_position_error.any()
    first = TrajOptSolverResult(
        success=torch.ones(2, 1, dtype=torch.bool), pose_task_metrics=metrics
    )
    second = first.clone()
    assert second.pose_task_metrics is not first.pose_task_metrics
    second.pose_task_metrics.max_relative_position_error.fill_(2.0)
    first.copy_at_batch_indices(second, torch.tensor([False, True]))
    assert not first.pose_task_metrics.max_relative_position_error[0].any()
    assert (first.pose_task_metrics.max_relative_position_error[1] == 2.0).all()
    second.pose_task_metrics.max_relative_position_error.fill_(3.0)
    second.success[1] = False
    first.copy_successful_solutions(second)
    assert (first.pose_task_metrics.max_relative_position_error[0] == 3.0).all()
    assert (first.pose_task_metrics.max_relative_position_error[1] == 2.0).all()


def test_no_active_task_has_no_diagnostics() -> None:
    arguments = _task()
    arguments["relative_criteria"] = None
    assert compute_pose_task_metrics(**arguments) is None


def test_invalid_valid_pose_is_not_hidden_by_padding_or_deadbands() -> None:
    arguments = _task()
    arguments["tool_poses"].quaternion[0, 1, 0].zero_()
    result = compute_pose_task_metrics(**arguments)
    assert torch.isinf(result.max_relative_position_error[0, 0, 1])
    assert torch.isinf(result.max_relative_rotation_error[0, 0, 1])


def test_result_metrics_cannot_silently_merge_different_task_layouts() -> None:
    metrics = compute_pose_task_metrics(**_task())
    first = TrajOptSolverResult(
        success=torch.ones(1, 2, dtype=torch.bool), pose_task_metrics=metrics
    )
    second = first.clone()
    second.pose_task_metrics.tool_frames.reverse()
    original = first.pose_task_metrics.max_relative_position_error.clone()
    with pytest.raises(ValueError, match="different frames"):
        first.copy_at_batch_indices(second, torch.tensor([True]))
    torch.testing.assert_close(first.pose_task_metrics.max_relative_position_error, original)
    second.pose_task_metrics = None
    with pytest.raises(ValueError, match="different pose task metrics availability"):
        first.copy_successful_solutions(second)


def test_symmetric_metrics_include_reverse_error_and_preserve_policy() -> None:
    """A forward-perfect translation can still have reverse translation error."""
    arguments=_task()
    arguments['tool_poses'].position[0,1,1,0]=1.
    arguments['relative_symmetric']=True
    summary=compute_pose_task_metrics(**arguments)
    assert summary.relative_symmetric
    assert float(summary.max_relative_position_error[0,0,1]) > 0.009
    assert summary.clone().relative_symmetric
    incompatible=summary.clone()
    incompatible.relative_symmetric=False
    with pytest.raises(ValueError,match='policies'):
        summary.copy_at_batch_indices(incompatible,torch.tensor([True]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_relative_graph_replays_fresh_targets_routes_and_fk() -> None:
    """A prefix check and full result share a graph but own independent reductions."""
    args = _task()
    poses = args["tool_poses"]
    target = args["relative_target"]
    args["tool_poses"] = ToolPose(poses.tool_frames, poses.position.cuda(), poses.quaternion.cuda())
    args["relative_target"] = ToolRelativeTransformTarget(
        "ref", target.tool_frames, target.position.cuda().repeat(2, 1, 1),
        target.quaternion.cuda().repeat(2, 1, 1),
    )
    routes = args["relative_target_indices"].cuda()
    args["relative_target_indices"] = routes
    args["relative_symmetric"] = True
    graph = RelativeErrorGraph()
    first = compute_pose_task_metrics(**args, relative_graph=graph)
    saved = first.clone()
    args["relative_target"].position[1, 1, 0] += 0.1
    routes[1] = 1
    args["tool_poses"].quaternion[1, 3, 1] = 0
    for count in (2, 4):
        args["valid_steps"] = torch.tensor([3, count], device="cuda")
        expected = compute_pose_task_metrics(**args)
        actual = compute_pose_task_metrics(**args, relative_graph=graph)
        for field in ("max_relative_position_error", "max_relative_rotation_error"):
            torch.testing.assert_close(getattr(actual, field), getattr(expected, field))
            torch.testing.assert_close(getattr(first, field), getattr(saved, field))
