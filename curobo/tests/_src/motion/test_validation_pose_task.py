# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strict pose tasks reject boundary conflicts before launching optimization."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from curobo._src.cost.cost_tool_pose import ToolPoseCost
from curobo._src.cost.cost_tool_pose_cfg import ToolPoseCostCfg
from curobo._src.cost.cost_tool_relative_transform import ToolRelativeTransformCost
from curobo._src.cost.cost_tool_relative_transform_cfg import ToolRelativeTransformCostCfg
from curobo._src.motion.motion_planner import MotionPlanner
from curobo._src.motion.validation_pose_task import PoseTaskValidator
from curobo._src.util.warp import init_warp
from curobo.kinematics import Kinematics, KinematicsCfg
from curobo.types import (
    GoalToolPose,
    JointState,
    Pose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolRelativeTransformTarget,
)


@pytest.fixture(scope="module")
def model() -> Kinematics:
    init_warp(quiet=True)
    return Kinematics(KinematicsCfg.from_robot_yaml_file("dual_ur10e.yml"))


def _task(model: Kinematics, free_axis: tuple[float, float, float] | None = None) -> tuple:
    """Reuse production costs with a light rollout container."""
    frames = model.tool_frames
    relative = ToolRelativeTransformCost(ToolRelativeTransformCostCfg(
        weight=[1.0, 1.0], reference_tool_frame=frames[0], tool_frames=frames,
        enforce_path_tolerance=True,
        tool_relative_transform_criteria={frames[1]: ToolRelativeTransformCriteria.rigid(
            position_tolerance=0.003, orientation_tolerance=0.02,
        )},
    ))
    pose = ToolPoseCost(ToolPoseCostCfg(
        weight=[1.0, 1.0], tool_frames=frames,
        tool_pose_criteria={frames[0]: ToolPoseCriteria.hold_orientation(
            orientation_tolerance=0.02, free_rotation_axis=free_axis,
        )},
    ))
    rollout = SimpleNamespace(
        get_cost_component_by_name=lambda _: [relative], device_cfg=model.device_cfg,
        metrics_convergence_manager=SimpleNamespace(
            has_cost=lambda _: True, get_cost=lambda _: pose,
        ),
    )
    check = PoseTaskValidator(rollout)
    start = JointState.from_position(
        model.default_joint_state.position.view(1, -1), joint_names=model.joint_names,
    )
    initial = model.compute_kinematics(start).tool_poses
    relation = ToolRelativeTransformTarget.from_tool_pose(initial, frames[0])
    goal = relation.goal_from_reference_pose(initial.get_link_pose(frames[0], True))
    goal.position[..., 2] += 0.02
    return check, start, relation, goal, relative, pose


def test_preflight_accepts_transport_and_reuses_buffers(model: Kinematics) -> None:
    check, start, relation, goal, source, _ = _task(model)
    pointer = check._relative[0][1]._out_cost.data_ptr()
    assert check.validate(goal, start, relation, model)
    goal.position[..., 2] += 0.02
    goal.quaternion.neg_()  # Quaternion signs do not change the physical task.
    assert check.validate(goal, start, relation, model)
    assert check._relative[0][1]._out_cost.data_ptr() == pointer
    source.update_tool_relative_transform_criteria({
        model.tool_frames[1]: ToolRelativeTransformCriteria.disabled(),
    })
    goal.position[..., 1, :, 0] += 0.5
    assert check.validate(goal, start, relation, model)


def test_preflight_rejects_goal_relation_before_ik(model: Kinematics) -> None:
    check, start, relation, goal, _, _ = _task(model)
    goal.position[..., 1, :, 0] += 0.05
    with pytest.raises(ValueError, match="Goal tool poses conflict"):
        check.validate(goal, start, relation, model)


def test_preflight_rejects_start_relation(model: Kinematics) -> None:
    check, start, relation, _, _, _ = _task(model)
    relation.position[:, 1, 0] += 0.05
    reference = model.compute_kinematics(start).tool_poses.get_link_pose(
        model.tool_frames[0], True
    )
    goal = relation.goal_from_reference_pose(reference)
    assert not check.validate(goal, start, relation, model)


@pytest.mark.parametrize("axis, expected", [(None, False), ((0.0, 1.0, 1.0), True)])
def test_preflight_hold_and_upright(model: Kinematics, axis: tuple | None, expected: bool) -> None:
    check, start, relation, _, _, _ = _task(model, axis)
    reference = model.compute_kinematics(start).tool_poses.get_link_pose(
        model.tool_frames[0], True
    )
    direction = model.device_cfg.to_device([0.0, 1.0, 1.0])
    direction /= torch.linalg.vector_norm(direction)
    turn = Pose(
        position=torch.zeros_like(reference.position),
        quaternion=torch.cat((
            torch.cos(torch.tensor([0.2], device=direction.device)),
            direction * torch.sin(torch.tensor(0.2, device=direction.device)),
        ))[None],
    )
    goal = relation.goal_from_reference_pose(turn.multiply(reference))
    assert check.validate(goal, start, relation, model) == expected


@pytest.mark.parametrize(
    "invalid", ["nan", "zero_quaternion", "scaled_quaternion", "missing_joint_names", "groups"]
)
def test_preflight_rejects_invalid_inputs(model: Kinematics, invalid: str) -> None:
    check, start, relation, goal, _, _ = _task(model)
    if invalid == "nan":
        goal.position[..., 0] = torch.nan
    elif invalid == "zero_quaternion":
        goal.quaternion.zero_()
    elif invalid == "scaled_quaternion":
        goal.quaternion.mul_(3.0)
    elif invalid == "missing_joint_names":
        start.joint_names = None
    else:
        relation = ToolRelativeTransformTarget(
            relation.reference_tool_frame, relation.tool_frames,
            relation.position.repeat(2, 1, 1), relation.quaternion.repeat(2, 1, 1),
        )
    with pytest.raises(ValueError):
        check.validate(goal, start, relation, model)


def test_soft_queries_do_not_run_preflight(model: Kinematics) -> None:
    check, start, relation, goal, relative, pose = _task(model)
    relative.config.enforce_path_tolerance = False
    pose.config.tool_pose_criteria[model.tool_frames[0]].enforce_path_tolerance = False
    assert check.validate(goal, start, relation, Mock())


def test_planner_preflight_precedes_ik_and_recovers(model: Kinematics) -> None:
    """Rejected requests launch no solve and cannot leak previous request telemetry."""
    check, start, relation, goal, _, _ = _task(model)
    planner = object.__new__(MotionPlanner)
    planner._destroyed = True
    planner._warming_up = False
    planner._pose_task_validator = check
    planner.trajopt_solver = SimpleNamespace(
        config=SimpleNamespace(initial_check_interval=50), kinematics=model,
    )
    planner._plan_pose_single = Mock()
    planner._last_planning_attempts = 7
    bad_goal = goal.clone()
    bad_goal.position[..., 1, :, 0] += 0.1
    with pytest.raises(ValueError, match="Goal tool poses conflict"):
        planner.plan_pose(bad_goal, start, tool_relative_transform_target=relation)
    assert planner.last_planning_attempts == 0 and planner.last_graph_calls == 0
    planner._plan_pose_single.assert_not_called()
    # A consistent goal with an incorrect grasp must fail before attempting IK.
    changed = relation.clone()
    changed.position[:, 1, 0] += 0.1
    reference = model.compute_kinematics(start).tool_poses.get_link_pose(
        model.tool_frames[0], True
    )
    assert planner.plan_pose(
        changed.goal_from_reference_pose(reference), start, tool_relative_transform_target=changed,
    ) is None
    planner._plan_pose_single.assert_not_called()
    planner.plan_pose(goal, start, tool_relative_transform_target=relation)
    planner._plan_pose_single.assert_called_once()


@pytest.mark.parametrize("disabled", [False, True])
def test_strict_preflight_rejects_disabled_acceptance(model: Kinematics, disabled: bool) -> None:
    check, start, relation, goal, relative, _ = _task(model)
    if disabled:
        relative.disable_cost()
    else:
        relative.config.weight[1] = 0.0
    with pytest.raises(ValueError, match="positive active component weights"):
        check.validate(goal, start, relation, model)
