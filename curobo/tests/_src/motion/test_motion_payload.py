# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scoped payload ownership and restoration on a reusable GPU planner."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Iterator

import pytest
import torch

from curobo._src.util.config_io import load_yaml
from curobo.content import get_robot_configs_path
from curobo.motion_planner import BimanualCarryCfg, MotionPlanner
from curobo.scene import Cuboid, Scene
from curobo.types import GoalToolPose, JointState, Pose, ToolRelativeTransformTarget


@pytest.fixture(params=[False, True])
def planner(request: pytest.FixtureRequest) -> Iterator[MotionPlanner]:
    """Use an existing inertial fixed link with preallocated sphere storage."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    robot = load_yaml(str(get_robot_configs_path() / "dual_ur10e.yml"))
    kin = robot["robot_cfg"]["kinematics"]
    kin["extra_links"] = {"carried": {
        "parent_link_name": "tool0", "link_name": "carried", "joint_name": "carry_joint",
        "joint_type": "FIXED", "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
    }}
    kin["extra_collision_spheres"] = {"carried": 8}
    kin["collision_link_names"].append("carried")
    kin["self_collision_ignore"]["carried"] = ["tool0", "tool1"]
    cfg = BimanualCarryCfg(("tool0", "tool1")).create_planner_cfg(
        deepcopy(robot), num_ik_seeds=16, num_trajopt_seeds=2,
        scene_model=Scene(cuboid=[
            Cuboid(name="part_a", dims=[0.04] * 3, pose=[3, 0, 1, 1, 0, 0, 0]),
            Cuboid(name="part_b", dims=[0.04] * 3, pose=[3.1, 0, 1, 1, 0, 0, 0]),
        ]), collision_cache={"cuboid": 4},
        enable_inverse_dynamics=request.param, use_cuda_graph=True,
    )
    instance = MotionPlanner(cfg)
    try:
        yield instance
    finally:
        instance.destroy()


@pytest.mark.parametrize("failure", [None, "body", "inertia", "capacity"])
def test_payload_scope_restores_exact_state(planner: MotionPlanner, failure: str | None) -> None:
    """Restore live storage after success, invalid entry and an exception in the body."""
    kp = planner.kinematics.kinematics_config
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    spheres = kp.link_spheres.new_tensor([[0.0, 0.0, 0.1, 0.02]])
    inertia = spheres.new_tensor([0.01, 0.01, 0.01, 0.0, 0.0, 0.0])
    if failure == "inertia":
        inertia[0] = -1.0
    if failure == "capacity":
        spheres = spheres.repeat(9, 1)
    tensors = (kp.link_spheres, kp.link_masses_com, kp.link_inertias)
    base_mass = float(kp.get_link_masses_com("carried")[3])
    slots = kp.get_sphere_index_from_link_name("carried")
    kp.link_spheres[:, slots, 0] = 0.123  # Live storage need not equal reference spheres.
    snapshots = [tensor.clone() for tensor in tensors]
    pointers = [tensor.data_ptr() for tensor in tensors]
    entered = False
    try:
        with planner.attached_payload("carried", start, spheres, 1.0,
                                      spheres.new_tensor([0.0, 0.0, 0.1]), inertia):
            entered = True
            assert planner.attachment_manager.attached_link_name == "carried"
            assert float(kp.get_link_masses_com("carried")[3]) == pytest.approx(base_mass + 1.0)
            if failure is None:
                with pytest.raises(ValueError, match="existing attachment"):
                    with planner.attached_payload("carried", start, spheres, 1.0,
                                                  spheres.new_zeros(3), inertia):
                        pytest.fail("Nested scope must reject entry")
                loaded_mass = float(kp.get_link_masses_com("carried")[3])
                assert loaded_mass == pytest.approx(base_mass + 1.0)
            if failure == "body":
                raise RuntimeError("request failed")
    except (ValueError, RuntimeError) as error:
        if failure is None:
            raise
        expected = {"body": "request failed", "inertia": "principal moments",
                    "capacity": "sphere slots"}
        assert expected[failure] in str(error)
    assert entered == (failure in (None, "body"))
    assert planner.attachment_manager.attached_link_name is None
    for tensor, snapshot, pointer in zip(tensors, snapshots, pointers):
        torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)
        assert tensor.data_ptr() == pointer


@pytest.mark.parametrize("outcome", ["restore", "release", "error_after_release"])
@pytest.mark.parametrize("qualified", [False, True])
def test_scene_payload_release_or_rollback(
    planner: MotionPlanner, outcome: str, qualified: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commit measured release poses only on normal exit; retain original enable masks."""
    scene = planner.scene_collision_checker
    scene.enable_obstacle("part_b", False)
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    finish = start.clone()
    finish.position += 0.05
    names = ["part_a", "part_b"]
    before = [scene.get_obstacle_pose(name).get_matrix().clone() for name in names]
    kp = planner.kinematics.kinematics_config
    snapshots = [tensor.clone() for tensor in (
        kp.link_spheres, kp.link_masses_com, kp.link_inertias,
    )]

    def link_pose(state: JointState) -> Pose:
        value = planner.kinematics.get_link_poses(state.position, ["carried"])
        return Pose(position=value.position[:, 0], quaternion=value.quaternion[:, 0])

    delta = link_pose(finish).multiply(link_pose(start).inverse()).get_matrix()
    spheres = None
    if qualified:
        inverse = link_pose(start).inverse()
        spheres = torch.cat([torch.cat((inverse.multiply(scene.get_obstacle_pose(name)).position,
                                       start.position.new_full((1, 1), 0.04 * math.sqrt(3) / 2)), -1)
                             for name in names])

        def reject_fitting(*args: object, **kwargs: object) -> None:
            pytest.fail("Qualified geometry must bypass sphere fitting")

        monkeypatch.setattr(planner.attachment_manager, "fit_spheres", reject_fitting)
    try:
        with planner.attached_payload_from_scene(
            "carried", start, names, 0.001, start.position.new_zeros(3),
            start.position.new_tensor([0.001, 0.001, 0.001, 0, 0, 0]),
            collision_spheres=spheres,
        ) as payload:
            assert not scene.is_obstacle_enabled("part_a")
            assert not scene.is_obstacle_enabled("part_b")
            if outcome != "restore":
                payload.release(finish)
            if outcome == "error_after_release":
                raise RuntimeError("after release")
    except RuntimeError as error:
        assert outcome == "error_after_release" and str(error) == "after release"
    for name, matrix in zip(names, before):
        expected = ((delta.unsqueeze(-1) * matrix.unsqueeze(-3)).sum(-2)
                    if outcome == "release" else matrix)
        torch.testing.assert_close(scene.get_obstacle_pose(name).get_matrix(), expected,
                                   atol=2e-6, rtol=1e-5)
    assert scene.is_obstacle_enabled("part_a")
    assert not scene.is_obstacle_enabled("part_b")
    assert planner.attachment_manager.attached_link_name is None
    for tensor, saved in zip((kp.link_spheres, kp.link_masses_com, kp.link_inertias), snapshots):
        torch.testing.assert_close(tensor, saved, atol=0, rtol=0)
    with pytest.raises(ValueError, match="closed"):
        payload.release(finish)


@pytest.mark.parametrize("failure", ["disable", "enable", "release", "inertia"])
def test_scene_payload_partial_failure_restores_world(
    planner: MotionPlanner, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Rollback partially disabled assemblies, partial release poses and invalid inertials."""
    scene = planner.scene_collision_checker
    scene.enable_obstacle("part_b", False)
    names = ["part_a", "part_b"]
    before = [scene.get_obstacle_pose(name).get_matrix().clone() for name in names]
    kp = planner.kinematics.kinematics_config
    saved = [value.clone() for value in (kp.link_spheres, kp.link_masses_com, kp.link_inertias)]
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    fired = False
    if failure in ("disable", "enable"):
        original = scene.enable_obstacle

        def interrupt_enable(name: str, enable: bool = True, env_idx: int = 0) -> None:
            nonlocal fired
            original(name, enable, env_idx)
            trigger = ((failure == "disable" and name == "part_b" and not enable)
                       or (failure == "enable" and name == "part_a" and enable))
            if trigger and not fired:
                fired = True
                raise RuntimeError(f"partial {failure}")

        monkeypatch.setattr(scene, "enable_obstacle", interrupt_enable)
    elif failure == "release":
        original_pose_update = scene.update_obstacle_pose

        def interrupt_pose(name: str, pose: Pose, env_idx: int = 0) -> None:
            nonlocal fired
            original_pose_update(name, pose, env_idx)
            if name == "part_b" and not fired:
                fired = True
                raise RuntimeError("partial release")

        monkeypatch.setattr(scene, "update_obstacle_pose", interrupt_pose)
    inertia = start.position.new_tensor([0.001, 0.001, 0.001, 0, 0, 0])
    if failure == "inertia":
        inertia[0] = -1
    error = ValueError if failure == "inertia" else RuntimeError
    message = "principal moments" if failure == "inertia" else f"partial {failure}"
    with pytest.raises(error, match=message):
        with planner.attached_payload_from_scene(
            "carried", start, names, 0.001, start.position.new_zeros(3), inertia,
        ) as payload:
            finish = start.clone()
            finish.position += 0.05
            payload.release(finish)
    for name, matrix in zip(names, before):
        torch.testing.assert_close(scene.get_obstacle_pose(name).get_matrix(), matrix,
                                   atol=2e-6, rtol=1e-5)
    assert scene.is_obstacle_enabled("part_a") and not scene.is_obstacle_enabled("part_b")
    assert planner.attachment_manager.attached_link_name is None
    for tensor, snapshot in zip((kp.link_spheres, kp.link_masses_com, kp.link_inertias), saved):
        torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)


def test_scene_payload_plan_release_and_regrasp(planner: MotionPlanner) -> None:
    """Plan twice on captured solver storage with scene release and reattachment between calls."""
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    kp = planner.kinematics.kinematics_config
    pointers = [tensor.data_ptr() for tensor in (
        kp.link_spheres, kp.link_masses_com, kp.link_inertias,
    )]
    scene = planner.scene_collision_checker
    for _ in range(2):
        initial = planner.compute_kinematics(start).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(initial, "tool0")
        goals = initial.to_dict()
        for pose in goals.values():
            pose.position = pose.position.clone()
            pose.position[:, 2] += 0.005
        link = planner.kinematics.get_link_poses(start.position, ["carried"])
        link = Pose(position=link.position[:, 0], quaternion=link.quaternion[:, 0])
        center = scene.get_obstacle_pose("part_a")
        com = link.inverse().multiply(center).position[0]
        with planner.attached_payload_from_scene(
            "carried", start, ["part_a", "part_b"], 0.001, com,
            com.new_tensor([0.001, 0.001, 0.001, 0, 0, 0]),
        ) as payload:
            result = planner.plan_pose(
                GoalToolPose.from_poses(goals), start,
                tool_relative_transform_target=relation, max_attempts=2,
            )
            assert result is not None and bool(result.success.all())
            trajectory = result.get_interpolated_plan()
            finish = JointState.from_position(
                trajectory.position.reshape(-1, len(trajectory.joint_names))[-1:].clone(),
                joint_names=trajectory.joint_names,
            ).reorder(planner.joint_names)
            payload.release(finish)
        assert scene.is_obstacle_enabled("part_a") and scene.is_obstacle_enabled("part_b")
        assert planner.attachment_manager.attached_link_name is None
        assert pointers == [tensor.data_ptr() for tensor in (
            kp.link_spheres, kp.link_masses_com, kp.link_inertias,
        )]
        start = finish


def test_scope_rejects_existing_attachment_without_mutation(planner: MotionPlanner) -> None:
    """An existing attachment remains owned by its original caller."""
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    kp = planner.kinematics.kinematics_config
    spheres = kp.link_spheres.new_tensor([[0.0, 0.0, 0.1, 0.02]])
    planner.attachment_manager.update(spheres, start, "carried")
    saved = kp.link_spheres.clone()
    try:
        with pytest.raises(ValueError, match="existing attachment"):
            with planner.attached_payload("carried", start, spheres, 1.0,
                                          spheres.new_zeros(3), spheres.new_zeros(6)):
                pytest.fail("Must reject entry")
        torch.testing.assert_close(kp.link_spheres, saved, rtol=0, atol=0)
        assert planner.attachment_manager.attached_link_name == "carried"
    finally:
        planner.attachment_manager.detach()


def test_partial_geometry_entry_is_rolled_back(
    planner: MotionPlanner, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recover if an attachment operation raises after writing its model state."""
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    manager = planner.attachment_manager
    kp = planner.kinematics.kinematics_config
    saved = kp.link_spheres.clone()
    spheres = saved.new_tensor([[0.0, 0.0, 0.1, 0.02]])
    original_update = manager.update

    def interrupted_update(*args: object) -> None:
        original_update(*args)
        raise RuntimeError("partial attach")

    monkeypatch.setattr(manager, "update", interrupted_update)
    with pytest.raises(RuntimeError, match="partial attach"):
        with planner.attached_payload("carried", start, spheres, 1.0,
                                      spheres.new_zeros(3), spheres.new_zeros(6)):
            pytest.fail("Must reject entry")
    torch.testing.assert_close(kp.link_spheres, saved, rtol=0, atol=0)
    assert manager.attached_link_name is None


def test_partial_inertia_entry_is_rolled_back(
    planner: MotionPlanner, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A one-time inertial-write failure still restores all original payload state."""
    kp = planner.kinematics.kinematics_config
    tensors = (kp.link_spheres, kp.link_masses_com, kp.link_inertias)
    saved = [tensor.clone() for tensor in tensors]
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    spheres = kp.link_spheres.new_tensor([[0.0, 0.0, 0.1, 0.02]])
    original_update = kp.update_link_inertia
    calls = 0

    def interrupted_update(name: str, inertia: torch.Tensor) -> None:
        nonlocal calls
        calls += 1
        original_update(name, inertia)
        if calls == 1:
            raise RuntimeError("partial inertia")

    monkeypatch.setattr(kp, "update_link_inertia", interrupted_update)
    with pytest.raises(RuntimeError, match="partial inertia"):
        with planner.attached_payload("carried", start, spheres, 1.0,
                                      spheres.new_zeros(3), spheres.new_zeros(6)):
            pytest.fail("Must reject entry")
    for tensor, snapshot in zip(tensors, saved):
        torch.testing.assert_close(tensor, snapshot, rtol=0, atol=0)
    assert planner.attachment_manager.attached_link_name is None


def test_geometry_only_attached_payload_preserves_inertials(planner: MotionPlanner) -> None:
    """Omitting mass/com/inertia attaches collision spheres without mutating link inertials."""
    kp = planner.kinematics.kinematics_config
    start = JointState.from_position(
        planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names,
    )
    spheres = kp.link_spheres.new_tensor([[0.0, 0.0, 0.1, 0.02]])
    saved_mc = kp.link_masses_com.clone()
    saved_i = kp.link_inertias.clone()
    saved_sph = kp.link_spheres.clone()
    slots = kp.get_sphere_index_from_link_name("carried")

    for kwargs in ({}, {"mass": 0.0}):
        with planner.attached_payload("carried", start, spheres, **kwargs):
            assert planner.attachment_manager.attached_link_name == "carried"
            torch.testing.assert_close(kp.link_spheres[0, slots[0]], spheres[0], rtol=0, atol=0)
            torch.testing.assert_close(kp.link_masses_com, saved_mc, rtol=0, atol=0)
            torch.testing.assert_close(kp.link_inertias, saved_i, rtol=0, atol=0)
        torch.testing.assert_close(kp.link_spheres, saved_sph, rtol=0, atol=0)
        assert planner.attachment_manager.attached_link_name is None

    with planner.attached_payload_from_scene(
        "carried", start, ["part_a"], collision_spheres=spheres,
    ):
        assert not planner.scene_collision_checker.is_obstacle_enabled("part_a")
        torch.testing.assert_close(kp.link_masses_com, saved_mc, rtol=0, atol=0)
    assert planner.scene_collision_checker.is_obstacle_enabled("part_a")
    torch.testing.assert_close(kp.link_spheres, saved_sph, rtol=0, atol=0)

    with pytest.raises(ValueError, match="together"):
        with planner.attached_payload("carried", start, spheres, mass=1.0):
            pytest.fail("Partial inertial arguments must be rejected")
