# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA integration checks for rigid two-tool pose planning."""

import math
from copy import deepcopy

import pytest
import torch

from curobo._src.cost.cost_self_collision import SelfCollisionCost
from curobo._src.cost.cost_self_collision_cfg import SelfCollisionCostCfg
from curobo._src.geom.sphere_fit.types import SphereFitType
from curobo._src.util.config_io import join_path, load_yaml
from curobo.content import get_robot_configs_path, get_task_configs_path
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Cuboid, Scene
from curobo.types import (
    GoalToolPose,
    JointState,
    Pose,
    ToolPoseCriteria,
    ToolRelativeTransformCriteria,
    ToolRelativeTransformTarget,
)


def _transport_config(
    free_axis: tuple[float, float, float] | None = None,
    *,
    robot: str | dict = "dual_ur10e.yml",
    scene: Scene | None = None,
    reference: str = "tool1",
    symmetric: bool = False,
) -> MotionPlannerCfg:
    """Configure the same two-tool constraints for numerical and attachment tests."""
    root = get_task_configs_path()
    ik = load_yaml(join_path(root, "ik/lbfgs_ik.yml"))
    trajopt = load_yaml(join_path(root, "trajopt/lbfgs_bspline_trajopt.yml"))
    metrics = load_yaml(join_path(root, "metrics_base.yml"))
    relative = {
        "weight": [10000.0, 1000.0],
        "reference_tool_frame": reference,
        "enforce_path_tolerance": True,
        "symmetric": symmetric,
        "tool_relative_transform_criteria": {
            ("tool0" if reference == "tool1" else "tool1"): ToolRelativeTransformCriteria.rigid(
                position_tolerance=0.003, orientation_tolerance=0.02,
            ),
        },
    }
    for config in (ik, trajopt):
        config["rollout"]["cost_cfg"]["tool_relative_transform_cfg"] = deepcopy(relative)
        config["rollout"]["cost_cfg"]["tool_pose_cfg"]["tool_pose_criteria"] = {
            "tool1": ToolPoseCriteria.hold_orientation(
                orientation_tolerance=0.02, free_rotation_axis=free_axis
            )
        }
    for role in ("constraint_cfg", "convergence_cfg"):
        metrics["rollout"][role]["tool_relative_transform_cfg"] = deepcopy(relative)
    metrics["rollout"]["convergence_cfg"]["tool_pose_cfg"]["tool_pose_criteria"] = {
        "tool1": ToolPoseCriteria.hold_orientation(
            orientation_tolerance=0.02, free_rotation_axis=free_axis
        )
    }
    return MotionPlannerCfg.create(
        robot=robot,
        scene_model=scene,
        collision_cache={"cuboid": 4} if scene is not None else None,
        ik_optimizer_configs=[ik],
        trajopt_optimizer_configs=[trajopt],
        metrics_rollout=metrics,
        graph_planner_rollout=deepcopy(metrics),
        graph_planner_algorithm="rrt",
        num_ik_seeds=16,
        num_trajopt_seeds=2,
        use_cuda_graph=True,
    )


@pytest.mark.parametrize("free_axis", [None, (0.0, 1.0, 1.0)])
@pytest.mark.parametrize("enable_timeopt", [False, True])
def test_dual_tool_relative_path_with_graph_replay(
    free_axis: tuple[float, float, float] | None,
    enable_timeopt: bool,
) -> None:
    """Rigid transport respects full or axial orientation through final timeopt."""
    config = _transport_config(free_axis)
    config.trajopt_solver_config.enable_timeopt = enable_timeopt
    planner = MotionPlanner(config)
    try:
        start = JointState.from_position(
            planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names
        )
        initial = planner.compute_kinematics(start).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(initial, "tool1")
        previous_metrics = None
        previous_maximum = None
        for request, displacement in enumerate((0.01, 0.02, 0.015)):
            if request == 2:
                planner.update_tool_relative_transform_criteria({
                    frame: ToolRelativeTransformCriteria.disabled(device_cfg=planner.device_cfg)
                    for frame in planner.tool_frames
                })
                planner.update_tool_pose_criteria({
                    frame: ToolPoseCriteria(device_cfg=planner.device_cfg)
                    for frame in planner.tool_frames
                })
            goals = initial.to_dict()
            for pose in goals.values():
                pose.position = pose.position.clone()
                pose.position[:, 2] += displacement
            if free_axis is not None and request == 1:
                direction = planner.device_cfg.to_device(free_axis)
                direction = direction / direction.norm()
                quaternion = torch.zeros((1, 4), **planner.device_cfg.as_torch_dict())
                quaternion[:, 0] = math.cos(0.04 / 2)
                quaternion[:, 1:] = direction * math.sin(0.04 / 2)
                delta = Pose(
                    position=torch.zeros((1, 3), **planner.device_cfg.as_torch_dict()),
                    quaternion=quaternion,
                )
                pivot = initial.position[0, 0].mean(dim=0)
                delta.position.copy_((pivot - delta.get_matrix()[0, :3, :3] @ pivot)[None])
                goals = {name: delta.multiply(pose) for name, pose in goals.items()}
            goal = GoalToolPose.from_poses(goals)
            result = planner.plan_pose(
                goal,
                start,
                tool_relative_transform_target=relation,
                enable_graph_attempt=1 if request == 0 else 0,
                max_attempts=2,
            )
            assert result is not None and bool(result.success.all())
            if request == 2:
                assert result.pose_task_metrics is None
                torch.testing.assert_close(
                    previous_metrics.max_relative_position_error, previous_maximum
                )
                assert not planner._graph_relative_transform_constraint_active
                assert not planner._graph_tool_pose_constraint_active
                criteria = planner.graph_planner._constraint_tool_relative_transform_criteria
                assert all(not criterion.enabled for criterion in criteria.values())
                continue
            trajectory = result.get_interpolated_plan()
            sampled = JointState.from_position(
                trajectory.position.reshape(1, -1, len(planner.joint_names)),
                joint_names=trajectory.joint_names,
            )
            actual = planner.compute_kinematics(sampled).tool_poses
            left = actual.get_link_pose("tool1", make_contiguous=True)
            right = actual.get_link_pose("tool0", make_contiguous=True)
            actual_relative = left.inverse().multiply(right)
            initial_reference = initial.get_link_pose("tool1", make_contiguous=True)
            if free_axis is None:
                delta = left.inverse().multiply(initial_reference).quaternion
                orientation_error = 2.0 * torch.atan2(delta[:, 1:].norm(dim=-1), delta[:, 0].abs())
            else:
                direction = planner.device_cfg.to_device(free_axis)
                direction = direction / direction.norm()
                local_axis = initial_reference.get_matrix()[0, :3, :3].T @ direction
                actual_axis = left.get_matrix()[:, :3, :3] @ local_axis
                orientation_error = torch.atan2(
                    torch.linalg.cross(actual_axis, direction.expand_as(actual_axis)).norm(dim=-1),
                    (actual_axis * direction).sum(-1),
                )
            assert float(orientation_error.max()) <= 0.02001
            if free_axis is not None and request == 1:
                final_q = left.quaternion[-1]
                initial_q = initial_reference.quaternion[0]
                dot = (final_q * initial_q).sum().abs() / (final_q.norm() * initial_q.norm())
                assert float(2.0 * torch.acos(dot.clamp(max=1.0))) > 0.015
            target_index = relation.tool_frames.index("tool0")
            position_error = torch.linalg.vector_norm(
                actual_relative.position - relation.position[:, target_index], dim=-1
            )
            assert float(position_error.max()) <= 0.003
            target_q = relation.quaternion[:, target_index]
            actual_q = actual_relative.quaternion
            dot = (actual_q * target_q).sum(-1).abs() / (
                actual_q.norm(dim=-1) * target_q.norm(dim=-1)
            )
            angle = 2.0 * torch.acos(dot.clamp(max=1.0))
            assert float(angle.max()) <= 0.02001
            diagnostics = result.pose_task_metrics
            assert diagnostics is not None and diagnostics.reference_tool_frame == "tool1"
            assert diagnostics.tool_frames == planner.tool_frames
            assert int(diagnostics.valid_steps[0, 0]) == actual.position.shape[1]
            torch.testing.assert_close(
                diagnostics.max_relative_position_error[0, 0, target_index], position_error.max()
            )
            torch.testing.assert_close(
                diagnostics.max_relative_rotation_error[0, 0, target_index], angle.max(),
                atol=8e-4, rtol=0.0,
            )
            reference_index = planner.tool_frames.index("tool1")
            torch.testing.assert_close(
                diagnostics.max_path_rotation_error[0, 0, reference_index],
                orientation_error.max(),
                atol=5e-5, rtol=0.0,
            )
            torch.testing.assert_close(
                diagnostics.terminal_position_error[0, 0],
                (actual.position[0, -1] - goal.position[0, 0, :, 0]).norm(dim=-1),
            )
            previous_metrics = diagnostics
            previous_maximum = diagnostics.max_relative_position_error.clone()
            assert bool(result.debug_info["validation"]["path_valid"].all())
            if request == 1:
                assert planner.last_graph_calls > 0
                assert planner._graph_tool_pose_constraint_active
    finally:
        planner.destroy()


def test_carried_geometry_reaches_all_planning_stages_after_capture() -> None:
    """An offset payload can collide even when the bare robot is clear."""
    robot = load_yaml(join_path(get_robot_configs_path(), "dual_ur10e.yml"))
    kin = robot["robot_cfg"]["kinematics"]
    kin["extra_links"] = {"carried": {
        "parent_link_name": "tool0", "link_name": "carried", "joint_name": "carry_joint",
        "joint_type": "FIXED", "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
    }}
    kin["extra_collision_spheres"] = {"carried": 8}
    kin["collision_link_names"].append("carried")
    kin["self_collision_ignore"]["carried"] = ["tool0", "tool1"]
    # This primitive represents an offset part of the carried geometry.
    scene = Scene(cuboid=[
        Cuboid(name="payload", pose=[3, 0, 1, 1, 0, 0, 0], dims=[0.08] * 3),
        Cuboid(name="probe", pose=[3, 0, 1, 1, 0, 0, 0], dims=[0.3] * 3),
    ])
    planner = MotionPlanner(_transport_config(robot=robot, scene=scene))
    try:
        params = planner.kinematics.config.kinematics_config
        pointer = params.link_spheres.data_ptr()
        original_mass = params.link_masses_com.clone()
        original_inertia = params.link_inertias.clone()
        start = JointState.from_position(
            planner.default_joint_state.position.view(1, -1), joint_names=planner.joint_names
        )
        initial = planner.compute_kinematics(start).tool_poses
        relation = ToolRelativeTransformTarget.from_tool_pose(initial, "tool1")
        targets = initial.to_dict()
        for pose in targets.values():
            pose.position = pose.position.clone()
            pose.position[:, 2] += 0.01
        goal = GoalToolPose.from_poses(targets)
        baseline = planner.plan_pose(goal, start, tool_relative_transform_target=relation)
        assert baseline is not None and bool(baseline.success.all())
        manager = planner.attachment_manager
        manager.attach_from_scene(
            start, ["payload"], link_name="carried", num_spheres=8,
            sphere_fit_type=SphereFitType.VOXEL,
        )
        assert params.link_spheres.data_ptr() == pointer
        torch.testing.assert_close(params.link_masses_com, original_mass)
        torch.testing.assert_close(params.link_inertias, original_inertia)
        slots = params.get_sphere_index_from_link_name("carried")
        for solver in (planner.ik_solver, planner.trajopt_solver):
            spheres = solver.compute_kinematics(start).robot_spheres[0, 0, slots]
            assert bool((spheres[:, 3] > 0).any())
        blocked = planner.plan_pose(
            goal, start, tool_relative_transform_target=relation, max_attempts=1
        )
        assert blocked is None or not bool(blocked.success.any())
        checker = planner.scene_collision_checker
        checker.update_obstacle_pose("probe", Pose.from_list([5, 0, 1, 1, 0, 0, 0]))
        planner.reset_seed()
        carried = planner.plan_pose(
            goal, start, tool_relative_transform_target=relation,
            enable_graph_attempt=0, max_attempts=2,
        )
        assert carried is not None and bool(carried.success.all())
        assert planner.last_graph_calls > 0
        assert bool(carried.debug_info["validation"]["collision_valid"].all())
        trajectory = carried.get_interpolated_plan()
        finish = trajectory.position.reshape(-1, len(planner.joint_names))[-1:]

        def link_pose(q: torch.Tensor) -> Pose:
            pose = planner.kinematics.get_link_poses(q, ["carried"])
            return Pose(
                position=pose.position[:, 0].contiguous(),
                quaternion=pose.quaternion[:, 0].contiguous(),
            )

        release = link_pose(finish).multiply(
            link_pose(start.position).inverse().multiply(Pose.from_list([3, 0, 1, 1, 0, 0, 0]))
        )
        checker.update_obstacle_pose("payload", release)
        manager.detach()
        assert bool((params.link_spheres[0, slots, 3] < 0).all())
        torch.testing.assert_close(
            checker.get_obstacle_pose("payload").get_matrix(), release.get_matrix()
        )
        payload_index = checker.data.cuboids.get_idx("payload")
        assert checker.data.cuboids.enable[0, payload_index].item() == 1
        # Grasp-contact exclusions must not suppress a collision with an upper arm.
        body = planner.compute_kinematics(start).robot_spheres
        arm_slots = params.get_sphere_index_from_link_name("upper_arm_link")
        collision_pose = Pose(
            position=body[0, 0, arm_slots[:1], :3].contiguous(),
            quaternion=planner.device_cfg.to_device([[1, 0, 0, 0]]),
        )
        manager.update(
            planner.device_cfg.to_device([[0, 0, 0, 0.03]]), start,
            link_name="carried", world_objects_pose_offset=collision_pose,
        )
        self_cost = SelfCollisionCost(SelfCollisionCostCfg(
            weight=1.0, self_collision_kin_config=planner.kinematics.get_self_collision_config(),
            device_cfg=planner.device_cfg,
        ))
        self_cost.setup_batch_tensors(1, 1)
        assert bool((self_cost.forward(planner.compute_kinematics(start).robot_spheres) > 0).any())
    finally:
        planner.attachment_manager.detach()
        planner.destroy()


def test_alternating_tasks_preserve_captured_buffers_and_owned_results() -> None:
    """Reuse one CUDA-graph planner across strict, ordinary and rejected requests."""
    planner = MotionPlanner(_transport_config())
    try:
        start = JointState.from_position(planner.default_joint_state.position.view(1, -1).clone(),
                                         joint_names=planner.joint_names)
        initial = planner.compute_kinematics(start).tool_poses.clone()
        relation = ToolRelativeTransformTarget.from_tool_pose(initial, 'tool1')
        saved_result = None
        saved_solution = None
        saved_metric = None
        addresses = None
        for mode in ('hold', 'ordinary', 'upright', 'rigid', 'hold', 'ordinary'):
            strict = mode != 'ordinary'
            planner.update_tool_relative_transform_criteria({
                name: (ToolRelativeTransformCriteria.rigid(position_tolerance=0.003,
                         orientation_tolerance=0.02, device_cfg=planner.device_cfg)
                       if strict and name != 'tool1' else
                       ToolRelativeTransformCriteria.disabled(device_cfg=planner.device_cfg))
                for name in planner.tool_frames
            })
            planner.update_tool_pose_criteria({
                name: (ToolPoseCriteria.hold_orientation(
                    orientation_tolerance=0.02,
                    free_rotation_axis=(0.,0.,1.) if mode == 'upright' else None,
                    device_cfg=planner.device_cfg,
                ) if name == 'tool1' and mode in ('hold', 'upright') else
                    ToolPoseCriteria(device_cfg=planner.device_cfg))
                for name in planner.tool_frames
            })
            poses = initial.to_dict()
            for index, pose in enumerate(poses.values()):
                pose.position = pose.position.clone()
                pose.position[:, 2] += 0.01 if strict else 0.01 + index * 0.01
            goal = GoalToolPose.from_poses(poses)
            result = planner.plan_pose(goal, start, tool_relative_transform_target=relation,
                                       enable_graph_attempt=0 if strict else 1, max_attempts=2)
            assert result is not None and bool(result.success.all()), mode
            assert (result.pose_task_metrics is not None) == strict
            assert bool(result.debug_info['validation']['collision_valid'].all())
            if mode == 'ordinary':
                assert not planner._graph_relative_transform_constraint_active
                assert not planner._graph_tool_pose_constraint_active
            cost = planner.trajopt_solver.metrics_rollout.get_cost_component_by_name(
                'tool_relative_transform')[0]
            stacked = cost._stacked_criteria
            current = (stacked.position_projector.data_ptr(), stacked.rotation_projector.data_ptr(),
                       stacked.tolerance.data_ptr())
            if addresses is not None:
                assert addresses == current
            addresses = current
            if saved_result is not None:
                torch.testing.assert_close(saved_result.solution, saved_solution)
                torch.testing.assert_close(saved_result.pose_task_metrics.max_relative_position_error,
                                           saved_metric)
            else:
                saved_result = result.clone()
                saved_solution = saved_result.solution.clone()
                saved_metric = saved_result.pose_task_metrics.max_relative_position_error.clone()
            if mode == 'upright':
                invalid = goal.clone()
                invalid.position[:, :, 0, :, 0] += 0.2
                with pytest.raises(ValueError):
                    planner.plan_pose(invalid, start, tool_relative_transform_target=relation)
                assert planner.last_graph_calls == 0
                assert not planner._graph_relative_transform_constraint_active
                assert not planner._graph_tool_pose_constraint_active
    finally:
        planner.destroy()


@pytest.mark.parametrize('enable_timeopt', [False, True])
def test_reference_swap_preserves_physical_task_and_attachment(enable_timeopt: bool) -> None:
    """Swap fixed attachment and relation reference for one planning-frame assembly."""
    snapshots = []
    for reference in ('tool1', 'tool0'):
        robot = load_yaml(join_path(get_robot_configs_path(), 'dual_ur10e.yml'))
        kin = robot['robot_cfg']['kinematics']
        kin['extra_links'] = {'carried': {
            'parent_link_name': reference, 'link_name': 'carried', 'joint_name': 'carry_joint',
            'joint_type': 'FIXED', 'fixed_transform': [0,0,0,1,0,0,0],
            'link_mass': 0., 'link_inertia': [0.] * 6,
        }}
        kin['extra_collision_spheres'] = {'carried': 2}
        kin['collision_link_names'].append('carried')
        kin['self_collision_ignore']['carried'] = ['tool0', 'tool1']
        config = _transport_config(robot=robot, reference=reference, symmetric=True)
        config.trajopt_solver_config.enable_timeopt = enable_timeopt
        planner = MotionPlanner(config)
        try:
            start = JointState.from_position(planner.default_joint_state.position.view(1,-1),
                                             joint_names=planner.joint_names)
            initial = planner.compute_kinematics(start).tool_poses.clone()
            relation = ToolRelativeTransformTarget.from_tool_pose(initial, reference)
            poses = initial.to_dict()
            for pose in poses.values():
                pose.position = pose.position.clone()
                pose.position[:, 2] += 0.01
            goal = GoalToolPose.from_poses(poses)
            derived = relation.goal_from_reference_pose(poses[reference]).reorder_links(goal.tool_frames)
            torch.testing.assert_close(derived.position, goal.position)
            initial_object = planner.device_cfg.to_device([[3.,0.,2.,0.02],[3.02,0.,2.,0.02]])
            offset = Pose.from_list([0,0,0,1,0,0,0], planner.device_cfg)
            planner.attachment_manager.update(initial_object, start, 'carried', offset)
            slots = planner.kinematics.kinematics_config.get_sphere_index_from_link_name('carried')
            initial_spheres = planner.compute_kinematics(start).robot_spheres[0,0,slots].clone()
            for _ in range(2):
                result = planner.plan_pose(goal,start,tool_relative_transform_target=relation,
                                           enable_graph_attempt=0, max_attempts=2)
                assert result is not None and bool(result.success.all())
            plan = result.get_interpolated_plan()
            sampled = JointState.from_position(plan.position.reshape(1,-1,len(plan.joint_names)),
                                               joint_names=plan.joint_names).reorder(planner.joint_names)
            actual = planner.compute_kinematics(sampled).tool_poses
            metrics = result.pose_task_metrics
            assert metrics.relative_symmetric
            assert int(metrics.valid_steps[0,0]) == sampled.position.shape[1]
            assert float(metrics.max_relative_position_error.max()) <= 0.003
            assert float(metrics.max_relative_rotation_error.max()) <= 0.02
            assert float(metrics.max_path_rotation_error.max()) <= 0.02
            measured_terminal = (actual.position[0,-1] - goal.position[0,0,:,0]).norm(dim=-1)
            torch.testing.assert_close(metrics.terminal_position_error[0,0],measured_terminal)
            assert float(measured_terminal.max()) <= 0.005
            assert all(bool(value.all()) for value in result.debug_info['validation'].values())
            dense = result.get_trajectory().interpolate(1.0 / 240.0).reorder(planner.joint_names)
            dense_state = JointState.from_position(
                dense.position.reshape(1,-1,len(planner.joint_names)), joint_names=planner.joint_names,
            )
            dense_tools = planner.compute_kinematics(dense_state).tool_poses
            ref_pose = dense_tools.get_link_pose(reference, make_contiguous=True)
            follower = 'tool0' if reference == 'tool1' else 'tool1'
            relative_pose = ref_pose.inverse().multiply(
                dense_tools.get_link_pose(follower, make_contiguous=True)
            )
            index = relation.tool_frames.index(follower)
            target = Pose(relation.position[:,index].contiguous(),
                          relation.quaternion[:,index].contiguous())
            assert float((relative_pose.position - target.position).norm(dim=-1).max()) <= 0.003
            quaternion_error = relative_pose.inverse().multiply(target).quaternion
            angle = 2 * torch.atan2(quaternion_error[:,1:].norm(dim=-1),
                                    quaternion_error[:,0].abs())
            assert float(angle.max()) <= 0.02
            torch.testing.assert_close(dense_tools.position[0,0], actual.position[0,0], atol=1e-5,rtol=0)
            torch.testing.assert_close(dense_tools.position[0,-1],actual.position[0,-1],atol=1e-5,rtol=0)
            snapshots.append((goal.position.clone(), initial_spheres))
        finally:
            planner.destroy()
    torch.testing.assert_close(snapshots[0][0],snapshots[1][0])
    torch.testing.assert_close(snapshots[0][1],snapshots[1][1])
