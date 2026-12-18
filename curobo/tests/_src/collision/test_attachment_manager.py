# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

from unittest.mock import Mock

import pytest
import torch

from curobo._src.collision.attachment_manager import AttachmentManager
from curobo._src.geom.collision.collision_scene import SceneCollision, SceneCollisionCfg
from curobo._src.geom.sphere_fit.types import SphereFitType
from curobo._src.geom.types import Cuboid, SceneCfg
from curobo._src.robot.kinematics.kinematics import Kinematics, KinematicsCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.pose import Pose
from curobo._src.util_file import get_robot_configs_path, join_path, load_yaml


def test_attachment_uses_named_non_tool_link_and_keeps_storage(device_cfg: DeviceCfg) -> None:
    """A nonidentity attachment on the second arm must not use the first TCP."""
    data = load_yaml(join_path(get_robot_configs_path(), "dual_ur10e.yml"))
    fixed = [0.07, -0.03, 0.02, 0.9238795, 0.0, 0.0, 0.3826834]
    data["robot_cfg"]["kinematics"]["extra_links"] = {
        "carried": {
            "parent_link_name": "tool0", "link_name": "carried",
            "joint_name": "carry_joint", "joint_type": "FIXED", "fixed_transform": fixed,
        }
    }
    data["robot_cfg"]["kinematics"]["extra_collision_spheres"] = {"carried": 4}
    data["robot_cfg"]["kinematics"]["collision_link_names"].append("carried")
    model = Kinematics(KinematicsCfg.from_robot_yaml_file(data))
    manager = AttachmentManager(model, device_cfg=device_cfg)
    start = JointState.from_position(
        model.default_joint_state.position.view(1, -1), joint_names=model.joint_names
    )
    parent = model.compute_kinematics(start).tool_poses.get_link_pose("tool0", make_contiguous=True)
    attachment_pose = parent.multiply(Pose.from_list(fixed, device_cfg))
    object_pose = attachment_pose.multiply(Pose.from_list(
        [0.12, -0.04, 0.03, 0.7071068, 0.7071068, 0.0, 0.0], device_cfg
    ))
    spheres = device_cfg.to_device([[0.02, 0.01, 0.03, 0.015]])
    pointer = manager.kinematics_params.link_spheres.data_ptr()
    try:
        manager.update(spheres, start, link_name="carried", world_objects_pose_offset=object_pose)
        state = model.compute_kinematics(start)
        slots = manager.kinematics_params.get_sphere_index_from_link_name("carried")
        expected = object_pose.transform_points(spheres[:, :3].contiguous()).reshape(-1, 3)
        torch.testing.assert_close(state.robot_spheres[0, 0, slots[:1], :3], expected)
        assert manager.kinematics_params.link_spheres.data_ptr() == pointer
        assert state.robot_spheres[0, 0, slots[1:], 3].max() < 0
        actual_pose = model.get_link_poses(start.position, ["carried"])
        flat_pose = Pose(
            position=actual_pose.position.reshape(-1, 3),
            quaternion=actual_pose.quaternion.reshape(-1, 4),
        )
        torch.testing.assert_close(flat_pose.get_matrix(), attachment_pose.get_matrix())
    finally:
        manager.detach()


def test_scene_attachment_uses_live_pose_once(
    manager: AttachmentManager, grasp_joint_state: JointState, device_cfg: DeviceCfg
) -> None:
    """Scene geometry uses the latest GPU pose, not stale metadata or a doubled pose."""
    scene = SceneCollision.from_config(SceneCollisionCfg(
        scene_model=SceneCfg(cuboid=[Cuboid(
            name="payload", pose=[0.4, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0], dims=[0.1] * 3
        )]), cache={"cuboid": 2}, device_cfg=device_cfg,
    ))
    manager._scene_collision = scene
    moved = Pose.from_list([0.7, 0.2, 0.6, 0.7071068, 0.0, 0.0, 0.7071068], device_cfg)
    scene.update_obstacle_pose("payload", moved)
    fitted = device_cfg.to_device([[0.02, 0.01, 0.0, 0.01]])
    manager.fit_spheres = Mock(return_value=fitted)
    try:
        manager.attach_from_scene(grasp_joint_state, ["payload"])
        fitted_obstacles = manager.fit_spheres.call_args.args[0]
        torch.testing.assert_close(
            Pose.from_list(fitted_obstacles[0].pose, device_cfg).get_matrix(),
            torch.eye(4, **device_cfg.as_torch_dict())[None],
        )
        state = manager._kinematics.compute_kinematics(grasp_joint_state)
        slots = manager.kinematics_params.get_sphere_index_from_link_name("attached_object")
        expected = moved.transform_points(fitted[:, :3].contiguous()).reshape(-1, 3)
        torch.testing.assert_close(state.robot_spheres[0, 0, slots[:1], :3], expected)
        assert scene.data.cuboids.enable[0, 0].item() == 0
        spheres_before = manager.kinematics_params.link_spheres.clone()
        manager.fit_spheres.reset_mock()
        with pytest.raises(ValueError, match="Detach the current scene assembly"):
            manager.attach(grasp_joint_state, [], disable_obstacle_names=["other"])
        manager.fit_spheres.assert_not_called()
        torch.testing.assert_close(manager.kinematics_params.link_spheres, spheres_before)
    finally:
        manager.detach()
    assert scene.data.cuboids.enable[0, 0].item() == 1


@pytest.fixture(scope="module")
def device_cfg():
    return DeviceCfg()


@pytest.fixture(scope="module")
def kinematics_cfg():
    robot_data = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    robot_data["robot_cfg"]["kinematics"]["extra_collision_spheres"] = {
        "attached_object": 100,
    }
    return KinematicsCfg.from_robot_yaml_file(robot_data, ["panda_hand"])


@pytest.fixture(scope="module")
def robot_model(kinematics_cfg):
    return Kinematics(kinematics_cfg)


@pytest.fixture
def manager(robot_model, device_cfg):
    return AttachmentManager(
        kinematics=robot_model,
        scene_collision=None,
        device_cfg=device_cfg,
    )


@pytest.fixture
def grasp_joint_state(device_cfg):
    q = torch.as_tensor(
        [0.0, -1.2, 0.0, -2.0, 0.0, 1.0, 0.0], **(device_cfg.as_torch_dict())
    ).view(1, -1)
    return JointState.from_position(q)


@pytest.fixture
def cube_obstacle():
    return Cuboid(
        name="test_cube",
        pose=[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
        dims=[0.05, 0.05, 0.05],
    )


class TestFitSpheres:
    """Test fit_spheres method."""

    def test_fit_returns_tensor_with_4_columns(self, manager, cube_obstacle):
        result = manager.fit_spheres(
            [cube_obstacle], num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )
        assert result.dim() == 2
        assert result.shape[1] == 4
        assert result.shape[0] > 0

    def test_fit_radii_positive(self, manager, cube_obstacle):
        result = manager.fit_spheres(
            [cube_obstacle], num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )
        assert (result[:, 3] > 0).all()

    def test_fit_stores_last_result(self, manager, cube_obstacle):
        result = manager.fit_spheres(
            [cube_obstacle], num_spheres=5, sphere_fit_type=SphereFitType.VOXEL,
        )
        assert manager._last_fit_result is not None
        assert manager._last_fit_result.num_spheres == result.shape[0]


class TestUpdate:
    """Test update method."""

    def test_update_writes_to_link_spheres(
        self, manager, grasp_joint_state, device_cfg
    ):
        kparams = manager.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")

        sphere_tensor = torch.zeros((2, 4), **(device_cfg.as_torch_dict()))
        sphere_tensor[:, 3] = 0.01
        sphere_tensor[0, 0] = 0.1
        sphere_tensor[1, 0] = 0.2

        manager.update(sphere_tensor, grasp_joint_state)

        updated = kparams.link_spheres[0, sph_idx, :]
        assert updated[0, 3].item() == pytest.approx(0.01, abs=1e-5)
        assert updated[1, 3].item() == pytest.approx(0.01, abs=1e-5)
        assert updated[2, 3].item() == pytest.approx(-100.0)

        kparams.reset_link_spheres("attached_object")

    def test_update_identity_offset(self, manager, grasp_joint_state, device_cfg):
        """When world_objects_pose_offset is None, obstacle-frame spheres are written as-is."""
        sphere_tensor = torch.zeros((3, 4), **(device_cfg.as_torch_dict()))
        sphere_tensor[0, :3] = torch.tensor([0.1, 0.2, 0.3])
        sphere_tensor[:, 3] = 0.02

        manager.update(sphere_tensor, grasp_joint_state)

        kparams = manager.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")
        written = kparams.link_spheres[0, sph_idx[:3], :]
        assert written[0, 0].item() == pytest.approx(0.1, abs=1e-5)
        assert written[0, 1].item() == pytest.approx(0.2, abs=1e-5)
        assert written[0, 2].item() == pytest.approx(0.3, abs=1e-5)

        kparams.reset_link_spheres("attached_object")

    def test_update_too_many_spheres_raises(
        self, manager, grasp_joint_state, device_cfg
    ):
        kparams = manager.kinematics_params
        n_slots = kparams.get_number_of_spheres("attached_object")
        sphere_tensor = torch.zeros(
            (n_slots + 1, 4), **(device_cfg.as_torch_dict())
        )
        with pytest.raises(Exception):
            manager.update(sphere_tensor, grasp_joint_state)

    @pytest.mark.parametrize("radius", [0.0, -0.1, float("nan")])
    def test_invalid_spheres_leave_geometry_unchanged(
        self, manager: AttachmentManager, grasp_joint_state: JointState,
        device_cfg: DeviceCfg, radius: float,
    ) -> None:
        """Validation happens before any preallocated model spheres are overwritten."""
        original = manager.kinematics_params.link_spheres.clone()
        with pytest.raises(ValueError, match="finite and radii positive"):
            manager.update(device_cfg.to_device([[0, 0, 0, radius]]), grasp_joint_state)
        torch.testing.assert_close(manager.kinematics_params.link_spheres, original)


@pytest.fixture(scope="module")
def multi_env_robot_model():
    """Robot model with link_spheres initialized to 2 envs via its own config."""
    robot_data = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    robot_data["robot_cfg"]["kinematics"]["extra_collision_spheres"] = {
        "attached_object": 100,
    }
    cfg = KinematicsCfg.from_robot_yaml_file(robot_data, ["panda_hand"])
    model = Kinematics(cfg)
    kparams = model.config.kinematics_config
    kparams.link_spheres = kparams.link_spheres.repeat(2, 1, 1)
    kparams.sphere_collision_mask = kparams.sphere_collision_mask.repeat(2, 1)
    kparams.reference_link_spheres = kparams.reference_link_spheres.repeat(2, 1, 1)
    return model


@pytest.fixture
def multi_env_manager(multi_env_robot_model, device_cfg):
    return AttachmentManager(
        kinematics=multi_env_robot_model,
        scene_collision=None,
        device_cfg=device_cfg,
    )


class TestUpdateMultiEnv:
    """Test update with multiple envs (K=2)."""

    def test_single_pose_broadcasts_to_all_environments(
        self, multi_env_manager: AttachmentManager, device_cfg: DeviceCfg
    ) -> None:
        """A shared planning-frame object pose is transformed for each grasp state."""
        manager = multi_env_manager
        q = torch.stack([
            manager._kinematics.default_joint_position,
            manager._kinematics.default_joint_position.clone(),
        ])
        q[1, 0] += 0.2
        state = JointState.from_position(q, joint_names=manager._kinematics.joint_names)
        offset = Pose.from_list([0.5, 0.2, 0.8, 1, 0, 0, 0], device_cfg)
        manager.update(device_cfg.to_device([[0, 0, 0, 0.01]]), state,
                       world_objects_pose_offset=offset)
        try:
            result = manager._kinematics.compute_kinematics(
                state, idxs_env=torch.arange(2, device=device_cfg.device, dtype=torch.int32)
            )
            slots = manager.kinematics_params.get_sphere_index_from_link_name("attached_object")
            torch.testing.assert_close(result.robot_spheres[:, 0, slots[0], :3],
                                       offset.position.expand(2, -1))
        finally:
            manager.detach()

    def test_multi_env_writes_per_env(self, multi_env_manager, device_cfg):
        manager = multi_env_manager
        kparams = manager.kinematics_params
        assert kparams.num_envs == 2

        q = torch.zeros((2, kparams.num_dof), **(device_cfg.as_torch_dict()))
        q[0] = torch.tensor(
            [0.0, -1.2, 0.0, -2.0, 0.0, 1.0, 0.0], **(device_cfg.as_torch_dict())
        )
        q[1] = torch.tensor(
            [0.5, -0.8, 0.3, -1.5, 0.2, 0.8, 0.1], **(device_cfg.as_torch_dict())
        )
        joint_state = JointState.from_position(q)

        obj_pos = torch.tensor(
            [[0.5, 0.0, 0.5], [0.3, 0.1, 0.6]], **(device_cfg.as_torch_dict())
        )
        obj_quat = torch.tensor(
            [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            **(device_cfg.as_torch_dict()),
        )
        offset = Pose(position=obj_pos, quaternion=obj_quat)

        sphere_tensor = torch.zeros((5, 4), **(device_cfg.as_torch_dict()))
        sphere_tensor[:, 3] = 0.01

        manager.update(sphere_tensor, joint_state, world_objects_pose_offset=offset)

        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")
        env0_spheres = kparams.link_spheres[0, sph_idx[:5], :]
        env1_spheres = kparams.link_spheres[1, sph_idx[:5], :]

        # Different robot + object poses → different link-local spheres
        assert not torch.allclose(env0_spheres[:, :3], env1_spheres[:, :3])
        # Radii should be identical
        assert torch.allclose(env0_spheres[:, 3], env1_spheres[:, 3])

        kparams.reset_link_spheres("attached_object")

    def test_multi_env_attach_detach_roundtrip(
        self, multi_env_manager, device_cfg
    ):
        manager = multi_env_manager
        kparams = manager.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")
        original_env0 = kparams.link_spheres[0, sph_idx, :].clone()
        original_env1 = kparams.link_spheres[1, sph_idx, :].clone()

        cube = Cuboid(
            name="test_cube",
            pose=[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
            dims=[0.05, 0.05, 0.05],
        )
        q = torch.zeros((2, kparams.num_dof), **(device_cfg.as_torch_dict()))
        q[0] = torch.tensor(
            [0.0, -1.2, 0.0, -2.0, 0.0, 1.0, 0.0], **(device_cfg.as_torch_dict())
        )
        q[1] = torch.tensor(
            [0.5, -0.8, 0.3, -1.5, 0.2, 0.8, 0.1], **(device_cfg.as_torch_dict())
        )

        manager.attach(
            JointState.from_position(q), [cube],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )
        manager.detach()

        assert torch.allclose(kparams.link_spheres[0, sph_idx, :], original_env0)
        assert torch.allclose(kparams.link_spheres[1, sph_idx, :], original_env1)


class TestAttachDetach:
    """Test attach and detach convenience methods."""

    def test_attach_writes_spheres(
        self, manager, grasp_joint_state, cube_obstacle, device_cfg
    ):
        kparams = manager.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")

        manager.attach(
            grasp_joint_state, [cube_obstacle],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )

        n_fitted = manager._last_fit_result.num_spheres
        updated = kparams.link_spheres[0, sph_idx, :]
        assert (updated[:n_fitted, 3] > 0).all()
        assert manager._attached_link_name == "attached_object"

        kparams.reset_link_spheres("attached_object")
        manager._attached_link_name = None

    def test_detach_resets_spheres(
        self, manager, grasp_joint_state, cube_obstacle, device_cfg
    ):
        kparams = manager.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")
        original = kparams.link_spheres[0, sph_idx, :].clone()

        manager.attach(
            grasp_joint_state, [cube_obstacle],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )
        manager.detach()

        restored = kparams.link_spheres[0, sph_idx, :]
        assert torch.allclose(original, restored)
        assert manager._attached_link_name is None

    def test_detach_without_attach_is_noop(self, manager):
        manager.detach()

    def test_attach_with_world_objects_pose(
        self, manager, grasp_joint_state, cube_obstacle, device_cfg
    ):
        offset = Pose(
            position=torch.tensor(
                [[0.5, 0.0, 0.5]], **(device_cfg.as_torch_dict())
            ),
            quaternion=torch.tensor(
                [[1.0, 0.0, 0.0, 0.0]], **(device_cfg.as_torch_dict())
            ),
        )
        manager.attach(
            grasp_joint_state, [cube_obstacle],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
            world_objects_pose_offset=offset,
        )

        n_fitted = manager._last_fit_result.num_spheres
        kparams = manager.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")
        updated = kparams.link_spheres[0, sph_idx, :]
        assert (updated[:n_fitted, 3] > 0).all()

        manager.detach()


class TestObstacleDisableEnable:
    """Test that attach disables and detach re-enables world obstacles."""

    @pytest.fixture
    def scene_collision(self, device_cfg):
        scene_cfg = SceneCfg(
            cuboid=[
                Cuboid(
                    name="world_cube",
                    pose=[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
                    dims=[0.1, 0.1, 0.1],
                ),
            ],
        )
        cfg = SceneCollisionCfg(
            device_cfg=device_cfg,
            scene_model=scene_cfg,
            cache={"cuboid": 10},
        )
        return SceneCollision.from_config(cfg)

    @pytest.fixture
    def manager_with_scene(self, robot_model, scene_collision, device_cfg):
        return AttachmentManager(
            kinematics=robot_model,
            scene_collision=scene_collision,
            device_cfg=device_cfg,
        )

    def test_attach_disables_obstacle(
        self, manager_with_scene, scene_collision,
        grasp_joint_state, cube_obstacle, device_cfg,
    ):
        cuboid_idx = scene_collision.data.cuboids.get_idx("world_cube", env_idx=0)
        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == 1

        manager_with_scene.attach(
            grasp_joint_state, [cube_obstacle],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
            disable_obstacle_names=["world_cube"],
        )

        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == 0

        manager_with_scene.detach()

    @pytest.mark.parametrize("reenable", [True, False])
    def test_detach_re_enables_obstacle(
        self, manager_with_scene: AttachmentManager, scene_collision: SceneCollision,
        grasp_joint_state: JointState, cube_obstacle: Cuboid, device_cfg: DeviceCfg,
        reenable: bool,
    ) -> None:
        """Default detach restores the world; an explicit empty list leaves caller ownership."""
        cuboid_idx = scene_collision.data.cuboids.get_idx("world_cube", env_idx=0)

        manager_with_scene.attach(
            grasp_joint_state, [cube_obstacle],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
            disable_obstacle_names=["world_cube"],
        )
        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == 0

        manager_with_scene.detach(enable_obstacle_names=None if reenable else [])
        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == int(reenable)
        assert manager_with_scene.attached_link_name is None


class TestAttachFromScene:
    """Test attach_from_scene that looks up obstacles by name from SceneCollision."""

    @pytest.fixture
    def scene_collision(self, device_cfg):
        scene_cfg = SceneCfg(
            cuboid=[
                Cuboid(
                    name="scene_cube",
                    pose=[0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0],
                    dims=[0.05, 0.05, 0.05],
                ),
            ],
        )
        cfg = SceneCollisionCfg(
            device_cfg=device_cfg,
            scene_model=scene_cfg,
            cache={"cuboid": 10},
        )
        return SceneCollision.from_config(cfg)

    @pytest.fixture
    def manager_with_scene(self, robot_model, scene_collision, device_cfg):
        return AttachmentManager(
            kinematics=robot_model,
            scene_collision=scene_collision,
            device_cfg=device_cfg,
        )

    def test_attach_from_scene_writes_spheres(
        self, manager_with_scene, grasp_joint_state,
    ):
        manager_with_scene.attach_from_scene(
            grasp_joint_state, ["scene_cube"],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )

        n_fitted = manager_with_scene._last_fit_result.num_spheres
        kparams = manager_with_scene.kinematics_params
        sph_idx = kparams.get_sphere_index_from_link_name("attached_object")
        updated = kparams.link_spheres[0, sph_idx, :]
        assert (updated[:n_fitted, 3] > 0).all()

        manager_with_scene.detach()

    def test_attach_from_scene_disables_obstacle(
        self, manager_with_scene, scene_collision, grasp_joint_state,
    ):
        cuboid_idx = scene_collision.data.cuboids.get_idx("scene_cube", env_idx=0)
        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == 1

        manager_with_scene.attach_from_scene(
            grasp_joint_state, ["scene_cube"],
            num_spheres=10, sphere_fit_type=SphereFitType.VOXEL,
        )
        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == 0

        manager_with_scene.detach()
        assert scene_collision.data.cuboids.enable[0, cuboid_idx].item() == 1

    def test_attach_from_scene_missing_name_raises(
        self, manager_with_scene, grasp_joint_state,
    ):
        with pytest.raises(Exception):
            manager_with_scene.attach_from_scene(
                grasp_joint_state, ["nonexistent_obstacle"],
            )

    def test_attach_from_scene_no_scene_collision_raises(
        self, robot_model, device_cfg, grasp_joint_state,
    ):
        manager_no_scene = AttachmentManager(
            kinematics=robot_model,
            scene_collision=None,
            device_cfg=device_cfg,
        )
        with pytest.raises(Exception):
            manager_no_scene.attach_from_scene(
                grasp_joint_state, ["scene_cube"],
            )
