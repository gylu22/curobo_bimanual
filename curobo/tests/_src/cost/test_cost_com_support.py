# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit and integration tests for :class:`ComSupportCost` and ``compute_com`` wiring."""

from __future__ import annotations

# Standard Library
from copy import deepcopy

# Third Party
import pytest
import torch

# CuRobo
from curobo._src.cost.cost_com_support import ComSupportCost
from curobo._src.cost.cost_com_support_cfg import ComSupportCostCfg
from curobo._src.robot.kinematics.kinematics import Kinematics
from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
from curobo._src.rollout.cost_manager.cost_manager_robot_cfg import RobotCostManagerCfg
from curobo._src.rollout.metrics import CostCollection, CostsAndConstraints
from curobo._src.rollout.rollout_robot import RobotRollout
from curobo._src.rollout.rollout_robot_cfg import RobotRolloutCfg
from curobo._src.state.state_joint import JointState
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.robot import RobotCfg
from curobo._src.types.tool_pose import ToolPose
from curobo._src.util.config_io import join_path, load_yaml
from curobo.content import get_robot_configs_path, get_task_configs_path


@pytest.fixture
def cuda_device_cfg() -> DeviceCfg:
    """Return default float32 CUDA device configuration."""
    return DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)


def test_com_support_cfg_validation(cuda_device_cfg: DeviceCfg) -> None:
    """Validate configuration contracts and error reporting."""
    with pytest.raises(ValueError):
        ComSupportCostCfg(weight=1.0, device_cfg=cuda_device_cfg)

    with pytest.raises(ValueError):
        ComSupportCostCfg(
            weight=1.0,
            support_bounds=[-0.1, 0.1, -0.1, 0.1],
            support_polygon=[[-0.1, -0.1], [0.1, -0.1], [0.0, 0.1]],
            device_cfg=cuda_device_cfg,
        )

    with pytest.raises(ValueError):
        ComSupportCostCfg(
            weight=1.0,
            support_bounds=[-0.1, 0.1, -0.1, 0.1],
            margin=0.1,
            device_cfg=cuda_device_cfg,
        )

    with pytest.raises(ValueError):
        ComSupportCostCfg(
            weight=1.0,
            support_bounds=[-0.2, 0.2, -0.2, 0.2],
            convert_to_binary=True,
            center_weight=1.0,
            device_cfg=cuda_device_cfg,
        )


def test_com_support_box_values_and_gradient(cuda_device_cfg: DeviceCfg) -> None:
    """Verify inside/outside values, binary mode, and float32 finite-difference gradient."""
    cfg = ComSupportCostCfg(
        weight=10.0,
        support_bounds=[-0.2, 0.2, -0.15, 0.15],
        margin=0.05,
        center_weight=2.0,
        device_cfg=cuda_device_cfg,
    )
    cost = ComSupportCost(cfg)
    cost.setup_batch_tensors(batch_size=3, horizon=1)

    # Effective box is x in [-0.15, 0.15], y in [-0.10, 0.10]
    com = torch.tensor(
        [
            [[0.0, 0.0, 0.5, 10.0]],      # center: boundary=0, center=0
            [[0.05, -0.02, 0.5, 10.0]],   # inside: boundary=0, center=2*(0.05^2+0.02^2)
            [[0.25, 0.20, 0.5, 10.0]],    # outside: dx=0.10, dy=0.10
        ],
        device=cuda_device_cfg.device,
        dtype=torch.float32,
        requires_grad=True,
    )
    out = cost.forward(com)
    assert out.shape == (3, 1, 1)
    assert torch.isclose(out[0, 0, 0], torch.tensor(0.0, device=com.device), atol=1e-6)
    expected_inside = 2.0 * (0.05**2 + 0.02**2)
    assert torch.isclose(out[1, 0, 0], torch.tensor(expected_inside, device=com.device), atol=1e-6)
    expected_outside = 10.0 * (0.10**2 + 0.10**2) + 2.0 * (0.25**2 + 0.20**2)
    assert torch.isclose(out[2, 0, 0], torch.tensor(expected_outside, device=com.device), atol=1e-5)

    out.sum().backward()
    grad_analytic = com.grad.detach().clone()

    # Finite-difference check in float32
    eps = 1e-3
    grad_fd = torch.zeros_like(grad_analytic)
    base_com = com.detach().clone()
    for b in range(3):
        for dim in range(4):
            p_plus = base_com.clone()
            p_minus = base_com.clone()
            p_plus[b, 0, dim] += eps
            p_minus[b, 0, dim] -= eps
            grad_fd[b, 0, dim] = (cost.forward(p_plus).sum() - cost.forward(p_minus).sum()) / (2.0 * eps)
    assert torch.allclose(grad_analytic, grad_fd, atol=5e-3, rtol=1e-2)

    # Binary constraint mode: strictly 0 inside, weight outside
    bin_cfg = ComSupportCostCfg(
        weight=5000.0,
        support_bounds=[-0.2, 0.2, -0.15, 0.15],
        margin=0.05,
        convert_to_binary=True,
        device_cfg=cuda_device_cfg,
    )
    bin_cost = ComSupportCost(bin_cfg)
    bin_out = bin_cost.forward(base_com)
    assert bin_out[0, 0, 0].item() == 0.0
    assert bin_out[1, 0, 0].item() == 0.0
    assert bin_out[2, 0, 0].item() == 5000.0


def test_com_support_polygon_and_inplace_updates(cuda_device_cfg: DeviceCfg) -> None:
    """Verify arbitrary convex polygon half-spaces and CUDA-graph-safe in-place buffer updates."""
    # Diamond polygon |x| + |y| <= 0.2
    diamond = [[0.2, 0.0], [0.0, 0.2], [-0.2, 0.0], [0.0, -0.2]]
    cfg = ComSupportCostCfg(
        weight=100.0,
        support_polygon=diamond,
        margin=0.0,
        device_cfg=cuda_device_cfg,
    )
    cost = ComSupportCost(cfg)
    normals_ptr = cost._normals.data_ptr()
    offsets_ptr = cost._offsets.data_ptr()
    center_ptr = cost._center.data_ptr()

    pts = torch.tensor(
        [
            [[0.05, 0.05, 0.4, 1.0]],  # inside (|x|+|y|=0.10 <= 0.2)
            [[0.15, 0.15, 0.4, 1.0]],  # outside (|x|+|y|=0.30 > 0.2)
        ],
        device=cuda_device_cfg.device,
        dtype=torch.float32,
    )
    out = cost.forward(pts)
    assert out[0, 0, 0].item() == 0.0
    assert out[1, 0, 0].item() > 0.0

    # Shrink in-place with margin=0.1 -> now (0.05, 0.05) should be outside
    cost.update_support_polygon(diamond, margin=0.1)
    assert cost._normals.data_ptr() == normals_ptr
    assert cost._offsets.data_ptr() == offsets_ptr
    assert cost._center.data_ptr() == center_ptr
    out_shrunk = cost.forward(pts)
    assert out_shrunk[0, 0, 0].item() > 0.0


def test_com_support_frame_transform(cuda_device_cfg: DeviceCfg) -> None:
    """Verify CoM evaluation relative to a rotated and translated support_frame."""
    cfg = ComSupportCostCfg(
        weight=10.0,
        support_bounds=[-0.2, 0.2, -0.05, 0.05],
        support_frame="base_frame",
        device_cfg=cuda_device_cfg,
    )
    cfg.support_frame_idx = 0
    cost = ComSupportCost(cfg)

    # Frame translated to (1.0, 2.0, 0.0) and rotated +90 deg around Z:
    # world +Y maps to local +X (wide axis +-0.2), world -X maps to local +Y (narrow axis +-0.05)
    cos45 = float(torch.cos(torch.tensor(torch.pi / 4.0)).item())
    sin45 = float(torch.sin(torch.tensor(torch.pi / 4.0)).item())
    tool_poses = ToolPose(
        tool_frames=["base_frame"],
        position=torch.tensor([[[[1.0, 2.0, 0.0]]]], device=cuda_device_cfg.device, dtype=torch.float32),
        quaternion=torch.tensor(
            [[[[cos45, 0.0, 0.0, sin45]]]],
            device=cuda_device_cfg.device,
            dtype=torch.float32,
        ),
    )

    # World offset (0, +0.15) -> local (+0.15, 0) -> inside [-0.2, 0.2] x [-0.05, 0.05]
    com_inside = torch.tensor(
        [[[1.0, 2.15, 0.5, 10.0]]],
        device=cuda_device_cfg.device,
        dtype=torch.float32,
    )
    # World offset (+0.15, 0) -> local (0, -0.15) -> outside y in [-0.05, 0.05]
    com_outside = torch.tensor(
        [[[1.15, 2.0, 0.5, 10.0]]],
        device=cuda_device_cfg.device,
        dtype=torch.float32,
    )
    assert cost.forward(com_inside, tool_poses=tool_poses).item() == 0.0
    assert cost.forward(com_outside, tool_poses=tool_poses).item() > 0.0


def test_rollout_resolves_compute_com_and_backprops(cuda_device_cfg: DeviceCfg) -> None:
    """Verify RobotRolloutCfg auto-enables compute_com, evaluates link-derived support, and backprops."""
    task_root = get_task_configs_path()
    transition_dict = load_yaml(join_path(task_root, "ik/transition_ik.yml"))["transition_model_cfg"]
    robot_dict = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
    robot_cfg = RobotCfg.create(robot_dict, cuda_device_cfg)

    # Without com_support_cfg, compute_com remains False
    cfg_without = RobotRolloutCfg.create_with_component_types(
        data_dict={
            "transition_model_cfg": deepcopy(transition_dict),
            "cost_cfg": {},
        },
        robot_cfg=robot_cfg,
        device_cfg=cuda_device_cfg,
    )
    assert cfg_without.transition_model_cfg.compute_com is False

    # With com_support_cfg (box mode), compute_com auto-enables and gradients flow to q
    cfg_with = RobotRolloutCfg.create_with_component_types(
        data_dict={
            "transition_model_cfg": deepcopy(transition_dict),
            "cost_cfg": {
                "com_support_cfg": {
                    "weight": 100.0,
                    "support_bounds": [-0.05, 0.05, -0.05, 0.05],
                    "center_weight": 1.0,
                }
            },
            "constraint_cfg": {
                "com_support_cfg": {
                    "weight": 5000.0,
                    "support_bounds": [-0.05, 0.05, -0.05, 0.05],
                    "convert_to_binary": True,
                }
            },
        },
        robot_cfg=robot_cfg,
        device_cfg=cuda_device_cfg,
    )
    assert cfg_with.transition_model_cfg.compute_com is True

    rollout = RobotRollout(cfg_with, use_cuda_graph=False)
    q = rollout.default_joint_position.reshape(1, 1, -1).clone().detach().requires_grad_(True)
    state = rollout.compute_state_from_action(q)
    assert state.robot_com is not None
    assert state.robot_com.shape == (1, 1, 4)

    cost_col = rollout.cost_manager.compute_costs(state)
    assert "com_support" in cost_col.names
    com_cost_val = cost_col.values[cost_col.names.index("com_support")]
    assert com_cost_val.shape == (1, 1, 1)
    com_cost_val.sum().backward()
    assert q.grad is not None
    assert torch.isfinite(q.grad).all()
    assert q.grad.abs().sum().item() > 0.0

    # Link-derived support polygon mode on Franka base link
    cfg_links = RobotRolloutCfg.create_with_component_types(
        data_dict={
            "transition_model_cfg": deepcopy(transition_dict),
            "cost_cfg": {
                "com_support_cfg": {
                    "weight": 50.0,
                    "support_link_names": ["panda_link0"],
                    "margin": 0.01,
                }
            },
        },
        robot_cfg=robot_cfg,
        device_cfg=cuda_device_cfg,
    )
    rollout_links = RobotRollout(cfg_links, use_cuda_graph=False)
    state_links = rollout_links.compute_state_from_action(q.detach())
    cost_links = rollout_links.cost_manager.compute_costs(state_links)
    assert "com_support" in cost_links.names
    assert torch.isfinite(cost_links.values[0]).all()


def test_com_support_cuda_graph_replay(cuda_device_cfg: DeviceCfg) -> None:
    """Verify ComSupportCost works cleanly inside a captured CUDA graph with in-place updates."""
    cfg = ComSupportCostCfg(
        weight=25.0,
        support_bounds=[-0.2, 0.2, -0.2, 0.2],
        margin=0.0,
        center_weight=1.0,
        device_cfg=cuda_device_cfg,
    )
    cost = ComSupportCost(cfg)
    cost.setup_batch_tensors(batch_size=4, horizon=2)

    com_in = torch.zeros((4, 2, 4), device=cuda_device_cfg.device, dtype=torch.float32)
    com_in[:, :, 0] = 0.15
    com_in[:, :, 3] = 10.0

    # Warmup then capture
    _ = cost.forward(com_in)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_buf = cost.forward(com_in)
    torch.cuda.synchronize()

    g.replay()
    torch.cuda.synchronize()
    val_wide = out_buf.clone()

    # Shrink bounds in-place so x=0.15 is now outside [-0.1, 0.1], then replay same graph
    cost.update_support_bounds([-0.1, 0.1, -0.1, 0.1], margin=0.0, center_weight=1.0)
    g.replay()
    torch.cuda.synchronize()
    val_tight = out_buf.clone()

    assert torch.all(val_tight > val_wide)
    expected = 25.0 * (0.05**2) + 1.0 * (0.15**2)
    assert torch.allclose(val_tight, torch.full_like(val_tight, expected), atol=1e-5)


@pytest.mark.parametrize("binary", [False, True])
def test_com_constraint_rejects_middle_sample_and_guides_projection(
    cuda_device_cfg: DeviceCfg, binary: bool,
) -> None:
    """A valid endpoint cannot hide a support violation along the path."""
    cost = ComSupportCost(ComSupportCostCfg(
        weight=5000.0, support_bounds=[-0.2, 0.2, -0.1, 0.1], margin=0.02,
        center_weight=0.0, convert_to_binary=binary, device_cfg=cuda_device_cfg,
    ))
    cost.setup_batch_tensors(batch_size=1, horizon=3)
    com = cuda_device_cfg.to_device([
        [[0.0, 0.0, 1.0, 10.0], [0.19, 0.0, 1.0, 10.0], [0.0, 0.0, 1.0, 10.0]],
    ]).requires_grad_(True)
    values = cost.forward(com)
    constraints = CostsAndConstraints(constraints=CostCollection(
        names=["com_support"], values=[values],
    ))
    assert constraints.get_feasible(sum_horizon=False).tolist() == [[True, False, True]]
    assert not bool(constraints.get_feasible(sum_horizon=True).all())
    if not binary:
        # The RRT projection minimizes strict constraint residuals. Binary costs
        # are suitable for acceptance, but smooth costs must guide projection.
        values.square().sum().backward()
        assert com.grad[0, 1, 0] > 0.0
        assert torch.count_nonzero(com.grad[:, [0, 2]]) == 0
