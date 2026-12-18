# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Scalar and endpoint-gradient tests for relative tool-transform cost."""

# Standard Library
import math

# Third Party
import pytest
import torch

# CuRobo
from curobo._src.cost.cost_tool_relative_transform import ToolRelativeTransformCost
from curobo._src.cost.cost_tool_relative_transform_cfg import ToolRelativeTransformCostCfg
from curobo._src.cost.criteria_tool_relative_transform import ToolRelativeTransformCriteria
from curobo._src.types.device_cfg import DeviceCfg
from curobo._src.types.target_tool_relative_transform import ToolRelativeTransformTarget
from curobo._src.types.tool_pose import ToolPose
from curobo._src.util.warp import init_warp


@pytest.fixture(scope="module", autouse=True)
def setup_warp() -> None:
    """Initialize Warp before compiling the relative-cost CPU kernel."""
    init_warp(quiet=True)


def _axis_angle_quaternion_wxyz(axis: torch.Tensor, angle: float) -> torch.Tensor:
    axis = axis / torch.linalg.vector_norm(axis)
    half_angle = 0.5 * angle
    return torch.cat(
        (
            torch.tensor([math.cos(half_angle)], dtype=torch.float32),
            axis * math.sin(half_angle),
        )
    )


def _quaternion_multiply_wxyz(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    scalar = lhs[:1] * rhs[:1] - torch.dot(lhs[1:], rhs[1:])
    vector = lhs[:1] * rhs[1:] + rhs[:1] * lhs[1:] + torch.linalg.cross(lhs[1:], rhs[1:])
    return torch.cat((scalar, vector))


def _left_perturb_quaternion(quaternion: torch.Tensor, axis: int, step: float) -> torch.Tensor:
    perturbation_axis = torch.zeros(3, dtype=quaternion.dtype)
    perturbation_axis[axis] = 1.0
    delta_quaternion = _axis_angle_quaternion_wxyz(perturbation_axis, step)
    return _quaternion_multiply_wxyz(delta_quaternion, quaternion)


def _make_cost(
    criteria: ToolRelativeTransformCriteria,
    *,
    tool_frames: list[str] | None = None,
) -> ToolRelativeTransformCost:
    frames = ["reference", "tool"] if tool_frames is None else tool_frames
    device_cfg = DeviceCfg(device=torch.device("cpu"), dtype=torch.float32)
    cost = ToolRelativeTransformCost(
        ToolRelativeTransformCostCfg(
            weight=[2.0, 3.0],
            reference_tool_frame="reference",
            tool_frames=frames,
            tool_relative_transform_criteria={"tool": criteria},
            device_cfg=device_cfg,
        )
    )
    cost.setup_batch_tensors(batch_size=1, horizon=1)
    return cost


def _evaluate_sum(
    cost: ToolRelativeTransformCost,
    position: torch.Tensor,
    quaternion: torch.Tensor,
    target: ToolRelativeTransformTarget,
) -> torch.Tensor:
    values, _, _ = cost.forward(
        current_tool_poses=ToolPose(
            tool_frames=cost.tool_frames,
            position=position,
            quaternion=quaternion,
        ),
        tool_relative_transform_target=target,
        idxs_tool_relative_transform_target=torch.zeros((1, 1), dtype=torch.int32),
    )
    return values.sum()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_relative_path_checks_middle_sample_and_ignores_dense_padding(device: str) -> None:
    """Endpoint convergence cannot hide a broken relation in the valid path."""
    device_cfg = DeviceCfg(device=torch.device(device), dtype=torch.float32)
    frames = ["reference", "tool"]
    cost = ToolRelativeTransformCost(
        ToolRelativeTransformCostCfg(
            weight=[2.0, 3.0],
            reference_tool_frame="reference",
            tool_frames=frames,
            tool_relative_transform_criteria={
                "tool": ToolRelativeTransformCriteria.rigid(
                    position_tolerance=0.005,
                    orientation_tolerance=0.02,
                    device_cfg=device_cfg,
                ),
            },
            enforce_path_tolerance=True,
            device_cfg=device_cfg,
        )
    )
    cost.setup_batch_tensors(1, 4)
    position = torch.zeros((1, 4, 2, 3), **device_cfg.as_torch_dict())
    position[:, :, 1, 0] = 1.0
    position[:, 1, 1, 0] += 0.1
    position[:, 3] = torch.nan
    quaternion = torch.zeros((1, 4, 2, 4), **device_cfg.as_torch_dict())
    quaternion[..., 0] = 1.0
    poses = ToolPose(frames, position, quaternion)
    target = ToolRelativeTransformTarget(
        reference_tool_frame="reference",
        tool_frames=frames,
        position=position[:, 0].clone(),
        quaternion=quaternion[:, 0].clone(),
    )
    cost.set_reference_samples(
        torch.zeros((1, 4), **device_cfg.as_torch_dict()),
        torch.tensor([3], device=device_cfg.device, dtype=torch.int32),
        0,
    )
    _, linear, angular = cost.forward(
        poses, target, torch.zeros((1, 1), device=device_cfg.device, dtype=torch.int32)
    )
    assert cost.get_path_feasibility(linear, angular, poses).tolist() == [
        [True, False, True, True]
    ]
    # A broken reference quaternion also invalidates an active relation.
    quaternion[:, 0, 0] = 0.0
    assert not bool(cost.get_path_feasibility(linear, angular, poses)[0, 0])


def test_relative_cost_matches_simple_scalar_value_and_distances() -> None:
    """The cost reports one relation and leaves the reference slot at zero."""
    device_cfg = DeviceCfg(device=torch.device("cpu"), dtype=torch.float32)
    criteria = ToolRelativeTransformCriteria(
        position_axis_scale=[2.0, 1.0, 1.0],
        rotation_axis_scale=[1.0, 1.0, 2.0],
        device_cfg=device_cfg,
    )
    cost = _make_cost(criteria)
    position = torch.tensor([[[[1.0, 0.0, 0.0], [3.0, 1.0, 0.0]]]])
    quaternion = torch.stack(
        (
            torch.tensor([1.0, 0.0, 0.0, 0.0]),
            _axis_angle_quaternion_wxyz(torch.tensor([0.0, 0.0, 1.0]), 0.2),
        )
    ).reshape(1, 1, 2, 4)
    target = ToolRelativeTransformTarget(
        reference_tool_frame="reference",
        tool_frames=["reference", "tool"],
        position=torch.tensor([[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]]]),
        quaternion=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
    )

    values, position_distance, rotation_distance = cost.forward(
        current_tool_poses=ToolPose(
            tool_frames=["reference", "tool"],
            position=position,
            quaternion=quaternion,
        ),
        tool_relative_transform_target=target,
        idxs_tool_relative_transform_target=torch.zeros((1, 1), dtype=torch.int32),
    )

    expected_rotation_distance = 4.0 * math.sin(0.1)
    expected_cost = 4.0 + 3.0 * expected_rotation_distance**2
    torch.testing.assert_close(
        values[0, 0], torch.tensor([0.0, expected_cost]), atol=2.0e-5, rtol=0.0
    )
    torch.testing.assert_close(position_distance[0, 0], torch.tensor([0.0, 2.0]))
    torch.testing.assert_close(
        rotation_distance[0, 0],
        torch.tensor([0.0, expected_rotation_distance]),
        atol=2.0e-6,
        rtol=0.0,
    )


def test_relative_cost_routes_target_groups() -> None:
    """Each batch lane selects its complete aligned relative-target group."""
    device_cfg = DeviceCfg(device=torch.device("cpu"), dtype=torch.float32)
    cost = _make_cost(ToolRelativeTransformCriteria.track_position(device_cfg=device_cfg))
    cost.setup_batch_tensors(batch_size=2, horizon=1)
    current_position = torch.tensor(
        [
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]],
        ]
    )
    current_quaternion = torch.tensor(
        [
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]],
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]],
        ]
    )
    target = ToolRelativeTransformTarget(
        reference_tool_frame="reference",
        tool_frames=["reference", "tool"],
        position=torch.tensor(
            [
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
            ]
        ),
        quaternion=torch.tensor(
            [
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            ]
        ),
    )

    values, _, _ = cost.forward(
        current_tool_poses=ToolPose(
            tool_frames=["reference", "tool"],
            position=current_position,
            quaternion=current_quaternion,
        ),
        tool_relative_transform_target=target,
        idxs_tool_relative_transform_target=torch.tensor([[0], [1]], dtype=torch.int32),
    )

    torch.testing.assert_close(values[:, 0, 1], torch.tensor([0.0, 4.0]))


def test_relative_endpoint_gradients_match_independent_finite_differences() -> None:
    """Both endpoint translations and world-left rotations match finite differences."""
    device_cfg = DeviceCfg(device=torch.device("cpu"), dtype=torch.float32)
    direction_position = torch.tensor([1.0, -2.0, 0.7])
    direction_position /= torch.linalg.vector_norm(direction_position)
    direction_rotation = torch.tensor([-0.3, 1.1, 0.8])
    direction_rotation /= torch.linalg.vector_norm(direction_rotation)
    criteria = ToolRelativeTransformCriteria(
        position_projector=torch.eye(3) - torch.outer(direction_position, direction_position),
        rotation_projector=torch.eye(3) - torch.outer(direction_rotation, direction_rotation),
        position_axis_scale=[1.7, 0.6, 1.2],
        rotation_axis_scale=[0.7, 1.4, 1.1],
        device_cfg=device_cfg,
    )
    cost = _make_cost(criteria)
    position = torch.tensor([[[[0.3, -0.4, 0.2], [1.0, 0.7, -0.5]]]], requires_grad=True)
    quaternion = torch.stack(
        (
            _axis_angle_quaternion_wxyz(torch.tensor([0.4, -0.2, 0.9]), 0.8),
            _axis_angle_quaternion_wxyz(torch.tensor([-0.5, 0.7, 0.3]), -0.6),
        )
    ).reshape(1, 1, 2, 4)
    quaternion.requires_grad_(True)
    target = ToolRelativeTransformTarget(
        reference_tool_frame="reference",
        tool_frames=["reference", "tool"],
        position=torch.tensor([[[0.0, 0.0, 0.0], [0.4, -0.1, 0.8]]]),
        quaternion=torch.stack(
            (
                torch.tensor([1.0, 0.0, 0.0, 0.0]),
                _axis_angle_quaternion_wxyz(torch.tensor([0.2, 0.8, -0.4]), 0.5),
            )
        ).reshape(1, 2, 4),
    )

    value = _evaluate_sum(cost, position, quaternion, target)
    value.backward()
    analytic_position = position.grad.detach().clone()[0, 0]
    analytic_quaternion = quaternion.grad.detach().clone()[0, 0]

    position_step = 2.0e-3
    for link_index in range(2):
        for axis in range(3):
            plus = position.detach().clone()
            minus = position.detach().clone()
            plus[0, 0, link_index, axis] += position_step
            minus[0, 0, link_index, axis] -= position_step
            finite_difference = (
                _evaluate_sum(cost, plus, quaternion.detach(), target)
                - _evaluate_sum(cost, minus, quaternion.detach(), target)
            ) / (2.0 * position_step)
            torch.testing.assert_close(
                analytic_position[link_index, axis],
                finite_difference,
                atol=2.0e-3,
                rtol=2.0e-3,
            )

    rotation_step = 2.0e-3
    for link_index in range(2):
        for axis in range(3):
            plus = quaternion.detach().clone()
            minus = quaternion.detach().clone()
            plus[0, 0, link_index] = _left_perturb_quaternion(
                plus[0, 0, link_index], axis, rotation_step
            )
            minus[0, 0, link_index] = _left_perturb_quaternion(
                minus[0, 0, link_index], axis, -rotation_step
            )
            finite_difference = (
                _evaluate_sum(cost, position.detach(), plus, target)
                - _evaluate_sum(cost, position.detach(), minus, target)
            ) / (2.0 * rotation_step)

            axis_vector = torch.zeros(3)
            axis_vector[axis] = 1.0
            delta_quaternion = torch.cat(
                (
                    -0.5 * torch.dot(axis_vector, quaternion.detach()[0, 0, link_index, 1:])[None],
                    0.5
                    * (
                        quaternion.detach()[0, 0, link_index, 0] * axis_vector
                        + torch.linalg.cross(
                            axis_vector, quaternion.detach()[0, 0, link_index, 1:]
                        )
                    ),
                )
            )
            analytic_directional = torch.dot(analytic_quaternion[link_index], delta_quaternion)
            torch.testing.assert_close(
                analytic_directional,
                finite_difference,
                atol=3.0e-3,
                rtol=3.0e-3,
            )


def test_relative_cost_rejects_mismatched_target_metadata() -> None:
    """Runtime target metadata must match the cost's fixed topology."""
    device_cfg = DeviceCfg(device=torch.device("cpu"), dtype=torch.float32)
    cost = _make_cost(ToolRelativeTransformCriteria.rigid(device_cfg=device_cfg))
    pose = ToolPose(
        tool_frames=["reference", "tool"],
        position=torch.zeros((1, 1, 2, 3)),
        quaternion=torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]]),
    )
    target = ToolRelativeTransformTarget(
        reference_tool_frame="tool",
        tool_frames=["reference", "tool"],
        position=torch.zeros((1, 2, 3)),
        quaternion=torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]),
    )

    with pytest.raises(ValueError, match="reference_tool_frame"):
        cost.forward(
            current_tool_poses=pose,
            tool_relative_transform_target=target,
            idxs_tool_relative_transform_target=torch.zeros((1, 1), dtype=torch.int32),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_relative_cost_cuda_kernel_smoke() -> None:
    """Compile and evaluate the conventional relation kernel on CUDA."""
    device_cfg = DeviceCfg(device=torch.device("cuda:0"), dtype=torch.float32)
    cost = ToolRelativeTransformCost(
        ToolRelativeTransformCostCfg(
            weight=[2.0, 0.0],
            reference_tool_frame="reference",
            tool_frames=["reference", "tool"],
            tool_relative_transform_criteria={
                "tool": ToolRelativeTransformCriteria.track_position(device_cfg=device_cfg)
            },
            device_cfg=device_cfg,
        )
    )
    cost.setup_batch_tensors(batch_size=1, horizon=1)
    pose = ToolPose(
        tool_frames=["reference", "tool"],
        position=torch.tensor([[[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]], device=device_cfg.device),
        quaternion=torch.tensor(
            [[[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]]],
            device=device_cfg.device,
        ),
    )
    target = ToolRelativeTransformTarget(
        reference_tool_frame="reference",
        tool_frames=["reference", "tool"],
        position=torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], device=device_cfg.device),
        quaternion=torch.tensor(
            [[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]],
            device=device_cfg.device,
        ),
    )

    values, position_distance, rotation_distance = cost.forward(
        current_tool_poses=pose,
        tool_relative_transform_target=target,
        idxs_tool_relative_transform_target=torch.zeros(
            (1, 1), dtype=torch.int32, device=device_cfg.device
        ),
    )

    torch.testing.assert_close(values.cpu(), torch.tensor([[[0.0, 1.0]]]))
    torch.testing.assert_close(position_distance.cpu(), torch.tensor([[[0.0, 1.0]]]))
    torch.testing.assert_close(rotation_distance.cpu(), torch.zeros((1, 1, 2)))


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
@pytest.mark.parametrize('position_peak, angle_peak, accepted', [
    (0.0029995, 0., True), (0.00300044, 0., False),
    (0., 0.01999, True), (0., 0.02001, False),
])
def test_physical_boundary_matches_acceptance_and_raw_summary(
    device: str, position_peak: float, angle_peak: float, accepted: bool,
) -> None:
    """Strict physical tolerances agree with raw dense metrics near 3 mm / 0.02 rad."""
    from curobo._src.solver.metrics_pose_task import compute_pose_task_metrics

    cfg = DeviceCfg(device=torch.device(device), dtype=torch.float32)
    criterion = ToolRelativeTransformCriteria.rigid(
        position_tolerance=0.003, orientation_tolerance=0.02, device_cfg=cfg,
    )
    cost = ToolRelativeTransformCost(ToolRelativeTransformCostCfg(
        weight=[2.,3.], reference_tool_frame='ref', tool_frames=['ref','tool'],
        tool_relative_transform_criteria={'tool': criterion}, enforce_path_tolerance=True,
        device_cfg=cfg,
    ))
    cost.setup_batch_tensors(1,4)
    position = torch.zeros((1,4,2,3), **cfg.as_torch_dict())
    quaternion = torch.zeros((1,4,2,4), **cfg.as_torch_dict())
    quaternion[...,0] = 1.
    target = ToolRelativeTransformTarget('ref',['ref','tool'],position[:,0].clone(),
                                         quaternion[:,0].clone())
    position[0,1,1,0] = position_peak
    quaternion[0,1,1,0] = math.cos(angle_peak/2)
    quaternion[0,1,1,3] = math.sin(angle_peak/2)
    position[:,3] = torch.nan
    quaternion[:,3] = torch.nan
    poses = ToolPose(['ref','tool'],position,quaternion)
    counts = torch.tensor([3],device=cfg.device,dtype=torch.int32)
    cost.set_reference_samples(torch.zeros((1,4),**cfg.as_torch_dict()),counts,0)
    indices = torch.zeros((1,1),device=cfg.device,dtype=torch.int32)
    _,linear,angular = cost.forward(poses,target,indices)
    assert cost.get_path_feasibility(linear,angular,poses).tolist() == [[True,accepted,True,True]]
    summary = compute_pose_task_metrics(
        tool_poses=poses, valid_steps=counts, batch_size=1, num_seeds=1,
        relative_target=target, relative_target_indices=indices, relative_criteria={'tool':criterion},
    )
    assert float(summary.max_relative_position_error.max()) == pytest.approx(position_peak,abs=1e-8)
    assert float(summary.max_relative_rotation_error.max()) == pytest.approx(angle_peak,abs=1e-7)


def test_reference_inversion_couples_translation_to_orientation_residual() -> None:
    """Document why equal per-reference tolerances are not symmetric under inversion."""
    cfg = DeviceCfg(device=torch.device('cpu'), dtype=torch.float32)
    position = torch.zeros((1,1,2,3), **cfg.as_torch_dict())
    position[0,0,1,0] = 1.
    desired_q = torch.zeros((1,1,2,4), **cfg.as_torch_dict())
    desired_q[...,0] = 1.
    desired = ToolPose(['a','b'],position.clone(),desired_q.clone())
    actual_q = desired_q.clone()
    actual_q[0,0,1] = torch.tensor([math.cos(0.005),0.,0.,math.sin(0.005)])
    actual = ToolPose(['a','b'],position,actual_q)
    accepted = []
    for reference, follower in [('a','b'),('b','a')]:
        target = ToolRelativeTransformTarget.from_tool_pose(desired,reference)
        cost = ToolRelativeTransformCost(ToolRelativeTransformCostCfg(
            weight=[2.,3.], reference_tool_frame=reference,tool_frames=['a','b'],
            enforce_path_tolerance=True, device_cfg=cfg,
            tool_relative_transform_criteria={follower:ToolRelativeTransformCriteria.rigid(
                position_tolerance=0.003,orientation_tolerance=0.02,device_cfg=cfg)},
        ))
        cost.setup_batch_tensors(1,1)
        _,linear,angular=cost.forward(actual,target,torch.zeros((1,1),dtype=torch.int32))
        accepted.append(bool(cost.get_path_feasibility(linear,angular,actual).all()))
    assert accepted == [True,False]


@pytest.mark.parametrize('device', ['cpu', 'cuda:0'])
def test_symmetric_cost_is_reference_invariant_and_differentiable(device: str) -> None:
    cfg = DeviceCfg(device=torch.device(device),dtype=torch.float32)
    p = torch.zeros((1,1,2,3),**cfg.as_torch_dict()); p[0,0,1,0]=1.
    q = torch.zeros((1,1,2,4),**cfg.as_torch_dict());q[...,0]=1.
    desired = ToolPose(['a','b'],p.clone(),q.clone())
    q[0,0,1] = q.new_tensor([math.cos(0.005),0.,0.,math.sin(0.005)])
    values=[]; gradients=[]
    for reference,follower in [('a','b'),('b','a')]:
        cost=ToolRelativeTransformCost(ToolRelativeTransformCostCfg(
            weight=[2.,3.],reference_tool_frame=reference,tool_frames=['a','b'],
            symmetric=True,enforce_path_tolerance=True,device_cfg=cfg,
            tool_relative_transform_criteria={follower:ToolRelativeTransformCriteria.rigid(
                position_tolerance=0.003,orientation_tolerance=0.02,device_cfg=cfg)},
        ))
        cost.setup_batch_tensors(1,1)
        target=ToolRelativeTransformTarget.from_tool_pose(desired,reference)
        cp,cq=p.clone().requires_grad_(),q.clone().requires_grad_()
        poses=ToolPose(['a','b'],cp,cq)
        value,linear,angular=cost.forward(poses,target,torch.zeros((1,1),device=cfg.device,dtype=torch.int32))
        assert not bool(cost.get_path_feasibility(linear,angular,poses).all())
        value.sum().backward()
        values.append(value.sum().detach());gradients.append((cp.grad.clone(),cq.grad.clone()))
    torch.testing.assert_close(values[0],values[1])
    for i in (0,1): torch.testing.assert_close(gradients[0][i],gradients[1][i],atol=1e-6,rtol=1e-4)
    assert gradients[0][1].abs().sum()>0
    # Finite difference against the summed symmetric objective, in float32.
    epsilon=1e-4
    plus=p.clone();minus=p.clone()
    plus[0,0,0,1]+=epsilon;minus[0,0,0,1]-=epsilon
    index=torch.zeros((1,1),device=cfg.device,dtype=torch.int32)
    upper=cost.forward(ToolPose(['a','b'],plus,q),target,index)[0].sum().clone()
    lower=cost.forward(ToolPose(['a','b'],minus,q),target,index)[0].sum().clone()
    estimate=(upper-lower)/(2*epsilon)
    torch.testing.assert_close(estimate,gradients[1][0][0,0,0,1],atol=1e-5,rtol=1e-2)


def test_symmetric_cuda_graph_replays_target_and_criteria_updates() -> None:
    cfg=DeviceCfg(device=torch.device('cuda:0'),dtype=torch.float32)
    criterion=ToolRelativeTransformCriteria.rigid(position_tolerance=0.003,
                                                 orientation_tolerance=0.02,device_cfg=cfg)
    cost=ToolRelativeTransformCost(ToolRelativeTransformCostCfg(
        weight=[2.,3.],reference_tool_frame='a',tool_frames=['a','b'],symmetric=True,
        enforce_path_tolerance=True,device_cfg=cfg,tool_relative_transform_criteria={'b':criterion},
    ))
    cost.setup_batch_tensors(1,1)
    p=torch.zeros((1,1,2,3),**cfg.as_torch_dict());p[0,0,1,0]=1.
    q=torch.zeros((1,1,2,4),**cfg.as_torch_dict());q[...,0]=1.
    desired=ToolPose(['a','b'],p.clone(),q.clone())
    target=ToolRelativeTransformTarget.from_tool_pose(desired,'a')
    q[0,0,1]=q.new_tensor([math.cos(0.005),0.,0.,math.sin(0.005)])
    poses=ToolPose(['a','b'],p,q)
    indices=torch.zeros((1,1),device=cfg.device,dtype=torch.int32)
    def evaluate() -> torch.Tensor:
        _,linear,angular=cost.forward(poses,target,indices)
        return cost.get_path_feasibility(linear,angular,poses)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): captured=evaluate()
    graph.replay();assert not bool(captured.all())
    q[0,0,1].copy_(q.new_tensor([1.,0.,0.,0.]))
    graph.replay();assert bool(captured.all())
    target.position[0,1,0] += 0.02
    graph.replay();assert not bool(captured.all())
    cost.update_tool_relative_transform_criteria({'b':ToolRelativeTransformCriteria.disabled(device_cfg=cfg)})
    graph.replay();assert bool(captured.all())
