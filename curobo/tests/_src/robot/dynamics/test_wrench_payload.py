# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Payload wrench balance, frame transforms and differentiability."""
from __future__ import annotations

import pytest
import torch

from curobo._src.robot.dynamics.wrench_payload import (
    distribute_payload_wrench, payload_wrench_compensation, validate_load_fraction,
)


@pytest.mark.parametrize('reference', [0, 1])
@pytest.mark.parametrize('weights', [[1., 0.], [0., 1.], [0.5, 0.5], [0.2, 0.8]])
def test_compensation_preserves_whole_robot_wrench(reference: int, weights: list[float]) -> None:
    positions = torch.tensor([[0.2, 0.4, 0.1], [-0.3, -0.2, 0.6]], device='cuda')
    rotations = torch.eye(3, device='cuda').repeat(2, 1, 1)
    rotations[1] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]], device='cuda')
    center = torch.tensor([0.1, 0.0, 0.3], device='cuda')
    required = torch.tensor([1., 2., 3., 2., -1., 9.81], device='cuda')
    fractions = torch.tensor(weights, device='cuda')
    validate_load_fraction(fractions)
    distributed = distribute_payload_wrench(required, center, positions, rotations, fractions)
    force = (rotations @ distributed[:, 3:, None]).squeeze(-1)
    moment = (rotations @ distributed[:, :3, None]).squeeze(-1)
    torch.testing.assert_close(force.sum(0), required[3:])
    torch.testing.assert_close((moment + torch.linalg.cross(positions - center, force)).sum(0),
                               required[:3])
    compensation = payload_wrench_compensation(required, center, positions, rotations, fractions, reference)
    ef = (rotations @ compensation[:, 3:, None]).squeeze(-1)
    em = (rotations @ compensation[:, :3, None]).squeeze(-1)
    torch.testing.assert_close(ef.sum(0), torch.zeros(3, device='cuda'), atol=2e-6, rtol=0)
    torch.testing.assert_close((em + torch.linalg.cross(positions, ef)).sum(0),
                               torch.zeros(3, device='cuda'), atol=2e-6, rtol=0)
    # The tree already contains the entire negative reaction at its attachment side.
    old = distribute_payload_wrench(required, center, positions, rotations,
                                    torch.eye(2, device='cuda')[reference])
    torch.testing.assert_close(-old + compensation, -distributed, atol=2e-6, rtol=1e-5)


def test_known_gravity_transfer_and_reference_invariance() -> None:
    p = torch.tensor([[0., 1., 0.], [0., -1., 0.]], device='cuda')
    r = torch.eye(3, device='cuda').repeat(2, 1, 1)
    c = torch.zeros(3, device='cuda')
    w = torch.tensor([0., 0., 0., 0., 0., 10.], device='cuda')
    f = torch.tensor([0.5, 0.5], device='cuda')
    desired = distribute_payload_wrench(w, c, p, r, f)
    torch.testing.assert_close(desired[:, 0], torch.tensor([-5., 5.], device='cuda'))
    reactions = []
    for reference in (0, 1):
        tree = -distribute_payload_wrench(w, c, p, r, torch.eye(2, device='cuda')[reference])
        reactions.append(tree + payload_wrench_compensation(w, c, p, r, f, reference))
    torch.testing.assert_close(reactions[0], reactions[1])


@pytest.mark.parametrize('weights', [[-0.1, 1.1], [0.4, 0.4], [float('nan'), 1.], [1., 0., 0.]])
def test_invalid_fraction(weights: list[float]) -> None:
    with pytest.raises(ValueError):
        validate_load_fraction(torch.tensor(weights, device='cuda'))


def test_batch_gradients_and_cuda_graph_updates() -> None:
    p = torch.randn(2, 3, 2, 3, device='cuda', dtype=torch.float32, requires_grad=True)
    w = torch.randn(2, 3, 6, device='cuda', dtype=torch.float32, requires_grad=True)
    c = torch.zeros(2, 3, 3, device='cuda')
    r = torch.eye(3, device='cuda').expand(2, 3, 2, 3, 3)
    f = torch.tensor([0.3, 0.7], device='cuda')
    result = payload_wrench_compensation(w, c, p, r, f, 0)
    result.square().sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert torch.isfinite(w.grad).all() and w.grad.abs().sum() > 0
    p, w = p.detach(), w.detach()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            payload_wrench_compensation(w, c, p, r, f, 0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = payload_wrench_compensation(w, c, p, r, f, 0)
    address = captured.data_ptr()
    f.copy_(torch.tensor([0.8, 0.2], device='cuda'))
    graph.replay()
    torch.testing.assert_close(captured, payload_wrench_compensation(w, c, p, r, f, 0))
    assert captured.data_ptr() == address
