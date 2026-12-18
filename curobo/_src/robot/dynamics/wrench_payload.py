# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Differentiable fixed-ratio rigid payload wrench allocation.

Pure tensor operations accept arbitrary leading batch/time dimensions. Wrenches
use [moment, force]. These helpers do not compute the required payload wrench
from accelerations or configure a planner's dynamics rollout.
"""
from __future__ import annotations

import torch

from curobo._src.util.logging import log_and_raise


def validate_load_fraction(fractions: torch.Tensor) -> None:
    """Validate nonnegative float32 [...,2] fractions summing to one before capture."""
    if (fractions.dtype != torch.float32 or fractions.ndim < 1
            or fractions.shape[-1] != 2 or not bool(torch.isfinite(fractions).all())
            or bool((fractions < 0).any())
            or not bool(torch.allclose(fractions.sum(-1), torch.ones_like(fractions.sum(-1)),
                                       atol=1e-6, rtol=0))):
        log_and_raise('Payload fractions must be finite nonnegative float32 [...,2] summing to one')


def distribute_payload_wrench(
    required_wrench: torch.Tensor,
    com_position: torch.Tensor,
    link_positions: torch.Tensor,
    link_rotations: torch.Tensor,
    fractions: torch.Tensor,
) -> torch.Tensor:
    """Return robot-on-payload wrenches [...,2,6] about each link origin in its axes.

    required_wrench [...,6] is expressed in planning axes about the payload CoM.
    com_position [...,3], link_positions [...,2,3] and link_rotations [...,2,3,3]
    are planning-frame quantities. Rotations map link to planning coordinates.
    Fractions [...,2] broadcast across leading dimensions. Call
    validate_load_fraction before capture and after any fraction update, and
    supply compatible finite float32 tensors and proper rotation matrices.
    Full rigid contacts are assumed, including transmission of contact moments.
    """
    if (required_wrench.shape[-1:] != (6,) or com_position.shape[-1:] != (3,)
            or link_positions.shape[-2:] != (2, 3)
            or link_rotations.shape[-3:] != (2, 3, 3)
            or fractions.shape[-1:] != (2,)):
        log_and_raise('Incompatible payload wrench, CoM, link pose or fraction shapes')
    force = required_wrench[..., None, 3:] * fractions[..., :, None]
    moment = required_wrench[..., None, :3] * fractions[..., :, None]
    # Move the wrench origin from CoM to link origin before rotating its axes.
    moment = moment + torch.linalg.cross(com_position[..., None, :] - link_positions, force)
    inverse = link_rotations.transpose(-1, -2)
    return torch.cat(((inverse @ moment.unsqueeze(-1)).squeeze(-1),
                      (inverse @ force.unsqueeze(-1)).squeeze(-1)), dim=-1)


def payload_wrench_compensation(
    required_wrench: torch.Tensor,
    com_position: torch.Tensor,
    link_positions: torch.Tensor,
    link_rotations: torch.Tensor,
    fractions: torch.Tensor,
    reference_index: int,
) -> torch.Tensor:
    """Return extra external wrenches [...,2,6] for a single-attachment tree.

    The payload's full inertia must already be present once on reference_index.
    Replace its original robot load by the distributed negative reaction using
    external = original_required - distributed_required. Dynamics subtracts
    external from required joint wrench. Thus tree reaction plus this external
    equals the desired reaction. This is not a second payload inertia.
    The caller scatters the two outputs into the full model's f_ext link slots.
    Shapes, units and contact assumptions match distribute_payload_wrench.
    """
    if isinstance(reference_index, bool) or reference_index not in (0, 1):
        log_and_raise('Payload reference_index must be 0 or 1')
    one = torch.ones_like(fractions[..., 0])
    zero = torch.zeros_like(one)
    reference = torch.stack((one, zero) if reference_index == 0 else (zero, one), dim=-1)
    original = distribute_payload_wrench(
        required_wrench, com_position, link_positions, link_rotations, reference,
    )
    distributed = distribute_payload_wrench(
        required_wrench, com_position, link_positions, link_rotations, fractions,
    )
    return original - distributed
