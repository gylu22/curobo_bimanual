# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Short-window MPC constraint checks and synchronized braking candidates."""

import torch

from curobo._src.state.state_joint import JointState
from curobo._src.util.logging import log_and_raise


def scene_window_valid(distance: torch.Tensor, steps: int) -> torch.Tensor:
    """Require nonincreasing penetration per sphere and progress within the window."""
    window = distance[:, :steps]
    clear = (window <= 0).all(dim=(1, 2))
    decreasing = (window[:, 1:] <= window[:, :-1]).all(dim=(1, 2))
    progress = (window[:, -1] < window[:, 0]).any(dim=-1)
    return torch.isfinite(window).all(dim=(1, 2)) & (clear | (decreasing & progress))


def braking_sequence(
    state: JointState, horizon: int, start: int, dt: float, duration: float
) -> JointState:
    """Integrate cubic velocity from measured velocity/acceleration to rest.

    All joints stop together. Sample start is the first command after the measured
    state. The caller must validate the complete candidate before dispatch.
    """
    if not (dt > 0 and duration > 0):
        log_and_raise("Braking requires a positive timestep and duration")
    q = state.position[:, None]
    v = state.velocity[:, None] if state.velocity is not None else torch.zeros_like(q)
    a = state.acceleration[:, None] if state.acceleration is not None else torch.zeros_like(q)
    t = torch.arange(horizon, device=q.device, dtype=q.dtype).view(1, -1, 1)
    x = ((t - start + 1) * (dt / duration)).clamp(0, 1)
    position = q + duration * (
        v * (x - x**3 + 0.5 * x**4)
        + a * duration * (0.5 * x**2 - (2.0 / 3.0) * x**3 + 0.25 * x**4)
    )
    velocity = (v * (1 + 2 * x) + a * duration * x) * (1 - x)**2
    acceleration = (1 - x) * (a * (1 - 3 * x) - 6 * v * x / duration)
    jerk = (12 * x - 6) * v / duration**2 + (6 * x - 4) * a / duration
    return JointState(
        position=position, velocity=velocity, acceleration=acceleration,
        jerk=torch.where(x < 1, jerk, 0.0), joint_names=state.joint_names,
        dt=state.position.new_full((q.shape[0],), dt),
    )
