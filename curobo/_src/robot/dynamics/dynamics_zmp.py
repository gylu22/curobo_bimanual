# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Support-plane ZMP from the full fixed-base inverse dynamics tree."""

from __future__ import annotations

from typing import Any

import torch

from curobo._src.curobolib.backends import dynamics as dynamics_cu
from curobo._src.robot.dynamics.dynamics import _build_chain_schedule
from curobo._src.robot.dynamics.dynamics_cfg import DynamicsCfg
from curobo._src.robot.types.joint_types import JointType
from curobo._src.robot.types.kinematics_params import KinematicsParams
from curobo._src.state.state_joint import JointState
from curobo._src.util.logging import log_and_raise


def zmp_components(wrench: torch.Tensor, height: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the ZMP numerator and normal force without dividing by contact force."""
    mx, my, _, fx, fy, fz = wrench.unbind(-1)
    xy = torch.stack((height * fx - my, mx + height * fy), dim=-1)
    return xy, fz


def zmp_from_wrench(wrench: torch.Tensor, height: float) -> torch.Tensor:
    """Cancel roll and pitch moment at z=height for [..., torque(3), force(3)]."""
    xy, fz = zmp_components(wrench, height)
    supported = torch.isfinite(wrench).all(-1) & (fz > 0)
    return xy / torch.where(supported, fz, torch.nan).unsqueeze(-1)


class ZmpDynamics:
    """Compute root reaction using the original links, including fixed base masses."""

    def __init__(self, model: KinematicsParams, height: float, capacity: int) -> None:
        """Reserve capacity samples for checks, or use zero for variable rollout batches."""
        self.model = model
        self.height = height
        parents = model.link_map.tolist()
        roots = [i for i, parent in enumerate(parents) if parent < 0 or parent == i]
        if roots != [0] or model.joint_map_type[0].item() != JointType.FIXED.value:
            log_and_raise("ZMP requires a single fixed root")
        transforms = model.fixed_transforms
        if not torch.allclose(transforms[0], torch.eye(3, 4, device=transforms.device)):
            log_and_raise("ZMP requires an identity root transform in the planning frame")
        if model.link_masses_com is None or model.link_inertias is None:
            log_and_raise("ZMP requires link masses, centers of mass and inertias")
        if model.link_inertias.shape != (model.num_links, 8) or transforms.dtype != torch.float32:
            log_and_raise("ZMP requires float32 dynamics with eight inertia entries per link")
        self.gravity = DynamicsCfg(model, model.device_cfg).get_gravity_spatial()
        self.chain, self.starts, self.links, self.levels, width = _build_chain_schedule(
            parents, transforms.device
        )
        # Each parallel worker handles one branch during the backward sweep.
        self.workers = 32 if width <= 32 else 1
        stride = 32 if self.workers > 1 else 20
        self.cache = transforms.new_empty((capacity, model.num_links * stride))
        self.tau = transforms.new_empty((capacity, model.num_dof))

    def compute(self, state: JointState) -> torch.Tensor:
        """Return [batch, horizon, 2] ZMP in base XY."""
        return zmp_from_wrench(self.wrench(state), self.height)

    def wrench(self, state: JointState) -> torch.Tensor:
        """Return [batch, horizon, 6] base moment and force with a first-order VJP."""
        model = self.model
        if state.position.ndim != 3 or state.position.shape[-1] != model.num_dof:
            log_and_raise("ZMP requires [batch, horizon, dof] joint samples")
        batch, horizon, dof = state.position.shape
        n = batch * horizon
        if not n or (self.cache.shape[0] and n > self.cache.shape[0]):
            log_and_raise("ZMP sample count exceeds MPC capacity or is empty")
        for field in (state.position, state.velocity, state.acceleration):
            if (
                field is None or field.shape != state.position.shape
                or field.device != self.cache.device or field.dtype != torch.float32
            ):
                log_and_raise("ZMP requires matching float32 position, velocity and acceleration")
        q, qd, qdd = (
            field.reshape(n, dof).contiguous()
            for field in (state.position, state.velocity, state.acceleration)
        )
        needs_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (q, qd, qdd))
        if self.cache.shape[0] and not needs_grad:
            self._forward(q, qd, qdd, self.cache[:n], self.tau[:n])
            value = self.cache[:n, 12:18].clone()
        else:
            value = _RootWrench.apply(q, qd, qdd, self)
        return value.view(batch, horizon, 6)

    def _parameters(self, n: int) -> dict[str, Any]:
        model = self.model
        return dict(
            fixed_transforms=model.fixed_transforms, link_masses_com=model.link_masses_com,
            link_inertias=model.link_inertias, joint_map_type=model.joint_map_type,
            joint_map=model.joint_map, link_map=model.link_map, chain_map=self.chain,
            joint_offset_map=model.joint_offset_map, gravity=self.gravity,
            level_starts=self.starts, level_links=self.links, batch_size=n,
            num_links=model.num_links, num_dof=model.num_dof, n_levels=self.levels,
            threads_per_batch=self.workers,
        )

    def _forward(
        self, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor,
        cache: torch.Tensor, tau: torch.Tensor,
    ) -> None:
        dynamics_cu.launch_rnea_forward(
            tau=tau, q=q, qd=qd, qdd=qdd, forward_cache=cache,
            save_for_backward=True, **self._parameters(q.shape[0]),
        )


class _RootWrench(torch.autograd.Function):
    """Keep the RNEA cache local to each autograd invocation, including line searches."""

    @staticmethod
    def forward(
        ctx: Any, q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, dynamics: ZmpDynamics
    ) -> torch.Tensor:
        cache = q.new_empty((q.shape[0], dynamics.cache.shape[1]))
        dynamics._forward(q, qd, qdd, cache, torch.empty_like(q))
        ctx.dynamics = dynamics
        ctx.save_for_backward(q, qd, cache)
        # dynamics_constants.h CACHE_F_OFFSET for link zero.
        return cache[:, 12:18]

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None]:
        q, qd, cache = ctx.saved_tensors
        dq, dv, da = torch.empty_like(q), torch.empty_like(q), torch.empty_like(q)
        dynamics_cu.launch_rnea_backward(
            grad_q=dq, grad_qd=dv, grad_qdd=da, grad_tau=gradient.contiguous(),
            q=q, qd=qd, forward_cache=cache, root_wrench=True,
            **ctx.dynamics._parameters(q.shape[0]),
        )
        return dq, dv, da, None
