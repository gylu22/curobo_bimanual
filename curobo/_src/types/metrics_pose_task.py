# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Physical pose-task summaries for selected executable trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch

from curobo._src.util.logging import log_and_raise


@dataclass
class PoseTaskMetrics:
    """Raw physical errors, independent of optimization weights and deadbands.

    Error tensors have shape ``[batch, seeds, tools]``, in ``tool_frames`` order.
    Disabled relative/path slots are zero. Unsupported path rotation metrics are
    NaN and identified by ``path_rotation_modes``; invalid valid-sample data is inf.
    These summaries do not replace the result's success mask.
    """

    #: Tool ordering for every per-tool tensor.
    tool_frames: list[str]
    #: Tools with enabled relative criteria; excludes the reference slot.
    relative_tool_frames: list[str]
    #: Per-tool rotation interpretation: disabled, hold, upright, or unsupported.
    path_rotation_modes: list[str]
    #: Valid sample counts, including both boundaries, shaped [batch,seeds].
    valid_steps: torch.Tensor
    #: Moving reference tool, or None when no relative task is active.
    reference_tool_frame: str | None = None
    #: Maximum full relative translation error, meters; None without a relative task.
    max_relative_position_error: torch.Tensor | None = None
    #: Maximum full relative rotation angle, radians; None without a relative task.
    max_relative_rotation_error: torch.Tensor | None = None
    #: Full endpoint translation error, meters; None without a single-goalset target.
    terminal_position_error: torch.Tensor | None = None
    #: Full endpoint rotation angle, radians; None without a single-goalset target.
    terminal_rotation_error: torch.Tensor | None = None
    #: Maximum full attitude angle or directed-axis tilt, radians, according to mode.
    max_path_rotation_error: torch.Tensor | None = None

    #: True when translation reports the maximum forward/reverse physical error.
    relative_symmetric: bool = False

    _TENSOR_FIELDS: ClassVar[tuple[str, ...]] = (
        "valid_steps", "max_relative_position_error", "max_relative_rotation_error",
        "terminal_position_error", "terminal_rotation_error", "max_path_rotation_error",
    )

    def _metadata(self) -> dict:
        """Copy frame and policy metadata independently of solver configurations."""
        return dict(
            tool_frames=self.tool_frames.copy(),
            relative_tool_frames=self.relative_tool_frames.copy(),
            path_rotation_modes=self.path_rotation_modes.copy(),
            reference_tool_frame=self.reference_tool_frame,
            relative_symmetric=self.relative_symmetric,
        )

    def clone(self) -> PoseTaskMetrics:
        """Own independent tensor storage and metadata."""
        return PoseTaskMetrics(
            **self._metadata(),
            **{
                name: value.clone() if value is not None else None
                for name in self._TENSOR_FIELDS
                for value in (getattr(self, name),)
            },
        )

    def select_seeds(self, indices: torch.Tensor) -> PoseTaskMetrics:
        """Gather original seed indices [batch,returned_seeds], preserving ordering."""
        if (
            indices.ndim != 2 or indices.shape[0] != self.valid_steps.shape[0]
            or indices.dtype not in (torch.int32, torch.int64)
        ):
            log_and_raise("Pose task seed indices must be integer [batch,returned_seeds]")
        selected = {}
        for name in self._TENSOR_FIELDS:
            value = getattr(self, name)
            if value is None:
                selected[name] = None
            else:
                index = indices.to(device=value.device, dtype=torch.long)
                if value.ndim == 3:
                    index = index[..., None].expand(-1, -1, value.shape[-1])
                selected[name] = value.gather(1, index)
        return PoseTaskMetrics(**self._metadata(), **selected)

    def _check_compatible(self, other: PoseTaskMetrics) -> None:
        """Reject mismatched task semantics before copying any tensor values."""
        if self._metadata() != other._metadata():
            log_and_raise("Cannot merge pose task metrics with different frames or policies")
        for name in self._TENSOR_FIELDS:
            destination, source = getattr(self, name), getattr(other, name)
            if (destination is None) != (source is None):
                log_and_raise(f"Cannot merge pose task metrics with different {name} availability")
            if destination is not None and destination.shape != source.shape:
                log_and_raise(f"Cannot merge pose task metrics with different {name} shapes")

    def copy_at_batch_indices(self, other: PoseTaskMetrics, mask: torch.Tensor) -> None:
        """Copy corresponding problem rows during first-success batch selection."""
        self._check_compatible(other)
        for name in self._TENSOR_FIELDS:
            destination, source = getattr(self, name), getattr(other, name)
            if destination is not None:
                destination[mask] = source[mask]

    def copy_at_seed_indices(
        self, other: PoseTaskMetrics, batch_indices: torch.Tensor, seed_indices: torch.Tensor
    ) -> None:
        """Copy corresponding successful seed lanes without replacing other lanes."""
        self._check_compatible(other)
        for name in self._TENSOR_FIELDS:
            destination, source = getattr(self, name), getattr(other, name)
            if destination is not None:
                destination[batch_indices, seed_indices] = source[batch_indices, seed_indices]
