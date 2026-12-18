# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tool pose types for FK output and goal specification.

ToolPose: 4D ``[batch, horizon, num_links, 3/4]``, FK output.
GoalToolPose: 5D ``[batch, horizon, num_links, num_goalset, 3/4]``, goal-side only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Union

import torch

from curobo._src.geom.quaternion import quat_multiply
from curobo._src.geom.transform import torch_quaternion_to_matrix
from curobo._src.types.pose import Pose
from curobo._src.util.logging import log_and_raise


@dataclass
class ToolPose(Sequence):
    """4D FK output: ``[batch, horizon, num_links, 3/4]``.

    No goalset dimension; this represents the current state of the robot,
    not a goal target.
    """

    #: Link/frame names, length must equal ``position.shape[2]``.
    tool_frames: List[str]

    #: Position tensor ``[batch, horizon, num_links, 3]``.
    position: torch.Tensor

    #: Quaternion tensor ``[batch, horizon, num_links, 4]`` (wxyz).
    quaternion: torch.Tensor

    @classmethod
    def from_grasps(
        cls,
        grasps: Dict[str, Pose],
        *,
        planning_from_source: Optional[Pose] = None,
        source_from_object: Optional[Pose] = None,
        grasp_from_tcp: Optional[Dict[str, Pose]] = None,
    ) -> ToolPose:
        """Convert named single-grasp poses into planning-frame TCPs [1,1,L,3/4].

        Grasps are in the source frame, or object-local when source_from_object
        is supplied. Omitted transforms are identity. Dictionary order defines L.
        Each transform maps coordinates from its suffix frame into its prefix frame.
        """
        names = list(grasps)
        if not names or any(not isinstance(name, str) or not name.strip() for name in names):
            log_and_raise("Grasps require nonempty tool names")
        if grasp_from_tcp is not None and set(grasp_from_tcp) != set(names):
            log_and_raise("TCP offset names must match grasp names")
        first = grasps[names[0]]
        if not isinstance(first, Pose) or first.position is None:
            log_and_raise("Grasps require Pose inputs")
        device = first.position.device

        def checked(value: Pose) -> Pose:
            if not isinstance(value, Pose):
                log_and_raise("Grasp transforms must be Pose inputs")
            pos, quat = value.position, value.quaternion
            for tensor, size in ((pos, 3), (quat, 4)):
                if (tensor is None or tensor.shape != (1, size) or tensor.device != device
                        or tensor.dtype != torch.float32 or not bool(torch.isfinite(tensor).all())):
                    log_and_raise("Expected finite float32 grasp poses [1,3/4] on one device")
            norm = quat.norm()
            if not bool(torch.isfinite(norm) & (norm > 1e-7)):
                log_and_raise("Invalid grasp quaternion norm")
            return Pose(position=pos.clone(), quaternion=quat / norm)

        def compose(parent: Pose, child: Pose) -> Pose:
            rotation = torch_quaternion_to_matrix(parent.quaternion)
            return Pose(
                position=parent.position + (rotation @ child.position.unsqueeze(-1)).squeeze(-1),
                quaternion=quat_multiply(parent.quaternion, child.quaternion),
            )

        prefix = checked(planning_from_source) if planning_from_source is not None else None
        if source_from_object is not None:
            obj = checked(source_from_object)
            prefix = obj if prefix is None else compose(prefix, obj)
        tools = []
        for name in names:
            tool = checked(grasps[name])
            if prefix is not None:
                tool = compose(prefix, tool)
            if grasp_from_tcp is not None:
                tool = compose(tool, checked(grasp_from_tcp[name]))
            tools.append(tool)
        return cls(
            tool_frames=names,
            position=torch.stack([tool.position for tool in tools], dim=1).unsqueeze(1),
            quaternion=torch.stack([tool.quaternion for tool in tools], dim=1).unsqueeze(1),
        )

    def __post_init__(self):
        if self.position.ndim != 4:
            log_and_raise(
                f"ToolPose position must be 4D [B,H,L,3], got {self.position.shape}"
            )
        if self.quaternion.ndim != 4:
            log_and_raise(
                f"ToolPose quaternion must be 4D [B,H,L,4], got {self.quaternion.shape}"
            )
        if self.position.shape[2] != len(self.tool_frames):
            log_and_raise(
                f"num_links dim ({self.position.shape[2]}) != "
                f"len(tool_frames) ({len(self.tool_frames)})"
            )

    @property
    def batch_size(self) -> int:
        return self.position.shape[0]

    @property
    def horizon(self) -> int:
        return self.position.shape[1]

    @property
    def num_links(self) -> int:
        return self.position.shape[2]

    @property
    def shape(self):
        return self.position.shape

    @property
    def ndim(self):
        return self.position.ndim

    @property
    def device(self):
        return self.position.device

    def get_link_pose(self, link_name: str, make_contiguous: bool = False) -> Pose:
        """Extract a single link as a 2D Pose ``[B*H, 3/4]``."""
        if link_name not in self.tool_frames:
            log_and_raise(f"Link {link_name} not found in {self.tool_frames}")

        li = self.tool_frames.index(link_name)
        pos = self.position[:, :, li, :].reshape(-1, 3)
        quat = self.quaternion[:, :, li, :].reshape(-1, 4)

        if make_contiguous:
            pos = pos.contiguous()
            quat = quat.contiguous()
        return Pose(position=pos, quaternion=quat, name=link_name, normalize_rotation=False)

    def to_dict(self, make_contiguous: bool = True) -> Dict[str, Pose]:
        """Convert to dictionary mapping link names to 2D Poses."""
        return {
            name: self.get_link_pose(name, make_contiguous)
            for name in self.tool_frames
        }

    def copy_(self, other: ToolPose):
        self.tool_frames = other.tool_frames
        self.position.copy_(other.position)
        self.quaternion.copy_(other.quaternion)

    def requires_grad_(self, requires_grad: bool):
        self.position.requires_grad_(requires_grad)
        self.quaternion.requires_grad_(requires_grad)

    def clone(self) -> ToolPose:
        return ToolPose(
            tool_frames=self.tool_frames.copy(),
            position=self.position.clone(),
            quaternion=self.quaternion.clone(),
        )

    def detach(self) -> ToolPose:
        return ToolPose(
            tool_frames=self.tool_frames.copy(),
            position=self.position.detach(),
            quaternion=self.quaternion.detach(),
        )

    def contiguous(self) -> ToolPose:
        return ToolPose(
            tool_frames=self.tool_frames,
            position=self.position.contiguous(),
            quaternion=self.quaternion.contiguous(),
        )

    def __len__(self):
        return len(self.tool_frames)

    def __getitem__(self, idx: Union[int, str, torch.Tensor]) -> Union[Pose, ToolPose]:
        if isinstance(idx, str):
            return self.get_link_pose(idx)
        if isinstance(idx, int):
            return ToolPose(
                tool_frames=self.tool_frames,
                position=self.position[idx].unsqueeze(0),
                quaternion=self.quaternion[idx].unsqueeze(0),
            )
        return ToolPose(
            tool_frames=self.tool_frames,
            position=self.position[idx],
            quaternion=self.quaternion[idx],
        )

    def reorder_links(self, ordered_tool_frames: List[str]) -> ToolPose:
        """Reorder links. Returns a new ToolPose."""
        if not set(ordered_tool_frames).issubset(self.tool_frames):
            log_and_raise(
                f"Ordered link names {ordered_tool_frames} not a subset of {self.tool_frames}"
            )
        if self.tool_frames == ordered_tool_frames:
            return self

        indices = [self.tool_frames.index(name) for name in ordered_tool_frames]
        position = self.position[:, :, indices, :].contiguous()
        quaternion = self.quaternion[:, :, indices, :].contiguous()
        return ToolPose(
            tool_frames=ordered_tool_frames,
            position=position,
            quaternion=quaternion,
        )

    def as_goal(self, ordered_tool_frames: Optional[List[str]] = None) -> GoalToolPose:
        """Convert to GoalToolPose by adding a goalset dimension (num_goalset=1).

        Args:
            ordered_tool_frames: Optionally reorder/select a subset of links.

        Returns:
            GoalToolPose ``[B, H, L, 1, 3/4]``.
        """
        tp = self.reorder_links(ordered_tool_frames) if ordered_tool_frames else self
        return GoalToolPose(
            tool_frames=tp.tool_frames,
            position=tp.position.unsqueeze(3),
            quaternion=tp.quaternion.unsqueeze(3),
        )


@dataclass
class GoalToolPose(Sequence):
    """5D goal specification: ``[batch, horizon, num_links, num_goalset, 3/4]``.

    Used only on the goal/target side. horizon=1 for static goals,
    horizon>1 for per-timestep targets.
    """

    #: Link/frame names, length must equal ``position.shape[2]``.
    tool_frames: List[str]

    #: Position tensor ``[batch, horizon, num_links, num_goalset, 3]``.
    position: torch.Tensor

    #: Quaternion tensor ``[batch, horizon, num_links, num_goalset, 4]`` (wxyz).
    quaternion: torch.Tensor

    def __post_init__(self):
        if self.position.ndim != 5:
            log_and_raise(
                f"GoalToolPose position must be 5D [B,H,L,G,3], got {self.position.shape}"
            )
        if self.quaternion.ndim != 5:
            log_and_raise(
                f"GoalToolPose quaternion must be 5D [B,H,L,G,4], got {self.quaternion.shape}"
            )
        if self.position.shape[2] != len(self.tool_frames):
            log_and_raise(
                f"num_links dim ({self.position.shape[2]}) != "
                f"len(tool_frames) ({len(self.tool_frames)})"
            )

    @property
    def batch_size(self) -> int:
        return self.position.shape[0]

    @property
    def horizon(self) -> int:
        return self.position.shape[1]

    @property
    def num_links(self) -> int:
        return self.position.shape[2]

    @property
    def num_goalset(self) -> int:
        return self.position.shape[3]

    @property
    def shape(self):
        return self.position.shape

    @property
    def ndim(self):
        return self.position.ndim

    @property
    def device(self):
        return self.position.device

    @classmethod
    def from_poses(
        cls,
        pose_dict: Dict[str, Pose],
        ordered_tool_frames: Optional[List[str]] = None,
        num_goalset: int = 1,
    ) -> GoalToolPose:
        """Build from per-link Pose objects.

        Each Pose has position ``[batch, 3]`` or ``[batch * num_goalset, 3]``.

        Returns:
            GoalToolPose ``[batch, 1, num_links, num_goalset, 3/4]`` (horizon=1).
        """
        if not pose_dict:
            log_and_raise("pose_dict cannot be empty")

        frames = list(ordered_tool_frames) if ordered_tool_frames else list(pose_dict.keys())
        missing = set(frames) - set(pose_dict.keys())
        if missing:
            log_and_raise(f"Missing poses for links: {missing}")

        first = pose_dict[frames[0]]
        total_batch = first.position.shape[0]
        batch = total_batch // num_goalset

        positions = torch.stack(
            [pose_dict[l].position.view(batch, num_goalset, 3) for l in frames], dim=1
        )
        quaternions = torch.stack(
            [pose_dict[l].quaternion.view(batch, num_goalset, 4) for l in frames], dim=1
        )
        return cls(
            tool_frames=frames,
            position=positions.unsqueeze(1),
            quaternion=quaternions.unsqueeze(1),
        )

    def get_link_pose(self, link_name: str, make_contiguous: bool = False) -> Pose:
        """Extract a single link as a 2D Pose ``[B*H*G, 3/4]``."""
        if link_name not in self.tool_frames:
            log_and_raise(f"Link {link_name} not found in {self.tool_frames}")

        li = self.tool_frames.index(link_name)
        pos = self.position[:, :, li, :, :].reshape(-1, 3)
        quat = self.quaternion[:, :, li, :, :].reshape(-1, 4)

        if make_contiguous:
            pos = pos.contiguous()
            quat = quat.contiguous()
        return Pose(position=pos, quaternion=quat, name=link_name, normalize_rotation=False)

    def to_dict(self, make_contiguous: bool = True) -> Dict[str, Pose]:
        return {
            name: self.get_link_pose(name, make_contiguous)
            for name in self.tool_frames
        }

    def copy_(self, other: GoalToolPose):
        self.tool_frames = other.tool_frames
        self.position.copy_(other.position)
        self.quaternion.copy_(other.quaternion)

    def requires_grad_(self, requires_grad: bool):
        self.position.requires_grad_(requires_grad)
        self.quaternion.requires_grad_(requires_grad)

    def clone(self) -> GoalToolPose:
        return GoalToolPose(
            tool_frames=self.tool_frames.copy(),
            position=self.position.clone(),
            quaternion=self.quaternion.clone(),
        )

    def detach(self) -> GoalToolPose:
        return GoalToolPose(
            tool_frames=self.tool_frames.copy(),
            position=self.position.detach(),
            quaternion=self.quaternion.detach(),
        )

    def __len__(self):
        return len(self.tool_frames)

    def __getitem__(self, idx: Union[int, str, torch.Tensor]) -> Union[Pose, GoalToolPose]:
        if isinstance(idx, str):
            return self.get_link_pose(idx)
        if isinstance(idx, int):
            return GoalToolPose(
                tool_frames=self.tool_frames,
                position=self.position[idx].unsqueeze(0),
                quaternion=self.quaternion[idx].unsqueeze(0),
            )
        return GoalToolPose(
            tool_frames=self.tool_frames,
            position=self.position[idx],
            quaternion=self.quaternion[idx],
        )

    def reorder_links(self, ordered_tool_frames: List[str]) -> GoalToolPose:
        if not set(ordered_tool_frames).issubset(self.tool_frames):
            log_and_raise(
                f"Ordered link names {ordered_tool_frames} not a subset of {self.tool_frames}"
            )
        if self.tool_frames == ordered_tool_frames:
            return self

        indices = [self.tool_frames.index(name) for name in ordered_tool_frames]
        position = self.position[:, :, indices, :, :].contiguous()
        quaternion = self.quaternion[:, :, indices, :, :].contiguous()
        return GoalToolPose(
            tool_frames=ordered_tool_frames,
            position=position,
            quaternion=quaternion,
        )
