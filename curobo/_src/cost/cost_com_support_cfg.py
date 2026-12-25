# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration for the 2D center-of-mass (CoM) support-region cost."""

from __future__ import annotations

# Standard Library
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple, Type

# Third Party
import torch

# CuRobo
from curobo._src.cost.cost_base_cfg import BaseCostCfg
from curobo._src.cost.cost_com_support import ComSupportCost
from curobo._src.state.state_joint import JointState
from curobo._src.util.logging import log_and_raise

if TYPE_CHECKING:
    from curobo._src.transition.robot_state_transition import RobotStateTransition


def compute_box_halfspaces(
    bounds: Sequence[float],
    margin: float = 0.0,
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Convert a 2D axis-aligned box into outward unit half-spaces and center.

    Args:
        bounds: Axis-aligned bounds ``[x_min, x_max, y_min, y_max]`` in meters.
        margin: Nonnegative inward safety margin in meters.

    Returns:
        Tuple of ``(normals, offsets, center)`` where ``normals`` has shape ``[4, 2]``,
        ``offsets`` has length 4, and ``center`` is ``[cx, cy]``.
    """
    if len(bounds) != 4:
        log_and_raise(f"support_bounds must have 4 elements [x_min, x_max, y_min, y_max], got {len(bounds)}")
    x_min, x_max, y_min, y_max = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (x_min, x_max, y_min, y_max, margin)):
        log_and_raise("support_bounds and margin must contain only finite values")
    if margin < 0.0:
        log_and_raise(f"margin must be nonnegative, got {margin}")
    if x_min + margin >= x_max - margin:
        log_and_raise(
            f"support_bounds x-range [{x_min}, {x_max}] is empty after applying margin={margin}"
        )
    if y_min + margin >= y_max - margin:
        log_and_raise(
            f"support_bounds y-range [{y_min}, {y_max}] is empty after applying margin={margin}"
        )

    normals = [
        [-1.0, 0.0],
        [1.0, 0.0],
        [0.0, -1.0],
        [0.0, 1.0],
    ]
    offsets = [
        -x_min - margin,
        x_max - margin,
        -y_min - margin,
        y_max - margin,
    ]
    center = [0.5 * (x_min + x_max), 0.5 * (y_min + y_max)]
    return normals, offsets, center


def _cross_2d(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Return 2D cross product ``(a - o) x (b - o)``."""
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def compute_polygon_halfspaces(
    vertices: Sequence[Sequence[float]],
    margin: float = 0.0,
) -> Tuple[List[List[float]], List[float], List[float]]:
    """Compute CCW convex hull outward unit half-spaces and centroid from 2D points.

    Args:
        vertices: Sequence of 2D vertices ``[[x0, y0], [x1, y1], ...]`` (at least 3).
        margin: Nonnegative inward safety margin in meters.

    Returns:
        Tuple of ``(normals, offsets, centroid)`` representing ``n_k . p <= offset_k``.
    """
    if not math.isfinite(margin) or margin < 0.0:
        log_and_raise(f"margin must be finite and nonnegative, got {margin}")
    if len(vertices) < 3:
        log_and_raise(f"support_polygon requires at least 3 vertices, got {len(vertices)}")

    pts: List[Tuple[float, float]] = []
    for pt in vertices:
        if len(pt) != 2:
            log_and_raise(f"Each support_polygon vertex must have length 2, got {len(pt)}")
        x, y = float(pt[0]), float(pt[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            log_and_raise("support_polygon vertices must be finite")
        pts.append((x, y))

    unique_pts = sorted(set(pts))
    if len(unique_pts) < 3:
        log_and_raise("support_polygon must have at least 3 distinct vertices")

    # Andrew's monotone chain convex hull (CCW order)
    lower: List[Tuple[float, float]] = []
    for p in unique_pts:
        while len(lower) >= 2 and _cross_2d(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)

    upper: List[Tuple[float, float]] = []
    for p in reversed(unique_pts):
        while len(upper) >= 2 and _cross_2d(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        log_and_raise("support_polygon vertices are collinear and do not enclose positive area")

    # Polygon area and area-weighted centroid
    twice_area = 0.0
    cx = 0.0
    cy = 0.0
    n_hull = len(hull)
    for i in range(n_hull):
        x0, y0 = hull[i]
        x1, y1 = hull[(i + 1) % n_hull]
        cross = x0 * y1 - x1 * y0
        twice_area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross

    if abs(twice_area) < 1e-10:
        log_and_raise("support_polygon has near-zero area")

    centroid = [cx / (3.0 * twice_area), cy / (3.0 * twice_area)]

    normals: List[List[float]] = []
    offsets: List[float] = []
    for i in range(n_hull):
        x0, y0 = hull[i]
        x1, y1 = hull[(i + 1) % n_hull]
        ex, ey = x1 - x0, y1 - y0
        length = math.hypot(ex, ey)
        if length < 1e-12:
            continue
        nx, ny = ey / length, -ex / length
        offset = nx * x0 + ny * y0 - margin
        normals.append([nx, ny])
        offsets.append(offset)

    if len(normals) < 3:
        log_and_raise("support_polygon has fewer than 3 valid edges")

    # Verify centroid stays strictly inside after applying inward margin
    max_centroid_dist = max(
        n[0] * centroid[0] + n[1] * centroid[1] - off for n, off in zip(normals, offsets)
    )
    if max_centroid_dist >= 0.0:
        log_and_raise(
            f"support_polygon becomes empty after applying margin={margin} "
            f"(centroid violation={max_centroid_dist:.4f} m)"
        )

    return normals, offsets, centroid


@dataclass
class ComSupportCostCfg(BaseCostCfg):
    """Configuration for constraining 2D robot CoM inside a convex support region."""

    #: Cost class instantiated from this configuration.
    class_type: Type[ComSupportCost] = ComSupportCost

    #: Axis-aligned 2D support rectangle ``[x_min, x_max, y_min, y_max]`` in meters.
    support_bounds: Optional[List[float]] = None

    #: Arbitrary 2D convex support polygon vertices ``[[x0, y0], [x1, y1], ...]`` in meters.
    support_polygon: Optional[List[List[float]]] = None

    #: Robot link names whose default-pose spheres define the 2D support convex hull.
    support_link_names: Optional[List[str]] = None

    #: Nonnegative inward safety margin (meters) shrunk along each support edge normal.
    margin: float = 0.0

    #: Optional preferred 2D CoM center ``[cx, cy]`` in meters; defaults to region centroid.
    center: Optional[List[float]] = None

    #: Soft centering weight pulling CoM toward :attr:`center` (``center_weight * ||p - c||^2``).
    #: Keep at ``0.0`` when this cost is used in ``constraint_cfg`` so inside-region states
    #: evaluate to strictly ``0.0``.
    center_weight: float = 0.0

    #: Optional fixed-base ZMP edge penalty for trajectory optimization.
    zmp_weight: float = 0.0
    #: Height of the horizontal support plane in base coordinates, in meters.
    zmp_plane_height: Optional[float] = None
    #: Distance inside the margin-adjusted boundary at which the penalty starts.
    zmp_activation_distance: float = 0.0

    #: Optional tool frame name in which the support region is defined. When ``None``, the
    #: support region is expressed in the robot's planning base frame (``base_link``).
    support_frame: Optional[str] = None

    #: When True, apply the CoM support cost only at the final trajectory timestep.
    only_terminal_cost: bool = False

    #: Precomputed outward unit edge normals ``[num_edges, 2]`` (resolved at init).
    edge_normals: Optional[torch.Tensor] = None

    #: Precomputed edge offsets ``[num_edges]`` after inward margin (resolved at init).
    edge_offsets: Optional[torch.Tensor] = None

    #: Resolved 2D preferred CoM center ``[2]`` (resolved at init).
    resolved_center: Optional[torch.Tensor] = None

    #: Resolved index of :attr:`support_frame` inside ``robot_model.tool_frames`` (or ``-1``).
    support_frame_idx: int = -1

    def __post_init__(self) -> None:
        """Validate configuration fields and precompute half-spaces when statically defined."""
        super().__post_init__()
        if self.device_cfg.dtype != torch.float32:
            log_and_raise(
                "ComSupportCostCfg supports only torch.float32, "
                f"got {self.device_cfg.dtype}"
            )
        if self.weight.shape != (1,):
            log_and_raise(
                f"ComSupportCostCfg weight must have shape (1,), got {tuple(self.weight.shape)}"
            )
        if not bool(torch.isfinite(self.weight).all()) or float(self.weight.item()) < 0.0:
            log_and_raise("ComSupportCostCfg weight must be finite and nonnegative")
        if not math.isfinite(self.center_weight) or self.center_weight < 0.0:
            log_and_raise(
                f"ComSupportCostCfg center_weight must be finite and nonnegative, got {self.center_weight}"
            )
        if not math.isfinite(self.zmp_weight) or self.zmp_weight < 0:
            log_and_raise("zmp_weight must be finite and nonnegative")
        if self.zmp_weight and (
            self.zmp_plane_height is None or not math.isfinite(self.zmp_plane_height)
            or not math.isfinite(self.zmp_activation_distance) or self.zmp_activation_distance < 0
            or self.support_frame is not None or self.convert_to_binary or self.only_terminal_cost
        ):
            log_and_raise("ZMP cost requires a horizontal base-frame plane and continuous path cost")
        if self.convert_to_binary and self.center_weight > 0.0:
            log_and_raise(
                "ComSupportCostCfg cannot combine convert_to_binary=True with center_weight > 0"
            )
        if self.center is not None:
            if len(self.center) != 2 or not all(math.isfinite(float(v)) for v in self.center):
                log_and_raise("ComSupportCostCfg center must be a 2-element finite list [cx, cy]")

        specified_sources = sum(
            src is not None
            for src in (self.support_bounds, self.support_polygon, self.support_link_names)
        )
        if specified_sources != 1:
            log_and_raise(
                "ComSupportCostCfg requires exactly one of support_bounds, "
                f"support_polygon, or support_link_names; got {specified_sources}"
            )

        if self.support_bounds is not None:
            normals, offsets, centroid = compute_box_halfspaces(
                self.support_bounds, margin=self.margin
            )
            self._store_halfspaces(normals, offsets, centroid)
        elif self.support_polygon is not None:
            normals, offsets, centroid = compute_polygon_halfspaces(
                self.support_polygon, margin=self.margin
            )
            self._store_halfspaces(normals, offsets, centroid)
        elif self.support_link_names is not None:
            if len(self.support_link_names) == 0:
                log_and_raise("support_link_names must contain at least one link name")

    def _store_halfspaces(
        self,
        normals: List[List[float]],
        offsets: List[float],
        centroid: List[float],
    ) -> None:
        """Store validated half-spaces and center on the configured device."""
        self.edge_normals = self.device_cfg.to_device(normals)
        self.edge_offsets = self.device_cfg.to_device(offsets)
        target_center = self.center if self.center is not None else centroid
        self.resolved_center = self.device_cfg.to_device(target_center)

    def initialize_from_transition_model(self, transition_model: RobotStateTransition) -> None:
        """Resolve support frame index and link-derived support polygon from the robot model."""
        robot_model = transition_model.robot_model

        if self.support_frame is not None:
            if self.support_frame not in robot_model.tool_frames:
                log_and_raise(
                    f"ComSupportCostCfg support_frame '{self.support_frame}' must be in "
                    f"robot tool_frames {robot_model.tool_frames}"
                )
            self.support_frame_idx = robot_model.tool_frames.index(self.support_frame)
        else:
            self.support_frame_idx = -1

        if self.support_link_names is not None:
            self._resolve_polygon_from_links(robot_model)

    def _resolve_polygon_from_links(self, robot_model) -> None:
        """Derive a static 2D convex support polygon from default-pose link collision spheres."""
        ktc = robot_model.kinematics_config
        link_name_to_idx = ktc.link_name_to_idx_map
        missing = [name for name in self.support_link_names if name not in link_name_to_idx]
        if missing:
            log_and_raise(
                f"ComSupportCostCfg support_link_names not found in robot model: {missing}"
            )

        target_link_ids = {link_name_to_idx[name] for name in self.support_link_names}
        sphere_link_map = ktc.link_sphere_idx_map.detach().cpu().tolist()
        selected_sphere_indices = [
            idx for idx, link_id in enumerate(sphere_link_map) if link_id in target_link_ids
        ]
        if not selected_sphere_indices:
            log_and_raise(
                "ComSupportCostCfg support_link_names have no collision spheres: "
                f"{self.support_link_names}"
            )

        with torch.no_grad():
            q_default = robot_model.default_joint_state.position.reshape(1, -1)
            kin_state = robot_model.compute_kinematics(
                JointState.from_position(q_default, joint_names=robot_model.joint_names)
            )
            spheres = kin_state.robot_spheres.reshape(-1, 4)[selected_sphere_indices]
            valid_mask = spheres[:, 3] > 0.0
            spheres = spheres[valid_mask]
            if spheres.shape[0] == 0:
                log_and_raise(
                    "ComSupportCostCfg support_link_names have no active (positive-radius) spheres"
                )

            points_3d = spheres[:, :3]
            radii = spheres[:, 3]

            # Express sphere centers in support_frame when requested
            if self.support_frame_idx >= 0:
                frame_pos = kin_state.tool_poses.position[0, 0, self.support_frame_idx, :]
                frame_quat = kin_state.tool_poses.quaternion[0, 0, self.support_frame_idx, :]
                rel = points_3d - frame_pos.unsqueeze(0)
                q_w = frame_quat[0]
                q_xyz = -frame_quat[1:4].unsqueeze(0)
                t = 2.0 * torch.cross(q_xyz.expand_as(rel), rel, dim=-1)
                points_3d = rel + q_w * t + torch.cross(q_xyz.expand_as(rel), t, dim=-1)

            # Sample 8 perimeter points per sphere in XY so small/few spheres form a proper polygon
            pts_cpu = points_3d[:, :2].detach().cpu().tolist()
            rad_cpu = radii.detach().cpu().tolist()
            footprint_pts: List[List[float]] = []
            angles = [k * (math.pi / 4.0) for k in range(8)]
            for (px, py), r in zip(pts_cpu, rad_cpu):
                footprint_pts.append([px, py])
                for a in angles:
                    footprint_pts.append([px + r * math.cos(a), py + r * math.sin(a)])

        normals, offsets, centroid = compute_polygon_halfspaces(footprint_pts, margin=self.margin)
        self._store_halfspaces(normals, offsets, centroid)
