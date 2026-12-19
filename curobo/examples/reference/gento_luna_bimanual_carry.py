# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gento Luna V3.0 bimanual rigid carry reference example.

Thin robot-specific wrapper around :mod:`curobo.examples.guides.bimanual_carry`
for the 22-DoF wheeled dual-arm humanoid Gento Luna V3.0, adding:

- Default left/right TCPs (``Arm_L_Finger_TCP``, ``Arm_R_Finger_TCP``).
- Optional XY center-of-mass (CoM) support region (``--com on`` / ``off``).
- Gripper self-collision ignore links when attaching a carried box.
- ``free`` and ``detour`` (obstacle-avoidance) scenario presets.

Note:
    Gento Luna URDF/mesh assets are not bundled in the upstream cuRobo package.
    Pass ``--robot-config`` pointing to your local ``gento_luna_v3.yml`` (defaults
    to ``custom/config/gento_luna_v3.yml`` when running from a checkout containing it).

Example usage::

    python -m curobo.examples.reference.gento_luna_bimanual_carry --visualize
    python -m curobo.examples.reference.gento_luna_bimanual_carry --scenario detour --visualize
    python -m curobo.examples.reference.gento_luna_bimanual_carry --policy upright --yaw-deg 10
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import yaml

from curobo.examples.guides.bimanual_carry import (
    run_bimanual_carry,
    visualize_bimanual_carry,
)

GENTO_TOOL_FRAMES = ("Arm_L_Finger_TCP", "Arm_R_Finger_TCP")
GENTO_GRIPPER_IGNORE_LINKS = (
    "Arm_L8_Link",
    "Arm_L9_Link",
    "Arm_L10_Link",
    "Arm_L11_Link",
    "Arm_R8_Link",
    "Arm_R9_Link",
    "Arm_R10_Link",
    "Arm_R11_Link",
)
DEFAULT_GENTO_SUPPORT_BOUNDS = (-0.2307, 0.2307, -0.2174, 0.2174)
DEFAULT_GENTO_SUPPORT_MARGIN = 0.09
DEFAULT_GENTO_START_JOINTS: dict[str, float] = {
    "Gento Luna_Leg_J1_Joint": 0.0,
    "Gento Luna_Leg_J2_Joint": 0.0,
    "Gento Luna_Leg_J3_Joint": 0.0,
    "Gento Luna_Leg_J4_Joint": 0.0,
    "Gento Luna_Leg_J5_Joint": 0.0,
    "Gento Luna_Leg_J6_Joint": 0.0,
    "Joint1_L": -1.05016,
    "Joint2_L": -0.5744,
    "Joint3_L": 1.32117,
    "Joint4_L": -1.92728,
    "Joint5_L": 0.15887,
    "Joint6_L": -0.52272,
    "Joint7_L": 0.10116,
    "Joint1_R": -1.05557,
    "Joint2_R": -0.30161,
    "Joint3_R": 0.78416,
    "Joint4_R": -1.98741,
    "Joint5_R": -0.36417,
    "Joint6_R": -0.30661,
    "Joint7_R": -0.42394,
    "Head_J1_joint": 0.0,
    "Head_J2_Joint": 0.0,
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_support_region(
    path: Optional[Path],
) -> tuple[tuple[float, float, float, float], float]:
    if path is not None and path.exists():
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        bounds = tuple(float(v) for v in data["support_bounds"])
        margin = float(data.get("margin", 0.0))
        return bounds, margin  # type: ignore[return-value]
    return DEFAULT_GENTO_SUPPORT_BOUNDS, DEFAULT_GENTO_SUPPORT_MARGIN


def main() -> None:
    """Run the Gento Luna V3.0 bimanual carry reference demo."""
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Gento Luna V3.0 bimanual carry reference demo.")
    parser.add_argument(
        "--robot-config",
        type=Path,
        default=root / "custom/config/gento/luna_750/gento_luna_v3_750.yml",
        help="Path to Gento Luna cuRobo robot YAML.",
    )
    parser.add_argument(
        "--start-state-yaml",
        type=Path,
        default=root / "custom/config/gento/luna_750/gento_bimanual_start.yml",
        help="Optional YAML mapping joint names to start positions (radians).",
    )
    parser.add_argument(
        "--com-support-yaml",
        type=Path,
        default=root / "custom/config/gento/gento_com_support.yml",
        help="Optional YAML defining support_bounds and margin (meters).",
    )
    parser.add_argument("--com", choices=("on", "off"), default="on", help="Enable CoM support region.")
    parser.add_argument("--scenario", choices=("free", "detour"), default="free")
    parser.add_argument("--policy", choices=("free", "hold", "upright"), default="hold")
    parser.add_argument("--offset", nargs=3, type=float, default=None, help="Goal XYZ offset (m).")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Rotation about planning Z (deg).")
    parser.add_argument("--attach-box", action="store_true", help="Attach a box spanning both TCPs.")
    parser.add_argument(
        "--payload-mass", type=float, default=0.0,
        help="Payload mass in kg (0.0 = geometry-only attachment).",
    )
    parser.add_argument("--enable-dynamics", action="store_true", help="Enable single-arm inverse dynamics.")
    parser.add_argument("--visualize", action="store_true", help="Open interactive Viser viewer.")
    parser.add_argument("--port", type=int, default=8080, help="Viser server port.")
    parser.add_argument("--playback-speed", type=float, default=0.5, help="Initial Viser playback speed.")
    args = parser.parse_args()

    if not args.robot_config.exists():
        raise SystemExit(
            f"Gento Luna robot config not found: {args.robot_config}\n"
            "Pass --robot-config /path/to/gento_luna_v3.yml or run the bundled UR10e example:\n"
            "  python -m curobo.examples.guides.bimanual_carry --visualize"
        )

    start_joints = DEFAULT_GENTO_START_JOINTS
    if args.start_state_yaml is not None and args.start_state_yaml.exists():
        start_joints = yaml.safe_load(args.start_state_yaml.read_text(encoding="utf-8"))

    support_bounds = None
    support_margin = 0.0
    if args.com == "on":
        support_bounds, support_margin = _load_support_region(args.com_support_yaml)

    attach_box = args.attach_box or (args.scenario == "detour")
    payload_mass = args.payload_mass if args.attach_box else (0.5 if args.scenario == "detour" and args.payload_mass == 0.0 else args.payload_mass)
    offset = tuple(args.offset) if args.offset is not None else (
        (0.0, 0.0, -0.26) if args.scenario == "detour" else (0.0, 0.0, 0.08)
    )
    obstacle = ((0.55, 0.0, 1.12), (0.04, 0.08, 0.04)) if args.scenario == "detour" else None

    data = run_bimanual_carry(
        robot=str(args.robot_config),
        tool_frames=GENTO_TOOL_FRAMES,
        reference_frame=GENTO_TOOL_FRAMES[0],
        start_joints=start_joints,
        policy=args.policy,
        offset=offset,  # type: ignore[arg-type]
        yaw_deg=args.yaw_deg,
        attach_box=attach_box,
        payload_mass=payload_mass,
        extra_ignore_links=GENTO_GRIPPER_IGNORE_LINKS,
        obstacle_cuboid=obstacle,
        support_bounds=support_bounds,
        support_margin=support_margin,
        enable_dynamics=args.enable_dynamics,
    )
    if data is not None and args.visualize:
        visualize_bimanual_carry(data, port=args.port, playback_speed=args.playback_speed)


if __name__ == "__main__":
    main()
