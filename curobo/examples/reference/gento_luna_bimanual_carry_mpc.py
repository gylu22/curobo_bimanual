# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gento Luna V3.0 real-time bimanual rigid-carry MPC reference example.

Thin robot-specific wrapper around :mod:`curobo.examples.guides.bimanual_carry_mpc`
for the 22-DoF wheeled dual-arm humanoid Gento Luna V3.0, adding:

- Default left/right TCPs (``Arm_L_Finger_TCP``, ``Arm_R_Finger_TCP``).
- Symmetric elbows-down carry start posture (``custom/config/gento_bimanual_start.yml``).
- Optional XY center-of-mass (CoM) support region (``--com on`` / ``off``).
- Gripper self-collision ignore links when attaching a carried box.

Example usage::

    # Headless 22-DoF + CoM MPC benchmark with a sweeping dynamic obstacle
    python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc --attach-box

    # Interactive Viser viewer with draggable goal & obstacle gizmos
    python -m curobo.examples.reference.gento_luna_bimanual_carry_mpc --attach-box --visualize
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from curobo.examples.guides.bimanual_carry_mpc import _add_feedback_options, run_bimanual_carry_mpc
from curobo.examples.reference.gento_luna_bimanual_carry import (
    DEFAULT_GENTO_START_JOINTS,
    GENTO_GRIPPER_IGNORE_LINKS,
    GENTO_TOOL_FRAMES,
    _load_support_region,
    _repo_root,
)


def main() -> None:
    """Run the Gento Luna V3.0 real-time bimanual carry MPC demo."""
    root = _repo_root()
    parser = argparse.ArgumentParser(description="Gento Luna V3.0 bimanual carry MPC demo.")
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
    parser.add_argument(
        "--zmp-plane-height", type=float, default=None,
        help="Enable full-horizon ZMP checks on this horizontal plane in base_Link (meters).",
    )
    parser.add_argument("--zmp-weight", type=float, default=0.0, help="ZMP optimization weight.")
    parser.add_argument(
        "--zmp-activation-distance", type=float, default=0.05,
        help="Start penalizing ZMP proximity this far inside the support boundary (meters).",
    )
    parser.add_argument("--com", choices=("on", "off"), default="on", help="Enable CoM support region.")
    parser.add_argument(
        "--body-mode", choices=("arms", "whole-body"), default="whole-body",
        help="whole-body enables all 22 DoF + CoM support for full obstacle avoidance; arms locks legs/head.",
    )
    parser.add_argument("--policy", choices=("free", "hold", "upright"), default="hold")
    parser.add_argument("--attach-box", action="store_true", help="Attach a box spanning both TCPs.")
    parser.add_argument(
        "--payload-mass", type=float, default=0.0,
        help="Payload mass in kg (0.0 = geometry-only attachment).",
    )
    parser.add_argument("--dt", type=float, default=0.025, help="MPC optimization_dt in seconds.")
    parser.add_argument("--warm-iters", type=int, default=50, help="Warm-start L-BFGS iterations (multiple of 25).")
    parser.add_argument("--cold-iters", type=int, default=100, help="Cold-start L-BFGS iterations (multiple of 25).")
    parser.add_argument("--steps", type=int, default=120, help="Headless simulation steps.")
    parser.add_argument("--stress", action="store_true", help="Simulate two complete blockages.")
    parser.add_argument("--use-graph-seed", action="store_true", help="Enable closed-chain RRT reseed.")
    parser.add_argument("--visualize", action="store_true", help="Open interactive Viser viewer.")
    parser.add_argument("--port", type=int, default=8080, help="Viser server port.")
    _add_feedback_options(parser)
    args = parser.parse_args()

    if not args.robot_config.exists():
        raise SystemExit(
            f"Gento Luna robot config not found: {args.robot_config}\n"
            "Pass --robot-config /path/to/gento_luna_v3.yml or run the bundled UR10e MPC example:\n"
            "  python -m curobo.examples.guides.bimanual_carry_mpc --attach-box --visualize"
        )

    start_joints = DEFAULT_GENTO_START_JOINTS
    if args.start_state_yaml is not None and args.start_state_yaml.exists():
        start_joints = yaml.safe_load(args.start_state_yaml.read_text(encoding="utf-8"))

    support_bounds = None
    support_margin = 0.0
    if args.com == "on":
        support_bounds, support_margin = _load_support_region(args.com_support_yaml)

    run_bimanual_carry_mpc(
        robot=str(args.robot_config),
        tool_frames=GENTO_TOOL_FRAMES,
        reference_frame=GENTO_TOOL_FRAMES[0],
        start_joints=start_joints,
        lock_non_arm_joints=(args.body_mode == "arms"),
        extra_ignore_links=GENTO_GRIPPER_IGNORE_LINKS,
        support_bounds=support_bounds,
        support_margin=support_margin,
        zmp_plane_height=args.zmp_plane_height,
        zmp_weight=args.zmp_weight,
        zmp_activation_distance=args.zmp_activation_distance,
        policy=args.policy,
        attach_box=args.attach_box,
        payload_mass=args.payload_mass,
        optimization_dt=args.dt,
        solve_timeout_s=None if args.solve_timeout_ms is None else args.solve_timeout_ms / 1000.0,
        warm_iters=args.warm_iters,
        cold_iters=args.cold_iters,
        steps=args.steps,
        stress=args.stress,
        feedback_delay_ticks=args.feedback_delay_ticks,
        feedback_noise_std=args.feedback_noise_std,
        raw_feedback=args.raw_feedback,
        use_graph_seed=args.use_graph_seed,
        initial_obs_pos=(0.82, 0.0, 1.20),
        goal_offset=(0.0, 0.0, -0.08),
        visualize=args.visualize,
        port=args.port,
    )


if __name__ == "__main__":
    main()
