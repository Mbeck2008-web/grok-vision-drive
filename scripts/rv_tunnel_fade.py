#!/usr/bin/env python3
"""Tunnel-fade check (Redesigner, gvd/rv-tunnel-fade): does a ceiling between the chase camera and the ego fade, not stay solid or vanish?

PRE-REGISTRATION STUB. The constants below are fixed (scratch/tunnelfade/preregistration.md) before any render. Do not tune them.
"""
from __future__ import annotations

CONE_HALF_ANGLE_DEG = 3.5
GUARD_FACTOR = 2.0                       # outside the cone = angle > GUARD_FACTOR * CONE_HALF_ANGLE_DEG from every target axis
TARGETS = ((0.0, 0.0, 0.8), (0.0, 25.0, 1.0), (0.0, 50.0, 1.0), (0.0, 100.0, 1.0))  # ego body, road ahead
MIN_CONTRAST = 32                        # max-channel |N - X| for a pixel to belong to a class (ceiling / wall / sky)
ALPHA_MAX = 0.10                         # (a) effective ceiling alpha inside the cone
A_PASS_RATE = 0.90                       # (a) per target
A_MIN_PIXELS = 150                       # (a) per target, else UNTESTABLE = fail
WALL_TOL = 8                             # (b) max-channel |F - N|
WALL_PASS_RATE = 0.99
WALL_MIN_PIXELS = 500
SKY_TOL = 12                             # (c) max-channel |F - N|
SKY_PASS_RATE = 0.95
SKY_MIN_PIXELS = 200
D_ALPHA_MIN = 0.9                        # (d) informational: ceiling outside the guard band stays this opaque
TUNNEL_Y = (-40.0, 60.0)
TUNNEL_HALF_W_M = 4.5
CEILING_Z_M = 5.0
EGO_TICKS_Y = (-30.0, -20.0, -10.0, 0.0)
TICK_DT_S = 1.0
FRONT_CAM = dict(pos_m=(0.0, 1.2, 1.24), yaw_deg=0.0, pitch_deg=-8.0, fov_v=88.7, res=(320, 180))
CHASE_PRESET = "far"
CHASE_WH = (960, 540)


def main() -> int:
    raise NotImplementedError("pre-registration commit: the generator and the checks follow in the next commits")


if __name__ == "__main__":
    raise SystemExit(main())
