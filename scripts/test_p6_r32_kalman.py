#!/usr/bin/env python3
"""R3.2 constants, pinned before the sweep. Tests for the Kalman update follow.

A_MAX: 12 m/s^2, specified by the R3.2 design.
MEAS_NOISE_HALF_WIDTH_M: 0.5 m. Source: the frozen oracle scenarios
  (scripts/test_p6_r31_truth_oracle.py) add rng.uniform(-0.5, 0.5) to each
  skipped-tick measurement.
R: variance of that uniform noise, 0.5^2 / 3 m^2.
DT_FLOOR: 0.0. The design uses no dt floor; dt <= 0 means no prediction and no
  velocity change.
MAX_DT: 1.0 s, the existing MAX_VEL_DT extrapolation cap.
AAB_TOL: tight tolerance for A,A,B versus A,B velocity.
"""

A_MAX = 12.0
MEAS_NOISE_HALF_WIDTH_M = 0.5
R = MEAS_NOISE_HALF_WIDTH_M ** 2 / 3.0
DT_FLOOR = 0.0
MAX_DT = 1.0
AAB_TOL = 1e-6
