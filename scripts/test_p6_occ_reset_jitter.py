#!/usr/bin/env python3
"""Offline-suite runner for test_alternating_jitter_200_frames_keeps_memory_and_true_speed."""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "_p6_occupancy_reset_threshold_cases", ROOT / "tests" / "test_p6_occupancy_reset_threshold_cases.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

test_alternating_jitter_200_frames_keeps_memory_and_true_speed = _mod.test_alternating_jitter_200_frames_keeps_memory_and_true_speed


def main() -> int:
    try:
        test_alternating_jitter_200_frames_keeps_memory_and_true_speed()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_alternating_jitter_200_frames_keeps_memory_and_true_speed")
        return 1
    print("PASS: test_alternating_jitter_200_frames_keeps_memory_and_true_speed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
