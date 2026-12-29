#!/usr/bin/env python3
"""Offline-suite runner for test_lost_motion_after_uncertain_jitter_frame_clears_memory."""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "_p6_occupancy_max_forward_dt_cases", ROOT / "tests" / "test_p6_occupancy_forward_confidence_cases.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

test_lost_motion_after_uncertain_jitter_frame_clears_memory = _mod.test_lost_motion_after_uncertain_jitter_frame_clears_memory


def main() -> int:
    try:
        test_lost_motion_after_uncertain_jitter_frame_clears_memory()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_lost_motion_after_uncertain_jitter_frame_clears_memory")
        return 1
    print("PASS: test_lost_motion_after_uncertain_jitter_frame_clears_memory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
