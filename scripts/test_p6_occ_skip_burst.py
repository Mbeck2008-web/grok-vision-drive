#!/usr/bin/env python3
"""Offline-suite runner for test_burst_of_sub_ms_frames_retains_anchor_and_occupancy."""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "_p6_occupancy_skeptic_delta_cases", ROOT / "tests" / "test_p6_occupancy_skeptic_delta_cases.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

test_burst_of_sub_ms_frames_retains_anchor_and_occupancy = _mod.test_burst_of_sub_ms_frames_retains_anchor_and_occupancy


def main() -> int:
    try:
        test_burst_of_sub_ms_frames_retains_anchor_and_occupancy()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_burst_of_sub_ms_frames_retains_anchor_and_occupancy")
        return 1
    print("PASS: test_burst_of_sub_ms_frames_retains_anchor_and_occupancy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
