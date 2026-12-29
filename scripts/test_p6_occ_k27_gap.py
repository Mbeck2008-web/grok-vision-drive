#!/usr/bin/env python3
"""Offline-suite runner for test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds."""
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

test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds = _mod.test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds


def main() -> int:
    try:
        test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds")
        return 1
    print("PASS: test_k27_occ_tracker_resets_history_after_gap_over_1e6_seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
