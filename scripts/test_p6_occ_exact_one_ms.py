#!/usr/bin/env python3
"""Offline-suite runner for test_exact_one_millisecond_is_accepted_by_all_occupancy_components."""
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

test_exact_one_millisecond_is_accepted_by_all_occupancy_components = _mod.test_exact_one_millisecond_is_accepted_by_all_occupancy_components


def main() -> int:
    try:
        test_exact_one_millisecond_is_accepted_by_all_occupancy_components()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_exact_one_millisecond_is_accepted_by_all_occupancy_components")
        return 1
    print("PASS: test_exact_one_millisecond_is_accepted_by_all_occupancy_components")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
