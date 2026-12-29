#!/usr/bin/env python3
"""Offline-suite runner for test_skeptic_motion_6_to_7_2_includes_skipped_displacement."""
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

test_skeptic_motion_6_to_7_2_includes_skipped_displacement = _mod.test_skeptic_motion_6_to_7_2_includes_skipped_displacement


def main() -> int:
    try:
        test_skeptic_motion_6_to_7_2_includes_skipped_displacement()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_skeptic_motion_6_to_7_2_includes_skipped_displacement")
        return 1
    print("PASS: test_skeptic_motion_6_to_7_2_includes_skipped_displacement")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
