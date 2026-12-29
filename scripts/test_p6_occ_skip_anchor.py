#!/usr/bin/env python3
"""Offline-suite runner for test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor."""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "_p6_occupancy_skip_anchor_cases", ROOT / "tests" / "test_p6_occupancy_skip_anchor_cases.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor = _mod.test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor


def main() -> int:
    try:
        test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor")
        return 1
    print("PASS: test_clip000_duplicate_preserves_occupancy_and_measures_from_anchor")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
