#!/usr/bin/env python3
"""Offline-suite runner for test_dense_jitter_0_5ms_frame_7_is_not_confident."""
from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "_p6_occupancy_jitter_confidence_cases", ROOT / "tests" / "test_p6_occupancy_jitter_confidence_cases.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

test_dense_jitter_0_5ms_frame_7_is_not_confident = _mod.test_dense_jitter_0_5ms_frame_7_is_not_confident


def main() -> int:
    try:
        test_dense_jitter_0_5ms_frame_7_is_not_confident()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_dense_jitter_0_5ms_frame_7_is_not_confident")
        return 1
    print("PASS: test_dense_jitter_0_5ms_frame_7_is_not_confident")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
