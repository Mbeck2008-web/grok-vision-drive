#!/usr/bin/env python3
"""Offline-suite runner for test_k24_clip_render_timestamps_reject_bool_sim_t."""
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

test_k24_clip_render_timestamps_reject_bool_sim_t = _mod.test_k24_clip_render_timestamps_reject_bool_sim_t


def main() -> int:
    try:
        test_k24_clip_render_timestamps_reject_bool_sim_t()
    except Exception:
        traceback.print_exc()
        print("FAILED: test_k24_clip_render_timestamps_reject_bool_sim_t")
        return 1
    print("PASS: test_k24_clip_render_timestamps_reject_bool_sim_t")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
