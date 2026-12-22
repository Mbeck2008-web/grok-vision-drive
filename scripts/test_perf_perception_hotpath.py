#!/usr/bin/env python3
"""Offline suite wrapper for tests/test_perf_perception_hotpath.py (works without pytest, no PYTHONPATH)."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_FILE = ROOT / "tests" / "test_perf_perception_hotpath.py"


def main() -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    try:
        import pytest  # noqa: F401
    except ImportError:
        pytest = None
    if pytest is not None and "--stdlib" not in sys.argv[1:]:
        return int(pytest.main(["-q", "-W", "error", str(TEST_FILE)]))
    ns = runpy.run_path(str(TEST_FILE), run_name="perf_perception_hotpath_tests")
    return int(ns["_run_all"]())


if __name__ == "__main__":
    raise SystemExit(main())
