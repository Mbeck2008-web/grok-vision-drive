#!/usr/bin/env python3
"""Offline-suite wrapper for tests/test_rl_safety_weighted_loss.py.

Runs the safety-weighted trajectory & DPO loss test suite under pytest with
warnings treated as errors, so scripts/run_offline_suite.py covers it in CI.
"""
# gvd-ci: requires torch
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    import pytest

    target = ROOT / "tests" / "test_rl_safety_weighted_loss.py"
    code = int(pytest.main(["-q", "-W", "error", "-p", "no:cacheprovider", str(target)]))
    if code == 0:
        print("test_rl_safety_weighted_loss: OK")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
