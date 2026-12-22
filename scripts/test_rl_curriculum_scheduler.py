"""Offline suite wrapper for tests/test_rl_curriculum_scheduler.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    test_file = ROOT / "tests" / "test_rl_curriculum_scheduler.py"
    return int(pytest.main(["-q", "-W", "error", str(test_file)]))


if __name__ == "__main__":
    raise SystemExit(main())
