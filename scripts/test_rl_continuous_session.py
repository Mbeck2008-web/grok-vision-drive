"""Offline suite wrapper for tests/test_rl_continuous_session.py."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    test_file = ROOT / "tests" / "test_rl_continuous_session.py"
    return int(pytest.main(["-q", "-W", "error", str(test_file)]))


if __name__ == "__main__":
    raise SystemExit(main())
