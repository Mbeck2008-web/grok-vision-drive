"""Offline-suite wrapper for tests/test_clip_curator.py."""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_clip_curator import main

if __name__ == "__main__":
    raise SystemExit(main())
