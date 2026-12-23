#!/usr/bin/env python3
"""c017: the FULL clip015 must read through the sim-stamp loader as an old clip (no stamps, row-pose fallback).

Exit 0 pass, 1 fail, 3 NOT JUDGED when the clip is not on this machine, is empty (0 frames) or unreadable (never a silent pass). Not a test_*.py on purpose: CI has no clip015;
the committed 40-row fixture is judged in scripts/test_sim_stamp.py (check_old_clip_reads).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data import capture_stamp as cs  # noqa: E402
from python.data import sim_stamp  # noqa: E402

CLIP = Path(sys.argv[1] if len(sys.argv) > 1 else "/workspace/rv-preview/v2src/clip015")


def main() -> int:
    p = CLIP / "state.jsonl"
    if not p.is_file():
        print(f"c017 old-clip read: NOT JUDGED ({p} not found)")
        return 3
    try:
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        if not all(isinstance(r, dict) for r in rows):
            raise ValueError("a row is not a JSON object")
    except (ValueError, OSError) as exc:
        print(f"c017 old-clip read: NOT JUDGED ({p} unreadable: {exc})")
        return 3
    n = bad = 0
    for k, r in enumerate(rows):
        for c in r.get("cams", {}):
            n += 1
            if (sim_stamp.cam_sim_t(r, c) is not None or sim_stamp.pose_at_cam(rows, k, c) is not None
                    or cs.pose_bracket(rows, k, c)["how"] != "unstamped"):
                bad += 1
    if n == 0:
        print(f"c017 old-clip read: NOT JUDGED ({len(rows)} rows, 0 frames: nothing was read)")
        return 3
    print(f"c017 old-clip read: {'PASS' if not bad else 'FAIL'} ({len(rows)} rows, {n} frames, {bad} resolved/stamped unexpectedly)")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
