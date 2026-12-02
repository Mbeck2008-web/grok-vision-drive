#!/usr/bin/env python3
"""Audit S2 on real data: the recorder nests the pose under ``ego`` (state.jsonl rows of clip000 / clip015); the labeler must
read it. Input = the RAW recorder rows (pos/dir only under ``ego``, no top-level pos/dir). Expected = the same rows with
pos/dir/map copied to the top level (Breaker's patched_state form, which a head that reads only the top level labels fine):
every one of the 475 rows (269 + 206) must label identically, and the labeler must emit bars on the raw rows at all.
A head that reads only top-level pos/dir writes 0 bars on the raw rows and fails here."""
from __future__ import annotations

import copy
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from python.debug.painted_lanes import PaintedLanes  # noqa: E402
import label_stoplines as ls  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "michael_frames_r5" / "s2_raw_state.json.gz"


def _patched(rows):
    out = []
    for r in rows:
        q = copy.deepcopy(r)
        q["pos"], q["dir"] = r["ego"]["pos"], r["ego"]["dir"]
        q["map"] = r.get("map") or "west_coast_usa"
        out.append(q)
    return out


def check_raw_recorder_rows_label_like_patched_rows() -> None:
    fx = json.loads(gzip.open(FIX, "rt").read())
    paint = PaintedLanes(fx["decals"])
    total = same = with_bars_raw = with_bars_patched = 0
    for name, rows in fx["clips"].items():
        assert all("pos" not in r and "dir" not in r for r in rows), "raw rows must keep the pose only under ego"
        # label_row (the pose reader, ``_pose``), not label_rows: on this branch label_rows labels only rows with a cam clock
        # (cap_est; these clips have none: every row is untrainable no_cap_est), which would hide the S2 pose read.
        got = [ls.label_row(paint, r) for r in rows]
        want = [ls.label_row(paint, r) for r in _patched(rows)]
        assert len(got) == len(want) == len(rows), (name, len(got), len(want), len(rows))
        for i, (a, b) in enumerate(zip(got, want)):
            total += 1
            with_bars_raw += bool(a.get("bars"))
            with_bars_patched += bool(b.get("bars"))
            same += json.dumps(a.get("bars"), sort_keys=True) == json.dumps(b.get("bars"), sort_keys=True) and \
                json.dumps(a.get("masks"), sort_keys=True) == json.dumps(b.get("masks"), sort_keys=True)
    assert total == 475, total
    assert with_bars_patched >= 100, ("the patched rows must carry bars", with_bars_patched)
    assert same == total, f"raw rows match the patched rows on {same}/{total} (rows with bars: raw {with_bars_raw}, patched {with_bars_patched})"
    print(f"  S2: raw recorder rows label identically to patched rows on {same}/{total}; rows with bars raw {with_bars_raw} = patched {with_bars_patched}")


def main() -> int:
    check_raw_recorder_rows_label_like_patched_rows()
    print("test_s2_raw_state_r5: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
