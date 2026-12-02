#!/usr/bin/env python3
"""Write a stop-line sidecar from painted decals. Never overwrites gt.jsonl.

Train/eval only. The planner and visualizer must not import this file.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.debug.painted_lanes import PaintedLanes  # noqa: E402


def _pose(row: dict[str, Any]) -> tuple[Any, Any] | None:
    pos, direction = row.get("pos"), row.get("dir") or row.get("direction")
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        return None
    if not isinstance(direction, (list, tuple)) or len(direction) < 2:
        return None
    return pos, direction


def label_row(paint: PaintedLanes, row: dict[str, Any], past: Any = None) -> dict[str, Any]:
    """Bars at one state row. ``main`` builds the paint exact (no deck-gate budget). A paint
    built with a budget (``deck_work_max``) that hit it marks the row ``incomplete``: its bars
    may be missing ones, so "no bar" there is not a label. ``past``: the earlier rows' positions (time order),
    the deck gate's past-slope ground when no paint / road is at the car's height; corridor bars it cannot decide
    are written as ``bars_unknown`` (withheld from ``bars``, never decided as another deck's; the trainer join,
    ``intersection_labels.stop_line_target``, masks a row whose withheld bar is nearer than its nearest kept bar)."""
    pose = _pose(row)
    bars: list[dict[str, Any]] = []
    capped = False
    if pose is not None:
        pos, direction = pose
        bars = paint.stop_lines_ahead(pos, direction, past=past)
        capped = bool(getattr(paint, "last_deck_capped", False))
        unknown = list(getattr(paint, "last_unknown_bars", []) or [])
        bars += paint.masked_cross_paint(pos, direction)
        capped = capped or bool(getattr(paint, "last_deck_capped", False))
    out: dict[str, Any] = {"t": row.get("t"), "map": row.get("map"), "bars": bars}
    if pose is not None and unknown:
        out["bars_unknown"] = unknown
    if capped:
        out["incomplete"] = "deck_gate_capped"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Label stop lines from painted decals (sidecar only)")
    ap.add_argument("root", help="Recording folder with state.jsonl")
    ap.add_argument("--decals", help="JSON list of synthetic or cached decals")
    ap.add_argument("--roads", help="road dump / tests/fixtures/roads/<map>.json.gz: deck-gate road carriers (#297 Fix 3)")
    ap.add_argument("--out", default="stoplines.jsonl")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out = root / args.out
    if out.name == "gt.jsonl":
        print(f"refusing to overwrite {out}", flush=True)
        return 2
    if out.exists():
        print(f"refusing to overwrite {out}", flush=True)
        return 2
    state = root / "state.jsonl"
    if not state.is_file():
        print(f"missing {state}", flush=True)
        return 2
    if not args.decals:
        print("label_stoplines: --decals is required (level-zip path is a later hook)", flush=True)
        return 2
    decals = json.loads(Path(args.decals).read_text(encoding="utf-8"))
    roads = None
    if args.roads:
        opener = gzip.open if str(args.roads).endswith(".gz") else open
        with opener(args.roads, "rt", encoding="utf-8") as fh:
            roads = json.load(fh)
    paint = PaintedLanes(decals, roads=roads)  # exact deck gate: offline, no tick to protect (#291)
    history: list[Any] = []  # earlier rows' positions: the past-slope ground (gt_geom.ego_ground_at)
    with state.open(encoding="utf-8") as fh, out.open("w", encoding="utf-8") as dest:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            dest.write(json.dumps(label_row(paint, row, past=history[-40:] or None), sort_keys=True) + "\n")
            pose = _pose(row)
            if pose is not None and len(pose[0]) >= 3:
                history.append([float(v) for v in pose[0][:3]])
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
