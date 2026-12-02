#!/usr/bin/env python3
"""Write the ``lane_lines.jsonl`` sidecar (schema v2, classed lane-line features) from painted decals.

Train/eval only; the planner and visualizer must not import this file. Pairing of solid double yellow
lines always runs (there is no switch to turn it off). Decals are required: with no ``--decals`` /
``--zip``, an unreadable source, or a source with no lane-line paint the CLI writes nothing and exits 2,
so a missing input can never come out as two single lines. Never overwrites an existing file or gt.jsonl.

    python scripts/label_lane_lines.py RECORDING --decals west_coast_usa_decals.json
    python scripts/label_lane_lines.py RECORDING --zip LEVELS/west_coast_usa.zip
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.debug.lane_lines import LaneLineMap, label_row, validate_lane_lines_row  # noqa: E402
from python.debug.painted_lanes import decals_from_level_zip, is_paint  # noqa: E402


def _read_decals(path: Path) -> list:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a JSON list of decals")
    return data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Label classed lane lines from painted decals (sidecar only)")
    ap.add_argument("root", help="Recording folder with state.jsonl")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--decals", help="JSON (or .json.gz) list of DecalRoads: material, nodes, persistentId")
    src.add_argument("--zip", help="BeamNG level zip")
    ap.add_argument("--out", default="lane_lines.jsonl")
    a = ap.parse_args(argv)
    root = Path(a.root)
    out = root / a.out
    if out.name == "gt.jsonl" or out.exists():
        print(f"refusing to overwrite {out}", flush=True)
        return 2
    state = root / "state.jsonl"
    if not state.is_file():
        print(f"missing {state}", flush=True)
        return 2
    if not a.decals and not a.zip:
        print("label_lane_lines: --decals or --zip is required (no decals = no lane lines, never a fallback)", flush=True)
        return 2
    try:
        decals = _read_decals(Path(a.decals)) if a.decals else decals_from_level_zip(a.zip)
    except (OSError, ValueError) as exc:
        print(f"label_lane_lines: cannot read decals: {exc}", flush=True)
        return 2
    paint = [d for d in decals if isinstance(d, dict) and is_paint(d.get("material"))]
    if not paint:
        print("label_lane_lines: the decal source has no lane-line paint; refusing to write empty labels", flush=True)
        return 2
    lmap = LaneLineMap(paint)
    rows = []
    with state.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(validate_lane_lines_row(label_row(lmap, json.loads(line))))
    with out.open("x", encoding="utf-8") as dest:
        for r in rows:
            dest.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"wrote {out} ({len(rows)} rows)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
