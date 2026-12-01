#!/usr/bin/env python3
"""Write a stop-line sidecar from painted decals. Never overwrites gt.jsonl.

Train/eval only. The planner and visualizer must not import this file.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.debug.painted_lanes import PaintedLanes  # noqa: E402
from python.collect.signal_labels import ego_pose, on_ego_track  # noqa: E402
from python.collect.cam_pose import camera_rows, mark_trainable, untrainable  # noqa: E402
from python.debug.painted_lanes import EGO_WIDTH_M  # noqa: E402

# A bar is the ego's stop line when it spans the car's width at x=0 (half the car each side) and the
# car's own later track passes within this of its x=0 crossing (half a 3.5 m lane plus margin; the
# same tolerance as signal_labels.APPROACH_TOL_M).
EGO_LANE_TRACK_TOL_M = 2.0


def _pose(row: dict[str, Any]) -> tuple[Any, Any] | None:
    # The recorder nests the pose under row["ego"]; the top-level form is the old synthetic one.
    return ego_pose(row)


def label_row(paint: PaintedLanes, row: dict[str, Any]) -> dict[str, Any]:
    """``bars``: stop lines only (``src=stop_line``). ``masks``: no-loss cross paint, in its own list."""
    pose = _pose(row)
    bars: list[dict[str, Any]] = []
    masks: list[dict[str, Any]] = []
    if pose is not None:
        pos, direction = pose
        bars = paint.stop_lines_ahead(pos, direction)
        masks = paint.masked_cross_paint(pos, direction)
    return {"t": row.get("t"), "map": row.get("map"), "bars": bars, "masks": masks}


def label_rows(paint: PaintedLanes, state_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every row labelled at its camera's capture pose (python/collect/cam_pose.py), Fix 1a.

    A row without a usable ``cams.main.cap_est`` in the pose's clock (every old clip) gets no bars and
    ``trainable: false`` with the reason; the paired tick pose is never used instead.
    """
    cams = camera_rows(state_rows)
    pose_rows = [moved for moved, _ in cams]
    out = [label_row(paint, moved) if moved is not None else {} for moved in pose_rows]
    out = flag_ego_lane(out, state_rows, pose_rows) if out else out
    final = []
    for row, state, (moved, status) in zip(out, state_rows, cams):
        if moved is None:
            stub = untrainable(state.get("t"), status)
            stub["map"] = state.get("map")
            final.append(stub)
        else:
            final.append(mark_trainable(row, status))
    return final


def _xy(pos: Any) -> tuple[float, float] | None:
    try:
        return float(pos[0]), float(pos[1])
    except (TypeError, ValueError, IndexError):
        return None


def flag_ego_lane(
    out_rows: list[dict[str, Any]],
    state_rows: list[dict[str, Any]],
    pose_rows: list[dict[str, Any] | None] | None = None,
) -> list[dict[str, Any]]:
    """Set ``ego_lane`` on every bar: True / False / None, from the car's own later track (hindsight).

    False when the bar does not span the car (a cross-street or opposing-approach bar) or the car's
    track turns away from it; None when the recording ends before the car could reach it.
    ``pose_rows`` (default ``state_rows``) is the pose each label row was computed at (the camera pose).
    """
    half = 0.5 * EGO_WIDTH_M
    track: list[tuple[float, float] | None] = []
    for state in state_rows:
        pose = _pose(state)
        track.append(_xy(pose[0]) if pose is not None else None)
    for k, row in enumerate(out_rows):
        rows_at = state_rows if pose_rows is None else pose_rows
        pose = _pose(rows_at[k]) if k < len(rows_at) and rows_at[k] is not None else None
        if pose is None:
            continue
        p0 = _xy(pose[0])
        d = _xy(pose[1])
        norm = math.hypot(*d) if d is not None else 0.0
        if p0 is None or norm < 1e-6:
            continue
        fx, fy = d[0] / norm, d[1] / norm
        future = [p for p in track[k:] if p is not None]
        for bar in row.get("bars") or []:
            y = float(bar["y_m"])
            spans = float(bar["x0"]) <= -half and float(bar["x1"]) >= half
            seen = on_ego_track((p0[0] + y * fx, p0[1] + y * fy), future, abs(y), EGO_LANE_TRACK_TOL_M)
            bar["ego_lane"] = False if not spans or seen is False else seen
    return out_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Label stop lines from painted decals (sidecar only)")
    ap.add_argument("root", help="Recording folder with state.jsonl")
    ap.add_argument("--decals", help="JSON list of synthetic or cached decals")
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
    paint = PaintedLanes(decals)
    with state.open(encoding="utf-8") as fh:
        state_rows = [json.loads(line) for line in fh if line.strip()]
    rows = label_rows(paint, state_rows)
    with out.open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
