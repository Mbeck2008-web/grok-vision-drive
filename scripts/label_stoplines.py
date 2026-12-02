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

from python.debug.painted_lanes import PaintedLanes, load_lane_ribbons  # noqa: E402
from python.collect.signal_labels import ego_pose, future_track, on_ego_track  # noqa: E402
from python.collect.cam_pose import camera_rows, mark_trainable, untrainable  # noqa: E402
from python.debug.painted_lanes import EGO_WIDTH_M  # noqa: E402
from python.data.data_root import roads_dir  # noqa: E402

# A bar is the ego's stop line when it spans the car's width at x=0 (half the car each side) and the
# car's own later track passes within this of its x=0 crossing (half a 3.5 m lane plus margin; the
# same tolerance as signal_labels.APPROACH_TOL_M).
EGO_LANE_TRACK_TOL_M = 2.0
NO_LANE_RIBBONS = "no_lane_ribbons"


def _track_crossing(
    a: tuple[float, float], b: tuple[float, float], track: list[tuple[float, float]],
    travel: tuple[float, float] | None = None,
) -> tuple[float, float] | None:
    """Where the car's later ``track`` (polyline) first crosses the bar segment a-b, or None. With ``travel``
    (the approach's direction into the junction) only a crossing made driving that way counts: leaving a junction
    over another approach's bar is not stopping at it."""
    ex, ey = b[0] - a[0], b[1] - a[1]
    for (px, py), (qx, qy) in zip(track[:-1], track[1:]):
        dx, dy = qx - px, qy - py
        if travel is not None and dx * travel[0] + dy * travel[1] <= 0.0:
            continue
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((a[0] - px) * ey - (a[1] - py) * ex) / den  # along the track step
        u = ((a[0] - px) * dy - (a[1] - py) * dx) / den  # along the bar
        if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
            return (px + t * dx, py + t * dy)
    return None


def _world_bar_seen(bar: dict[str, Any], p0, fx: float, fy: float, future2) -> tuple[bool | None, tuple[float, float]]:
    """A world-frame approach bar (#297 r5: its own ends, any angle, possibly not across x=0) is the ego's when the
    car's later track drives over it; None when the recording ends before the car could reach it."""
    def w(x: float, y: float) -> tuple[float, float]:
        return (p0[0] + x * fy + y * fx, p0[1] - x * fx + y * fy)
    a, b = w(float(bar["xa"]), float(bar["ya"])), w(float(bar["xb"]), float(bar["yb"]))
    tv = bar.get("travel")
    travel = None if tv is None else (float(tv[0]) * fy + float(tv[1]) * fx, -float(tv[0]) * fx + float(tv[1]) * fy)
    hit = _track_crossing(a, b, future2, travel)
    mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
    if hit is not None:
        return True, hit
    reach = math.hypot(mid[0] - p0[0], mid[1] - p0[1])
    length = sum(math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in zip(future2[:-1], future2[1:]))
    return (None if length < reach else False), mid


def same_deck(bar_z: float, track_z: float, *, deck_dz_m: float) -> bool:
    """3-D ego_lane gate (Breaker I20): the bar's own decal is on the road the car drove there.

    Decks are at least ``deck_dz_m`` apart, so a bar belongs to the track's deck when it is within half of
    that of the track height at the crossing. Measured ego-road bars sit -0.24..+0.56 m from the ref-node
    track on the 4 wcusa clips (logs/p297r5/trace_egolane_track_dz.txt). No module constant: the caller
    passes the deck separation.
    """
    return abs(float(bar_z) - float(track_z)) <= 0.5 * float(deck_dz_m)


def _pose(row: dict[str, Any]) -> tuple[Any, Any] | None:
    # The recorder nests the pose under row["ego"]; the top-level form is the old synthetic one.
    return ego_pose(row)


def label_row(paint: PaintedLanes, row: dict[str, Any]) -> dict[str, Any]:
    """``bars``: stop lines only (``src=stop_line``). ``masks``: no-loss cross paint, in its own list.

    A row with no finite pose (missing, NaN or inf: ``ego_pose`` refuses it) gets no geometry and
    ``skip_reason``; it never reaches ``PaintedLanes`` (whose grid index would raise on NaN).
    """
    pose = _pose(row)
    bars: list[dict[str, Any]] = []
    masks: list[dict[str, Any]] = []
    out = {"t": row.get("t"), "map": row.get("map"), "bars": bars, "masks": masks}
    if pose is None:
        out["skip_reason"] = "no_finite_pose"
        return out
    pos, direction = pose
    out["bars"] = paint.stop_lines_ahead(pos, direction)
    out["masks"] = paint.masked_cross_paint(pos, direction)
    return out


def label_rows(paint: PaintedLanes, state_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every row labelled at its camera's capture pose (python/collect/cam_pose.py), Fix 1a.

    A row without a usable ``cams.main.cap_est`` in the pose's clock (every old clip) gets no bars and
    ``trainable: false`` with the reason; the paired tick pose is never used instead.
    ``paint`` must carry the map's lane ribbons (``PaintedLanes(decals, lanes=load_lane_ribbons(...))``); without them
    every row is untrainable with ``untrainable_reason: no_lane_ribbons`` and no bars (fail closed).
    """
    if not getattr(paint, "_lanes", None):
        # Fail closed (#297 r5): without the map's lane ribbons a stop bar cannot be held to its own approach lane
        # (StopBarMap._clip_to_lane), so no bars are written at all, never the unclipped painted chord.
        return [{"t": s.get("t"), "map": s.get("map"), "trainable": False, "untrainable_reason": NO_LANE_RIBBONS}
                for s in state_rows]
    cams = camera_rows(state_rows)
    pose_rows = [moved for moved, _ in cams]
    out = [label_row(paint, moved) if moved is not None else {} for moved in pose_rows]
    # TODO(#291): gt_geom.DECK_DZ_M (1.5 on Breaker's #291 stack, not on main yet); the one place this value lives.
    out = flag_ego_lane(out, state_rows, pose_rows, deck_dz_m=1.5) if out else out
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


def _xyz(pos: Any) -> tuple[float, float, float | None] | None:
    xy = _xy(pos)
    if xy is None:
        return None
    try:
        z = float(pos[2]) if len(pos) > 2 and pos[2] is not None else None
    except (TypeError, ValueError):
        z = None
    return xy[0], xy[1], z


def _track_z(point: tuple[float, float], track: list[tuple[float, float, float | None]], tol: float) -> float | None:
    """Height of the car's track where it passes nearest ``point`` (within ``tol``); None if unknown."""
    best, z_at = math.inf, None
    pts = track if len(track) > 1 else track * 2
    for (ax, ay, az), (bx, by, bz) in zip(pts[:-1], pts[1:]):
        dx, dy = bx - ax, by - ay
        den = dx * dx + dy * dy
        t = 0.0 if den < 1e-12 else max(0.0, min(1.0, ((point[0] - ax) * dx + (point[1] - ay) * dy) / den))
        d = math.hypot(point[0] - (ax + t * dx), point[1] - (ay + t * dy))
        if d < best:
            best = d
            z_at = None if az is None or bz is None else az + t * (bz - az)
    return z_at if best <= tol else None


def flag_ego_lane(
    out_rows: list[dict[str, Any]],
    state_rows: list[dict[str, Any]],
    pose_rows: list[dict[str, Any] | None] | None = None,
    *,
    deck_dz_m: float | None = None,
) -> list[dict[str, Any]]:
    """Set ``ego_lane`` on every bar: True / False / None, from the car's own later track (hindsight).

    False when the bar does not span the car (a cross-street or opposing-approach bar) or the car's
    track turns away from it; None when the recording ends before the car could reach it.
    ``pose_rows`` (default ``state_rows``) is the pose each label row was computed at (the camera pose).
    ``deck_dz_m``: deck separation for the 3-D gate (``same_deck``); None skips the gate (2-D only).
    """
    half = 0.5 * EGO_WIDTH_M
    track: list[tuple[float, float, float | None] | None] = []
    for state in state_rows:
        pose = _pose(state)
        track.append(_xyz(pose[0]) if pose is not None else None)  # dropped rows keep their slot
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
        # Rows k.. only (never the past), cut at a respawn / teleport / clock jump (TRACK_JUMP_M).
        future2 = future_track([None if p is None else p[:2] for p in track], k)
        future = [p for p in track[k:] if p is not None and math.isfinite(p[0]) and math.isfinite(p[1])][: len(future2)]
        for bar in row.get("bars") or []:
            if bar.get("evidence") not in (None, "ego_cross"):
                seen, point = _world_bar_seen(bar, p0, fx, fy, future2)
                if seen is True and deck_dz_m is not None and bar.get("z") is not None:
                    tz = _track_z(point, future, EGO_LANE_TRACK_TOL_M)
                    if tz is not None and not same_deck(float(bar["z"]), tz, deck_dz_m=deck_dz_m):
                        seen = False
                spans = float(bar["x0"]) <= -half and float(bar["x1"]) >= half and bool(bar.get("crosses_ego"))
                # as for the legacy bars: one that does not span the car at x=0 is not its stop line (y_m is the
                # distance along the heading only for a bar across the car)
                bar["ego_lane"] = False if not spans else seen
                continue
            y = float(bar["y_m"])
            spans = float(bar["x0"]) <= -half and float(bar["x1"]) >= half
            point = (p0[0] + y * fx, p0[1] + y * fy)
            seen = on_ego_track(point, future2, abs(y), EGO_LANE_TRACK_TOL_M)
            if seen is True and deck_dz_m is not None and bar.get("z") is not None:
                tz = _track_z(point, future, EGO_LANE_TRACK_TOL_M)
                if tz is not None and not same_deck(float(bar["z"]), tz, deck_dz_m=deck_dz_m):
                    seen = False  # the track passes over/under it: another deck, not the ego's line
            bar["ego_lane"] = False if not spans or seen is False else seen
    return out_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Label stop lines from painted decals (sidecar only)")
    ap.add_argument("root", help="Recording folder with state.jsonl")
    ap.add_argument("--decals", help="JSON list of synthetic or cached decals")
    ap.add_argument("--roads", help="roads dir holding <map>.json.gz (road_network), used to hold each stop bar to its own "
                    "approach lane; default: the data root's roads dir (python/data/data_root.roads_dir). Required: with no "
                    "lane ribbons for the map the CLI refuses to label (exit 2)")
    ap.add_argument("--map", help="map name; default: the state rows' map (must be one map)")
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
    with state.open(encoding="utf-8") as fh:
        state_rows = [json.loads(line) for line in fh if line.strip()]
    maps = sorted({str(r["map"]) for r in state_rows if isinstance(r, dict) and r.get("map")})
    map_name = args.map or (maps[0] if len(maps) == 1 else None)
    if not map_name:
        print(f"label_stoplines: no single map in {state} (found {maps}); pass --map. Refusing to label (fail closed)", flush=True)
        return 2
    roads = Path(args.roads) if args.roads else roads_dir()
    lanes = load_lane_ribbons(map_name, roads)
    if not lanes:
        print(f"label_stoplines: no lane ribbons for map {map_name!r} ({roads / (map_name + '.json.gz')} missing or has no "
              f"road_network); stop bars cannot be held to their own lane. Refusing to label (fail closed)", flush=True)
        return 2
    paint = PaintedLanes(decals, lanes=lanes)
    rows = label_rows(paint, state_rows)
    with out.open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, sort_keys=True) + "\n")
    reasons: dict[str, int] = {}
    for row in rows:
        key = "trainable" if row.get("trainable") else f"untrainable:{row.get('untrainable_reason')}"
        reasons[key] = reasons.get(key, 0) + 1
    print(f"[GVD] stop-line rows: " + " ".join(f"{k}={v}" for k, v in sorted(reasons.items())), flush=True)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
