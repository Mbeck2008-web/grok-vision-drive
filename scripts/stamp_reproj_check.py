#!/usr/bin/env python3
"""Landmark reprojection per clip over the capture bracket, plus a time-offset fit.

For FRESH stamped recordings (``cams.<cid>.cap_lo/cap_hi``). Pre-stamp clips
have no bracket and print "unprovable" instead of a number.

Landmarks file (JSON list), one observed pixel per entry on one frame:

* ``stop_bar`` / ``crosswalk_edge`` (ground paint):
  ``{"type": "stop_bar", "i": 120, "cam": "main", "u": 611.0, "v": 402.5,
     "world_seg": [[x0, y0, z0], [x1, y1, z1]]}``
  ``u, v`` is any pixel on the painted edge (near edge of the bar / outer
  edge of the crosswalk). ``world_seg`` is that edge in the map: DecalRoad
  paint from the level zip (``painted_lanes.decals_from_level_zip``; a stop
  bar is near-perpendicular paint, ``PaintedLanes.stop_lines_ahead``). The
  pixel is cast to the ego ground plane and its distance to the segment is the
  error. Across-road paint makes that distance the along-track (clock) error.
* ``signal_lamp`` (3D point, e.g. the lamp head):
  ``{"type": "signal_lamp", "i": 88, "cam": "main", "u": 700.2, "v": 210.0,
     "world": [x, y, z], "ground_z": z_road}``
  The point is projected into the image; error = pixel distance x depth / focal
  (metres at the landmark). ``signals.jsonl`` ``pos`` is the controller's stop
  position, not the lamp head: it names which stop bar belongs to the junction
  and is used as a ``stop_bar`` there; a lamp-head point needs a measured map
  position.

Per observation the error is computed with the ego pose at the bracket's low,
middle and high ends (``capture_stamp.pose_bracket``); the grade uses the
WORST of the three (``p95_worst_m``). ``--fit`` also scans a time offset s
relative to the row's ego read (pose at ego_mid + s) and reports the s with the
lowest median error and whether it falls inside the brackets.

Frame conventions (self-consistent in tests; confirm on the first fresh clip):
``cams.<cid>.pos_m`` is the ``lanes.project_pose_pixel`` ego frame (x right,
y forward, z height above ground); the ego frame sits at ``ego.pos``
(``--origin-offset-m`` shifts it along the heading); world is z-up
right-handed, so ego-right is (dir_y, -dir_x).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data.capture_stamp import (  # noqa: E402
    QC_FILE,
    _q,
    ego_pose_at,
    ego_window,
    label_grade,
    pose_bracket,
    stamp_latency_ms,
)

GROUND_TYPES = ("stop_bar", "crosswalk_edge")
POINT_TYPES = ("signal_lamp",)


def _cam_pose(cid: str, meta: dict[str, Any]):
    from python.perception.lanes import CameraPose

    pos = meta.get("pos_m")
    shape = meta.get("shape") or []
    res = meta.get("resolution") or ([shape[1], shape[0]] if len(shape) >= 2 else None)
    if not pos or len(pos) < 3 or not res or meta.get("fov_v") is None:
        return None
    return CameraPose(cid, float(pos[0]), float(pos[1]), float(pos[2]), float(meta.get("yaw_deg") or 0.0),
                      float(meta.get("pitch_deg") or 0.0), float(meta["fov_v"]), int(res[0]), int(res[1]))


def _basis(pose: dict[str, Any], offset_m: float) -> tuple[float, float, float, float, float, float]:
    fx, fy = pose["dir"][0], pose["dir"][1]
    n = math.hypot(fx, fy) or 1.0
    fx, fy = fx / n, fy / n
    return pose["pos"][0] + offset_m * fx, pose["pos"][1] + offset_m * fy, fx, fy, fy, -fx


def _ego_to_world(pose: dict[str, Any], ex: float, ey: float, offset_m: float) -> tuple[float, float]:
    ox, oy, fx, fy, rx, ry = _basis(pose, offset_m)
    return ox + ey * fx + ex * rx, oy + ey * fy + ex * ry


def _world_to_ego(pose: dict[str, Any], wx: float, wy: float, offset_m: float) -> tuple[float, float]:
    ox, oy, fx, fy, rx, ry = _basis(pose, offset_m)
    dx, dy = wx - ox, wy - oy
    return dx * rx + dy * ry, dx * fx + dy * fy


def pixel_of(cam: Any, ex: float, ey: float, ez: float) -> tuple[float, float, float] | None:
    """Ego point (x right, y forward, z above ground) -> (u, v, depth). Same basis as lanes.pose_pixel_of_ground."""
    from python.sensors.cameras import yaw_pitch_to_dir_up

    w, h = float(cam.width), float(cam.height)
    fov_v = math.radians(float(cam.fov_v_deg))
    fov_h = 2.0 * math.atan(math.tan(fov_v * 0.5) * (w / h))
    (fx, fy, fz), (ux, uy, uz) = yaw_pitch_to_dir_up(cam.yaw_deg, cam.pitch_deg)
    right = (fy * uz - fz * uy, fz * ux - fx * uz, fx * uy - fy * ux)
    d = (ex - cam.x, ey - cam.y, ez - cam.z)
    depth = d[0] * fx + d[1] * fy + d[2] * fz
    if depth <= 1e-3:
        return None
    rx = (d[0] * right[0] + d[1] * right[1] + d[2] * right[2]) / depth
    ry = -(d[0] * ux + d[1] * uy + d[2] * uz) / depth
    return (rx / math.tan(fov_h * 0.5) * (w * 0.5) + (w - 1.0) * 0.5,
            ry / math.tan(fov_v * 0.5) * (h * 0.5) + (h - 1.0) * 0.5, depth)


def _seg_dist(px: float, py: float, a: list[float], b: list[float]) -> float:
    ax, ay, bx, by = float(a[0]), float(a[1]), float(b[0]), float(b[1])
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def obs_error(mark: dict[str, Any], cam: Any, pose: dict[str, Any], offset_m: float) -> float | None:
    """Metres of disagreement between the observed pixel and the map landmark under ``pose``."""
    kind = str(mark.get("type") or "stop_bar")
    if kind in GROUND_TYPES:
        from python.perception.lanes import project_pose_pixel

        g = project_pose_pixel(cam, float(mark["u"]), float(mark["v"]))
        if g is None:
            return None
        wx, wy = _ego_to_world(pose, g["x"], g["y"], offset_m)
        a, b = mark["world_seg"]
        return _seg_dist(wx, wy, a, b)
    if kind in POINT_TYPES:
        wx, wy, wz = (float(v) for v in mark["world"][:3])
        ex, ey = _world_to_ego(pose, wx, wy, offset_m)
        got = pixel_of(cam, ex, ey, wz - float(mark.get("ground_z", 0.0)))
        if got is None:
            return None
        u, v, depth = got
        f_px = (cam.height * 0.5) / math.tan(math.radians(cam.fov_v_deg) * 0.5)
        return math.hypot(u - float(mark["u"]), v - float(mark["v"])) * depth / f_px
    raise ValueError(f"unknown landmark type {kind!r}")


def _stats(v: list[float]) -> dict[str, Any]:
    if not v:
        return {"n": 0, "p50_m": None, "p95_m": None, "max_m": None}
    return {"n": len(v), "p50_m": round(_q(v, 0.5), 4), "p95_m": round(_q(v, 0.95), 4), "max_m": round(max(v), 4)}


def _prepared(rows: list[dict[str, Any]], marks: list[dict[str, Any]]):
    by_i = {int(r.get("i", k)): k for k, r in enumerate(rows)}
    for m in marks:
        k = by_i.get(int(m["i"]))
        meta = None if k is None else (rows[k].get("cams") or {}).get(str(m["cam"]))
        cam = None if not isinstance(meta, dict) else _cam_pose(str(m["cam"]), meta)
        yield m, k, cam


def reproj(rows: list[dict[str, Any]], marks: list[dict[str, Any]], offset_m: float = 0.0) -> dict[str, Any]:
    worst: list[float] = []
    mid: list[float] = []
    row_pose: list[float] = []
    by_type: dict[str, list[float]] = {}
    skipped = {"no_row_or_cam": 0, "unstamped": 0, "not_visible": 0}
    for m, k, cam in _prepared(rows, marks):
        if k is None or cam is None:
            skipped["no_row_or_cam"] += 1
            continue
        own = {"pos": rows[k]["ego"]["pos"], "dir": rows[k]["ego"]["dir"]}
        e_row = obs_error(m, cam, own, offset_m)
        pb = pose_bracket(rows, k, str(m["cam"]))
        if pb is None or pb["how"] != "stamped":
            skipped["unstamped"] += 1  # never scored as stamped
            continue
        errs = [obs_error(m, cam, p, offset_m) for p in pb["poses"]]
        if e_row is None or any(e is None for e in errs):
            skipped["not_visible"] += 1
            continue
        row_pose.append(e_row)
        mid.append(errs[1])  # type: ignore[arg-type]
        worst.append(max(errs))  # type: ignore[type-var]
        by_type.setdefault(str(m.get("type") or "stop_bar"), []).append(max(errs))  # type: ignore[type-var]
    w = _stats(worst)
    return {"n": w["n"], "p95_worst_m": w["p95_m"], "worst": w, "bracket_mid": _stats(mid), "row_pose": _stats(row_pose),
            "by_type_worst": {t: _stats(v) for t, v in sorted(by_type.items())}, "skipped": skipped,
            "origin_offset_m": offset_m}


def fit_offset(rows: list[dict[str, Any]], marks: list[dict[str, Any]], offset_m: float = 0.0,
               lo_s: float = -0.5, hi_s: float = 0.2, step_s: float = 0.002) -> dict[str, Any]:
    """Offset s (pose at the row's ego-read middle + s) with the lowest median error, and whether it sits in the brackets."""
    prepared = [(m, k, cam) for m, k, cam in _prepared(rows, marks) if k is not None and cam is not None]
    best: tuple[float, float, int] | None = None
    n_steps = int(round((hi_s - lo_s) / step_s))
    for j in range(n_steps + 1):
        s = lo_s + j * step_s
        errs = []
        for m, k, cam in prepared:
            win = ego_window(rows[k])
            pose = None if win is None else ego_pose_at(rows, k, 0.5 * sum(win) + s)
            e = None if pose is None else obs_error(m, cam, pose, offset_m)
            if e is not None:
                errs.append(e)
        if len(errs) < max(1, len(prepared) // 2):
            continue
        med = _q(errs, 0.5)
        if best is None or med < best[1]:
            best = (s, med, len(errs))
    if best is None:
        return {"offset_s": None, "note": "too few observations with ego reads around them"}
    inside = 0
    total = 0
    for m, k, cam in prepared:
        pb = pose_bracket(rows, k, str(m["cam"]))
        win = ego_window(rows[k])
        if pb is None or pb["how"] != "stamped" or win is None:
            continue
        total += 1
        inside += int(pb["lo"] <= 0.5 * sum(win) + best[0] <= pb["hi"])
    return {"offset_s": round(best[0], 4), "median_err_m": round(best[1], 4), "n": best[2], "step_s": step_s,
            "inside_bracket": inside, "of": total}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--landmarks", type=Path, help="JSON list of observed landmarks (see module doc)")
    ap.add_argument("--origin-offset-m", type=float, default=0.0)
    ap.add_argument("--fit", action="store_true", help="also fit a time offset against the ego reads")
    ap.add_argument("--write", action="store_true", help=f"write <clip>/{QC_FILE}")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in (args.clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    has_bracket = any("cap_hi" in (meta or {}) for r in rows for meta in (r.get("cams") or {}).values())
    out: dict[str, Any] = {"clip": str(args.clip), "rows": len(rows), "bracket": has_bracket,
                           "latency_ms": stamp_latency_ms(rows) if has_bracket else None}
    if not has_bracket:
        out["reproj"] = {"n": 0, "p95_worst_m": None, "note": "no capture bracket in this recording (pre-stamp clip): unprovable"}
    elif args.landmarks is None:
        out["reproj"] = {"n": 0, "p95_worst_m": None, "note": "no landmarks file given"}
    else:
        marks = json.loads(args.landmarks.read_text(encoding="utf-8"))
        out["reproj"] = reproj(rows, marks, args.origin_offset_m)
        if args.fit:
            out["fit"] = fit_offset(rows, marks, args.origin_offset_m)
    out["grade"] = label_grade(out["reproj"].get("p95_worst_m"), out["reproj"].get("n"))
    text = json.dumps(out, indent=2, sort_keys=True)
    print(text)
    if args.write:
        (args.clip / QC_FILE).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
