#!/usr/bin/env python3
"""Landmark reprojection p95 per clip, with the capture stamp vs the row pose.

For FRESH stamped recordings only (``cams.<cid>.cap_est`` present). Old clips
carry no bracket and cannot be checked; this script says so instead of
inventing a number.

Input: a recording directory (``state.jsonl``) and a landmarks file (JSON list).
Each entry is one observed ground landmark on one frame, e.g. a stop-bar end
picked on the image:

    {"i": 120, "cam": "main", "u": 611.0, "v": 402.5, "world": [x, y, z]}

``u, v`` is the observed pixel; ``world`` the landmark's map position (road
dump / decal). The pixel is cast to the ego ground plane with the row's
recorded camera mount (``cams.<cid>.pos_m / yaw_deg / pitch_deg / fov_v``,
``lanes.project_pose_pixel``), placed in the world with the ego pose at the
frame's capture stamp (``capture_stamp.pose_at_stamp``), and compared with
``world`` in the ground plane (metres). The same is done with the row pose.

Assumptions to confirm on the first fresh clip (the clean daylight stop-bar
clip): ``pos_m`` is the ego frame of ``project_pose_pixel`` (x right,
y forward, z = height above ground); the ego frame is placed at ``ego.pos``
(``--origin-offset-m`` shifts it along the heading); world is z-up
right-handed, so ego-right is (dir_y, -dir_x).

Writes ``<clip>/capture_stamp_qc.json`` (``--write``) with the reprojection
p95, per-camera stamp-to-tick latency p50/p99/max and the label-grade flag
(fail-closed: p95 missing or > 0.25 m is not label-grade).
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
    label_grade,
    pose_at_stamp,
    stamp_latency_ms,
)


def _cam_pose(cid: str, meta: dict[str, Any]):
    from python.perception.lanes import CameraPose

    pos = meta.get("pos_m")
    shape = meta.get("shape") or []
    res = meta.get("resolution") or ([shape[1], shape[0]] if len(shape) >= 2 else None)
    if not pos or len(pos) < 3 or not res or meta.get("fov_v") is None:
        return None
    return CameraPose(cid, float(pos[0]), float(pos[1]), float(pos[2]), float(meta.get("yaw_deg") or 0.0),
                      float(meta.get("pitch_deg") or 0.0), float(meta["fov_v"]), int(res[0]), int(res[1]))


def _to_world(pose: dict[str, Any], ex: float, ey: float, offset_m: float) -> tuple[float, float]:
    fx, fy = pose["dir"][0], pose["dir"][1]
    n = math.hypot(fx, fy) or 1.0
    fx, fy = fx / n, fy / n
    rx, ry = fy, -fx
    ox, oy = pose["pos"][0] + offset_m * fx, pose["pos"][1] + offset_m * fy
    return ox + ey * fx + ex * rx, oy + ey * fy + ex * ry


def reproj(rows: list[dict[str, Any]], marks: list[dict[str, Any]], offset_m: float = 0.0) -> dict[str, Any]:
    from python.perception.lanes import project_pose_pixel

    by_i = {int(r.get("i", k)): k for k, r in enumerate(rows)}
    stamped: list[float] = []
    row_pose: list[float] = []
    skipped = {"no_row": 0, "no_cam": 0, "unstamped": 0, "no_ground": 0}
    for m in marks:
        k = by_i.get(int(m["i"]))
        if k is None:
            skipped["no_row"] += 1
            continue
        cid = str(m["cam"])
        meta = (rows[k].get("cams") or {}).get(cid)
        cam = None if not isinstance(meta, dict) else _cam_pose(cid, meta)
        if cam is None:
            skipped["no_cam"] += 1
            continue
        g = project_pose_pixel(cam, float(m["u"]), float(m["v"]))
        if g is None:
            skipped["no_ground"] += 1
            continue
        wx, wy = float(m["world"][0]), float(m["world"][1])
        at = pose_at_stamp(rows, k, cid)
        if at is None:
            skipped["no_cam"] += 1
            continue
        own = {"pos": rows[k]["ego"]["pos"], "dir": rows[k]["ego"]["dir"]}
        px, py = _to_world(own, g["x"], g["y"], offset_m)
        row_pose.append(math.hypot(px - wx, py - wy))
        if at["how"] != "stamped":
            skipped["unstamped"] += 1  # never scored as stamped
            continue
        sx, sy = _to_world(at, g["x"], g["y"], offset_m)
        stamped.append(math.hypot(sx - wx, sy - wy))

    def stats(v: list[float]) -> dict[str, Any]:
        if not v:
            return {"n": 0, "p50_m": None, "p95_m": None, "max_m": None}
        return {"n": len(v), "p50_m": round(_q(v, 0.5), 4), "p95_m": round(_q(v, 0.95), 4), "max_m": round(max(v), 4)}

    return {**stats(stamped), "row_pose": stats(row_pose), "skipped": skipped, "origin_offset_m": offset_m}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip", type=Path)
    ap.add_argument("--landmarks", type=Path, help="JSON list of observed ground landmarks (see module doc)")
    ap.add_argument("--origin-offset-m", type=float, default=0.0)
    ap.add_argument("--write", action="store_true", help=f"write <clip>/{QC_FILE}")
    args = ap.parse_args(argv)
    rows = [json.loads(line) for line in (args.clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    has_bracket = any("cap_est" in (meta or {}) for r in rows for meta in (r.get("cams") or {}).values())
    out: dict[str, Any] = {"clip": str(args.clip), "rows": len(rows), "bracket": has_bracket,
                           "latency_ms": stamp_latency_ms(rows) if has_bracket else None}
    if not has_bracket:
        out["reproj"] = {"n": 0, "p95_m": None, "note": "no capture bracket in this recording (pre-stamp clip): unprovable"}
    elif args.landmarks is None:
        out["reproj"] = {"n": 0, "p95_m": None, "note": "no landmarks file given"}
    else:
        marks = json.loads(args.landmarks.read_text(encoding="utf-8"))
        out["reproj"] = reproj(rows, marks, args.origin_offset_m)
    out["grade"] = label_grade(out["reproj"].get("p95_m"), out["reproj"].get("n"))
    text = json.dumps(out, indent=2, sort_keys=True)
    print(text)
    if args.write:
        (args.clip / QC_FILE).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
