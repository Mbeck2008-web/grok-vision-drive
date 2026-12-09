#!/usr/bin/env python3
"""Fidelity of the raster twins against the label overlays and the recorded camera (offline, CPU).

For N sampled pairs per clip and cam (rows whose gt has ego-lane lines; even stride), at lookaheads 5-20 m:

* label overlays (ego-lane left/right painted lines), each tagged with its source and the pose it is anchored to:
  - ``rowt_painted_naive``: the recorded ``gt.jsonl`` ``tech.lanes`` (painted_decals, made at the state-row pose and
    row t, ``gt_origin`` state_pos_ref_node) taken as if they were made at the frame's capture stamp. Any lateral
    error here includes the row-t offset.
  - ``rowt_painted_rowpose``: the same recorded labels anchored to the row pose they were made at.
  - ``capture_painted``: labels recomputed with ``PaintedLanes.lane_at`` at the capture-stamp pose (stateless; the
    capture-time rule of relabel_v103, not taken from any other branch).
  - v103 capture-time labels: none exist for these clips (the v103 fixture covers rec5c poses only); reported n/a.
* ``cam``: painted-line pixels of the recorded colour frame (``twin.camera_paint_mask``) back-projected through the
  recorded depth along the twin's chain (capture-stamp pose + jbeam ref offset) -> lateral error vs the overlay.
* ``twin``: visible twin lane-line pixels back-projected through the twin's depth -> lateral error vs the overlay.
* occlusion: visible traffic pixels with the recorded depth in front (violations), hidden-plane leaks, and the
  share of visible traffic pixels the recorded sem calls a vehicle.

    python scripts/eval_raster_twin.py --clips <dir> --decals decals.json --out <logs dir> [--n 50]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.debug.painted_lanes import PaintedLanes  # noqa: E402
from python.raster import pair as P  # noqa: E402
from python.raster import twin as T  # noqa: E402

CAMS = ("main", "wide", "narrow")
MAX_Y = 20.0
SEM_VEHICLE = (5, 27, 28)  # CAR, TRUCK, TRUCK_TRAILERS
SOURCES = ("rowt_painted_naive", "rowt_painted_rowpose", "capture_painted")


def recorded_lines(g: dict) -> list[list[tuple[float, float]]]:
    lanes = (g.get("tech") or {}).get("lanes") or []
    return [[(float(p["x"]), float(p["y"])) for p in ln if p.get("y") is not None and float(p["y"]) <= MAX_Y
             and p.get("x") is not None and math.isfinite(float(p["x"]))] for ln in lanes]


def capture_lines(lanes: PaintedLanes, pos, direction) -> list[list[tuple[float, float]]]:
    ys = tuple(y for y in (5.0, 10.0, 20.0))
    out = lanes.lane_at(pos, direction, ys)
    left = [(lr[0], y) for lr, y in zip(out, ys) if lr is not None]
    right = [(lr[1], y) for lr, y in zip(out, ys) if lr is not None]
    return [ln for ln in (left, right) if ln]


def sample(pairs: list, n: int) -> list:
    if len(pairs) <= n:
        return pairs
    idx = np.linspace(0, len(pairs) - 1, n).round().astype(int)
    return [pairs[k] for k in sorted(set(idx.tolist()))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--decals", default=None, help="level decals (list or {'decals': [...]}); default: v103 fixture")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--only", default=None, help="comma list of clip-name substrings")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mp = T.MapIndex.from_fixtures(decals_path=a.decals)
    src = a.decals or str(T.DEFAULT_PAINT)
    if src.endswith(".gz"):
        import gzip
        decals = json.load(gzip.open(src, "rt"))["decals"]
    else:
        d = json.load(open(src))
        decals = d["decals"] if isinstance(d, dict) else d
    lanes = PaintedLanes(decals)
    clips = sorted(p for p in Path(a.clips).iterdir() if (p / "state.jsonl").is_file())
    if a.only:
        keys = a.only.split(",")
        clips = [c for c in clips if any(k in c.name for k in keys)]
    items_f = open(out / "fidelity_items.csv", "w", newline="")
    items = csv.writer(items_f)
    items.writerow(["clip", "i", "cam", "how", "pose_shift_m", "source", "side", "line", "y", "gt_x", "x", "err_m", "why"])
    per: dict[tuple[str, str, str, str], list[float]] = {}
    miss: dict[tuple[str, str, str, str], dict[str, int]] = {}
    occ: dict[tuple[str, str], dict[str, float]] = {}
    t0 = time.time()
    for clip in clips:
        data = P.load_clip(clip)
        cp = P.pair_clip(data, cams=list(CAMS))
        gt = {int(g["i"]): g for g in data.gt}
        _cams, _ref, rows = T._clip_meta(str(clip))
        for cam_id in CAMS:
            cand = [p for p in cp.pairs if p.cam == cam_id and p.pos is not None and p.i in gt and recorded_lines(gt[p.i])
                    and any(recorded_lines(gt[p.i]))]
            o = occ.setdefault((clip.name, cam_id), {"frames": 0, "violations": 0, "leaks": 0, "traffic_px": 0,
                                                      "traffic_px_sem_vehicle": 0, "hidden_traffic_px": 0,
                                                      "occluded_by_depth_px": 0})
            camo = T.Camera.from_meta(_cams[cam_id])
            for p in sample(cand, a.n):
                row = rows[p.i]
                ego = row["ego"]
                pose = T.pair_pose(clip, p)
                tw = T.render_pair(clip, p, mp)
                depth = T.load_depth_m(clip / p.depth_file, camo, far_m=float(_cams[cam_id].get("far_m", camo.far)))
                o["frames"] += 1
                o["violations"] += T.occlusion_violations(tw, depth)
                o["leaks"] += T.hidden_leak(tw)
                o["occluded_by_depth_px"] += tw.stats["occluded_by_depth_px"]
                tm = tw.cls == T.CLASS_ID["traffic"]
                o["traffic_px"] += int(tm.sum())
                o["hidden_traffic_px"] += int((tw.hidden_cls == T.CLASS_ID["traffic"]).sum())
                if tm.any() and p.sem_file:
                    sem = cv2.imread(str(clip / p.sem_file), cv2.IMREAD_UNCHANGED)
                    sem_s = cv2.resize(sem, (camo.width, camo.height), interpolation=cv2.INTER_NEAREST)
                    o["traffic_px_sem_vehicle"] += int((tm & np.isin(sem_s, SEM_VEHICLE)).sum())
                cam_w = T.camera_paint_world(clip, p, pose)
                tw_w = T.twin_paint_points(tw, camo, pose)
                overlays = {
                    "rowt_painted_naive": (recorded_lines(gt[p.i]), pose.pos, pose.dir),
                    "rowt_painted_rowpose": (recorded_lines(gt[p.i]), ego["pos"], ego["dir"]),
                    "capture_painted": (capture_lines(lanes, pose.pos, pose.dir), pose.pos, pose.dir),
                }
                for source, (lines, apos, adir) in overlays.items():
                    for side, world in (("cam", cam_w), ("twin", tw_w)):
                        res = T.lateral_errors(T.points_label_frame(world, apos, adir), lines)
                        key = (clip.name, cam_id, source, side)
                        per.setdefault(key, []).extend(res["errors"])
                        mm = miss.setdefault(key, {"matched": 0, "missed": 0})
                        mm["matched"] += res["matched"]
                        mm["missed"] += res["missed"]
                        for it in res["items"]:
                            items.writerow([clip.name, p.i, cam_id, p.how, p.pose_shift_m, source, side, it["line"], it["y"],
                                            round(it["gt_x"], 4), None if it["x"] is None else round(it["x"], 4),
                                            None if it["err"] is None else round(it["err"], 4), it["why"]])
            print(f"{clip.name} {cam_id}: {o['frames']} frames ({time.time() - t0:.0f}s)", flush=True)
    items_f.close()
    summary = []
    for (clip, cam, source, side), errs in sorted(per.items()):
        mm = miss[(clip, cam, source, side)]
        summary.append({"clip": clip, "cam": cam, "source": source, "side": side, "matched": mm["matched"],
                        "missed": mm["missed"], "median_m": float(np.median(errs)) if errs else None,
                        "p90_m": float(np.quantile(errs, 0.9)) if errs else None})
    pooled = {}
    for source in SOURCES:
        for side in ("cam", "twin"):
            for cam in CAMS:
                errs = [e for (c, cm, s, sd), v in per.items() if s == source and sd == side and cm == cam for e in v]
                pooled[f"{source}/{side}/{cam}"] = {"n": len(errs), "median_m": float(np.median(errs)) if errs else None,
                                                    "p90_m": float(np.quantile(errs, 0.9)) if errs else None}
    json.dump({"lateral": summary, "pooled": pooled, "occlusion": [{"clip": c, "cam": cm, **v} for (c, cm), v in occ.items()],
               "decals": src, "n_per_clip_cam": a.n, "max_y_m": MAX_Y}, open(out / "fidelity.json", "w"), indent=1)
    print(f"wrote {out / 'fidelity.json'} and {out / 'fidelity_items.csv'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
