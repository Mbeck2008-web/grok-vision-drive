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
MISS_DILATE_PX = 3  # an uncovered sem-vehicle pixel within this of twin traffic is "box too small / edge"
MIN_CELL_PX = 2000  # a (clip, cam) cross-check cell with fewer twin-traffic pixels is not a rate worth quoting
MAX_FRAME_SHARE = 0.5  # ... nor is one where a single frame holds more than this share of them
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


def occ_sample(pairs: list, n: int) -> list:
    """Frames for the sem cross-check: every stamped pair (n == 0, default) or ``n`` evenly spaced. Traffic is rare per
    cam (wide: a few frames in view), so a small even sample can hold 1-2 informative frames."""
    return list(pairs) if n <= 0 else sample(pairs, n)


def cell_flags(o: dict) -> list[str]:
    """Reliability of a (clip, cam) forward figure: ``low_px`` (< MIN_CELL_PX twin-traffic px) and ``frame_dominated``
    (one frame holds > MAX_FRAME_SHARE of them): the pooled % then describes one or two frames, not the cam."""
    px = o.get("fwd_twin_traffic_px", 0)
    out = []
    if px < MIN_CELL_PX:
        out.append("low_px")
    if px and o.get("fwd_max_frame_px", 0) > MAX_FRAME_SHARE * px:
        out.append("frame_dominated")
    return out


def occ_cross_check(tw, sem: np.ndarray, o: dict) -> None:
    """Two-way agreement between the twin's visible traffic and the recorded sem's vehicle classes, with miss reasons.

    forward: twin-visible traffic pixels -> is the sem a vehicle there?
      miss = sem says road/paint (box larger than the silhouette: flat bottom 0.3 m below the agent pos, OOBB wider than
      the body), sky/background, other.
    reverse: sem vehicle pixels -> is the twin's visible traffic there? Reasons per sem-vehicle component:
      "ego bodywork" = component touches the bottom image row (the ego car's own hood / fenders are labelled vehicle);
      "no logged traffic within +-2 rows"; "twin hid it": the component overlaps a logged traffic box only in the
      hidden plane (the recorded depth says something is in front), i.e. a depth-vs-sem disagreement;
      "inside twin box: box-internal holes" = inside the full box raster but not in its hidden plane (z-buffer ties at
      shared faces / box floor);
      "near twin traffic (<= 3 px)": box too small / time offset at the edge; "not near any twin traffic".
    depth vs sem: of the sem vehicle pixels inside a logged traffic box (full rasterisation, no depth test), the share the
    recorded depth puts behind an occluder (box depth > recorded depth + tol).
    """
    vis = tw.cls == T.CLASS_ID["traffic"]
    hid = (tw.hidden_cls == T.CLASS_ID["traffic"]) & ~vis
    veh = np.isin(sem, SEM_VEHICLE)
    o["fwd_twin_traffic_px"] = o.get("fwd_twin_traffic_px", 0) + int(vis.sum())
    o["fwd_frames"] = o.get("fwd_frames", 0) + int(vis.any())  # frames with any visible twin traffic
    o["fwd_max_frame_px"] = max(o.get("fwd_max_frame_px", 0), int(vis.sum()))
    o["fwd_sem_vehicle"] = o.get("fwd_sem_vehicle", 0) + int((vis & veh).sum())
    fm = o["fwd_miss"]
    road = np.isin(sem, (2, 7, 22, 24, 30, 6))
    sky = np.isin(sem, (21, 3))
    fm["sem_road_or_paint"] = fm.get("sem_road_or_paint", 0) + int((vis & ~veh & road).sum())
    fm["sem_sky_or_background"] = fm.get("sem_sky_or_background", 0) + int((vis & ~veh & sky).sum())
    fm["sem_other"] = fm.get("sem_other", 0) + int((vis & ~veh & ~road & ~sky).sum())
    o["rev_sem_vehicle_px"] = o.get("rev_sem_vehicle_px", 0) + int(veh.sum())
    o["rev_twin_traffic"] = o.get("rev_twin_traffic", 0) + int((veh & vis).sum())
    unc = veh & ~vis
    full = tw.traffic_full if tw.traffic_full is not None else np.zeros_like(vis)
    if tw.depth is not None:
        with np.errstate(invalid="ignore"):
            behind = full & (tw.depth < _box_depth(tw, full) - T.depth_tol(_box_depth(tw, full)))
        o["depthsem_sem_vehicle_in_box"] = o.get("depthsem_sem_vehicle_in_box", 0) + int((veh & full).sum())
        o["depthsem_behind_occluder"] = o.get("depthsem_behind_occluder", 0) + int((veh & full & behind).sum())
    if not unc.any():
        return
    k = 2 * MISS_DILATE_PX + 1
    near_vis = cv2.dilate(vis.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    bottom = np.zeros_like(vis)
    bottom[-1, :] = True
    rm = o["rev_miss"]
    n, lab = cv2.connectedComponents(veh.astype(np.uint8), connectivity=8)
    for c in range(1, n):
        comp = lab == c
        m = int((comp & unc).sum())
        if not m:
            continue
        if (comp & bottom).any():
            why = "ego bodywork (component touches bottom row)"
        elif str(tw.stats.get("traffic", "")).startswith("none"):
            why = "no logged traffic within +-2 rows"
        else:
            why = None
        if why is not None:
            rm[why] = rm.get(why, 0) + m
        else:
            hid = (tw.hidden_cls == T.CLASS_ID["traffic"]) & ~vis
            parts = {
                "twin hid it (box in hidden plane), sem shows vehicle": comp & unc & hid,
                "inside twin box: box-internal holes": comp & unc & full & ~hid,
                f"outside box, within {MISS_DILATE_PX} px of twin traffic": comp & unc & ~full & near_vis,
                "not near any twin traffic": comp & unc & ~full & ~near_vis,
            }
            for why, msk in parts.items():
                if msk.any():
                    rm[why] = rm.get(why, 0) + int(msk.sum())


def _box_depth(tw, full: np.ndarray) -> np.ndarray:
    """Planar depth of the nearest logged traffic box per pixel (visible or hidden twin depth), inf elsewhere."""
    z = np.where(tw.cls == T.CLASS_ID["traffic"], tw.z, np.inf)
    zh = np.where(tw.hidden_cls == T.CLASS_ID["traffic"], tw.hidden_z, np.inf)
    return np.where(full, np.minimum(z, zh), np.inf)

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--decals", default=None, help="level decals (list or {'decals': [...]}); default: v103 fixture")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50, help="frames per clip and cam for the lateral metric")
    ap.add_argument("--occ-n", type=int, default=0, help="frames per clip and cam for the sem cross-check; 0 = every stamped pair")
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
        _cams, _ref, rows, _src = T._clip_meta(str(clip))
        for cam_id in CAMS:
            allc = [p for p in cp.pairs if p.cam == cam_id and p.pos is not None]
            cand = occ_sample(allc, a.occ_n)  # occlusion / sem cross-check sample
            # lateral: rows whose gt has ego-lane lines, same stride rule, and (as at 02175c4) only those that are also in the
            # evenly spaced --n frames; independent of --occ-n so the lateral numbers do not move with the cross-check sample
            even = set(id(p) for p in sample(allc, a.n))
            lat = set(id(p) for p in sample([p for p in allc if p.i in gt and any(recorded_lines(gt[p.i]))], a.n)) & even
            o = occ.setdefault((clip.name, cam_id), {"frames": 0, "leaks": 0,
                                                      "fwd_twin_traffic_px": 0, "fwd_sem_vehicle": 0,
                                                      "rev_sem_vehicle_px": 0, "rev_twin_traffic": 0,
                                                      "fwd_miss": {}, "rev_miss": {}, "frames_no_logged_traffic": 0})
            camo = T.Camera.from_meta(_cams[cam_id])
            for p in cand:
                row = rows[p.i]
                ego = row["ego"]
                pose = T.pair_pose(clip, p)
                tw = T.render_pair(clip, p, mp)
                depth = T.load_depth_m(clip / p.depth_file, camo, far_m=float(_cams[cam_id].get("far_m", camo.far)))
                o["frames"] += 1
                o["leaks"] += T.hidden_leak(tw)
                if str(tw.stats.get("traffic", "")).startswith("none"):
                    o["frames_no_logged_traffic"] += 1
                if p.sem_file:
                    sem = cv2.imread(str(clip / p.sem_file), cv2.IMREAD_UNCHANGED)
                    sem_s = cv2.resize(sem, (camo.width, camo.height), interpolation=cv2.INTER_NEAREST)
                    occ_cross_check(tw, sem_s, o)
                if id(p) not in lat:
                    continue  # lateral: only the sample of rows whose gt has ego-lane lines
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
    json.dump({"lateral": summary, "pooled": pooled, "occlusion": [{"clip": c, "cam": cm, **v, "flags": cell_flags(v)} for (c, cm), v in occ.items()],
               "ref_offset": {c.name: list(T.resolve_ref_offset(c)) for c in clips},
               "sample_occlusion": "every stamped pair" if a.occ_n <= 0 else f"{a.occ_n} evenly spaced stamped pairs per clip and cam",
               "sample_lateral": "same stride rule among rows whose gt has ego-lane lines",
               "decals": src, "n_per_clip_cam": a.n, "occ_n_per_clip_cam": a.occ_n, "max_y_m": MAX_Y}, open(out / "fidelity.json", "w"), indent=1)
    print(f"wrote {out / 'fidelity.json'} and {out / 'fidelity_items.csv'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
