#!/usr/bin/env python3
"""Offline stage trace + before/after metrics for the Reality View far-depth source (Tracer, gvd/rv-far-depth). NOT in the suite.

Clip: /workspace/rv-preview/v2src (clip_015 heavy traffic: RGB cams + the net's real aux_sem sky from preds_clip015.npz).
There are no trained ``depth_hires`` weights on the box, so the head output is the head's *ceiling*:
``depth_hires_targets`` of the recorded sim depth (EVAL ONLY, labelled in every output). Sky comes from the net's own
aux_sem (class 21), a camera-only input. Cameras: narrow, main, wide (every tick); side/rear cams have far planes of 100 m.

Stages probed per mode (the trace): net output -> depth source -> unproject -> splat. Values: range, max, count > 120 m,
NaN / inf, clamps. Modes: ``before`` (far_to_cap off = legacy rule), ``after`` (far_to_cap on).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.train import depth_hires as H  # noqa: E402
from python.viz import rv_far_depth as D  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402

CLIP = Path("/workspace/rv-preview/v2src")
PREDS = Path("/workspace/rv-preview/v2/preds_clip015.npz")
CAMS = ("narrow", "main", "wide")
SKY_CLASS = 21
BINS = (0, 20, 40, 80, 120, 160, 200, 250, 1e9)


def cam_pose(c: dict):
    w, h = c["resolution"]
    return camera_from_angles(c["id"], c["pos_m"], c.get("yaw_deg") or 0.0, c["pitch_deg"], c["fov_v"], w, h,
                              near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)


def net_sky(preds, cam: str, i: int, hw: tuple[int, int]) -> np.ndarray:
    """Sky mask from the net's aux_sem (12x16 argmax per 4:3 crop), pasted into the full frame."""
    h, w = hw
    out = np.zeros(hw, bool)
    k = 0
    while f"{cam}/{i}/{k}/s" in preds:
        s = preds[f"{cam}/{i}/{k}/s"] == SKY_CLASS
        x0, cw = (int(v) for v in preds[f"{cam}/{i}/{k}/x0"])
        up = np.repeat(np.repeat(s, int(np.ceil(h / s.shape[0])), 0), int(np.ceil(cw / s.shape[1])), 1)[:h, :cw]
        out[:, x0:x0 + cw] |= up
        k += 1
    return out


def probe(stage: str, d: np.ndarray, **extra) -> dict:
    d = np.asarray(d, np.float64)
    fin = np.isfinite(d) & (d > 0)
    r = {"stage": stage, "n_valid": int(fin.sum()), "n_nan": int(np.isnan(d).sum()), "n_inf": int(np.isinf(d).sum()),
         "min": round(float(d[fin].min()), 2) if fin.any() else None, "max": round(float(d[fin].max()), 2) if fin.any() else None,
         "n_gt120": int((fin & (d > 120)).sum()), "n_gt200": int((fin & (d > 200)).sum())}
    r.update(extra)
    return r


def run_tick(i: int, mode: str, chase, width: int, height: int):
    cams = {c["id"]: c for c in json.loads((CLIP / "cameras.json").read_text())["cameras"]}
    preds = np.load(PREDS)
    flag = mode == "after"
    pts_l, col_l, foot_l, trace = [], [], [], []
    for cid in CAMS:
        c = cams[cid]
        cam = cam_pose(c)
        rgb = cv2.cvtColor(cv2.imread(str(CLIP / "clip015" / "raw" / cid / "000" / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(str(CLIP / "gt_eval_only" / f"{cid}_depth" / "000" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)  # EVAL ONLY
        t = H.depth_hires_targets(gt)
        far_logit = np.where(t["far"] > 0.5, 6.0, -6.0).astype(np.float32)  # head ceiling: perfect far class
        metres = np.where(t["depth_valid"] > 0.5, t["depth_m"], 3.0).astype(np.float32)  # junk under far cells, like a real head
        sky = net_sky(preds, cid, i, rgb.shape[:2])
        sent = gt >= int(round(c["far_m"] * 100))
        s0 = probe("0 net(depth_hires) metres", np.where(t["depth_valid"] > 0.5, t["depth_m"], np.nan),
                   far_cells=int((t["far"] > 0.5).sum()), cells=int(t["far"].size))
        depth = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, far_to_cap=flag, rgb=rgb if flag else None)
        s1 = probe("1 depth source (planar m)", depth, sky_px=int(sky.sum()), sky_vs_sentinel_agree=round(float((sky == sent).mean()), 4))
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1)
        pts, cols, foot = F.unproject_unbounded(view)
        ray = np.linalg.norm(pts - np.asarray(cam.pos), axis=1) if len(pts) else np.zeros(0)
        s2 = probe("2 unproject (ray m)", ray)
        trace.append({"cam": cid, "probes": [s0, s1, s2]})
        pts_l.append(pts), col_l.append(cols), foot_l.append(foot)
    pts = np.concatenate(pts_l)
    cols = np.concatenate(col_l)
    foot = np.concatenate(foot_l)
    sc = F.render_splats(pts, cols, foot, chase)
    ray_all = np.linalg.norm(pts, axis=1)
    s3 = probe("3 splat (chase z m, observed px)", np.where(sc.observed, sc.depth_m, np.nan), observed_px=int(sc.observed.sum()))
    hist = np.histogram(ray_all, bins=BINS)[0].tolist()
    m = {"tick": i, "mode": mode, "points": int(len(pts)), "ray_gt120": int((ray_all > 120).sum()), "ray_gt200": int((ray_all > 200).sum()),
         "ray_gt250": int((ray_all > 250).sum()), "ray_max": round(float(ray_all.max()), 1), "hist_ray_m": hist, "bins_m": [b if b < 1e8 else "inf" for b in BINS],
         "render_px_gt120": s3["n_gt120"], "render_px_gt200": s3["n_gt200"], "render_observed_px": s3["observed_px"], "splat_probe": s3}
    return m, trace, sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticks", default="60,110,160")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chase = chase_pose_preset("far", a.width, a.height)
    res = {"clip": str(CLIP), "note": "head output = depth_hires_targets of recorded sim depth (EVAL ONLY, head-ceiling); sky = net aux_sem", "ticks": []}
    for i in (int(t) for t in a.ticks.split(",")):
        row = {}
        for mode in ("before", "after"):
            m, trace, sc = run_tick(i, mode, chase, a.width, a.height)
            row[mode] = m
            row[mode + "_trace"] = trace
            cv2.imwrite(str(out / f"chase_{mode}_t{i:03d}.png"), cv2.cvtColor(sc.rgb, cv2.COLOR_RGB2BGR))
            print(json.dumps({k: v for k, v in m.items() if k not in ("splat_probe",)}), flush=True)
        res["ticks"].append(row)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
