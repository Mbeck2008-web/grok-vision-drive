#!/usr/bin/env python3
"""Offline stage trace, before/after metrics and sky-guard stats for the Reality View far-depth source (Tracer, gvd/rv-far-depth). NOT in the suite.

Clips (front cams narrow / main / wide):
  clip015  /workspace/rv-preview/v2src (heavy traffic; the net's real aux_sem sky from preds_clip015.npz; GT sky = sensor no-hit)
  c026 / c008 / c017  /data/gvd_iqu45_copy/clips/clips_20261203_211923_1/clip_{026_long,008_heavy_traffic,017_fog}_west_coast_usa
          (net aux_sem from netsky_other_clips.npz, made by the same ep11 net; GT sky = the recorded SKY class)
There are no trained ``depth_hires`` weights on the box, so the head output is the head's *ceiling*:
``depth_hires_targets`` of the recorded sim depth (EVAL ONLY, labelled in every output).

  metrics: stage trace (net -> depth source -> unproject -> splat) + before (flag off) / after (flag on) counts + chase PNGs
  sky:     per clip, % of far-drawn pixels that are sky and the real far-surface loss, guard off / on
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
from python.viz import rv_far_depth as D3  # noqa: E402
D = D3  # module-level users (sky stats); run_tick picks D3 or the v2 module
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402

D2 = None  # loaded lazily by load_v2()
CAMS = ("narrow", "main", "wide")
SKY_CLASS = 21
BINS = (0, 20, 40, 80, 120, 160, 200, 250, 1e9)
DATA = Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1")
LOGS = Path("/workspace/swarm/swarm-2/logs/rv_far_depth")
NETSKY_OTHER = LOGS / "v2" / "netsky_other_clips.npz"
CLIPS = {
    "clip015": dict(dir=Path("/workspace/rv-preview/v2src"), ticks=(60, 110, 160, 200)),
    "c026": dict(dir=DATA / "clip_026_long_west_coast_usa", ticks=(100, 350, 600, 850, 1100, 1400)),
    "c008": dict(dir=DATA / "clip_008_heavy_traffic_west_coast_usa", ticks=(20, 70, 120, 170, 220, 260)),
    "c017": dict(dir=DATA / "clip_017_fog_west_coast_usa", ticks=(20, 70, 130, 190, 240, 280)),
}


def load_v2(path: Path | None = None):
    """An earlier rv_far_depth module for before/after comparison (default: v2 = commit 9654f1a, kept next to the v3 logs;
    v4 stills compare against ``logs/rv_far_depth/v4/rv_far_depth_v3.py`` = commit 6894337)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("rv_far_depth_old", path or (LOGS / "v3" / "rv_far_depth_v2.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def empty_counts(sc) -> dict:
    """Black (empty) pixels of a chase render: all, and those with a drawn pixel somewhere below them in the same column
    (= above the ground: the dome<->ground band and the sky). Empty = still the background colour, so a fully faded occluder over nothing counts."""
    rgb = np.asarray(sc.rgb).astype(np.int32)
    bg = rgb[~sc.observed][0] if (~sc.observed).any() else np.zeros(3, np.int32)
    filled = np.abs(rgb - bg[None, None, :]).max(axis=2) > 6
    below = np.cumsum(filled[::-1], axis=0)[::-1] > 0  # a drawn px at or below this row in the column
    empty = ~filled
    return {"empty_total": int(empty.sum()), "empty_above_ground": int((empty & below).sum()), "frame_px": int(empty.size)}


def stripe_metric(sc, *, gmax: int = 32, rel: float = 0.3, ground_z_m: float = 0.3, dome_m: float = 1000.0) -> dict:
    """v5 stripe metric (alternating-row empties on surfaces above the ground): an empty pixel counts as a *stripe* pixel when, in its own
    column, the nearest drawn pixel above AND the nearest drawn pixel below are both elevated terrain (height >= ``ground_z_m``, not the dome),
    each within ``gmax`` rows, and their chase depths agree within ``rel`` (a continuous surface, not a depth edge). ``stripe_frac`` =
    stripe px / (stripe px + elevated drawn px): 0 = every gap between source rows is closed, ~0.3 = zebra hillsides. Empty = still the
    background colour (as ``empty_counts``)."""
    rgb = np.asarray(sc.rgb).astype(np.int32)
    obs = np.asarray(sc.observed, bool)
    bg = rgb[~obs][0] if (~obs).any() else np.zeros(3, np.int32)
    drawn = np.abs(rgb - bg[None, None, :]).max(axis=2) > 6
    dep = np.asarray(sc.depth_m, np.float64)
    hgt = np.asarray(sc.height_m, np.float64)
    elev = drawn & (hgt >= ground_z_m) & (dep > 0) & (dep < 0.9 * dome_m)
    H, W = drawn.shape
    row = np.arange(H)[:, None] * np.ones((1, W), np.int64)
    big = 10 * H
    pe = np.maximum.accumulate(np.where(elev, row, -big), axis=0)
    pa = np.maximum.accumulate(np.where(drawn, row, -big), axis=0)
    ne = np.minimum.accumulate(np.where(elev, row, big)[::-1], axis=0)[::-1]
    na = np.minimum.accumulate(np.where(drawn, row, big)[::-1], axis=0)[::-1]
    cols = np.arange(W)[None, :] * np.ones((H, 1), np.int64)
    ok = ~drawn & (pe == pa) & (ne == na) & (pe >= 0) & (ne < H) & (row - pe <= gmax) & (ne - row <= gmax)
    y, x = np.nonzero(ok)
    d0, d1 = dep[pe[y, x], x], dep[ne[y, x], x]
    cont = np.abs(d0 - d1) <= rel * np.minimum(d0, d1)
    n_s = int(cont.sum())
    n_e = int(elev.sum())
    return {"stripe_px": n_s, "elevated_px": n_e, "stripe_frac": round(n_s / max(n_s + n_e, 1), 4)}


def cam_pose(c: dict):
    w, h = c["resolution"]
    return camera_from_angles(c["id"], c["pos_m"], c.get("yaw_deg") or 0.0, c["pitch_deg"], c["fov_v"], w, h,
                              near_m=0.05, far_m=F.RV_FAR_UNBOUNDED_M)


def net_sky_from(preds, prefix: str, hw: tuple[int, int]) -> np.ndarray:
    """Sky mask from the net's aux_sem (12x16 argmax per 4:3 crop), pasted into the full frame."""
    h, w = hw
    out = np.zeros(hw, bool)
    k = 0
    while f"{prefix}/{k}/s" in preds:
        s = preds[f"{prefix}/{k}/s"] == SKY_CLASS
        x0, cw = (int(v) for v in preds[f"{prefix}/{k}/x0"])
        up = np.repeat(np.repeat(s, int(np.ceil(h / s.shape[0])), 0), int(np.ceil(cw / s.shape[1])), 1)[:h, :cw]
        out[:, x0:x0 + cw] |= up
        k += 1
    return out


class Src:
    """Inputs for one clip: cameras, and per (cam, tick) RGB, recorded depth (EVAL ONLY), net sky mask, true-sky mask."""

    def __init__(self, name: str):
        self.name = name
        self.dir = CLIPS[name]["dir"]
        self.ticks = CLIPS[name]["ticks"]
        self.cams = {c["id"]: c for c in json.loads((self.dir / "cameras.json").read_text())["cameras"]}
        if name == "clip015":
            self.preds = np.load("/workspace/rv-preview/v2/preds_clip015.npz")
            self.rows = None
        else:
            self.preds = np.load(NETSKY_OTHER)
            self.rows = [json.loads(line) for line in (self.dir / "state.jsonl").open()]

    def _file(self, cid: str, i: int, kind: str = "") -> Path:
        ent = self.rows[i]["cams"][cid + kind]
        return self.dir / (ent["file"] if isinstance(ent, dict) else ent)

    def frame(self, cid: str, i: int):
        if self.rows is None:
            bgr = cv2.imread(str(self.dir / "clip015" / "raw" / cid / "000" / f"{i:06d}.png"))
            gt = cv2.imread(str(self.dir / "gt_eval_only" / f"{cid}_depth" / "000" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
            net = net_sky_from(self.preds, f"{cid}/{i}", bgr.shape[:2])
            true_sky = None  # no recorded sem for this clip: sensor no-hit is the stand-in
        else:
            bgr = cv2.imread(str(self._file(cid, i)))
            gt = cv2.imread(str(self._file(cid, i, "_depth")), cv2.IMREAD_UNCHANGED)
            sem = cv2.imread(str(self._file(cid, i, "_sem")), cv2.IMREAD_UNCHANGED)
            net = net_sky_from(self.preds, f"{self.dir.name}/{cid}/{i}", bgr.shape[:2])
            true_sky = sem == SKY_CLASS
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        far_m = float(self.cams[cid]["far_m"])
        sentinel = gt >= min(65535, int(round(far_m * 100)))
        if true_sky is None:
            true_sky = sentinel
        return rgb, gt, net, true_sky, sentinel


def head_output(gt: np.ndarray):
    """Head ceiling from recorded depth: (metres with junk under far cells, far logit)."""
    t = H.depth_hires_targets(gt)
    far_logit = np.where(t["far"] > 0.5, 6.0, -6.0).astype(np.float32)
    metres = np.where(t["depth_valid"] > 0.5, t["depth_m"], 3.0).astype(np.float32)
    return metres, far_logit, t


def probe(stage: str, d: np.ndarray, **extra) -> dict:
    d = np.asarray(d, np.float64)
    fin = np.isfinite(d) & (d > 0)
    r = {"stage": stage, "n_valid": int(fin.sum()), "n_nan": int(np.isnan(d).sum()), "n_inf": int(np.isinf(d).sum()),
         "min": round(float(d[fin].min()), 2) if fin.any() else None, "max": round(float(d[fin].max()), 2) if fin.any() else None,
         "n_gt120": int((fin & (d > 120)).sum()), "n_gt200": int((fin & (d > 200)).sum())}
    r.update(extra)
    return r


def source_kwargs(flag: bool, rgb, **over) -> dict:
    kw = dict(far_to_cap=flag, rgb=rgb if flag else None)
    kw.update(over)
    return kw


def run_tick(src: Src, i: int, mode: str, chase, **over):
    flag = mode in ("after", "v2")
    D = D2 if mode == "v2" else D3
    pts_l, col_l, foot_l, dome_l, trace, nb_l = [], [], [], [], [], []
    n_off = 0
    for cid in CAMS:
        c = src.cams[cid]
        cam = cam_pose(c)
        rgb, gt, sky, _true, sent = src.frame(cid, i)
        metres, far_logit, t = head_output(gt)
        s0 = probe("0 net(depth_hires) metres", np.where(t["depth_valid"] > 0.5, t["depth_m"], np.nan),
                   far_cells=int((t["far"] > 0.5).sum()), cells=int(t["far"].size))
        depth = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, **source_kwargs(flag, rgb, **over))
        s1 = probe("1 depth source (planar m, dome excluded)", np.where(depth >= 0.9 * D.SKY_DOME_M, np.nan, depth), sky_px=int(sky.sum()),
                   dome_px=int((depth >= 0.9 * D.SKY_DOME_M).sum()))
        view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1)
        pts, cols, foot = F.unproject_unbounded(view)
        if flag and hasattr(D, "source_neighbours"):  # v5: the real source-grid neighbours (this camera's points are concatenated after the earlier ones)
            nb = D.source_neighbours(view)
            nb_l.append(np.where(nb >= 0, nb + n_off, -1).astype(np.int32))
        n_off += len(pts)
        ok = np.isfinite(depth) & (depth > 0)  # unproject keeps exactly these pixels, in row-major order
        dome = depth[ok] >= 0.9 * D.SKY_DOME_M
        ray = np.linalg.norm(pts - np.asarray(cam.pos), axis=1) if len(pts) else np.zeros(0)
        trace.append({"cam": cid, "probes": [s0, s1, probe("2 unproject (ray m)", np.where(dome, np.nan, ray))]})
        pts_l.append(pts), col_l.append(cols), foot_l.append(foot), dome_l.append(dome)
    pts, cols, foot, dome = np.concatenate(pts_l), np.concatenate(col_l), np.concatenate(foot_l), np.concatenate(dome_l)
    kw = {"neighbours": np.concatenate(nb_l)} if nb_l else {}
    sc = D.render_far(pts, cols, foot, chase, **kw) if flag else F.render_splats(pts, cols, foot, chase)
    ray_all = np.linalg.norm(pts[~dome], axis=1)  # far-range stats exclude the sky dome
    s3 = probe("3 splat (chase z m, observed px)", np.where(sc.observed & (sc.depth_m < 0.9 * D.SKY_DOME_M), sc.depth_m, np.nan), observed_px=int(sc.observed.sum()))
    m = {"tick": i, "mode": mode, "points": int(len(pts)), "dome_points": int(dome.sum()), "ray_gt120": int((ray_all > 120).sum()), "ray_gt200": int((ray_all > 200).sum()),
         "ray_gt250": int((ray_all > 250).sum()), "ray_max": round(float(ray_all.max()), 1) if len(ray_all) else 0.0, "hist_ray_m": np.histogram(ray_all, bins=BINS)[0].tolist(),
         "render_px_gt120_nodome": int((sc.observed & (sc.depth_m > 120) & (sc.depth_m < 0.9 * D.SKY_DOME_M)).sum()),
         "render_px_gt200_nodome": int((sc.observed & (sc.depth_m > 200) & (sc.depth_m < 0.9 * D.SKY_DOME_M)).sum()),
         "render_px_dome": int((sc.observed & (sc.depth_m >= 0.9 * D.SKY_DOME_M)).sum()), "render_observed_px": s3["observed_px"]}
    m.update(empty_counts(sc))
    m.update(stripe_metric(sc))
    return m, trace, sc


# ---- v6: "seen but dropped" (Redesigner's B) without the voxel store ---------------------------------------------------------
B_WINDOW_S = 10.0  # own 10 s eval window of this script; NOT F.MEMORY_MAX_AGE_S (now 15 s, rv-bev-objmem); follow-up: bind or keep, GVD ruling 4:10 PM CT


def pose_clip(src: Src):
    """rv_far_preview.Clip for ego poses. clip015 has no collect.json: a temp shim (symlinks + ego model from clip_tags.json)."""
    import tempfile

    import rv_far_preview as P

    if src.rows is not None:
        return P.Clip(src.dir, far_at_cap=False)
    tmp = Path(tempfile.mkdtemp(prefix="rvfd_shim_"))
    for n in ("cameras.json", "clip_tags.json", "state.jsonl", "sem_classes.json"):
        (tmp / n).symlink_to(src.dir / "clip015" / n)
    (tmp / "raw").symlink_to(src.dir / "clip015" / "raw")
    model = json.loads((src.dir / "clip015" / "clip_tags.json").read_text())["ego_model"]
    (tmp / "collect.json").write_text(json.dumps({"ego": {"model": model}}))
    try:
        return P.Clip(tmp, far_at_cap=False)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)


def _cover(pts, foot, chase, chunk=250_000):
    obs = np.zeros((int(chase.height), int(chase.width)), bool)
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    foot = np.asarray(foot, np.float64).reshape(-1)
    for s in range(0, len(pts), chunk):
        n = min(chunk, len(pts) - s)
        obs |= F.render_splats(pts[s:s + n], np.zeros((n, 3), np.uint8), foot[s:s + n], chase).observed
    return obs


def seen_dropped_b(src: Src, clip, i: int, chase, *, stride: int = 5, source_fn=None) -> dict:
    """Redesigner's B ("seen but dropped") for chase frame ``i`` WITHOUT the 10 s voxel memory store (cheap enough for a test).
    black   = pixel the fresh render left empty AND no source point of the window (ticks i-10 s .. i, every ``stride``-th) covers;
              the memory layer is built from exactly those source points, so this stands in for 'black after memory'.
    seen    = a raw splat of the window (recorded depth, plus non-sky no-return pixels at the sensor cap) covers the pixel, or a camera's true-sky
              pixel sees the chase ray (pose-projected, window ticks).  B = black & seen.  A = black & ~seen (never seen: not a loss).
    Head = the GT stand-in (``head_output``), so every number is an upper bound for a trained head.  ``source_fn(metres, far_logit, sky, far_m, hw, cam, rgb)``
    overrides the depth source (default: hires_depth_source with the opt-in flags)."""
    h, w = int(chase.height), int(chase.width)
    ti = float(clip.t[i])
    ks = [k for k in range(0, i) if ti - float(clip.t[k]) <= B_WINDOW_S][::max(1, int(stride))]
    C0 = np.zeros((h, w), bool)
    C1 = np.zeros((h, w), bool)
    sky_frames = []
    fresh = None
    to_i = lambda pts, k: pts if k == i else clip.to_origin(clip.to_world(pts, k), i)  # noqa: E731
    for k in ks + [i]:
        P_, C_, F_, NB_, rp_l, rf_l, off = [], [], [], [], [], [], 0
        sk = []
        for cid in CAMS:
            c = src.cams[cid]
            cam = cam_pose(c)
            rgb, gt, sky, true_sky, sent = src.frame(cid, k)
            metres, far_logit, _t = head_output(gt)
            if source_fn is None:
                depth = D3.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, **source_kwargs(True, rgb))
            else:
                depth = source_fn(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam, rgb)
            view = F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, stride=1)
            pts, cols, foot = F.unproject_unbounded(view)
            nb = D3.source_neighbours(view)
            ok = np.isfinite(depth) & (depth > 0)
            dome = depth[ok] >= 0.9 * D3.SKY_DOME_M
            P_.append((pts, dome)), C_.append(cols), F_.append(foot)
            NB_.append(np.where(nb >= 0, nb + off, -1).astype(np.int32))
            off += len(pts)
            draw = F.recorded_depth_to_m(gt, c["far_m"])
            draw, _ = D3.far_to_cap(draw, sent & ~true_sky, true_sky, D3.depth_cap_m(c["far_m"]), D3.ground_range_cap(cam))
            rp, _rc, rf = F.unproject_unbounded(F.SourceFrame(cam=cam, rgb=rgb, depth_m=draw, stride=1))
            rp_l.append(to_i(rp, k)), rf_l.append(rf)
            sk.append((cam, true_sky.copy()))
        pts = np.concatenate([a for a, _d in P_])
        dome = np.concatenate([d for _a, d in P_])
        foot = np.concatenate(F_)
        C0 |= _cover(np.concatenate(rp_l), np.concatenate(rf_l), chase)
        C1 |= _cover(to_i(pts, k)[~dome], foot[~dome], chase)
        sky_frames.append((k, sk))
        if k == i:
            fresh = D3.render_far(pts, np.concatenate(C_), foot, chase, neighbours=np.concatenate(NB_))
    black = ~(fresh.observed | C1)
    dirs = F.chase_ray_dirs(chase)[black]
    skyseen = np.zeros(len(dirs), bool)
    for k, lst in sky_frames:
        dk = (dirs @ clip.rot[i]) @ clip.rot[k].T
        for cam, tsky in lst:
            cc = dk @ np.asarray(cam.rotation_matrix()).T
            with np.errstate(invalid="ignore", divide="ignore"):
                zz = np.where(cc[:, 2] > 1e-9, cc[:, 2], np.nan)
                u = np.floor(cam.cx + cam.fx * cc[:, 0] / zz)
                v = np.floor(cam.cy - cam.fy * cc[:, 1] / zz)
            okp = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < tsky.shape[1]) & (v >= 0) & (v < tsky.shape[0])
            skyseen |= okp & tsky[np.where(okp, v, 0).astype(int), np.where(okp, u, 0).astype(int)]
    SKY = np.zeros((h, w), bool)
    SKY[black] = skyseen
    B = black & (C0 | SKY)
    n = h * w
    return {"tick": i, "window_ticks": len(ks) + 1, "black_px": int(black.sum()), "B_px": int(B.sum()), "B_pct": round(100.0 * B.sum() / n, 3),
            "B_pts_px": int((black & C0).sum()), "B_sky_seen_px": int((black & ~C0 & SKY).sum()), "A_px": int((black & ~C0 & ~SKY).sum()),
            "frame_px": n}


def contamination(src: Src, i: int, source_fn=None) -> dict:
    """test_t060_tunnel's slab metric: far-capped source pixels (120 m < d < dome) whose recorded depth is <= 120 m and not a sensor no-return."""
    drawn = bad = 0
    for cid in CAMS:
        c = src.cams[cid]
        rgb, gt, sky, _true, sent = src.frame(cid, i)
        metres, far_logit, _t = head_output(gt)
        if source_fn is None:
            on = D3.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam_pose(c), **source_kwargs(True, rgb))
        else:
            on = source_fn(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam_pose(c), rgb)
        fp = np.isfinite(on) & (on > 120.0) & (on < 0.9 * D3.SKY_DOME_M)
        drawn += int(fp.sum())
        bad += int((fp & (gt / 100.0 <= 120.0) & ~sent).sum())
    return {"tick": i, "bad": bad, "drawn": drawn, "frac": bad / max(drawn, 1)}


def cmd_metrics(a) -> None:
    global D2
    D2 = load_v2(Path(a.old) if a.old else None)
    src = Src(a.clip)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    chase = chase_pose_preset("far", a.width, a.height)
    ticks = [int(t) for t in a.ticks.split(",")] if a.ticks else list(src.ticks)
    over = {"near_margin_cells": a.ring} if a.ring is not None else {}
    res = {"clip": str(src.dir), "note": "head output = depth_hires_targets of recorded sim depth (EVAL ONLY, head ceiling); sky = net aux_sem", "ticks": []}
    for i in ticks:
        row = {}
        for mode in ("before", "v2", "after"):  # v2 = the --old module (default v2, v4 stills pass the v3 module)
            m, trace, sc = run_tick(src, i, mode, chase, **(over if mode == "after" else {}))
            row[mode], row[mode + "_trace"] = m, trace
            cv2.imwrite(str(out / f"chase_{mode}_t{i:04d}.png"), cv2.cvtColor(sc.rgb, cv2.COLOR_RGB2BGR))
            print(json.dumps(m), flush=True)
        res["ticks"].append(row)
    (out / "metrics.json").write_text(json.dumps(res, indent=1))


def cmd_sky(a) -> None:
    """Per clip and setting: sky share of the far-capped px (leak), real far surface lost to the guard (vs the same setting without rgb),
    what the dome holds (precision = true sky share, recall = share of all true-sky px, near / far surface thrown onto it) and what
    happens to the coarse sky blocks (net-sky px: holes = NaN, per true class)."""
    settings = [
        ("v2: coarse mask + fixed B>150, ring 100", dict(sky_refine=False, sky_b_min=150, near_ring_m=100.0)),
        ("v3a: coarse mask + adaptive guard", dict(sky_refine=False)),
        ("v3: pixel sky + adaptive guard", dict()),
    ]
    rows = []
    for name in a.clips.split(","):
        src = Src(name)
        keys = ("cap", "cap_sky", "cap_real", "cap_real_base", "dome", "dome_sky", "dome_far", "dome_near", "true_sky", "blk", "blk_sky", "blk_hole", "blk_sky_hole", "blk_dome_sky")
        tot = {s: dict.fromkeys(keys, 0) for s, _ in settings}
        for i in src.ticks:
            for cid in CAMS:
                c = src.cams[cid]
                cam = cam_pose(c)
                rgb, gt, sky, true_sky, _ = src.frame(cid, i)
                metres, far_logit, _t = head_output(gt)
                far_class = D.resize_bilinear(far_logit, rgb.shape[:2]) > 0
                for s, kw in settings:
                    on = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, far_to_cap=True, rgb=rgb, **kw)
                    base = D.hires_depth_source(metres, far_logit, sky, c["far_m"], rgb.shape[:2], cam=cam, far_to_cap=True, rgb=None, **kw)
                    cap = np.isfinite(on) & (on > 120.0) & (on < 0.9 * D.SKY_DOME_M) & far_class
                    capb = np.isfinite(base) & (base > 120.0) & (base < 0.9 * D.SKY_DOME_M) & far_class
                    dome = np.isfinite(on) & (on >= 0.9 * D.SKY_DOME_M)
                    t = tot[s]
                    t["cap"] += int(cap.sum()); t["cap_sky"] += int((cap & true_sky).sum()); t["cap_real"] += int((cap & ~true_sky).sum())
                    t["cap_real_base"] += int((capb & ~true_sky).sum())
                    t["dome"] += int(dome.sum()); t["dome_sky"] += int((dome & true_sky).sum())
                    t["dome_far"] += int((dome & ~true_sky & far_class).sum()); t["dome_near"] += int((dome & ~true_sky & ~far_class).sum())
                    t["true_sky"] += int(true_sky.sum())
                    t["blk"] += int(sky.sum()); t["blk_sky"] += int((sky & true_sky).sum())
                    t["blk_hole"] += int((sky & ~np.isfinite(on)).sum()); t["blk_sky_hole"] += int((sky & true_sky & ~np.isfinite(on)).sum())
                    t["blk_dome_sky"] += int((sky & true_sky & dome).sum())
        for s, _ in settings:
            t = tot[s]
            rows.append({"clip": name, "setting": s, "far_capped_px": t["cap"], "sky_in_far_pct": round(100.0 * t["cap_sky"] / max(t["cap"], 1), 1),
                         "real_far_px": t["cap_real"], "real_far_loss_pct": round(100.0 * (1 - t["cap_real"] / max(t["cap_real_base"], 1)), 1),
                         "dome_px": t["dome"], "dome_precision_pct": round(100.0 * t["dome_sky"] / max(t["dome"], 1), 1),
                         "dome_recall_pct": round(100.0 * t["dome_sky"] / max(t["true_sky"], 1), 1),
                         "dome_far_surface_pct": round(100.0 * t["dome_far"] / max(t["dome"], 1), 1),
                         "dome_near_surface_pct": round(100.0 * t["dome_near"] / max(t["dome"], 1), 2),
                         "skyblock_px": t["blk"], "skyblock_holes_pct": round(100.0 * t["blk_hole"] / max(t["blk"], 1), 2),
                         "skyblock_true_sky_holes_pct": round(100.0 * t["blk_sky_hole"] / max(t["blk_sky"], 1), 2),
                         "skyblock_true_sky_on_dome_pct": round(100.0 * t["blk_dome_sky"] / max(t["blk_sky"], 1), 1)})
            print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps(rows, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("metrics", "sky"))
    ap.add_argument("--clip", default="clip015")
    ap.add_argument("--clips", default="clip015,c026,c008,c017")
    ap.add_argument("--ticks", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--old", default="", help="path of an earlier rv_far_depth.py to render as the 'v2' column")
    ap.add_argument("--ring", type=float, default=None, help="near_margin_cells override for the 'after' mode")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    a = ap.parse_args()
    (cmd_metrics if a.mode == "metrics" else cmd_sky)(a)


if __name__ == "__main__":
    main()
