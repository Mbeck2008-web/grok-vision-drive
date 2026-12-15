#!/usr/bin/env python3
"""Temporal flicker metric (gvd/rv_diffuse/temporal.py, Tracer, rv-diff-temporal). Offline, numpy + OpenCV only.

Pre-registered (handoffs/rv_diff_temporal_prereg.md): synthetic translation tolerance mean <= 0.25 level, max <= 1.0 level after the warp,
>= 5 levels unwarped; masks respected EXACTLY (a change in a masked pixel moves nothing); empty overlap is n/a (never 0, NaN or a crash).
T1 identical frames -> exactly 0 (and the pixels are really counted).
T2 pure ego translation (forward + sideways) on an analytic textured ground plane -> ~0 after the warp, large without it.
T3 injected flicker (gain, sparse sparkle) is detected with the right size; the metric is monotone in the injected amount.
T4 masks: valid_cur, valid_prev (at the warp target), dynamic cur/prev (dilated), sky and invalid depth are respected exactly.
T5 depth occlusion in the previous frame is rejected; depth edges are rejected.
T6 empty overlap / no pairs / tiny overlap -> n/a, no crash, no NaN, in every layer (pair, clip, bootstrap, compare).
T7 pose helpers: ego forward 2 m puts a point at z in the current camera at z + 2 in the previous one; rotation round trip.
T8 clip aggregate: pooled mean = sum/n, pooled p95 matches np.percentile within one histogram bin.
T9 block bootstrap: deterministic for a seed, circular blocks stay contiguous, identical series give ratio exactly 1, effective-block warning.
T10 compare(): a smoother that adds flicker fails, one that removes it passes, an in-margin one is judged on the UPPER bound.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from gvd.rv_diffuse import temporal as T  # noqa: E402

H = W = 128
K = T.Intrinsics(fx=100.0, fy=100.0, cx=64.0, cy=64.0)


def cam_c2w(pos, yaw_deg=0.0, pitch_deg=10.0):
    """World: X east, Y north, Z up. Camera (OpenCV): x right, y down, z forward, looking along +Y rotated by yaw, pitched down."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([-math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c2w = np.eye(4)
    c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = right, -up, fwd, pos
    return c2w


def texture(X, Y):
    """Smooth analytic ground texture (wavelength 12 m): bilinear error bound amp * (2 pi / lambda_px)^2 / 8 stays well under 0.25 level."""
    return 128.0 + 50.0 * np.sin(2 * np.pi * X / 12.0) + 40.0 * np.sin(2 * np.pi * Y / 12.0 + 1.0)


def render(c2w, k=K, h=H, w=W, max_z=40.0):
    """Ground plane Z = 0 seen from c2w: float RGB (gray), planar depth (0 where the ray misses the plane or is farther than max_z)."""
    ys, xs = np.mgrid[0:h, 0:w]
    xn, yn = (xs + 0.5 - k.cx) / k.fx, (ys + 0.5 - k.cy) / k.fy
    d_cam = np.stack([xn, yn, np.ones_like(xn)], -1)
    d_w = d_cam @ c2w[:3, :3].T
    c = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -c[2] / d_w[..., 2]
    hit = np.isfinite(s) & (s > 0)
    z = np.where(hit, s, 0.0)  # planar depth = s because d_cam has z = 1
    z[z > max_z] = 0.0
    P = c[None, None, :] + s[..., None] * d_w
    g = np.where(z > 0, texture(P[..., 0], P[..., 1]), 0.0)
    return np.repeat(g[..., None], 3, -1).astype(np.float32), z.astype(np.float32)


def scene(dx=0.0, dy=0.5, dyaw=0.0):
    c_prev = cam_c2w([0.0, 0.0, 1.5])
    c_cur = cam_c2w([dx, dy, 1.5], yaw_deg=dyaw)
    prev, dprev = render(c_prev)
    cur, dcur = render(c_cur)
    return prev, cur, dprev, dcur, T.rel_pose(c_prev, c_cur)


def test_t1_identical_frames_zero() -> None:
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (H, W, 3)).astype(np.uint8)
    depth = np.full((H, W), 10.0, np.float32)
    r = T.flicker_pair(img, img.copy(), depth, K, np.eye(4), depth_prev=depth)
    assert r["status"] == "ok" and r["n"] > 0.9 * H * W, r["n"]  # the pixels are really counted (only the 1-px depth-edge ring may drop)
    assert r["mean"] == 0.0 and r["p95"] == 0.0 and r["sum_abs"] == 0.0, r


def test_t2_pure_translation_near_zero_after_warp() -> None:
    for dx, dy in ((0.0, 0.5), (0.3, 0.8), (-0.4, 0.2)):
        prev, cur, dprev, dcur, Tp = scene(dx, dy)
        rw = T.flicker_pair(prev, cur, dcur, K, Tp, depth_prev=dprev)
        r0 = T.flicker_pair(prev, cur, dcur, K, np.eye(4), depth_prev=dprev)  # same pixels, no warp (identity pose)
        assert rw["status"] == "ok" and rw["n"] > 2000, rw["n"]
        geom = T.pair_geometry(dcur, K, Tp, depth_prev=dprev)
        diff = np.abs(T.warp(prev, geom) - cur).mean(-1)[geom.mask]
        assert rw["mean"] <= 0.25 and float(diff.max()) <= 1.0, (dx, dy, rw["mean"], float(diff.max()))
        assert r0["status"] == "ok" and r0["mean"] >= 5.0, (dx, dy, r0["mean"])  # without the warp the same scene reads as heavy flicker


def test_t2b_translation_plus_yaw() -> None:
    prev, cur, dprev, dcur, Tp = scene(0.2, 0.6, dyaw=2.0)
    r = T.flicker_pair(prev, cur, dcur, K, Tp, depth_prev=dprev)
    assert r["status"] == "ok" and r["mean"] <= 0.25 and r["p95"] <= 0.6, r


def test_t3_injected_flicker_detected() -> None:
    prev, cur, dprev, dcur, Tp = scene()
    base = T.flicker_pair(prev, cur, dcur, K, Tp, depth_prev=dprev)
    gain = T.flicker_pair(prev, np.clip(cur + 6.0, 0, 255), dcur, K, Tp, depth_prev=dprev)  # +6 levels everywhere (clip only bites near 255)
    assert abs(gain["mean"] - 6.0) < 0.6, gain["mean"]
    rng = np.random.default_rng(2)
    spark = cur.copy()
    sel = rng.random((H, W)) < 0.10
    spark[sel] += 40.0  # 10 % of pixels flash by 40 levels
    sp = T.flicker_pair(prev, np.clip(spark, 0, 255), dcur, K, Tp, depth_prev=dprev)
    assert sp["mean"] > base["mean"] + 2.0 and sp["p95"] > 20.0, (sp["mean"], sp["p95"])
    means = [T.flicker_pair(prev, np.clip(cur + a, 0, 255), dcur, K, Tp, depth_prev=dprev)["mean"] for a in (0.0, 2.0, 4.0, 8.0)]
    assert means == sorted(means) and means[-1] > means[0] + 6.0, means


def _ref_setup():
    prev, cur, dprev, dcur, Tp = scene()
    kw = dict(depth_prev=dprev, valid_prev=np.ones((H, W), np.uint8), valid_cur=np.ones((H, W), np.uint8),
              dynamic_prev=np.zeros((H, W), np.uint8), dynamic_cur=np.zeros((H, W), np.uint8))
    return prev, cur, dcur, Tp, kw


def test_t4_masks_respected() -> None:
    prev, cur, dcur, Tp, kw = _ref_setup()
    geom = T.pair_geometry(dcur, K, Tp, **kw)
    base = T.flicker(prev, cur, geom)
    inside = geom.mask
    assert base["n"] > 2000 and base["mean"] < 0.25
    # (a) valid_cur == 0 in a box: the metric over the remaining pixels is unchanged when that box is corrupted
    box = np.zeros((H, W), bool)
    box[100:120, 20:60] = True
    kw2 = dict(kw, valid_cur=(~box).astype(np.uint8))
    g2 = T.pair_geometry(dcur, K, Tp, **kw2)
    assert g2.n < geom.n and not (g2.mask & box).any()
    c_bad = cur.copy()
    c_bad[box] = 255.0 - c_bad[box]
    assert T.flicker(prev, c_bad, g2)["mean"] == T.flicker(prev, cur, g2)["mean"]
    assert T.flicker(prev, c_bad, geom)["mean"] > base["mean"] + 0.5  # and with the box counted the corruption IS seen (the test can fail)
    # (b) dynamic_cur: corrupt a 12x12 object; with the mask dilated by 5 px the ring around it is excluded too
    dyn = np.zeros((H, W), np.uint8)
    dyn[100:112, 30:42] = 1
    g3 = T.pair_geometry(dcur, K, Tp, **dict(kw, dynamic_cur=dyn))
    ring = np.zeros((H, W), bool)
    ring[100 - 4:112 + 4, 30 - 4:42 + 4] = True  # object + 4 px (inside the 5 px dilation)
    assert not (g3.mask & ring).any(), "dynamic mask must be dilated"
    c_dyn = cur.copy()
    c_dyn[ring] = 0.0
    assert T.flicker(prev, c_dyn, g3)["mean"] == T.flicker(prev, cur, g3)["mean"]
    # (c) dynamic_prev: an object in the previous frame excludes the pixels that warp onto it
    dynp = np.zeros((H, W), np.uint8)
    dynp[70:90, 40:90] = 1
    g4 = T.pair_geometry(dcur, K, Tp, **dict(kw, dynamic_prev=dynp))
    p_bad2 = prev.copy()
    p_bad2[dynp.astype(bool)] = 0.0
    assert g4.n < geom.n
    m_clean = T.flicker(prev, cur, g4)["mean"]
    assert T.flicker(p_bad2, cur, g4)["mean"] == m_clean  # changing exactly the dynamic pixels moves nothing
    # (d) valid_prev == 0 at the warp target, bilinear: all 4 neighbours must be valid
    vp = np.ones((H, W), np.uint8)
    vp[:, 60:70] = 0
    g5 = T.pair_geometry(dcur, K, Tp, **dict(kw, valid_prev=vp))
    p_bad3 = prev.copy()
    p_bad3[:, 60:70] = 255.0
    assert g5.n < geom.n
    assert T.flicker(p_bad3, cur, g5)["mean"] == T.flicker(prev, cur, g5)["mean"]
    # (e) invalid depth (sky / no return) and explicit sky mask are never counted
    d_nan = dcur.copy()
    d_nan[:, :10] = np.nan
    g6 = T.pair_geometry(d_nan, K, Tp, **kw)
    assert not g6.mask[:, :10].any()
    sky = np.zeros((H, W), bool)
    sky[100:120] = True  # rows that HAVE depth: only the explicit sky mask can remove them
    assert geom.mask[100:120].any()
    g7 = T.pair_geometry(dcur, K, Tp, sky_cur=sky, **kw)
    assert not g7.mask[100:120].any() and g7.n < geom.n
    # (f) pixels that warp outside the previous frame are never counted
    g8 = T.pair_geometry(dcur, K, T.rel_pose(cam_c2w([0, 0, 1.5]), cam_c2w([0.0, 0.5, 1.5], yaw_deg=25.0)), **kw)
    xs = g8.map_x[g8.mask]
    assert xs.min() >= 0.0 and xs.max() <= W - 1.0


def test_t4b_hole_region_is_the_complement() -> None:
    prev, cur, dcur, Tp, kw = _ref_setup()
    v = np.ones((H, W), np.uint8)
    v[:, :64] = 0
    gv = T.pair_geometry(dcur, K, Tp, **dict(kw, valid_cur=v, valid_prev=v), region="valid")
    gh = T.pair_geometry(dcur, K, Tp, **dict(kw, valid_cur=v, valid_prev=v), region="hole")
    assert gv.n > 0 and gh.n > 0 and not (gv.mask & gh.mask).any()


def test_t5_occlusion_and_depth_edges() -> None:
    prev, cur, dprev, dcur, Tp = scene()
    g0 = T.pair_geometry(dcur, K, Tp, depth_prev=dprev)
    # an occluder in the previous frame: much nearer depth in a block -> the pixels that land there are not comparable
    d_occ = dprev.copy()
    d_occ[60:100, 30:100] = 1.0
    g1 = T.pair_geometry(dcur, K, Tp, depth_prev=d_occ)
    assert g1.n < g0.n
    p_bad = prev.copy()
    p_bad[61:99, 31:99] = 0.0  # one px inside the occluder: bilinear support of a surviving pixel never reaches in
    r_a, r_b = T.flicker(prev, cur, g1), T.flicker(p_bad, cur, g1)
    assert r_a["mean"] == r_b["mean"], "content hidden behind an occluder must not move the metric"
    # a depth step (wall edge) in the current frame is rejected on both sides
    d_step = dcur.copy()
    d_step[:, 64:] = np.where(d_step[:, 64:] > 0, d_step[:, 64:] * 0.5, 0)
    g2 = T.pair_geometry(d_step, K, Tp)
    assert not g2.mask[:, 63:65].any(), "the 3x3 depth range test must reject the step columns"


def test_t4c_traffic_box_mask() -> None:
    c = cam_c2w([0.0, 0.0, 1.5])
    _, d = render(c)
    veh = [{"pos": [0.0, 12.0, 0.0], "dir": [0.0, 1.0, 0.1], "length_m": 4.5, "width_m": 2.0, "height_m": 1.4}]
    m = T.traffic_dynamic_mask(d, K, c, veh)
    assert m.any() and m.sum() < 0.3 * H * W
    ys, xs = np.mgrid[0:H, 0:W]
    z = d.astype(np.float64)
    pw = np.stack([(xs + 0.5 - K.cx) / K.fx * z, (ys + 0.5 - K.cy) / K.fy * z, z], -1) @ c[:3, :3].T + c[:3, 3]
    inside = (np.abs(pw[..., 0]) <= 1.0 + 2.0) & (np.abs(pw[..., 1] - 12.0) <= 2.25 + 2.0) & (d > 0)
    assert np.array_equal(m, inside), "mask == ground points inside the grown box (z of ground = 0 is within [-0.5, h + 1])"
    assert not T.traffic_dynamic_mask(d, K, c, []).any()
    far = [{"pos": [80.0, 12.0, 0.0], "dir": [0.0, 1.0, 0.0], "length_m": 4.5, "width_m": 2.0, "height_m": 1.4}]
    assert not T.traffic_dynamic_mask(d, K, c, far).any()
    nan_d = np.full((H, W), np.nan, np.float32)
    assert not T.traffic_dynamic_mask(nan_d, K, c, veh).any()
    # the masked pixels never reach the metric even when the vehicle is corrupted
    prev, cur, dprev, dcur, Tp = scene()
    cur_c = cam_c2w([0.0, 0.5, 1.5])
    mc = T.traffic_dynamic_mask(dcur, K, cur_c, veh)
    g = T.pair_geometry(dcur, K, Tp, dynamic_cur=mc, depth_prev=dprev)
    bad = cur.copy()
    bad[dilate_box(mc)] = 0.0
    assert T.flicker(prev, bad, g)["mean"] == T.flicker(prev, cur, g)["mean"]


def dilate_box(m):
    return T.dilate(m, T.DYN_DILATE_PX)


def test_t6_empty_overlap_is_na() -> None:
    prev, cur, dprev, dcur, Tp = scene()
    zeros = np.zeros((H, W), np.uint8)
    r = T.flicker_pair(prev, cur, dcur, K, Tp, valid_cur=zeros, valid_prev=zeros)
    assert r["status"] == "n/a" and r["n"] == 0 and r["mean"] is None and r["p95"] is None and r["hist"] is None, r
    far = T.rel_pose(cam_c2w([0, 0, 1.5]), cam_c2w([500.0, 0.0, 1.5]))  # camera jumped 500 m: nothing overlaps
    r2 = T.flicker_pair(prev, cur, dcur, K, far, depth_prev=dprev)
    assert r2["status"] == "n/a" and r2["mean"] is None
    tiny = np.zeros((H, W), np.uint8)
    tiny[100:110, 40:50] = 1  # ~100 px (rows with depth) < MIN_OVERLAP_PX
    r3 = T.flicker_pair(prev, cur, dcur, K, np.eye(4), valid_cur=tiny, valid_prev=tiny)
    assert r3["status"] == "n/a" and 0 < r3["n"] < T.MIN_OVERLAP_PX, r3["n"]
    assert T.flicker_pair(prev, cur, dcur, K, np.eye(4), valid_cur=tiny, valid_prev=tiny, min_px=10)["status"] == "ok"
    r4 = T.flicker_pair(prev, cur, np.zeros((H, W), np.float32), K, Tp)  # all depth invalid
    assert r4["status"] == "n/a"
    g_edit = T.pair_geometry(dcur, K, Tp, depth_prev=dprev)
    g_edit.mask = np.zeros_like(g_edit.mask)  # a caller emptied the mask after the fact: n/a, not an exception
    r5 = T.flicker(prev, cur, g_edit)
    assert r5["status"] == "n/a" and r5["n"] == 0 and r5["mean"] is None
    agg = T.aggregate([r, r2, r3, r4])
    assert agg["status"] == "n/a" and agg["n_pairs_ok"] == 0 and agg["n_pairs_na"] == 4 and agg["mean"] is None and agg["p95"] is None
    assert T.aggregate([])["status"] == "n/a"
    boot = T.Boot(["c"] * 0, [])
    assert boot.ci_mean([]) is None
    cmp_ = T.compare([], [], [], [])
    assert cmp_["status"] == "n/a" and cmp_["mean"]["verdict"] == "n/a" and cmp_["p95"]["verdict"] == "n/a"
    for v in (agg["mean"], agg["p95"]):
        assert v is None  # never a NaN


def test_t7_pose_helpers() -> None:
    c_prev = cam_c2w([0.0, 0.0, 1.5], pitch_deg=0.0)
    c_cur = cam_c2w([0.0, 2.0, 1.5], pitch_deg=0.0)  # ego moved 2 m forward
    Tp = T.rel_pose(c_prev, c_cur)
    p = Tp @ np.array([0.0, 0.0, 10.0, 1.0])
    assert np.allclose(p[:3], [0.0, 0.0, 12.0], atol=1e-9), p
    assert np.allclose(T.rel_pose(c_cur, c_cur), np.eye(4), atol=1e-12)
    inv = T.rel_pose(c_cur, c_prev) @ Tp
    assert np.allclose(inv, np.eye(4), atol=1e-9)
    # ego pose + mounted camera -> world camera pose: ego axes rows (right, fwd, up) in world; camera at +1 m forward of the origin, looking forward
    ego_rot = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    c2w = T.cam_to_world(ego_rot, np.array([5.0, 6.0, 7.0]), np.zeros(3), cam_pos_o=np.array([0.0, 1.0, 0.5]), cam_dir_o=np.array([0.0, 1.0, 0.0]), cam_up_o=np.array([0.0, 0.0, 1.0]))
    assert np.allclose(c2w[:3, 3], [5.0, 7.0, 7.5]) and np.allclose(c2w[:3, 2], [0, 1, 0]) and np.allclose(c2w[:3, 0], [1, 0, 0]) and np.allclose(c2w[:3, 1], [0, 0, -1])
    th = math.radians(30.0)  # ego yawed 30 deg: the camera axes turn with it
    rot = np.array([[math.cos(th), math.sin(th), 0], [-math.sin(th), math.cos(th), 0], [0, 0, 1.0]])  # rows: right, fwd, up in world
    c2 = T.cam_to_world(rot, np.zeros(3), np.zeros(3), cam_pos_o=np.zeros(3), cam_dir_o=np.array([0.0, 1.0, 0.0]), cam_up_o=np.array([0.0, 0.0, 1.0]))
    assert np.allclose(c2[:3, 2], rot[1]) and np.allclose(np.linalg.det(c2[:3, :3]), 1.0)
    k = T.crop_intrinsics(T.Intrinsics(374.557, 374.557, 320.0, 240.0), (0, 80, 480, 480), 256)
    assert np.allclose([k.fx, k.fy, k.cx, k.cy], [374.557 * 256 / 480, 374.557 * 256 / 480, 240.0 * 256 / 480, 240.0 * 256 / 480])


def _rec(clip, t, vals):
    vals = np.asarray(vals, np.float64)
    hist = np.bincount(np.minimum((vals / T.HIST_STEP).astype(int), T.HIST_BINS - 1), minlength=T.HIST_BINS).astype(np.int64)
    return {"status": "ok", "n": len(vals), "sum_abs": float(vals.sum()), "mean": float(vals.mean()), "p95": float(np.percentile(vals, 95)), "hist": hist, "clip": clip, "t": t}


def test_t8_aggregate_pooled() -> None:
    rng = np.random.default_rng(3)
    a, b = rng.gamma(2.0, 3.0, 5000), rng.gamma(2.0, 6.0, 3000)
    agg = T.aggregate([_rec("c", 1.0, a), _rec("c", 2.0, b)])
    both = np.concatenate([a, b])
    assert agg["status"] == "ok" and agg["n_px"] == 8000
    assert abs(agg["mean"] - both.mean()) < 1e-9
    assert abs(agg["p95"] - np.percentile(both, 95)) <= T.HIST_STEP, (agg["p95"], np.percentile(both, 95))


def test_t9_block_bootstrap() -> None:
    clips = ["c1"] * 40 + ["c2"] * 30
    ts = list(np.arange(40) * 1.0) + list(np.arange(30) * 1.0)
    b1, b2 = T.Boot(clips, ts), T.Boot(clips, ts)
    assert np.array_equal(b1.idx, b2.idx), "same seed must give the same resamples"
    assert b1.info["block_s"] == 3.0 and b1.info["resamples"] == 2000 and b1.info["seed"] == 20261215 and b1.info["block_slots"] == 3
    assert b1.idx.shape == (2000, 70)
    # blocks are contiguous (circular) inside each clip and never cross clips
    first = b1.idx[:, :40]
    assert first.min() >= 0 and first.max() < 40 and b1.idx[:, 40:].min() >= 40
    step = np.diff(first[:, :39], axis=1)
    inside = (step == 1) | (step == -39)  # +1, or wrapped from the end to the start
    assert inside[:, [i for i in range(38) if (i + 1) % 3 != 0]].all(), "inside a block the slots must be consecutive"
    assert b1.info["effective_blocks"] == 40 // 3 + 30 // 3
    rng = np.random.default_rng(4)
    recs = [_rec(c, t, rng.gamma(2.0, 3.0, 400)) for c, t in zip(clips, ts)]
    ci = b1.ci_mean([r["sum_abs"] for r in recs], [r["n"] for r in recs])
    assert ci["lo"] <= ci["point"] <= ci["hi"] and ci["n"] == 70
    cr = b1.ci_ratio_mean(recs, recs)  # identical series: exactly 1, zero width
    assert cr["point"] == 1.0 and cr["lo"] == 1.0 and cr["hi"] == 1.0
    cp = b1.ci_ratio_p95(recs, recs)
    assert cp["point"] == 1.0 and cp["lo"] == 1.0 and cp["hi"] == 1.0
    pp = b1.ci_p95(recs)
    assert pp["lo"] <= pp["point"] <= pp["hi"] and abs(pp["point"] - T.aggregate(recs)["p95"]) < 1e-9, (pp, T.aggregate(recs)["p95"])
    pooled = np.concatenate([np.repeat((np.arange(T.HIST_BINS) + 0.5) * T.HIST_STEP, r["hist"]) for r in recs])
    assert abs(pp["point"] - np.percentile(pooled, 95)) <= 2 * T.HIST_STEP
    small = T.Boot(["c"] * 12, list(np.arange(12) * 1.0))
    assert small.info["effective_blocks"] == 4 and small.info["warning"], small.info  # < 10 effective blocks must warn
    assert b1.info["warning"] is None or "effective" in b1.info["warning"]


def test_t10_compare_gate() -> None:
    rng = np.random.default_rng(5)
    ts = list(np.arange(60) * 1.0)
    def scaled(f):  # f: a float, or a callable t -> factor
        return [_rec("c", t, np.minimum(np.random.default_rng(int(t)).gamma(2.0, 3.0, 500) * (f(t) if callable(f) else f), 255.0)) for t in ts]
    raw = scaled(1.0)
    worse, better = scaled(1.5), scaled(0.5)
    edge = scaled(lambda t: 1.0 + 0.2 * (int(t) % 2))  # alternating 1.0 / 1.2: the point ratio sits at the 1.10 margin, the interval straddles it
    cw = T.compare(raw, worse, ["c"] * 60, ts)
    assert cw["mean"]["verdict"] == "FAIL" and cw["p95"]["verdict"] == "FAIL" and cw["verdict"] == "FAIL", cw
    cb = T.compare(raw, better, ["c"] * 60, ts)
    assert cb["mean"]["verdict"] == "PASS" and cb["p95"]["verdict"] == "PASS" and cb["verdict"] == "PASS", cb
    ce = T.compare(raw, edge, ["c"] * 60, ts)  # point ratio ~1.10: the UPPER bound is above the margin -> not a pass
    assert abs(ce["mean"]["point"] - 1.10) < 0.02 and ce["mean"]["verdict"] == "INDETERMINATE" and ce["verdict"] != "PASS", ce
    assert cb["margins"] == {"mean": 1.10, "p95": 1.15}
    bad = scaled(1.0)[:-1]
    try:
        T.compare(raw, bad, ["c"] * 60, ts)
    except ValueError:
        pass
    else:
        raise AssertionError("misaligned raw / out lists must be refused")


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("test_rv_diff_temporal: all passed")


if __name__ == "__main__":
    main()
