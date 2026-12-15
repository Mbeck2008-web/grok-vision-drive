#!/usr/bin/env python3
"""clip015 harness metrics (GVD, gvd/rv-clip015-harness). Script-only tool; this pins its metric functions on fixtures with ANALYTIC answers,
pins the 7 definition choices (Skeptic hold on e840075 / draft PR #357), and checks determinism on real clip015 runs.

H1 hatch(): rect 100x100 with a 1 x 51 px line gap, a 9 x 9 hole and a 1 x 8 px line gap -> 1 hatch line (the 8 px one is under the 15 px area bar),
   thin_hole_px 51 + 8 = 59 (the 9 x 9 hole survives the 5 x 5 opening, so it is not thin), hole 140 px of a 10000 px closure = 1.4 %, obs 9860.
H2 disc_counts(): 6 points at 40 m with drawn diameters 10 / 7.99 / 3 / 40 (clipped to 16) / 8.01 / 1 (floored to 2) -> 3 of 6 are > 8 px.
H3 smear_masks(): source camera == chase camera; drawn px at the true 10 m surface are seen (0), px drawn at 20 m behind that surface are smear_any (100),
   px at 90 m (>= 0.8 x sky dome) are ignored, px drawn at 0.5 m (in front of the surface) are not smear.
H4 aggregate(): totals add up, the pooled disc share is pooled counts, and canonical_md5 / tsv_det_md5 ignore peak RSS while the raw json does not.
H5 the metric functions are deterministic (equal output twice, inputs not mutated); with v2src present, one real clip015 frame gives equal output twice.

Hand-checkable fixtures (one per metric; every expected value is computed BY HAND in the comment above the assert, never by the code under test):
F1 disc share  F2 hatch count  F3 thin holes  F4 smear_any  F5 memory fill  (+ F6 live per-cam disc% / gap%, the Table B metrics)
P  pinned definitions: the 7 choices are constants; out-of-scope metrics are never reported.
D  determinism: two real harness runs on clip015 t146 give byte-identical deterministic output; peak RSS within RSS_TOLERANCE_MB (skips without v2src).
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import rv_clip015_harness as H  # noqa: E402
from gvd_test_env import skip_check  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402


def test_hatch_fixture() -> None:
    obs = np.zeros((200, 200), bool)
    obs[40:140, 40:140] = True
    obs[90, 60:111] = False  # 1 x 51 line gap
    obs[60:69, 100:109] = False  # 9 x 9 hole
    obs[120, 50:58] = False  # 1 x 8 line gap
    keep = obs.copy()
    r = H.hatch(obs)
    assert (obs == keep).all(), "hatch() mutated its input"
    assert r == dict(hatch_lines=1, thin_hole_px=59, hole_pct=1.4, obs_px=9860), r
    r0 = H.hatch(np.zeros((50, 50), bool))
    assert r0["hatch_lines"] == 0 and r0["thin_hole_px"] == 0 and r0["obs_px"] == 0, r0
    print("test_rv_clip015_harness: H1 hatch fixture OK", r)


def test_disc_fixture() -> None:
    chase = chase_pose_preset("far", 960, 540)
    z = 40.0
    want_d = np.array([10.0, 7.99, 3.0, 40.0, 8.01, 1.0])
    foot = want_d * z / chase.fy
    pts = np.asarray(chase.pos, np.float64)[None, :] + np.stack([np.zeros(6), np.zeros(6), np.full(6, z)], 1) @ chase.rotation_matrix()
    assert np.allclose(H.chase_z(pts, chase), z)
    n, g = H.disc_counts(pts, foot, chase)
    assert (n, g) == (6, 3), (n, g)
    assert H.disc_counts(pts[:0], foot[:0], chase) == (0, 0)
    print("test_rv_clip015_harness: H2 disc share fixture OK (3 of 6 > 8 px)")


def test_smear_fixture() -> None:
    cam = camera_from_angles("main", (0.0, 0.0, 1.0), 0.0, 0.0, 40.0, 320, 180, near_m=0.05, far_m=1e6)
    depth_src = np.full((180, 320), 10.0, np.float32)
    views = [("main", cam, depth_src, np.zeros((180, 320), np.uint8), None)]
    obs = np.zeros((180, 320), bool)
    dep = np.zeros((180, 320), np.float32)
    for (u0, z) in ((20, 10.0), (60, 20.0), (100, 90.0), (140, 0.5)):
        obs[80:90, u0:u0 + 10] = True
        dep[80:90, u0:u0 + 10] = z
    car, anyb = H.smear_masks(cam, obs, dep, views, {5}, 100.0)
    assert int(anyb.sum()) == 100 and int(car.sum()) == 0, (int(anyb.sum()), int(car.sum()))
    assert anyb[80:90, 60:70].all() and not anyb[80:90, 20:30].any() and not anyb[80:90, 100:110].any() and not anyb[80:90, 140:150].any()
    sem_car = np.full((180, 320), 5, np.uint8)  # the nearer surface is a vehicle class -> the same px are car smear too
    car2, any2 = H.smear_masks(cam, obs, dep, [("main", cam, depth_src, sem_car, None)], {5}, 100.0)
    assert int(car2.sum()) == 100 and int(any2.sum()) == 100
    print("test_rv_clip015_harness: H3 smear_any fixture OK (100 px behind the surface, car 0 / 100 by seg)")


def _prev(rss):
    return {t: dict(tick=t, disc_sel_pts=1000 * t, disc_gt8_pts=10 * t, disc_share_pct=1.0, mem_fill_px=500 + t, mem_fill_pct=5.0, smear_any_px=7 * t,
                    preview_frame_md5="ab" * 16, rss_mb=rss + t, smear_views=["main"], memory_layer_calls=1, px_memory_metrics=500 + t,
                    live_percam={"pillarL": dict(live_vis_pts=100, live_disc_pts=1, gap_same_pairs=50, gap_pairs=2)}) for t in (1, 2)}


_HF = [dict(tick=1, cam="pillarL", hatch_lines=3, thin_hole_px=30, hole_pct=1.0, obs_px=100), dict(tick=2, cam="repeatL", hatch_lines=4, thin_hole_px=40, hole_pct=1.0, obs_px=200)]
_INFO = dict(ref="x", sha="y", preview_args="", v2src="/nowhere")


def test_aggregate_rss_excluded() -> None:
    a = H.aggregate(_INFO, [1, 2], _prev(800.0), _HF, {1: 200.0, 2: 210.0})
    b = H.aggregate(_INFO, [1, 2], _prev(900.0), _HF, {1: 250.0, 2: 260.0})
    tot = a["totals"]["all"]
    assert tot["hatch_lines"] == 7 and tot["thin_hole_px"] == 70 and tot["hatch_obs_px"] == 300 and tot["mem_fill_px"] == 1003 and tot["smear_any_px"] == 21, tot
    assert tot["disc_sel_pts"] == 3000 and tot["disc_gt8_pts"] == 30 and tot["disc_share_pct"] == 1.0, tot
    assert a["canonical_md5"] == b["canonical_md5"] and a["tsv_det_md5"] == b["tsv_det_md5"], "peak RSS leaked into the deterministic md5"
    assert H.tsv_text(a, True) != H.tsv_text(b, True) and a["rss_mb"] != b["rss_mb"]
    c = H.aggregate(_INFO, [1, 2], _prev(800.0), [dict(_HF[0], hatch_lines=4), _HF[1]], {1: 200.0, 2: 210.0})
    assert c["canonical_md5"] != a["canonical_md5"], "a changed metric must change the md5"
    print("test_rv_clip015_harness: H4 aggregate OK (RSS excluded from canonical_md5 / tsv_det_md5)")


def test_deterministic() -> None:
    rng = np.random.default_rng(3)
    obs = rng.random((120, 160)) > 0.3
    assert H.hatch(obs) == H.hatch(obs.copy())
    v2 = H.V2SRC
    if not (v2 / "clip015" / "state.jsonl").exists() or not (v2 / "gt_eval_only" / "repeatR_depth" / "000" / "000146.png").exists():
        skip_check("real_frame_determinism", f"{v2} is absent on this host")
        return
    code = H.load_code(ROOT)
    r1 = H.hatch_frame(code, v2, "repeatR", 146)
    r2 = H.hatch_frame(code, v2, "repeatR", 146)
    assert {k: r1[k] for k in ("hatch_lines", "thin_hole_px", "obs_px")} == {k: r2[k] for k in ("hatch_lines", "thin_hole_px", "obs_px")} and r1["obs_px"] > 1000, (r1, r2)
    print("test_rv_clip015_harness: H5 deterministic OK, real frame t146 repeatR twice:", r1)


# ------------------------------------------------------------------ hand-checkable fixtures, one per metric
def _disc_points(chase, ds, z):
    """Points straight ahead of the chase at chase depth z, with footprint chosen so the drawn diameter is d px (d * z / fy metres)."""
    n = len(ds)
    pts = np.asarray(chase.pos, np.float64)[None, :] + np.stack([np.zeros(n), np.zeros(n), np.full(n, z)], 1) @ chase.rotation_matrix()
    return pts, np.asarray(ds, np.float64) * z / chase.fy


def test_f1_disc_share_hand() -> None:
    """F1 disc share. Four memory points 40 m in front of the chase:
       d = 12 px (> 8), d = 8 px (NOT > 8: the bar is strict), d = 9 px (> 8), d = 3 px (not).
       HAND: disc share = 100 * 2 / 4 = 50.0 %."""
    chase = chase_pose_preset("far", 960, 540)
    pts, foot = _disc_points(chase, [12.0, 8.0, 9.0, 3.0], 40.0)
    n, g = H.disc_counts(pts, foot, chase)
    assert (n, g) == (4, 2), (n, g)
    assert round(100.0 * g / n, 3) == 50.0
    print("test_rv_clip015_harness: F1 disc share hand fixture OK (2 of 4 -> 50.0 %)")


def _stripes():
    """100x100 observed square (rows 40..139, cols 40..139) with three vertical 1 px gaps in row band 60..109 and one 7x7 hole."""
    obs = np.zeros((200, 200), bool)
    obs[40:140, 40:140] = True
    for x in (60, 80, 100):
        obs[60:110, x] = False  # 50 x 1 px stripe
    obs[120:127, 120:127] = False  # 7 x 7 hole
    return obs


def test_f2_hatch_count_hand() -> None:
    """F2 hatch count. Three 50 x 1 stripes (area 50 >= 15, max bbox side 50 >= 10) -> counted; the 7 x 7 hole is not thin.
       HAND: hatch_lines = 3."""
    r = H.hatch(_stripes())
    assert r["hatch_lines"] == 3, r
    print("test_rv_clip015_harness: F2 hatch count hand fixture OK (3)")


def test_f3_thin_holes_hand() -> None:
    """F3 thin holes. Closing 15x15 fills the three stripes and the 7x7 hole (all inside the square). Opening 5x5 removes every
       hole thinner than 5 px: the 1 px stripes vanish (thin), the 7x7 hole survives (not thin).
       HAND: thin_hole_px = 3 * 50 = 150; hole px = 150 + 49 = 199 of 10000 -> hole_pct = 1.99; obs_px = 10000 - 199 = 9801."""
    r = H.hatch(_stripes())
    assert r["thin_hole_px"] == 150, r
    assert r["hole_pct"] == 1.99 and r["obs_px"] == 9801, r
    print("test_rv_clip015_harness: F3 thin holes hand fixture OK (150)")


def test_f4_smear_any_hand() -> None:
    """F4 smear_any. Source camera = chase camera, its depth is 10 m everywhere. Memory-fill blocks of 10 x 10 px:
       block A drawn at 10 m: the source sees it (depth agrees) -> 0.
       block B drawn at 12 m: no source agrees (12 - 10 = 2 m > tol max(0.5, 5 % * 12) = 0.6) and the source is nearer (10 < 12 - 0.6) -> 100.
       block C drawn at 10.3 m: |10.3 - 10| = 0.3 <= 0.515 -> seen -> 0.
       block D drawn at 30 m but NOT in the memory fill (observed False) -> not scored.
       HAND: smear_any = 100."""
    cam = camera_from_angles("main", (0.0, 0.0, 1.0), 0.0, 0.0, 40.0, 320, 180, near_m=0.05, far_m=1e6)
    views = [("main", cam, np.full((180, 320), 10.0, np.float32), np.zeros((180, 320), np.uint8), None)]
    obs = np.zeros((180, 320), bool)
    dep = np.zeros((180, 320), np.float32)
    for u0, z in ((20, 10.0), (60, 12.0), (100, 10.3)):
        obs[80:90, u0:u0 + 10] = True
        dep[80:90, u0:u0 + 10] = z
    dep[80:90, 140:150] = 30.0
    _car, anyb = H.smear_masks(cam, obs, dep, views, set(), 100.0)
    assert int(anyb.sum()) == 100, int(anyb.sum())
    assert anyb[80:90, 60:70].all()
    print("test_rv_clip015_harness: F4 smear_any hand fixture OK (100)")


def test_f5_memory_fill_hand() -> None:
    """F5 memory fill. Live observed: left half of a 20 x 30 image (300 px). Memory layer observed: rows 0..9 of all 30 columns (300 px),
       of which columns 0..14 overlap the live half (150 px). fill_unobserved paints only unobserved px the layer covers.
       HAND: memory fill px = 300 - 150 = 150; live px keep their colour."""
    img = np.full((20, 30, 3), 10, np.uint8)
    obs = np.zeros((20, 30), bool)
    obs[:, :15] = True
    lay_obs = np.zeros((20, 30), bool)
    lay_obs[:10, :] = True
    lay = F.SplatRender(np.full((20, 30, 3), 200, np.uint8), np.ones((20, 30), np.float32), lay_obs, np.zeros((20, 30), np.int32), 1, np.zeros((20, 30), np.float32))
    out, filled = F.fill_unobserved(img, obs, lay)
    assert H.memory_fill_px(filled) == 150, H.memory_fill_px(filled)
    assert (out[:, :15] == 10).all() and (out[:10, 15:] == 200).all() and (out[10:, 15:] == 10).all()
    print("test_rv_clip015_harness: F5 memory fill hand fixture OK (150)")


def test_f6_live_percam_hand() -> None:
    """F6 Table B live per-cam. Source camera = the far chase camera itself (tf None), 60 x 80 depth image, depth 40 m on columns < 40,
       60 m on columns >= 40.
       HAND: vertical neighbour pairs across columns 39|40 have |dz| = 20 m > 10 % * 40 m = 4 m -> not same-surface.
       Horizontal pairs never cross the step. all pairs = 60 * 79 horizontal + 59 * 80 vertical = 4740 + 4720 = 9460; step pairs = 60.
       same-surface pairs = 9400. Every pixel is valid and projects inside the image (source == chase): live_vis_pts = 4800."""
    code = H.load_code(ROOT)
    cam = chase_pose_preset("far", 80, 60)
    d = np.full((60, 80), 40.0, np.float32)
    d[:, 40:] = 60.0
    view = F.SourceFrame(cam=cam, rgb=np.full((60, 80, 3), 100, np.uint8), depth_m=d, keep_mask=np.ones((60, 80), bool), stride=1, labels=None)
    r = H.live_percam_metrics(code, view, None, cam)
    assert r["live_vis_pts"] == 4800, r
    assert r["gap_same_pairs"] == 9400, r
    print("test_rv_clip015_harness: F6 live per-cam hand fixture OK", r)


# ------------------------------------------------------------------ boundary fixtures, one per surviving Skeptic mutant (verdict_1ad8825, Fix 1-6)
# Each fixture sits ON the threshold, so the real code and the mutant give different answers. Expected values are computed BY HAND below.
def _square():
    """200x200 canvas, observed 140x140 square (rows 30..169, cols 30..169)."""
    obs = np.zeros((200, 200), bool)
    obs[30:170, 30:170] = True
    return obs


def test_b1_hatch_area_bar_hand() -> None:
    """B1 (kills H1: area >= 15 -> >= 8). Two horizontal 1 px gaps inside the square, far apart:
       gap A: row 70, cols 60..73 = 14 px long. gap B: row 120, cols 60..74 = 15 px long.
       Both are 1 px high, so the 5x5 opening removes them -> both thin. Both have max bbox side >= 10 (14 and 15).
       Area bar: A 14 < 15 -> NOT a hatch line; B 15 >= 15 -> a hatch line. (Mutant >= 8 would count A too.)
       HAND: hatch_lines = 1; thin_hole_px = 14 + 15 = 29."""
    obs = _square()
    obs[70, 60:74] = False
    obs[120, 60:75] = False
    r = H.hatch(obs)
    assert r["hatch_lines"] == 1, r
    assert r["thin_hole_px"] == 29, r
    print("test_rv_clip015_harness: B1 hatch area bar boundary OK (14 px not counted, 15 px counted -> 1)")


def test_b2_opening_kernel_hand() -> None:
    """B2 (kills H2: opening 5x5 -> 3x3). One gap 3 px wide x 12 px long: rows 80..91, cols 100..102.
       5x5 opening: a 3 px wide gap cannot hold the 5x5 kernel -> removed -> thin. (3x3 opening: the middle column survives -> not thin.)
       Component area 3 * 12 = 36 >= 15, max bbox side 12 >= 10 -> a hatch line.
       HAND: thin_hole_px = 36; hatch_lines = 1."""
    obs = _square()
    obs[80:92, 100:103] = False
    r = H.hatch(obs)
    assert r["thin_hole_px"] == 36, r
    assert r["hatch_lines"] == 1, r
    print("test_rv_clip015_harness: B2 opening kernel boundary OK (3 px wide gap thin -> 36 px, 1 line)")


def test_b3_disc_strict_bar_hand() -> None:
    """B3 (kills H3: d > 8 -> d >= 8). Two memory points 32 m in front of the chase (z = 32 m is exact in float; at 40 m the F1 point
       came out 7.999999999999998). foot = d * z / fy with d = 8 and d = 8.5.
       HAND: fy * foot / z = 8 * 32 / 32 = 8.0 exactly -> NOT > 8; 8.5 > 8 -> counted. disc share = 100 * 1 / 2 = 50.0 %.
       (Mutant >= 8 would count both -> 100 %.)"""
    chase = chase_pose_preset("far", 960, 540)
    pts, foot = _disc_points(chase, [8.0, 8.5], 32.0)
    z = H.chase_z(pts, chase)
    d = chase.fy * foot / z
    assert d[0] == 8.0, d  # the fixture really sits on the bar
    n, g = H.disc_counts(pts, foot, chase)
    assert (n, g) == (2, 1), (n, g)
    assert round(100.0 * g / n, 3) == 50.0
    print("test_rv_clip015_harness: B3 disc strict bar OK (d exactly 8.0 not counted, 1 of 2 -> 50.0 %)")


def test_b4_smear_seen_tolerance_hand() -> None:
    """B4 (kills H4: seen tolerance rel 5 % -> 10 %). Source camera = chase camera, source depth 10 m everywhere.
       One 10 x 10 memory-fill block drawn at 10.8 m. |dz| = 0.8 m.
       5 % rule: tol = max(0.5, 0.05 * 10.8) = 0.54 m; 0.8 > 0.54 -> not seen; source nearer: 10 < 10.8 - 0.54 = 10.26 -> smear.
       (10 % rule: tol = max(0.5, 0.10 * 10.8) = 1.08 m; 0.8 <= 1.08 -> seen -> not smear.)
       HAND: smear_any = 100."""
    cam = camera_from_angles("main", (0.0, 0.0, 1.0), 0.0, 0.0, 40.0, 320, 180, near_m=0.05, far_m=1e6)
    views = [("main", cam, np.full((180, 320), 10.0, np.float32), np.zeros((180, 320), np.uint8), None)]
    obs = np.zeros((180, 320), bool)
    dep = np.zeros((180, 320), np.float32)
    obs[80:90, 60:70] = True
    dep[80:90, 60:70] = np.float32(10.8)
    assert abs(float(dep[85, 65]) - 10.8) < 1e-6
    _car, anyb = H.smear_masks(cam, obs, dep, views, set(), 100.0)
    assert int(anyb.sum()) == 100, int(anyb.sum())
    print("test_rv_clip015_harness: B4 smear seen-tolerance boundary OK (|dz| 0.8 m at 10.8 m -> 100)")


def test_b6_gap_margin_hand() -> None:
    """B6 (kills H6: gap margin +1 -> +0). Source camera at the chase position, 60 x 80, hfov 60 deg (wider than the far chase),
       flat depth 40 m, tf None. A wider source spreads neighbouring pixels farther apart in the chase, so some same-surface pairs
       fall in the margin band. Pairs counted independently below with plain projection arithmetic (numpy only, not the harness):
       HAND: all 8665 neighbour pairs of visible px are same-surface (flat 40 m). By margin m = spacing - mean diam:
       vertical pairs: 1472 with m > 1, 608 with 0 < m <= 1; horizontal pairs: 1027 with m > 1, 2198 with 0 < m <= 1.
       gap (+1): 1472 + 1027 = 2499 -> gap_pairs = 2499, gap_pct = 100 * 2499 / 8665 = 28.840 %.
       The band 0 < m <= 1 holds 608 + 2198 = 2806 pairs: NOT gaps with +1, gaps with +0 (mutant -> 2499 + 2806 = 5305). gap_pairs > 0."""
    code = H.load_code(ROOT)
    chase = chase_pose_preset("far", 960, 540)
    cam = camera_from_angles("main", (0.0, 0.0, 1.0), 0.0, 0.0, 60.0, 80, 60, near_m=0.05, far_m=1e6)
    d = np.full((60, 80), 40.0, np.float32)
    view = F.SourceFrame(cam=cam, rgb=np.full((60, 80, 3), 100, np.uint8), depth_m=d, keep_mask=np.ones((60, 80), bool), stride=1, labels=None)
    r = H.live_percam_metrics(code, view, None, chase)
    assert r["gap_same_pairs"] == 8665, r
    assert r["gap_pairs"] == 2499 and r["gap_pairs"] > 0, r
    assert r["gap_pct"] == 28.84, r
    print("test_rv_clip015_harness: B6 gap margin boundary OK (2499 of 8665 -> 28.84 %)", r)


def test_b7_connectivity_hand() -> None:
    """B7 (kills H7: connectivity 8 -> 4). A diagonal 1 px staircase of 15 px: (60+i, 60+i) for i = 0..14.
       Each px touches the next only at a corner -> ONE component under 8-connectivity, 15 single-px components under 4-connectivity.
       The staircase is thin (opening removes it). Area 15 >= 15, bbox 15 x 15 -> max side 15 >= 10.
       HAND: hatch_lines = 1; thin_hole_px = 15. (Mutant 4-connectivity: 15 components of area 1 -> 0 lines.)"""
    obs = _square()
    for i in range(15):
        obs[60 + i, 60 + i] = False
    r = H.hatch(obs)
    assert r["hatch_lines"] == 1, r
    assert r["thin_hole_px"] == 15, r
    print("test_rv_clip015_harness: B7 connectivity boundary OK (diagonal staircase -> 1 line)")


# ------------------------------------------------------------------ pinned definitions
def test_p_pinned_definitions() -> None:
    want = dict(disc_share="memory_layer", live_percam="reported_as_live_disc_pct_and_gap_pct", smear="smear_any", hatch="hatch_lines_thin_hole_px",
                layers="hatch_live_percam__disc_smear_memfill_memory_layer", smear_pose="row",
                hatch_frames="tracer_raw_gt_single_cam__bridge_inputs_if_supported__preview_args_preview_only", totals="pooled")
    assert H.PINNED == want, H.PINNED
    assert set(H.OUT_OF_SCOPE) == {"cross_depth_new_px", "stripe"}, H.OUT_OF_SCOPE
    assert H.RSS_TOLERANCE_MB == 50.0
    a = H.aggregate(_INFO, [1, 2], _prev(800.0), _HF, {1: 200.0, 2: 210.0})
    assert a["pinned"] == want and set(a["out_of_scope"]) == {"cross_depth_new_px", "stripe"}
    reported = json.dumps({kk: vv for kk, vv in a.items() if kk != "out_of_scope"})
    tsv_cols = H.tsv_text(a, True).split("\n")[4]
    for k in H.OUT_OF_SCOPE:
        assert f'"{k}"' not in reported, f"out-of-scope metric {k} reported"
        assert k not in tsv_cols, f"out-of-scope metric {k} in the TSV header"
    assert "disc_share_pct" in tsv_cols and "live_disc_pct_side" in tsv_cols
    # P7 pooled totals: live side share is pooled over counts, mem_fill_pct total = sum px / (ticks * 960 * 540)
    tot = a["totals"]["all"]
    assert tot["live_disc_pct_side"] == 1.0 and tot["gap_pct_side"] == 4.0, tot
    assert tot["mem_fill_pct"] == round(100.0 * 1003 / (2 * 960 * 540), 3), tot
    print("test_rv_clip015_harness: P pinned definitions OK", want)


def test_p5_smear_pose_row() -> None:
    """P5: a stale view gets the ROW-pose stale transform (trace.cam_views), not None and not a capture-time pose."""
    import inspect
    assert "trace.py:11-24" in (H.cam_views.__doc__ or "")
    body = inspect.getsource(H.cam_views)
    assert "F.stale_transform(clip.rot[i], clip.pos[i], clip.rot[j], clip.pos[j], clip.ref)" in body and "cap_pose" not in body
    print("test_rv_clip015_harness: P5 smear views use the row pose OK")


# ------------------------------------------------------------------ determinism on real runs
def _have_v2src() -> bool:
    v2 = H.V2SRC
    return (v2 / "clip015" / "state.jsonl").exists() and (v2 / "gt_eval_only" / "repeatR_depth" / "000" / "000146.png").exists()


def test_d_real_runs_deterministic() -> None:
    if not _have_v2src():
        skip_check("real_runs_determinism", f"{H.V2SRC} is absent on this host")
        return
    with tempfile.TemporaryDirectory(prefix="rv015h_test_") as td:
        outs = []
        for k in (1, 2):
            pre = Path(td) / f"run{k}"
            p = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_clip015_harness.py"), "--code", str(ROOT), "--out", str(pre), "--ticks", "146",
                                "--work", str(Path(td) / f"w{k}")], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr[-2000:]
            d = json.loads(pre.with_suffix(".json").read_text())
            outs.append((json.dumps(H._no_rss(d), sort_keys=True, separators=(",", ":")).encode(), H.tsv_text(d, False).encode(),
                         pre.with_name(pre.name + "_frames.tsv").read_bytes(), d))
        (j1, t1, f1, d1), (j2, t2, f2, d2) = outs
        assert j1 == j2, "deterministic json differs between two runs"
        assert t1 == t2, "deterministic tsv differs between two runs"
        assert f1 == f2, "frames tsv differs between two runs"
        r1 = (d1["per_tick"][0]["rss_preview_mb"], d1["per_tick"][0]["rss_hatch_mb"])
        r2 = (d2["per_tick"][0]["rss_preview_mb"], d2["per_tick"][0]["rss_hatch_mb"])
        for a, b in zip(r1, r2):
            assert abs(a - b) <= H.RSS_TOLERANCE_MB, f"peak RSS differs by {abs(a - b):.1f} MB > {H.RSS_TOLERANCE_MB} MB"
        print(f"test_rv_clip015_harness: D two real runs t146 byte-identical (json {len(j1)} B, tsv {len(t1)} B); RSS preview {r1[0]} vs {r2[0]}, hatch {r1[1]} vs {r2[1]} MB, tolerance {H.RSS_TOLERANCE_MB} MB OK")


def main() -> None:
    test_hatch_fixture()
    test_disc_fixture()
    test_smear_fixture()
    test_aggregate_rss_excluded()
    test_deterministic()
    test_f1_disc_share_hand()
    test_f2_hatch_count_hand()
    test_f3_thin_holes_hand()
    test_f4_smear_any_hand()
    test_f5_memory_fill_hand()
    test_f6_live_percam_hand()
    test_p_pinned_definitions()
    test_p5_smear_pose_row()
    test_b1_hatch_area_bar_hand()
    test_b2_opening_kernel_hand()
    test_b3_disc_strict_bar_hand()
    test_b4_smear_seen_tolerance_hand()
    test_b6_gap_margin_hand()
    test_b7_connectivity_hand()
    test_d_real_runs_deterministic()
    print("PASS test_rv_clip015_harness")


if __name__ == "__main__":
    main()
