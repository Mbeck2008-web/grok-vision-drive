#!/usr/bin/env python3
"""clip015 harness metrics (GVD, gvd/rv-clip015-harness). Script-only tool; this pins its metric functions on fixtures with ANALYTIC answers.

H1 hatch(): rect 100x100 with a 1 x 51 px line gap, a 9 x 9 hole and a 1 x 8 px line gap -> 1 hatch line (the 8 px one is under the 15 px area bar),
   thin_hole_px 51 + 8 = 59 (the 9 x 9 hole survives the 5 x 5 opening, so it is not thin), hole 140 px of a 10000 px closure = 1.4 %, obs 9860.
H2 disc_counts(): 6 points at 40 m with drawn diameters 10 / 7.99 / 3 / 40 (clipped to 16) / 8.01 / 1 (floored to 2) -> 3 of 6 are > 8 px.
H3 smear_masks(): source camera == chase camera; drawn px at the true 10 m surface are seen (0), px drawn at 20 m behind that surface are smear_any (100),
   px at 90 m (>= 0.8 x sky dome) are ignored, px drawn at 0.5 m (in front of the surface) are not smear.
H4 aggregate(): totals add up, the pooled disc share is pooled counts, and canonical_md5 / tsv_det_md5 ignore peak RSS while the raw json does not.
H5 the metric functions are deterministic (equal output twice, inputs not mutated); with v2src present, one real clip015 frame gives equal output twice.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import rv_clip015_harness as H  # noqa: E402
from gvd_test_env import skip_check  # noqa: E402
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


def test_aggregate_rss_excluded() -> None:
    def prev(rss):
        return {t: dict(tick=t, disc_sel_pts=1000 * t, disc_gt8_pts=10 * t, disc_share_pct=1.0, mem_fill_px=500 + t, mem_fill_pct=5.0, smear_any_px=7 * t,
                        preview_frame_md5="ab" * 16, rss_mb=rss + t, smear_views=["main"], memory_layer_calls=1, px_memory_metrics=500 + t) for t in (1, 2)}

    hf = [dict(tick=1, cam="pillarL", hatch_lines=3, thin_hole_px=30, hole_pct=1.0, obs_px=100), dict(tick=2, cam="repeatL", hatch_lines=4, thin_hole_px=40, hole_pct=1.0, obs_px=200)]
    info = dict(ref="x", sha="y", preview_args="", v2src="/nowhere")
    a = H.aggregate(info, [1, 2], prev(800.0), hf, {1: 200.0, 2: 210.0})
    b = H.aggregate(info, [1, 2], prev(900.0), hf, {1: 250.0, 2: 260.0})
    tot = a["totals"]["all"]
    assert tot["hatch_lines"] == 7 and tot["thin_hole_px"] == 70 and tot["hatch_obs_px"] == 300 and tot["mem_fill_px"] == 1003 and tot["smear_any_px"] == 21, tot
    assert tot["disc_sel_pts"] == 3000 and tot["disc_gt8_pts"] == 30 and tot["disc_share_pct"] == 1.0, tot
    assert a["canonical_md5"] == b["canonical_md5"] and a["tsv_det_md5"] == b["tsv_det_md5"], "peak RSS leaked into the deterministic md5"
    assert H.tsv_text(a, True) != H.tsv_text(b, True) and a["rss_mb"] != b["rss_mb"]
    c = H.aggregate(info, [1, 2], prev(800.0), [dict(hf[0], hatch_lines=4), hf[1]], {1: 200.0, 2: 210.0})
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
    assert r1 == r2 and r1["obs_px"] > 1000, (r1, r2)
    print("test_rv_clip015_harness: H5 deterministic OK, real frame t146 repeatR twice:", r1)


def main() -> None:
    test_hatch_fixture()
    test_disc_fixture()
    test_smear_fixture()
    test_aggregate_rss_excluded()
    test_deterministic()
    print("PASS test_rv_clip015_harness")


if __name__ == "__main__":
    main()
