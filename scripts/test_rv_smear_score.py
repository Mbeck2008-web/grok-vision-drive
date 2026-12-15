#!/usr/bin/env python3
"""Offline checks for the rv-smear scoring harness (python/viz/rv_smear_score.py + scripts/rv_smear_score.py).

Spec: docs/specs/rv_smear_score/prereg.md (+ rv_smear_fix_spec.md 11:18 / 11:50 amendments). Every expected value below is derived
from the spec on synthetic images with a known answer, NOT from running the implementation.

S1 blockiness: 8x8-block-quantised render scores worse than the smooth render of the same scene; a smooth render scores ~0.
S2 Sobel edge error is exactly 0 on identical images and > 0 on a blocky render.
S3 SSIM: 1.0 on identical, symmetric, low on unrelated noise.
S4 black fill: an S pixel the candidate left undrawn is scored black (worse than drawn, = scoring an explicit black pixel); pixels outside S
   (drawn or not, any colour) never change a metric.
S5 dropping hard (edge) pixels costs: dropping the edge pixels of S scores worse than keeping them.
S6 frozen set: built only from (GT-valid, baseline layer-1); invariant to the candidate; sha256-verified on load (tamper => error).
S7 bootstrap: deterministic with the seed, differs with another seed, B=2000, constant data => zero-width CI, paired CI of identical = [0,0].
S8 eligibility / winner rule from the 11:18 amendment: 19% vs 21% edge improvement, CI-excludes-0, SSIM lower bound -0.01, hole +1 pt,
   latency quiet / loaded, tie rule A' < B < B+A' < C.
S9 frame list: prereg lists (pillarL 17, main 42, all multiples of 5) and refusal of a different tick list.
S10 edge cases: empty S (NOT JUDGED), shape mismatch, no-drawn render, all-black render, single-pixel S.
S11 CLI: exit 0 judged / 2 bad args or sha mismatch or wrong ticks / 3 NOT JUDGED; byte-identical output on a rerun; main row cannot win.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None

H, W = 48, 64


def scene() -> np.ndarray:
    """Smooth GT-like RGB: diagonal ramps (no 8-grid structure, no flat 5x5 patches)."""
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    r = 40 + 2.0 * x + 1.1 * y
    g = 30 + 1.3 * x + 2.2 * y
    b = 90 + 0.7 * x + 0.9 * y + 6.0 * np.sin(x / 3.0)
    return np.clip(np.stack([r, g, b], -1), 0, 255).astype(np.uint8)


def blocky(img: np.ndarray, k: int = 8) -> np.ndarray:
    """Each k x k grid cell painted with the colour of its top-left pixel (a worst-case 8x8 smear)."""
    out = img.copy()
    for y in range(0, H, k):
        for x in range(0, W, k):
            out[y:y + k, x:x + k] = img[y, x]
    return out


FULL = np.ones((H, W), bool)


def main() -> None:
    if cv2 is None:
        skip_check("test_rv_smear_score", "cv2 missing")
        return
    from python.viz import rv_smear_score as C  # noqa: E402

    gt = scene()
    # S1 -----------------------------------------------------------------------------------------------------------
    smooth_b8 = C.block8_score(gt, gt, FULL)
    blk = blocky(gt)
    assert abs(smooth_b8) < 1e-9, smooth_b8
    b8 = C.block8_score(blk, gt, FULL)
    assert b8 > 5.0, b8  # the 8x8 cells jump by ~ 8 * (2.0 + 1.1) per boundary on average: far above the smooth baseline
    assert C.block8_score(blocky(gt, 4), gt, FULL) < b8  # a 4-px cell grid is half-aligned to the 8-grid: strictly less excess
    # hand number: constant cells, GT ramp -> excess(render) = mean boundary jump (non-boundary jump is 0)
    flat = np.zeros((H, W, 3), np.uint8)
    flat[:, :] = (np.arange(W)[None, :, None] // 8 * 10).astype(np.uint8)  # columns jump by exactly 10 at every 8-grid boundary
    black = np.zeros_like(flat)
    assert abs(C.block8_excess(flat, FULL) - 5.0) < 1e-9, C.block8_excess(flat, FULL)  # x: 10 at boundaries, 0 elsewhere; y: 0 -> mean (10+0)/2
    assert C.block8_excess(black, FULL) == 0.0
    # grid-free diagnostic: flat5 sees the blocky render, not the smooth one
    assert C.flat5_share(gt, gt, FULL) == 0.0
    assert C.flat5_share(blk, gt, FULL) > 0.3

    # S2 -----------------------------------------------------------------------------------------------------------
    assert C.edge_error(gt, gt, FULL) == 0.0
    assert C.edge_error(blk, gt, FULL) > 1.0
    # hand number: both images constant -> Sobel 0 everywhere -> error 0 although colours differ
    assert C.edge_error(np.full((H, W, 3), 10, np.uint8), np.full((H, W, 3), 200, np.uint8), FULL) == 0.0
    # hand number: a vertical step 0 -> 100 vs flat GT: interior Sobel-x magnitude = (1+2+1)*100 = 400 on the 2 px next to the step
    step = np.zeros((H, W, 3), np.uint8)
    step[:, W // 2:] = 100
    flatgt = np.zeros_like(step)
    e = C.edge_error(step, flatgt, FULL)
    assert abs(e - 400.0 * 2 / W) < 1e-6, e

    # S3 -----------------------------------------------------------------------------------------------------------
    assert abs(C.ssim_mean(gt, gt, FULL) - 1.0) < 1e-12
    rng = np.random.default_rng(1)
    noise = rng.integers(0, 256, gt.shape, dtype=np.uint8)
    s_ab, s_ba = C.ssim_mean(gt, noise, FULL), C.ssim_mean(noise, gt, FULL)
    assert abs(s_ab - s_ba) < 1e-12 and s_ab < 0.2, (s_ab, s_ba)
    assert C.ssim_mean(blk, gt, FULL) < 1.0 and C.ssim_mean(blk, gt, FULL) > C.ssim_mean(noise, gt, FULL)

    # S4 -----------------------------------------------------------------------------------------------------------
    S = np.zeros((H, W), bool)
    S[8:40, 8:56] = True
    drawn_all = np.ones((H, W), bool)
    miss = drawn_all.copy()
    miss[16:24, 16:32] = False  # 8 x 16 px of S left empty by a candidate
    r_full = gt.copy()
    m_full = C.frame_metrics(r_full, drawn_all, drawn_all, gt, FULL, S)
    m_miss = C.frame_metrics(r_full, miss, miss, gt, FULL, S)
    explicit_black = gt.copy()
    explicit_black[16:24, 16:32] = 0
    m_black = C.frame_metrics(explicit_black, drawn_all, drawn_all, gt, FULL, S)
    assert abs(m_full["ssim"] - 1.0) < 1e-12 and m_full["edge"] == 0.0
    assert m_miss["ssim"] < m_full["ssim"] and m_miss["edge"] > m_full["edge"]
    for k in ("ssim", "edge", "block8", "flat5"):  # undrawn == explicitly black, bit for bit
        assert m_miss[k] == m_black[k], (k, m_miss[k], m_black[k])
    # invariance to anything outside S (colour AND coverage), the metric reads S only
    wild = gt.copy()
    outside = ~S
    wild[outside] = rng.integers(0, 256, (int(outside.sum()), 3), dtype=np.uint8)
    dr_out = drawn_all.copy()
    dr_out[outside & (rng.random((H, W)) < 0.5)] = False
    m_wild = C.frame_metrics(wild, dr_out, dr_out, gt, FULL, S)
    for k in ("ssim", "edge", "block8", "flat5"):
        assert m_wild[k] == m_full[k], (k, m_wild[k], m_full[k])
    # hole %: label-free, over GT-valid (NOT over S); layer-1 vs any layer
    valid = np.zeros((H, W), bool)
    valid[:, :32] = True
    obs = np.zeros((H, W), bool)
    obs[:, :24] = True
    drawn = obs.copy()
    drawn[:, 24:28] = True  # filled by a later layer
    mh = C.frame_metrics(gt, drawn, obs, gt, valid, FULL)
    assert abs(mh["hole_l1"] - 8 / 32) < 1e-12 and abs(mh["hole_any"] - 4 / 32) < 1e-12, mh
    # a drawn mask that misses layer-1 observed px is repaired (observed implies drawn)
    mh2 = C.frame_metrics(gt, np.zeros((H, W), bool), obs, gt, valid, FULL)
    assert mh2["hole_any"] == mh2["hole_l1"]

    # S5 (Skeptic point 2) -----------------------------------------------------------------------------------------
    edgy = gt.copy()
    edgy[:, 30:34] = 255 - edgy[:, 30:34]  # a hard vertical edge band in GT
    Sfull = FULL
    keep = C.frame_metrics(edgy, drawn_all, drawn_all, edgy, FULL, Sfull)
    dropped = drawn_all.copy()
    dropped[:, 30:34] = False  # a candidate that "culls" exactly the hard pixels
    cull = C.frame_metrics(edgy, dropped, dropped, edgy, FULL, Sfull)
    assert cull["ssim"] < keep["ssim"] and cull["edge"] > keep["edge"], (cull, keep)

    # S6 -----------------------------------------------------------------------------------------------------------
    v = np.zeros((H, W), bool)
    v[4:30, 4:30] = True
    o = np.zeros((H, W), bool)
    o[10:40, 10:40] = True
    Sf = C.frozen_set(v, o)
    assert Sf.dtype == bool and (Sf == (v & o)).all() and Sf.sum() == 20 * 20
    import inspect
    assert list(inspect.signature(C.frozen_set).parameters) == ["gt_valid", "baseline_observed"], "S may depend on GT + baseline only"
    tmp = Path(tempfile.mkdtemp(prefix="smear_t_"))
    try:
        fr = tmp / "frozen"
        C.save_frozen(fr, {("pillarL", 15): Sf, ("pillarL", 50): ~Sf})
        loaded = C.load_frozen(fr, "pillarL", [15, 50])
        assert (loaded[15] == Sf).all() and (loaded[50] == ~Sf).all()
        man = json.loads((fr / "frozen_manifest.json").read_text())
        assert man["pillarL"]["15"]["px"] == 400
        # score two very different candidates against the SAME loaded set: S never moves
        for cand in (np.zeros((H, W, 3), np.uint8), gt):
            again = C.load_frozen(fr, "pillarL", [15, 50])
            assert (again[15] == Sf).all()
        # tamper: flip one pixel of a mask file -> sha mismatch -> error
        p = fr / "pillarL_t000015.png"
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        a[0, 0] = 255 - a[0, 0]
        cv2.imwrite(str(p), a)
        try:
            C.load_frozen(fr, "pillarL", [15, 50])
            raise AssertionError("tampered mask accepted")
        except C.FrozenSetError:
            pass
        try:
            C.load_frozen(fr, "pillarL", [15, 51])
            raise AssertionError("missing tick accepted")
        except C.FrozenSetError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S7 -----------------------------------------------------------------------------------------------------------
    assert C.BOOT_B == 2000 and C.BOOT_SEED == 20261215
    x = np.array([0.2, 0.5, 0.1, 0.9, 0.4, 0.3, 0.7])
    a1, a2 = C.bootstrap_ci(x), C.bootstrap_ci(x)
    assert a1 == a2
    xl = np.random.default_rng(3).normal(0, 1, 40)  # 7 discrete values can give coincident percentiles; 40 continuous values cannot
    assert C.bootstrap_ci(xl, seed=7) != C.bootstrap_ci(xl) and not (C.boot_indices(7, seed=7) == C.boot_indices(7)).all()
    lo, hi = a1["ci"]
    assert lo <= a1["mean"] <= hi and abs(a1["mean"] - x.mean()) < 1e-15
    assert C.bootstrap_ci(np.full(9, 0.25))["ci"] == (0.25, 0.25)
    pd = C.paired_ci(x, x)  # identical series: delta 0 in every resample
    assert pd["mean"] == 0.0 and pd["ci"] == (0.0, 0.0)
    idx1, idx2 = C.boot_indices(7), C.boot_indices(7)
    assert idx1.shape == (2000, 7) and (idx1 == idx2).all() and idx1.min() >= 0 and idx1.max() < 7
    # relative improvement: 1 - cand/base, resampled together (same frames)
    base = np.array([10.0, 10.0, 10.0, 10.0, 10.0])
    cand = np.array([5.0, 5.0, 5.0, 5.0, 5.0])
    ri = C.rel_improvement_ci(base, cand)
    assert ri["mean"] == 0.5 and ri["ci"] == (0.5, 0.5)

    # S8 -----------------------------------------------------------------------------------------------------------
    n = 17
    r0 = np.random.default_rng(5)
    base_f = {"edge": 20.0 + r0.normal(0, 0.5, n), "ssim": 0.60 + r0.normal(0, 0.01, n), "hole_l1": 0.05 + r0.normal(0, 0.002, n)}

    def cand_f(edge_factor=0.7, dssim=0.0, dhole=0.0):
        r = np.random.default_rng(6)
        return {"edge": base_f["edge"] * edge_factor + r.normal(0, 0.05, n), "ssim": base_f["ssim"] + dssim + r.normal(0, 0.001, n),
                "hole_l1": base_f["hole_l1"] + dhole + r.normal(0, 0.0005, n)}

    quiet = {"median_s": 1.2, "load_start": 0.5, "load_end": 0.7}
    loaded_ = {"median_s": 1.2, "load_start": 9.0, "load_end": 9.0}
    slow = {"median_s": 1.6, "load_start": 0.5, "load_end": 0.7}
    assert C.assess(base_f, cand_f(0.70), quiet)["status"] == "eligible"
    assert C.assess(base_f, cand_f(0.79), quiet)["status"] == "eligible"  # 21% >= the 20% bar
    assert C.assess(base_f, cand_f(0.81), quiet)["status"] == "ineligible"  # 19%
    a_ssim = C.assess(base_f, cand_f(0.70, dssim=-0.02), quiet)
    assert a_ssim["status"] == "ineligible" and a_ssim["gates"]["ssim"]["pass"] is False
    assert C.assess(base_f, cand_f(0.70, dssim=-0.002), quiet)["gates"]["ssim"]["pass"] is True
    assert C.assess(base_f, cand_f(0.70, dhole=0.015), quiet)["status"] == "ineligible"  # +1.5 pt
    assert C.assess(base_f, cand_f(0.70, dhole=0.009), quiet)["gates"]["hole"]["pass"] is True  # +0.9 pt
    assert C.assess(base_f, cand_f(0.70), slow)["status"] == "ineligible"
    pend = C.assess(base_f, cand_f(0.70), loaded_)
    assert pend["status"] == "pending-latency" and pend["gates"]["latency"]["pass"] is None
    # hand-built: base edge 10 on every frame; candidate 5.5 on 16 frames and 40 on one: point improvement = 1 - 7.53/10 = 24.7% (>= 20%),
    # but a resample drawing the 40 frame 3+ times (P = 7.9% for Bin(17, 1/17)) has mean >= 10, so the CI lower bound is <= 0
    nb_base = {**base_f, "edge": np.full(n, 10.0)}
    nb_cand = {**cand_f(0.7), "edge": np.array([5.5] * 16 + [40.0])}
    nb = C.assess(nb_base, nb_cand, quiet)
    assert abs(nb["gates"]["edge"]["rel_improvement"]["mean"] - (1 - (5.5 * 16 + 40) / 17 / 10)) < 1e-12 and nb["gates"]["edge"]["rel_improvement"]["mean"] > 0.2
    assert nb["gates"]["edge"]["rel_improvement"]["ci"][0] <= 0 and nb["gates"]["edge"]["pass"] is False  # point >= 20% but CI includes 0

    # tie rule: A' < B < B+A' < C by simplicity
    order = ["A'", "B", "B+A'", "C"]

    def entry(edge, **kw):
        c = {**cand_f(0.7, **kw), "edge": edge}
        return {"assessment": C.assess(base_f, c, quiet), "frames": c}

    a_edge = base_f["edge"] * 0.7
    clear = {"A'": entry(a_edge), "C": entry(a_edge - 5.0)}  # C is better on EVERY frame by 5: paired CI of the difference excludes 0
    assert clear["A'"]["assessment"]["status"] == "eligible" and clear["C"]["assessment"]["status"] == "eligible"
    assert C.pick_winner(clear, order, base_f)["winner"] == "C"
    wiggle = np.where(np.arange(n) % 2 == 0, -0.5, 0.5)  # 9 frames -0.5, 8 frames +0.5: C better by 0.03 on average, CI spans 0
    tied = {"A'": entry(a_edge), "C": entry(a_edge + wiggle)}
    assert tied["C"]["frames"]["edge"].mean() < tied["A'"]["frames"]["edge"].mean()  # C is nominally the best, so only the tie rule can pick A'
    assert C.pick_winner(tied, order, base_f)["winner"] == "A'"
    none_ok = {"A'": entry(base_f["edge"] * 0.95), "B": entry(base_f["edge"] * 0.9)}
    assert C.pick_winner(none_ok, order, base_f)["winner"] is None
    prov = {"A'": {"assessment": pend, "frames": cand_f(0.7)}}
    pw = C.pick_winner(prov, order, base_f)
    assert pw["winner"] is None and pw["provisional"] == "A'"

    # S9 -----------------------------------------------------------------------------------------------------------
    assert len(C.FRAMES["pillarL"]) == 17 and len(C.FRAMES["main"]) == 42
    assert all(t % 5 == 0 for k in C.FRAMES for t in C.FRAMES[k]) and C.FRAMES["pillarL"][0] == 15 and C.FRAMES["main"][-1] == 205
    C.check_ticks("pillarL", list(C.FRAMES["pillarL"]))
    for bad in (C.FRAMES["pillarL"][:-1], C.FRAMES["pillarL"] + [210], list(reversed(C.FRAMES["pillarL"]))[:5]):
        try:
            C.check_ticks("pillarL", bad)
            raise AssertionError("wrong tick list accepted")
        except ValueError:
            pass

    # S10 ----------------------------------------------------------------------------------------------------------
    empty = np.zeros((H, W), bool)
    me = C.frame_metrics(gt, drawn_all, drawn_all, gt, FULL, empty)
    assert me["n_S"] == 0 and me["ssim"] is None and me["edge"] is None  # NOT JUDGED for that frame, never 0 / 1
    try:
        C.frame_metrics(gt[:-1], drawn_all, drawn_all, gt, FULL, FULL)
        raise AssertionError("shape mismatch accepted")
    except ValueError:
        pass
    nothing = C.frame_metrics(gt, np.zeros((H, W), bool), np.zeros((H, W), bool), gt, FULL, FULL)  # candidate drew nothing
    allblack = C.frame_metrics(np.zeros_like(gt), drawn_all, drawn_all, gt, FULL, FULL)
    assert nothing["ssim"] == allblack["ssim"] and nothing["edge"] == allblack["edge"] and nothing["ssim"] < 0.5
    one = np.zeros((H, W), bool)
    one[20, 20] = True
    m1 = C.frame_metrics(gt, drawn_all, drawn_all, gt, FULL, one)  # single-pixel S: no 8-grid pairs inside S -> block8 undefined, not 0
    assert m1["n_S"] == 1 and m1["ssim"] == 1.0 and m1["block8"] is None
    # NaN / garbage never leaks: summary of frames with None entries excludes them and counts them
    sm = C.summarize_metric([{"ssim": 0.5}, {"ssim": None}, {"ssim": 0.7}], "ssim")
    assert sm["n"] == 2 and sm["n_not_judged"] == 1 and abs(sm["mean"] - 0.6) < 1e-12
    assert C.summarize_metric([{"ssim": None}], "ssim")["mean"] is None

    # S12 (mutation-driven additions; every expected value is derived independently of the implementation) ----------------------
    # gray = BT.601 luma
    px = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    assert np.allclose(C.gray(px)[0], [76.245, 149.685, 29.07], atol=1e-9)
    # SSIM of two flat images is the luminance term only: (2*a*b + c1) / (a^2 + b^2 + c1), c1 = (0.01 * 255)^2; structure term = c2 / c2 = 1
    fa, fb = np.full((H, W, 3), 100, np.uint8), np.full((H, W, 3), 50, np.uint8)
    c1 = (0.01 * 255) ** 2
    assert abs(C.ssim_mean(fa, fb, FULL) - (2 * 100 * 50 + c1) / (100 ** 2 + 50 ** 2 + c1)) < 1e-12
    # SSIM map against an independent Gaussian (scipy, 11x11 window = radius 5 at sigma 1.5), compared away from the borders
    try:
        from scipy.ndimage import gaussian_filter
    except ImportError:  # pragma: no cover
        gaussian_filter = None
    if gaussian_filter is not None:
        ga, gb = C.gray(gt), C.gray(np.clip(gt.astype(np.int16) + rng.integers(-25, 26, gt.shape), 0, 255).astype(np.uint8))
        g = lambda z: gaussian_filter(z, 1.5, truncate=5 / 1.5, mode="reflect")  # noqa: E731
        ma, mb = g(ga), g(gb)
        va, vb, cab = g(ga * ga) - ma * ma, g(gb * gb) - mb * mb, g(ga * gb) - ma * mb
        k1, k2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        ref = ((2 * ma * mb + k1) * (2 * cab + k2)) / ((ma * ma + mb * mb + k1) * (va + vb + k2))
        mine = C.ssim_map(ga, gb)
        assert np.abs(mine[6:-6, 6:-6] - ref[6:-6, 6:-6]).max() < 1e-9
        Sin = np.zeros((H, W), bool)
        Sin[8:40, 8:56] = True
        noisy = np.clip(gt.astype(np.int16) + rng.integers(-25, 26, gt.shape), 0, 255).astype(np.uint8)
        # ssim_mean restricts both images to S first, so compare to the independent map of the restricted images, averaged over S
        ra, rb = C.gray(C.restrict(gt, Sin)), C.gray(C.restrict(noisy, Sin))
        ma, mb = g(ra), g(rb)
        va, vb, cab = g(ra * ra) - ma * ma, g(rb * rb) - mb * mb, g(ra * rb) - ma * mb
        ref2 = ((2 * ma * mb + k1) * (2 * cab + k2)) / ((ma * ma + mb * mb + k1) * (va + vb + k2))
        assert abs(C.ssim_mean(noisy, gt, Sin) - ref2[Sin].mean()) < 1e-9
    # edge error is a mean OVER S: step 0 -> 100 inside S = columns 20..43 -> Sobel magnitude 400 on columns 31, 32 (up) and 43 (down; col 44 is outside S)
    Sc = np.zeros((H, W), bool)
    Sc[:, 20:44] = True
    assert abs(C.edge_error(step, flatgt, Sc) - 3 * 400.0 / 24) < 1e-9
    # flat5 needs ALL channels constant: R constant everywhere, G/B vary -> not flat
    rconst = gt.copy()
    rconst[..., 0] = 7
    assert C.flat5_share(rconst, gt, FULL) == 0.0
    # frozen set: a pixel MOVED (same px count) and a manifest px edit are both caught (sha and px checked separately)
    tmp2 = Path(tempfile.mkdtemp(prefix="smear_f_"))
    try:
        Sx = np.zeros((H, W), bool)
        Sx[10:20, 10:20] = True
        C.save_frozen(tmp2, {("main", 5): Sx})
        pf = tmp2 / "main_t000005.png"
        z = cv2.imread(str(pf), cv2.IMREAD_UNCHANGED)
        z[10, 10], z[30, 30] = 0, 255
        cv2.imwrite(str(pf), z)
        try:
            C.load_frozen(tmp2, "main", [5])
            raise AssertionError("moved pixel accepted")
        except C.FrozenSetError:
            pass
        C.save_frozen(tmp2, {("main", 5): Sx})
        mpth = tmp2 / "frozen_manifest.json"
        mj = json.loads(mpth.read_text())
        mj["main"]["5"]["px"] += 1
        mpth.write_text(json.dumps(mj))
        try:
            C.load_frozen(tmp2, "main", [5])
            raise AssertionError("edited px count accepted")
        except C.FrozenSetError:
            pass
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)
    # SSIM gate reads the CI lower bound, not the mean: 1 frame in 17 loses 0.1 -> mean -0.0059 (>= -0.01) but the CI reaches below -0.01
    spiky = {**cand_f(0.7), "ssim": base_f["ssim"] + np.array([0.0] * 16 + [-0.1])}
    sp = C.assess(base_f, spiky, quiet)
    assert sp["gates"]["ssim"]["delta"]["mean"] > -0.01 and sp["gates"]["ssim"]["delta"]["ci"][0] < -0.01 and sp["gates"]["ssim"]["pass"] is False
    # a NaN metric never enters a summary
    sn = C.summarize_metric([{"ssim": float("nan")}, {"ssim": 0.5}], "ssim")
    assert sn["n"] == 1 and sn["n_not_judged"] == 1 and sn["mean"] == 0.5

    # S11 ----------------------------------------------------------------------------------------------------------
    import rv_smear_score as CLI  # noqa: E402  (scripts/rv_smear_score.py, the CLI)

    tmp = Path(tempfile.mkdtemp(prefix="smear_cli_"))
    try:
        ticks = [15, 50, 65]
        gtd, frd, base_d, cand_d = tmp / "gt", tmp / "frozen", tmp / "base", tmp / "cand"
        Sm = np.zeros((H, W), bool)
        Sm[6:42, 6:58] = True
        frozen = {}
        for t in ticks:
            frozen[("pillarL", t)] = Sm
            d = gtd / "pillarL"
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / f"t{t:06d}_valid.png"), np.where(FULL, 255, 0).astype(np.uint8))
        C.save_frozen(frd, frozen)

        def write_render(root, img, drawn, obs, s_med):
            for t in ticks:
                d = root / "pillarL"
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(d / f"t{t:06d}_drawn.png"), np.where(drawn, 255, 0).astype(np.uint8))
                cv2.imwrite(str(d / f"t{t:06d}_obs.png"), np.where(obs, 255, 0).astype(np.uint8))
            (root / "render_meta.json").write_text(json.dumps({
                "cam": "pillarL", "ticks": ticks, "render_s": {str(t): s_med for t in ticks}, "load_start": 0.4, "load_end": 0.6,
                "head": "test", "flags": []}))

        write_render(base_d, blocky(gt, 6), FULL, FULL, 1.0)  # "baseline": blocky
        write_render(cand_d, gt, FULL, FULL, 1.0)  # "candidate": perfect
        argv = ["--gt", str(gtd), "--frozen", str(frd), "--exploratory-ticks"]
        rc = CLI.main(["score", "--renders", str(base_d), "--out", str(tmp / "base.json"), *argv])
        assert rc == 0, rc
        rc = CLI.main(["score", "--renders", str(cand_d), "--out", str(tmp / "cand.json"), *argv])
        assert rc == 0
        b = json.loads((tmp / "base.json").read_text())
        c = json.loads((tmp / "cand.json").read_text())
        assert b["summary"]["ssim"]["mean"] < c["summary"]["ssim"]["mean"] == 1.0 and c["summary"]["edge"]["mean"] == 0.0
        assert b["label"].startswith("NOT AC")  # non-prereg ticks are stamped
        # deterministic: rerun => byte-identical file
        first = (tmp / "cand.json").read_bytes()
        CLI.main(["score", "--renders", str(cand_d), "--out", str(tmp / "cand2.json"), *argv])
        assert (tmp / "cand2.json").read_bytes() == first
        # wrong ticks without --exploratory-ticks: exit 2
        assert CLI.main(["score", "--renders", str(cand_d), "--out", str(tmp / "x.json"), "--gt", str(gtd), "--frozen", str(frd)]) == 2
        # tampered frozen mask: exit 2
        pm = frd / "pillarL_t000015.png"
        z = cv2.imread(str(pm), cv2.IMREAD_UNCHANGED)
        z[0, 0] = 255
        cv2.imwrite(str(pm), z)
        assert CLI.main(["score", "--renders", str(cand_d), "--out", str(tmp / "y.json"), *argv]) == 2
        z[0, 0] = 0
        cv2.imwrite(str(pm), z)
        # missing GT => NOT JUDGED (exit 3), never a number
        (gtd / "pillarL" / "t000050_rgb.png").unlink()
        assert CLI.main(["score", "--renders", str(cand_d), "--out", str(tmp / "z.json"), *argv]) == 3
        assert json.loads((tmp / "z.json").read_text())["verdict"].startswith("NOT JUDGED")
        # winner: compare writes eligibility; the main row can never win
        cv2.imwrite(str(gtd / "pillarL" / "t000050_rgb.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
        CLI.main(["score", "--renders", str(base_d), "--out", str(tmp / "base.json"), *argv])
        CLI.main(["score", "--renders", str(cand_d), "--out", str(tmp / "cand.json"), *argv])
        rc = CLI.main(["compare", "--base", str(tmp / "base.json"), "--cand", "A'=" + str(tmp / "cand.json"), "--out", str(tmp / "cmp.json")])
        assert rc == 0
        cmp_ = json.loads((tmp / "cmp.json").read_text())
        assert cmp_["candidates"]["A'"]["assessment"]["gates"]["edge"]["rel_improvement"]["mean"] == 1.0
        assert cmp_["decision"]["winner"] == "A'" and cmp_["decision"]["row"] == "pillarL"
        # the main (secondary) row never wins, and a main row that contradicts raises the flag instead of a winner
        for nm in ("base", "cand"):
            j = json.loads((tmp / f"{nm}.json").read_text())
            j["cam"] = "main"
            (tmp / f"{nm}_main.json").write_text(json.dumps(j))
        rc = CLI.main(["compare", "--base", str(tmp / "base_main.json"), "--cand", "A'=" + str(tmp / "cand_main.json"), "--out", str(tmp / "cmp_main.json")])
        cm = json.loads((tmp / "cmp_main.json").read_text())
        assert rc == 0 and cm["decision"]["winner"] is None and cm["decision"]["row"] == "main" and "secondary" in cm["decision"]["note"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_smear_score: OK")


if __name__ == "__main__":
    main()


def test_rv_smear_score() -> None:
    main()
