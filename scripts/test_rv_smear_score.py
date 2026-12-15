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
S6 scored sets (GATED = GT-valid only, REPORTED = GT-valid x baseline-observed); frozen masks sha256-verified on load.
S7 paired circular moving-block bootstrap (3.0 s blocks, B=2000, seed 20261215): block length, wrap, determinism, ratio-of-sums, zero-width CI.
S8 eligibility / winner rule (11:18 amendment + Breaker prereg s6) on pooled sums, NOT JUDGED below 10 blocks / 15 pillarL / 35 main frames.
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

    # S6 ----------------------------------------------------------------------------------------------------------
    # scored sets: GATED row = every GT-valid px (empty = black); REPORTED row = GT-valid AND baseline-observed (GVD ruling 12:31). No candidate input.
    import inspect
    v = np.zeros((H, W), bool)
    v[4:30, 4:30] = True
    o = np.zeros((H, W), bool)
    o[10:40, 10:40] = True
    assert (C.scored_set(v, o, C.ROW_GATED) == v).all() and C.scored_set(v, o, C.ROW_GATED).sum() == 26 * 26
    rep = C.scored_set(v, o, C.ROW_REPORTED)
    assert (rep == (v & o)).all() and rep.sum() == 20 * 20
    assert list(inspect.signature(C.scored_set).parameters) == ["gt_valid", "baseline_observed", "row"], "a set may depend on GT + baseline only"
    assert C.ROWS == ("gt_valid", "gt_valid_x_baseline_observed")
    try:
        C.scored_set(v, o, "candidate_observed")
        raise AssertionError("unknown row accepted")
    except ValueError:
        pass
    tmp = Path(tempfile.mkdtemp(prefix="smear_t_"))
    try:
        fr = tmp / "frozen"
        C.save_frozen(fr, {("pillarL", 15): v, ("pillarL", 50): ~v})
        C.save_frozen(fr, {("pillarL", 15): o}, kind="BO_layer1")
        loaded = C.load_frozen(fr, "pillarL", [15, 50])
        assert (loaded[15] == v).all() and (loaded[50] == ~v).all()
        assert (C.load_frozen(fr, "pillarL", [15], kind="BO_layer1")[15] == o).all()  # kinds do not mix
        man = json.loads((fr / "frozen_manifest.json").read_text())
        assert man["G"]["pillarL"]["15"]["px"] == 676 and man["BO_layer1"]["pillarL"]["15"]["px"] == 900
        p = fr / "G_pillarL_t000015.png"
        a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        a[0, 0] = 255 - a[0, 0]
        cv2.imwrite(str(p), a)
        try:
            C.load_frozen(fr, "pillarL", [15, 50])
            raise AssertionError("tampered mask accepted")
        except C.FrozenSetError:
            pass
        for bad in ([15, 51],):
            try:
                C.load_frozen(fr, "pillarL", bad)
                raise AssertionError("missing tick accepted")
            except C.FrozenSetError:
                pass
        try:
            C.load_frozen(fr, "main", [15])
            raise AssertionError("missing cam accepted")
        except C.FrozenSetError:
            pass
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S7 ----------------------------------------------------------------------------------------------------------
    # paired circular moving-block bootstrap, 3.0 s blocks, B = 2000, seed 20261215 (Breaker prereg s5)
    assert C.BOOT_B == 2000 and C.BOOT_SEED == 20261215 and C.BLOCK_S == 3.0
    times = 100.0 + 1.015 * np.arange(42)
    assert C.slot_block_len(times) == 3 and C.slot_block_len(0.2 * np.arange(40)) == 15  # round(3 / 1.015) = 3, round(3 / 0.2) = 15
    assert C.slot_block_len([5.0]) == 1 and C.slot_block_len([5.0, 5.0]) == 1 and C.slot_block_len([]) == 1
    assert C.effective_blocks(42, 3) == 14 and C.effective_blocks(17, 2) == 8 and C.effective_blocks(0, 3) == 0 and C.effective_blocks(2, 5) == 1
    idx = C.block_indices(42, 3)
    assert idx.shape == (2000, 42) and idx.min() >= 0 and idx.max() < 42
    inblock = np.arange(41) % 3 != 2  # positions 0,1 of each 3-slot block continue the block, position 2 starts the next
    assert (((idx[:, 1:] - idx[:, :-1]) % 42)[:, inblock] == 1).all()  # circular runs of consecutive slots
    assert ((idx[:, :-1] == 41) & (idx[:, 1:] == 0))[:, inblock].any()  # a block that runs past the end wraps to slot 0
    assert (idx == C.block_indices(42, 3)).all() and not (idx == C.block_indices(42, 3, seed=7)).all()
    assert C.block_indices(10, 4, B=5).shape == (5, 10)  # ceil(10 / 4) = 3 blocks trimmed to n
    assert not (((C.block_indices(42, 1)[:, 1:] - C.block_indices(42, 1)[:, :-1]) % 42) == 1).all()  # L = 1 is iid
    plan = C.make_plan(times)
    assert plan["L"] == 3 and plan["eff_blocks"] == 14 and plan["n_slots"] == 42 and plan["idx"].shape == (2000, 42) and abs(plan["median_dt_s"] - 1.015) < 1e-9
    # ratio of sums, NOT mean of per-frame means: (200 + 300) / (100 + 300) = 1.25 (per-frame means would average to 1.5)
    assert C._point_ratio(np.array([200.0, 300.0]), np.array([100.0, 300.0])) == 1.25 and C._point_ratio([1.0], [0.0]) is None

    def mkpool(edge, ssim, hole, dS, dG, nP=17, nM=42):
        return {"edge_num": dS * edge, "ssim_num": dS * ssim, "hole_num": dG * hole, "den_S": dS, "den_G": dG, "n_pillarL": nP, "n_main": nM}

    ns = 42
    dS, dG = np.full(ns, 20000.0), np.full(ns, 100000.0)
    cst = mkpool(np.full(ns, 5.0), np.full(ns, 0.5), np.full(ns, 0.1), dS * np.arange(1, ns + 1), dG)
    sc = C.stat_ci(cst, "edge", plan)
    assert sc["point"] == 5.0 and sc["ci"] == (5.0, 5.0)  # constant ratio: zero-width CI whatever the weights
    same = C.delta_ci(cst, cst, "edge", plan)
    assert same["point"] == 0.0 and same["ci"] == (0.0, 0.0) and C.rel_improvement(cst, cst, "edge", plan)["point"] == 0.0
    ri = C.rel_improvement(cst, mkpool(np.full(ns, 2.5), np.full(ns, 0.5), np.full(ns, 0.1), dS * np.arange(1, ns + 1), dG), "edge", plan)
    assert ri["point"] == 0.5 and ri["ci"] == (0.5, 0.5) and ri["diff_point"] == 2.5 and ri["diff_ci"] == (2.5, 2.5)

    # S8 ----------------------------------------------------------------------------------------------------------
    # eligibility / winner (spec 11:18 + Breaker prereg s6), on pooled per-slot sums with hand-built series
    rg = np.random.default_rng(5)
    base_e, base_s, base_h = 20 + rg.normal(0, 0.5, ns), 0.60 + rg.normal(0, 0.01, ns), 0.05 + rg.normal(0, 0.002, ns)
    alt = np.where(np.arange(ns) % 2 == 0, 1.0, -1.0)  # zero-mean +-1 alternation (42 slots): shifts spread, not the mean
    base = mkpool(base_e, base_s, base_h, dS, dG)

    def cand(edge_factor=0.7, dssim=0.0, dhole=0.0, hole_noise=0.0, edge=None):
        e = base_e * edge_factor if edge is None else edge
        return mkpool(e, base_s + dssim, base_h + dhole + hole_noise * alt, dS, dG)

    quiet = {"median_s": 1.2, "load_start": 0.5, "load_end": 0.7}
    assert C.assess(base, cand(0.70), plan, quiet)["status"] == "eligible"
    assert C.assess(base, cand(0.79), plan, quiet)["status"] == "eligible"  # 21% >= the 20% bar
    assert C.assess(base, cand(0.81), plan, quiet)["status"] == "ineligible"  # 19%
    assert C.assess(base, cand(0.70, dssim=-0.02), plan, quiet)["gates"]["ssim"]["pass"] is False
    assert C.assess(base, cand(0.70, dssim=-0.002), plan, quiet)["gates"]["ssim"]["pass"] is True
    assert C.assess(base, cand(0.70, dhole=0.015), plan, quiet)["gates"]["hole"]["pass"] is False  # +1.5 pt
    h_hi = C.assess(base, cand(0.70, dhole=0.009, hole_noise=0.01), plan, quiet)["gates"]["hole"]
    assert h_hi["delta"]["point"] <= 0.01 and h_hi["delta"]["ci"][1] > 0.01 and h_hi["pass"] is False  # point <= 1 pt but the CI upper bound is the bar
    assert C.assess(base, cand(0.70, dhole=0.005, hole_noise=0.01), plan, quiet)["gates"]["hole"]["pass"] is True
    # SSIM gate reads the CI lower bound, not the point: one slot loses 0.3 -> point -0.0071 (>= -0.01) but a resample hits it twice
    spiky = mkpool(base_e * 0.7, base_s + np.array([0.0] * 41 + [-0.3]), base_h, dS, dG)
    sp = C.assess(base, spiky, plan, quiet)["gates"]["ssim"]
    assert sp["delta"]["point"] > -0.01 and sp["delta"]["ci"][0] < -0.01 and sp["pass"] is False
    # edge gate: point >= 20% is not enough, the CI of (E_base - E_cand) must exclude 0. base 10 everywhere; cand 5.5 on 41 slots and 100 on one:
    # point = 1 - (41*5.5 + 100)/42/10 = 22.5%; a resample hitting the spike twice has mean >= 10 (P ~ 0.26) so the CI reaches 0
    b10 = mkpool(np.full(ns, 10.0), base_s, base_h, dS, dG)
    spike = mkpool(np.array([5.5] * 41 + [100.0]), base_s, base_h, dS, dG)
    ge = C.assess(b10, spike, plan, quiet)["gates"]["edge"]
    assert abs(ge["rel_improvement"]["point"] - (1 - (41 * 5.5 + 100) / 42 / 10)) < 1e-12 and ge["rel_improvement"]["point"] > 0.2
    assert ge["rel_improvement"]["diff_ci"][0] <= 0 and ge["pass"] is False
    # latency: measured on a quiet box only (1-min load <= 6)
    assert C.assess(base, cand(0.70), plan, {"median_s": 1.6, "load_start": 0.5, "load_end": 0.7})["status"] == "ineligible"
    assert C.assess(base, cand(0.70), plan, {"median_s": 1.2, "load_start": 5.9, "load_end": 6.0})["status"] == "eligible"
    pend = C.assess(base, cand(0.70), plan, {"median_s": 1.2, "load_start": 9.0, "load_end": 9.0})
    assert pend["status"] == "pending-latency" and pend["gates"]["latency"]["pass"] is None
    assert C.assess(base, cand(0.70), plan, None)["status"] == "pending-latency"
    # NOT JUDGED: < 10 effective blocks, < 15 pillarL frames, < 35 main frames (a status, never a pass/fail)
    short = C.make_plan(times[:27])  # 27 slots, L = 3 -> 9 blocks
    assert short["eff_blocks"] == 9 and C.assess(base, cand(0.7), short, quiet)["status"] == "not-judged"
    assert C.assess({**base, "n_pillarL": 14}, cand(0.7), plan, quiet)["status"] == "not-judged"
    assert C.assess({**base, "n_main": 34}, cand(0.7), plan, quiet)["status"] == "not-judged"
    ten = C.make_plan(times[:30])  # exactly 10 effective blocks is enough (the bar is >= 10)
    assert ten["eff_blocks"] == 10 and C.assess(base, cand(0.7), ten, quiet)["status"] != "not-judged"
    assert C.assess(base, cand(0.70), plan, {**quiet, "load_end": 9.0})["status"] == "pending-latency"  # load must be quiet at the END too
    assert C.assess(base, cand(0.70), plan, {**quiet, "load_start": 9.0})["status"] == "pending-latency"
    skew = list(map(float, range(20))) + [200.0 + i for i in range(20)]  # one huge gap: the MEDIAN gap (1 s) sets L, not the mean
    assert C.make_plan(skew)["L"] == 3
    dd = C.delta_ci(mkpool(np.full(ns, 5.0), np.full(ns, 0.5), np.full(ns, 0.1), dS, dG), mkpool(np.full(ns, 5.0), np.full(ns, 0.6), np.full(ns, 0.1), dS, dG), "ssim", plan)
    assert abs(dd["point"] - 0.1) < 1e-9  # delta = candidate - base
    rng = np.random.default_rng(3)
    gt5 = rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)
    r5 = gt5.copy()
    r5[:, :20] = 0  # flat only on the left half
    Sr = np.zeros((40, 40), bool)
    Sr[:, 24:] = True
    Sl = np.zeros((40, 40), bool)
    Sl[:, :16] = True
    assert C.flat5_share(r5, gt5, Sr) == 0.0 and C.flat5_share(r5, gt5, Sl) > 0.5  # restricted to S, not the whole frame
    assert C.assess({**base, "n_pillarL": 15, "n_main": 35}, cand(0.7), plan, quiet)["status"] == "eligible"
    ok_plan = {"eff_blocks": 12}
    assert C.judged({"n_pillarL": 0, "n_main": 40}, ok_plan, ("main",))[0] and not C.judged({"n_pillarL": 0, "n_main": 34}, ok_plan, ("main",))[0]
    assert C.judged({"n_pillarL": 15, "n_main": 0}, ok_plan, ("pillarL",))[0] and not C.judged({"n_pillarL": 0, "n_main": 40}, ok_plan)[0]  # pooled still needs both
    assert "NOT JUDGED" in C.assess({**base, "n_main": 34}, cand(0.7), plan, quiet)["reason"]
    # winner: best two by E; if the paired CI of their difference includes 0 the simpler wins (A' < B < B+A' < C)
    order = ["A'", "B", "B+A'", "C"]

    def entry(edge):
        p = cand(edge=edge)
        return {"assessment": C.assess(base, p, plan, quiet), "pool": p}

    a_edge = base_e * 0.7
    clear = {"A'": entry(a_edge), "C": entry(a_edge - 5.0)}  # C is better on EVERY slot by 5: paired CI excludes 0
    assert clear["A'"]["assessment"]["status"] == "eligible" and clear["C"]["assessment"]["status"] == "eligible"
    assert C.pick_winner(clear, order, plan)["winner"] == "C"
    wig = np.where(np.arange(ns) < 22, -0.5, 0.5)  # 22 slots -0.5, 20 slots +0.5: C better by 0.024 on average, CI spans 0
    tied = {"A'": entry(a_edge), "C": entry(a_edge + wig)}
    assert tied["C"]["pool"]["edge_num"].sum() < tied["A'"]["pool"]["edge_num"].sum()  # C is nominally best: only the tie rule can pick A'
    assert C.pick_winner(tied, order, plan)["winner"] == "A'"
    third = {"A'": entry(a_edge + 3.0), "B": entry(a_edge), "C": entry(a_edge - 0.0001 * alt)}  # best two are B and C (A' is clearly worse)
    assert C.pick_winner(third, order, plan)["winner"] == "B"
    none_ok = {"A'": entry(base_e * 0.95), "B": entry(base_e * 0.9)}
    assert C.pick_winner(none_ok, order, plan)["winner"] is None
    assert C.pick_winner({"A'": {"assessment": pend, "pool": cand(0.7)}}, order, plan)["provisional"] == "A'"
    try:
        C.pick_winner({"Z": clear["A'"]}, order, plan)
        raise AssertionError("unknown candidate accepted")
    except ValueError:
        pass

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
        pf = tmp2 / "G_main_t000005.png"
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
        mj["G"]["main"]["5"]["px"] += 1
        mpth.write_text(json.dumps(mj))
        try:
            C.load_frozen(tmp2, "main", [5])
            raise AssertionError("edited px count accepted")
        except C.FrozenSetError:
            pass
    finally:
        shutil.rmtree(tmp2, ignore_errors=True)

    # S11 ----------------------------------------------------------------------------------------------------------
    import rv_smear_score as CLI  # noqa: E402  (scripts/rv_smear_score.py, the CLI)

    tmp = Path(tempfile.mkdtemp(prefix="smear_cli_"))
    try:
        gtd, frd = tmp / "gt", tmp / "frozen"
        Sm = np.zeros((H, W), bool)
        Sm[6:42, 6:58] = True
        times = {}
        for cam in ("pillarL", "main"):
            for t in C.FRAMES[cam]:
                times[t] = 100.0 + 0.2 * t  # 5 ticks = 1.0 s per slot -> 3.0 s blocks = 3 slots, 14 effective blocks
                d = gtd / cam
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
            C.save_frozen(frd, {(cam, t): FULL for t in C.FRAMES[cam]}, kind="G")
            C.save_frozen(frd, {(cam, t): Sm for t in C.FRAMES[cam]}, kind="BO_layer1")
        (gtd / "times.json").write_text(json.dumps({str(k): v for k, v in times.items()}))

        def write_render(root, cam, img, drawn, obs, s_med, load=0.4, path="layer1"):
            d = root / cam
            d.mkdir(parents=True, exist_ok=True)
            for t in C.FRAMES[cam]:
                cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(d / f"t{t:06d}_drawn.png"), np.where(drawn, 255, 0).astype(np.uint8))
                cv2.imwrite(str(d / f"t{t:06d}_obs.png"), np.where(obs, 255, 0).astype(np.uint8))
            (root / "render_meta.json").write_text(json.dumps({
                "cam": cam, "path": path, "ticks": C.FRAMES[cam], "render_s": {str(t): s_med for t in C.FRAMES[cam]}, "load_start": load, "load_end": load,
                "head": "test", "flags": []}))

        def make(name, img, drawn, obs, s_med=1.0, load=0.4):
            for cam in ("pillarL", "main"):
                write_render(tmp / name / cam, cam, img, drawn, obs, s_med, load)

        make("base", blocky(gt, 6), FULL, FULL)  # "baseline": blocky, every px observed
        make("cand", gt, FULL, FULL)  # "candidate": perfect
        make("empty", gt, ~Sm, ~Sm)  # a candidate that drops EVERY px of Sm (the baseline-observed set), keeps the rest

        def score(name, extra=(), path="layer1"):
            return CLI.main(["score", "--render", f"pillarL={tmp / name / 'pillarL'}", "--render", f"main={tmp / name / 'main'}", "--path", path,
                             "--gt", str(gtd), "--frozen", str(frd), "--out", str(tmp / f"{name}.json"), *extra])

        assert score("base") == 0 and score("cand") == 0 and score("empty") == 0
        b, c, e = (json.loads((tmp / f"{n}.json").read_text()) for n in ("base", "cand", "empty"))
        gb, gc, ge = (j["rows"][C.ROW_GATED]["summary"]["pooled"] for j in (b, c, e))
        assert b["verdict"] == "judged" and b["plan"]["eff_blocks"] == 14 and b["plan"]["L"] == 3 and len(b["slots"]) == 42
        assert gb["ssim"]["point"] < gc["ssim"]["point"] and abs(gc["ssim"]["point"] - 1.0) < 1e-12 and gc["edge"]["point"] == 0.0 and gb["edge"]["point"] > 0
        # rows are labelled; only gt_valid is gated; GATED row scores EVERY GT-valid px (all of FULL), REPORTED row only the baseline-observed Sm
        assert b["rows_meta"][C.ROW_GATED]["gated"] is True and b["rows_meta"][C.ROW_REPORTED]["gated"] is False
        f0g, f0r = b["rows"][C.ROW_GATED]["frames"]["main"][0], b["rows"][C.ROW_REPORTED]["frames"]["main"][0]
        assert f0g["n_S"] == H * W and f0r["n_S"] == int(Sm.sum())
        # empty = black on the GATED row: the dropping candidate is far worse than the perfect one
        assert ge["edge"]["point"] > gc["edge"]["point"] and ge["ssim"]["point"] < gc["ssim"]["point"]
        assert e["rows"][C.ROW_GATED]["frames"]["main"][0]["n_unobserved_S"] == int(Sm.sum())
        assert e["rows"][C.ROW_REPORTED]["frames"]["main"][0]["n_unobserved_S"] == int(Sm.sum())
        assert ge["hole"]["point"] == float(Sm.sum()) / (H * W)  # hole % = G px layer 1 left empty
        # deterministic: byte-identical rerun
        first = (tmp / "cand.json").read_bytes()
        assert score("cand") == 0 and (tmp / "cand.json").read_bytes() == first
        # exit 2: wrong path in meta, tampered frozen mask; exit 3: missing GT
        assert score("cand", path="far") == 2
        pm = frd / "G_main_t000015.png"
        z = cv2.imread(str(pm), cv2.IMREAD_UNCHANGED)
        z[0, 0] = 0
        cv2.imwrite(str(pm), z)
        assert score("cand") == 2
        z[0, 0] = 255
        cv2.imwrite(str(pm), z)
        assert score("cand") == 0
        (gtd / "main" / "t000050_rgb.png").unlink()
        assert score("cand") == 3 and json.loads((tmp / "cand.json").read_text())["verdict"].startswith("NOT JUDGED")
        cv2.imwrite(str(gtd / "main" / "t000050_rgb.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
        # a render whose tick list is not the preregistered one: exit 2
        m = json.loads((tmp / "cand" / "main" / "render_meta.json").read_text())
        m["ticks"] = m["ticks"][:-1]
        (tmp / "cand" / "main" / "render_meta.json").write_text(json.dumps(m))
        assert score("cand") == 2
        m["ticks"] = C.FRAMES["main"]
        (tmp / "cand" / "main" / "render_meta.json").write_text(json.dumps(m))
        # compare: winner on the GATED row; latency quiet -> eligible
        assert score("base") == 0 and score("cand") == 0
        cmpf = tmp / "cmp.json"
        assert CLI.main(["compare", "--base", str(tmp / "base.json"), "--cand", "A'=" + str(tmp / "cand.json"), "--out", str(cmpf)]) == 0
        cj = json.loads(cmpf.read_text())
        assert cj["decision"]["winner"] == "A'" and cj["decision"]["row"] == C.ROW_GATED and "NOT gated" in cj["decision"]["note"]
        assert cj["rows"][C.ROW_GATED]["gated"] is True and cj["rows"][C.ROW_REPORTED]["gated"] is False
        assert cj["rows"][C.ROW_GATED]["candidates"]["A'"]["assessment"]["gates"]["edge"]["rel_improvement"]["point"] == 1.0
        assert set(cj["rows"][C.ROW_GATED]["views"]) == {"pillarL", "main"}
        # loaded box: the same candidate is PENDING on latency, no winner, provisional named
        make("cand_loaded", gt, FULL, FULL, s_med=1.0, load=9.0)
        assert score("cand_loaded") == 0
        assert CLI.main(["compare", "--base", str(tmp / "base.json"), "--cand", "A'=" + str(tmp / "cand_loaded.json"), "--out", str(cmpf)]) == 0
        cj = json.loads(cmpf.read_text())
        assert cj["decision"]["winner"] is None and cj["decision"]["provisional"] == "A'"
        # the dropping candidate is ineligible on the GATED row (SSIM and hole gates)
        assert score("empty") == 0
        assert CLI.main(["compare", "--base", str(tmp / "base.json"), "--cand", "B=" + str(tmp / "empty.json"), "--out", str(cmpf)]) == 0
        cj = json.loads(cmpf.read_text())
        assert cj["decision"]["winner"] is None and cj["rows"][C.ROW_GATED]["candidates"]["B"]["assessment"]["status"] == "ineligible"
        # fewer than 15 pillarL frames with a render: NOT JUDGED, exit 3
        for t in C.FRAMES["pillarL"][:3]:
            (tmp / "cand" / "pillarL" / "pillarL" / f"t{t:06d}_obs.png").unlink()
        assert score("cand") == 3
        # S13 far path (GVD 14:22, prereg amend2): the GATED row is judged on the DRAWN image; the layer-1 row is report-only on far; layer1 unchanged -----
        for cam in ("pillarL", "main"):
            C.save_frozen(frd, {(cam, t): FULL for t in C.FRAMES[cam]}, kind="BO_far")
        half = np.zeros((H, W), bool)
        half[:, : W // 2] = True  # layer 1 observed only the left half; later layers drew the right half too, with the GT content
        for cam in ("pillarL", "main"):
            write_render(tmp / "farhalf" / cam, cam, gt, FULL, half, 1.0, path="far")
            write_render(tmp / "l1half" / cam, cam, gt, FULL, half, 1.0, path="layer1")
        assert score("farhalf", path="far") == 0
        fj = json.loads((tmp / "farhalf.json").read_text())
        assert C.gated_row("far") == "gt_valid_drawn" and C.gated_row("layer1") == "gt_valid"
        assert "gt_valid_drawn" in fj["rows"], "far score has no drawn-image row"
        gd = fj["rows"]["gt_valid_drawn"]
        assert gd["gated"] is True and fj["rows"]["gt_valid"]["gated"] is False and fj["rows"][C.ROW_REPORTED]["gated"] is False
        assert fj["rows_meta"]["gt_valid_drawn"]["gated"] is True and "REPORT" in fj["rows_meta"]["gt_valid"]["what"].upper()
        ref = C.frame_metrics(gt, FULL, half, gt, FULL, FULL)
        assert abs(gd["summary"]["pooled"]["ssim"]["point"] - ref["ssim_all"]) < 1e-9  # drawn image == GT -> SSIM 1
        assert abs(gd["summary"]["pooled"]["edge"]["point"] - ref["edge_all"]) < 1e-9 and gd["summary"]["pooled"]["edge"]["point"] < 1e-9
        assert gd["summary"]["pooled"]["hole"]["point"] == 0.0  # hole = share of G that NO layer drew
        l1 = fj["rows"]["gt_valid"]["summary"]["pooled"]
        assert abs(l1["ssim"]["point"] - ref["ssim"]) < 1e-9 and abs(l1["hole"]["point"] - 0.5) < 1e-9  # layer-1 row unchanged in content, report-only
        assert gd["summary"]["pooled"]["ssim"]["point"] > l1["ssim"]["point"] + 0.1
        assert fj["plan"]["eff_blocks"] == 14 and fj["verdict"] == "judged"
        # layer1 path: unchanged, no drawn row, gt_valid stays gated
        assert score("l1half", path="layer1") == 0
        lj = json.loads((tmp / "l1half.json").read_text())
        assert "gt_valid_drawn" not in lj["rows"] and lj["rows"]["gt_valid"]["gated"] is True
        assert abs(lj["rows"]["gt_valid"]["summary"]["pooled"]["ssim"]["point"] - ref["ssim"]) < 1e-9
        # compare on far decides on the drawn row
        assert CLI.main(["compare", "--base", str(tmp / "farhalf.json"), "--cand", "A'=" + str(tmp / "farhalf.json"), "--out", str(cmpf)]) == 0
        cj = json.loads(cmpf.read_text())
        assert cj["decision"]["row"] == "gt_valid_drawn" and cj["rows"]["gt_valid_drawn"]["gated"] is True and cj["rows"]["gt_valid"]["gated"] is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_smear_score: OK")


if __name__ == "__main__":
    main()


def test_rv_smear_score() -> None:
    main()
