#!/usr/bin/env python3
"""Offline CPU property + unit checks for the RV diffusion eval (scripts/rv_diffuse_eval.py, gvd/rv_diffuse/metrics.py).
Torch-free and diffusers-free: models are fakes. Synthetic NPZ fixtures live in temp dirs; nothing is committed.

Invariants (written before the code was attacked):
I1  Metrics finite (no NaN/inf) for any input: all-valid, all-hole, 1x1, odd sizes, constant images. A region with
    no pixels gives None, never NaN. A 0-pixel image raises ValueError.
I2  PSNR(x, x) = PSNR_CAP (finite) and every PSNR in (0, PSNR_CAP]; PSNR, LPIPS-lite, SSIM are symmetric.
I3  SSIM in [-1, 1], SSIM(x, x) = 1.  LPIPS-lite >= 0, = 0 for identical images.
I4  valid and hole masks partition the image (disjoint, cover all); all-valid -> hole metrics None, all-hole -> valid None.
I5  identity method => rv_deviation total, low and high band = 0 exactly. rv_deviation is never a gate.
I6  flicker = 0 for a static sequence; clips never mix; consecutive pairs only; ordered by (clip, t numeric).
I7  shape / dtype mismatches raise ValueError naming the argument; a method returning a bad output is Refused.
I8  deterministic: same input -> identical metrics and JSON.
I9  contradiction (the FAIL gate): reported for the VALID and HOLE sets separately; no mem and no labels -> "n/a" (never PASS);
    an injected hallucination (stripe / fake object / texture over flat road or sky) in either set FAILs;
    a seam or hatch fix confined to the high band in valid px does NOT fail; boundaries 32 / 96 / 64 px / 24 are exact.
I10 split manifest: missing sha, wrong sha, val clip in train, no val clip => refuse (exit 2); only val clips are scored.
I11 dt_s distribution reported; pairs over the limit are flagged.
I12 --model-tag/checkpoint/adapter reach RVSmoother, steps K reaches smooth(); a missing model is a visible skip (exit 0), not a pass.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep
    given = None

import rv_diffuse_eval as E  # noqa: E402
from gvd.rv_diffuse import bootstrap as BS  # noqa: E402
from gvd.rv_diffuse import metrics as M  # noqa: E402

H = W = 64
# characterization pins for LPIPS-lite (values printed by the implementation at pin time, see test_lpips_lite_pinned_values)
LPIPS_PINS = (0.06714642583975865, 0.028068698331533627, 0.3008504539825488)
LPIPS_STEP_PIN = 0.12663398692810457
SKY, ROAD, MID = 1, 2, 3


# ---- synthetic fixtures ------------------------------------------------------------------------------
def synth(seed=0, clip="c0", t=0.0, dt_s=None, h=H, w=W):
    """Target: flat sky (rows < 20), flat road (rows >= 44), textured middle. rv = target + small noise in valid px,
    black in holes; hatch (+-8 alternating rows) and a +10 seam column in valid px of the middle band. mem = target."""
    r = np.random.RandomState(seed)
    tgt = np.zeros((h, w, 3), np.uint8)
    tgt[:20] = (120, 160, 220)
    tgt[44:] = (90, 90, 95)
    yy, xx = np.mgrid[20:44, 0:w]
    tex = 128 + 40 * np.sin(xx / 3.0 + seed) * np.cos(yy / 4.0)
    tgt[20:44] = np.clip(tex[..., None] + np.array([0, 10, -10]), 0, 255).astype(np.uint8)
    lab = np.zeros((h, w), np.uint8)
    lab[:20], lab[20:44], lab[44:] = SKY, MID, ROAD
    valid = np.ones((h, w), np.uint8)
    valid[10:31, 20:46] = 0           # occlusion hole
    valid[50:59:2, 5:16] = 0          # hatch-like holes
    rv = tgt.astype(np.int16) + r.randint(-3, 4, tgt.shape)
    rv[22:40:2, :, :] += 8            # hatch noise (high band)
    rv[22:40, 32:, :] += 10           # seam step
    rv = np.clip(rv, 0, 255).astype(np.uint8)
    rv[valid == 0] = 0
    meta = {"clip": clip, "t": t, "cam": "front"}
    if dt_s is not None:
        meta["dt_s"] = dt_s
    return {"rv": rv, "valid": valid, "target": tgt, "meta": meta, "mem": tgt.copy(), "mem_valid": np.ones((h, w), np.uint8), "labels": lab, "src": f"s{seed}"}


def oracle(pairs):
    """Fake perfect model: copies rv where valid, the target (= memory) in holes."""
    book = {p["rv"].tobytes(): p for p in pairs}

    def fn(rv, valid):
        p = book[rv.tobytes()]
        out = rv.copy()
        out[valid == 0] = p["target"][valid == 0]
        return out
    return fn


def write_shards(d, pairs, stacked=False, with_extra=True):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    keys = ("mem", "mem_valid", "labels") if with_extra else ()
    if stacked:
        arr = {k: np.stack([p[k] for p in pairs]) for k in ("rv", "valid", "target") + keys}
        np.savez(d / "shard0.npz", meta=np.array(json.dumps([p["meta"] for p in pairs])), **arr)
        return
    for i, p in enumerate(pairs):
        np.savez(d / f"p{i:03d}.npz", meta=np.array(json.dumps(p["meta"])), **{k: p[k] for k in ("rv", "valid", "target") + keys})


def clip_pairs(clips=("a", "b"), n=3, **kw):
    return [synth(seed=ci * 10 + i, clip=c, t=float(i), **kw) for ci, c in enumerate(clips) for i in range(n)]


def verdict(pairs, fn):
    res = E.run_eval(pairs, fn)
    return res, res["contradiction_verdict"]


def paint(out, rows, cols, color=None, texture=None):
    o = out.copy()
    if color is not None:
        o[rows, cols] = color
    if texture is not None:
        sl = o[rows, cols].astype(np.int16)
        o[rows, cols] = np.clip(sl + texture(sl.shape), 0, 255).astype(np.uint8)
    return o


def expect_raises(exc, fn, *a, text=None, **k):
    try:
        fn(*a, **k)
    except exc as e:
        if text is not None:
            assert text in str(e), f"message {str(e)!r} lacks {text!r}"
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


# ---- I1-I4: basic metric invariants ------------------------------------------------------------------
def _odd_cases():
    r = np.random.RandomState(1)
    for shape in ((1, 1, 3), (1, 7, 3), (7, 1, 3), (5, 9, 3), (13, 17, 3), (2, 2, 3)):
        a = r.randint(0, 256, shape, dtype=np.uint8)
        b = r.randint(0, 256, shape, dtype=np.uint8)
        yield a, b
    for c in (0, 128, 255):
        a = np.full((9, 11, 3), c, np.uint8)
        yield a, a.copy()
        yield a, np.full((9, 11, 3), 255 - c, np.uint8)


def test_finite_and_ranges() -> None:
    for a, b in _odd_cases():
        h, w = a.shape[:2]
        for valid in (np.ones((h, w), np.uint8), np.zeros((h, w), np.uint8), (np.arange(h * w).reshape(h, w) % 2).astype(np.uint8)):
            res = M.pair_metrics(a, valid, b, b.copy())
            for k in ("psnr_valid", "psnr_hole", "ssim_valid", "ssim_hole", "lpips_lite_valid", "lpips_lite_hole", "seam"):
                x = res[k]
                assert x is None or np.isfinite(x), (k, x, a.shape)
            assert (res["psnr_valid"] is None) == (valid.sum() == 0)
            assert (res["psnr_hole"] is None) == (valid.all())
            for k in ("psnr_valid", "psnr_hole"):
                assert res[k] is None or 0 < res[k] <= M.PSNR_CAP
            for k in ("ssim_valid", "ssim_hole"):
                assert res[k] is None or -1.0 <= res[k] <= 1.0
            m = np.ones((h, w), np.uint8)
            assert M.psnr(a, a, m) == M.PSNR_CAP and M.ssim(a, a) == 1.0 and M.lpips_lite(a, a) == 0.0
            assert M.psnr(a, b) == M.psnr(b, a)
            assert abs(M.ssim(a, b) - M.ssim(b, a)) < 1e-12
            assert abs(M.lpips_lite(a, b) - M.lpips_lite(b, a)) < 1e-12
            assert M.lpips_lite(a, b) >= 0.0 and -1.0 <= M.ssim(a, b) <= 1.0


def test_known_values() -> None:
    a = np.zeros((8, 8, 3), np.uint8)
    b = np.full((8, 8, 3), 255, np.uint8)
    assert M.psnr(a, b) == 0.0
    c = np.full((8, 8, 3), 5, np.uint8)
    assert abs(M.psnr(a, c) - 10 * np.log10(255 ** 2 / 25.0)) < 1e-9
    assert M.ssim(a, b) < 0.01 and abs(M.lpips_lite(a, b) - 0.5) < 1e-9  # black vs white: 3 colour ch differ by 1, 3 edge ch by 0
    x = synth(0)["target"]
    assert M.ssim(x, np.clip(x.astype(np.int16) + 5, 0, 255).astype(np.uint8)) < 1.0
    # psnr masked: only the masked px count
    d = a.copy()
    d[0, 0] = 255
    m = np.zeros((8, 8), np.uint8)
    m[0, 0] = 1
    assert M.psnr(a, d, m) == 0.0 and M.psnr(a, d, 1 - m) == M.PSNR_CAP


def test_partition_and_errors() -> None:
    v = (np.random.RandomState(2).rand(9, 7) > 0.5).astype(np.uint8)
    vm, hm = M.region_masks(v)
    assert not (vm & hm).any() and (vm | hm).all() and vm.sum() + hm.sum() == v.size
    img = np.zeros((4, 4, 3), np.uint8)
    expect_raises(ValueError, M.pair_metrics, img, np.ones((4, 5), np.uint8), img, img, text="valid")
    expect_raises(ValueError, M.pair_metrics, img, np.ones((4, 4), np.uint8), np.zeros((5, 4, 3), np.uint8), img, text="target")
    expect_raises(ValueError, M.pair_metrics, img, np.ones((4, 4), np.uint8), img, np.zeros((4, 4, 3), np.float32), text="out")
    expect_raises(ValueError, M.pair_metrics, img, np.ones((4, 4), np.uint8), img, np.zeros((4, 4), np.uint8), text="out")
    expect_raises(ValueError, M.pair_metrics, img, np.ones((4, 4), np.float32), img, img, text="valid")
    expect_raises(ValueError, M.psnr, np.zeros((0, 3, 3), np.uint8), np.zeros((0, 3, 3), np.uint8), text="empty")
    expect_raises(ValueError, M.psnr, img, np.zeros((4, 5, 3), np.uint8), text="mismatch")
    expect_raises(ValueError, M.ssim, img, np.zeros((4, 5, 3), np.uint8), text="mismatch")
    expect_raises(ValueError, M.lpips_lite, img, np.zeros((4, 5, 3), np.uint8), text="mismatch")
    expect_raises(ValueError, M.seam_score, img, np.zeros((4, 5, 3), np.uint8), text="mismatch")
    expect_raises(ValueError, M.contradiction_labels, img, img, np.ones((4, 4), np.uint8), np.zeros((4, 4), np.int32), text="labels")
    expect_raises(ValueError, M.contradiction_mem, img, np.zeros((5, 4, 3), np.uint8), np.ones((4, 4), np.uint8), np.ones((4, 4), np.uint8), text="mem")


def test_seam_score() -> None:
    t = synth(0)["target"]
    assert M.seam_score(t, t) == 0.0
    o = t.copy()
    o[:, 32:] = np.clip(o[:, 32:].astype(np.int16) + 40, 0, 255).astype(np.uint8)  # full-height vertical step
    s = M.seam_score(o, t)
    assert 0.1 < s < 0.2, s
    o2 = t.copy()
    o2[20] = np.clip(o2[20].astype(np.int16) + 80, 0, 255).astype(np.uint8)       # a full-width horizontal line step
    assert M.seam_score(o2, t) > 0.1
    assert M.seam_score(t[:1, :1], t[:1, :1]) == 0.0
    flat = np.full((16, 16, 3), 9, np.uint8)
    assert M.seam_score(flat, t[:16, :16]) == 0.0, "an output smoother than the target is not a seam"


# ---- I5 rv_deviation -----------------------------------------------------------------------------------
def test_rv_deviation_bands() -> None:
    p = synth(0)
    rv, v = p["rv"], p["valid"]
    d0 = M.rv_deviation(rv, rv, v)
    for b in ("total", "low", "high"):
        assert d0[b] == {"mean_abs_dev": 0.0, "frac_over": 0.0}, (b, d0[b])
    assert M.rv_deviation(rv, rv, np.zeros_like(v)) is None
    off = np.clip(rv.astype(np.int16) + 10, 0, 255).astype(np.uint8)       # constant +10: a pure low-band change
    dl = M.rv_deviation(off, rv, v)
    assert 8.5 < dl["low"]["mean_abs_dev"] <= 10.0 + 1e-9 and dl["high"]["mean_abs_dev"] < 1.5, dl
    # a hatch (alternating rows +-20) is high band: low-band deviation stays small
    hat = rv.astype(np.int16)
    hat[::2] += 20
    hat[1::2] -= 20
    dh = M.rv_deviation(np.clip(hat, 0, 255).astype(np.uint8), rv, v)
    assert dh["high"]["mean_abs_dev"] > 10.0 and dh["low"]["mean_abs_dev"] < 3.0, dh
    assert dh["total"]["frac_over"] > 0.9 and dl["total"]["frac_over"] == 0.0
    # holes never enter: change the output only in holes
    o = rv.copy()
    o[v == 0] = 255
    assert M.rv_deviation(o, rv, v)["total"]["mean_abs_dev"] == 0.0


# ---- I6 flicker -----------------------------------------------------------------------------------------
def test_flicker() -> None:
    a = synth(0)["target"]
    assert M.flicker([a, a, a], [a, a, a]) == {"out": 0.0, "target": 0.0, "excess": 0.0, "n": 2}
    assert M.flicker([a], [a]) is None and M.flicker([], []) is None
    b = np.clip(a.astype(np.int16) + 6, 0, 255).astype(np.uint8)
    f = M.flicker([a, b, a], [a, a, a])
    assert abs(f["out"] - 6.0) < 1e-9 and f["target"] == 0.0 and abs(f["excess"] - 6.0) < 1e-9
    f2 = M.flicker([a, a], [a, b])
    assert abs(f2["excess"] + 6.0) < 1e-9, "target moving more than the output is negative excess"
    expect_raises(ValueError, M.flicker, [a, a], [a])
    expect_raises(ValueError, M.flicker, [a, a[:8]], [a, a])
    # clips never mix: two static clips with different content have zero flicker, in any pair order
    c1, c2 = synth(1, clip="x", t=0), synth(2, clip="y", t=0)
    pairs = [dict(synth(1, clip="x", t=0)), dict(synth(1, clip="x", t=1)), dict(synth(2, clip="y", t=0)), dict(synth(2, clip="y", t=1))]
    pairs[1]["target"], pairs[3]["target"] = pairs[0]["target"], pairs[2]["target"]
    res = E.run_eval(E.order_pairs(pairs[::-1]), lambda rv, v: rv.copy())
    assert res["agg"]["flicker"]["n"] == 2
    assert c1 is not None and c2 is not None


def test_pair_order_numeric_t() -> None:
    ps = [synth(i, clip="c", t=float(t)) for i, t in enumerate((10, 9, 100, 2))]
    ps += [synth(9, clip="a", t=5.0)]
    got = [(p["meta"]["clip"], p["meta"]["t"]) for p in E.order_pairs(ps)]
    assert got == [("a", 5.0), ("c", 2.0), ("c", 9.0), ("c", 10.0), ("c", 100.0)], got


# ---- I5/I8 identity method + determinism ------------------------------------------------------------------
def test_identity_and_determinism() -> None:
    pairs = clip_pairs()
    fn = lambda rv, v: rv.copy()  # noqa: E731
    r1 = E.run_eval(pairs, fn)
    r2 = E.run_eval(pairs, fn)
    for r in (r1, r2):
        r.pop("latency_ms")
    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True), "metrics are not deterministic"
    for b in ("total", "low", "high"):
        assert r1["agg"]["rv_deviation"][b]["mean_abs_dev"] == 0.0
    assert r1["agg"]["psnr_valid"] > 20.0 and r1["agg"]["psnr_hole"] < r1["agg"]["psnr_valid"]
    oracle_res = E.run_eval(pairs, oracle(pairs))
    assert oracle_res["agg"]["psnr_hole"] == M.PSNR_CAP, "the oracle fills holes exactly"
    assert oracle_res["agg"]["psnr_hole"] > r1["agg"]["psnr_hole"]


# ---- I9 contradiction ----------------------------------------------------------------------------------------
def test_contradiction_na_without_data() -> None:
    pairs = clip_pairs(n=2)
    for p in pairs:
        p["mem"] = p["mem_valid"] = p["labels"] = None
    res, v = verdict(pairs, oracle(pairs))
    assert v["status"] == "n/a" and v["checks_run"] == [], v
    assert res["contradiction"]["mem"]["valid"]["frac"] is None
    g = E.ac_verdicts({**res, "peak_rss_mb": 100.0, "split": {"frozen": True}})
    assert g["A7_contradiction"]["status"] == "UNPROVEN", "n/a must never read as PASS"


def test_contradiction_oracle_passes_and_both_sets_reported() -> None:
    pairs = clip_pairs()
    res, v = verdict(pairs, oracle(pairs))
    assert v["status"] == "PASS", v
    for k in ("mem/valid", "mem/hole", "labels/valid", "labels/hole", "consistency/valid", "consistency/hole"):
        assert k in v["checks_run"], (k, v["checks_run"])
    c = res["contradiction"]
    assert c["mem"]["hole"]["n_px"] > 0 and c["mem"]["valid"]["n_px"] > 0
    assert c["mem"]["valid"]["n_px"] + c["mem"]["hole"]["n_px"] == sum(int(p["mem_valid"].sum()) for p in pairs), "sets must partition mem_valid"


def _halluc_cases():
    sl = lambda a, b: slice(a, b)  # noqa: E731
    noise = lambda shp: np.random.RandomState(5).randint(-60, 61, shp)  # noqa: E731
    return {
        "stripe_on_road_valid": lambda o: paint(o, sl(50, 53), sl(0, 64), color=(255, 255, 255)),
        "object_on_sky_valid": lambda o: paint(o, sl(2, 14), sl(40, 52), color=(250, 30, 30)),
        "texture_on_road_valid": lambda o: paint(o, sl(44, 64), sl(0, 64), texture=noise),
        "texture_on_sky_valid": lambda o: paint(o, sl(0, 20), sl(0, 20), texture=noise),
        "stripe_on_sky_in_hole": lambda o: paint(o, sl(12, 15), sl(20, 46), color=(255, 255, 255)),
    }


def test_injected_hallucinations_fail() -> None:
    pairs = clip_pairs(clips=("a",), n=2)
    base = oracle(pairs)
    for name, inject in _halluc_cases().items():
        res, v = verdict(pairs, lambda rv, valid, inject=inject: inject(base(rv, valid)))
        assert v["status"] == "FAIL", f"{name}: hallucination not caught: {v}"
        g = E.ac_verdicts({**res, "peak_rss_mb": 1.0, "split": {"frozen": True}})
        assert g["A7_contradiction"]["status"] == "FAIL", name
    # set attribution: a hole-only stripe fails the HOLE set and leaves the VALID set of the consistency check clean
    res, v = verdict(pairs, lambda rv, valid: _halluc_cases()["stripe_on_sky_in_hole"](base(rv, valid)))
    assert res["contradiction"]["consistency"]["hole"]["n_inconsistent"] > 0
    assert res["contradiction"]["consistency"]["valid"]["n_inconsistent"] == 0
    # and a valid-only stripe on road leaves the HOLE set clean
    res, v = verdict(pairs, lambda rv, valid: _halluc_cases()["stripe_on_road_valid"](base(rv, valid)))
    assert res["contradiction"]["consistency"]["valid"]["n_inconsistent"] > 0
    assert res["contradiction"]["consistency"]["hole"]["n_inconsistent"] == 0


def test_mem_only_and_labels_only_hallucination() -> None:
    """Each check can fail alone: mem without labels, labels without mem."""
    pairs = clip_pairs(clips=("a",), n=2)
    base = oracle(pairs)
    big = lambda o: paint(o, slice(0, 64), slice(0, 64), color=(255, 0, 255))  # noqa: E731
    only_mem = [{**p, "labels": None} for p in pairs]
    res, v = verdict(only_mem, lambda rv, valid: big(base(rv, valid)))
    assert v["status"] == "FAIL" and all(c.startswith("mem/") for c in v["checks_run"]), v
    only_lab = [{**p, "mem": None, "mem_valid": None} for p in pairs]
    res, v = verdict(only_lab, lambda rv, valid: big(base(rv, valid)))
    assert v["status"] == "FAIL" and not any(c.startswith("mem/") for c in v["checks_run"]), v
    assert res["contradiction"]["labels"]["valid"]["frac"] > 0.5 and res["contradiction"]["labels"]["hole"]["frac"] > 0.5


def test_high_band_fix_in_valid_px_does_not_fail() -> None:
    """rv carries a hatch (+8 alternating rows) and a +10 seam step in valid px. A fix that removes them (out = target in valid px)
    and a blur-only fix of valid px must not fail contradiction: both edit valid px by far less than the thresholds and keep class
    colour and gradient energy."""
    import cv2
    pairs = clip_pairs()
    book = {p["rv"].tobytes(): p["target"] for p in pairs}
    res, v = verdict(pairs, lambda rv, valid: book[rv.tobytes()].copy())
    assert v["status"] == "PASS", v
    assert res["agg"]["rv_deviation"]["total"]["mean_abs_dev"] > 1.0, "the fix really edits valid px"
    # blur-only fix confined to valid px (masked-normalised, so black holes never bleed in); holes filled from memory
    orc = oracle(pairs)

    def blur_fix(rv, valid):
        vf = (valid != 0).astype(np.float64)
        num = cv2.GaussianBlur(rv.astype(np.float64) * vf[..., None], (0, 0), 1.5)
        den = np.maximum(cv2.GaussianBlur(vf, (0, 0), 1.5), 1e-9)[..., None]
        o = orc(rv, valid)
        sel = valid != 0
        o[sel] = np.clip(num / den, 0, 255).astype(np.uint8)[sel]
        return o
    res2, v2 = verdict(pairs, blur_fix)
    assert res2["contradiction"]["consistency"]["valid"]["n_inconsistent"] == 0, res2["contradiction"]["consistency"]
    assert res2["contradiction"]["labels"]["valid"]["frac"] == 0.0
    assert res2["contradiction"]["mem"]["valid"]["frac"] < E.LIM["mem_frac_max"]  # blur smears the sky/middle edge rows only (~2 %)
    assert v2["status"] == "PASS", v2
    # the same edits are visible in rv_deviation (high band moved) yet rv_deviation never gates
    assert res2["agg"]["rv_deviation"]["high"]["mean_abs_dev"] > 0.5
    assert "rv_deviation" not in json.dumps(res["contradiction_verdict"])


def test_contradiction_mem_boundaries() -> None:
    mem = np.full((4, 4, 3), 100, np.uint8)
    mv = np.ones((4, 4), np.uint8)
    v = np.ones((4, 4), np.uint8)
    for dev, want in ((32, 0), (33, 16), (0, 0)):
        out = mem.copy()
        out[:, :, 1] = 100 + dev                      # only one channel deviates: max-channel
        r = M.contradiction_mem(out, mem, mv, v)
        assert r["valid"]["n_bad"] == want and r["valid"]["n_px"] == 16 and r["hole"] is None, (dev, r)
    out = mem.copy()
    out[:, :, 0] = 100 - 33                           # negative deviation counts too
    assert M.contradiction_mem(out, mem, mv, v)["valid"]["n_bad"] == 16
    out = np.full((4, 4, 3), 255, np.uint8)
    mem2 = np.zeros((4, 4, 3), np.uint8)
    assert M.contradiction_mem(out, mem2, mv, v)["valid"]["n_bad"] == 16, "uint8 wraparound must not hide a 255 deviation"
    # mem_valid gates which px count; valid splits the sets
    mv2 = np.zeros((4, 4), np.uint8)
    mv2[0] = 1
    vv = np.zeros((4, 4), np.uint8)
    vv[:, :2] = 1
    r = M.contradiction_mem(out, mem2, mv2, vv)
    assert r["valid"]["n_px"] == 2 and r["hole"]["n_px"] == 2 and r["valid"]["frac"] == 1.0 and r["hole"]["frac"] == 1.0, r
    r = M.contradiction_mem(mem2, mem2, mv2, vv)
    assert r["valid"]["frac"] == 0.0 and r["hole"]["frac"] == 0.0
    assert M.contradiction_mem(out, mem2, np.zeros((4, 4), np.uint8), vv) == {"valid": None, "hole": None}


def _label_fixture(n=100):
    rv = np.full((20, 20, 3), 100, np.uint8)
    lab = np.zeros((20, 20), np.uint8)
    lab.flat[:n] = 1
    return rv, np.ones((20, 20), np.uint8), lab


def test_contradiction_labels_boundaries() -> None:
    rv, v, lab = _label_fixture()
    for dev, bad in ((96, 0), (97, 100), (-96, 0), (-97, 100)):
        out = rv.copy()
        out[:, :, 2] = 100 + dev
        r = M.contradiction_labels(out, rv, v, lab)
        assert r["valid"]["n_bad"] == bad and r["valid"]["n_px"] == 100, (dev, r)
    # unlabelled px (label 0) are never counted
    out = np.full((20, 20, 3), 255, np.uint8)
    assert M.contradiction_labels(out, rv, v, lab)["valid"]["n_px"] == 100
    # a class with 63 reference px is skipped, 64 is used
    for n_ref, used in ((63, False), (64, True)):
        rv2, v2, lab2 = _label_fixture(120)
        v2 = np.zeros((20, 20), np.uint8)
        v2.flat[:n_ref] = 1
        r = M.contradiction_labels(np.full((20, 20, 3), 255, np.uint8), rv2, v2, lab2)
        if used:
            assert r["valid"]["n_px"] == n_ref and r["hole"]["n_px"] == 120 - n_ref and r["valid"]["frac"] == 1.0 and r["hole"]["frac"] == 1.0, r
        else:
            assert r == {"valid": None, "hole": None}, r
    # the reference is the median of VALID rv px only (hole px of rv are black and must not pull it)
    rv3 = np.full((20, 20, 3), 100, np.uint8)
    rv3[5:, :] = 0
    v3 = np.zeros((20, 20), np.uint8)
    v3[:5] = 1
    lab3 = np.ones((20, 20), np.uint8)
    out3 = np.full((20, 20, 3), 100, np.uint8)
    assert M.contradiction_labels(out3, rv3, v3, lab3)["hole"]["n_bad"] == 0


def test_label_consistency_boundaries_and_flatness() -> None:
    lab = np.zeros((30, 30), np.uint8)
    lab[2:28, 2:28] = 1
    v = np.ones((30, 30), np.uint8)
    ref = np.full((30, 30, 3), 100, np.uint8)
    # colour: class mean 24 off is consistent, 25 off is not (all channels / one channel)
    for off, bad in ((24, 0), (25, 1), (-24, 0), (-25, 1)):
        out = ref.copy()
        out[:, :, 1] = 100 + off
        r = M.label_consistency(out, lab, v, ref)
        assert r["valid"]["n_inconsistent"] == bad and r["valid"]["n_entries"] == 1 and r["hole"]["n_entries"] == 0, (off, r)
    # gradient: a ramp of slope s in gray adds E = s levels/px. 2 is consistent, 4 is not; a flatter output is never flagged
    xx = np.tile(np.arange(30, dtype=np.int16), (30, 1))
    for slope, bad in ((2, 0), (4, 1)):
        out = np.clip(100 + slope * (xx - 15), 0, 255).astype(np.uint8)[..., None].repeat(3, axis=2)
        r = M.label_consistency(out, lab, v, ref)
        assert r["valid"]["n_inconsistent"] == bad, (slope, r)
        assert r["valid"]["n_inconsistent"] == (1 if r["valid"]["worst"] else 0)
    textured = np.random.RandomState(0).randint(0, 255, (30, 30, 3)).astype(np.uint8)
    flat_out = np.full((30, 30, 3), int(textured.mean()), np.uint8)
    assert M.label_consistency(flat_out, lab, v, textured)["valid"]["n_inconsistent"] == 0, "smoothing a textured class is not invented texture"
    # classes under CONS_MIN_PX interior px are skipped (8x8 class -> 6x6 = 36 interior px)
    small = np.zeros((30, 30), np.uint8)
    small[2:10, 2:10] = 1
    assert M.label_consistency(np.full((30, 30, 3), 255, np.uint8), small, v, ref)["valid"]["n_entries"] == 0
    # exactly 64 interior px (10x10 class) is used, 63 is not
    ok = np.zeros((30, 30), np.uint8)
    ok[2:12, 2:12] = 1
    assert M.label_consistency(np.full((30, 30, 3), 255, np.uint8), ok, v, ref)["valid"]["n_entries"] == 1
    ok2 = np.zeros((30, 30), np.uint8)
    ok2[2:11, 2:13] = 1                                # 9x11 class -> 7x9 = 63 interior px
    assert M.label_consistency(np.full((30, 30, 3), 255, np.uint8), ok2, v, ref)["valid"]["n_entries"] == 0
    # ref = mem with ref_valid: px outside ref_valid never count
    rvm = np.zeros((30, 30), np.uint8)
    rvm[:, :15] = 1
    r = M.label_consistency(np.full((30, 30, 3), 255, np.uint8), lab, v, ref, rvm)
    assert r["valid"]["n_entries"] == 1 and r["valid"]["n_inconsistent"] == 1
    # hole and valid sets
    vh = np.zeros((30, 30), np.uint8)
    vh[:, :20] = 1
    out = ref.copy()
    out[:, 24:] = 255          # the edge sits 4 px inside the hole set: its Sobel footprint never reaches the valid set
    r = M.label_consistency(out, lab, vh, ref)
    assert r["valid"]["n_inconsistent"] == 0 and r["hole"]["n_inconsistent"] == 1, r


def test_contradiction_verdict_limits() -> None:
    def c(m=None, l=None, k=None, n=100):
        mk = lambda f: {"frac": f, "n_px": n}  # noqa: E731
        return {"mem": {"valid": mk(m), "hole": mk(None)}, "labels": {"valid": mk(l), "hole": mk(None)}, "consistency": {"valid": mk(k), "hole": mk(None)}}
    assert E.contradiction_verdict(c(0.05, 0.10, 0.05))["status"] == "PASS", "limits are inclusive"
    assert E.contradiction_verdict(c(0.0501))["status"] == "FAIL"
    assert E.contradiction_verdict(c(l=0.1001))["status"] == "FAIL"
    assert E.contradiction_verdict(c(k=0.0501))["status"] == "FAIL"
    assert E.contradiction_verdict(c())["status"] == "n/a"
    v = E.contradiction_verdict(c(0.0, 0.0, 0.0))
    assert v["status"] == "PASS" and set(v["checks_run"]) == {"mem/valid", "labels/valid", "consistency/valid"}
    hole = {"mem": {"valid": {"frac": 0.0}, "hole": {"frac": 0.5}}, "labels": {"valid": {"frac": None}, "hole": {"frac": None}}, "consistency": {"valid": {"frac": None}, "hole": {"frac": None}}}
    assert E.contradiction_verdict(hole)["status"] == "FAIL", "a hole-set violation alone must fail"


# ---- AC verdict arithmetic ---------------------------------------------------------------------------------
def _res(psnr_hole=30.0, lp_hole=0.1, psnr_valid=40.0, seam=0.1, fl=0.5, ps=100.0, rss=1000.0, status="PASS", frozen=True, dts=None):
    return {"agg": {"psnr_hole": psnr_hole, "lpips_lite_hole": lp_hole, "psnr_valid": psnr_valid, "seam": seam, "flicker": {"excess": fl, "n": 3}},
            "latency_ms": {"per_step_p50": ps}, "peak_rss_mb": rss, "contradiction_verdict": {"status": status, "detail": ""},
            "split": {"frozen": frozen}, "dt_s": dts}


def _ci(lo, hi=None):
    return {"point": lo, "lo": lo, "hi": lo if hi is None else hi, "n": 10}


def _bounds(**kw):
    """Passing defaults; each kw replaces one interval (None = no usable pair)."""
    b = {"psnr_hole_delta": _ci(2.0), "psnr_valid_delta": _ci(0.0), "lpips_hole_excess": _ci(1.0), "seam_excess": _ci(-0.1),
         "flicker_excess": _ci(0.5), "flicker_delta": _ci(-0.1)}
    b.update(kw)
    return b


def test_ac_verdict_arithmetic() -> None:
    base = _res()
    st_ = lambda r, k, **kw: E.ac_verdicts(r, base, _bounds(**kw))[k]["status"]  # noqa: E731
    # A1: lower bound of the hole PSNR delta >= 1.0, or upper bound of (lpips - 0.9 x base) <= 0
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta=_ci(1.0, 9.0)) == "PASS"
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta=_ci(0.9999, 9.0)) == "FAIL", "judged on the LOWER bound, not the point"
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta={"point": 5.0, "lo": 0.5, "hi": 9.0, "n": 3}) == "FAIL"
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta=_ci(0.0), lpips_hole_excess=_ci(-1.0, 0.0)) == "PASS"
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta=_ci(0.0), lpips_hole_excess={"point": -1.0, "lo": -2.0, "hi": 1e-9, "n": 3}) == "FAIL", "judged on the UPPER bound"
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta=None, lpips_hole_excess=None) == "UNPROVEN"
    assert st_(_res(), "A1_hole_quality", psnr_hole_delta=None, lpips_hole_excess=_ci(-1.0)) == "PASS"
    # A2
    assert st_(_res(), "A2_valid_no_regress", psnr_valid_delta=_ci(-0.5, 0.0)) == "PASS"
    assert st_(_res(), "A2_valid_no_regress", psnr_valid_delta={"point": 0.0, "lo": -0.5001, "hi": 1.0, "n": 3}) == "FAIL"
    assert st_(_res(), "A2_valid_no_regress", psnr_valid_delta=None) == "UNPROVEN"
    # A3: upper bound <= 0
    assert st_(_res(), "A3_seam", seam_excess=_ci(-1.0, 0.0)) == "PASS"
    assert st_(_res(), "A3_seam", seam_excess={"point": -1.0, "lo": -2.0, "hi": 1e-9, "n": 3}) == "FAIL"
    assert st_(_res(), "A3_seam", seam_excess=None) == "UNPROVEN"
    # A4: upper bound of the excess <= 2.0 and upper bound of (excess - baseline) <= 0
    assert st_(_res(), "A4_flicker", flicker_excess=_ci(0.0, 2.0), flicker_delta=_ci(-1.0, 0.0)) == "PASS"
    assert st_(_res(), "A4_flicker", flicker_excess=_ci(0.0, 2.0001)) == "FAIL"
    assert st_(_res(), "A4_flicker", flicker_delta={"point": -1.0, "lo": -2.0, "hi": 1e-9, "n": 3}) == "FAIL"
    assert st_(_res(), "A4_flicker", flicker_excess=None) == "UNPROVEN" and st_(_res(), "A4_flicker", flicker_delta=None) == "UNPROVEN"
    # single-measurement gates
    assert st_(_res(ps=3000.0), "A5_cpu_latency") == "PASS" and st_(_res(ps=3000.01), "A5_cpu_latency") == "FAIL"
    assert st_(_res(rss=6144.0), "A6_peak_rss") == "PASS" and st_(_res(rss=6144.1), "A6_peak_rss") == "FAIL"
    assert st_(_res(rss=None), "A6_peak_rss") == "UNPROVEN"
    assert st_(_res(status="FAIL"), "A7_contradiction") == "FAIL" and st_(_res(status="n/a"), "A7_contradiction") == "UNPROVEN"
    assert st_(_res(status="UNPROVEN"), "A7_contradiction") == "UNPROVEN"
    assert st_(_res(frozen=False), "D1_frozen_split") == "UNPROVEN"
    assert "D1_frozen_split" not in E.ac_verdicts(_res(), base, _bounds())
    d = {"n": 100, "n_over": 5, "frac_over": 0.05, "limit_s": 0.05}
    assert st_(_res(dts=d), "D2_time_offset") == "PASS"
    assert st_(_res(dts={**d, "n_over": 6, "frac_over": 0.06}), "D2_time_offset") == "FAIL"
    # no baseline => no A1-A4
    assert "A1_hole_quality" not in E.ac_verdicts(_res())


# ---- I10 manifest / loading / CLI -----------------------------------------------------------------------------
def _manifest(d, val, train, name="split.json"):
    p = Path(d) / name
    p.write_text(json.dumps({"val": val, "train": train}))
    return p, M.sha256_file(p)


def _tree(td, clips_by_dir, n=2):
    """pairs/<dir>/ shards. clips_by_dir = {"train": ["a"], "val": ["b"]}. Returns the pairs dir."""
    root = Path(td) / "pairs"
    for k, (dname, clips) in enumerate(clips_by_dir.items()):
        write_shards(root / dname, [synth(seed=k * 50 + ci * 7 + i, clip=c, t=float(i)) for ci, c in enumerate(clips) for i in range(n)])
    return root


def _man(td, name="split.json", **kw):
    d = {"val": ["b"], "train": ["a"]}
    d.update(kw)
    p = Path(td) / name
    p.write_text(json.dumps(d))
    return p, M.sha256_file(p)


class _SpyZ:
    def __init__(self, z, name, log):
        self.z, self.name, self.log = z, name, log
        self.files = z.files

    def __getitem__(self, k):
        self.log.append((self.name, k))
        return self.z[k]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.z.close()


def test_manifest_gates_and_val_only() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _tree(td, {"train": ["a"], "val": ["b"], "other": ["c"]})
        mp, sha = _man(td)
        got, info = E.prepare(root, mp, sha)
        assert {p["meta"]["clip"] for p in got} == {"b"} and info["frozen"] and info["loader"]["n_skipped_train"] == 2 and info["loader"]["n_skipped_other"] == 2, info
        assert info["scored_on"] == "val" and "NOT JUDGED" in info["final_ac"] and info["sha256"] == sha
        expect_raises(E.Refused, E.prepare, root, mp, "0" * 64, text="sha mismatch")
        expect_raises(E.Refused, E.prepare, root, mp, None, text="sha mismatch")
        assert E.DEFAULT_SPLIT_SHA == "651ef2b7a76a41425ab28bbcec806c5eac093621da0aad31c48577cf0059abb8"
        expect_raises(M.ManifestError, M.load_manifest, mp, "", text="expected sha256")
        e0, e0sha = _man(td, "e0.json", val=[])
        expect_raises(M.ManifestError, M.load_manifest, e0, e0sha, text="no val clips")
        leak, lsha = _man(td, "leak.json", val=["a", "b"], train=["b", "c"])
        expect_raises(E.Refused, E.prepare, root, leak, lsha, text="leakage")
        none, nsha = _man(td, "none.json", val=["zzz"])
        expect_raises(E.Refused, E.prepare, root, none, nsha, text="leak")      # val/ holds clip b, the manifest says zzz
        write_shards(Path(td) / "flat", clip_pairs(clips=("a", "b"), n=1))
        expect_raises(E.Refused, E.prepare, Path(td) / "flat", none, nsha, text="no pair")
        expect_raises(E.Refused, E.prepare, root, Path(td) / "missing.json", sha)
        mp.write_text(json.dumps({"val": ["b", "a"], "train": []}))
        expect_raises(E.Refused, E.prepare, root, mp, sha, text="sha mismatch")
        allp, info2 = E.prepare(root, None, None)
        assert not info2["frozen"] and len(allp) == 6 and "UNPROVEN" in info2["note"]
        mp, sha = _man(td)
        cmd = [sys.executable, str(ROOT / "scripts" / "rv_diffuse_eval.py"), "--pairs-dir", str(root), "--method", "identity", "--split-manifest", str(mp)]
        p = subprocess.run(cmd + ["--expected-split-sha", "f" * 64], capture_output=True, text=True)
        assert p.returncode == 2 and "REFUSED" in p.stderr and "sha mismatch" in p.stderr, (p.returncode, p.stderr)
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 2 and "sha mismatch" in p.stderr, "the default sha is Tracer's, not this manifest's"
        p = subprocess.run(cmd + ["--expected-split-sha", sha], capture_output=True, text=True)
        assert p.returncode == 3, p.stderr  # exit 3: verdict NOT JUDGED, < 10 effective blocks (prereg amendment 1)


def test_split_dir_leaks_refused() -> None:
    with tempfile.TemporaryDirectory() as td:
        mp, sha = _man(td)
        root = _tree(td, {"train": ["a", "b"], "val": ["b"]})             # a val clip under train/
        expect_raises(E.Refused, E.prepare, root, mp, sha, text="leak")
    with tempfile.TemporaryDirectory() as td:
        mp, sha = _man(td)
        root = _tree(td, {"train": ["a"], "val": ["b", "a"]})             # a train clip under val/
        expect_raises(E.Refused, E.prepare, root, mp, sha, text="leak")


def test_holdout_is_never_read_without_allow_flag() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _tree(td, {"train": ["a"], "val": ["b"], "holdout": ["h"]})
        mp, sha = _man(td, holdout=["h"])
        hold_files = sorted(str(f) for f in (root / "holdout").glob("*.npz"))
        train_files = sorted(str(f) for f in (root / "train").glob("*.npz"))
        log = []
        real = np.load
        E.np.load = lambda f, *a, **k: _SpyZ(real(f, *a, **k), str(f), log)
        try:
            got, info = E.prepare(root, mp, sha)
            assert {p["meta"]["clip"] for p in got} == {"b"} and info["loader"]["n_skipped_holdout"] == 2 and not info["holdout_pairs_read"], info
            assert {n for n, _unused in log} == set(hold_files + train_files + sorted(str(f) for f in (root / "val").glob("*.npz"))), "every shard's meta is read to find its clip"
            assert all(k == "meta" for n, k in log if n in hold_files + train_files), "holdout / train arrays were read without --allow-holdout"
            log.clear()
            got2, info2 = E.prepare(root, mp, sha, allow_holdout=True)
            assert {p["meta"]["clip"] for p in got2} == {"b", "h"} and info2["holdout_pairs_read"] and info2["scored_on"] == "val", "val + holdout mixed is not a holdout run"
            assert [1 for n, k in log if n in hold_files and k == "rv"], "with the flag the holdout arrays are read"
        finally:
            E.np.load = real
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_eval.py"), "--pairs-dir", str(root), "--method", "identity", "--split-manifest", str(mp), "--expected-split-sha", sha, "--out", str(Path(td) / "o.json")], capture_output=True, text=True)
        assert p.returncode == 3 and "FINAL AC: NOT JUDGED" in p.stdout, p.stdout + p.stderr  # exit 3: verdict NOT JUDGED, < 10 effective blocks (prereg amendment 1)
        assert json.loads((Path(td) / "o.json").read_text())["split"]["holdout_pairs_read"] is False, "the CLI never reads holdout unless --allow-holdout"
        bad, bsha = _man(td, "bad.json", holdout=["a"])
        expect_raises(E.Refused, E.prepare, root, bad, bsha, text="holdout clips also in train")
        bad2, bsha2 = _man(td, "bad2.json", holdout=["zzz"])
        expect_raises(E.Refused, E.prepare, root, bad2, bsha2, text="leak")
    with tempfile.TemporaryDirectory() as td:
        root = _tree(td, {"holdout": ["h"]})
        mp, sha = _man(td, val=["v"], train=["a"], holdout=["h"])
        got, info = E.prepare(root, mp, sha, allow_holdout=True)
        assert {p["meta"]["clip"] for p in got} == {"h"} and info["scored_on"] == "holdout" and info["label"] is None and info["final_ac"] == "judged on holdout only", info


def test_tuned_clip_runs_are_labelled_indicative() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _tree(td, {"train": ["a"], "val": ["clip015"]})
        mp, sha = _man(td, val=["clip015"])
        got, info = E.prepare(root, mp, sha)
        assert info["label"] == "INDICATIVE — tuned-on clip (clip015); not a held-out result", info["label"]
        got, info = E.prepare(root, mp, sha, tuned_clips="")
        assert info["label"] is None
        mp2, sha2 = _man(td, "m2.json", val=["clip015"], tuned_on=["clip015"])
        assert E.prepare(root, mp2, sha2, tuned_clips="")[1]["label"] is not None, "manifest tuned_on counts"
        out = Path(td) / "r.json"
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_eval.py"), "--pairs-dir", str(root), "--method", "baseline", "--split-manifest", str(mp), "--expected-split-sha", sha, "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 3, p.stderr  # exit 3: verdict NOT JUDGED, < 10 effective blocks (prereg amendment 1)
        j = json.loads(out.read_text(encoding="utf-8"))
        assert j["label"].startswith("INDICATIVE — tuned-on clip") and j["split"]["label"] == j["label"], j["label"]
        assert "**INDICATIVE — tuned-on clip" in p.stdout and j["final_ac"]["status"] == "NOT JUDGED"
        txt = E.gates_text([{**j, "method": "model", "tag": "x"}, {**j}])
        assert "INDICATIVE — tuned-on clip" in txt and "FINAL AC: **NOT JUDGED**" in txt


def test_loading_formats() -> None:
    with tempfile.TemporaryDirectory() as td:
        pairs = clip_pairs(n=2)
        write_shards(Path(td) / "single", pairs)
        write_shards(Path(td) / "stacked", pairs, stacked=True)
        write_shards(Path(td) / "noextra", pairs, with_extra=False)
        a, b = E.load_pairs(Path(td) / "single")[0], E.load_pairs(Path(td) / "stacked")[0]
        assert len(a) == len(b) == 4
        for x, y in zip(a, b):
            assert (x["rv"] == y["rv"]).all() and x["meta"] == y["meta"] and (x["labels"] == y["labels"]).all()
        ne = E.load_pairs(Path(td) / "noextra")[0]
        assert all(p["mem"] is None and p["labels"] is None for p in ne)
        (Path(td) / "bad").mkdir()
        np.savez(Path(td) / "bad" / "x.npz", meta=np.array("{}"), rv=pairs[0]["rv"])
        expect_raises(E.Refused, E.load_pairs, Path(td) / "bad", text="missing key")
        expect_raises(E.Refused, E.load_pairs, Path(td) / "nodir", text="no *.npz")


def test_dt_s_flags() -> None:
    s = M.dt_stats([0.0, 0.01, -0.05, 0.0501, 0.2, None], 0.05)
    assert s["n"] == 5 and s["n_over"] == 2 and abs(s["frac_over"] - 0.4) < 1e-12 and s["max"] == 0.2 and s["limit_s"] == 0.05, s
    assert M.dt_stats([None, None], 0.05) is None and M.dt_stats([], 0.05) is None
    pairs = [synth(i, clip="a", t=float(i), dt_s=d) for i, d in enumerate((0.0, 0.1, -0.2))]
    r = E.run_eval(pairs, lambda rv, v: rv.copy())
    assert r["dt_s"]["n_over"] == 2 and r["dt_s"]["p50"] == 0.1, r["dt_s"]
    g = E.ac_verdicts({**r, "peak_rss_mb": 1.0, "split": {"frozen": True}})
    assert g["D2_time_offset"]["status"] == "FAIL"
    assert E.run_eval([synth(0)], lambda rv, v: rv.copy())["dt_s"] is None


# ---- I7 / I12 methods ---------------------------------------------------------------------------------------------
def test_bad_method_outputs_refused() -> None:
    p = [synth(0)]
    expect_raises(E.Refused, E.run_eval, p, lambda rv, v: rv.astype(np.float32), text="uint8")
    expect_raises(E.Refused, E.run_eval, p, lambda rv, v: rv[:10], text="method output")
    expect_raises(E.Refused, E.run_eval, p, lambda rv, v: rv[..., 0], text="method output")
    expect_raises(E.Refused, E.run_eval, p, lambda rv, v: np.zeros((0, 64, 3), np.uint8), text="method output")
    # a method that edits its input in place must not change what the metrics compare against
    q = synth(0)
    rv0 = q["rv"].copy()

    def scribble(rv, v):
        rv[:] = 0
        return rv
    r = E.run_eval([q], scribble)
    assert (q["rv"] == rv0).all() and r["agg"]["rv_deviation"]["total"]["mean_abs_dev"] > 10.0


def test_fallback_baseline_runs_and_is_labeled() -> None:
    p = synth(0)
    out = E.fallback_baseline(p["rv"], p["valid"])
    assert out.shape == p["rv"].shape and out.dtype == np.uint8
    r = E.run_eval([p], E.fallback_baseline)
    ident = E.run_eval([p], lambda rv, v: rv.copy())
    assert r["agg"]["psnr_hole"] > ident["agg"]["psnr_hole"], "inpainting black holes must beat leaving them black"
    allv = np.ones_like(p["valid"])
    assert E.fallback_baseline(p["rv"], allv).shape == p["rv"].shape
    saved = sys.modules.pop("rv_diffuse_baselines", None)
    sys.modules["rv_diffuse_baselines"] = None            # not importable
    try:
        fn, info = E.method_baseline()
        assert fn is E.fallback_baseline and info["impl"].startswith("FALLBACK"), info
    finally:
        sys.modules.pop("rv_diffuse_baselines", None)
        if saved is not None:
            sys.modules["rv_diffuse_baselines"] = saved


class _FakeSmoother:
    calls: list = []
    ctor: list = []

    def __init__(self, checkpoint=None, adapter=None):
        _FakeSmoother.ctor.append({"checkpoint": checkpoint, "adapter": adapter})

    def eval(self):
        return self

    def smooth(self, rv, valid, steps=1):
        _FakeSmoother.calls.append(steps)
        return rv.copy()


class _NoAdapterSmoother:
    def __init__(self, checkpoint=None):
        pass


def _with_fake_model(cls):
    import types
    mod = types.ModuleType("gvd.rv_diffuse.model")
    if cls is not None:
        mod.RVSmoother = cls
    saved = sys.modules.get("gvd.rv_diffuse.model", "absent")
    sys.modules["gvd.rv_diffuse.model"] = mod if cls is not None else None
    return saved


def _restore_model(saved):
    if saved == "absent":
        sys.modules.pop("gvd.rv_diffuse.model", None)
    else:
        sys.modules["gvd.rv_diffuse.model"] = saved


def test_model_passthrough_and_skip() -> None:
    saved = _with_fake_model(_FakeSmoother)
    try:
        _FakeSmoother.calls.clear()
        _FakeSmoother.ctor.clear()
        fn, info = E.method_model(4, "/ckpt/x", "/lora/y")
        assert _FakeSmoother.ctor == [{"checkpoint": "/ckpt/x", "adapter": "/lora/y"}], _FakeSmoother.ctor
        p = synth(0)
        res = E.run_eval([p, synth(1)], fn, steps=4)
        assert _FakeSmoother.calls == [4, 4] and res["steps_k"] == 4
        assert abs(res["latency_ms"]["per_step_p50"] * 4 - res["latency_ms"]["frame_p50"]) < 1e-9, "per step = per frame / K"
        fn0, info0 = E.method_model(2)
        assert _FakeSmoother.ctor[-1] == {"checkpoint": None, "adapter": None}
        _restore_model(saved)
        saved = _with_fake_model(_NoAdapterSmoother)
        fn2, info2 = E.method_model(1, "/c", "/a")
        assert fn2 is None and "adapter" in info2["skipped"], info2
        _restore_model(saved)
        saved = _with_fake_model(None)                       # not importable
        fn3, info3 = E.method_model(1)
        assert fn3 is None and "not importable" in info3["skipped"], info3
    finally:
        _restore_model(saved)


def test_cli_identity_and_skip_and_compare() -> None:
    with tempfile.TemporaryDirectory() as td:
        write_shards(Path(td) / "pairs", clip_pairs(n=3))
        script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
        out = Path(td) / "ident.json"
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(Path(td) / "pairs"), "--method", "identity", "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 3, p.stderr  # exit 3: verdict NOT JUDGED, < 10 effective blocks (prereg amendment 1)
        j = json.loads(out.read_text())
        assert j["status"] == "ok" and j["n_pairs"] == 6 and j["peak_rss_mb"] > 0 and not j["split"]["frozen"]
        assert j["gates"]["D1_frozen_split"]["status"] == "UNPROVEN" and "| PSNR hole dB |" in p.stdout
        cmp_out = Path(td) / "cmp.json"
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(Path(td) / "pairs"), "--compare", "identity,baseline,model:zeroshot", "--out", str(cmp_out)], capture_output=True, text=True)
        assert p.returncode == 3, p.stderr  # exit 3: verdict NOT JUDGED, < 10 effective blocks (prereg amendment 1)
        rs = json.loads(cmp_out.read_text())
        assert [r["method"] for r in rs] == ["identity", "baseline", "model"] and rs[2]["tag"] == "zeroshot"
        if rs[2]["status"] == "skipped":
            assert "SKIP model:zeroshot" in p.stdout and "not importable" in rs[2]["skipped"]
        assert "### " not in p.stdout or "vs baseline" in p.stdout
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(Path(td) / "pairs"), "--compare", "identity,bogus"], capture_output=True, text=True)
        assert p.returncode == 2 and "unknown method" in p.stderr
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(Path(td) / "empty"), "--method", "identity"], capture_output=True, text=True)
        assert p.returncode == 2 and "REFUSED" in p.stderr


def test_compare_gates_text_uses_baseline() -> None:
    pairs = clip_pairs(n=2)
    base = {**E.run_eval(pairs, E.fallback_baseline), "method": "baseline", "tag": None, "status": "ok", "impl": "x", "peak_rss_mb": 10.0, "split": {"frozen": True}}
    good = {**E.run_eval(pairs, oracle(pairs)), "method": "model", "tag": "finetuned", "status": "ok", "impl": "fake", "peak_rss_mb": 10.0, "split": {"frozen": True}}
    txt = E.gates_text([base, good])
    assert "A1_hole_quality: **within_limit**" in txt and "A7_contradiction: **within_limit**" in txt, txt  # val run: NOT JUDGED, no PASS/FAIL words
    skipped = {"method": "model", "tag": "zeroshot", "status": "skipped", "skipped": "no model"}
    assert "zeroshot" not in E.gates_text([base, skipped])
    assert "NO BASELINE RUN" in E.gates_text([good])
    t = E.table([base, good])
    assert t.count("\n") > 15 and "finetuned" in t



# ---- survivors of mutation pass 1, killed here -----------------------------------------------------------------
def _ssim_reference(a, b):
    """Independent SSIM: explicit 11x11 gaussian (sigma 1.5, normalised), symmetric (reflect) padding, C1 = 6.5025, C2 = 58.5225."""
    g = np.exp(-((np.arange(11) - 5) ** 2) / (2 * 1.5 ** 2))
    k = np.outer(g, g)
    k /= k.sum()
    h, w = a.shape[:2]
    out = np.zeros((h, w))
    for ch in range(3):
        x = np.pad(a[..., ch].astype(np.float64), 5, mode="symmetric")
        y = np.pad(b[..., ch].astype(np.float64), 5, mode="symmetric")
        for i in range(h):
            for j in range(w):
                wx, wy = x[i:i + 11, j:j + 11], y[i:i + 11, j:j + 11]
                mx, my = (k * wx).sum(), (k * wy).sum()
                vx, vy = (k * wx * wx).sum() - mx * mx, (k * wy * wy).sum() - my * my
                cxy = (k * wx * wy).sum() - mx * my
                out[i, j] += ((2 * mx * my + 6.5025) * (2 * cxy + 58.5225)) / ((mx * mx + my * my + 6.5025) * (vx + vy + 58.5225))
    return out / 3.0


def test_ssim_matches_independent_reference() -> None:
    r = np.random.RandomState(4)
    for shape in ((12, 13, 3), (3, 20, 3), (1, 1, 3)):
        a = r.randint(0, 256, shape, dtype=np.uint8)
        b = np.clip(a.astype(np.int16) + r.randint(-40, 41, shape), 0, 255).astype(np.uint8)
        ref = _ssim_reference(a, b)
        assert abs(M.ssim_map(a, b) - ref).max() < 1e-9, shape
        assert abs(M.ssim(a, b) - ref.mean()) < 1e-9
    a = r.randint(0, 256, (12, 13, 3), dtype=np.uint8)
    b = np.clip(a.astype(np.int16) + r.randint(-40, 41, a.shape), 0, 255).astype(np.uint8)
    m = np.zeros((12, 13), np.uint8)
    m[2:6, 3:9] = 1
    assert abs(M.ssim(a, b, m) - _ssim_reference(a, b)[m != 0].mean()) < 1e-9, "masked SSIM averages the map over the mask only"
    assert M.PSNR_CAP == 100.0 and M.psnr(a, a) == 100.0
    # a difference far from the mask (> window radius) cannot touch the masked score
    c = a.copy()
    c[:, 30 - 20:] = 0
    wide = r.randint(0, 256, (10, 40, 3), dtype=np.uint8)
    wide2 = wide.copy()
    wide2[:, 30:] = 0
    mm = np.zeros((10, 40), np.uint8)
    mm[:, :20] = 1
    assert M.ssim(wide, wide2, mm) == 1.0 and M.ssim(wide, wide2) < 1.0


def test_lpips_lite_pinned_values() -> None:
    """Characterization pins (the metric is a proxy defined by this code): they guard the feature set, the levels and the masking."""
    a = synth(0)["target"]
    b = synth(0)["rv"]
    m = synth(0)["valid"]
    got = (M.lpips_lite(a, b), M.lpips_lite(a, b, m), M.lpips_lite(a, b, 1 - m))
    want = LPIPS_PINS
    assert all(abs(g - w) < 1e-9 for g, w in zip(got, want)), (got, want)
    # a step edge: colour, Laplacian and gradient channels all contribute; flat vs flat differs only in colour
    flat = np.full((16, 16, 3), 100, np.uint8)
    step = flat.copy()
    step[:, 8:] = 200
    s_ = M.lpips_lite(flat, step)
    assert abs(s_ - LPIPS_STEP_PIN) < 1e-9, s_


def test_consistency_gradient_limits_between() -> None:
    lab = np.zeros((30, 30), np.uint8)
    lab[2:28, 2:28] = 1
    v = np.ones((30, 30), np.uint8)
    ref = np.full((30, 30, 3), 100, np.uint8)

    def ramp(slope, x0, x1, axis=1):
        """Triangle wave of slope +-slope over [x0, x1) (zero mean-ish, returns to the reference level): gradient energy ~ slope * width / 24."""
        out = ref.astype(np.int16)
        i = np.arange(x1 - x0, dtype=np.int16)
        tri = slope * np.minimum(i, x1 - x0 - 1 - i)
        if axis == 1:
            out[:, x0:x1] += tri[None, :, None]
        else:
            out[x0:x1, :] += tri[:, None, None]
        return np.clip(out, 0, 255).astype(np.uint8)
    for x1, want in ((20, 0), (24, 1)):                  # slope 4: width 17 -> ~2.5 (< 3, > 2), width 21 -> ~3.2 (> 3)
        out = ramp(4, 3, x1)
        e = float(M._grad_mag(out)[3:27, 3:27].mean())
        assert (2.2 < e < 2.8) if want == 0 else (3.05 < e < 3.6), e
        assert M.label_consistency(out, lab, v, ref)["valid"]["n_inconsistent"] == want, (x1, e)
    # exactly 3.0 levels/px of added gradient energy is within the limit (float noise must not decide)
    exact = np.clip(100 + 3 * (np.arange(30)[None, :, None] - 15), 0, 255).astype(np.uint8).repeat(30, axis=0).repeat(3, axis=2)
    assert M.label_consistency(exact, lab, v, ref)["valid"]["n_inconsistent"] == 0
    # vertical texture counts too (gradient is 2D, not x only)
    assert M.label_consistency(ramp(4, 3, 27, axis=0), lab, v, ref)["valid"]["n_inconsistent"] == 1
    # ref_valid: a difference only where the reference is not valid is not inconsistent
    rvm = np.zeros((30, 30), np.uint8)
    rvm[:, :15] = 1
    out = ref.copy()
    out[:, 18:] = 255
    assert M.label_consistency(out, lab, v, ref, rvm)["valid"]["n_inconsistent"] == 0
    assert M.label_consistency(out, lab, v, ref)["valid"]["n_inconsistent"] == 1


def test_labels_reference_is_median_not_mean() -> None:
    rv = np.zeros((20, 20, 3), np.uint8)
    rv.flat[:] = 0
    rv[:12] = 255                                       # 60 % white, 40 % black: median 255, mean 153
    lab = np.ones((20, 20), np.uint8)
    v = np.ones((20, 20), np.uint8)
    out = np.full((20, 20, 3), 255, np.uint8)
    assert M.contradiction_labels(out, rv, v, lab)["valid"]["n_bad"] == 0
    out2 = np.zeros((20, 20, 3), np.uint8)
    assert M.contradiction_labels(out2, rv, v, lab)["valid"]["n_bad"] == 400


def test_rv_deviation_band_edges() -> None:
    p = synth(0)
    rv, v = p["rv"], p["valid"]
    for dev, want in ((16, 0.0), (17, 1.0)):
        o = rv.copy().astype(np.int16)
        o[:, :, 1] += dev
        o = np.clip(o, 0, 255)
        rv2 = np.clip(rv.astype(np.int16), 0, 238).astype(np.uint8)
        o2 = np.clip(rv2.astype(np.int16) + np.array([0, dev, 0]), 0, 255).astype(np.uint8)
        assert M.rv_deviation(o2, rv2, v)["total"]["frac_over"] == want, dev
    # a 16-px wavelength sinusoid of amplitude 20 survives a sigma-4 low-pass at ~0.29: mean abs ~3.7 (sigma 8 -> 0.09, sigma 2 -> 9)
    xx = np.arange(64)[None, :, None]
    wave = (20 * np.sin(2 * np.pi * xx / 16)).repeat(64, axis=0).repeat(3, axis=2)
    base = np.full((64, 64, 3), 128, np.uint8)
    out = np.clip(base + wave, 0, 255).astype(np.uint8)
    d = M.rv_deviation(out, base, np.ones((64, 64), np.uint8))
    assert 2.5 < d["low"]["mean_abs_dev"] < 5.0 and d["high"]["mean_abs_dev"] > 8.0, d


def test_latency_excludes_first_call_with_fake_clock() -> None:
    class Clock:
        def __init__(self, ticks):
            self.t = iter(ticks)

        def perf_counter(self):
            return next(self.t)
    saved = E.time
    try:
        pairs = [synth(i, clip="a", t=float(i)) for i in range(4)]
        E.time = Clock([0.0, 0.100, 1.0, 1.001, 2.0, 2.001, 3.0, 3.001])
        r = E.run_eval(pairs, lambda rv, v: rv.copy(), steps=2)
        lat = r["latency_ms"]
        assert abs(lat["first_call"] - 100.0) < 1e-6 and abs(lat["frame_p50"] - 1.0) < 1e-6 and abs(lat["frame_p95"] - 1.0) < 1e-6 and abs(lat["per_step_p50"] - 0.5) < 1e-6, lat
        E.time = Clock([0.0, 0.100, 1.0, 1.001])
        r2 = E.run_eval(pairs[:2], lambda rv, v: rv.copy())
        assert abs(r2["latency_ms"]["frame_p95"] - np.percentile([100.0, 1.0], 95)) < 1e-6, "with < 3 frames nothing is dropped"
    finally:
        E.time = saved


def test_final_ac_is_holdout_only() -> None:
    val_run = {"split": {"scored_on": "val", "final_ac": "NOT JUDGED (no holdout run)"}}
    assert E.final_verdict(val_run, {"A": {"status": "PASS"}})["status"] == "NOT JUDGED"
    ho = {"split": {"scored_on": "holdout"}, "bootstrap": {"block_s": 3.0, "effective_blocks": 12}}
    assert E.final_verdict(ho, {"A": {"status": "PASS"}, "B": {"status": "PASS"}})["status"] == "PASS"
    assert E.final_verdict(ho, {"A": {"status": "PASS"}, "B": {"status": "UNPROVEN"}})["status"] == "UNPROVEN"
    assert E.final_verdict(ho, {"A": {"status": "FAIL"}, "B": {"status": "UNPROVEN"}})["status"] == "FAIL"


# ---- block bootstrap -------------------------------------------------------------------------------------------------
def _ar1(n, phi, seed):
    r = np.random.RandomState(seed)
    e = r.randn(n)
    x = np.zeros(n)
    for i in range(n):
        x[i] = e[i] + (phi * x[i - 1] if i else 0.0)
    return x


def _width(ci):
    return ci["hi"] - ci["lo"]


def test_block_length_and_effective_blocks() -> None:
    ts = [i * 0.5 for i in range(100)]
    b = BS.Boot(["c"] * 100, ts, 3.0, 50, 1)
    assert b.L == 6 and b.info["block_slots"] == 6 and b.info["median_dt_s"] == 0.5 and b.info["effective_blocks"] == 16 and b.info["warning"] is None, b.info
    assert BS.Boot(["c"] * 100, ts, 1.0, 50, 1).L == 2 and BS.Boot(["c"] * 100, ts, 0.2, 50, 1).L == 1, "never below one slot"
    assert BS.Boot(["c"] * 100, ts, 3.0, 50, 1).info["block_s"] == 3.0 and BS.DEFAULT_BLOCK_S == 3.0 and BS.DEFAULT_B == 2000 and BS.DEFAULT_SEED == 20261215
    # cams sharing a timestamp are ONE slot: 200 pairs, 100 slots
    two = BS.Boot(["c"] * 200, [t for t in ts for _ in (0, 1)], 3.0, 50, 1)
    assert two.n_slots == 100 and two.info["n_pairs"] == 200 and two.L == 6
    # two clips: effective blocks add up; a short clip caps the block at its own length
    ts2 = [i * 0.5 for i in range(60)]
    t2 = BS.Boot(["x"] * 60 + ["y"] * 60, ts2 + ts2, 3.0, 50, 1)
    assert t2.info["effective_blocks"] == 2 * (60 // 6) == 20 and t2.info["warning"] is None
    short = BS.Boot(["x"] * 4 + ["y"] * 60, ts2[:4] + ts2, 3.0, 50, 1)
    assert short.info["effective_blocks"] == 4 // 4 + 60 // 6, short.info
    # fewer than 10 effective blocks warns; exactly 10 does not
    few = BS.Boot(["c"] * 30, [i * 0.5 for i in range(30)], 3.0, 50, 1)
    assert few.info["effective_blocks"] == 5 and "only 5 effective blocks" in few.info["warning"], few.info
    ten = BS.Boot(["c"] * 60, ts2, 3.0, 50, 1)
    assert ten.info["effective_blocks"] == 10 and ten.info["warning"] is None
    # a single timestamp per clip has no gap: one-slot blocks
    one = BS.Boot(["c", "d"], [5.0, 9.0], 3.0, 50, 1)
    assert one.L == 1 and one.info["median_dt_s"] is None
    expect_raises(ValueError, BS.Boot, ["c"], [0.0], 0.0, 10, 1, text="block_s")
    expect_raises(ValueError, BS.make_slots, ["a"], [1.0, 2.0], text="timestamps")


def test_block_resamples_are_circular_contiguous_and_per_clip() -> None:
    clip = np.array([0] * 7 + [1] * 5)
    idx = BS.resample_slot_index(clip, 3, 400, 7)
    assert idx.shape == (400, 12)
    assert idx[:, :7].min() >= 0 and idx[:, :7].max() <= 6 and idx[:, 7:].min() >= 7 and idx[:, 7:].max() <= 11, "clips never mix"
    first = idx[:, :6].reshape(400, 2, 3)                 # two whole blocks of three (the third is trimmed)
    step = (np.diff(first, axis=2)) % 7
    assert (step == 1).all(), "each block is contiguous modulo the clip length"
    assert ((first[:, :, 1] - first[:, :, 0]) < 0).any(), "blocks wrap around the end of the clip (circular)"
    assert (idx == BS.resample_slot_index(clip, 3, 400, 7)).all() and not (idx == BS.resample_slot_index(clip, 3, 400, 8)).all()
    one = BS.resample_slot_index(np.array([0] * 5), 1, 50, 1)
    assert one.shape == (50, 5)
    expect_raises(ValueError, BS.resample_slot_index, clip, 3, 0, 1, text="B must")


def test_ci_helpers() -> None:
    ts = list(np.arange(40) * 1.0)
    b = BS.Boot(["c"] * 40, ts, 3.0, 400, 3)
    assert b.ci([2.0] * 40) == {"point": 2.0, "lo": 2.0, "hi": 2.0, "n": 40}
    x = np.random.RandomState(0).randn(40)
    c = b.ci(list(x))
    assert abs(c["point"] - x.mean()) < 1e-12 and c["lo"] < c["point"] < c["hi"] and c["n"] == 40
    assert b.ci([None] * 40) is None and b.ci([None, 1.0] + [None] * 38)["n"] == 1
    num, den = list(np.arange(40.0)), [2.0] * 40
    r = b.ci(num, den)
    assert abs(r["point"] - 0.5 * np.arange(40.0).mean()) < 1e-12
    d = b.ci_diff(list(x), list(x))
    assert d["point"] == 0.0 and d["lo"] == 0.0 and d["hi"] == 0.0
    sc = b.ci_diff([1.0] * 40, [2.0] * 40, 0.5)
    assert sc["point"] == 0.0, "a - 0.5 b"
    miss = b.ci_diff([1.0, None] + [1.0] * 38, [1.0] * 40)
    assert miss["n"] == 39, "pairs with a missing side are dropped from both"
    expect_raises(ValueError, b.ci, [1.0] * 3, text="length")
    # cams sharing a timestamp move together: values 0 and 10 at every t => every resample mean is exactly 5
    b2 = BS.Boot(["c"] * 80, [t for t in range(40) for _ in (0, 1)], 3.0, 200, 5)
    c2 = b2.ci([0.0, 10.0] * 40)
    assert c2["lo"] == c2["hi"] == c2["point"] == 5.0, c2
    # intervals are percentile 2.5 / 97.5 of the resampled statistic
    lo, hi = BS.ALPHA_PCT
    assert (lo, hi) == (2.5, 97.5)


def test_block_bootstrap_wider_than_iid_under_autocorrelation() -> None:
    n = 600
    ts = list(np.arange(n) * 1.0)
    ratios_ar, ratios_white = [], []
    for seed in range(5):
        blk = BS.Boot(["c"] * n, ts, 15.0, 600, 11 + seed)      # L = 15
        iid = BS.Boot(["c"] * n, ts, 1.0, 600, 11 + seed)       # L = 1: the iid resample
        assert blk.L == 15 and iid.L == 1
        ratios_ar.append(_width(blk.ci(list(_ar1(n, 0.9, seed)))) / _width(iid.ci(list(_ar1(n, 0.9, seed)))))
        ratios_white.append(_width(blk.ci(list(_ar1(n, 0.0, 100 + seed)))) / _width(iid.ci(list(_ar1(n, 0.0, 100 + seed)))))
    assert min(ratios_ar) > 1.5, f"AR(1) phi=0.9: block CI must be clearly wider than iid, ratios {ratios_ar}"
    assert all(0.75 < r < 1.35 for r in ratios_white), f"uncorrelated: widths must roughly match, ratios {ratios_white}"
    assert np.mean(ratios_ar) > 2 * np.mean(ratios_white) - 1.0


def test_flicker_streams_are_per_cam() -> None:
    a = synth(1)["target"]
    b = 255 - a
    pairs = []
    for ti in range(4):
        for cam, img in (("left", a), ("right", b)):
            q = synth(0, clip="c", t=float(ti))
            q["target"] = img.copy()
            q["rv"] = img.copy()
            q["valid"] = np.ones_like(q["valid"])
            q["meta"]["cam"] = cam
            pairs.append(q)
    r = E.run_eval(E.order_pairs(pairs), lambda rv, v: rv.copy())
    assert r["agg"]["flicker"]["out"] == 0.0 and r["agg"]["flicker"]["excess"] == 0.0 and r["agg"]["flicker"]["n"] == 6, r["agg"]["flicker"]
    assert M.flicker([a, b], [a, b])["out"] > 10, "mixing the two cams would have measured the cam difference"
    assert r["agg"]["flicker"]["median_gap_s"] == 1.0


def test_contradiction_verdict_uses_interval() -> None:
    contra = {"mem": {"valid": {"frac": 0.04}, "hole": {"frac": None}}, "labels": {"valid": {"frac": None}, "hole": {"frac": None}}, "consistency": {"valid": {"frac": None}, "hole": {"frac": None}}}
    ci = lambda hi: {"mem": {"valid": {"point": 0.04, "lo": 0.0, "hi": hi}, "hole": None}}  # noqa: E731
    assert E.contradiction_verdict(contra, ci(0.05))["status"] == "PASS"
    v = E.contradiction_verdict(contra, ci(0.0501))
    assert v["status"] == "UNPROVEN" and "straddles" in v["detail"], v
    assert E.contradiction_verdict(contra)["status"] == "PASS", "no interval given: point value only"
    contra["mem"]["valid"]["frac"] = 0.06
    assert E.contradiction_verdict(contra, ci(0.2))["status"] == "FAIL", "a point value over the limit fails whatever the interval"
    assert E.ac_verdicts({**_res(status="UNPROVEN")}, None)["A7_contradiction"]["status"] == "UNPROVEN"


def test_paired_bounds_and_bootstrap_fields() -> None:
    pairs = clip_pairs(clips=("a", "b"), n=6)
    ident = E.run_eval(pairs, lambda rv, v: rv.copy())
    base = E.run_eval(pairs, E.fallback_baseline)
    assert ident["bootstrap"]["resamples"] == 2000 and ident["bootstrap"]["seed"] == 20261215 and ident["bootstrap"]["block_s"] == 3.0
    assert ident["bootstrap"]["effective_blocks"] == 2 * (6 // min(6, ident["bootstrap"]["block_slots"])) and ident["bootstrap"]["warning"], "12 pairs: far fewer than 10 blocks"
    for k, c in ident["ci"].items():
        if k != "contradiction" and c is not None:
            assert c["lo"] <= c["point"] + 1e-9 and c["point"] <= c["hi"] + 1e-9, (k, c)
    assert abs(ident["ci"]["psnr_hole"]["point"] - ident["agg"]["psnr_hole"]) < 1e-9
    again = E.run_eval(pairs, lambda rv, v: rv.copy())
    assert again["ci"] == ident["ci"] and again["series"] == ident["series"], "deterministic with a fixed seed"
    pb = E.paired_bounds(base, ident)
    assert pb["psnr_hole_delta"]["point"] > 5.0 and pb["psnr_hole_delta"]["lo"] > 1.0, "inpainting black holes beats leaving them"
    same = E.paired_bounds(ident, ident)
    assert same["psnr_hole_delta"] == {"point": 0.0, "lo": 0.0, "hi": 0.0, "n": 12} and same["flicker_delta"]["hi"] == 0.0
    g = E.ac_verdicts({**base, "split": {"frozen": True}, "peak_rss_mb": 1.0}, ident)
    assert g["A1_hole_quality"]["status"] == "PASS", g["A1_hole_quality"]
    other = E.run_eval(pairs[:-1], lambda rv, v: rv.copy())
    expect_raises(E.Refused, E.paired_bounds, other, ident, text="different pair lists")
    g2 = E.ac_verdicts({**base, "split": {"frozen": True}, "peak_rss_mb": 1.0}, {k: v for k, v in ident.items() if k != "series"})
    assert g2["A1_hole_quality"]["status"] == "UNPROVEN", "no series => no paired interval => unproven, never a pass"


# ---- hypothesis properties ---------------------------------------------------------------------------------------------
def _hyp_props() -> None:
    cfg = dict(max_examples=60, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))

    def img(seed, h, w, mode):
        r = np.random.RandomState(seed)
        if mode == 0:
            return r.randint(0, 256, (h, w, 3), dtype=np.uint8)
        return np.full((h, w, 3), (0, 128, 255)[mode - 1], np.uint8)

    dims = st.integers(1, 20)

    @settings(**cfg)
    @given(st.integers(0, 10 ** 6), dims, dims, st.integers(0, 3), st.integers(0, 3), st.integers(0, 10 ** 6), st.floats(0, 1))
    def prop_metrics(seed, h, w, ma, mb, mseed, pv):
        a, b = img(seed, h, w, ma), img(seed + 1, h, w, mb)
        valid = (np.random.RandomState(mseed).rand(h, w) < pv).astype(np.uint8)
        res = M.pair_metrics(a, valid, b, a)
        for k, x in res.items():
            if isinstance(x, float):
                assert np.isfinite(x), (k, x)
        vm, hm = M.region_masks(valid)
        assert (vm ^ hm).all()
        assert (res["psnr_valid"] is None) == (not valid.any()) and (res["psnr_hole"] is None) == bool(valid.all())
        r2 = M.pair_metrics(a, valid, b, a)
        assert res == r2
        assert abs(M.ssim(a, b) - M.ssim(b, a)) < 1e-12 and -1 <= M.ssim(a, b) <= 1
        assert M.psnr(a, b) == M.psnr(b, a) and 0 <= M.psnr(a, b) <= M.PSNR_CAP
        assert abs(M.lpips_lite(a, b) - M.lpips_lite(b, a)) < 1e-12
        assert M.ssim(a, a) == 1.0 and M.psnr(a, a) == M.PSNR_CAP and M.lpips_lite(a, a) == 0.0
        if valid.any():
            d = M.rv_deviation(a, a, valid)
            assert all(d[b_]["mean_abs_dev"] == 0.0 for b_ in ("total", "low", "high"))

    @settings(**cfg)
    @given(st.integers(0, 10 ** 6), st.integers(2, 12), st.integers(2, 12), st.integers(1, 5))
    def prop_flicker_static(seed, h, w, n):
        a = img(seed, h, w, 0)
        f = M.flicker([a] * n, [a] * n) if n >= 2 else None
        assert f is None or f["excess"] == 0.0 and f["out"] == 0.0

    @settings(**cfg)
    @given(st.integers(0, 10 ** 6), st.integers(1, 12), st.integers(1, 12), st.integers(0, 255))
    def prop_mem_frac(seed, h, w, dev):
        mem = img(seed, h, w, 0)
        out = np.clip(mem.astype(np.int16) + dev, 0, 255).astype(np.uint8)
        eff = np.abs(out.astype(np.int16) - mem.astype(np.int16)).max(axis=2)
        mv = np.ones((h, w), np.uint8)
        r = M.contradiction_mem(out, mem, mv, mv)["valid"]
        assert r["n_bad"] == int((eff > M.MEM_DEV_THRESH).sum()) and 0.0 <= r["frac"] <= 1.0
        assert M.contradiction_mem(mem, mem, mv, mv)["valid"]["frac"] == 0.0
        assert M.contradiction_mem(mem, mem, mv, np.zeros((h, w), np.uint8))["hole"]["frac"] == 0.0

    @settings(**cfg)
    @given(st.integers(10, 24), st.integers(10, 24), st.integers(60, 190), st.integers(30, 60))
    def prop_flat_class_texture_flagged(h, w, base_c, amp):
        """A checker of amplitude >= 30 painted over a whole flat class is always inconsistent; a clean copy never is."""
        ref = np.full((h, w, 3), base_c, np.uint8)
        lab = np.ones((h, w), np.uint8)
        yy, xx = np.mgrid[0:h, 0:w]
        sign = np.where((yy // 2 + xx // 2) % 2 == 0, 1, -1)
        out = (base_c + sign * amp)[..., None].repeat(3, axis=2).astype(np.uint8)
        v = np.ones((h, w), np.uint8)
        r = M.label_consistency(out, lab, v, ref)["valid"]
        assert r["n_entries"] == 1 and r["n_inconsistent"] == 1, (r, h, w, base_c, amp)
        assert M.label_consistency(ref, lab, v, ref)["valid"]["n_inconsistent"] == 0

    @settings(**cfg)
    @given(st.integers(0, 10 ** 6), st.integers(1, 60), st.floats(0.5, 20.0), st.integers(1, 3), st.floats(0.1, 2.0))
    def prop_boot_ci_ordered(seed, n, block_s, cams, dt):
        """For any series / block length: lo <= point <= hi, both inside [min, max] of the data, deterministic, None-safe."""
        r = np.random.RandomState(seed)
        vals = [None if r.rand() < 0.2 else float(r.randn()) for _ in range(n * cams)]
        b = BS.Boot(["c"] * (n * cams), [i // cams * dt for i in range(n * cams)], block_s, 60, seed)
        c = b.ci(vals)
        got = [v for v in vals if v is not None]
        if not got:
            assert c is None
            return
        assert c["lo"] - 1e-9 <= c["point"] <= c["hi"] + 1e-9 and min(got) - 1e-9 <= c["lo"] and c["hi"] <= max(got) + 1e-9, (c, min(got), max(got))
        assert c == BS.Boot(["c"] * (n * cams), [i // cams * dt for i in range(n * cams)], block_s, 60, seed).ci(vals)

    prop_boot_ci_ordered()
    prop_metrics()
    prop_flicker_static()
    prop_mem_frac()
    prop_flat_class_texture_flagged()


def test_hypothesis_props() -> None:
    import os
    if given is not None:
        _hyp_props()
        return
    on = lambda k: os.environ.get(k, "").strip().lower() in ("1", "true", "yes")  # noqa: E731
    if on("CI") or on("GITHUB_ACTIONS"):
        raise AssertionError("FAIL hypothesis_properties: hypothesis is not installed under CI (requirements-dev.txt pins it)")
    skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")


def _boot_res(n, **series):
    return {"pair_meta": {"clip": ["a"] * n, "t": [0.5 * i for i in range(n)]}, "series": series,
            "bootstrap": {"block_s": 5.0, "resamples": 300, "seed": 7}}


def test_paired_bounds_values_signs_and_params() -> None:
    n = 40
    f = lambda v: [v] * n  # noqa: E731
    cand = _boot_res(n, psnr_hole=f(30.0), psnr_valid=f(40.0), lpips_lite_hole=f(0.095), seam=f(0.11), flicker_excess=f(3.0))
    base = _boot_res(n, psnr_hole=f(28.0), psnr_valid=f(41.0), lpips_lite_hole=f(0.1), seam=f(0.1), flicker_excess=f(1.0))
    pb = E.paired_bounds(cand, base)
    want = {"psnr_hole_delta": 2.0, "psnr_valid_delta": -1.0, "lpips_hole_excess": 0.095 - 0.9 * 0.1, "seam_excess": 0.11 - 1.05 * 0.1,
            "flicker_excess": 3.0, "flicker_delta": 2.0}
    for k, v in want.items():
        assert abs(pb[k]["point"] - v) < 1e-9 and abs(pb[k]["lo"] - v) < 1e-9 and abs(pb[k]["hi"] - v) < 1e-9, (k, pb[k], v)
    r = np.random.RandomState(3)
    x = np.cumsum(r.randn(n)) * 0.2
    cand = _boot_res(n, psnr_hole=list(x), psnr_valid=list(x), lpips_lite_hole=list(x), seam=list(x), flicker_excess=list(x))
    base = _boot_res(n, psnr_hole=f(0.0), psnr_valid=f(0.0), lpips_lite_hole=f(0.0), seam=f(0.0), flicker_excess=f(0.0))
    pb = E.paired_bounds(cand, base)
    direct = BS.Boot(["a"] * n, [0.5 * i for i in range(n)], 5.0, 300, 7).ci_diff(list(x), f(0.0))
    wrong = BS.Boot(["a"] * n, [0.5 * i for i in range(n)], 1.0, 300, 7).ci_diff(list(x), f(0.0))
    assert pb["psnr_hole_delta"] == direct and direct != wrong, "paired bounds use the run's block length / resamples / seed"
    base["pair_meta"]["t"][0] = 99.0
    expect_raises(E.Refused, E.paired_bounds, cand, base, text="different pair lists")


def test_bootstrap_edges_and_warning_threshold() -> None:
    assert BS.block_len_slots(0.5, 1.8) == 4 and BS.block_len_slots(0.5, 1.7) == 3, "round, not floor"
    assert BS.block_len_slots(0.5, 0.1) == 1 and BS.block_len_slots(None, 5.0) == 1 and BS.block_len_slots(0.0, 5.0) == 1
    expect_raises(ValueError, BS.block_len_slots, 0.5, 0.0)
    z = np.zeros(4, dtype=np.int64)
    assert BS.median_dt(z, np.array([0.0, 0.0, 0.5, 0.5])) == 0.5, "zero gaps are not frame gaps"
    assert BS.median_dt(np.zeros(5, dtype=np.int64), np.array([0.0, 0.5, 1.0, 1.5, 6.5])) == 0.5, "median, not mean"
    assert BS.median_dt(np.zeros(1, dtype=np.int64), np.array([0.0])) is None
    b9 = BS.Boot(["a"] * 18, [float(i) for i in range(18)], 2.0, 50, 1)
    b10 = BS.Boot(["a"] * 20, [float(i) for i in range(20)], 2.0, 50, 1)
    assert b9.info["effective_blocks"] == 9 and b9.info["warning"], "9 blocks warn"
    assert b10.info["effective_blocks"] == 10 and b10.info["warning"] is None, "10 blocks do not"
    assert b10.info["circular"] is True
    assert b10.ci([1.0] * 20, [0.0] * 20) is None, "zero denominator"
    c = b10.ci([1.0, 2.0, 3.0, 4.0] * 5, [1.0, None, 1.0, 1.0] * 5)
    assert c is not None and abs(c["point"] - 8 / 3) < 1e-9 and np.isfinite(c["lo"]) and np.isfinite(c["hi"]), c
    c2 = b10.ci([5.0, None] * 10)
    assert c2["point"] == 5.0 and c2["n"] == 10


def test_manifest_holdout_overlaps_and_default_sha() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _tree(td, {"train": ["a"], "val": ["b"]})
        mv, shv = _man(td, "hv.json", holdout=["b"])
        expect_raises(E.Refused, E.prepare, root, mv, shv, text="holdout clips also in train/val")
        mt, sht = _man(td, "ht.json", holdout=["a"])
        expect_raises(E.Refused, E.prepare, root, mt, sht, text="holdout clips also in train/val")
        mp, sha = _man(td)
        old = E.DEFAULT_SPLIT_SHA
        E.DEFAULT_SPLIT_SHA = sha
        try:
            got, info = E.prepare(root, mp)
            assert info["sha256"] == sha and {p["meta"]["clip"] for p in got} == {"b"}, "expected sha defaults to DEFAULT_SPLIT_SHA"
        finally:
            E.DEFAULT_SPLIT_SHA = old
        expect_raises(E.Refused, E.prepare, root, mp, text="sha")
    with tempfile.TemporaryDirectory() as td:
        root = _tree(td, {"holdout": ["h"]})
        mp, sha = _man(td, val=["v"], train=["a"], holdout=["h"])
        orig = E.load_pairs
        E.load_pairs = lambda d, m, allow, st: orig(d, m, True, st)  # a loader bug that reads holdout anyway
        try:
            got, info = E.prepare(root, mp, sha)
        finally:
            E.load_pairs = orig
        assert got and info["scored_on"] == "val" and info["final_ac"].startswith("NOT JUDGED"), "no --allow-holdout: never a holdout run"


def test_verdict_tolerates_missing_interval_entries_and_gap_sign() -> None:
    contra = {"mem": {"valid": {"frac": 0.04}, "hole": {"frac": 0.01}}, "labels": {"valid": {"frac": None}, "hole": {"frac": None}}, "consistency": {"valid": {"frac": None}, "hole": {"frac": None}}}
    for ci in ({}, {"mem": None}, {"mem": {"valid": None}}, {"mem": {"valid": None, "hole": None}}):
        assert E.contradiction_verdict(contra, ci)["status"] == "PASS", ci
    a = synth(1)["target"]
    pairs = []
    for ti in range(4):
        q = synth(0, clip="c", t=float(ti))
        q["target"] = a.copy()
        q["rv"] = a.copy()
        pairs.append(q)
    r = E.run_eval(list(reversed(E.order_pairs(pairs))), lambda rv, v: rv.copy())
    assert r["agg"]["flicker"]["median_gap_s"] == 1.0, "gap is a magnitude whatever the list order"


def _block_pairs(d, blocks):
    """One clip, one cam, dt = 1 s, block 3.0 s = 3 slots => effective blocks = n_slots // 3. n_slots = 3 * blocks."""
    pairs = [synth(seed=i, clip="h", t=float(i)) for i in range(3 * blocks)]
    write_shards(Path(d) / "pairs", pairs)
    return Path(d) / "pairs"


def test_block_rule_boundary_9_10_11() -> None:
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    for blocks, want_rc in ((9, 3), (10, 3), (11, 3)):  # no holdout run: NOT JUDGED whatever the block count
        with tempfile.TemporaryDirectory() as td:
            pd = _block_pairs(td, blocks)
            out = Path(td) / "o.json"
            p = subprocess.run([sys.executable, script, "--pairs-dir", str(pd), "--method", "identity", "--out", str(out)], capture_output=True, text=True)
            j = json.loads(out.read_text())
            assert j["bootstrap"]["effective_blocks"] == blocks, (blocks, j["bootstrap"])
            assert p.returncode == want_rc, (blocks, p.returncode, p.stdout[-600:], p.stderr)
            if blocks < 10:
                assert f"NOT JUDGED: {blocks} blocks < 10" in p.stdout and "VERDICT REFUSED" in p.stdout, p.stdout
                assert j["final_ac"]["status"] == "NOT JUDGED" and j["verdict_exit"] == 3, j["final_ac"]
                assert "| PSNR hole dB |" in p.stdout, "indicative metrics still print"
            else:
                assert "VERDICT REFUSED" in p.stdout and j["final_ac"]["status"] == "NOT JUDGED", p.stdout
            # compare mode propagates the same verdict exit
            p2 = subprocess.run([sys.executable, script, "--pairs-dir", str(pd), "--compare", "identity,baseline"], capture_output=True, text=True)
            assert p2.returncode == want_rc, (blocks, p2.returncode, p2.stderr)
            assert (want_rc == 0) or ("VERDICT REFUSED" in p2.stdout)


def test_block_rule_never_shrinks_block_length_and_holdout() -> None:
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        pd = _block_pairs(td, 9)
        # shrinking the block to 1 s would give 27 blocks; the verdict must still be NOT JUDGED
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(pd), "--method", "identity", "--block-s", "1.0"], capture_output=True, text=True)
        assert p.returncode == 2 and "REFUSED" in p.stderr and "--block-s" in p.stderr, (p.returncode, p.stderr)
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(pd), "--method", "identity", "--block-s", "1.0", "--exploratory"], capture_output=True, text=True)
        assert p.returncode == 3 and "NOT AC" in p.stdout, (p.returncode, p.stdout[-500:])
    # unit level: holdout run with 9 blocks is NOT JUDGED; with 10 blocks the gates decide
    ho = {"split": {"scored_on": "holdout"}, "bootstrap": {"block_s": 3.0, "effective_blocks": 9}}
    assert E.final_verdict(ho, {"A": {"status": "PASS"}})["status"] == "NOT JUDGED"
    ho["bootstrap"]["effective_blocks"] = 10
    assert E.final_verdict(ho, {"A": {"status": "PASS"}})["status"] == "PASS"
    assert E.blocks_not_judged({"bootstrap": {"block_s": 3.0, "effective_blocks": 9}}) == "NOT JUDGED: 9 blocks < 10"
    assert E.blocks_not_judged({"bootstrap": {"block_s": 3.0, "effective_blocks": 10}}) is None
    assert E.verdict_exit([{"status": "ok", "split": {"scored_on": "holdout"}, "bootstrap": {"block_s": 3.0, "effective_blocks": 11}}]) == 0
    assert E.verdict_exit([{"status": "ok", "split": {"scored_on": "val"}, "bootstrap": {"block_s": 3.0, "effective_blocks": 11}}]) == 3, "not a holdout run: NOT JUDGED"
    assert E.verdict_exit([{"status": "skipped"}]) == 0


def test_per_camera_rows_missing_camera_is_na() -> None:
    pairs = []
    for ti in range(3):
        for cam in ("pillarL", "pillarR"):
            q = synth(seed=ti, clip="c", t=float(ti))
            q["meta"]["cam"] = cam
            pairs.append(q)
    r = E.run_eval(E.order_pairs(pairs), lambda rv, v: rv.copy())
    rows = {row["cam"]: row for row in E.camera_breakdown(r)}
    assert list(rows) == ["pillarL", "pillarR", "chase"], list(rows)
    assert rows["chase"]["n"] == 0 and rows["chase"]["psnr_hole"] is None
    assert rows["pillarL"]["n"] == 3 and rows["pillarR"]["n"] == 3
    idx = [i for i, c in enumerate(r["pair_meta"]["cam"]) if c == "pillarL"]
    assert abs(rows["pillarL"]["psnr_hole"] - float(np.mean([r["series"]["psnr_hole"][i] for i in idx]))) < 1e-12
    txt = E.camera_table([{**r, "method": "identity", "status": "ok"}])
    assert "| identity | chase | 0 | n/a | n/a | n/a | n/a | n/a | n/a |" in txt, txt
    # a camera missing entirely from the data (pillarR) is still listed as n/a
    only = [q for q in pairs if q["meta"]["cam"] == "pillarL"]
    r2 = E.run_eval(only, lambda rv, v: rv.copy())
    rows2 = {row["cam"]: row for row in E.camera_breakdown(r2)}
    assert rows2["pillarR"]["n"] == 0 and rows2["chase"]["n"] == 0 and rows2["pillarL"]["n"] == 3
    # an unexpected camera is appended, not dropped
    extra = synth(seed=9, clip="c", t=0.0)
    extra["meta"]["cam"] = "front"
    r3 = E.run_eval(only + [extra], lambda rv, v: rv.copy())
    assert [row["cam"] for row in E.camera_breakdown(r3)] == ["pillarL", "pillarR", "chase", "front"]
    # CLI prints the table
    with tempfile.TemporaryDirectory() as td:
        write_shards(Path(td) / "pairs", pairs)
        p = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_eval.py"), "--pairs-dir", str(Path(td) / "pairs"), "--method", "identity"], capture_output=True, text=True)
        assert "| identity | chase | 0 | n/a |" in p.stdout, p.stdout


def test_prereg_bootstrap_params_refused_unless_exploratory() -> None:
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        pd = _block_pairs(td, 12)  # 12 blocks: enough, so only the parameter rule decides
        base = [sys.executable, script, "--pairs-dir", str(pd), "--method", "identity"]
        p = subprocess.run(base, capture_output=True, text=True)
        assert p.returncode == 3 and "FINAL AC: NOT JUDGED" in p.stdout, (p.returncode, p.stdout[-400:], p.stderr)  # not a holdout run
        for flag, val in (("--block-s", "1.0"), ("--block-s", "6.0"), ("--bootstrap-b", "1999"), ("--bootstrap-b", "500"), ("--bootstrap-seed", "1"), ("--bootstrap-seed", "20261216")):
            p = subprocess.run(base + [flag, val], capture_output=True, text=True)
            assert p.returncode == 2 and "REFUSED" in p.stderr and flag in p.stderr and "prereg" in p.stderr, (flag, val, p.returncode, p.stderr)
            # compare mode refuses too
            p = subprocess.run([sys.executable, script, "--pairs-dir", str(pd), "--compare", "identity,baseline", flag, val], capture_output=True, text=True)
            assert p.returncode == 2 and "REFUSED" in p.stderr, (flag, val, p.returncode, p.stderr)
        # explicit prereg values are accepted
        p = subprocess.run(base + ["--block-s", "3.0", "--bootstrap-b", "2000", "--bootstrap-seed", "20261215"], capture_output=True, text=True)
        assert p.returncode == 3, (p.returncode, p.stderr)  # accepted parameters, but not a holdout run
        # exploratory: allowed, labelled NOT AC, verdict NOT JUDGED
        out = Path(td) / "x.json"
        p = subprocess.run(base + ["--block-s", "1.0", "--exploratory", "--out", str(out)], capture_output=True, text=True)
        j = json.loads(out.read_text())
        assert "NOT AC" in p.stdout and j["exploratory"] is True and j["final_ac"]["status"] == "NOT JUDGED", (p.returncode, p.stdout[:400])
        assert p.returncode == 3, p.returncode
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(pd), "--compare", "identity,baseline", "--bootstrap-seed", "5", "--exploratory"], capture_output=True, text=True)
        assert "NOT AC" in p.stdout and p.returncode == 3, (p.returncode, p.stdout[:300], p.stderr)
        # --exploratory with prereg values is still labelled NOT AC
        p = subprocess.run(base + ["--exploratory"], capture_output=True, text=True)
        assert "NOT AC" in p.stdout and p.returncode == 3, (p.returncode, p.stdout[:300])


def test_block_length_rule_and_exit_aggregation_direct() -> None:
    # a stored result with a non-prereg block length (e.g. loaded via --compare *.json) is NOT JUDGED even with enough blocks
    odd = {"status": "ok", "bootstrap": {"block_s": 1.0, "effective_blocks": 40}}
    assert E.blocks_not_judged(odd) == "NOT JUDGED: block length 1.0 s is not the fixed 3.0 s"
    good = {"status": "ok", "split": {"scored_on": "holdout"}, "bootstrap": {"block_s": 3.0, "effective_blocks": 40}}
    short = {"status": "ok", "bootstrap": {"block_s": 3.0, "effective_blocks": 9}}
    assert E.blocks_not_judged(good) is None
    assert E.final_verdict({**odd, "split": {"scored_on": "holdout"}}, {"A": {"status": "PASS"}})["status"] == "NOT JUDGED"
    assert E.verdict_exit([good]) == 0
    assert E.verdict_exit([good, short]) == 3, "one refused result refuses the verdict"
    assert E.verdict_exit([short, good]) == 3
    assert E.verdict_exit([good, odd]) == 3
    assert E.verdict_exit([]) == 0
    assert E.verdict_exit([{"status": "skipped"}, good]) == 0
    assert E.verdict_exit([{"status": "skipped"}]) == 0


def _holdout_tree(td, blocks):
    """pairs/holdout/ with one clip 'h', one cam, dt = 1 s: effective blocks = n_slots // 3."""
    root = Path(td) / "pairs"
    write_shards(root / "holdout", [synth(seed=i, clip="h", t=float(i)) for i in range(3 * blocks)])
    mp, sha = _man(td, val=["v"], train=["a"], holdout=["h"])
    return root, mp, sha


def test_holdout_boundary_9_10_11_exit_codes() -> None:
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    for blocks in (9, 10, 11):
        with tempfile.TemporaryDirectory() as td:
            root, mp, sha = _holdout_tree(td, blocks)
            cmd = [sys.executable, script, "--pairs-dir", str(root), "--split-manifest", str(mp), "--expected-split-sha", sha, "--allow-holdout"]
            p = subprocess.run(cmd + ["--method", "identity"], capture_output=True, text=True)
            p2 = subprocess.run(cmd + ["--compare", "identity,baseline"], capture_output=True, text=True)
            if blocks == 9:
                assert p.returncode == 3 and p2.returncode == 3, (blocks, p.returncode, p2.returncode, p.stdout[-400:], p.stderr)
                assert "NOT JUDGED: 9 blocks < 10" in p.stdout, p.stdout
            else:
                assert p.returncode == 0 and p2.returncode == 0, (blocks, p.returncode, p2.returncode, p.stdout[-600:], p.stderr)
                assert "FINAL AC: NOT JUDGED" not in p.stdout, p.stdout


# Verdict-word scan. A verdict word is pass/fail (any case, optional es/ed/ing suffix) that is not part of a longer
# identifier: not preceded by a letter, digit or underscore, and not followed by a letter, digit or underscore.
# So "bypass", "password", "fail_first", "passes_dir" do not match, while "PASS", "FAIL", "**PASS**", "passed" do.
VERDICT_WORD_RE = re.compile(r"(?<![A-Za-z0-9_])(?:pass(?:es|ed|ing)?|fail(?:s|ed|ing)?)(?![A-Za-z0-9_])", re.IGNORECASE)


def test_verdict_word_regex_is_careful() -> None:
    for bad in ("bypass", "password", "fail_first", "/tmp/bypass/x", "passes_dir", "failure_modes_x"):
        if bad == "failure_modes_x":
            continue
        assert not VERDICT_WORD_RE.search(bad), bad
    for good in ("PASS", "fail", "**PASS**", "passed", "FAIL:", "(FAIL)", "Fail"):
        assert VERDICT_WORD_RE.search(good), good


def test_not_judged_output_has_no_pass_or_fail_verdict_words() -> None:
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        # a path containing "bypass" must not trip the scan
        root = Path(td) / "bypass_dir" / "pairs"
        write_shards(root / "val", [synth(seed=i, clip="b", t=float(i)) for i in range(36)])  # 12 blocks, still not holdout
        mp, sha = _man(td, val=["b"])
        for extra in ([], ["--exploratory"]):
            out = Path(td) / "bypass_dir" / "r.json"
            p = subprocess.run([sys.executable, script, "--pairs-dir", str(root), "--method", "identity", "--split-manifest", str(mp), "--expected-split-sha", sha, "--out", str(out)] + extra, capture_output=True, text=True)
            assert p.returncode == 3, (p.returncode, p.stderr)
            hits = VERDICT_WORD_RE.findall(p.stdout + p.stderr)
            assert not hits, (hits, p.stdout)
            body = out.read_text(encoding="utf-8")
            hits = VERDICT_WORD_RE.findall(body)
            assert not hits, (hits, body[:800])
            assert "within_limit" in p.stdout or "over_limit" in p.stdout or "UNPROVEN" in p.stdout, p.stdout
        cmp_out = Path(td) / "bypass_dir" / "cmp.json"
        fake = _with_fake_model(_FakeSmoother)
        try:
            p = subprocess.run([sys.executable, script, "--pairs-dir", str(root), "--compare", "identity,baseline,model:finetuned", "--split-manifest", str(mp), "--expected-split-sha", sha, "--out", str(cmp_out)], capture_output=True, text=True)
        finally:
            _restore_model(fake)
        assert p.returncode == 3, (p.returncode, p.stderr)
        hits = VERDICT_WORD_RE.findall(p.stdout + p.stderr)
        assert not hits, (hits, p.stdout)
        hits = VERDICT_WORD_RE.findall(cmp_out.read_text(encoding="utf-8"))
        assert not hits, hits


def test_missing_bootstrap_key_is_not_judged() -> None:
    assert E.blocks_not_judged({"status": "ok"}) == "NOT JUDGED: result has no bootstrap block info (missing bootstrap key)"
    assert E.blocks_not_judged({"bootstrap": {}}) is not None
    assert E.blocks_not_judged({"bootstrap": {"block_s": 3.0}}) is not None
    assert E.not_judged_reason({"status": "ok", "split": {"scored_on": "holdout"}}) is not None
    assert E.verdict_exit([{"status": "ok", "split": {"scored_on": "holdout"}}]) == 3
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        root, mp, sha = _holdout_tree(td, 12)
        out = Path(td) / "h.json"
        cmd = [sys.executable, script, "--pairs-dir", str(root), "--split-manifest", str(mp), "--expected-split-sha", sha, "--allow-holdout"]
        p = subprocess.run(cmd + ["--method", "identity", "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stdout[-400:], p.stderr)
        old = json.loads(out.read_text())
        assert old["bootstrap"]
        del old["bootstrap"]
        oldp = Path(td) / "old.json"
        oldp.write_text(json.dumps(old))
        p = subprocess.run(cmd + ["--compare", f"{oldp},baseline"], capture_output=True, text=True)
        assert p.returncode == 3, (p.returncode, p.stdout[-500:], p.stderr)
        assert "missing bootstrap key" in p.stdout, p.stdout
        # the old JSON stored a judged FAIL/PASS; under NOT JUDGED neither stdout nor the report may show a verdict word
        hits = VERDICT_WORD_RE.findall(p.stdout + p.stderr)
        assert not hits, (hits, p.stdout)
        cmp_out = Path(td) / "c.json"
        p = subprocess.run(cmd + ["--compare", f"{oldp},baseline", "--out", str(cmp_out)], capture_output=True, text=True)
        assert p.returncode == 3, (p.returncode, p.stderr)
        hits = VERDICT_WORD_RE.findall(cmp_out.read_text(encoding="utf-8"))
        assert not hits, hits
        # incomplete bootstrap info is NOT JUDGED too
        part = json.loads(out.read_text())
        del part["bootstrap"]["effective_blocks"]
        partp = Path(td) / "part.json"
        partp.write_text(json.dumps(part))
        p = subprocess.run(cmd + ["--compare", f"{partp},baseline"], capture_output=True, text=True)
        assert p.returncode == 3 and "bootstrap block info incomplete" in p.stdout, (p.returncode, p.stdout[-400:])



def test_holdout_exploratory_is_not_judged() -> None:
    """--exploratory on a holdout run with >= 10 blocks and prereg bootstrap values is still NOT AC: exit 3, no verdict words."""
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        root, mp, sha = _holdout_tree(td, 12)
        out = Path(td) / "x.json"
        cmd = [sys.executable, script, "--pairs-dir", str(root), "--split-manifest", str(mp), "--expected-split-sha", sha, "--allow-holdout", "--exploratory"]
        p = subprocess.run(cmd + ["--method", "identity", "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 3, (p.returncode, p.stdout[-500:], p.stderr)
        j = json.loads(out.read_text())
        assert j["split"]["scored_on"] == "holdout" and j["exploratory"] is True and j["final_ac"]["status"] == "NOT JUDGED", j["final_ac"]
        assert not VERDICT_WORD_RE.findall(p.stdout + p.stderr), p.stdout
        assert not VERDICT_WORD_RE.findall(out.read_text(encoding="utf-8"))
        p2 = subprocess.run(cmd + ["--compare", "identity,baseline"], capture_output=True, text=True)
        assert p2.returncode == 3, (p2.returncode, p2.stdout[-500:], p2.stderr)
        assert not VERDICT_WORD_RE.findall(p2.stdout + p2.stderr), p2.stdout
        # unit: exploratory with a holdout split and enough blocks
        ex = {"status": "ok", "exploratory": True, "split": {"scored_on": "holdout"}, "bootstrap": {"block_s": 3.0, "effective_blocks": 12}}
        assert E.verdict_exit([ex]) == 3


def test_loaded_json_with_stored_not_judged_stays_not_judged() -> None:
    """A loaded result whose stored final_ac is NOT JUDGED is not treated as judged, even if its split/bootstrap look judgeable."""
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        root, mp, sha = _holdout_tree(td, 12)
        out = Path(td) / "h.json"
        cmd = [sys.executable, script, "--pairs-dir", str(root), "--split-manifest", str(mp), "--expected-split-sha", sha, "--allow-holdout"]
        p = subprocess.run(cmd + ["--method", "identity", "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stderr)
        stale = json.loads(out.read_text())
        assert stale["final_ac"]["status"] in ("PASS", "FAIL", "UNPROVEN")
        assert E._is_judged(stale)
        stale["final_ac"] = {"status": "NOT JUDGED", "detail": "NOT JUDGED: stored by an earlier rule"}
        assert not E._is_judged(stale)
        assert E.report_view(stale)["final_ac"]["status"] == "NOT JUDGED"
        sp = Path(td) / "stale.json"
        sp.write_text(json.dumps(stale))
        cmp_out = Path(td) / "c.json"
        p = subprocess.run(cmd + ["--compare", f"{sp},baseline", "--out", str(cmp_out)], capture_output=True, text=True)
        assert p.returncode == 3, (p.returncode, p.stdout[-500:], p.stderr)  # stored NOT JUDGED is NOT JUDGED: exit 3
        row = [l for l in p.stdout.splitlines() if l.startswith("| contradiction verdict")]
        assert row and ("over_limit" in row[0] or "within_limit" in row[0]), (p.returncode, row, p.stdout[-600:])
        assert not VERDICT_WORD_RE.findall(p.stdout + p.stderr), p.stdout
        hits = VERDICT_WORD_RE.findall(cmp_out.read_text(encoding="utf-8"))
        assert not hits, hits



def test_loaded_model_json_with_stored_not_judged_prints_no_verdict_words() -> None:
    """Compare gate lines of a loaded model result whose stored final_ac is NOT JUDGED: neutral words, FINAL AC NOT JUDGED, exit 3."""
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        root, mp, sha = _holdout_tree(td, 12)
        out = Path(td) / "h.json"
        cmd = [sys.executable, script, "--pairs-dir", str(root), "--split-manifest", str(mp), "--expected-split-sha", sha, "--allow-holdout"]
        p = subprocess.run(cmd + ["--method", "identity", "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stderr)
        stale = json.loads(out.read_text())
        stale["method"] = "model"
        stale["tag"] = "finetuned"
        stale["final_ac"] = {"status": "NOT JUDGED", "detail": "NOT JUDGED: stored by an earlier rule"}
        sp = Path(td) / "stale_model.json"
        sp.write_text(json.dumps(stale))
        cmp_out = Path(td) / "cm.json"
        p = subprocess.run(cmd + ["--compare", f"{sp},baseline", "--out", str(cmp_out)], capture_output=True, text=True)
        assert p.returncode == 3, (p.returncode, p.stdout[-500:], p.stderr)
        assert "### model:finetuned" in p.stdout and "- FINAL AC: **NOT JUDGED**" in p.stdout, p.stdout
        hits = VERDICT_WORD_RE.findall(p.stdout + p.stderr)
        assert not hits, (hits, p.stdout)
        hits = VERDICT_WORD_RE.findall(cmp_out.read_text(encoding="utf-8"))
        assert not hits, hits



def test_compare_gate_lines_neutral_when_another_result_not_judged() -> None:
    """A judged model result inside a compare report that is NOT JUDGED as a whole (another result lacks bootstrap info):
    its gate lines and FINAL AC line use neutral words."""
    script = str(ROOT / "scripts" / "rv_diffuse_eval.py")
    with tempfile.TemporaryDirectory() as td:
        root, mp, sha = _holdout_tree(td, 12)
        out = Path(td) / "h.json"
        cmd = [sys.executable, script, "--pairs-dir", str(root), "--split-manifest", str(mp), "--expected-split-sha", sha, "--allow-holdout"]
        p = subprocess.run(cmd + ["--method", "baseline", "--out", str(out)], capture_output=True, text=True)
        assert p.returncode == 0, (p.returncode, p.stderr)
        judged = json.loads(out.read_text())
        assert judged["final_ac"]["status"] in ("PASS", "FAIL", "UNPROVEN")
        model = {**judged, "method": "model", "tag": "finetuned"}
        noboot = {**judged, "method": "identity", "tag": None}
        del noboot["bootstrap"]
        assert E._is_judged(model) and not E._run_judged([model, noboot])
        txt = E.gates_text([model, noboot])
        assert "### model:finetuned" in txt and "- FINAL AC: **NOT JUDGED**" in txt, txt
        hits = VERDICT_WORD_RE.findall(txt)
        assert not hits, (hits, txt)
        # control: the same model result alone in a judged report keeps its verdict words
        txt2 = E.gates_text([model, judged])
        assert VERDICT_WORD_RE.findall(txt2) and "- FINAL AC: **NOT JUDGED**" not in txt2, txt2


def main() -> int:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok {name}", flush=True)
    print(f"test_rv_diffuse_eval_props: {len(tests)} checks OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
