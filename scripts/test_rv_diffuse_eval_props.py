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


def test_ac_verdict_arithmetic() -> None:
    base = _res()
    st_ = lambda r, k: E.ac_verdicts(r, base)[k]["status"]  # noqa: E731
    assert st_(_res(psnr_hole=31.0), "A1_hole_quality") == "PASS"
    assert st_(_res(psnr_hole=30.9999), "A1_hole_quality") == "FAIL"
    assert st_(_res(lp_hole=0.09), "A1_hole_quality") == "PASS"
    assert st_(_res(lp_hole=0.0901), "A1_hole_quality") == "FAIL"
    assert st_(_res(psnr_valid=39.5), "A2_valid_no_regress") == "PASS"
    assert st_(_res(psnr_valid=39.4999), "A2_valid_no_regress") == "FAIL"
    assert st_(_res(seam=0.105), "A3_seam") == "PASS"
    assert st_(_res(seam=0.1051), "A3_seam") == "FAIL"
    assert st_(_res(fl=2.0), "A4_flicker") == "FAIL", "excess 2.0 > baseline 0.5"
    b2 = _res(fl=5.0)
    assert E.ac_verdicts(_res(fl=2.0), b2)["A4_flicker"]["status"] == "PASS"
    assert E.ac_verdicts(_res(fl=2.0001), b2)["A4_flicker"]["status"] == "FAIL"
    assert st_(_res(ps=3000.0), "A5_cpu_latency") == "PASS" and st_(_res(ps=3000.01), "A5_cpu_latency") == "FAIL"
    assert st_(_res(rss=6144.0), "A6_peak_rss") == "PASS" and st_(_res(rss=6144.1), "A6_peak_rss") == "FAIL"
    assert st_(_res(rss=None), "A6_peak_rss") == "UNPROVEN"
    assert st_(_res(status="FAIL"), "A7_contradiction") == "FAIL" and st_(_res(status="n/a"), "A7_contradiction") == "UNPROVEN"
    assert st_(_res(frozen=False), "D1_frozen_split") == "UNPROVEN"
    assert "D1_frozen_split" not in E.ac_verdicts(_res(), base)
    assert st_(_res(psnr_hole=None), "A1_hole_quality") == "UNPROVEN"
    d = {"n": 100, "n_over": 5, "frac_over": 0.05, "limit_s": 0.05}
    assert st_(_res(dts=d), "D2_time_offset") == "PASS"
    assert st_(_res(dts={**d, "n_over": 6, "frac_over": 0.06}), "D2_time_offset") == "FAIL"


# ---- I10 manifest / loading / CLI -----------------------------------------------------------------------------
def _manifest(d, val, train, name="split.json"):
    p = Path(d) / name
    p.write_text(json.dumps({"val": val, "train": train}))
    return p, M.sha256_file(p)


def test_manifest_gates_and_val_only() -> None:
    with tempfile.TemporaryDirectory() as td:
        pairs = clip_pairs(clips=("a", "b", "c"), n=2)
        write_shards(Path(td) / "pairs", pairs)
        mp, sha = _manifest(td, ["a"], ["b"])
        loaded = E.load_pairs(Path(td) / "pairs")
        got, info = E.select_pairs(loaded, mp, sha)
        assert {p["meta"]["clip"] for p in got} == {"a"} and info["frozen"] and info["n_pairs_train_skipped"] == 2 and info["n_pairs_in_neither"] == 2, info
        for bad_sha in (None, ""):
            expect_raises(E.Refused, E.select_pairs, loaded, mp, bad_sha, text="expected sha256")
        for bad_sha in ("0" * 64, sha[:-1] + ("0" if sha[-1] != "0" else "1")):
            expect_raises(E.Refused, E.select_pairs, loaded, mp, bad_sha, text="sha mismatch")
        expect_raises(M.ManifestError, M.load_manifest, empty_path := _manifest(td, [], ["a"], "e0.json")[0], M.sha256_file(empty_path), text="no val clips")
        leak, lsha = _manifest(td, ["a", "b"], ["b", "c"], "leak.json")
        expect_raises(E.Refused, E.select_pairs, loaded, leak, lsha, text="leakage")
        none, nsha = _manifest(td, ["zzz"], ["a"], "none.json")
        expect_raises(E.Refused, E.select_pairs, loaded, none, nsha, text="no pair")
        empty, esha = _manifest(td, [], ["a"], "empty.json")
        expect_raises(E.Refused, E.select_pairs, loaded, empty, esha)
        expect_raises(E.Refused, E.select_pairs, loaded, Path(td) / "missing.json", sha)
        # unfrozen split is labelled
        allp, info2 = E.select_pairs(loaded)
        assert not info2["frozen"] and len(allp) == 6
        # a manifest edited after its sha was frozen is refused
        mp.write_text(json.dumps({"val": ["a", "b"], "train": []}))
        expect_raises(E.Refused, E.select_pairs, loaded, mp, sha, text="sha mismatch")
        # CLI: exit 2 on mismatch, nothing printed as a result
        cmd = [sys.executable, str(ROOT / "scripts" / "rv_diffuse_eval.py"), "--pairs-dir", str(Path(td) / "pairs"), "--method", "identity", "--split-manifest", str(mp), "--split-sha", "f" * 64]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 2 and "REFUSED" in p.stderr and "sha mismatch" in p.stderr, (p.returncode, p.stderr)
        cmd[-1] = M.sha256_file(mp)
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        p = subprocess.run(cmd[:-2], capture_output=True, text=True)          # manifest without --split-sha
        assert p.returncode == 2, p.stdout


def test_loading_formats() -> None:
    with tempfile.TemporaryDirectory() as td:
        pairs = clip_pairs(n=2)
        write_shards(Path(td) / "single", pairs)
        write_shards(Path(td) / "stacked", pairs, stacked=True)
        write_shards(Path(td) / "noextra", pairs, with_extra=False)
        a, b = E.load_pairs(Path(td) / "single"), E.load_pairs(Path(td) / "stacked")
        assert len(a) == len(b) == 4
        for x, y in zip(a, b):
            assert (x["rv"] == y["rv"]).all() and x["meta"] == y["meta"] and (x["labels"] == y["labels"]).all()
        ne = E.load_pairs(Path(td) / "noextra")
        assert all(p["mem"] is None and p["labels"] is None for p in ne)
        (Path(td) / "bad").mkdir()
        np.savez(Path(td) / "bad" / "x.npz", rv=pairs[0]["rv"])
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
        assert p.returncode == 0, p.stderr
        j = json.loads(out.read_text())
        assert j["status"] == "ok" and j["n_pairs"] == 6 and j["peak_rss_mb"] > 0 and not j["split"]["frozen"]
        assert j["gates"]["D1_frozen_split"]["status"] == "UNPROVEN" and "| PSNR hole dB |" in p.stdout
        cmp_out = Path(td) / "cmp.json"
        p = subprocess.run([sys.executable, script, "--pairs-dir", str(Path(td) / "pairs"), "--compare", "identity,baseline,model:zeroshot", "--out", str(cmp_out)], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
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
    assert "A1_hole_quality: **PASS**" in txt and "A7_contradiction: **PASS**" in txt, txt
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


def test_ac_equality_edges() -> None:
    base = _res(lp_hole=1.0, seam=1.0)
    assert E.ac_verdicts(_res(psnr_hole=30.0, lp_hole=0.9, seam=1.05), base)["A1_hole_quality"]["status"] == "PASS"
    assert E.ac_verdicts(_res(psnr_hole=30.0, lp_hole=0.9, seam=1.05), base)["A3_seam"]["status"] == "PASS"
    assert E.ac_verdicts(_res(psnr_hole=30.0, lp_hole=0.9001, seam=1.0501), base)["A1_hole_quality"]["status"] == "FAIL"
    assert E.ac_verdicts(_res(psnr_hole=30.0, lp_hole=0.9001, seam=1.0501), base)["A3_seam"]["status"] == "FAIL"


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


def main() -> int:
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"ok {name}", flush=True)
    print(f"test_rv_diffuse_eval_props: {len(tests)} checks OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
