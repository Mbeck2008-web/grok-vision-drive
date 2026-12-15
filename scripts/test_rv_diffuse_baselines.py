#!/usr/bin/env python3
"""Offline CPU checks for the classical RV smoothing floor (scripts/rv_diffuse_baselines.py).

Contract (docs: /workspace/shared-cache/handoffs/gvd_rv_diffusion_2026-12-15.md):
  rv HxWx3 uint8, valid HxW uint8 (nonzero = rendered), smooth_baseline(...) -> HxWx3 uint8.
Modes:
  smooth-valid (default)  inpaint holes, then bilateral over the WHOLE frame (valid pixels may change)
  preserve-valid          same, then paste rv back where valid != 0 (byte-identical; optional light blend)
Checks (each has a hand fixture so a mutated branch fails):
  T1  dtype / shape / input not mutated / bad input raises
  T2  preserve-valid: valid pixels byte-identical on random content
  T3  holes filled: 1-px hatch line (valid=0) in a flat field -> within 2 levels; ramp field within 3
  T4  smooth-valid reduces a 1-px hatch line sitting INSIDE valid=1 (residual <= 60 % of input)
  T5  preserve-valid leaves that same in-valid hatch line untouched (so modes are really different)
  T6  determinism (run twice, byte-identical)
  T7  all-valid: preserve-valid unchanged on noise; smooth-valid unchanged on a flat field
  T8  all-hole input does not crash, right shape/dtype
  T9  method switch: telea != ns on a diagonal-edge hole, both fill; unknown method/mode raises
  T10 blend: 0 -> exact, 1 -> equals smooth-valid output, 0.5 strictly between
  T11 NPZ round trip (rv, valid, target, meta) + CLI shard run writes outputs + JSON report
  T12 synthetic pairs: seeded, deterministic, holes and hatch present, valid has seams
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import rv_diffuse_baselines as B  # noqa: E402  (fails first: module does not exist yet)

RES: list[bool] = []


def check(name: str, cond: bool, info: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    RES.append(bool(cond))


def raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:  # wrong exception type
        return False
    return False


def flat(h=64, w=64, v=(100, 120, 140)) -> np.ndarray:
    return np.ones((h, w, 3), np.uint8) * np.array(v, np.uint8)


def noise(seed=0, h=48, w=48) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


# ---- fixtures -------------------------------------------------------------
def fx_hole_line():
    rv = flat()
    valid = np.ones((64, 64), np.uint8)
    rv[32, :] = 0
    valid[32, :] = 0
    return rv, valid, flat()


def fx_ramp_hole():
    ramp = np.tile(np.linspace(40, 200, 64).astype(np.uint8)[None, :, None], (64, 1, 3))
    rv = ramp.copy()
    valid = np.ones((64, 64), np.uint8)
    rv[30:34, 20:44] = 0
    valid[30:34, 20:44] = 0
    return rv, valid, ramp


def fx_valid_hatch():
    rv = flat(v=(100, 100, 100))
    rv[32, :] = 140  # 1-px bright hatch line, valid stays 1 everywhere
    valid = np.ones((64, 64), np.uint8)
    return rv, valid


def line_resid(img: np.ndarray) -> float:
    """mean |img - 100| on the hatch row (true background is 100)."""
    return float(np.abs(img[32, 8:56].astype(np.float64) - 100.0).mean())


def t1_basics():
    rv, valid, _ = fx_hole_line()
    rv0, valid0 = rv.copy(), valid.copy()
    for mode in ("smooth-valid", "preserve-valid"):
        out = B.smooth_baseline(rv, valid, mode=mode)
        check(f"T1 dtype/shape {mode}", out.dtype == np.uint8 and out.shape == rv.shape, str(out.shape))
    check("T1 inputs not mutated", np.array_equal(rv, rv0) and np.array_equal(valid, valid0))
    check("T1 bad rv dtype raises", raises(lambda: B.smooth_baseline(rv.astype(np.float32), valid)))
    check("T1 bad valid shape raises", raises(lambda: B.smooth_baseline(rv, valid[:-1])))
    check("T1 bad rv shape raises", raises(lambda: B.smooth_baseline(rv[..., :2], valid)))
    v255 = (valid * 255).astype(np.uint8)
    check("T1 valid 255 == valid 1", np.array_equal(B.smooth_baseline(rv, v255), B.smooth_baseline(rv, valid)))
    sm = B.BaselineSmoother()
    check("T1 RVSmoother-style .smooth(rv, valid, steps=)", np.array_equal(sm.smooth(rv, valid, steps=1), B.smooth_baseline(rv, valid)))


def t2_preserve_exact():
    rng = np.random.default_rng(1)
    rv = noise(1)
    valid = (rng.random((48, 48)) > 0.3).astype(np.uint8)
    for method in ("telea", "ns"):
        out = B.smooth_baseline(rv, valid, method=method, mode="preserve-valid")
        m = valid.astype(bool)
        check(f"T2 preserve-valid byte-identical on valid ({method})", np.array_equal(out[m], rv[m]))
        check(f"T2 preserve-valid changed some hole px ({method})", not np.array_equal(out[~m], rv[~m]))


def t3_holes_filled():
    rv, valid, tgt = fx_hole_line()
    for method in ("telea", "ns"):
        for mode in ("smooth-valid", "preserve-valid"):
            out = B.smooth_baseline(rv, valid, method=method, mode=mode)
            err = int(np.abs(out[32].astype(int) - tgt[32].astype(int)).max())
            check(f"T3 flat hatch hole filled {method}/{mode}", err <= 2, f"max err {err}")
    rv, valid, tgt = fx_ramp_hole()
    out = B.smooth_baseline(rv, valid, mode="preserve-valid")
    err = float(np.abs(out[30:34, 20:44].astype(int) - tgt[30:34, 20:44].astype(int)).mean())
    check("T3 ramp hole mean err <= 3", err <= 3.0, f"mean err {err:.2f}")
    check("T3 hole not left black", int(out[30:34, 20:44].min()) > 30)


def t4_t5_valid_hatch():
    rv, valid = fx_valid_hatch()
    before = line_resid(rv)
    sv = B.smooth_baseline(rv, valid, mode="smooth-valid")
    pv = B.smooth_baseline(rv, valid, mode="preserve-valid")
    after = line_resid(sv)
    check("T4 smooth-valid reduces in-valid hatch", after <= 0.6 * before, f"{before:.1f} -> {after:.1f}")
    check("T4 smooth-valid keeps flat background", int(np.abs(sv[5, :].astype(int) - 100).max()) <= 1)
    check("T5 preserve-valid leaves in-valid hatch exact", np.array_equal(pv, rv))
    check("T5 modes differ on in-valid hatch", not np.array_equal(sv, pv))
    # edge preservation: a strong step edge must survive (bilateral, not a box blur)
    rv2 = flat(v=(30, 30, 30))
    rv2[:, 32:] = 220
    out = B.smooth_baseline(rv2, np.ones((64, 64), np.uint8))
    check("T4 strong edge preserved", int(out[10, 31, 0]) < 60 and int(out[10, 32, 0]) > 190, f"{out[10,31,0]}|{out[10,32,0]}")


def t6_determinism():
    rv, valid, _ = fx_hole_line()
    rv = np.clip(rv.astype(int) + noise(3, 64, 64).astype(int) // 40, 0, 255).astype(np.uint8)
    a = B.smooth_baseline(rv, valid)
    b = B.smooth_baseline(rv, valid)
    check("T6 deterministic", np.array_equal(a, b))


def t7_all_valid():
    rv = noise(4)
    ones = np.ones(rv.shape[:2], np.uint8)
    check("T7 all-valid preserve-valid unchanged", np.array_equal(B.smooth_baseline(rv, ones, mode="preserve-valid"), rv))
    f = flat()
    check("T7 all-valid smooth-valid flat unchanged", np.array_equal(B.smooth_baseline(f, np.ones((64, 64), np.uint8)), f))


def t8_all_hole():
    rv = noise(5)
    zeros = np.zeros(rv.shape[:2], np.uint8)
    ok = True
    for mode in ("smooth-valid", "preserve-valid"):
        for method in ("telea", "ns"):
            try:
                o = B.smooth_baseline(rv, zeros, method=method, mode=mode)
                ok &= o.shape == rv.shape and o.dtype == np.uint8
            except Exception as e:  # noqa: BLE001
                print("  all-hole crash", mode, method, repr(e))
                ok = False
    check("T8 all-hole no crash, shape/dtype ok", ok)
    import cv2
    exp = rv
    for _ in range(2):
        exp = cv2.bilateralFilter(exp, 5, 75.0, 3.0)
    check("T8 all-hole result == bilateral(rv) (nothing to propagate, nothing invented)", np.array_equal(B.smooth_baseline(rv, zeros), exp))


def t9_method_switch():
    rv = flat(v=(40, 40, 40))
    yy, xx = np.mgrid[0:64, 0:64]
    rv[yy > xx] = 200  # diagonal edge
    valid = np.ones((64, 64), np.uint8)
    valid[24:40, 24:40] = 0
    rv[24:40, 24:40] = 0
    t = B.smooth_baseline(rv, valid, method="telea", mode="preserve-valid")
    n = B.smooth_baseline(rv, valid, method="ns", mode="preserve-valid")
    check("T9 telea != ns on diagonal-edge hole", not np.array_equal(t, n))
    check("T9 both fill (no black)", int(t[24:40, 24:40].min()) > 0 and int(n[24:40, 24:40].min()) > 0)
    check("T9 unknown method raises", raises(lambda: B.smooth_baseline(rv, valid, method="lama")))
    check("T9 unknown mode raises", raises(lambda: B.smooth_baseline(rv, valid, mode="blend-all")))


def t10_blend():
    rv, valid = fx_valid_hatch()
    full = B.smooth_baseline(rv, valid, mode="smooth-valid")
    b0 = B.smooth_baseline(rv, valid, mode="preserve-valid", blend=0.0)
    b1 = B.smooth_baseline(rv, valid, mode="preserve-valid", blend=1.0)
    bh = B.smooth_baseline(rv, valid, mode="preserve-valid", blend=0.5)
    check("T10 blend 0 exact", np.array_equal(b0, rv))
    check("T10 blend 1 == smooth-valid", np.array_equal(b1, full))
    r0, rh, r1 = line_resid(b0), line_resid(bh), line_resid(b1)
    check("T10 blend 0.5 strictly between", r1 < rh < r0, f"{r0:.1f} > {rh:.1f} > {r1:.1f}")
    check("T10 blend out of range raises", raises(lambda: B.smooth_baseline(rv, valid, blend=1.5)))


def t11_npz_cli():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rv, valid, tgt = fx_hole_line()
        p = td / "in" / "a.npz"
        meta = {"clip": "c1", "t": 12.5, "cam": "front"}
        B.write_npz(p, rv, valid, tgt, meta)
        r2, v2, t2, m2 = B.read_npz(p)
        check("T11 npz round trip", np.array_equal(r2, rv) and np.array_equal(v2, valid) and np.array_equal(t2, tgt) and m2 == meta)
        check("T11 npz dtypes", r2.dtype == np.uint8 and v2.dtype == np.uint8 and t2.dtype == np.uint8)
        bad = td / "in" / "bad.npz"
        np.savez(bad, rv=rv, valid=valid)  # missing target/meta
        check("T11 npz missing key raises", raises(lambda: B.read_npz(bad), (ValueError, KeyError)))
        bad.unlink()
        out, rep = td / "out", td / "rep.json"
        cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_baselines.py"), "--in", str(td / "in"), "--out", str(out),
                             "--report", str(rep), "--preserve-valid"], capture_output=True, text=True)
        check("T11 CLI exit 0", cp.returncode == 0, cp.stderr[-300:])
        o = out / "a.npz"
        if o.exists():
            z = np.load(o, allow_pickle=False)
            exp = B.smooth_baseline(rv, valid, mode="preserve-valid")
            check("T11 CLI output == smooth_baseline", np.array_equal(z["out"], exp) and np.array_equal(z["rv"], rv))
        else:
            check("T11 CLI wrote output shard", False)
        r = json.loads(rep.read_text()) if rep.exists() else {}
        check("T11 report keys", all(k in r for k in ("n", "mode", "method", "ms_p50", "ms_p95", "peak_rss_mb", "psnr_hole", "psnr_valid", "per_shard")), str(sorted(r)))
        check("T11 report mode recorded", r.get("mode") == "preserve-valid" and r.get("n") == 1)
        check("T11 report psnr_hole finite", isinstance(r.get("psnr_hole"), (int, float)) and r["psnr_hole"] > 20)
        cp2 = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_baselines.py"), "--in", str(td / "in"), "--out", str(td / "o2"),
                              "--preserve-valid", "--smooth-valid"], capture_output=True, text=True)
        check("T11 CLI rejects both mode flags", cp2.returncode != 0)
        cp3 = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_baselines.py"), "--synthetic", "3", "--seed", "7", "--size", "96",
                              "--out", str(td / "o3"), "--report", str(td / "r3.json")], capture_output=True, text=True)
        r3 = json.loads((td / "r3.json").read_text()) if (td / "r3.json").exists() else {}
        check("T11 CLI --synthetic runs (default smooth-valid)", cp3.returncode == 0 and r3.get("n") == 3 and r3.get("mode") == "smooth-valid", cp3.stderr[-300:])


def t12_synthetic():
    a = B.make_synthetic_pair(np.random.default_rng(7), 96)
    b = B.make_synthetic_pair(np.random.default_rng(7), 96)
    c = B.make_synthetic_pair(np.random.default_rng(8), 96)
    rv, valid, tgt, meta = a
    check("T12 shapes/dtypes", rv.shape == (96, 96, 3) and valid.shape == (96, 96) and tgt.shape == (96, 96, 3) and rv.dtype == valid.dtype == tgt.dtype == np.uint8)
    check("T12 seeded deterministic", all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3])) and a[3] == b[3])
    check("T12 different seed differs", not np.array_equal(rv, c[0]))
    hole = float((valid == 0).mean())
    check("T12 has holes (2%..50%)", 0.02 <= hole <= 0.5, f"{hole:.3f}")
    check("T12 hole px are black in rv", int(rv[valid == 0].max()) == 0)
    seam = (np.abs(rv.astype(int) - tgt.astype(int)).max(axis=2) > 12) & (valid > 0)
    check("T12 valid area contains hatch/noise defects", int(seam.sum()) >= 20, str(int(seam.sum())))
    check("T12 meta fields", set(meta) >= {"clip", "t", "cam"})


def main() -> None:
    for fn in (t1_basics, t2_preserve_exact, t3_holes_filled, t4_t5_valid_hatch, t6_determinism, t7_all_valid, t8_all_hole,
               t9_method_switch, t10_blend, t11_npz_cli, t12_synthetic):
        fn()
    n_fail = RES.count(False)
    print(f"test_rv_diffuse_baselines: {len(RES) - n_fail} passed, {n_fail} failed", flush=True)
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
