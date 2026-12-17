#!/usr/bin/env python3
"""Classical floor for the RV diffusion smoother (opencv + numpy only; no torch, no weights).

Shared contract (/workspace/shared-cache/handoffs/gvd_rv_diffusion_2026-12-15.md):
  rv    HxWx3 uint8   Reality View render
  valid HxW   uint8   mask from the render, nonzero = a pixel was rendered, 0 = hole
  out   HxWx3 uint8   same signature idea as RVSmoother.smooth(rv, valid, steps=K)

Steps: (1) cv2.inpaint (Telea or Navier-Stokes) on holes (valid == 0); (2) edge-preserving bilateral smoothing;
(3) only in preserve-valid mode, paste rv back where valid != 0.
  smooth-valid (default): step 1, then bilateral over the WHOLE frame, valid pixels included, so seams / hatch lines /
                          splat noise that sit where valid == 1 can actually be reduced.
  preserve-valid:         steps 1-2 then exact paste-back of every valid pixel (byte-identical); blend=b in [0,1]
                          allows a light blend toward the smoothed result on valid pixels (default 0 = exact).
Never used on the safety path (viz only).

CLI:
  rv_diffuse_baselines.py --in DIR --out DIR [--method telea|ns] [--preserve-valid | --smooth-valid] [--report FILE]
  rv_diffuse_baselines.py --synthetic N [--seed S] [--size PX] --out DIR       (seeded random pairs, no shards needed)
Shards: NPZ with keys rv, valid, target, meta (json str). Output shards = input keys + "out".
Report JSON: n, mode, method, ms_p50, ms_p95, peak_rss_mb, psnr_hole, psnr_valid, per_shard[].
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

METHODS = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}
MODES = ("smooth-valid", "preserve-valid")
DEFAULTS = dict(inpaint_radius=3, bilateral_d=5, sigma_color=75.0, sigma_space=3.0, iterations=2)  # cv2 bilateral colour distance is L1 over the 3 channels


def _check_inputs(rv: np.ndarray, valid: np.ndarray) -> None:
    if not isinstance(rv, np.ndarray) or rv.dtype != np.uint8 or rv.ndim != 3 or rv.shape[2] != 3:
        raise ValueError("rv must be an HxWx3 uint8 array")
    if not isinstance(valid, np.ndarray) or valid.dtype != np.uint8 or valid.shape != rv.shape[:2]:
        raise ValueError("valid must be an HxW uint8 array matching rv")


def smooth_baseline(rv: np.ndarray, valid: np.ndarray, method: str = "telea", mode: str = "smooth-valid", blend: float = 0.0,
                    inpaint_radius: int = DEFAULTS["inpaint_radius"], bilateral_d: int = DEFAULTS["bilateral_d"],
                    sigma_color: float = DEFAULTS["sigma_color"], sigma_space: float = DEFAULTS["sigma_space"],
                    iterations: int = DEFAULTS["iterations"], steps: int | None = None) -> np.ndarray:
    """Return HxWx3 uint8. 'steps' is accepted for RVSmoother.smooth parity and ignored (no sampler)."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not 0.0 <= float(blend) <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    _check_inputs(rv, valid)
    ok = valid != 0
    hole = (~ok).astype(np.uint8) * 255
    if not ok.all():  # all-valid: nothing to fill. all-hole: cv2.inpaint has no source pixels and returns rv unchanged (checked, OpenCV 5.0)
        filled = cv2.inpaint(rv, hole, float(inpaint_radius), METHODS[method])
    else:
        filled = rv.copy()
    sm = filled
    for _ in range(max(0, int(iterations))):
        sm = cv2.bilateralFilter(sm, int(bilateral_d), float(sigma_color), float(sigma_space))
    if mode == "smooth-valid":
        return np.ascontiguousarray(sm)
    out = sm.copy()
    keep = ok[..., None]
    if blend > 0.0:
        mixed = np.rint((1.0 - blend) * rv.astype(np.float32) + blend * sm.astype(np.float32)).astype(np.uint8)
        out = np.where(keep, mixed, sm)
    else:
        out = np.where(keep, rv, sm)
    return np.ascontiguousarray(out.astype(np.uint8))


class BaselineSmoother:
    """Same call shape as gvd.rv_diffuse.model.RVSmoother.smooth(rv, valid, steps=K) -> HxWx3 uint8."""

    def __init__(self, method: str = "telea", mode: str = "smooth-valid", blend: float = 0.0, **kw):
        self.method, self.mode, self.blend, self.kw = method, mode, blend, kw

    def smooth(self, rv: np.ndarray, valid: np.ndarray, steps: int | None = None) -> np.ndarray:
        return smooth_baseline(rv, valid, method=self.method, mode=self.mode, blend=self.blend, steps=steps, **self.kw)


# ---- NPZ shards -----------------------------------------------------------
def write_npz(path, rv, valid, target, meta, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, rv=rv, valid=valid, target=target, meta=np.array(json.dumps(meta, sort_keys=True)), **extra)


def read_npz(path):
    with np.load(Path(path), allow_pickle=False) as z:
        missing = [k for k in ("rv", "valid", "target", "meta") if k not in z.files]
        if missing:
            raise ValueError(f"{path}: missing keys {missing}")
        rv, valid, target = z["rv"], z["valid"], z["target"]
        meta = json.loads(str(z["meta"]))
    for name, a in (("rv", rv), ("valid", valid), ("target", target)):
        if a.dtype != np.uint8:
            raise ValueError(f"{path}: {name} must be uint8, got {a.dtype}")
    _check_inputs(rv, valid)
    return rv, valid, target, meta


# ---- synthetic pairs ------------------------------------------------------
def make_synthetic_pair(rng: np.random.Generator, size: int = 256, idx: int = 0):
    """Seeded fake pair: flat-colour shapes on a gradient (target); rv = target + noise, with hole masks (black, valid=0)
    and 1-px hatch lines INSIDE valid=1 (seams)."""
    h = w = int(size)
    g = np.linspace(60, 160, h, dtype=np.float32)[:, None, None] * np.ones((1, w, 3), np.float32)
    tgt = np.clip(g + rng.integers(-20, 20, 3).astype(np.float32), 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(3, 7))):
        col = tuple(int(c) for c in rng.integers(20, 235, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.rectangle(tgt, (x, y), (x + int(rng.integers(h // 8, h // 3)), y + int(rng.integers(h // 8, h // 3))), col, -1)
        else:
            cv2.ellipse(tgt, (x, y), (int(rng.integers(h // 10, h // 4)), int(rng.integers(h // 10, h // 4))), 0, 0, 360, col, -1)
    rv = np.clip(tgt.astype(np.float32) + rng.normal(0, 3.0, tgt.shape), 0, 255).astype(np.uint8)
    valid = np.ones((h, w), np.uint8)
    for _ in range(int(rng.integers(1, 4))):  # blob holes
        x, y = int(rng.integers(0, w - 8)), int(rng.integers(0, h - 8))
        if rng.random() < 0.5:
            cv2.rectangle(valid, (x, y), (min(w - 1, x + int(rng.integers(h // 10, h // 4))), min(h - 1, y + int(rng.integers(h // 10, h // 4)))), 0, -1)
        else:
            cv2.ellipse(valid, (x, y), (int(rng.integers(h // 14, h // 6)), int(rng.integers(h // 14, h // 6))), 0, 0, 360, 0, -1)
    y0 = int(rng.integers(h // 4, 3 * h // 4))  # thin 1-px hole line (splat gap)
    cv2.line(valid, (0, y0), (w - 1, y0 + int(rng.integers(-8, 8))), 0, 1)
    seam = np.zeros((h, w), np.uint8)
    for _ in range(int(rng.integers(2, 5))):  # hatch lines in the valid area
        a = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        b = (int(rng.integers(0, w)), int(rng.integers(0, h)))
        cv2.line(seam, a, b, 1, 1)
    seam &= valid
    delta = int(rng.choice([-40, 40]))
    rv = np.where(seam[..., None] > 0, np.clip(rv.astype(int) + delta, 0, 255), rv).astype(np.uint8)
    rv[valid == 0] = 0
    meta = {"clip": "synthetic", "t": float(idx), "cam": "synthetic", "size": h}
    return rv, valid, tgt, meta


# ---- metrics / process ----------------------------------------------------
def psnr_region(out: np.ndarray, tgt: np.ndarray, mask: np.ndarray) -> float | None:
    m = mask.astype(bool)
    if not m.any():
        return None
    mse = float(np.mean((out[m].astype(np.float64) - tgt[m].astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else float(10.0 * np.log10(255.0 ** 2 / mse))


def peak_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0), 1)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(float(np.mean(xs)), 3) if xs else None


def run(pairs, out_dir: Path, method: str, mode: str, blend: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    per, ms, ph, pv = [], [], [], []
    for name, (rv, valid, tgt, meta) in pairs:
        t0 = time.perf_counter()
        out = smooth_baseline(rv, valid, method=method, mode=mode, blend=blend)
        dt = (time.perf_counter() - t0) * 1e3
        ms.append(dt)
        a, b = psnr_region(out, tgt, valid == 0), psnr_region(out, tgt, valid != 0)
        ph.append(a)
        pv.append(b)
        write_npz(out_dir / f"{name}.npz", rv, valid, tgt, meta, out=out)
        per.append({"shard": name, "ms": round(dt, 2), "psnr_hole": a, "psnr_valid": b, "hole_frac": round(float((valid == 0).mean()), 4)})
    return {"n": len(per), "mode": mode, "method": method, "blend": blend, "ms_p50": round(float(np.percentile(ms, 50)), 2) if ms else None,
            "ms_p95": round(float(np.percentile(ms, 95)), 2) if ms else None, "peak_rss_mb": peak_rss_mb(), "psnr_hole": _mean(ph),
            "psnr_valid": _mean(pv), "opencv": cv2.__version__, "per_shard": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--in", dest="indir", type=Path, help="dir of NPZ shards (rv, valid, target, meta)")
    src.add_argument("--synthetic", type=int, metavar="N", help="make N seeded synthetic pairs instead of reading shards")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--method", choices=sorted(METHODS), default="telea")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--preserve-valid", dest="mode", action="store_const", const="preserve-valid", help="exact paste-back of valid pixels")
    g.add_argument("--smooth-valid", dest="mode", action="store_const", const="smooth-valid", help="smooth the whole frame (default)")
    ap.set_defaults(mode="smooth-valid")
    ap.add_argument("--blend", type=float, default=0.0, help="preserve-valid only: light blend toward smoothed on valid px, 0..1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--report", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.synthetic is not None:
        rng = np.random.default_rng(a.seed)
        pairs = [(f"synth_{i:04d}", make_synthetic_pair(rng, a.size, i)) for i in range(a.synthetic)]
    else:
        files = sorted(a.indir.glob("*.npz"))
        if not files:
            print(f"no *.npz in {a.indir}", file=sys.stderr)
            return 2
        pairs = [(f.stem, read_npz(f)) for f in files]
    rep = run(pairs, a.out, a.method, a.mode, a.blend)
    path = a.report or (a.out / "report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=1))
    print(f"rv_diffuse_baselines: n={rep['n']} mode={rep['mode']} method={rep['method']} p50={rep['ms_p50']}ms p95={rep['ms_p95']}ms "
          f"rss={rep['peak_rss_mb']}MB psnr_hole={rep['psnr_hole']} psnr_valid={rep['psnr_valid']} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
