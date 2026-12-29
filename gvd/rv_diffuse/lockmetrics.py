"""Evaluation metrics for "does the smoother hold the drawn (valid) pixels" (numpy + OpenCV only).
Definitions are pre-registered in docs/rv_diffuse_lock_prereg.md; do not tune them to a result.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import LOWBAND_SIGMA

SSIM_K1, SSIM_K2 = 0.01, 0.03
ERODE_PX = 5
MIN_DEN = 0.5


def _g(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def lowpass(x: np.ndarray, lock: np.ndarray, sigma: float = LOWBAND_SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """Masked (normalized-convolution) Gaussian low band of x (HxWx3) over the lock mask. Returns (lowpass, den)."""
    m = np.asarray(lock, bool).astype(np.float64)
    den = _g(m, sigma)
    num = _g(x.astype(np.float64) * m[..., None], sigma)
    return num / np.maximum(den, 1e-9)[..., None], den


def lowpass_dev(out: np.ndarray, rv: np.ndarray, lock: np.ndarray, sigma: float = LOWBAND_SIGMA) -> dict:
    """{'mad','max','n'}: |lowpass(out) - lowpass(rv)| over lock px with den >= MIN_DEN (levels 0..255, mean over channels / max over all)."""
    lock = np.asarray(lock, bool)
    lo, den = lowpass(out, lock, sigma)
    lr, _ = lowpass(rv, lock, sigma)
    sel = lock & (den >= MIN_DEN)
    if not sel.any():
        return {"mad": 0.0, "max": 0.0, "n": 0}
    d = np.abs(lo - lr)[sel]
    return {"mad": float(d.mean()), "max": float(d.max()), "n": int(sel.sum())}


def eroded(lock: np.ndarray, px: int = ERODE_PX) -> np.ndarray:
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return cv2.erode(np.asarray(lock, bool).astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def gray(x: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_RGB2GRAY).astype(np.float64)


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SSIM map of two gray float images (Gaussian window 11, sigma 1.5, L = 255)."""
    c1, c2 = (SSIM_K1 * 255) ** 2, (SSIM_K2 * 255) ** 2
    f = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)  # noqa: E731
    ma, mb = f(a), f(b)
    saa, sbb, sab = f(a * a) - ma * ma, f(b * b) - mb * mb, f(a * b) - ma * mb
    return ((2 * ma * mb + c1) * (2 * sab + c2)) / ((ma * ma + mb * mb + c1) * (saa + sbb + c2))


def grad_mag(g: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(g, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
    return np.hypot(cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3))


def structure(out: np.ndarray, rv: np.ndarray, lock: np.ndarray) -> dict:
    """{'ssim','grad_ratio','n'} over the lock mask eroded by ERODE_PX."""
    sel = eroded(lock)
    if not sel.any():
        return {"ssim": 1.0, "grad_ratio": 1.0, "n": 0}
    go, gr = gray(out), gray(rv)
    s = float(ssim_map(go, gr)[sel].mean())
    r = float(grad_mag(go)[sel].mean() / max(float(grad_mag(gr)[sel].mean()), 1e-9))
    return {"ssim": s, "grad_ratio": r, "n": int(sel.sum())}


def exact(out: np.ndarray, rv: np.ndarray, lock: np.ndarray) -> bool:
    lock = np.asarray(lock, bool)
    return bool(np.array_equal(out[lock], rv[lock]))


def hole_changed_frac(out: np.ndarray, rv: np.ndarray, lock: np.ndarray) -> float:
    """Fraction of NON-lock px where out differs from rv (V5: the model is not disabled)."""
    hole = ~np.asarray(lock, bool)
    if not hole.any():
        return 1.0
    return float((out != rv).any(axis=2)[hole].mean())


def report(out: np.ndarray, rv: np.ndarray, lock: np.ndarray) -> dict:
    d = lowpass_dev(out, rv, lock)
    s = structure(out, rv, lock)
    return {"lowpass_mad": d["mad"], "lowpass_max": d["max"], "ssim": s["ssim"], "grad_ratio": s["grad_ratio"], "exact": exact(out, rv, lock),
            "hole_changed": hole_changed_frac(out, rv, lock)}


# prereg bars (docs/rv_diffuse_lock_prereg.md)
BAR_MAD, BAR_MAX, BAR_SSIM, BAR_GRAD = 1.0, 2.0, 0.90, (0.80, 1.25)
BAR_SYN_MAXABS, BAR_SYN_MAD, BAR_HOLE = 1, 0.5, 0.5


def meets_v1(rep: dict) -> bool:
    return rep["lowpass_mad"] <= BAR_MAD and rep["lowpass_max"] <= BAR_MAX


def meets_v2(rep: dict) -> bool:
    return rep["ssim"] >= BAR_SSIM and BAR_GRAD[0] <= rep["grad_ratio"] <= BAR_GRAD[1]
