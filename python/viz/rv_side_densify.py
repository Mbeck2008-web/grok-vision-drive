"""rv-side-dense (Breaker, gvd/rv-side-depth-dense): edge-aware hole fill of a side camera's DEPTH only.

A side camera's planar depth can have holes (NaN / inf / <= 0): stripe rows, single dots, short runs. Unprojected as is, each hole is a
gap in the chase view between round splats (dots, hatch lines). densify_depth fills an invalid pixel from the nearest valid pixels on
both sides of it along its row or its column, only when

  * the run of invalid pixels between them is at most DENSE_MAX_GAP_PX long, and
  * the two sides are one surface: |a - b| <= min(DENSE_EDGE_REL x (gap + 1), DENSE_EDGE_MAX_REL) x min(a, b)
    (a larger jump is a depth edge and is never bridged), and
  * the pixel is in fill_mask (e.g. not sky).

The value is interpolated linearly in inverse depth (exact for a plane: road, wall). The shorter qualifying gap wins (row on a tie).
Valid pixels are returned bit-identical; nothing else is touched. RGB is not an input: a filled pixel is drawn with the camera's own
colour at that pixel. No generative fill. Opt-in (rv_far_preview --side-dense); default off.
"""
from __future__ import annotations

import numpy as np

SIDE_CAMS: tuple[str, ...] = ("pillarL", "pillarR", "repeatL", "repeatR")
DENSE_MAX_GAP_PX: int = 4
DENSE_EDGE_REL: float = 0.15
DENSE_EDGE_MAX_REL: float = 0.35


def _row_fill(d: np.ndarray, valid: np.ndarray, max_gap: int, edge_rel: float, edge_max: float):
    """Row-wise candidates: (value, gap) per pixel, gap = max_gap + 1 where no fill qualifies."""
    h, w = d.shape
    idx = np.broadcast_to(np.arange(w), (h, w))
    lo = np.maximum.accumulate(np.where(valid, idx, -1), axis=1)
    hi = np.minimum.accumulate(np.where(valid, idx, w)[:, ::-1], axis=1)[:, ::-1]
    ok = ~valid & (lo >= 0) & (hi < w)
    loc = np.clip(lo, 0, w - 1)
    hic = np.clip(hi, 0, w - 1)
    a = np.take_along_axis(d, loc, axis=1).astype(np.float64)
    b = np.take_along_axis(d, hic, axis=1).astype(np.float64)
    gap = hi - lo - 1
    ok &= gap <= max_gap
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        lim = np.minimum(edge_rel * (gap + 1), edge_max) * np.minimum(a, b)
        ok &= np.abs(a - b) <= lim
        t = (idx - lo) / np.maximum(hi - lo, 1)
        val = 1.0 / ((1.0 - t) / a + t / b)
    ok &= np.isfinite(val) & (val > 0)
    return np.where(ok, val, np.nan), np.where(ok, gap, max_gap + 1)


def densify_depth(depth, fill_mask=None, *, max_gap_px: int = DENSE_MAX_GAP_PX, edge_rel: float = DENSE_EDGE_REL,
                  edge_max_rel: float = DENSE_EDGE_MAX_REL) -> tuple[np.ndarray, np.ndarray]:
    """Planar depth (H, W) -> (float32 depth with short same-surface holes filled, bool mask of the filled pixels)."""
    d = np.asarray(depth, np.float32)
    if d.ndim != 2:
        raise ValueError(f"depth must be 2-D, got shape {d.shape}")
    if int(max_gap_px) < 0:
        raise ValueError("max_gap_px must be >= 0")
    out = d.copy()
    filled = np.zeros(d.shape, bool)
    if d.size == 0:
        return out, filled
    fm = np.ones(d.shape, bool) if fill_mask is None else np.asarray(fill_mask, bool)
    if fm.shape != d.shape:
        raise ValueError(f"fill_mask {fm.shape} != depth {d.shape}")
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0)
    g = int(max_gap_px)
    rv, rg = _row_fill(d, valid, g, float(edge_rel), float(edge_max_rel))
    cv, cg = _row_fill(d.T, valid.T, g, float(edge_rel), float(edge_max_rel))
    cv, cg = cv.T, cg.T
    use_col = cg < rg
    val = np.where(use_col, cv, rv)
    gap = np.minimum(rg, cg)
    filled = ~valid & fm & (gap <= g)
    out[filled] = val[filled].astype(np.float32)
    return out, filled
