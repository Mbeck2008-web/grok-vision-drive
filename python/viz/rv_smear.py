"""rv-smear (gvd/rv-smear, prereg docs/prereg/rv_smear_prereg.md): footprint-only fixes for the blocky RV smear, behind flags (default off).

A'  cap_px: off-ground points render at most cap_px wide (odd side 2r+1, r = (cap_px - 1) // 2) at the render view; ground keeps its size.
B   edge  : points on a source-grid depth edge (a 4-neighbour whose range from the source camera differs by > EDGE_REL of the nearer
            range) render as 1 px dots. No point is removed.

Both only SHRINK the footprint handed to rv_far_view.render_splats (size = fy * foot / zc, radius = floor(size / 2 + 1/4)); positions,
colours, labels, depths and draw order are untouched, so nearest-wins and the #369 depth-tie order are unchanged. With every flag off the
input array is returned as is (same object), so the output is byte-identical to the baseline.
"""
from __future__ import annotations

import numpy as np

EDGE_REL = 0.20  # prereg: > 20 % relative range jump to a source-grid neighbour = depth edge


def depth_edge_mask(pts: np.ndarray, cam_index: np.ndarray, nbr: np.ndarray | None, centres: dict[int, np.ndarray],
                    rel: float = EDGE_REL) -> np.ndarray:
    """(N,) bool: True where a source-grid neighbour (nbr (N, 4), -1 = none, same cloud) is more than rel of the nearer range
    away in range, ranges measured from the point's own source camera centre (centres[cam_index], cloud frame).
    Non-finite ranges never make an edge. nbr None -> no edges."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    n = p.shape[0]
    edge = np.zeros(n, bool)
    if nbr is None or n == 0:
        return edge
    nb = np.asarray(nbr)
    if nb.shape != (n, 4):
        raise ValueError(f"neighbours {nb.shape} / pts {p.shape} mismatch")
    ci = np.asarray(cam_index).reshape(-1)
    cen = np.full((n, 3), np.nan)
    for k, c in centres.items():
        cen[ci == k] = np.asarray(c, np.float64).reshape(3)
    with np.errstate(invalid="ignore"):
        r = np.linalg.norm(p - cen, axis=1)
        for k in range(4):
            j = nb[:, k]
            ok = (j >= 0) & (j < n)
            rn = r[np.where(ok, j, 0)]
            jump = np.abs(rn - r) > rel * np.minimum(r, rn)
            edge |= ok & jump & np.isfinite(r) & np.isfinite(rn)
    return edge


def chase_z(pts: np.ndarray, chase) -> np.ndarray:
    """Depth along the render camera's optical axis, the same expression render_splats uses."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    return ((p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T)[:, 2]


def cap_radius(cap_px: int) -> int:
    if int(cap_px) != cap_px or cap_px < 1:
        raise ValueError(f"cap_px must be an integer >= 1, got {cap_px!r}")
    return (int(cap_px) - 1) // 2


def adjust_foot(pts: np.ndarray, foot: np.ndarray, labels: np.ndarray | None, chase, *, cap_px: int | None = None,
                ground_ids=(), edge: np.ndarray | None = None) -> np.ndarray:
    """Footprints (same shape and dtype as foot) after B (edge mask -> 1 px) and A' (cap_px, off-ground only).
    Never larger than foot. All flags off -> foot itself."""
    if cap_px is None and edge is None:
        return foot
    f0 = np.asarray(foot)
    f = f0.astype(np.float64).reshape(-1)
    n = f.size
    zc = chase_z(pts, chase)
    if zc.size != n:
        raise ValueError(f"pts {zc.size} / foot {n} mismatch")
    fy = float(chase.fy)
    with np.errstate(invalid="ignore"):
        front = np.isfinite(zc) & (zc > 0.0)
    out = f.copy()
    if edge is not None:
        e = np.asarray(edge, bool).reshape(-1)
        if e.size != n:
            raise ValueError(f"edge {e.size} / foot {n} mismatch")
        m = e & front
        out[m] = np.minimum(out[m], zc[m] / fy)  # size <= 1 px -> radius floor(<= 0.75) = 0
    if cap_px is not None:
        r = cap_radius(cap_px)
        if labels is None:
            off = np.ones(n, bool)
        else:
            off = ~np.isin(np.asarray(labels).reshape(-1), np.asarray(sorted(ground_ids), dtype=np.int64))
        m = off & front
        out[m] = np.minimum(out[m], (2 * r + 1) * zc[m] / fy)  # size <= 2r + 1 -> radius floor(<= r + 0.75) = r
    return out.astype(f0.dtype, copy=False).reshape(f0.shape)


def limit_rects(top, bot, lef, rig, vs, us, *, cap_r: int | None = None, dot: np.ndarray | None = None):
    """rv-smear on the far path (render_gap_rects core rectangles, inclusive integer bounds, one row per selected point).

    cap_r: A' radius (cap_radius(cap_px)); an off-ground rectangle never reaches farther than cap_r px from the point's own pixel
           (floor(v), floor(u)), so its side is <= 2 * cap_r + 1 <= cap_px. Rectangles already inside stay as they are.
    dot:   B mask; a depth-edge point is drawn as its own pixel only.
    Only shrinks: top / lef never decrease, bot / rig never increase. Returns new arrays."""
    top, bot, lef, rig = (np.asarray(a, np.int64).copy() for a in (top, bot, lef, rig))
    fy_, fx_ = np.floor(vs).astype(np.int64), np.floor(us).astype(np.int64)
    if cap_r is not None:
        r = int(cap_r)
        top, bot = np.maximum(top, fy_ - r), np.minimum(bot, fy_ + r)
        lef, rig = np.maximum(lef, fx_ - r), np.minimum(rig, fx_ + r)
    if dot is not None:
        d = np.asarray(dot, bool).reshape(-1)
        top, bot = np.where(d, fy_, top), np.where(d, fy_, bot)
        lef, rig = np.where(d, fx_, lef), np.where(d, fx_, rig)
    return top, bot, lef, rig
