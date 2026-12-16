"""rv-smear candidate C (gvd/rv-smear-c, prereg docs/prereg/rv_smear_C_prereg.md, sha256 6d5e9956...; erratum docs/prereg/rv_smear_C_amend.md).
Breaker swarm-4.

Behind flags, default off. With every flag off nothing here is called and the output is byte-identical to 8a9ba7a.

C1 ellipse: each square splat (render_splats: square of half-side r = floor(size/2 + 1/4), size = fy * foot / zc, centred on the
   point's own pixel) is clipped to the image of a surface-tangent disk. The disk's normal comes from the SOURCE depth grid
   (grid_normals: central differences over the 4 source-grid neighbours, one-sided at borders / invalid neighbours / depth edges).
   Its image through the chase Jacobian is an ellipse with major direction e1 and axis ratio rho = sqrt(lmin / lmax) (~|cos theta|).
   Offsets q of the square are kept when (q.e1 / Ra)^2 + (q.e2 / Rb)^2 <= 1, Ra = ELLIPSE_SCALE * (r + 1/2), Rb = max(rho * Ra, 1/2).
   ELLIPSE_SCALE = sqrt(2) makes the rho = 1 ellipse circumscribe the square, so a surface facing the camera keeps exactly the baseline
   square; only grazing surfaces lose pixels, and only across the surface (the major axis still spans the square). C1 only removes
   pixels: positions, colours, depths and draw order of what is drawn are untouched. Points without a normal keep the square.
C2' softz (nearest-plane-wins colour blend, no rejection; renamed from C2 by the erratum): every splat pixel gets its own depth, the depth of the point's tangent plane along the pixel's ray (offset from the point's
   exact sub-pixel projection, so the centre pixel keeps zc exactly), clamped to [zc / 2, 2 zc]. Nearest plane depth wins the pixel
   (exact tie: later index, as #369). Other candidates WITH a normal (source-grid surface points) blend into the colour with weight 1
   for 0 < dz <= tau, falling linearly to 0 at 2 tau (tau = max(C2PRIME_TAU_ABS_M, C2PRIME_TAU_REL * z_front)); exact-tie losers and
   points without a normal (appended memory / fill points: no measured surface) weigh 0, so #369 L5 holds: a camera pixel changes only
   under a strictly nearer point. Weights are normalised (sum 1, each in [0, 1], non-increasing in dz). Coverage (observed) is exactly
   the baseline's: C2' rejects nothing into a hole (it is NOT the prereg's rejecting z-test). Without any normal C2' is the
   baseline byte for byte.
"""
from __future__ import annotations

import numpy as np

from python.viz import rv_far_view as _F
from python.viz.rv_smear import EDGE_REL

ELLIPSE_SCALE = float(np.sqrt(2.0))  # rho = 1 ellipse circumscribes the square -> fronto-parallel splats unchanged
MINOR_MIN_PX = 0.5  # an edge-on disk still keeps a 1 px wide (8-connected) line along its major axis
NORMAL_EPS = 1e-9  # |t_u x t_v| <= eps * |t_u| |t_v| -> degenerate (collinear / zero tangents) -> no normal
C2PRIME_TAU_ABS_M = 0.05
C2PRIME_TAU_REL = 0.02


def grid_normals(pts: np.ndarray, nbr: np.ndarray | None, cam_index: np.ndarray, centres: dict, rel: float = EDGE_REL):
    """(normals (N, 3) float64, ok (N,) bool). nbr (N, 4) = [next row, previous row, next column, previous column], -1 = none
    (rv_far_depth.source_neighbours / merged_neighbours). A neighbour is on the same surface unless its range from the point's own
    source camera centre jumps by more than rel of the nearer range (the B edge test). Tangents: central difference when both sides
    are same-surface, else the one-sided difference, else none. n = t_u x t_v, unit, flipped toward the source camera centre.
    ok False (normal exactly 0) when a tangent is missing, degenerate, or anything is non-finite. Never NaN / inf."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    n = p.shape[0]
    out = np.zeros((n, 3))
    ok = np.zeros(n, bool)
    if nbr is None:
        return out, ok
    nb = np.asarray(nbr)
    if nb.shape != (n, 4):
        raise ValueError(f"neighbours {nb.shape} / pts {p.shape} mismatch")
    ci = np.asarray(cam_index).reshape(-1)
    if ci.size != n:
        raise ValueError(f"cam_index {ci.size} / pts {n} mismatch")
    cen = np.full((n, 3), np.nan)
    for k, c in centres.items():
        cen[ci == k] = np.asarray(c, np.float64).reshape(3)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        r = np.linalg.norm(p - cen, axis=1)  # non-finite point or no centre -> non-finite range -> no neighbour is same-surface
        fr = np.isfinite(r)

        def side(k):  # index of the same-surface neighbour k, or the point itself (zero-length tangent side)
            j = nb[:, k]
            v = (j >= 0) & (j < n)
            jj = j * v  # invalid -> 0, masked by v below
            rn = r[jj]
            same = v & fr & fr[jj] & ~(np.abs(rn - r) > rel * np.minimum(r, rn))
            return np.where(same, jj, np.arange(n))

        tu = p[side(2)] - p[side(3)]  # columns: central, one-sided, or 0
        tv = p[side(0)] - p[side(1)]  # rows
        cr = np.cross(tu, tv)
        ln = np.linalg.norm(cr, axis=1)
        # a missing tangent is 0 (ln = 0 = scale); NaN / overflow compare False; near-collinear tangents are degenerate
        good = ln > NORMAL_EPS * np.linalg.norm(tu, axis=1) * np.linalg.norm(tv, axis=1)
        nn = cr[good] / ln[good, None]
        flip = np.einsum("ij,ij->i", nn, cen[good] - p[good]) < 0.0
        nn[flip] = -nn[flip]
    out[good] = nn
    ok[good] = True
    return out, ok


def ellipse_axes(c: np.ndarray, n_cam: np.ndarray, fx: float, fy: float):
    """Per point (camera frame c (M, 3), finite, z > 0; fx, fy > 0; unit normal n_cam (M, 3) in the camera frame, |n| <= 0.5 = none):
    (e1 (M, 2) unit major direction in image (u right, v down), rho (M,) minor / major in (0, 1], has (M,) bool).
    has False -> no ellipse (keep the square)."""
    c = np.asarray(c, np.float64).reshape(-1, 3)
    nc = np.asarray(n_cam, np.float64).reshape(-1, 3)
    m = c.shape[0]
    e1 = np.zeros((m, 2))
    rho = np.ones(m)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        has = np.linalg.norm(nc, axis=1) > 0.5
        if not has.any():
            return e1, rho, has
        t1 = np.cross(nc, np.eye(3)[np.argmin(np.abs(nc), axis=1)])  # helper axis least aligned with n
        t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
        t2 = np.cross(nc, t1)
        x, y, z = c[:, 0], c[:, 1], c[:, 2]

        def jac(t):  # d(u, v) for a 3-D step t at c
            return np.stack([fx * (t[:, 0] / z - x * t[:, 2] / z ** 2), -fy * (t[:, 1] / z - y * t[:, 2] / z ** 2)], 1)

        a, b = jac(t1), jac(t2)  # columns of P = J [t1 t2]
        s11 = a[:, 0] ** 2 + b[:, 0] ** 2
        s12 = a[:, 0] * a[:, 1] + b[:, 0] * b[:, 1]
        s22 = a[:, 1] ** 2 + b[:, 1] ** 2
        disc = np.hypot(0.5 * (s11 - s22), s12)
        lmax = 0.5 * (s11 + s22) + disc
        lmin = np.maximum(0.5 * (s11 + s22) - disc, 0.0)
        # major eigenvector of [[s11, s12], [s12, s22]], from the row without cancellation: (lmax - s22, s12) if s11 >= s22 else
        # (s12, lmax - s11). Both components 0 only for a circle (s12 = 0, s11 = s22): any direction is major -> (1, 0).
        big = s11 >= s22
        vx = np.where(big, lmax - s22, s12)
        vy = np.where(big, s12, lmax - s11)
        vn = np.hypot(vx, vy)
        iso = vn == 0.0
        vx, vn = np.where(iso, 1.0, vx), np.where(iso, 1.0, vn)
        e1[has] = np.stack([vx[has], vy[has]], 1) / vn[has, None]
        rho[has] = np.sqrt(lmin[has] / lmax[has])  # 0 <= lmin <= lmax
    return e1, rho, has


def ellipse_keep(dx: np.ndarray, dy: np.ndarray, r: np.ndarray, e1: np.ndarray, rho: np.ndarray, has: np.ndarray) -> np.ndarray:
    """dx, dy (K, M) integer offsets of each splat's square (half-side r (K,)); True where the offset stays (always the centre)."""
    ra = ELLIPSE_SCALE * (np.asarray(r, np.float64) + 0.5)
    rb = np.maximum(rho * ra, MINOR_MIN_PX)
    a1 = dx * e1[:, 0, None] + dy * e1[:, 1, None]
    a2 = -dx * e1[:, 1, None] + dy * e1[:, 0, None]
    inside = (a1 / ra[:, None]) ** 2 + (a2 / rb[:, None]) ** 2 <= 1.0
    return inside | ~has[:, None] | ((dx == 0) & (dy == 0))


def plane_depth(c: np.ndarray, n_cam: np.ndarray, uf: np.ndarray, vf: np.ndarray, dx, dy, chase) -> np.ndarray:
    """Depth of the point's tangent plane along the ray through (uf + dx, vf + dy) (uf, vf exact sub-pixel projection), clamped to
    [zc / 2, 2 zc]; no plane / ray parallel / behind -> 2 zc unless the offset is 0 (-> zc). Without a normal: zc."""
    zc = c[:, 2][:, None]
    has = (np.linalg.norm(n_cam, axis=1) > 0.5)[:, None]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        rx = (uf[:, None] + dx - chase.cx) / chase.fx
        ry = -(vf[:, None] + dy - chase.cy) / chase.fy
        num = np.einsum("ij,ij->i", n_cam, c)[:, None]
        den = n_cam[:, 0, None] * rx + n_cam[:, 1, None] * ry + n_cam[:, 2, None]
        t = num / den
        t = np.where(np.isfinite(t) & (t > 0.0), np.clip(t, 0.5 * zc, 2.0 * zc), 2.0 * zc)
    t = np.where((dx == 0) & (dy == 0), zc, t)
    return np.where(has, t, zc)


def render_splats_c(pts, cols, foot_m, chase, *, labels=None, normals=None, ellipse: bool = False, c2prime: bool = False,
                    max_radius_px: int = _F.RV_FAR_MAX_SPLAT_RADIUS_PX):
    """rv_far_view.render_splats with C1 (ellipse) and / or C2' (c2prime). Both off (or no normals) -> the same arrays as render_splats
    byte for byte (same projection, radius, square, painter's order). normals (N, 3) in the cloud frame, 0 rows = none.

    MUST TRACK rv_far_view.render_splats: the projection, validity filter, radius, square offsets, bounds and painter's order
    below are a copy of it (rv_far_view.py is off-limits on this branch, Skeptic N1 / GVD ruling). Drift is guarded by the
    byte-parity property check_identity / p_identity in scripts/test_rv_smear_c.py: render_splats_c with no flag (or with no
    usable normal) must equal rv_far_view.render_splats byte for byte on rgb, depth, observed, label, height and point_count.
    Any change to render_splats must be mirrored here, or that test fails."""
    h, w = int(chase.height), int(chase.width)
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(_F.UNKNOWN_RGB, np.uint8)
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    out_hgt = np.zeros((h, w), np.float32)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    n0 = p.shape[0]
    R = chase.rotation_matrix()
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ R.T
    zc = c[:, 2]
    foot = np.asarray(foot_m, np.float64).reshape(-1)
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & np.isfinite(foot) & (zc > chase.near_m) & (zc <= chase.far_m)
    idx = np.flatnonzero(ok)
    c = c[idx]
    zc = c[:, 2]
    uf = chase.cx + chase.fx * c[:, 0] / zc
    vf = chase.cy - chase.fy * c[:, 1] / zc
    u = np.floor(uf).astype(np.int64)
    v = np.floor(vf).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx, u, v, zc, c, uf, vf = idx[inside], u[inside], v[inside], zc[inside], c[inside], uf[inside], vf[inside]
    if idx.size == 0:
        return _F.SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
    size = chase.fy * foot[idx] / zc
    rad = np.clip(np.floor(size * 0.5 + 0.25), 0, int(max_radius_px)).astype(np.int64)
    use_n = normals is not None and (ellipse or c2prime)
    if use_n:
        nrm = np.asarray(normals, np.float64).reshape(-1, 3)
        if nrm.shape[0] != n0:
            raise ValueError(f"normals {nrm.shape} / pts {p.shape} mismatch")
        nrm = nrm[idx]
        good = np.all(np.isfinite(nrm), axis=1) & (np.linalg.norm(np.where(np.isfinite(nrm), nrm, 0.0), axis=1) > 0.5)
        n_cam = np.where(good[:, None], np.where(np.isfinite(nrm), nrm, 0.0) @ R.T, 0.0)
        if ellipse:
            e1, rho, has = ellipse_axes(c, n_cam, float(chase.fx), float(chase.fy))
    ys_l, xs_l, zs_l, src_l = [], [], [], []
    for r in np.unique(rad):
        sel = np.flatnonzero(rad == r)
        offs = np.arange(-r, r + 1, dtype=np.int64)
        dy, dx = np.meshgrid(offs, offs, indexing="ij")
        dy = dy.reshape(-1)
        dx = dx.reshape(-1)
        ys = v[sel, None] + dy[None, :]
        xs = u[sel, None] + dx[None, :]
        zs = np.broadcast_to(zc[sel, None], ys.shape)
        srcs = np.broadcast_to(sel[:, None], ys.shape)
        keep = np.ones(ys.shape, bool)
        if use_n and ellipse:
            keep = ellipse_keep(np.broadcast_to(dx[None, :], ys.shape), np.broadcast_to(dy[None, :], ys.shape),
                                np.full(sel.size, r), e1[sel], rho[sel], has[sel])
        if use_n and c2prime:
            zs = plane_depth(c[sel], n_cam[sel], uf[sel], vf[sel], dx[None, :].astype(np.float64), dy[None, :].astype(np.float64), chase)
        ys_l.append(ys[keep])
        xs_l.append(xs[keep])
        zs_l.append(zs[keep])
        src_l.append(srcs[keep])
    ys = np.concatenate(ys_l)
    xs = np.concatenate(xs_l)
    zs = np.concatenate(zs_l)
    src = np.concatenate(src_l)
    keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    ys, xs, zs, src = ys[keep], xs[keep], zs[keep], src[keep]
    order = np.lexsort((src, -zs))  # farthest first, nearest written last
    ys, xs, zs, src = ys[order], xs[order], zs[order], src[order]
    ci = idx[src]
    cc = np.asarray(cols, np.uint8).reshape(-1, 3)
    out_rgb[ys, xs] = cc[ci]
    out_depth[ys, xs] = zs.astype(np.float32)
    out_obs[ys, xs] = True
    if out_lab is not None:
        out_lab[ys, xs] = np.asarray(labels).reshape(-1)[ci].astype(np.int32)
    out_hgt[ys, xs] = p[ci, 2].astype(np.float32)
    if use_n and c2prime:
        flat = ys * w + xs
        win = np.empty(h * w, np.int64)  # read only where written below
        win[flat] = src  # last write = the winner
        zf = np.empty(h * w)  # read only where written below
        zf[flat] = zs
        wt = c2prime_weights(zs, zf[flat], src, win[flat], good[src])
        wsum = np.bincount(flat, wt, minlength=h * w)
        acc = np.stack([np.bincount(flat, wt * cc[ci, k].astype(np.float64), minlength=h * w) for k in range(3)], 1)
        seen = out_obs.reshape(-1)
        rgb = out_rgb.reshape(-1, 3)
        rgb[seen] = np.rint(acc[seen] / wsum[seen, None]).astype(np.uint8)  # convex combination of uint8 colours: in [0, 255]
    return _F.SplatRender(out_rgb, out_depth, out_obs, out_lab, int(idx.size), out_hgt)


def c2prime_weights(z: np.ndarray, z_front: np.ndarray, src: np.ndarray, winner: np.ndarray, has_n: np.ndarray) -> np.ndarray:
    """Raw C2' weight of each candidate write: winner 1; dz = z - z_front in (0, tau] -> 1, (tau, 2 tau) -> linear to 0, >= 2 tau -> 0;
    exact ties (dz == 0) that are not the winner -> 0 (#369: the later index keeps the pixel); a loser without a normal -> 0 (#369 L5)."""
    z = np.asarray(z, np.float64)
    zf = np.asarray(z_front, np.float64)
    tau = np.maximum(C2PRIME_TAU_ABS_M, C2PRIME_TAU_REL * zf)
    dz = z - zf
    s = np.clip((2.0 * tau - dz) / tau, 0.0, 1.0)
    s = np.where((dz > 0.0) & np.asarray(has_n, bool), s, 0.0)
    return np.where(np.asarray(src) == np.asarray(winner), 1.0, s)
