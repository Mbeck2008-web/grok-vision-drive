"""Geometry-driven Anisotropic 2D Gaussian Surfel + Ground-Plane + Strict Carving module for Reality View.

Implements Breakthrough P2 (M5) as a self-contained, opt-in offline CPU renderer:
1. Continuity-gated unproject_surfels (stops isotropic 6x leaf-jump confetti inflation).
2. Huber IRLS quadratic ground-plane regularization (flattens road quantization waves while
   preserving hills, camber, and curbs).
3. 2-pass fuzzy depth-buffer anisotropic EWA surfel rasterizer (pure NumPy + OpenCV, zero torch).
4. Unbounded true-SKY free-space carving + foreground occlusion-cone guard + depth-aware far-side
   background occlusion fill (zero GT object/foliage/road semantic labels required).

Isolation: offline / test process only. NumPy + OpenCV + stdlib, no safety-path imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

import python.viz.rv_far_view as F
from python.viz.reality_view_c import UNKNOWN_RGB, CameraPose


@dataclass
class SurfelCloud:
    """Surface-aligned 3D surfel cloud in the current ego frame."""

    pts: np.ndarray        # (N, 3) float32 ego frame
    cols: np.ndarray       # (N, 3) uint8 RGB
    tu: np.ndarray         # (N, 3) float32 3D tangent along source x
    tv: np.ndarray         # (N, 3) float32 3D tangent along source y
    normal: np.ndarray     # (N, 3) float32 unit normal in ego frame (pointing toward source cam)
    foot: np.ndarray       # (N,) float32 isotropic fallback footprint (m)
    is_porous: np.ndarray  # (N,) bool (foliage / high-frequency discontinuous geometry)
    is_ground: np.ndarray  # (N,) bool (regularized ground-plane surfel)
    labels: np.ndarray     # (N,) int32 (optional diagnostic/evaluation labels; never used by algorithm)


def empty_surfel_cloud() -> SurfelCloud:
    """Return an empty SurfelCloud with exact dtypes and shapes."""
    e3 = np.empty((0, 3), np.float32)
    return SurfelCloud(
        pts=e3,
        cols=np.empty((0, 3), np.uint8),
        tu=e3,
        tv=e3,
        normal=e3,
        foot=np.empty(0, np.float32),
        is_porous=np.empty(0, bool),
        is_ground=np.empty(0, bool),
        labels=np.empty(0, np.int32),
    )


def unproject_surfels(
    view: F.SourceFrame,
    *,
    edge_rel_thresh: float = 0.045,
    sky_dilate_px: int = 1,
    max_stretch_smooth: float = 5.0,
    max_stretch_porous: float = 1.15,
    drop_flying_pixels: bool = True,
) -> SurfelCloud:
    """Geometry-only unprojection with flying-pixel rejection and surface-aligned 3D tangent frames.

    Key properties:
    1. Continuity-gated tangents: only uses neighbor 3D difference when
       |d_nb - d| / max(min(d, d_nb), 0.5) < edge_rel_thresh.
    2. Flying-pixel rejection: drops isolated depth spikes (0 continuous 4-neighbors) and
       sky-adjacent sharp depth-edge pixels (<= 2 continuous 4-neighbors within sky_dilate_px).
    3. Porous / foliage detection (pure geometry): pixels with <= 2 continuous 4-neighbors are
       marked porous and clamped to <= max_stretch_porous * lateral (preventing 6x confetti).
    4. Exact 3D tangent vectors (tu, tv) + camera-oriented unit normal for EWA projection.
    """
    cam = view.cam
    rgb = np.asarray(view.rgb, np.uint8)
    d = np.asarray(view.depth_m, np.float32)
    if d.ndim != 2 or d.size == 0:
        return empty_surfel_cloud()
    h, w = d.shape
    s = int(view.stride)
    if s < 1:
        raise ValueError(f"stride must be >= 1, got {s}")

    valid = np.isfinite(d) & (d > 0.0)
    sky_or_invalid = ~valid
    if view.keep_mask is not None:
        km = np.asarray(view.keep_mask, bool)
        sky_or_invalid = sky_or_invalid | (~km)
        valid = valid & km

    if s > 1:
        d = d[::s, ::s]
        rgb = rgb[::s, ::s]
        valid = valid[::s, ::s]
        sky_or_invalid = sky_or_invalid[::s, ::s]
        labs_grid = (
            np.asarray(view.labels)[::s, ::s]
            if view.labels is not None
            else np.full(d.shape, -1, np.int32)
        )
    else:
        labs_grid = (
            np.asarray(view.labels)
            if view.labels is not None
            else np.full(d.shape, -1, np.int32)
        )

    gh, gw = d.shape
    if gh == 0 or gw == 0 or not valid.any():
        return empty_surfel_cloud()

    # 3D ego-frame grid
    gy = np.arange(0, h, s, dtype=np.float32)[:gh]
    gx = np.arange(0, w, s, dtype=np.float32)[:gw]
    dg = np.where(valid, d, np.nan)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        xg = (gx[None, :] + 0.5 - float(cam.cx)) / float(cam.fx) * dg
        yg = -(gy[:, None] + 0.5 - float(cam.cy)) / float(cam.fy) * dg
        rot = np.asarray(cam.rotation_matrix(), np.float32)
        pos = np.asarray(cam.pos, np.float32)
        grid_pts = pos[None, None, :] + np.stack([xg, yg, dg], axis=-1) @ rot

    # Drop any point whose 3D coordinates overflowed to non-finite
    pts_ok = np.all(np.isfinite(grid_pts), axis=-1)
    valid = valid & pts_ok
    if not valid.any():
        return empty_surfel_cloud()

    denom = np.maximum(np.where(valid, d, 1.0), 0.5)

    def _nb_diff_and_cont(axis: int):
        fwd_ok = np.zeros((gh, gw), bool)
        bwd_ok = np.zeros((gh, gw), bool)
        fwd_vec = np.zeros((gh, gw, 3), np.float32)
        bwd_vec = np.zeros((gh, gw, 3), np.float32)
        fwd_len = np.full((gh, gw), np.inf, np.float32)
        bwd_len = np.full((gh, gw), np.inf, np.float32)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if axis == 1 and gw >= 2:  # x (horizontal)
                both = valid[:, :-1] & valid[:, 1:]
                rel = np.abs(d[:, 1:] - d[:, :-1]) / np.minimum(denom[:, :-1], denom[:, 1:])
                cont = both & (rel < edge_rel_thresh)
                dv = np.where(both[:, :, None], grid_pts[:, 1:] - grid_pts[:, :-1], 0.0)
                dl = np.linalg.norm(dv, axis=-1)
                cont = cont & np.isfinite(dl)
                fwd_ok[:, :-1] = cont
                bwd_ok[:, 1:] = cont
                fwd_vec[:, :-1] = dv
                bwd_vec[:, 1:] = dv
                fwd_len[:, :-1] = np.where(cont, dl, np.inf)
                bwd_len[:, 1:] = np.where(cont, dl, np.inf)
            elif axis == 0 and gh >= 2:  # y (vertical)
                both = valid[:-1, :] & valid[1:, :]
                rel = np.abs(d[1:, :] - d[:-1, :]) / np.minimum(denom[:-1, :], denom[1:, :])
                cont = both & (rel < edge_rel_thresh)
                dv = np.where(both[:, :, None], grid_pts[1:, :] - grid_pts[:-1, :], 0.0)
                dl = np.linalg.norm(dv, axis=-1)
                cont = cont & np.isfinite(dl)
                fwd_ok[:-1, :] = cont
                bwd_ok[1:, :] = cont
                fwd_vec[:-1, :] = dv
                bwd_vec[1:, :] = dv
                fwd_len[:-1, :] = np.where(cont, dl, np.inf)
                bwd_len[1:, :] = np.where(cont, dl, np.inf)

        use_fwd = fwd_len <= bwd_len
        has_cont = fwd_ok | bwd_ok
        best_vec = np.where(use_fwd[:, :, None], fwd_vec, bwd_vec)
        best_len = np.minimum(fwd_len, bwd_len)
        return has_cont, best_vec, best_len, fwd_ok.astype(np.int8) + bwd_ok.astype(np.int8)

    has_x, tx, _, n_cont_x = _nb_diff_and_cont(1)
    has_y, ty, _, n_cont_y = _nb_diff_and_cont(0)
    n_cont = n_cont_x + n_cont_y  # 0..4 continuous 4-neighbors

    # Flying-pixel & sky-boundary trimming
    keep = valid.copy()
    if drop_flying_pixels:
        keep &= n_cont >= 1
        if sky_dilate_px > 0:
            k = 2 * int(sky_dilate_px) + 1
            near_sky = cv2.dilate(sky_or_invalid.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
            keep &= ~(near_sky & (n_cont <= 2))

    if not keep.any():
        return empty_surfel_cloud()

    is_porous_grid = n_cont <= 2

    # Lateral pixel footprint (m)
    min_f = max(min(float(cam.fx), float(cam.fy)), 1e-6)
    lateral = (s * np.where(valid, d, 0.0) / min_f).astype(np.float32)

    # Camera-facing fallback basis in ego frame for pixels missing a continuous tangent
    cam_right = rot[0]
    cam_down = -rot[1]
    cam_back = -rot[2]
    cam_back_norm = float(np.linalg.norm(cam_back))
    if cam_back_norm > 1e-9:
        cam_back = (cam_back / cam_back_norm).astype(np.float32)

    max_len = np.where(
        is_porous_grid,
        lateral * float(max_stretch_porous),
        lateral * float(max_stretch_smooth),
    )

    tu = np.where(has_x[:, :, None], tx, lateral[:, :, None] * cam_right[None, None, :])
    tv = np.where(has_y[:, :, None], ty, lateral[:, :, None] * cam_down[None, None, :])

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tu_len = np.linalg.norm(tu, axis=-1)
        tv_len = np.linalg.norm(tv, axis=-1)
        tu_scale = np.where(tu_len > 1e-6, np.clip(tu_len, lateral, max_len) / np.maximum(tu_len, 1e-6), 0.0)
        tv_scale = np.where(tv_len > 1e-6, np.clip(tv_len, lateral, max_len) / np.maximum(tv_len, 1e-6), 0.0)
        tu = tu * tu_scale[:, :, None]
        tv = tv * tv_scale[:, :, None]

        # Surface normal = normalize(tu x tv), oriented toward source camera
        nrm = np.cross(tu, tv)
        nrm_len = np.linalg.norm(nrm, axis=-1, keepdims=True)
        good_n = (has_x & has_y) & (nrm_len[..., 0] > 1e-9) & np.isfinite(nrm_len[..., 0])
        nrm = np.where(good_n[:, :, None], nrm / np.maximum(nrm_len, 1e-9), cam_back[None, None, :])
        view_dir = pos[None, None, :] - np.where(valid[:, :, None], grid_pts, 0.0)
        dot_v = np.sum(nrm * view_dir, axis=-1)
        nrm = np.where(dot_v[:, :, None] < 0.0, -nrm, nrm)

        foot = np.maximum(np.linalg.norm(tu, axis=-1), np.linalg.norm(tv, axis=-1))

    ys, xs = np.nonzero(keep)
    pts_out = grid_pts[ys, xs].astype(np.float32)
    tu_out = tu[ys, xs].astype(np.float32)
    tv_out = tv[ys, xs].astype(np.float32)
    nrm_out = nrm[ys, xs].astype(np.float32)
    foot_out = foot[ys, xs].astype(np.float32)

    fin = (
        np.all(np.isfinite(pts_out), axis=1)
        & np.all(np.isfinite(tu_out), axis=1)
        & np.all(np.isfinite(tv_out), axis=1)
        & np.all(np.isfinite(nrm_out), axis=1)
        & np.isfinite(foot_out)
    )
    if not fin.all():
        pts_out = pts_out[fin]
        tu_out = tu_out[fin]
        tv_out = tv_out[fin]
        nrm_out = nrm_out[fin]
        foot_out = foot_out[fin]
        ys = ys[fin]
        xs = xs[fin]

    return SurfelCloud(
        pts=pts_out,
        cols=rgb[ys, xs].astype(np.uint8),
        tu=tu_out,
        tv=tv_out,
        normal=nrm_out,
        foot=foot_out,
        is_porous=is_porous_grid[ys, xs],
        is_ground=np.zeros(ys.size, bool),
        labels=labs_grid[ys, xs].astype(np.int32),
    )


def merge_surfel_clouds(
    items: list[tuple[str, SurfelCloud, Optional[tuple[np.ndarray, np.ndarray]]]],
) -> SurfelCloud:
    """Merge multi-camera SurfelClouds with optional stale-camera rigid transform (R, t)."""
    pts_l, col_l, tu_l, tv_l, nrm_l, foot_l, por_l, gnd_l, lab_l = [], [], [], [], [], [], [], [], []
    for _, sc, tf in items:
        if sc.pts.shape[0] == 0:
            continue
        p, tu, tv, nrm = sc.pts, sc.tu, sc.tv, sc.normal
        if tf is not None:
            r, t = tf
            r32 = np.asarray(r, np.float32)
            t32 = np.asarray(t, np.float32)
            p = p @ r32.T + t32
            tu = tu @ r32.T
            tv = tv @ r32.T
            nrm = nrm @ r32.T
        pts_l.append(p)
        col_l.append(sc.cols)
        tu_l.append(tu)
        tv_l.append(tv)
        nrm_l.append(nrm)
        foot_l.append(sc.foot)
        por_l.append(sc.is_porous)
        gnd_l.append(sc.is_ground)
        lab_l.append(sc.labels)
    if not pts_l:
        return empty_surfel_cloud()
    return SurfelCloud(
        pts=np.concatenate(pts_l),
        cols=np.concatenate(col_l),
        tu=np.concatenate(tu_l),
        tv=np.concatenate(tv_l),
        normal=np.concatenate(nrm_l),
        foot=np.concatenate(foot_l),
        is_porous=np.concatenate(por_l),
        is_ground=np.concatenate(gnd_l),
        labels=np.concatenate(lab_l),
    )


def regularize_ground_plane(
    cloud: SurfelCloud,
    *,
    max_fit_dist_m: float = 55.0,
    max_reg_dist_m: float = 70.0,
    normal_z_min: float = 0.88,
    residual_band_m: float = 0.14,
    blend_alpha: float = 0.85,
    min_points: int = 500,
    min_inliers: int = 200,
    huber_delta_m: float = 0.08,
    irls_iters: int = 5,
) -> tuple[SurfelCloud, Optional[np.ndarray]]:
    """Geometry-only Huber IRLS quadratic ground-surface fit + normal/height regularization.

    Fits z = c0 + c1*x + c2*y + c3*x^2 + c4*x*y + c5*y^2 to near-horizontal points
    (|n_z| >= normal_z_min, -1.5 <= z <= 2.5, r <= max_fit_dist_m). Handles slopes and road
    camber while flattening depth quantization waves and multi-camera seams.
    """
    pts = cloud.pts
    if pts.shape[0] < int(min_points) or residual_band_m <= 0.0:
        return cloud, None

    fin = np.all(np.isfinite(pts), axis=1) & np.all(np.isfinite(cloud.normal), axis=1)
    if int(fin.sum()) < int(min_inliers):
        return cloud, None

    x = np.where(fin, pts[:, 0], 0.0)
    y = np.where(fin, pts[:, 1], 0.0)
    z = np.where(fin, pts[:, 2], 0.0)
    nz = np.where(fin, np.abs(cloud.normal[:, 2]), 0.0)
    r2 = x * x + y * y

    cand = (
        fin
        & (~cloud.is_porous)
        & (nz >= float(normal_z_min))
        & (r2 <= float(max_fit_dist_m) ** 2)
        & (np.abs(x) <= 14.0)
        & (z >= -1.5)
        & (z <= 2.5)
    )
    idx = np.nonzero(cand)[0]
    if idx.size < int(min_inliers):
        return cloud, None

    # Deterministic subsample up to 20,000 points for fast IRLS fit (<2 ms)
    if idx.size > 20000:
        step = idx.size // 20000
        idx = idx[::step]

    xf = x[idx].astype(np.float64)
    yf = y[idx].astype(np.float64)
    zf = z[idx].astype(np.float64)
    A = np.column_stack([np.ones_like(xf), xf, yf, xf * xf, xf * yf, yf * yf])
    w = np.ones_like(zf)
    coef: Optional[np.ndarray] = None
    delta = max(float(huber_delta_m), 1e-4)
    for _ in range(max(1, int(irls_iters))):
        Aw = A * w[:, None]
        try:
            coef, *_ = np.linalg.lstsq(Aw, zf * w, rcond=None)
        except np.linalg.LinAlgError:
            return cloud, None
        if coef is None or not np.all(np.isfinite(coef)):
            return cloud, None
        res = np.abs(zf - A @ coef)
        w = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-6))

    if coef is None or not np.all(np.isfinite(coef)):
        return cloud, None

    in_range = (
        fin
        & (r2 <= float(max_reg_dist_m) ** 2)
        & (np.abs(x) <= 22.0)
        & (~cloud.is_porous)
        & (nz >= float(normal_z_min) - 0.05)
    )
    ir = np.nonzero(in_range)[0]
    if ir.size == 0:
        return cloud, coef

    xr, yr, zr = x[ir], y[ir], z[ir]
    z_fit = (
        coef[0]
        + coef[1] * xr
        + coef[2] * yr
        + coef[3] * xr * xr
        + coef[4] * xr * yr
        + coef[5] * yr * yr
    ).astype(np.float32)
    res_r = np.abs(zr - z_fit)
    gnd_sel = np.isfinite(res_r) & (res_r <= float(residual_band_m))
    gi = ir[gnd_sel]
    if gi.size == 0:
        return cloud, coef

    pts_out = pts.copy()
    nrm_out = cloud.normal.copy()
    tu_out = cloud.tu.copy()
    tv_out = cloud.tv.copy()
    is_gnd = cloud.is_ground.copy()

    # Taper blend smoothly near residual_band_m edge to protect curbs
    taper = np.clip(1.0 - (res_r[gnd_sel] / float(residual_band_m)) ** 2, 0.0, 1.0)
    a = (float(blend_alpha) * taper).astype(np.float32)
    pts_out[gi, 2] = zr[gnd_sel] * (1.0 - a) + z_fit[gnd_sel] * a

    # Analytical ground normal (-dz/dx, -dz/dy, 1) normalized
    xg, yg = xr[gnd_sel], yr[gnd_sel]
    dzdx = (coef[1] + 2.0 * coef[3] * xg + coef[4] * yg).astype(np.float32)
    dzdy = (coef[2] + coef[4] * xg + 2.0 * coef[5] * yg).astype(np.float32)
    gn = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], axis=-1)
    gn /= np.maximum(np.linalg.norm(gn, axis=-1, keepdims=True), 1e-9)
    nrm_out[gi] = gn

    # Project tangents onto the smooth ground plane so surfels lie flat on the road
    tu_out[gi] -= np.sum(tu_out[gi] * gn, axis=-1, keepdims=True) * gn
    tv_out[gi] -= np.sum(tv_out[gi] * gn, axis=-1, keepdims=True) * gn
    is_gnd[gi] = True

    return (
        SurfelCloud(
            pts=pts_out,
            cols=cloud.cols,
            tu=tu_out,
            tv=tv_out,
            normal=nrm_out,
            foot=cloud.foot,
            is_porous=cloud.is_porous,
            is_ground=is_gnd,
            labels=cloud.labels,
        ),
        coef,
    )


def render_ewa_surfels(
    cloud: SurfelCloud,
    chase: CameraPose,
    *,
    max_radius_px: int = 4,
    filter_sigma_px: float = 0.50,
    fuzzy_eps_abs_m: float = 0.18,
    fuzzy_eps_rel: float = 0.025,
    porous_alpha: float = 0.85,
) -> F.SplatRender:
    """2-Pass Fuzzy Depth-Buffer Anisotropic 2D Gaussian Surfel Rasterizer (pure NumPy).

    Pass 1: Exact tilted-plane minimum depth buffer via np.minimum.at.
    Pass 2: Fuzzy-Z EWA Gaussian weighted accumulation via np.bincount.
    """
    h, w = max(0, int(chase.height)), max(0, int(chase.width))
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(UNKNOWN_RGB, np.uint8)
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32)
    out_hgt = np.zeros((h, w), np.float32)

    if cloud.pts.shape[0] == 0 or h == 0 or w == 0:
        return F.SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)

    max_rad = max(0, int(max_radius_px))
    sigma_px = max(float(filter_sigma_px), 1e-3)
    eps_abs = max(float(fuzzy_eps_abs_m), 1e-4)
    eps_rel = max(float(fuzzy_eps_rel), 0.0)
    near_f = float(chase.near_m)
    far_f = float(chase.far_m)

    # Sanitize any non-finite input surfels
    fin = (
        np.all(np.isfinite(cloud.pts), axis=1)
        & np.all(np.isfinite(cloud.tu), axis=1)
        & np.all(np.isfinite(cloud.tv), axis=1)
        & np.all(np.isfinite(cloud.normal), axis=1)
    )
    if not fin.any():
        return F.SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)

    rot_t = np.asarray(chase.rotation_matrix(), np.float32).T
    cpos = np.asarray(chase.pos, np.float32)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        c = (cloud.pts - cpos[None, :]) @ rot_t
    zc = c[:, 2]
    ok = fin & np.all(np.isfinite(c), axis=1) & (zc > near_f) & (zc <= far_f)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return F.SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)

    c = c[idx]
    zc = zc[idx]
    fx, fy, cx, cy = float(chase.fx), float(chase.fy), float(chase.cx), float(chase.cy)
    inv_z = 1.0 / zc
    uf = cx + fx * c[:, 0] * inv_z - 0.5
    vf = cy - fy * c[:, 1] * inv_z - 0.5
    ui = np.rint(uf).astype(np.int64)
    vi = np.rint(vf).astype(np.int64)
    inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    idx = idx[inside]
    if idx.size == 0:
        return F.SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)

    c = c[inside]
    zc = zc[inside]
    inv_z = inv_z[inside]
    uf = uf[inside]
    vf = vf[inside]
    ui = ui[inside]
    vi = vi[inside]

    tu_c = cloud.tu[idx] @ rot_t
    tv_c = cloud.tv[idx] @ rot_t
    nrm_c = cloud.normal[idx] @ rot_t
    cols = cloud.cols[idx].astype(np.float32)
    hgt = cloud.pts[idx, 2]
    por = cloud.is_porous[idx]
    lab = cloud.labels[idx]

    # Screen-space tangent Jacobian -> EWA 2D covariance Sigma = J J^T + sigma^2 I
    k_step = 0.58
    x_invz = c[:, 0] * inv_z
    y_invz = c[:, 1] * inv_z
    ju_x = k_step * fx * inv_z * (tu_c[:, 0] - x_invz * tu_c[:, 2])
    ju_y = k_step * (-fy) * inv_z * (tu_c[:, 1] - y_invz * tu_c[:, 2])
    jv_x = k_step * fx * inv_z * (tv_c[:, 0] - x_invz * tv_c[:, 2])
    jv_y = k_step * (-fy) * inv_z * (tv_c[:, 1] - y_invz * tv_c[:, 2])

    s2 = sigma_px * sigma_px
    a = ju_x * ju_x + jv_x * jv_x + s2
    b = ju_x * ju_y + jv_x * jv_y
    d_cov = ju_y * ju_y + jv_y * jv_y + s2

    tr = a + d_cov
    det = np.maximum(a * d_cov - b * b, 1e-6)
    disc = np.sqrt(np.maximum(0.25 * (a - d_cov) ** 2 + b * b, 0.0))
    lam_max = 0.5 * tr + disc
    rad = np.clip(np.floor(1.8 * np.sqrt(lam_max) + 0.15), 0, max_rad).astype(np.int64)
    rad = np.where(por, np.minimum(rad, 1), rad)

    inv_det = 1.0 / det
    ia = d_cov * inv_det
    ib = -b * inv_det
    id_cov = a * inv_det

    # Tilted plane depth gradient dz/du, dz/dv
    n_dot_r = nrm_c[:, 0] * x_invz + nrm_c[:, 1] * y_invz + nrm_c[:, 2]
    denom_n = np.where(np.abs(n_dot_r) > 0.25, n_dot_r, np.where(n_dot_r >= 0.0, 0.25, -0.25))
    gz_u = np.clip(-nrm_c[:, 0] * zc / (fx * denom_n), -0.8, 0.8)
    gz_v = np.clip(nrm_c[:, 1] * zc / (fy * denom_n), -0.8, 0.8)
    gz_u = np.where(por, 0.0, gz_u)
    gz_v = np.where(por, 0.0, gz_v)

    sub_u = ui.astype(np.float32) - uf
    sub_v = vi.astype(np.float32) - vf
    alpha_pt = np.where(por, np.float32(porous_alpha), np.float32(1.0))

    pad = int(rad.max()) if rad.size else 0
    hp, wp = h + 2 * pad, w + 2 * pad
    npix = hp * wp
    cflat = (vi + pad) * wp + (ui + pad)

    ring_sels = [
        np.arange(rad.size, dtype=np.int64) if m == 0 else np.nonzero(rad >= m)[0]
        for m in range(pad + 1)
    ]

    # PASS 1: Minimum tilted depth via pure NumPy np.minimum.at
    zmin = np.full(npix, 1e9, dtype=np.float32)
    for m in range(pad + 1):
        sel = ring_sels[m]
        if sel.size == 0:
            continue
        cf_s = cflat[sel]
        zc_s = zc[sel]
        gzu_s = gz_u[sel]
        gzv_s = gz_v[sel]
        su_s = sub_u[sel]
        sv_s = sub_v[sel]
        ia_s = ia[sel]
        ib_s = ib[sel]
        id_s = id_cov[sel]
        for dy in range(-m, m + 1):
            for dx in range(-m, m + 1):
                if max(abs(dy), abs(dx)) != m:
                    continue
                du = dx + su_s
                dv = dy + sv_s
                q = ia_s * du * du + 2.0 * ib_s * du * dv + id_s * dv * dv
                hit = q <= 3.2
                if not hit.any():
                    continue
                f = cf_s[hit] + (dy * wp + dx)
                z_pix = np.clip(
                    zc_s[hit] + gzu_s[hit] * du[hit] + gzv_s[hit] * dv[hit],
                    near_f,
                    far_f,
                ).astype(np.float32)
                np.minimum.at(zmin, f, z_pix)

    # PASS 2: Fuzzy-Z EWA Gaussian weighted accumulation via np.bincount
    acc_r = np.zeros(npix, dtype=np.float64)
    acc_g = np.zeros(npix, dtype=np.float64)
    acc_b = np.zeros(npix, dtype=np.float64)
    acc_z = np.zeros(npix, dtype=np.float64)
    acc_h = np.zeros(npix, dtype=np.float64)
    acc_w = np.zeros(npix, dtype=np.float64)
    win_lab = np.full(npix, -1, dtype=np.int32)

    for m in range(pad + 1):
        sel = ring_sels[m]
        if sel.size == 0:
            continue
        cf_s = cflat[sel]
        zc_s = zc[sel]
        gzu_s = gz_u[sel]
        gzv_s = gz_v[sel]
        su_s = sub_u[sel]
        sv_s = sub_v[sel]
        ia_s = ia[sel]
        ib_s = ib[sel]
        id_s = id_cov[sel]
        col_s = cols[sel]
        hgt_s = hgt[sel]
        alp_s = alpha_pt[sel]
        lab_s = lab[sel]
        for dy in range(-m, m + 1):
            for dx in range(-m, m + 1):
                if max(abs(dy), abs(dx)) != m:
                    continue
                du = dx + su_s
                dv = dy + sv_s
                q = ia_s * du * du + 2.0 * ib_s * du * dv + id_s * dv * dv
                hit = q <= 3.2
                if not hit.any():
                    continue
                f = cf_s[hit] + (dy * wp + dx)
                z_pix = np.clip(
                    zc_s[hit] + gzu_s[hit] * du[hit] + gzv_s[hit] * dv[hit],
                    near_f,
                    far_f,
                )
                zm = zmin[f]
                eps = np.maximum(zm * eps_rel, eps_abs)
                dz = z_pix - zm
                vis = dz <= eps
                if not vis.any():
                    continue
                fv = f[vis]
                qh = q[hit][vis]
                w_g = (
                    alp_s[hit][vis]
                    * np.exp(-0.5 * qh - 2.0 * np.maximum(dz[vis] / eps[vis], 0.0))
                ).astype(np.float64)
                cv = col_s[hit][vis]
                acc_r += np.bincount(fv, weights=w_g * cv[:, 0], minlength=npix)
                acc_g += np.bincount(fv, weights=w_g * cv[:, 1], minlength=npix)
                acc_b += np.bincount(fv, weights=w_g * cv[:, 2], minlength=npix)
                acc_z += np.bincount(fv, weights=w_g * z_pix[vis], minlength=npix)
                acc_h += np.bincount(fv, weights=w_g * hgt_s[hit][vis], minlength=npix)
                acc_w += np.bincount(fv, weights=w_g, minlength=npix)
                if m == 0:
                    win_lab[fv] = lab_s[hit][vis]
                elif m == 1:
                    empty_l = win_lab[fv] < 0
                    if empty_l.any():
                        win_lab[fv[empty_l]] = lab_s[hit][vis][empty_l]

    w_img = acc_w.reshape(hp, wp)[pad : pad + h, pad : pad + w]
    obs_np = w_img > 1e-4
    inv_w = np.where(obs_np, 1.0 / np.maximum(w_img, 1e-6), 0.0)
    if obs_np.any():
        r_crop = acc_r.reshape(hp, wp)[pad : pad + h, pad : pad + w]
        g_crop = acc_g.reshape(hp, wp)[pad : pad + h, pad : pad + w]
        b_crop = acc_b.reshape(hp, wp)[pad : pad + h, pad : pad + w]
        z_crop = acc_z.reshape(hp, wp)[pad : pad + h, pad : pad + w]
        h_crop = acc_h.reshape(hp, wp)[pad : pad + h, pad : pad + w]
        l_crop = win_lab.reshape(hp, wp)[pad : pad + h, pad : pad + w]
        out_rgb[obs_np, 0] = np.clip(np.rint(r_crop[obs_np] * inv_w[obs_np]), 0, 255).astype(np.uint8)
        out_rgb[obs_np, 1] = np.clip(np.rint(g_crop[obs_np] * inv_w[obs_np]), 0, 255).astype(np.uint8)
        out_rgb[obs_np, 2] = np.clip(np.rint(b_crop[obs_np] * inv_w[obs_np]), 0, 255).astype(np.uint8)
        out_depth[obs_np] = (z_crop[obs_np] * inv_w[obs_np]).astype(np.float32)
        out_hgt[obs_np] = (h_crop[obs_np] * inv_w[obs_np]).astype(np.float32)
        out_lab[obs_np] = l_crop[obs_np]

    return F.SplatRender(out_rgb, out_depth, obs_np, out_lab, int(idx.size), out_hgt)


def project_porous_mask(cloud: SurfelCloud, chase: CameraPose) -> np.ndarray:
    """Project porous (foliage) surfel centers into a boolean (H, W) mask in the chase view."""
    h, w = max(0, int(chase.height)), max(0, int(chase.width))
    mask = np.zeros((h, w), bool)
    if h == 0 or w == 0 or cloud.pts.shape[0] == 0 or not cloud.is_porous.any():
        return mask
    pts_p = cloud.pts[cloud.is_porous]
    rot_t = np.asarray(chase.rotation_matrix(), np.float32).T
    cp = (pts_p - np.asarray(chase.pos, np.float32)) @ rot_t
    zp = cp[:, 2]
    okp = np.all(np.isfinite(cp), axis=1) & (zp > float(chase.near_m)) & (zp <= float(chase.far_m))
    if not okp.any():
        return mask
    up = np.rint(float(chase.cx) + float(chase.fx) * cp[okp, 0] / zp[okp] - 0.5).astype(np.int64)
    vp = np.rint(float(chase.cy) - float(chase.fy) * cp[okp, 1] / zp[okp] - 0.5).astype(np.int64)
    inp = (up >= 0) & (up < w) & (vp >= 0) & (vp < h)
    mask[vp[inp], up[inp]] = True
    return mask


def carve_memory_strict_v2(
    mem: F.WorldMemory,
    world_to_ego: Callable[[np.ndarray], np.ndarray],
    fresh_cams: list[tuple[CameraPose, np.ndarray, Optional[np.ndarray], float]],
    *,
    max_range_m: float = 220.0,
    z_min_m: float = 0.14,
    margin_m: float = 0.45,
    margin_rel: float = 0.06,
) -> int:
    """Unbounded-range, full-height free-space + true-SKY-ray carving for WorldMemory.

    Carves:
    1. Ego swept corridor (|x| <= 1.6, |y| <= 3.5, 0.14 <= z <= 3.0).
    2. Memory voxels strictly in front of fresh finite depth (zc < d_obs - margin) up to max_range_m.
    3. Memory voxels along explicit true-SKY rays (sky_mask == True) within 0.90 * cam_far_m
       (never carves distant valid terrain near far_m or depth dropouts where sky_mask is False).
    """
    n = mem._keys.shape[0]
    if n == 0:
        return 0
    pts_ego = np.asarray(world_to_ego(mem._pos.astype(np.float64)), np.float64)
    fin = np.all(np.isfinite(pts_ego), axis=1)
    in_corr = (
        fin
        & (pts_ego[:, 0] >= -1.6)
        & (pts_ego[:, 0] <= 1.6)
        & (pts_ego[:, 1] >= -3.5)
        & (pts_ego[:, 1] <= 3.5)
        & (pts_ego[:, 2] >= 0.14)
        & (pts_ego[:, 2] <= 3.0)
    )
    keep = fin & (~in_corr)
    if fresh_cams and keep.any():
        r2 = pts_ego[:, 0] ** 2 + pts_ego[:, 1] ** 2
        cand = keep & (pts_ego[:, 2] >= float(z_min_m)) & (r2 <= float(max_range_m) ** 2)
        idx = np.nonzero(cand)[0]
        if idx.size > 0:
            pe = pts_ego[idx]
            carved = np.zeros(idx.size, bool)
            for cam, depth_m, sky_mask, cam_far_m in fresh_cams:
                d = np.asarray(depth_m, np.float32)
                sk = np.asarray(sky_mask, bool) if sky_mask is not None else None
                c = (pe - np.asarray(cam.pos, np.float64)) @ np.asarray(cam.rotation_matrix(), np.float64).T
                zc = c[:, 2]
                z_cap = min(float(max_range_m), 0.90 * float(cam_far_m))
                ok = (zc > 0.6) & (zc < z_cap)
                if not ok.any():
                    continue
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = np.rint(cam.cx + cam.fx * c[ok, 0] / zc[ok] - 0.5).astype(np.int64)
                    v = np.rint(cam.cy - cam.fy * c[ok, 1] / zc[ok] - 0.5).astype(np.int64)
                in_img = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
                ok_idx = np.nonzero(ok)[0][in_img]
                if ok_idx.size == 0:
                    continue
                vi_s, ui_s = v[in_img], u[in_img]
                d_obs = d[vi_s, ui_s]
                margin = np.maximum(float(margin_m), float(margin_rel) * zc[ok_idx])
                hit_free = np.isfinite(d_obs) & (zc[ok_idx] < d_obs - margin)
                if sk is not None:
                    hit_sky = sk[vi_s, ui_s]
                    carved[ok_idx[hit_free | hit_sky]] = True
                else:
                    carved[ok_idx[hit_free]] = True
            keep[idx[carved]] = False
    dropped = int((~keep).sum())
    if dropped > 0:
        mem._keys = mem._keys[keep]
        mem._pos = mem._pos[keep]
        mem._rgb = mem._rgb[keep]
        mem._foot = mem._foot[keep]
        mem._t = mem._t[keep]
    return dropped


def render_memory_clean(
    pts_ego: np.ndarray,
    rgb: np.ndarray,
    foot: np.ndarray,
    age_s: np.ndarray,
    chase: CameraPose,
    observed: np.ndarray,
    obs_depth: np.ndarray,
    *,
    dilate_px: int = 12,
    voxel_m: float = F.MEMORY_VOXEL_M,
    max_foot_m: float = 0.28,
    occ_edge_rel: float = 0.12,
    occ_halo_px: int = 15,
    occ_z_min_m: float = 0.35,
) -> F.SplatRender:
    """Render WorldMemory with smooth EWA Gaussian surfels + foreground occlusion-cone guard.

    Prevents:
    1. Giant blocky squares (clamps memory footprint to [voxel_m, max_foot_m]).
    2. Stray mid-air dots inside foreground car occlusion cones (rejects mid-air memory voxels
       with height_m > occ_z_min_m inside unobserved halos adjacent to sharp depth discontinuities).
    """
    p = np.asarray(pts_ego, np.float32).reshape(-1, 3)
    h, w = int(chase.height), int(chase.width)
    if p.shape[0] == 0:
        return render_ewa_surfels(empty_surfel_cloud(), chase)

    c = (p - np.asarray(chase.pos, np.float32)[None, :]) @ np.asarray(chase.rotation_matrix(), np.float32).T
    zc = c[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & (zc > chase.near_m) & (zc <= chase.far_m)
        zs = np.where(ok, zc, 1.0)
        u = np.floor(chase.cx + chase.fx * c[:, 0] / zs)
        v = np.floor(chase.cy - chase.fy * c[:, 1] / zs)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    obs_b = np.asarray(observed, bool)
    near = F._dilate(~obs_b, dilate_px)
    ui = np.where(ok, u, 0).astype(np.int64)
    vi = np.where(ok, v, 0).astype(np.int64)
    sel = np.nonzero(ok & near[vi, ui])[0]
    if sel.size == 0:
        return render_ewa_surfels(empty_surfel_cloud(), chase)

    ps = p[sel]
    cs = np.asarray(rgb, np.uint8).reshape(-1, 3)[sel]
    fs = np.clip(
        np.maximum(np.asarray(foot, np.float32).reshape(-1)[sel], 1.5 * float(voxel_m)),
        float(voxel_m),
        float(max_foot_m),
    )
    labs = np.rint(np.asarray(age_s, np.float64).reshape(-1)[sel] * 1000.0).astype(np.int32)

    rot = np.asarray(chase.rotation_matrix(), np.float32)
    is_gnd_m = ps[:, 2] < 0.30
    tu = np.where(is_gnd_m[:, None], np.array([1.0, 0.0, 0.0], np.float32), rot[0]) * fs[:, None]
    tv = np.where(is_gnd_m[:, None], np.array([0.0, 1.0, 0.0], np.float32), -rot[1]) * fs[:, None]
    nrm = np.where(is_gnd_m[:, None], np.array([0.0, 0.0, 1.0], np.float32), -rot[2])
    mcloud = SurfelCloud(ps, cs, tu, tv, nrm, fs, ~is_gnd_m, is_gnd_m, labs)
    layer = render_ewa_surfels(mcloud, chase, max_radius_px=4, filter_sigma_px=0.65, porous_alpha=0.9)

    # Foreground occlusion-cone guard
    if obs_b.any():
        d_raw = np.asarray(obs_depth, np.float32)
        d_valid = obs_b & np.isfinite(d_raw) & (d_raw > 0.0)
        if d_valid.any():
            d_obs = np.where(d_valid, d_raw, 0.0).astype(np.float32)
            d_max = cv2.dilate(d_obs, np.ones((5, 5), np.uint8))
            d_min_inv = cv2.dilate(
                np.where(d_valid, 1.0 / np.maximum(d_obs, 0.5), 0.0).astype(np.float32),
                np.ones((5, 5), np.uint8),
            )
            d_min = np.where(d_min_inv > 0.0, 1.0 / np.maximum(d_min_inv, 1e-6), 0.0)
            fg_edge = (d_min > 0.0) & ((d_max - d_min) / np.maximum(d_min, 1.0) > float(occ_edge_rel))
            hk = max(1, int(occ_halo_px))
            occ_halo = cv2.dilate(fg_edge.astype(np.uint8), np.ones((hk, hk), np.uint8)) > 0
            bad_mem = (~obs_b) & layer.observed & occ_halo & (layer.height_m > float(occ_z_min_m))
            if bad_mem.any():
                layer.observed[bad_mem] = False
    return layer


def bg_occlusion_fill(
    img_rgb: np.ndarray,
    taken: np.ndarray,
    obs: np.ndarray,
    obs_depth: np.ndarray,
    *,
    fg_edge_rel: float = 0.12,
    fg_edge_k: int = 7,
    fg_dilate_k: int = 5,
    sigmas: tuple[float, ...] = (2.0, 5.0, 11.0, 22.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Depth-aware far-side background fill for remaining unfilled occlusion holes.

    Excludes foreground-side depth-jump edges from donating color so foreground car colors never
    bleed into the occluded background behind them.
    """
    taken_b = np.asarray(taken, bool)
    unfilled = ~taken_b
    if not unfilled.any():
        return np.asarray(img_rgb, np.uint8), np.zeros_like(unfilled)

    obs_b = np.asarray(obs, bool)
    d_raw = np.asarray(obs_depth, np.float32)
    d_valid = obs_b & np.isfinite(d_raw) & (d_raw > 0.0)
    d = np.where(d_valid, d_raw, 0.0).astype(np.float32)
    ek = max(1, int(fg_edge_k))
    dk = max(1, int(fg_dilate_k))
    d_max = cv2.dilate(d, np.ones((ek, ek), np.uint8))
    is_fg_edge = d_valid & ((d_max - d) / np.maximum(d, 1.0) > float(fg_edge_rel))
    fg_dil = cv2.dilate(is_fg_edge.astype(np.uint8), np.ones((dk, dk), np.uint8)) > 0

    donor = taken_b & (~fg_dil)
    out = np.asarray(img_rgb, np.float32).copy()
    w = donor.astype(np.float32)
    cur = out.copy()
    todo = unfilled.copy()
    for sg in sigmas:
        if not todo.any():
            break
        num = cv2.GaussianBlur(cur * w[..., None], (0, 0), float(sg))
        den = cv2.GaussianBlur(w, (0, 0), float(sg))
        fill_now = todo & (den > 1e-3)
        if fill_now.any():
            out[fill_now] = num[fill_now] / den[fill_now, None]
            cur = out.copy()
            w = w.copy()
            w[fill_now] = 1.0
            todo = todo & (~fill_now)
    filled = unfilled & (~todo)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), filled
