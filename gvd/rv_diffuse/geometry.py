"""3D conditioning planes for the RV smoother: per-pixel depth from the fused render + a BEV crop aligned to it.

Review / Reality-View only: nothing here (or anywhere in gvd.rv_diffuse) is a driving-model input.

Inputs (both optional; missing -> its planes are all zero, which the zero-init conv_in channels turn into an
exact no-op, at init and after training, because those channels carry no bias):
  depth: HxW float32, planar camera z in metres (distance along the camera optical axis, NOT the
         Euclidean camera-to-point distance) from the fused multi-camera render, the same quantity as SplatRender.depth_m
         (rv_far_view.render_splats) and Tracer's #370 cond cache (GVD depth-convention ruling). Invalid = non-finite or <= 0
         (no fused point behind that px; typically the holes).
  bev:   HxWx4 float32 = the BEV height/colour map already resampled to the render grid (see sample_bev):
         [..., 0] height in metres relative to the ego ground plane (NaN = BEV cell unknown), [..., 1:4] RGB 0..255.

GEO_CHANNELS = 7 planes, float32, all finite, all 0 where the input is missing:
  0 log-depth   log(d / DEPTH_MIN) / log(DEPTH_MAX / DEPTH_MIN) clipped to [0, 1]; 0 where invalid
  1 depth valid 1 / 0
  2 BEV height  height / BEV_HEIGHT_RANGE clipped to [-1, 1]; 0 where unknown
  3-5 BEV RGB   rgb / 127.5 - 1 in [-1, 1]; 0 where unknown
  6 BEV valid   1 / 0
"""
from __future__ import annotations

import numpy as np

GEO_CHANNELS = 7
# Named config constants for the 3D condition planes (the 7:52 doc gives no ranges; these are the defaults).
GEO_CONFIG = {
    "depth_min_m": 0.5,         # m; nearer depth is clipped to 0
    "depth_max_m": 200.0,       # m; farther depth is clipped to 1
    "bev_height_range_m": 4.0,  # m; |BEV height| beyond this is clipped to +-1
    "bev_cell_m": 0.2,          # m; BEV grid cell of the fused 3D cloud (recorded; sample_bev takes res_m)
}
DEPTH_MIN = GEO_CONFIG["depth_min_m"]
DEPTH_MAX = GEO_CONFIG["depth_max_m"]
BEV_HEIGHT_RANGE = GEO_CONFIG["bev_height_range_m"]


def _shape_check(a, shape, ndim_last, name):
    a = np.asarray(a)
    want = tuple(shape) + ((ndim_last,) if ndim_last else ())
    if a.shape != want:
        raise ValueError(f"{name} must have shape {want}, got {a.shape}")
    if not np.issubdtype(a.dtype, np.floating):
        raise ValueError(f"{name} must be float, got {a.dtype}")
    return a.astype(np.float32, copy=False)


def check_depth(depth, shape) -> np.ndarray:
    return _shape_check(depth, shape, 0, "depth")


def check_bev(bev, shape) -> np.ndarray:
    return _shape_check(bev, shape, 4, "bev")


def geo_planes(depth: np.ndarray | None, bev: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    """HxWxGEO_CHANNELS float32 condition planes (module docstring)."""
    h, w = int(shape[0]), int(shape[1])
    out = np.zeros((h, w, GEO_CHANNELS), np.float32)
    if depth is not None:
        d = check_depth(depth, (h, w))
        ok = np.isfinite(d) & (d > 0)
        dd = np.where(ok, d, DEPTH_MIN)
        ld = np.log(np.maximum(dd, 1e-12) / DEPTH_MIN) / np.log(DEPTH_MAX / DEPTH_MIN)
        out[..., 0] = np.where(ok, np.clip(ld, 0.0, 1.0), 0.0)
        out[..., 1] = ok
    if bev is not None:
        b = check_bev(bev, (h, w))
        ok = np.isfinite(b).all(-1)
        out[..., 2] = np.where(ok, np.clip(np.nan_to_num(b[..., 0]) / BEV_HEIGHT_RANGE, -1.0, 1.0), 0.0)
        rgb = np.clip(np.nan_to_num(b[..., 1:4]), 0.0, 255.0) / 127.5 - 1.0
        out[..., 3:6] = np.where(ok[..., None], rgb, 0.0)
        out[..., 6] = ok
    return out


def sample_bev(height: np.ndarray, rgb: np.ndarray, xy: np.ndarray, *, origin_xy: tuple[float, float],
               res_m: float) -> np.ndarray:
    """Resample a BEV height/colour map onto the render grid (nearest cell): the 'BEV crop aligned to the render'.

    height: GHxGW float (NaN = unknown), rgb: GHxGWx3 uint8, cell (i, j) covers world
    x in [ox + j*res, ox + (j+1)*res), y in [oy + i*res, oy + (i+1)*res).
    xy: HxWx2 float, world (x, y) in metres of each render px's fused 3D point (NaN = no point).
    Returns HxWx4 float32 [height, r, g, b]; px with no point / outside the map / unknown cell get
    height NaN and rgb 0 (geo_planes then marks them invalid).
    """
    height = np.asarray(height, np.float32)
    rgb = np.asarray(rgb)
    xy = np.asarray(xy, np.float64)
    if height.ndim != 2 or rgb.shape != height.shape + (3,) or xy.ndim != 3 or xy.shape[2] != 2 or res_m <= 0:
        raise ValueError("sample_bev: height GHxGW, rgb GHxGWx3, xy HxWx2, res_m > 0")
    gh, gw = height.shape
    fin = np.isfinite(xy).all(-1)
    j = np.floor((np.where(fin, xy[..., 0], 0.0) - origin_xy[0]) / res_m).astype(np.int64)
    i = np.floor((np.where(fin, xy[..., 1], 0.0) - origin_xy[1]) / res_m).astype(np.int64)
    inside = fin & (i >= 0) & (i < gh) & (j >= 0) & (j < gw)
    ii, jj = np.clip(i, 0, gh - 1), np.clip(j, 0, gw - 1)
    hv = height[ii, jj]
    ok = inside & np.isfinite(hv)
    out = np.zeros(xy.shape[:2] + (4,), np.float32)
    out[..., 0] = np.where(ok, hv, np.nan)
    out[..., 1:4] = np.where(ok[..., None], rgb[ii, jj].astype(np.float32), 0.0)
    return out
