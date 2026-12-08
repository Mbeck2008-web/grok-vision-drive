"""Vendored reference pieces of the RV far view (origin/gvd/rv-far-visualizer @ 49be807), copied verbatim so the
pixlean_u16hyb codec and its tests run on origin/main, which does not contain python/viz/rv_far_view.py.
Only the parts the codec needs are here: CameraPose, SourceFrame, rigid, outside_ego_body, unproject_unbounded,
unproject_labels, and the constants RV_FAR_RIG / RV_FAR_FOOT_MAX_STRETCH / ego-cut box. If rv_far_view lands on main,
this module can be replaced by `from python.viz import rv_far_view`.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
RV_FAR_RIG: tuple[str, ...] = ("narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear")
RV_FAR_FOOT_MAX_STRETCH: float = 6.0
EGO_CUT_HALF_W: float = 1.05
EGO_CUT_Y0: float = -2.45
EGO_CUT_Y1: float = 2.4
EGO_CUT_Z0: float = 0.15
EGO_CUT_Z1: float = 1.6

@dataclass(frozen=True)
class CameraPose:
    """Pinhole camera intrinsics + ego-frame pose (+X right, +Y forward, +Z up)."""

    cam_id: str
    pos: tuple[float, float, float]
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    fwd: tuple[float, float, float]
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    near_m: float
    far_m: float

    def rotation_matrix(self) -> np.ndarray:
        """3x3 matrix whose rows are [right, up, fwd] in ego coordinates."""
        return np.array([self.right, self.up, self.fwd], dtype=np.float64)


@dataclass(frozen=True)
class SourceFrame:
    """One camera frame: RGB uint8 (H, W, 3), planar metric depth (H, W), optional keep mask."""

    cam: CameraPose
    rgb: np.ndarray
    depth_m: np.ndarray
    keep_mask: np.ndarray | None = None
    stride: int = 1
    labels: np.ndarray | None = None


def rigid(pts: np.ndarray, rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``pts @ rot.T + t`` (row points)."""
    return np.asarray(pts, np.float64) @ np.asarray(rot, np.float64).T + np.asarray(t, np.float64)[None, :]


def outside_ego_body(pts: np.ndarray) -> np.ndarray:
    """True for points not inside the ego body box (ego frame)."""
    p = np.asarray(pts, np.float64)
    inside = (
        (np.abs(p[:, 0]) <= EGO_CUT_HALF_W)
        & (p[:, 1] >= EGO_CUT_Y0)
        & (p[:, 1] <= EGO_CUT_Y1)
        & (p[:, 2] >= EGO_CUT_Z0)
        & (p[:, 2] <= EGO_CUT_Z1)
    )
    return ~inside


    """Valid pixels -> ego points (N, 3), colours (N, 3) uint8, splat footprint (N,) metres.

    Valid = finite depth > 0 and the keep mask. No near/far range test: distance never drops a
    pixel. ``stride`` > 1 keeps every stride-th pixel in x and y (per-pixel budget, not distance).
    """
    cam = view.cam
    rgb = np.asarray(view.rgb)
    depth = np.asarray(view.depth_m)
    if depth.ndim != 2 or rgb.shape != depth.shape + (3,):
        raise ValueError(f"rgb {rgb.shape} / depth {depth.shape} mismatch")
    if not (cam.fx > 0 and cam.fy > 0):
        raise ValueError("focal lengths must be positive")
    s = int(view.stride)
    if s < 1:
        raise ValueError("stride must be >= 1")
    h, w = depth.shape
    d = depth.astype(np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    if view.keep_mask is not None:
        km = np.asarray(view.keep_mask, bool)
        if km.shape != (h, w):
            raise ValueError("keep_mask shape mismatch")
        valid &= km
    if s > 1:
        grid = np.zeros((h, w), bool)
        grid[::s, ::s] = True
        valid &= grid
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty((0,))
    # Ego-frame point for every pixel on the stride grid (NaN where invalid), so the splat
    # footprint can follow the surface: a road seen at a grazing angle is stretched far more
    # along the ground than d / f, and the chase camera sees it from above.
    gy = np.arange(0, h, s)
    gx = np.arange(0, w, s)
    dg = np.where(valid[::s, ::s], d[::s, ::s], np.nan)
    xg = (gx[None, :] + 0.5 - cam.cx) / cam.fx * dg
    yg = -(gy[:, None] + 0.5 - cam.cy) / cam.fy * dg
    grid_pts = np.asarray(cam.pos, np.float64) + np.stack([xg, yg, dg], axis=-1) @ cam.rotation_matrix()
    lateral = s * dg / min(cam.fx, cam.fy)
    foot = lateral.copy()
    for axis in (0, 1):
        fwd = np.full(dg.shape, np.nan)
        bwd = np.full(dg.shape, np.nan)
        diff = np.linalg.norm(np.diff(grid_pts, axis=axis), axis=-1)
        if axis == 0:
            fwd[:-1] = diff
            bwd[1:] = diff
        else:
            fwd[:, :-1] = diff
            bwd[:, 1:] = diff
        # The nearer neighbour is the same surface; the far side of an edge is not.
        with np.errstate(invalid="ignore"):
            step = np.fmin(fwd, bwd)
            foot = np.where(np.isfinite(step), np.fmax(foot, step), foot)
    foot = np.fmin(foot, lateral * RV_FAR_FOOT_MAX_STRETCH)
    gys, gxs = ys // s, xs // s
    return grid_pts[gys, gxs], rgb[ys, xs].astype(np.uint8), foot[gys, gxs]


def unproject_labels(view: SourceFrame) -> np.ndarray:
    """Labels for the same pixels ``unproject_unbounded`` keeps (same order)."""
    if view.labels is None:
        raise ValueError("view has no labels")
    d = np.asarray(view.depth_m, np.float64)
    h, w = d.shape
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    if view.keep_mask is not None:
        valid &= np.asarray(view.keep_mask, bool)
    s = int(view.stride)
    if s > 1:
        grid = np.zeros((h, w), bool)
        grid[::s, ::s] = True
        valid &= grid
    return np.asarray(view.labels)[valid]
def unproject_unbounded(view: SourceFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Valid pixels -> ego points (N, 3), colours (N, 3) uint8, splat footprint (N,) metres.

    Valid = finite depth > 0 and the keep mask. No near/far range test: distance never drops a
    pixel. ``stride`` > 1 keeps every stride-th pixel in x and y (per-pixel budget, not distance).
    """
    cam = view.cam
    rgb = np.asarray(view.rgb)
    depth = np.asarray(view.depth_m)
    if depth.ndim != 2 or rgb.shape != depth.shape + (3,):
        raise ValueError(f"rgb {rgb.shape} / depth {depth.shape} mismatch")
    if not (cam.fx > 0 and cam.fy > 0):
        raise ValueError("focal lengths must be positive")
    s = int(view.stride)
    if s < 1:
        raise ValueError("stride must be >= 1")
    h, w = depth.shape
    d = depth.astype(np.float64)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    if view.keep_mask is not None:
        km = np.asarray(view.keep_mask, bool)
        if km.shape != (h, w):
            raise ValueError("keep_mask shape mismatch")
        valid &= km
    if s > 1:
        grid = np.zeros((h, w), bool)
        grid[::s, ::s] = True
        valid &= grid
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty((0,))
    # Ego-frame point for every pixel on the stride grid (NaN where invalid), so the splat
    # footprint can follow the surface: a road seen at a grazing angle is stretched far more
    # along the ground than d / f, and the chase camera sees it from above.
    gy = np.arange(0, h, s)
    gx = np.arange(0, w, s)
    dg = np.where(valid[::s, ::s], d[::s, ::s], np.nan)
    xg = (gx[None, :] + 0.5 - cam.cx) / cam.fx * dg
    yg = -(gy[:, None] + 0.5 - cam.cy) / cam.fy * dg
    grid_pts = np.asarray(cam.pos, np.float64) + np.stack([xg, yg, dg], axis=-1) @ cam.rotation_matrix()
    lateral = s * dg / min(cam.fx, cam.fy)
    foot = lateral.copy()
    for axis in (0, 1):
        fwd = np.full(dg.shape, np.nan)
        bwd = np.full(dg.shape, np.nan)
        diff = np.linalg.norm(np.diff(grid_pts, axis=axis), axis=-1)
        if axis == 0:
            fwd[:-1] = diff
            bwd[1:] = diff
        else:
            fwd[:, :-1] = diff
            bwd[:, 1:] = diff
        # The nearer neighbour is the same surface; the far side of an edge is not.
        with np.errstate(invalid="ignore"):
            step = np.fmin(fwd, bwd)
            foot = np.where(np.isfinite(step), np.fmax(foot, step), foot)
    foot = np.fmin(foot, lateral * RV_FAR_FOOT_MAX_STRETCH)
    gys, gxs = ys // s, xs // s
    return grid_pts[gys, gxs], rgb[ys, xs].astype(np.uint8), foot[gys, gxs]


