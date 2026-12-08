"""Reality View far-chase visualizer (offline CPU): unbounded point splats + ice-blue ribbon.

Spec/AC: /workspace/shared-cache/gvd-rv-far-visualizer-spec.md. Target look: coloured camera-pixel
splats on a dark void, ego from behind and far above, flat ribbon on the road (ansr42 reference,
"just a lot farther away"). The chase poses live in ``reality_view_c.RV_CHASE_PRESETS``.

NO DISTANCE LIMIT (Michael, 2026-12-07): nothing here drops a point for being far. A source pixel
is skipped only when its depth is non-finite or <= 0 (the clip decoder maps the sensor's own
no-return sentinel to NaN), or when the caller's keep mask says so (sky, ego body). The chase far
plane is ``RV_FAR_UNBOUNDED_M``, beyond any recorded depth. Points thin out with distance only
because the source pixels get sparse; a point budget is met by a uniform per-pixel stride
(``budget_indices``), never by distance.

Isolation: offline / test process only. NumPy + stdlib, no GT reads (the caller passes arrays),
no control-loop or safety-path imports, live stays OFF (``RV_FAR_LIVE_ENABLED``; the live pane is the
view_select placeholder until a depth head exists).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from python.viz.reality_view_c import RV_PRESET_FAR_M, UNKNOWN_RGB, CameraPose

RV_FAR_LIVE_ENABLED: bool = False
RV_FAR_UNBOUNDED_M: float = RV_PRESET_FAR_M
RV_FAR_MAX_SPLAT_RADIUS_PX: int = 8
# Surface-following splat footprint is capped at this multiple of the pixel's lateral footprint
# (d / f): enough to close grazing-angle road gaps without turning foliage edges into big blocks.
RV_FAR_FOOT_MAX_STRETCH: float = 6.0

# GVD ice-blue (stage.py ICE_HI is BGR (248, 238, 214) -> RGB (214, 238, 248)).
ICE_EDGE_RGB: tuple[int, int, int] = (214, 238, 248)
ICE_FILL_RGB: tuple[int, int, int] = (120, 196, 240)
RIBBON_FILL_ALPHA: float = 0.62
RIBBON_EDGE_ALPHA: float = 0.95
RIBBON_WIDTH_M: float = 1.8
RIBBON_LIFT_M: float = 0.03
RIBBON_STEP_M: float = 0.2
RIBBON_DEPTH_TOL_REL: float = 0.03
RIBBON_DEPTH_TOL_ABS_M: float = 0.3
# With a scene height buffer, only splats standing this far above the ribbon (cars, walls, poles)
# hide it; coarse road splats at the ribbon's own height never cut it into bands.
RIBBON_OCCLUDER_MIN_HEIGHT_M: float = 0.4

# Ego body cut (ego frame, metres): splats from the car's own hood / trunk / mirrors. The road
# under the car (z < 0.15) is kept. Same footprint as rv_ego_model's box, plus a small margin.
EGO_CUT_HALF_W: float = 1.05
EGO_CUT_Y0: float = -2.45
EGO_CUT_Y1: float = 2.4
EGO_CUT_Z0: float = 0.15
EGO_CUT_Z1: float = 1.6


@dataclass(frozen=True)
class SourceFrame:
    """One camera frame: RGB uint8 (H, W, 3), planar metric depth (H, W), optional keep mask."""

    cam: CameraPose
    rgb: np.ndarray
    depth_m: np.ndarray
    keep_mask: np.ndarray | None = None
    stride: int = 1
    labels: np.ndarray | None = None


@dataclass(frozen=True)
class SplatRender:
    rgb: np.ndarray
    depth_m: np.ndarray
    observed: np.ndarray
    label: np.ndarray | None
    point_count: int
    height_m: np.ndarray | None = None


def recorded_depth_to_m(depth_cm: np.ndarray, sensor_far_m: float) -> np.ndarray:
    """Recorded uint16 planar-z centimetres -> metres; the sensor's no-return sentinel -> NaN.

    The recorder writes ``far_m * 100 (+ a few cm)`` where nothing was hit (sky) and saturates at
    65535. Those pixels have no surface, so they are not points. Every real return is kept, at any
    distance.
    """
    cm = np.asarray(depth_cm)
    far = float(sensor_far_m)
    if not math.isfinite(far) or far <= 0.0:
        raise ValueError(f"sensor_far_m must be finite and > 0, got {sensor_far_m!r}")
    sentinel = min(65535, int(round(far * 100.0)))
    out = (cm.astype(np.float64) / 100.0).astype(np.float32)
    out[(cm >= sentinel) | (cm <= 0)] = np.nan
    return out


def budget_indices(n: int, cap: int) -> np.ndarray:
    """Uniform per-point indices keeping at most ``cap`` of ``n`` (never selects by distance)."""
    n = int(n)
    cap = int(cap)
    if cap < 1:
        raise ValueError("cap must be >= 1")
    if n <= cap:
        return np.arange(n, dtype=np.int64)
    return np.floor(np.linspace(0, n - 1, cap)).astype(np.int64)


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


def horizon_v(cam: CameraPose) -> float:
    """Image row of the ego-frame horizon (direction +Y at infinity)."""
    c = cam.rotation_matrix() @ np.array([0.0, 1.0, 0.0])
    if c[2] <= 1e-12:
        raise ValueError("camera does not look forward")
    return float(cam.cy - cam.fy * c[1] / c[2])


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


def render_splats(
    pts: np.ndarray,
    cols: np.ndarray,
    foot_m: np.ndarray,
    chase: CameraPose,
    *,
    labels: np.ndarray | None = None,
    max_radius_px: int = RV_FAR_MAX_SPLAT_RADIUS_PX,
) -> SplatRender:
    """Depth-adaptive square splats from ``chase``; nearest wins (deterministic painter's order).

    Splat size covers the source pixel's footprint (``foot_m``) at its chase depth. The only depth
    test is in front of the near plane and inside the (unbounded) far plane.
    """
    h, w = int(chase.height), int(chase.width)
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(UNKNOWN_RGB, np.uint8)
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    out_hgt = np.zeros((h, w), np.float32)
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    n0 = p.shape[0]
    if n0 == 0:
        return SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    zc = c[:, 2]
    foot = np.asarray(foot_m, np.float64).reshape(-1)
    with np.errstate(invalid="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & np.isfinite(foot) & (zc > chase.near_m) & (zc <= chase.far_m)
    idx = np.nonzero(ok)[0]
    if idx.size == 0:
        return SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
    c = c[idx]
    zc = c[:, 2]
    u = np.floor(chase.cx + chase.fx * c[:, 0] / zc).astype(np.int64)
    v = np.floor(chase.cy - chase.fy * c[:, 1] / zc).astype(np.int64)
    inside = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx, u, v, zc = idx[inside], u[inside], v[inside], zc[inside]
    if idx.size == 0:
        return SplatRender(out_rgb, out_depth, out_obs, out_lab, 0, out_hgt)
    size = chase.fy * foot[idx] / zc
    rad = np.clip(np.floor(size * 0.5 + 0.25), 0, int(max_radius_px)).astype(np.int64)
    ys_l, xs_l, zs_l, src_l = [], [], [], []
    for r in np.unique(rad):
        sel = np.nonzero(rad == r)[0]
        offs = np.arange(-r, r + 1, dtype=np.int64)
        dy, dx = np.meshgrid(offs, offs, indexing="ij")
        dy = dy.reshape(-1)
        dx = dx.reshape(-1)
        ys_l.append((v[sel, None] + dy[None, :]).reshape(-1))
        xs_l.append((u[sel, None] + dx[None, :]).reshape(-1))
        zs_l.append(np.repeat(zc[sel], dy.size))
        src_l.append(np.repeat(sel, dy.size))
    ys = np.concatenate(ys_l)
    xs = np.concatenate(xs_l)
    zs = np.concatenate(zs_l)
    src = np.concatenate(src_l)
    keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    ys, xs, zs, src = ys[keep], xs[keep], zs[keep], src[keep]
    order = np.lexsort((src, -zs))  # farthest first, nearest written last
    ys, xs, zs, src = ys[order], xs[order], zs[order], src[order]
    ci = idx[src]
    out_rgb[ys, xs] = np.asarray(cols, np.uint8).reshape(-1, 3)[ci]
    out_depth[ys, xs] = zs.astype(np.float32)
    out_obs[ys, xs] = True
    if out_lab is not None:
        out_lab[ys, xs] = np.asarray(labels).reshape(-1)[ci].astype(np.int32)
    out_hgt[ys, xs] = p[ci, 2].astype(np.float32)
    return SplatRender(out_rgb, out_depth, out_obs, out_lab, int(idx.size), out_hgt)


def _finite_runs(track: np.ndarray) -> list[np.ndarray]:
    good = np.all(np.isfinite(track), axis=1)
    runs: list[np.ndarray] = []
    start = None
    for i, g in enumerate(good.tolist() + [False]):
        if g and start is None:
            start = i
        elif not g and start is not None:
            if i - start >= 2:
                runs.append(track[start:i])
            start = None
    return runs


def ribbon_samples(
    track: np.ndarray,
    width_m: float = RIBBON_WIDTH_M,
    step_m: float = RIBBON_STEP_M,
) -> np.ndarray:
    """Dense ground samples (P, 3) of a flat ribbon centred on ``track`` (ego frame, ground z).

    A non-finite track row breaks the ribbon; it never bridges the gap. Samples sit
    ``RIBBON_LIFT_M`` above the track so they do not z-fight the road splats.
    """
    t = np.asarray(track, np.float64).reshape(-1, 3)
    out: list[np.ndarray] = []
    across = np.arange(-width_m / 2.0, width_m / 2.0 + 1e-9, step_m)
    for run in _finite_runs(t):
        seg = np.linalg.norm(np.diff(run[:, :2], axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= 1e-9:
            continue
        ss = np.arange(0.0, s[-1] + 1e-9, step_m)
        cx = np.interp(ss, s, run[:, 0])
        cy = np.interp(ss, s, run[:, 1])
        cz = np.interp(ss, s, run[:, 2])
        if ss.size >= 2:
            tx = np.gradient(cx)
            ty = np.gradient(cy)
        else:
            tx = np.array([run[-1, 0] - run[0, 0]])
            ty = np.array([run[-1, 1] - run[0, 1]])
        nrm = np.hypot(tx, ty)
        nrm[nrm <= 1e-12] = 1.0
        nx, ny = -ty / nrm, tx / nrm
        px = cx[:, None] + nx[:, None] * across[None, :]
        py = cy[:, None] + ny[:, None] * across[None, :]
        pz = np.repeat(cz[:, None], across.size, axis=1) + RIBBON_LIFT_M
        out.append(np.stack([px.reshape(-1), py.reshape(-1), pz.reshape(-1)], axis=1))
    if not out:
        return np.empty((0, 3))
    return np.concatenate(out, axis=0)


def render_ribbon_layer(
    track: np.ndarray,
    chase: CameraPose,
    scene_depth: np.ndarray,
    scene_observed: np.ndarray,
    *,
    scene_height_m: np.ndarray | None = None,
    width_m: float = RIBBON_WIDTH_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ice-blue ribbon layer: (rgb uint8, alpha float32, depth float32), depth-tested vs the scene.

    A ribbon pixel is hidden where an observed scene splat is clearly nearer (a car, a wall). With
    ``scene_height_m`` (``SplatRender.height_m``) that splat must also stand at least
    ``RIBBON_OCCLUDER_MIN_HEIGHT_M`` above the ribbon there, so the road under the ribbon never hides it.
    """
    h, w = int(chase.height), int(chase.width)
    geo = ribbon_samples(track, width_m=width_m)
    rgb = np.zeros((h, w, 3), np.uint8)
    alpha = np.zeros((h, w), np.float32)
    depth = np.zeros((h, w), np.float32)
    if geo.shape[0] == 0:
        return rgb, alpha, depth
    cols = np.tile(np.asarray(ICE_FILL_RGB, np.uint8), (geo.shape[0], 1))
    r = render_splats(geo, cols, np.full(geo.shape[0], RIBBON_STEP_M * 1.5), chase)
    sd = np.asarray(scene_depth, np.float64)
    so = np.asarray(scene_observed, bool)
    occluded = so & (r.depth_m > sd * (1.0 + RIBBON_DEPTH_TOL_REL) + RIBBON_DEPTH_TOL_ABS_M)
    if scene_height_m is not None:
        sh = np.asarray(scene_height_m, np.float64)
        occluded &= sh > r.height_m + RIBBON_OCCLUDER_MIN_HEIGHT_M
    vis = r.observed & ~occluded
    if not vis.any():
        return rgb, alpha, depth
    pad = np.pad(vis, 1, constant_values=False)
    interior = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    edge = vis & ~interior
    rgb[vis] = np.asarray(ICE_FILL_RGB, np.uint8)
    rgb[edge] = np.asarray(ICE_EDGE_RGB, np.uint8)
    alpha[vis] = RIBBON_FILL_ALPHA
    alpha[edge] = RIBBON_EDGE_ALPHA
    depth[vis] = r.depth_m[vis]
    return rgb, alpha, depth


def composite_ribbon(img_rgb: np.ndarray, rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Alpha-blend a ribbon layer onto an RGB uint8 image in place; returns it."""
    a = np.asarray(alpha, np.float32)[..., None]
    img_rgb[:] = np.clip(np.round(img_rgb * (1.0 - a) + rgb * a), 0, 255).astype(np.uint8)
    return img_rgb
