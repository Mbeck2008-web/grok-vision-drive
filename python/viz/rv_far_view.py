"""Reality View far-chase visualizer (offline CPU): unbounded point splats + ice-blue ribbon.

Spec/AC: /workspace/shared-cache/gvd-rv-far-visualizer-spec.md. Target look: coloured camera-pixel
splats on a dark void, ego from behind and far above, flat ribbon on the road (ansr42 reference,
"just a lot farther away"). The chase poses live in ``reality_view_c.RV_CHASE_PRESETS``.

NO DISTANCE LIMIT (Michael, 2026-12-07): nothing here drops a point for being far. A source pixel
is skipped only when its depth is non-finite or <= 0 (the clip decoder maps the sensor's own
no-return sentinel to NaN), or when the caller's keep mask says so (sky, ego body). The chase far
plane is ``RV_FAR_UNBOUNDED_M``, beyond any recorded depth. Points thin out with distance only
because the source pixels get sparse. There is NO default point budget: every valid pixel of every camera
is kept on every frame (Skeptic, PR #323). A level-of-detail cut exists only as an explicit opt-in
(``merge_cameras(..., budget=N)``), is a uniform stride (``budget_indices``) and is never by distance.

Style: the default ("photo") draws the camera's own pixel colours. The ribbon is styled after the
ansr42 planner ribbon (solid glowing green band that fades with distance); GVD ice-blue stays
selectable (``style="ice"``). It is the recorded future path, not a planner output. Nothing here
fades or hides a *point* by distance: the ribbon fade only dims the ribbon's own alpha, with a floor.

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
# The 8 rig cameras, merged in this order (same set as rv_contract.RV_RIG_CAMERAS, pinned by a test).
RV_FAR_RIG: tuple[str, ...] = ("narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear")
RV_FAR_UNBOUNDED_M: float = RV_PRESET_FAR_M
RV_FAR_MAX_SPLAT_RADIUS_PX: int = 8
# Surface-following splat footprint is capped at this multiple of the pixel's lateral footprint
# (d / f): enough to close grazing-angle road gaps without turning foliage edges into big blocks.
RV_FAR_FOOT_MAX_STRETCH: float = 6.0
# rv-render-speed: opt-in per-stage timer of render_splats, None (default) = no timing. Set it to a callable taking a stage
# name, e.g. python.viz.rv_stage_timer.StageTimer(): called with "begin" at entry, then with each stage name at its end.
RENDER_STAGE_TIMER = None

# GVD ice-blue (stage.py ICE_HI is BGR (248, 238, 214) -> RGB (214, 238, 248)).
ICE_EDGE_RGB: tuple[int, int, int] = (214, 238, 248)
ICE_FILL_RGB: tuple[int, int, int] = (120, 196, 240)
RIBBON_FILL_ALPHA: float = 0.62
RIBBON_EDGE_ALPHA: float = 0.95
RIBBON_WIDTH_M: float = 1.8
# ansr42 planner ribbon, sampled from its panel (near RGB ~(102,171,91), far ~(73,115,46)).
GREEN_FILL_RGB: tuple[int, int, int] = (104, 172, 90)
GREEN_EDGE_RGB: tuple[int, int, int] = (150, 214, 130)
GREEN_GLOW_RGB: tuple[int, int, int] = (120, 200, 100)
RIBBON_GREEN: str = "green"
RIBBON_ICE: str = "ice"
DEFAULT_RIBBON_STYLE: str = RIBBON_GREEN
RIBBON_STYLES: dict[str, dict] = {
    RIBBON_ICE: {"fill": ICE_FILL_RGB, "edge": ICE_EDGE_RGB, "glow_rgb": ICE_EDGE_RGB, "fill_alpha": RIBBON_FILL_ALPHA,
                 "edge_alpha": RIBBON_EDGE_ALPHA, "width": RIBBON_WIDTH_M, "glow": 0.0, "fade": False},
    RIBBON_GREEN: {"fill": GREEN_FILL_RGB, "edge": GREEN_EDGE_RGB, "glow_rgb": GREEN_GLOW_RGB, "fill_alpha": 0.85,
                   "edge_alpha": 1.0, "width": 2.4, "glow": 0.55, "fade": True},
}
# Ribbon-only fade with chase depth (alpha 1 up to FADE_NEAR_M, FADE_FLOOR beyond FADE_FAR_M). Never to 0.
RIBBON_FADE_NEAR_M: float = 20.0
RIBBON_FADE_FAR_M: float = 120.0
RIBBON_FADE_FLOOR: float = 0.12
RIBBON_GLOW_RADIUS_FRAC: float = 1.0 / 60.0  # of image height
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


@dataclass(frozen=True)
class MergedCloud:
    """Points merged from the rig cameras (ego frame), with the source camera of each point."""

    pts: np.ndarray
    cols: np.ndarray
    foot: np.ndarray
    labels: np.ndarray
    cam_index: np.ndarray
    used_cams: tuple[str, ...]


def stale_transform(rot_i, pos_i, rot_j, pos_j, ref) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` with ``rigid(p, R, t)``: origin-frame points seen at tick j -> origin frame of tick i.

    ``rot_*`` rows are the ego axes (right, forward, up) in world, ``pos_*`` the recorded ref-node
    positions, ``ref`` the ref node in the origin frame. Same as world = (p-ref)@rot_j+pos_j, then
    back through tick i.
    """
    ri = np.asarray(rot_i, np.float64)
    rj = np.asarray(rot_j, np.float64)
    ref = np.asarray(ref, np.float64)
    m = rj @ ri.T
    t = ref - ref @ m + (np.asarray(pos_j, np.float64) - np.asarray(pos_i, np.float64)) @ ri.T
    return m.T, t


def merge_cameras(items, budget: int | None = None, *, support_ref: bool = False,
                  moving_masks=None, support_maps=None, dynamic_ids=None,
                  moving_dilate_px: int = 2, min_support: float = 0.0,
                  filter_edges: bool = False, planar_stretch: bool = False,
                  planar_curv_max: float = 0.35) -> MergedCloud:
    """Merge (cam_id, SourceFrame, (R, t) | None) from the rig into one cloud.

    Every valid pixel of every camera is kept; ego-body points are cut; ``(R, t)`` moves a stale
    camera into the current ego frame. ``budget`` is None by default: nothing is thinned. Only an explicit
    ``budget`` (an opt-in level-of-detail cut) thins the cloud when the total exceeds it, by a uniform stride over
    the points (``budget_indices``), never by distance.

    ``support_ref`` (default False = unchanged): opt-in SPECTRA-format-reference filter. Pixels on moving
    objects plus ``moving_dilate_px`` (``moving_masks[cam]``, else ``frame.labels`` ids in ``dynamic_ids``)
    and pixels with support confidence < ``min_support`` are not turned into points.
    """
    order = {c: k for k, c in enumerate(RV_FAR_RIG)}
    for cid, _, _ in items:
        if cid not in order:
            raise ValueError(f"camera {cid!r} is not in the rig {RV_FAR_RIG}")
    pts_l, col_l, foot_l, lab_l, idx_l, used = [], [], [], [], [], []
    for cid, frame, tf in sorted(items, key=lambda it: order[it[0]]):
        if support_ref:
            ref = dict(support_ref=True, moving_mask=None if moving_masks is None else moving_masks.get(cid),
                       support_map=None if support_maps is None else support_maps.get(cid),
                       dynamic_ids=dynamic_ids, moving_dilate_px=moving_dilate_px, min_support=min_support)
            p, c, f = unproject_unbounded(frame, filter_edges=filter_edges, planar_stretch=planar_stretch,
                                          planar_curv_max=planar_curv_max, **ref)
            lab = (unproject_labels(frame, filter_edges=filter_edges, **ref)
                   if frame.labels is not None else np.full(p.shape[0], -1, np.int32))
        else:
            p, c, f = unproject_unbounded(frame, filter_edges=filter_edges, planar_stretch=planar_stretch,
                                          planar_curv_max=planar_curv_max)
            lab = (unproject_labels(frame, filter_edges=filter_edges)
                   if frame.labels is not None else np.full(p.shape[0], -1, np.int32))
        body = outside_ego_body(p)
        p, c, f, lab = p[body], c[body], f[body], lab[body]
        if tf is not None:
            p = rigid(p, tf[0], tf[1])
        if p.shape[0] == 0:
            continue
        pts_l.append(p)
        col_l.append(c)
        foot_l.append(f)
        lab_l.append(lab)
        idx_l.append(np.full(p.shape[0], order[cid], np.int8))
        used.append(cid)
    if not pts_l:
        return MergedCloud(np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty((0,)), np.empty((0,), np.int32),
                           np.empty((0,), np.int8), ())
    pts = np.concatenate(pts_l)
    keep = np.arange(pts.shape[0]) if budget is None else budget_indices(pts.shape[0], int(budget))
    return MergedCloud(
        pts[keep], np.concatenate(col_l)[keep], np.concatenate(foot_l)[keep],
        np.concatenate(lab_l)[keep], np.concatenate(idx_l)[keep], tuple(used),
    )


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


def support_ref_drop(view: SourceFrame, moving_mask=None, support_map=None, dynamic_ids=None,
                     moving_dilate_px: int = 2, min_support: float = 0.0) -> np.ndarray:
    """Opt-in SPECTRA-format-reference drop mask (True = pixel removed): moving objects + margin, low support.

    Depth is Reality View metres (NaN = no return), so NaN is invalid, never static.
    """
    # Inlined (same rules as python/data/rv_support_mask.static_keep_mask): this module's import
    # allowlist (test_rv_far_view default-off contract) admits no other python module.
    d = np.asarray(view.depth_m, np.float64)
    h, w = d.shape
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    sem = view.labels
    mv = np.zeros((h, w), bool)
    sup = None
    if support_map is not None:  # validated whenever given, whatever min_support
        sup = np.asarray(support_map)
        if sup.shape != (h, w):
            raise ValueError("support_map shape mismatch")
        if sup.dtype.kind not in "uib":
            raise ValueError("support_map must be an integer SPECTRA-style map")
    if moving_mask is not None:
        m = np.asarray(moving_mask)
        if m.shape != (h, w):
            raise ValueError("moving_mask shape mismatch")
        if m.dtype.kind not in "uib":
            raise ValueError("moving_mask must be bool or integer")
        mv |= m if m.dtype == bool else ((m == 255) if m.size and int(m.max()) > 1 else m.astype(bool))
    elif dynamic_ids is not None and sem is not None:
        mv |= np.isin(np.asarray(sem), list(dynamic_ids))
    r = int(moving_dilate_px)
    if r < 0:
        raise ValueError("moving_dilate_px must be >= 0")
    if r > 0 and mv.any():
        pad = np.pad(mv, ((r, r), (0, 0)))
        rows = np.zeros_like(mv)
        for k in range(2 * r + 1):
            rows |= pad[k:k + h]
        pad = np.pad(rows, ((0, 0), (r, r)))
        grown = np.zeros_like(mv)
        for k in range(2 * r + 1):
            grown |= pad[:, k:k + w]
        mv = grown
    drop = mv.copy()
    if sup is not None:
        drop |= sup == 255  # SPECTRA support 255 = no depth: dropped even when min_support == 0
    if float(min_support) > 0.0:
        if sup is None:
            conf = np.where(valid, 1.0, 0.0)  # sensor depth: every valid pixel observed, interior confidence 1
            b = 4
            ramp = np.ones((h, w))
            if b > 0 and h and w:
                rr = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
                cc = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
                ramp = np.clip(np.minimum(rr, cc) / float(b), 0.0, 1.0)
            conf = np.where(valid, 0.75 + 0.25 * ramp, 0.0)
        else:
            s = sup
            observed = valid & (s == 0)
            filled = valid & ~observed & (s != 255)
            sv = s.astype(np.float64)
            fd = np.where((sv >= 1) & (sv <= 254), sv, 254.0)
            b = 4
            rr = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
            cc = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
            ramp = np.clip(np.minimum(rr, cc) / float(b), 0.0, 1.0) if b > 0 else np.ones((h, w))
            conf = np.where(observed, 0.75 + 0.25 * ramp, 0.0)
            conf = np.where(filled, np.clip(0.5 * np.exp(-np.maximum(fd - 1.0, 0.0) / 16.0),
                                            np.finfo(np.float32).tiny, 0.5), conf)
        drop |= ~(conf.astype(np.float32) >= float(min_support))
    return drop



# Default ego-vehicle body exclusion box in ego/origin frame ((x_min, y_min, z_min), (x_max, y_max, z_max)).
# z_min = 0.12 m keeps the road surface (z ~ 0) intact while excluding the ego's own hood, fenders, and body.
EGO_BODY_BOUNDS_M: tuple[tuple[float, float, float], tuple[float, float, float]] = (
    (-1.15, -2.65, 0.12),
    (1.15, 2.65, 2.00),
)


def ego_body_mask(
    cam: CameraPose,
    depth_m: np.ndarray,
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = EGO_BODY_BOUNDS_M,
) -> np.ndarray:
    """Boolean (H, W) mask of source-camera pixels whose 3D ego-frame point lies inside the ego body."""
    d = np.asarray(depth_m, np.float64)
    h, w = d.shape
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(d) & (d > 0.0)
    if not ok.any():
        return np.zeros((h, w), bool)
    yy, xx = np.mgrid[0:h, 0:w]
    xg = (xx + 0.5 - cam.cx) / cam.fx * np.where(ok, d, 0.0)
    yg = -(yy + 0.5 - cam.cy) / cam.fy * np.where(ok, d, 0.0)
    dd = np.where(ok, d, 0.0)
    rot = np.asarray(cam.rotation_matrix(), np.float64)
    pos = np.asarray(cam.pos, np.float64)
    ex = pos[0] + xg * rot[0, 0] + yg * rot[1, 0] + dd * rot[2, 0]
    ey = pos[1] + xg * rot[0, 1] + yg * rot[1, 1] + dd * rot[2, 1]
    ez = pos[2] + xg * rot[0, 2] + yg * rot[1, 2] + dd * rot[2, 2]
    lo, hi = bounds
    return (
        ok
        & (ex >= lo[0]) & (ex <= hi[0])
        & (ey >= lo[1]) & (ey <= hi[1])
        & (ez >= lo[2]) & (ez <= hi[2])
    )

def filter_depth_edges(
    depth_m: np.ndarray,
    valid: np.ndarray,
    *,
    jump_abs_m: float = 0.55,
    jump_rel: float = 0.08,
    agree_abs_m: float = 0.35,
    agree_rel: float = 0.05,
    min_agree: int = 2,
) -> np.ndarray:
    """Drop isolated flying pixels on steep depth discontinuities (< min_agree depth-consistent 8-neighbors)."""
    v = np.asarray(valid, bool)
    d = np.where(v, np.asarray(depth_m, np.float64), np.nan)
    h, w = d.shape
    if not v.any() or h < 2 or w < 2:
        return v.copy()
    d_safe = np.where(v, d, 0.0)
    agree_tol = np.maximum(float(agree_abs_m), float(agree_rel) * d_safe)
    jump_tol = np.maximum(float(jump_abs_m), float(jump_rel) * d_safe)
    agree = np.zeros((h, w), np.int32)
    has_jump = np.zeros((h, w), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            y0, y1 = max(0, -dy), min(h, h - dy)
            x0, x1 = max(0, -dx), min(w, w - dx)
            sub_v = v[y0:y1, x0:x1] & v[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
            diff = np.abs(d_safe[y0:y1, x0:x1] - d_safe[y0 + dy:y1 + dy, x0 + dx:x1 + dx])
            agree[y0:y1, x0:x1] += (sub_v & (diff <= agree_tol[y0:y1, x0:x1])).astype(np.int32)
            has_jump[y0:y1, x0:x1] |= sub_v & (diff > jump_tol[y0:y1, x0:x1])
    return v & ~(has_jump & (agree < int(min_agree)))


def unproject_unbounded(view: SourceFrame, *, support_ref: bool = False, moving_mask=None, support_map=None,
                        dynamic_ids=None, moving_dilate_px: int = 2,
                        min_support: float = 0.0, filter_edges: bool = False,
                        planar_stretch: bool = False,
                        planar_curv_max: float = 0.35) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if support_ref:
        valid &= ~support_ref_drop(view, moving_mask, support_map, dynamic_ids, moving_dilate_px, min_support)
    if filter_edges:
        valid = filter_depth_edges(d, valid)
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
        vec = np.diff(grid_pts, axis=axis)
        diff = np.linalg.norm(vec, axis=-1)
        if axis == 0:
            fwd[:-1] = diff
            bwd[1:] = diff
        else:
            fwd[:, :-1] = diff
            bwd[:, 1:] = diff
        if planar_stretch:
            smooth = np.zeros(dg.shape, bool)
            if axis == 0 and dg.shape[0] >= 3:
                dot = np.sum(vec[1:] * vec[:-1], axis=-1)
                denom = diff[1:] * diff[:-1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    ang_curv = 1.0 - dot / denom
                    smooth[1:-1] = np.isfinite(ang_curv) & (denom > 1e-12) & (ang_curv < float(planar_curv_max))
            elif axis == 1 and dg.shape[1] >= 3:
                dot = np.sum(vec[:, 1:] * vec[:, :-1], axis=-1)
                denom = diff[:, 1:] * diff[:, :-1]
                with np.errstate(invalid="ignore", divide="ignore"):
                    ang_curv = 1.0 - dot / denom
                    smooth[:, 1:-1] = np.isfinite(ang_curv) & (denom > 1e-12) & (ang_curv < float(planar_curv_max))
            with np.errstate(invalid="ignore"):
                step = np.fmin(fwd, bwd)
                foot = np.where(smooth & np.isfinite(step), np.fmax(foot, step), foot)
        else:
            # The nearer neighbour is the same surface; the far side of an edge is not.
            with np.errstate(invalid="ignore"):
                step = np.fmin(fwd, bwd)
                foot = np.where(np.isfinite(step), np.fmax(foot, step), foot)
    foot = np.fmin(foot, lateral * RV_FAR_FOOT_MAX_STRETCH)
    gys, gxs = ys // s, xs // s
    return grid_pts[gys, gxs], rgb[ys, xs].astype(np.uint8), foot[gys, gxs]


def unproject_labels(view: SourceFrame, *, support_ref: bool = False, moving_mask=None, support_map=None,
                     dynamic_ids=None, moving_dilate_px: int = 2, min_support: float = 0.0,
                     filter_edges: bool = False) -> np.ndarray:
    """Labels for the same pixels ``unproject_unbounded`` keeps (same order)."""
    if view.labels is None:
        raise ValueError("view has no labels")
    d = np.asarray(view.depth_m, np.float64)
    h, w = d.shape
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    if view.keep_mask is not None:
        valid &= np.asarray(view.keep_mask, bool)
    if support_ref:
        valid &= ~support_ref_drop(view, moving_mask, support_map, dynamic_ids, moving_dilate_px, min_support)
    if filter_edges:
        valid = filter_depth_edges(d, valid)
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
    anti_shingle: bool = False,
    shingle_bias: float = 1.5,
) -> SplatRender:
    """Depth-adaptive square splats from ``chase``; nearest wins (deterministic painter's order).

    Splat size covers the source pixel's footprint (``foot_m``) at its chase depth. The only depth
    test is in front of the near plane and inside the (unbounded) far plane.
    """
    tm = RENDER_STAGE_TIMER
    if tm is not None:
        tm("begin")
    h, w = int(chase.height), int(chase.width)
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(UNKNOWN_RGB, np.uint8)
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    out_hgt = np.zeros((h, w), np.float32)
    if tm is not None:
        tm("alloc")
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
    if tm is not None:
        tm("project")
    # rv-render-speed: same result as writing every splat entry in painter's order (farthest first, equal depth -> higher
    # on-screen index last; the last write to a pixel wins), without the entry-sized arrays, bounds test and lexsort.
    # The winner of a pixel is the covering point of highest painter rank, so rank the POINTS once and, per splat offset,
    # scatter max(rank) into a canvas padded by the largest radius (centres are on screen: no bounds test). Points go in
    # ascending rank, so a pixel hit twice within one offset (same centre) keeps the higher rank as the last write.
    po = np.lexsort((np.arange(zc.size), -zc))  # on-screen point indices in painter order; rank of po[i] is i
    rp = rad[po]
    pad = int(rp.max())
    wp = w + 2 * pad
    cflat = (v[po] + pad) * wp + (u[po] + pad)
    win = np.full((h + 2 * pad) * wp, -1, np.int64)
    if tm is not None:
        tm("rank")
    if anti_shingle:
        zp = zc[po].astype(np.float64)
        fp = foot[idx][po].astype(np.float64)
        win_z = np.full((h + 2 * pad) * wp, np.inf, np.float64)
        # Ring 0: exact projected centers win by nearest zc (no bias).
        arange0 = np.arange(rp.size, dtype=np.int64)
        win[cflat] = arange0
        win_z[cflat] = zp
        # Rings m >= 1: off-center gap-fill fringes carry a surface-thickness depth bias so coarse
        # wide-camera splats never shingle over finer narrow/main centers on the same surface.
        bias_k = float(shingle_bias)
        for m in range(1, pad + 1):
            sel = np.nonzero(rp >= m)[0]
            if sel.size == 0:
                continue
            z_eff = zp[sel] + (bias_k * m / rp[sel].astype(np.float64)) * np.maximum(fp[sel], 0.12 * zp[sel])
            # Sort descending by z_eff (ascending tie-break on sel) so last write wins deterministically
            ord_m = np.lexsort((sel, -z_eff))
            sel = sel[ord_m]
            z_eff = z_eff[ord_m]
            cf = cflat[sel]
            ring = [(dy, dx) for dy in range(-m, m + 1) for dx in range(-m, m + 1) if max(abs(dy), abs(dx)) == m]
            for dy, dx in ring:
                f = cf + (dy * wp + dx)
                better = z_eff <= win_z[f]
                if better.any():
                    fb = f[better]
                    win_z[fb] = z_eff[better]
                    win[fb] = sel[better]
    else:
        for m in range(pad + 1):  # ring m = offsets with max(|dy|, |dx|) == m, drawn by every point of radius >= m
            sel = np.nonzero(rp >= m)[0] if m else np.arange(rp.size)
            cf = cflat[sel]
            ring = [(dy, dx) for dy in range(-m, m + 1) for dx in range(-m, m + 1) if max(abs(dy), abs(dx)) == m]
            for dy, dx in ring:
                f = cf + (dy * wp + dx)
                win[f] = np.maximum(win[f], sel)
    if tm is not None:
        tm("splat")
    win = win.reshape(h + 2 * pad, wp)[pad:pad + h, pad:pad + w]
    py, px = np.nonzero(win >= 0)
    k = po[win[py, px]]  # winning point per covered pixel (index into the on-screen set)
    ci = idx[k]
    if tm is not None:
        tm("resolve")
    out_rgb[py, px] = np.asarray(cols, np.uint8).reshape(-1, 3)[ci]
    out_depth[py, px] = zc[k].astype(np.float32)
    out_obs[py, px] = True
    if out_lab is not None:
        out_lab[py, px] = np.asarray(labels).reshape(-1)[ci].astype(np.int32)
    out_hgt[py, px] = p[ci, 2].astype(np.float32)
    if tm is not None:
        tm("write")
    return SplatRender(out_rgb, out_depth, out_obs, out_lab, int(idx.size), out_hgt)


def prune_isolated_splats(render: SplatRender, max_island_px: int = 24) -> SplatRender:
    """Clear tiny isolated observed islands (<= max_island_px) surrounded by unobserved void.

    Pure NumPy + stdlib: uses an all-observed (2r+1)x(2r+1) core fast-path so only sparse
    non-core boundary/island pixels are BFS-counted (exact 8-connectivity, < 1 ms).
    """
    cap = int(max_island_px)
    obs = np.asarray(render.observed, bool)
    if cap < 1 or not obs.any():
        return render
    h, w = obs.shape
    # Any pixel inside an all-True (2r+1)x(2r+1) block with (2r+1)^2 > cap is guaranteed in a large component.
    r = 1
    while (2 * r + 1) * (2 * r + 1) <= cap:
        r += 1
    k = 2 * r + 1
    core = np.zeros((h, w), bool)
    if h >= k and w >= k:
        ii = np.pad(obs.astype(np.int32), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        box = ii[k:, k:] - ii[:-k, k:] - ii[k:, :-k] + ii[:-k, :-k]
        core[r:h - r, r:w - r] = (box == k * k)
    cand = obs & ~core
    if not cand.any():
        return render
    visited = np.zeros((h, w), bool)
    drop = np.zeros((h, w), bool)
    ys, xs = np.nonzero(cand)
    obs_list = obs
    core_list = core
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        stack = [(sy, sx)]
        visited[sy, sx] = True
        comp = []
        touches_core = False
        while stack:
            cy, cx = stack.pop()
            comp.append((cy, cx))
            y0, y1 = (cy - 1 if cy > 0 else 0), (cy + 2 if cy + 1 < h else h)
            x0, x1 = (cx - 1 if cx > 0 else 0), (cx + 2 if cx + 1 < w else w)
            for ny in range(y0, y1):
                for nx in range(x0, x1):
                    if not obs_list[ny, nx]:
                        continue
                    if core_list[ny, nx]:
                        touches_core = True
                        continue
                    if not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if not touches_core and len(comp) <= cap:
            for cy, cx in comp:
                drop[cy, cx] = True
    if not drop.any():
        return render
    rgb = render.rgb.copy()
    rgb[drop] = np.asarray(UNKNOWN_RGB, np.uint8)
    depth = render.depth_m.copy()
    depth[drop] = 0.0
    nobs = obs & ~drop
    hgt = render.height_m.copy()
    hgt[drop] = 0.0
    lab = render.label.copy() if render.label is not None else None
    if lab is not None:
        lab[drop] = -1
    return SplatRender(rgb, depth, nobs, lab, render.point_count, hgt)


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


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Separable box blur of radius ``r`` (zero outside), float32 in, float32 out."""
    if r < 1:
        return a.astype(np.float32)
    out = a.astype(np.float64)
    k = 2 * r + 1
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r + 1, r)
        cs = np.cumsum(np.pad(out, pad), axis=axis)
        n = out.shape[axis]
        hi = np.take(cs, np.arange(k, k + n), axis=axis)
        lo = np.take(cs, np.arange(0, n), axis=axis)
        out = (hi - lo) / k
    return out.astype(np.float32)


def render_ribbon_layer(
    track: np.ndarray,
    chase: CameraPose,
    scene_depth: np.ndarray,
    scene_observed: np.ndarray,
    *,
    scene_height_m: np.ndarray | None = None,
    width_m: float | None = None,
    style: str = DEFAULT_RIBBON_STYLE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ribbon layer: (rgb uint8, alpha float32, core depth float32), depth-tested vs the scene.

    ``style`` ``green`` (default) is the ansr42 planner-ribbon look: a solid band with a glow, its
    alpha fading with chase depth (floor ``RIBBON_FADE_FLOOR``, never hidden). ``ice`` is the GVD
    ice-blue band (no glow, no fade). A ribbon pixel is hidden where an observed scene splat is
    clearly nearer (a car, a wall); with ``scene_height_m`` (``SplatRender.height_m``) that splat
    must also stand at least ``RIBBON_OCCLUDER_MIN_HEIGHT_M`` above the ribbon there, so the road
    under the ribbon never hides it. The returned depth is non-zero only on the ribbon core, so
    ``depth > 0`` is the core mask and alpha outside it is glow.
    """
    if style not in RIBBON_STYLES:
        raise ValueError(f"unknown ribbon style {style!r}; expected one of {sorted(RIBBON_STYLES)}")
    st = RIBBON_STYLES[style]
    h, w = int(chase.height), int(chase.width)
    geo = ribbon_samples(track, width_m=float(st["width"] if width_m is None else width_m))
    rgb = np.zeros((h, w, 3), np.uint8)
    alpha = np.zeros((h, w), np.float32)
    depth = np.zeros((h, w), np.float32)
    if geo.shape[0] == 0:
        return rgb, alpha, depth
    cols = np.tile(np.asarray(st["fill"], np.uint8), (geo.shape[0], 1))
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
    fade = np.ones((h, w), np.float32)
    if st["fade"]:
        span = RIBBON_FADE_FAR_M - RIBBON_FADE_NEAR_M
        fade = np.clip(1.0 - (r.depth_m - RIBBON_FADE_NEAR_M) / span, RIBBON_FADE_FLOOR, 1.0).astype(np.float32)
    rgb[vis] = np.asarray(st["fill"], np.uint8)
    rgb[edge] = np.asarray(st["edge"], np.uint8)
    alpha[vis] = np.float32(st["fill_alpha"])
    alpha[edge] = np.float32(st["edge_alpha"])
    alpha[vis] *= fade[vis]
    depth[vis] = r.depth_m[vis]
    glow = float(st["glow"])
    if glow > 0.0:
        radius = max(2, int(round(h * RIBBON_GLOW_RADIUS_FRAC)))
        halo = _box_blur(_box_blur(np.where(vis, fade, 0.0).astype(np.float32), radius), radius)
        g_alpha = (glow * np.clip(halo * 2.0, 0.0, 1.0)).astype(np.float32)
        outside = ~vis & (g_alpha > 0.01)
        rgb[outside] = np.asarray(st["glow_rgb"], np.uint8)
        alpha[outside] = g_alpha[outside]
    return rgb, alpha, depth


def composite_ribbon(img_rgb: np.ndarray, rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Alpha-blend a ribbon layer onto an RGB uint8 image in place; returns it."""
    a = np.asarray(alpha, np.float32)[..., None]
    img_rgb[:] = np.clip(np.round(img_rgb * (1.0 - a) + rgb * a), 0, 255).astype(np.uint8)
    return img_rgb


# ---------------------------------------------------------------------------------------------
# Sky, world-anchored memory and the plain shadow fallback (Michael 2026-12-07 10:12-10:15 PM)
#
# Layer order in the driver: fresh splats (+ real-pixel re-texture, <= 9 px hole fill) > memory of
# earlier frames > sky > plain shadow. Every layer fills only pixels that nothing above it observed,
# so a fresh observation always wins and nothing is ever painted over geometry. Pixels that no frame
# ever saw, and that are not sky or near the ego, stay unfilled: nothing is invented.
# ---------------------------------------------------------------------------------------------
SKY_AZ_BINS: int = 72
SKY_EL_BINS: int = 40
SKY_EL_MIN_DEG: float = -30.0
SKY_EL_MAX_DEG: float = 90.0
SKY_MIN_SAMPLES: int = 50
SKY_FALLBACK_HORIZON_RGB: tuple[int, int, int] = (196, 218, 238)
SKY_FALLBACK_ZENITH_RGB: tuple[int, int, int] = (88, 138, 208)

MEMORY_VOXEL_M: float = 0.1
MEMORY_MAX_AGE_S: float = 10.0
MEMORY_MAX_VOXELS: int = 12_000_000
MEMORY_VEHICLE_MARGIN_M: float = 1.5
MEMORY_DILATE_PX: int = 8
MEMORY_FOOT_VOXEL_FACTOR: float = 2.0  # a stored memory point covers at least 2 voxel pitches (worst case: points in
# neighbouring voxels sit at opposite voxel corners, almost 2 pitches apart; diagonal sqrt(2) x that in 3D is
# foreshortened on the ground), so voxel-pitch gaps are not painted as the "never seen" shadow
_VOX_BITS = 21
_VOX_OFFSET = 1 << (_VOX_BITS - 1)

SHADOW_RADIUS_M: float = 25.0
SHADOW_DARKEN: float = 0.55
SHADOW_MIN_ALPHA: float = 0.04


def chase_ray_dirs(chase: CameraPose) -> np.ndarray:
    """Unit ray direction (ego frame) through every pixel centre of ``chase``: (H, W, 3)."""
    h, w = int(chase.height), int(chase.width)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    xc = (xs + 0.5 - chase.cx) / chase.fx
    yc = -(ys + 0.5 - chase.cy) / chase.fy
    rot = np.asarray(chase.rotation_matrix(), np.float64)  # rows: right, up, forward (ego frame)
    d = xc[..., None] * rot[0] + yc[..., None] * rot[1] + rot[2]
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


class SkyModel:
    """Sky colour as a function of ray direction, built from the cameras' own sky pixels.

    Samples are the real colours of source pixels whose ray found no surface (sky class or the
    sensor's no-return sentinel), binned by azimuth / elevation in the ego frame. Empty bins take
    their elevation row's mean, then neighbouring rows. With no sky sample at all the model is a
    smooth horizon-to-zenith gradient (``source == "fallback_gradient"``), never flat black.
    """

    def __init__(self, grid: np.ndarray, source: str):
        self.grid = grid  # (EL, AZ, 3) float32
        self.source = source

    @staticmethod
    def _bins(dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(dirs, np.float64).reshape(-1, 3)
        n = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        el = np.degrees(np.arcsin(np.clip(d[:, 2] / n, -1.0, 1.0)))
        az = np.degrees(np.arctan2(d[:, 0], d[:, 1]))
        fe = (el - SKY_EL_MIN_DEG) / ((SKY_EL_MAX_DEG - SKY_EL_MIN_DEG) / SKY_EL_BINS)
        fa = (az + 180.0) / (360.0 / SKY_AZ_BINS)
        return fe, fa

    @classmethod
    def from_samples(cls, dirs: np.ndarray, rgb: np.ndarray) -> "SkyModel":
        d = np.asarray(dirs, np.float64).reshape(-1, 3)
        c = np.asarray(rgb, np.float64).reshape(-1, 3)
        ok = np.all(np.isfinite(d), axis=1) & (np.linalg.norm(d, axis=1) > 0) if d.size else np.zeros(0, bool)
        if int(ok.sum()) < SKY_MIN_SAMPLES:
            return cls._fallback()
        fe, fa = cls._bins(d[ok])
        ei = np.clip(np.floor(fe).astype(np.int64), 0, SKY_EL_BINS - 1)
        ai = np.clip(np.floor(fa).astype(np.int64), 0, SKY_AZ_BINS - 1)
        flat = ei * SKY_AZ_BINS + ai
        n = SKY_EL_BINS * SKY_AZ_BINS
        cnt = np.bincount(flat, minlength=n).astype(np.float64)
        sums = np.stack([np.bincount(flat, weights=c[ok][:, k], minlength=n) for k in range(3)], axis=1)
        cnt = cnt.reshape(SKY_EL_BINS, SKY_AZ_BINS)
        sums = sums.reshape(SKY_EL_BINS, SKY_AZ_BINS, 3)
        grid = np.full((SKY_EL_BINS, SKY_AZ_BINS, 3), np.nan)
        has = cnt > 0
        grid[has] = sums[has] / cnt[has][:, None]
        row_n = cnt.sum(axis=1)
        rows = np.nonzero(row_n > 0)[0]
        for r in rows:  # empty azimuth bins take the row mean
            miss = ~has[r]
            if miss.any():
                grid[r, miss] = sums[r].sum(axis=0) / row_n[r]
        for r in range(SKY_EL_BINS):  # rows without any sample: interpolate across elevation
            if row_n[r] == 0:
                for a in range(SKY_AZ_BINS):
                    for k in range(3):
                        grid[r, a, k] = np.interp(r, rows, grid[rows, a, k])
        for _ in range(2):  # circular azimuth smoothing
            grid = (np.roll(grid, 1, axis=1) + 2.0 * grid + np.roll(grid, -1, axis=1)) / 4.0
        return cls(grid.astype(np.float32), "camera")

    @classmethod
    def _fallback(cls) -> "SkyModel":
        el = SKY_EL_MIN_DEG + (np.arange(SKY_EL_BINS) + 0.5) * ((SKY_EL_MAX_DEG - SKY_EL_MIN_DEG) / SKY_EL_BINS)
        s = np.clip(el / 90.0, 0.0, 1.0)[:, None]
        hz = np.asarray(SKY_FALLBACK_HORIZON_RGB, np.float64)[None, :]
        zn = np.asarray(SKY_FALLBACK_ZENITH_RGB, np.float64)[None, :]
        col = hz * (1.0 - s) + zn * s
        return cls(np.repeat(col[:, None, :], SKY_AZ_BINS, axis=1).astype(np.float32), "fallback_gradient")

    def colors(self, dirs: np.ndarray) -> np.ndarray:
        """Bilinear lookup for ray directions (N, 3) -> uint8 (N, 3)."""
        fe, fa = self._bins(dirs)
        fe = np.clip(fe - 0.5, 0.0, SKY_EL_BINS - 1.0)
        fa = fa - 0.5
        e0 = np.floor(fe).astype(np.int64)
        e1 = np.minimum(e0 + 1, SKY_EL_BINS - 1)
        we = (fe - e0)[:, None]
        a0 = np.floor(fa).astype(np.int64)
        wa = (fa - a0)[:, None]
        a0 %= SKY_AZ_BINS
        a1 = (a0 + 1) % SKY_AZ_BINS
        g = self.grid
        top = g[e0, a0] * (1.0 - wa) + g[e0, a1] * wa
        bot = g[e1, a0] * (1.0 - wa) + g[e1, a1] * wa
        return np.clip(np.rint(top * (1.0 - we) + bot * we), 0, 255).astype(np.uint8)


def sky_fill(img_rgb: np.ndarray, observed: np.ndarray, chase: CameraPose, model: SkyModel):
    """Fill unobserved pixels that look at the sky: ``(image, mask)``; observed pixels are never touched.

    A pixel is sky when nothing observes it and its ray is at or above the ego-frame horizon, or no
    observed pixel lies above it in its image column (the open top of the picture).
    """
    obs = np.asarray(observed, bool)
    out = np.array(img_rgb, copy=True)
    dirs = chase_ray_dirs(chase)
    open_top = np.cumsum(obs, axis=0) == 0
    mask = ~obs & ((dirs[..., 2] >= 0.0) | open_top)
    if mask.any():
        out[mask] = model.colors(dirs[mask])
    return out, mask


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    m = np.asarray(mask, bool)
    if r <= 0:
        return m.copy()
    h, w = m.shape
    pad = np.pad(m, ((r, r), (0, 0)))
    rows = np.zeros_like(m)
    for k in range(2 * r + 1):
        rows |= pad[k:k + h]
    pad = np.pad(rows, ((0, 0), (r, r)))
    out = np.zeros_like(m)
    for k in range(2 * r + 1):
        out |= pad[:, k:k + w]
    return out


class WorldMemory:
    """Rolling world-anchored voxel memory of what earlier frames saw (one coloured point per voxel).

    Points are stored in WORLD coordinates (the caller maps ego/origin frame -> world with the recorded
    pose and back), so they stay put while the car moves. The newest observation of a voxel wins;
    entries older than ``max_age_s`` are dropped; ``max_voxels`` bounds RAM (oldest dropped first).
    Vehicles are moving or movable: points the caller labels as vehicle, and every point within
    ``veh_margin_m`` of one, are never stored, so a moved car leaves no ghost.
    """

    def __init__(self, voxel_m: float = MEMORY_VOXEL_M, max_age_s: float = MEMORY_MAX_AGE_S,
                 max_voxels: int = MEMORY_MAX_VOXELS, veh_margin_m: float = MEMORY_VEHICLE_MARGIN_M):
        if not (voxel_m > 0 and max_age_s > 0 and max_voxels > 0 and veh_margin_m > 0):
            raise ValueError("memory parameters must be positive")
        self.voxel_m, self.max_age_s, self.max_voxels, self.veh_margin_m = (
            float(voxel_m), float(max_age_s), int(max_voxels), float(veh_margin_m))
        self._keys = np.empty(0, np.int64)
        self._pos = np.empty((0, 3), np.float32)
        self._rgb = np.empty((0, 3), np.uint8)
        self._foot = np.empty(0, np.float32)
        self._t = np.empty(0, np.float64)

    def __len__(self) -> int:
        return int(self._keys.shape[0])

    @staticmethod
    def _cells(p: np.ndarray, size: float) -> tuple[np.ndarray, np.ndarray]:
        q = np.floor(p / size).astype(np.int64) + _VOX_OFFSET
        ok = np.all((q >= 0) & (q < (1 << _VOX_BITS)), axis=1)
        return q, ok

    @staticmethod
    def _pack(q: np.ndarray) -> np.ndarray:
        return (q[:, 0] << (2 * _VOX_BITS)) | (q[:, 1] << _VOX_BITS) | q[:, 2]

    def add(self, world_pts, rgb, foot, t_s: float, vehicle=None) -> int:
        """Store points seen at time ``t_s``; returns how many were kept (before voxel de-duplication)."""
        p = np.asarray(world_pts, np.float64).reshape(-1, 3)
        c = np.asarray(rgb, np.uint8).reshape(-1, 3)
        f = np.asarray(foot, np.float64).reshape(-1)
        if not (p.shape[0] == c.shape[0] == f.shape[0]):
            raise ValueError("points / colours / footprints disagree")
        veh = np.zeros(p.shape[0], bool) if vehicle is None else np.asarray(vehicle, bool).reshape(-1)
        good = np.all(np.isfinite(p), axis=1)
        pp = np.where(good[:, None], p, 0.0)
        q, ok = self._cells(pp, self.voxel_m)
        good &= ok
        if veh.any():
            vq, vok = self._cells(pp[veh & good], self.veh_margin_m)
            vq = vq[vok.astype(bool)] if vq.size else vq
            if vq.shape[0]:
                vq = np.unique(vq, axis=0)
                shifts = np.array([[a, b, d] for a in (-1, 0, 1) for b in (-1, 0, 1) for d in (-1, 0, 1)], np.int64)
                near = np.unique((vq[:, None, :] + shifts[None, :, :]).reshape(-1, 3), axis=0)
                near = near[np.all((near >= 0) & (near < (1 << _VOX_BITS)), axis=1)]
                cq, cok = self._cells(pp, self.veh_margin_m)
                good &= ~np.isin(self._pack(np.where(cok[:, None], cq, 0)), self._pack(near))
        good &= ~veh
        n_keep = int(good.sum())
        if n_keep == 0:
            self.prune(t_s)
            return 0
        keys = self._pack(q[good])
        # newest write per voxel inside the batch, then newest overall
        rev = keys[::-1]
        _, first = np.unique(rev, return_index=True)
        sel = (keys.shape[0] - 1 - first)
        new_keys = keys[sel]
        pw, cw, fw = p[good][sel], c[good][sel], f[good][sel]
        all_keys = np.concatenate([self._keys, new_keys])
        order_rev = all_keys[::-1]
        _, first = np.unique(order_rev, return_index=True)
        pick = np.sort(all_keys.shape[0] - 1 - first)
        self._keys = all_keys[pick]
        self._pos = np.concatenate([self._pos, pw.astype(np.float32)])[pick]
        self._rgb = np.concatenate([self._rgb, cw])[pick]
        self._foot = np.concatenate([self._foot, fw.astype(np.float32)])[pick]
        self._t = np.concatenate([self._t, np.full(new_keys.shape[0], float(t_s))])[pick]
        self.prune(t_s)
        return n_keep

    def prune(self, t_now: float) -> None:
        keep = (float(t_now) - self._t) <= self.max_age_s
        if self._t.shape[0] - int(keep.sum()) > 0 or self._t.shape[0] > self.max_voxels:
            if int(keep.sum()) > self.max_voxels:
                idx = np.nonzero(keep)[0]
                newest = idx[np.argpartition(-self._t[idx], self.max_voxels - 1)[: self.max_voxels]]
                keep = np.zeros_like(keep)
                keep[newest] = True
            self._keys, self._pos, self._rgb, self._foot, self._t = (
                self._keys[keep], self._pos[keep], self._rgb[keep], self._foot[keep], self._t[keep])

    def points(self, t_now: float | None = None):
        """``(world positions (N, 3) float64, rgb uint8, footprint m, time seen s)``.

        With ``t_now`` only entries no older than ``max_age_s`` at that time are returned.
        """
        if t_now is None:
            return self._pos.astype(np.float64), self._rgb, self._foot, self._t
        k = (float(t_now) - self._t) <= self.max_age_s
        return self._pos[k].astype(np.float64), self._rgb[k], self._foot[k], self._t[k]


    def carve_dynamic(
        self,
        world_to_ego,
        fresh_cams: list[tuple[CameraPose, np.ndarray]] | tuple[tuple[CameraPose, np.ndarray], ...] = (),
        *,
        ego_corridor: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            (-1.6, -3.5, 0.15),
            (1.6, 3.5, 2.8),
        ),
        max_range_m: float = 55.0,
        z_min_m: float = 0.15,
        z_max_m: float = 3.5,
        margin_m: float = 0.55,
        margin_rel: float = 0.08,
        carve_occluded_elevated: bool = False,
        occluded_z_min_m: float = 0.35,
    ) -> int:
        """Evict moved-vehicle ghosts without GT sem: ego swept corridor + current-tick camera free-space rays.

        Static ground (z < z_min_m) and static structures (zc ~ d_obs) are preserved.
        Returns the number of evicted voxels.
        """
        n = self._keys.shape[0]
        if n == 0:
            return 0
        pts_ego = np.asarray(world_to_ego(self._pos.astype(np.float64)), np.float64)
        lo, hi = ego_corridor
        in_corr = (
            (pts_ego[:, 0] >= lo[0]) & (pts_ego[:, 0] <= hi[0])
            & (pts_ego[:, 1] >= lo[1]) & (pts_ego[:, 1] <= hi[1])
            & (pts_ego[:, 2] >= lo[2]) & (pts_ego[:, 2] <= hi[2])
        )
        keep = ~in_corr
        if fresh_cams:
            r2 = pts_ego[:, 0] ** 2 + pts_ego[:, 1] ** 2
            cand = keep & (pts_ego[:, 2] >= z_min_m) & (pts_ego[:, 2] <= z_max_m) & (r2 <= max_range_m ** 2)
            idx = np.nonzero(cand)[0]
            if idx.size > 0:
                pe = pts_ego[idx]
                carved = np.zeros(idx.size, bool)
                for cam, depth_m in fresh_cams:
                    d = np.asarray(depth_m, np.float64)
                    c = (pe - np.asarray(cam.pos, np.float64)) @ np.asarray(cam.rotation_matrix(), np.float64).T
                    zc = c[:, 2]
                    ok = (zc > 0.5) & (zc < max_range_m)
                    if not ok.any():
                        continue
                    with np.errstate(divide="ignore", invalid="ignore"):
                        u = np.rint(cam.cx + cam.fx * c[ok, 0] / zc[ok] - 0.5).astype(np.int64)
                        v = np.rint(cam.cy - cam.fy * c[ok, 1] / zc[ok] - 0.5).astype(np.int64)
                    in_img = (u >= 0) & (u < cam.width) & (v >= 0) & (v < cam.height)
                    ok_idx = np.nonzero(ok)[0][in_img]
                    if ok_idx.size == 0:
                        continue
                    d_obs = d[v[in_img], u[in_img]]
                    margin = np.maximum(float(margin_m), float(margin_rel) * zc[ok_idx])
                    hit = np.isfinite(d_obs) & (zc[ok_idx] < d_obs - margin)
                    if carve_occluded_elevated:
                        occ_margin = np.maximum(float(margin_m), float(margin_rel) * d_obs)
                        behind = (
                            np.isfinite(d_obs)
                            & (d_obs > 0.5)
                            & (d_obs < max_range_m)
                            & (pe[ok_idx, 2] >= float(occluded_z_min_m))
                            & (zc[ok_idx] > d_obs + occ_margin)
                        )
                        hit = hit | behind
                    carved[ok_idx[hit]] = True
                keep[idx[carved]] = False
        dropped = int((~keep).sum())
        if dropped > 0:
            self._keys, self._pos, self._rgb, self._foot, self._t = (
                self._keys[keep], self._pos[keep], self._rgb[keep], self._foot[keep], self._t[keep]
            )
        return dropped

    @staticmethod
    def age_s(t_seen, t_now: float) -> np.ndarray:
        return float(t_now) - np.asarray(t_seen, np.float64)


def memory_render_footprint(foot, voxel_m: float = MEMORY_VOXEL_M) -> np.ndarray:
    """Memory splat footprint (m): the stored source footprint, but never below the voxel-pitch minimum."""
    return np.maximum(np.asarray(foot, np.float64).reshape(-1), MEMORY_FOOT_VOXEL_FACTOR * float(voxel_m))


def render_memory(pts, rgb, foot, age_s, chase: CameraPose, observed: np.ndarray,
                  dilate_px: int = MEMORY_DILATE_PX, voxel_m: float = MEMORY_VOXEL_M) -> SplatRender:
    """Splat memory points (already in the chase's frame) only near pixels nothing observes.

    Each point is splatted with at least ``MEMORY_FOOT_VOXEL_FACTOR * voxel_m`` so the one-point-per-voxel
    store renders solid (no voxel-pitch gaps that the shadow would call "never seen").

    ``label`` of the result is the age in milliseconds. Memory far from any unobserved pixel is not
    rendered at all (it could not be used), which bounds the splat count at full memory density.
    """
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    h, w = int(chase.height), int(chase.width)
    if p.shape[0] == 0:
        return render_splats(p, np.empty((0, 3), np.uint8), np.empty(0), chase, labels=np.empty(0, np.int32))
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ np.asarray(chase.rotation_matrix(), np.float64).T
    zc = c[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & (zc > chase.near_m) & (zc <= chase.far_m)
        zs = np.where(ok, zc, 1.0)
        u = np.floor(chase.cx + chase.fx * c[:, 0] / zs)
        v = np.floor(chase.cy - chase.fy * c[:, 1] / zs)
    ok &= (u >= 0) & (u < w) & (v >= 0) & (v < h)
    near = _dilate(~np.asarray(observed, bool), dilate_px)
    ui, vi = np.where(ok, u, 0).astype(np.int64), np.where(ok, v, 0).astype(np.int64)
    sel = np.nonzero(ok & near[vi, ui])[0]
    labels = np.rint(np.asarray(age_s, np.float64).reshape(-1)[sel] * 1000.0).astype(np.int32)
    return render_splats(p[sel], np.asarray(rgb, np.uint8).reshape(-1, 3)[sel],
                         memory_render_footprint(foot, voxel_m)[sel], chase, labels=labels)


def fill_unobserved(img_rgb: np.ndarray, observed: np.ndarray, layer: SplatRender):
    """Paint ``layer`` into pixels nothing observes: ``(image, filled mask)``. Observed pixels never change."""
    filled = ~np.asarray(observed, bool) & np.asarray(layer.observed, bool)
    out = np.array(img_rgb, copy=True)
    out[filled] = layer.rgb[filled]
    return out, filled


def shadow_fill(img_rgb: np.ndarray, taken: np.ndarray, chase: CameraPose, ground_rgb,
                radius_m: float = SHADOW_RADIUS_M, ground_z: float = 0.0, darken: float = SHADOW_DARKEN):
    """Soft road-coloured shadow where no frame ever saw the ground near the ego: ``(image, mask)``.

    Only pixels not ``taken`` by any layer whose ray hits the ground plane within ``radius_m`` of the
    ego are touched, darkened and feathered toward the radius. It states "not observed", it invents no
    detail.
    """
    tk = np.asarray(taken, bool)
    out = np.array(img_rgb, copy=True)
    dirs = chase_ray_dirs(chase)
    dz = dirs[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(dz < -1e-6, (ground_z - chase.pos[2]) / dz, np.nan)
        r = np.hypot(chase.pos[0] + t * dirs[..., 0], chase.pos[1] + t * dirs[..., 1])
        alpha = np.clip((radius_m - r) / (0.4 * radius_m), 0.0, 1.0)
    alpha = np.where(np.isfinite(alpha), alpha, 0.0)
    mask = ~tk & (alpha >= SHADOW_MIN_ALPHA)
    if mask.any():
        col = np.asarray(ground_rgb, np.float64) * float(darken)
        a = alpha[mask][:, None]
        out[mask] = np.clip(np.rint(out[mask].astype(np.float64) * (1.0 - a) + col[None, :] * a), 0, 255).astype(np.uint8)
    return out, mask
