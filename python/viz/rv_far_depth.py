"""Far-depth source for the offline Reality View preview (opt-in, default unchanged).

Why this exists (Tracer, trace in /workspace/shared-cache/rv_far_depth.md): the preview path drew nothing
beyond the metric range of its depth source. The net's 12x16 ``aux_depth`` head rarely predicts past ~120 m, the
older net previews dropped everything >= ``LEGACY_FAR_M`` (120 m), and the 48x64 ``depth_hires`` head
(``python/train/depth_hires.py``) gives *no* metric for a far cell: GT >= ``FAR_CLASS_M`` (250 m) is a class
(``far`` logit), so a consumer that only reads metres turns every far cell into "no data". The unproject
(``rv_far_view.unproject_unbounded``) and the splat (``rv_far_view.render_splats``) have no range cut; the
far value is lost in the depth source, so it is fixed here.

``hires_depth_source(..., far_to_cap=False)`` is the legacy behaviour (far cells and metres >= 120 m become
NaN). ``far_to_cap=True``: a non-sky far cell is drawn at the far range the source supports (``depth_cap_m``:
min(0.995 x the camera's sensor far plane, the head's far class), never past where the ray meets the ground
plane x 1.1) and metres beyond 120 m are kept. Sky is never drawn.

``far_to_cap`` / ``depth_cap_m`` are also used by ``scripts/rv_far_preview.py --far-at-cap`` for the recorded
sim depth's no-return sentinel on a non-sky pixel.

Isolation: NumPy + stdlib only, no GT reads (callers pass arrays), no safety/control imports, no live wiring.
"""
from __future__ import annotations

import math

import numpy as np

from python.viz import rv_far_view as _F
from python.viz.reality_view_c import CameraPose

FAR_DEFAULT: bool = False  # opt-in: default output is the legacy behaviour
LEGACY_FAR_M: float = 120.0  # old net previews (rv_multicam_preview "v2": drop depth >= 120 m)
HEAD_FAR_CLASS_M: float = 250.0  # == python.train.depth_hires.FAR_CLASS_M (pinned by test)
NO_HIT_FRAC: float = 0.995  # a recorded pixel at the sensor far plane is "no hit": cap just inside it
U16_CM_MAX_M: float = 655.35
SKY_BLUE_DELTA: int = 0  # optional colour guard: a far-filled pixel with B - R >= 0 and B > SKY_BLUE_MIN is sky, not terrain
SKY_BLUE_MIN: int = 150  # v1/v2 fixed guard level (tuned on clip_015); v3 keeps it as the floor of the adaptive level, and as the ``sky_b_min`` override
SKY_GUARD_FRAC: float = 0.9  # v3 adaptive guard: B level = this x the p90 of B over the frame's own sky seeds (net sky in far cells) ...
SKY_GUARD_MAX: int = 200  # ... clipped to [SKY_BLUE_MIN, SKY_GUARD_MAX]; a bright clear sky gives ~200, a dim/overcast sky gives less
SKY_GUARD_DEFAULT: int = 190  # no seeds (< SKY_GUARD_MIN_SEEDS px): this level. Hazy far terrain (fog) is B 150..190, real sky is B >= 200
SKY_GUARD_MIN_SEEDS: int = 300
SKY_MODEL_T: float = 32.0  # v3 pixel-level sky: a sky-masked pixel is sky when its colour is within this (max channel) of the frame's sky colour at its image row
SKY_MODEL_ROW_WINDOW: int = 9  # the sky colour at a row is the median over the sky seeds in rows +-9
SKY_GROW_CELLS: float = 0.75  # in a metric cell, a sky-coloured pixel joins the dome only within this many head cells of a sky pixel in a far cell
GROUND_MARGIN: float = 1.1
NEAR_RING_M: float = 120.0  # a metric cell nearer than this is an occluder for the far fill (see near_margin_cells)
NEAR_RING_MARGIN_CELLS: float = 1.0  # far fill keeps this many head cells away from near cells: far cells are coarse (10 px), so a far cell on
#                                     the edge of a near surface (tunnel mouth, car, tree) holds near pixels that would be pushed out to the cap
SKY_DOME_M: float = 1000.0  # sky-class pixels are drawn on a dome at this planar depth: behind every far-capped point (cap <= 655 m)
FADE_TARGETS: tuple[tuple[float, float, float], ...] = (  # ego body, the road ahead on the centre line and at the lane edges (ego frame)
    (0.0, 0.0, 0.8), (0.0, 10.0, 1.0), (0.0, 25.0, 1.0), (0.0, 50.0, 1.0), (0.0, 100.0, 1.0),
    (-3.0, 10.0, 1.0), (3.0, 10.0, 1.0), (-3.0, 25.0, 1.0), (3.0, 25.0, 1.0))
FADE_HALF_ANGLE_DEG: float = 10.0  # a point blocks the line of sight when it is within this cone half-angle (or FADE_MIN_RADIUS_M) of the ray
FADE_MIN_RADIUS_M: float = 1.2
FADE_MAX_RADIUS_M: float = 5.0  # the cone stops widening here: a 10 deg cone is 17 m wide at 100 m and would thin out far trees beside the road
FADE_ALPHA_FLOOR: float = 0.02  # smooth fade, never a hard delete: alpha runs from this (~0, on the ray) to 1 (at the cone edge)
FADE_MIN_HEIGHT_M: float = 2.5  # points below this (the road, cars, trucks, signs) never fade: only overhead structure (ceilings, overhangs, canopies)
FAR_FOOT_BEYOND_M: float = 120.0  # limit_far_foot: points farther than this from the chase camera ...
FAR_SPLAT_MAX_RADIUS_PX: int = 1  # ... splat at most (2R+1)^2 = 3x3 px, so a coarse far pixel reads as a dot, never a tile
ELEV_GROUND_Z_M: float = 0.3  # v4: points above this height are not ground ...
ELEV_SPLAT_MAX_RADIUS_PX: int = 3  # ... and splat at most (2R+1)^2 = 7x7 px (R=2 left zebra stripes on hillsides, R=4 let the tiles back): a depth-edge / grazing foot on a tree, wall or hillside is empty rather than a tile
DOME_FOOT_GAIN: float = 1.6  # dome splats are drawn a bit oversize so source-pixel spacing (not a multiple of the chase pixel) leaves no pinholes
DOME_SPLAT_MAX_RADIUS_PX: int = 3  # the sky dome (>= 0.9 x SKY_DOME_M) is smooth, so it may use bigger splats and stay gap-free

__all__ = [
    "limit_elevated_foot",
    "FAR_DEFAULT",
    "GROUND_MARGIN",
    "HEAD_FAR_CLASS_M",
    "LEGACY_FAR_M",
    "close_backdrop",
    "depth_cap_m",
    "far_to_cap",
    "ground_range_cap",
    "hires_depth_source",
    "limit_far_foot",
    "occluder_alpha",
    "render_far",
    "resize_bilinear",
]


def depth_cap_m(cam_far_m: float, head_far_m: float | None = None) -> float:
    """Farthest range a camera's depth source can support: just inside its far plane (and uint16 cm), and the head's far class."""
    f = float(cam_far_m)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"camera far_m must be finite and > 0, got {cam_far_m!r}")
    cap = min(f * NO_HIT_FRAC, U16_CM_MAX_M)
    if head_far_m is not None:
        cap = min(cap, float(head_far_m))
    return cap


def resize_bilinear(a: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    """Half-pixel bilinear resize of a 2-D array (same sampling as cv2 INTER_LINEAR, edges clamped)."""
    a = np.asarray(a, np.float64)
    h, w = a.shape
    oh, ow = int(out_hw[0]), int(out_hw[1])
    if oh < 1 or ow < 1:
        raise ValueError(f"bad output size {out_hw}")

    def axis(n_in: int, n_out: int):
        x = (np.arange(n_out) + 0.5) * n_in / n_out - 0.5
        x = np.clip(x, 0.0, n_in - 1.0)
        i0 = np.floor(x).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, x - i0

    y0, y1, fy = axis(h, oh)
    x0, x1, fx = axis(w, ow)
    top = a[y0][:, x0] * (1 - fx) + a[y0][:, x1] * fx
    bot = a[y1][:, x0] * (1 - fx) + a[y1][:, x1] * fx
    return top * (1 - fy)[:, None] + bot * fy[:, None]


def ground_range_cap(cam: CameraPose, hw: tuple[int, int] | None = None, margin: float = GROUND_MARGIN) -> np.ndarray:
    """Per-pixel planar depth at which the ray meets the ego ground plane (z = 0) x margin; +inf at/above the horizon."""
    h = int(cam.height) if hw is None else int(hw[0])
    w = int(cam.width) if hw is None else int(hw[1])
    rot = cam.rotation_matrix()
    xn = (np.arange(w) + 0.5 - cam.cx) / cam.fx
    yn = -(np.arange(h) + 0.5 - cam.cy) / cam.fy
    dz = xn[None, :] * rot[0, 2] + yn[:, None] * rot[1, 2] + rot[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        hit = np.where(dz < -1e-9, -float(cam.pos[2]) / dz, np.inf)
    return np.where(np.isfinite(hit) & (hit > 0), hit * float(margin), np.inf)


def far_to_cap(depth: np.ndarray, far: np.ndarray, sky: np.ndarray | None, cap_m: float,
               ground_cap: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Put every non-sky ``far`` pixel at ``cap_m`` (or the ground cap if nearer); sky stays as it is. Returns (depth, drawn-far mask)."""
    d = np.asarray(depth, np.float32)
    f = np.asarray(far, bool)
    if f.shape != d.shape:
        raise ValueError(f"far mask {f.shape} != depth {d.shape}")
    if sky is not None:
        f = f & ~np.asarray(sky, bool)
    c = np.full(d.shape, float(cap_m), np.float32)
    if ground_cap is not None:
        c = np.minimum(c, np.asarray(ground_cap, np.float32))
    return np.where(f, c, d).astype(np.float32), f


def hires_depth_source(depth_m: np.ndarray, far_logit: np.ndarray, sky: np.ndarray | None, cam_far_m: float,
                       out_hw: tuple[int, int], *, cam: CameraPose | None = None, far_to_cap: bool = FAR_DEFAULT,
                       far_thresh: float = 0.0, head_far_m: float = HEAD_FAR_CLASS_M,
                       rgb: np.ndarray | None = None, near_margin_cells: float = NEAR_RING_MARGIN_CELLS,
                       near_ring_m: float = NEAR_RING_M, sky_dome_m: float | None = SKY_DOME_M,
                       sky_b_min: float | None = None, sky_refine: bool = True) -> np.ndarray:
    """``depth_hires`` head output (metres + far logit, e.g. 48x64) -> planar depth (out_hw) with NaN = no point.

    Default (``far_to_cap=False``) is the legacy rule: far cells, sky and metres >= ``LEGACY_FAR_M`` are NaN.
    ``rgb`` (optional, RGB uint8 at ``out_hw``) only matters with ``far_to_cap``: a far-filled pixel whose colour is
    bright and not warm (B >= R, B > the guard level) is treated as sky (the net's sky mask is coarse, so far cells under a missed
    sky block would otherwise draw sky at the far range). Metric (<= cap) pixels are never touched by it. The guard level is
    adaptive per frame (v3): SKY_GUARD_FRAC x p90 of B over the frame's own sky seeds (net sky in far cells), clipped to
    [SKY_BLUE_MIN, SKY_GUARD_MAX]; SKY_GUARD_DEFAULT without seeds; ``sky_b_min`` overrides it with a fixed level (v2 = 150).
    ``sky_refine`` (``far_to_cap`` + ``rgb`` only, v3): the net's sky mask is 12x16 blocks; its pixels are refined with the pixel's own colour
    against the frame's sky colour (row model from the net-sky pixels in far cells). Sky-coloured px join the dome (in a metric cell only
    next to real sky: no near surface is thrown to the dome); the other px of a sky block are surfaces and keep the head's metric / far
    depth instead of being dropped. Without rgb / seeds (or False) the v2 rule applies: sky px in a metric cell are dropped.
    ``sky_dome_m`` (``far_to_cap`` only): sky pixels (the ``sky`` mask, plus far-filled pixels the colour guard calls sky) are
    drawn at this planar depth, a dome behind every far point, with their own camera colour; ``None`` = drop sky.
    ``near_margin_cells`` (``far_to_cap`` only): far pixels within this many head cells of a metric cell nearer than
    ``near_ring_m`` are dropped, so a far cell never reaches past a nearer occluder ring it shares pixels with (0 = off).
    """
    d = np.asarray(depth_m, np.float64)
    lg = np.asarray(far_logit, np.float64)
    if d.ndim != 2 or lg.shape != d.shape:
        raise ValueError(f"depth_m {d.shape} / far_logit {lg.shape} must be the same 2-D shape")
    cap = depth_cap_m(cam_far_m, head_far_m)
    cell_far = np.isfinite(lg) & (lg > far_thresh)
    cell_ok = np.isfinite(d) & (d > 0)
    # far / invalid cells carry no usable metric: interpolate them as the cap so they never leak junk into neighbours
    inv = np.where(cell_ok & ~cell_far, 1.0 / np.maximum(d, 1e-3), 1.0 / cap)
    inv_up = resize_bilinear(inv, out_hw)
    lg_up = resize_bilinear(np.where(np.isfinite(lg), lg, -1.0), out_hw)
    bad_up = resize_bilinear((~cell_ok & ~cell_far).astype(np.float64), out_hw) > 0.0  # a far cell needs no metres
    far_up = lg_up > far_thresh
    out = (1.0 / np.maximum(inv_up, 1e-6)).astype(np.float32)
    sk = np.zeros(out_hw, bool) if sky is None else np.asarray(sky, bool)
    if sk.shape != tuple(out_hw):
        raise ValueError(f"sky {sk.shape} != out_hw {tuple(out_hw)}")
    if not far_to_cap:
        drop = far_up | sk | bad_up | (out >= LEGACY_FAR_M)
        return np.where(drop, np.nan, out).astype(np.float32)
    out = np.minimum(out, np.float32(cap))
    gcap = ground_range_cap(cam, out_hw) if cam is not None else None
    far_fill = far_up
    metric_px = _nearest_up(cell_ok & ~cell_far, out_hw)
    c = np.asarray(rgb) if rgb is not None else None
    if c is not None and c.shape != tuple(out_hw) + (3,):
        raise ValueError(f"rgb {c.shape} != {tuple(out_hw)} + (3,)")
    refined = _refine_sky(c, sk, metric_px, out_hw, _guard_level(c[..., 2].astype(np.int32), sk & far_up, sky_b_min)) if (c is not None and sky_refine and sk.any()) else None
    sk_eff = sk if refined is None else refined
    guard_sky = np.zeros(tuple(out_hw), bool)
    if c is not None:
        r, b = c[..., 0].astype(np.int32), c[..., 2].astype(np.int32)
        guard_sky = far_up & ~sk_eff & (b - r >= SKY_BLUE_DELTA) & (b > _guard_level(b, sk & far_up, sky_b_min))
        far_fill = far_up & ~guard_sky
    if near_margin_cells > 0:
        near_cell = cell_ok & ~cell_far & (d < float(near_ring_m))
        r = int(math.ceil(float(near_margin_cells) * out_hw[1] / d.shape[1]))
        far_fill = far_fill & ~_box_dilate(_nearest_up(near_cell, out_hw), r)
    out, drawn = _far_to_cap(out, far_fill, sk_eff, cap, gcap)
    out = np.where(far_up & ~drawn & ~sk_eff, np.nan, out)  # a far cell that failed a guard is not drawn at the far range
    out = np.where(bad_up & ~sk_eff, np.nan, out)
    sky_px = sk_eff | guard_sky  # sky: on the dome (own colour) or dropped
    dome = np.float32(np.nan if sky_dome_m is None else sky_dome_m)
    if refined is None:
        # v2 rule: the sky mask is coarse, so a sky-masked pixel in a cell where the head sees a metric surface is not trusted as sky
        # (a tree at 40 m must not land on the dome); it is dropped, like the legacy rule
        dome = np.where(metric_px & sk, np.float32(np.nan), dome)
    return np.where(sky_px, dome, out).astype(np.float32)


def _refine_sky(rgb: np.ndarray, sk: np.ndarray, metric_px: np.ndarray, out_hw: tuple[int, int], b_level: float) -> np.ndarray | None:
    """Pixel-level sky from the coarse net mask ``sk`` and the pixel colours; None when the frame has too few sky seeds.

    Seeds = sky-masked px outside metric cells (the head agrees it is not a near surface). The sky colour per image row is the median
    of the seeds in rows +-SKY_MODEL_ROW_WINDOW (linear interpolation over empty rows). A sky-masked px is sky if its max channel
    distance to its row's sky colour is < SKY_MODEL_T, or (in a far cell only) it passes the bright non-warm colour guard (``b_level``); in a metric cell it must also lie within SKY_GROW_CELLS head cells of such a
    sky px in a far cell, so a sky-coloured wall under a coarse sky block is never thrown onto the dome."""
    seeds = sk & ~metric_px
    if int(seeds.sum()) < SKY_GUARD_MIN_SEEDS:
        return None
    h = out_hw[0]
    rows = np.arange(h)
    have = np.zeros(h, bool)
    med = np.zeros((h, 3), np.float64)
    w = SKY_MODEL_ROW_WINDOW
    for y in range(0, h, 2):
        lo, hi = max(0, y - w), min(h, y + w + 1)
        sel = rgb[lo:hi][seeds[lo:hi]]
        if len(sel) >= 30:
            med[y] = np.median(sel, axis=0)
            have[y] = True
    if have.sum() < 3:
        return None
    model = np.stack([np.interp(rows, rows[have], med[have, k]) for k in range(3)], axis=1)
    dist = np.abs(rgb.astype(np.float32) - model[:, None, :].astype(np.float32)).max(axis=2)
    bright = (rgb[..., 2].astype(np.int32) - rgb[..., 0].astype(np.int32) >= SKY_BLUE_DELTA) & (rgb[..., 2] > b_level)  # clouds / haze the row model misses
    match = sk & (dist < SKY_MODEL_T)
    far_side = (match | (sk & bright)) & ~metric_px  # the colour guard only adds sky in far cells; in metric cells the row model decides
    r = int(math.ceil(SKY_GROW_CELLS * out_hw[1] / 64.0))
    return far_side | (match & metric_px & _box_dilate(far_side, r))


def _guard_level(b: np.ndarray, seeds: np.ndarray, fixed: float | None) -> float:
    """B level above which a bright non-warm far pixel is sky. Adaptive: the frame's own sky (net sky mask in far cells) sets it."""
    if fixed is not None:
        return float(fixed)
    if int(seeds.sum()) < SKY_GUARD_MIN_SEEDS:
        return float(SKY_GUARD_DEFAULT)
    return float(np.clip(SKY_GUARD_FRAC * np.percentile(b[seeds], 90), SKY_BLUE_MIN, SKY_GUARD_MAX))


def _nearest_up(a: np.ndarray, out_hw: tuple[int, int]) -> np.ndarray:
    h, w = a.shape
    yi = np.minimum(((np.arange(out_hw[0]) + 0.5) * h / out_hw[0]).astype(np.int64), h - 1)
    xi = np.minimum(((np.arange(out_hw[1]) + 0.5) * w / out_hw[1]).astype(np.int64), w - 1)
    return a[yi][:, xi]


def _box_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """True where any mask pixel lies within the (2r+1)^2 window (integral image)."""
    if r <= 0 or not mask.any():
        return mask.copy()
    h, w = mask.shape
    pad = np.zeros((h + 2 * r + 1, w + 2 * r + 1), np.int32)
    pad[r + 1:r + 1 + h, r + 1:r + 1 + w] = mask
    ii = pad.cumsum(0).cumsum(1)
    k = 2 * r + 1
    return (ii[k:k + h, k:k + w] - ii[:h, k:k + w] - ii[k:k + h, :w] + ii[:h, :w]) > 0


def limit_far_foot(foot: np.ndarray, pts: np.ndarray, chase: CameraPose, *, beyond_m: float = FAR_FOOT_BEYOND_M,
                   max_radius_px: int = FAR_SPLAT_MAX_RADIUS_PX, dome_from_m: float = 0.9 * SKY_DOME_M,
                   dome_radius_px: int = DOME_SPLAT_MAX_RADIUS_PX) -> np.ndarray:
    """Cap the splat footprint of points farther than ``beyond_m`` from ``chase`` at ``max_radius_px`` (the splat radius is
    floor(0.5 * fy * foot / z + 0.25)). A far pixel from a coarse camera (wide: ~1.4 m per pixel at 250 m, x4 at the edge) otherwise
    paints a 13-19 px tile; capped, it is a dot. Nearer points keep their footprint. Opt-in with the far fill, never default."""
    f = np.asarray(foot, np.float64).copy()
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if f.shape[0] != p.shape[0]:
        raise ValueError(f"foot {f.shape} / pts {p.shape} mismatch")
    if p.shape[0] == 0:
        return f
    z = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T[:, 2]
    far = np.isfinite(z) & (z > float(beyond_m))
    rad = np.where(np.isfinite(z) & (z > float(dome_from_m)), int(dome_radius_px), int(max_radius_px))
    lim = (2.0 * rad + 1.5 - 1e-3) * np.where(far, z, 1.0) / float(chase.fy)
    return np.where(far, np.minimum(f, lim), f)


def limit_elevated_foot(foot: np.ndarray, pts: np.ndarray, chase: CameraPose, *, ground_z_m: float = ELEV_GROUND_Z_M,
                        max_radius_px: int = ELEV_SPLAT_MAX_RADIUS_PX, dome_from_m: float = 0.9 * SKY_DOME_M) -> np.ndarray:
    """v4: cap the splat footprint of points above the ground (z >= ``ground_z_m``, not the sky dome) at ``max_radius_px``.
    ``unproject_unbounded`` stretches a footprint to the nearer neighbour's 3-D step, so at a depth edge (canopy against sky, a wall
    against the ground) a single pixel becomes a 5-9 px tile. The ground keeps its grazing-angle stretch (the road must stay
    contiguous); everything else that cannot be covered by a small splat is left empty. Opt-in with the far fill, never default."""
    f = np.asarray(foot, np.float64).copy()
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if f.shape[0] != p.shape[0]:
        raise ValueError(f"foot {f.shape} / pts {p.shape} mismatch")
    if p.shape[0] == 0:
        return f
    z = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T[:, 2]
    sel = np.isfinite(z) & (z > 0.0) & (z <= float(dome_from_m)) & (p[:, 2] >= float(ground_z_m))
    lim = (2.0 * int(max_radius_px) + 1.5 - 1e-3) * np.where(sel, z, 1.0) / float(chase.fy)
    return np.where(sel, np.minimum(f, lim), f)


def occluder_alpha(pts: np.ndarray, chase: CameraPose, targets=FADE_TARGETS, *, half_angle_deg: float = FADE_HALF_ANGLE_DEG,
                   min_radius_m: float = FADE_MIN_RADIUS_M, max_radius_m: float = FADE_MAX_RADIUS_M, floor: float = FADE_ALPHA_FLOOR,
                   min_height_m: float = FADE_MIN_HEIGHT_M) -> np.ndarray:
    """Per-point alpha in [floor, 1]: how much a point blocks the chase camera's line of sight to the ego / the road ahead.

    For each target T (ego frame) the ray runs camera -> T. A point strictly between the camera and T whose distance to the ray is
    inside the cone radius clip(t * tan(half_angle), min_radius_m, max_radius_m) gets alpha = floor + (1 - floor) * smoothstep(dist / radius):
    ``floor`` on the ray, 1 at the cone edge. Alpha is the minimum over targets. Points off every ray, beyond a target, or lower than
    ``min_height_m`` (the road) keep alpha 1. Smooth, never a hard delete."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    a = np.ones(p.shape[0], np.float64)
    if p.shape[0] == 0:
        return a.astype(np.float32)
    c = np.asarray(chase.pos, np.float64)
    tan_a = math.tan(math.radians(float(half_angle_deg)))
    v = p - c[None, :]
    high = p[:, 2] >= float(min_height_m)
    for tgt in targets:
        dvec = np.asarray(tgt, np.float64) - c
        length = float(np.linalg.norm(dvec))
        if length < 1e-6:
            continue
        u = dvec / length
        t = v @ u
        perp = np.linalg.norm(v - t[:, None] * u[None, :], axis=1)
        rad = np.clip(t * tan_a, float(min_radius_m), float(max_radius_m))
        x = np.clip(perp / rad, 0.0, 1.0)
        at = float(floor) + (1.0 - float(floor)) * (x * x * (3.0 - 2.0 * x))
        a = np.minimum(a, np.where((t > 0.0) & (t < length) & high, at, 1.0))
    return a.astype(np.float32)


BACKDROP_SMOOTH_PX: int = 31  # horizontal smoothing of the backdrop colours (no vertical streaks)
BACKDROP_HOLE_MAX_PX: int = 140  # terrain-to-terrain vertical holes up to this tall are bridged (colour blend, farther neighbour's depth)
BACKDROP_BLEND_POWER: float = 3.0  # dome->terrain gap: t^3 keeps the sky colour for most of the gap and meets the terrain colour only at its bottom edge
BACKDROP_TERRAIN_PX: int = 4  # the far ring colour = the first this-many terrain px below a gap


def close_backdrop(sc, chase: CameraPose, *, dome_m: float = SKY_DOME_M):
    """OPT-IN since v4 (``render_far(close_gaps=True)``, default off: it invents texture, see the v4 handoff): close the empty band between
    the sky dome and the terrain below it (v3), without inventing ground.

    (1) In every image column, an empty run whose nearest observed pixel above is dome and below is terrain (not dome) is filled with a
    vertical blend dome colour -> the far ring's colour (mean of the first BACKDROP_TERRAIN_PX terrain px below), smoothed along x.
    (1b) A column hole between two terrain pixels at most BACKDROP_HOLE_MAX_PX tall is bridged the same way (the depth is the farther
    neighbour's, so it never covers anything). v4 removed the v3 step (2), the row-sky fill of empty pixels above the horizon: the dome
    exists only where a camera ray saw sky. Nothing is filled unless dome / terrain bounds the gap, so the foreground and the unseen
    ground stay empty. Filled pixels get depth ``dome_m`` (backdrop) and are marked observed."""
    obs = np.asarray(sc.observed, bool)
    H, W = obs.shape
    dep = np.asarray(sc.depth_m)
    dome = obs & (dep >= 0.9 * dome_m)
    if not obs.any():
        return sc
    terr = obs & ~dome
    rgbf = np.asarray(sc.rgb, np.float64)
    out = rgbf.copy()
    fill = np.zeros((H, W), bool)
    # (1) dome -> terrain gaps, per column
    nd = dep.copy()
    for x in np.nonzero(terr.any(axis=0))[0]:
        idx = np.flatnonzero(obs[:, x])
        for g in np.flatnonzero(np.diff(idx) > 1):
            y0, y1 = int(idx[g]), int(idx[g + 1])
            sky_gap = bool(dome[y0, x])
            if not terr[y1, x] or not (sky_gap or (terr[y0, x] and y1 - y0 - 1 <= BACKDROP_HOLE_MAX_PX)):
                continue
            below = np.nonzero(terr[y1:y1 + BACKDROP_TERRAIN_PX, x])[0]
            bot = rgbf[y1 + below, x].mean(axis=0)
            t = ((np.arange(y0 + 1, y1) - y0) / float(y1 - y0)) ** BACKDROP_BLEND_POWER if sky_gap else (np.arange(y0 + 1, y1) - y0) / float(y1 - y0)
            out[y0 + 1:y1, x] = (1.0 - t)[:, None] * rgbf[y0, x][None] + t[:, None] * bot[None]
            nd[y0 + 1:y1, x] = dome_m if sky_gap else max(float(dep[y0, x]), float(dep[y1, x]))
            fill[y0 + 1:y1, x] = True
    if fill.any():  # smooth the fill along x (box filter over filled pixels only), so per-column terrain colours leave no streaks
        k = BACKDROP_SMOOTH_PX // 2
        wgt = np.pad(fill.astype(np.float64), ((0, 0), (k + 1, k)))
        cw = np.cumsum(wgt, axis=1)
        sw = cw[:, 2 * k + 1:] - cw[:, :W]
        for c in range(3):
            vv = np.pad(np.where(fill, out[..., c], 0.0), ((0, 0), (k + 1, k)))
            cv = np.cumsum(vv, axis=1)
            sv = cv[:, 2 * k + 1:] - cv[:, :W]
            out[..., c] = np.where(fill & (sw > 0), sv / np.maximum(sw, 1e-9), out[..., c])
    nd = nd.astype(dep.dtype)
    return _F.SplatRender(np.clip(np.rint(out), 0, 255).astype(np.uint8), nd, obs | fill, sc.label, sc.point_count, sc.height_m)


FADE_LEVELS: int = 12  # alpha is quantised to this many layers for the composite


def render_far(pts: np.ndarray, cols: np.ndarray, foot: np.ndarray, chase: CameraPose, *, labels: np.ndarray | None = None,
               fade: bool = True, limit_foot: bool = True, close_gaps: bool = False):
    """``rv_far_view.render_splats`` for the opt-in far path: far splats limited to dots (limit_far_foot) and occluders faded
    (occluder_alpha). Opaque points render as usual; faded points are drawn in ``FADE_LEVELS`` alpha layers and blended over what
    is behind them (never over something nearer). ``close_gaps`` (opt-in, default off since v4): ``close_backdrop``. v4 also caps elevated splats (``limit_elevated_foot``). Returns a SplatRender (labels /
    height from the opaque layer)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    cols = np.asarray(cols, np.uint8).reshape(-1, 3)
    foot = np.asarray(foot, np.float64)
    if limit_foot:
        zc = (pts - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T[:, 2] if len(pts) else np.zeros(0)
        foot = limit_far_foot(np.where(zc > 0.9 * SKY_DOME_M, foot * DOME_FOOT_GAIN, foot), pts, chase)
        foot = limit_elevated_foot(foot, pts, chase)
    alpha = occluder_alpha(pts, chase) if fade else np.ones(len(pts), np.float32)
    solid = alpha >= 0.999
    base = _F.render_splats(pts[solid], cols[solid], foot[solid], chase, labels=None if labels is None else np.asarray(labels)[solid])
    if close_gaps:
        base = close_backdrop(base, chase)
    if solid.all():
        return base
    rgb = base.rgb.astype(np.float64)
    depth = base.depth_m.copy()
    obs = base.observed.copy()
    lvl = np.clip(np.rint((alpha[~solid] - FADE_ALPHA_FLOOR) / (1.0 - FADE_ALPHA_FLOOR) * (FADE_LEVELS - 1)).astype(np.int64), 0, FADE_LEVELS - 1)
    idx = np.nonzero(~solid)[0]
    n = int(solid.sum())
    for k in range(FADE_LEVELS):  # most transparent layer first, so it ends up on top of the others
        sel = idx[lvl == k]
        if sel.size == 0:
            continue
        a_k = FADE_ALPHA_FLOOR + (1.0 - FADE_ALPHA_FLOOR) * k / (FADE_LEVELS - 1)
        lay = _F.render_splats(pts[sel], cols[sel], foot[sel], chase)
        show = lay.observed & (~base.observed | (lay.depth_m < base.depth_m))
        rgb[show] = a_k * lay.rgb[show].astype(np.float64) + (1.0 - a_k) * rgb[show]
        depth[show & ~obs] = lay.depth_m[show & ~obs]
        obs |= show
        n += int(sel.size)
    return _F.SplatRender(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), depth, obs, base.label, n, base.height_m)


_far_to_cap = far_to_cap  # the flag argument above shadows the function name inside hires_depth_source
