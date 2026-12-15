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
FADE_MAX_RADIUS_M: float = 4.4  # (centre-line targets) the cone stops widening here: a 10 deg cone is 17 m wide at 100 m and would thin out far trees beside the road;
#                               v7: 4.4 (was 5.0) so walls >= 4.5 m off the centre line are not inside it (a 9 m tunnel); a narrower road fades its walls
FADE_CORE_DEG: float = 4.0  # v7: alpha = floor inside this half-angle (the plateau) ...
FADE_LATERAL_MAX_RADIUS_M: float = 2.0  # ... lane-edge targets (|x| > 0.5 m) widen no further than this (v3-v6: 5.0: they faded the tunnel walls)
FADE_ALPHA_FLOOR: float = 0.02  # smooth fade, never a hard delete: alpha runs from this (~0, on the ray) to 1 (at the cone edge)
FADE_MIN_HEIGHT_M: float = 2.5  # points below this (the road, cars, trucks, signs) never fade: only overhead structure (ceilings, overhangs, canopies)
FAR_FOOT_BEYOND_M: float = 120.0  # limit_far_foot: points farther than this from the chase camera ...
FAR_SPLAT_MAX_RADIUS_PX: int = 1  # ... splat at most (2R+1)^2 = 3x3 px, so a coarse far pixel reads as a dot, never a tile
ELEV_GROUND_Z_M: float = 0.3  # v4: points above this height are not ground ...
ELEV_SPLAT_MAX_RADIUS_PX: int = 3  # ... and splat at most (2R+1)^2 = 7x7 px (R=2 left zebra stripes on hillsides, R=4 let the tiles back): a depth-edge / grazing foot on a tree, wall or hillside is empty rather than a tile
DOME_FOOT_GAIN: float = 1.6  # dome splats are drawn a bit oversize so source-pixel spacing (not a multiple of the chase pixel) leaves no pinholes
ROW_GAP_CONNECT_LO: float = 3.0  # v5: two source neighbours are one surface when their 3-D distance is <= this x the larger footprint (alpha 1) ...
ROW_GAP_CONNECT_HI: float = 6.0  # ... and a depth edge from this x on (alpha 0, the gap stays empty); in between the bridge fades out linearly
ROW_GAP_MIN_RADIUS_PX: float = 1.0  # a point always covers at least this half-size (a 2-3 px dot), never less
ROW_GAP_MAX_PX: float = 64.0  # sanity bound on the projected gap to a neighbour that is bridged
SKY_INPAINT_DEPTH_M: float = 0.85 * SKY_DOME_M  # depth value of an inpainted sky pixel: below the dome threshold (0.9 x), so it is never counted as a ray-drawn dome pixel
SKY_INPAINT_REACH_H_PX: int = 200  # an empty pixel is inpainted only when the nearest drawn pixel left AND right of it in its row is dome within this many px ...
SKY_INPAINT_SEED_PX: int = 40  # the fill colour is the mean of the dome pixels of its row within this many px
SKY_INPAINT_REACH_V_PX: int = 160  # ... and the nearest drawn pixel above it in its column is dome within this many px, and the row is above the horizon
BRIDGE_FULL_PX: int = 8  # v5 disocclusion bridge: an empty run <= this many px between two elevated surfaces is bridged at full alpha ...
BRIDGE_MAX_PX: int = 64  # ... fading linearly to nothing at this length (a longer run is unseen terrain and stays empty)
BRIDGE_SMOOTH_PX: int = 13  # the bridge colour is box-smoothed across the runs over this many px
BRIDGE_REL_LO: float = 0.4  # |dz| / min(z) of the two sides: <= this they are one surface (colour = the blend of both sides) ...
BRIDGE_REL_HI: float = 1.0  # rel in [LO, HI]: full alpha, the colour moves from the blend of both sides to the farther side's
BRIDGE_REL_EDGE: float = 3.0  # HI..EDGE: a real depth step (a rim against what lies behind it): the alpha fades from 1 to BRIDGE_EDGE_ALPHA ...
BRIDGE_EDGE_ALPHA: float = 0.45
BRIDGE_EDGE_MAX_PX: int = 24  # a bridge across a depth step (rel > HI) fades out by this run length
BRIDGE_REL_END: float = 6.0  # ... and on to 0 here (an object against the far background: left empty)
BRIDGE_STEP_ABS_M: float = 1.0  # rv-splats: a run whose two sides differ in depth by more than max(this, BRIDGE_STEP_REL x the nearer) is a
BRIDGE_STEP_REL: float = BRIDGE_REL_LO  # depth discontinuity (a lead car against what is behind it): never bridged, the unseen area stays empty.
# 0.10 put the hillside stripes back (clip_015 t160 stripe 0.0904 > 0.02); 0.4 (the 'one surface' bound above) gives 0.0071 and 0 px smear in the S1 box test
DOME_SPLAT_MAX_RADIUS_PX: int = 3  # the sky dome (>= 0.9 x SKY_DOME_M) is smooth, so it may use bigger splats and stay gap-free

__all__ = [
    "limit_elevated_foot",
    "source_neighbours",
    "merged_neighbours",
    "inpaint_sky",
    "bridge_disocclusions",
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
    "render_memory_far",
    "render_far",
    "render_round_splats",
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
                   min_height_m: float = FADE_MIN_HEIGHT_M, core_deg: float = FADE_CORE_DEG,
                   lateral_max_radius_m: float = FADE_LATERAL_MAX_RADIUS_M) -> np.ndarray:
    """Per-point alpha in [floor, 1]: how much a point blocks the chase camera's line of sight to the ego / the road ahead.

    For each target T (ego frame) the ray runs camera -> T. A point strictly between the camera and T gets alpha = ``floor`` inside the
    CORE (distance to the ray <= t * tan(core_deg), t = distance along the ray) and rises smoothly (smoothstep) to 1 at the cone EDGE,
    radius clip(t * tan(half_angle_deg), min_radius_m, max_radius_m); the edge never reaches farther than ``max_radius_m`` (centre-line
    targets) or ``lateral_max_radius_m`` (the lane-edge targets, |x| > 0.5 m), and the core never farther than 0.85 of the edge. v7: a
    plateau (the v3-v6 profile was ~0 only ON the ray, 1 at 5 m: walls inside that disc faded and the ceiling next to the ray stayed
    half opaque). Alpha is the minimum over targets. Points off every cone, beyond a target, or lower than ``min_height_m`` (the road)
    keep alpha 1. Smooth, never a hard delete."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    a = np.ones(p.shape[0], np.float64)
    if p.shape[0] == 0:
        return a.astype(np.float32)
    c = np.asarray(chase.pos, np.float64)
    tan_e = math.tan(math.radians(float(half_angle_deg)))
    tan_c = math.tan(math.radians(float(core_deg)))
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
        cap = float(max_radius_m) if abs(float(tgt[0])) <= 0.5 else float(lateral_max_radius_m)
        edge = np.clip(t * tan_e, float(min_radius_m), cap)
        core = np.minimum(t * tan_c, 0.85 * edge)
        x = np.clip((perp - core) / np.maximum(edge - core, 1e-6), 0.0, 1.0)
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


def source_neighbours(view) -> np.ndarray:
    """v5: for every point ``rv_far_view.unproject_unbounded(view)`` returns (same order), the indices of its source-grid neighbours:
    (N, 4) int32 = [next row, previous row, next column, previous column] (a stride-``view.stride`` step), -1 where that pixel is not a point.
    These are the *real* neighbours the splat footprint must reach (``render_far(neighbours=...)``)."""
    d = np.asarray(view.depth_m)
    h, w = d.shape
    s = int(view.stride)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    if view.keep_mask is not None:
        valid &= np.asarray(view.keep_mask, bool)
    if s > 1:
        grid = np.zeros((h, w), bool)
        grid[::s, ::s] = True
        valid &= grid
    ys, xs = np.nonzero(valid)
    n = ys.size
    ids = np.full((h + 2 * s, w + 2 * s), -1, np.int32)
    ids[ys + s, xs + s] = np.arange(n, dtype=np.int32)
    return np.stack([ids[ys + 2 * s, xs + s], ids[ys, xs + s], ids[ys + s, xs + 2 * s], ids[ys + s, xs]], axis=1)


def merged_neighbours(items) -> np.ndarray:
    """v5: the neighbour table for ``rv_far_view.merge_cameras(items)`` (budget None: nothing thinned): same camera order, ego-body points cut,
    indices remapped into the merged cloud. Costs one extra unproject per camera."""
    order = {c: k for k, c in enumerate(_F.RV_FAR_RIG)}
    out, off = [], 0
    for cid, frame, _tf in sorted(items, key=lambda it: order[it[0]]):
        nb = source_neighbours(frame)
        p, _c, _f = _F.unproject_unbounded(frame)
        body = _F.outside_ego_body(p)
        if not body.any():
            continue
        newi = np.cumsum(body).astype(np.int32) - 1
        nb = nb[body]
        ok = nb >= 0
        nb = np.where(ok & body[np.where(ok, nb, 0)], newi[np.where(ok, nb, 0)], -1)
        out.append(np.where(nb >= 0, nb + off, -1).astype(np.int32))
        off += int(body.sum())
    return np.concatenate(out) if out else np.empty((0, 4), np.int32)


def source_depth(view) -> np.ndarray:
    """hatch bridge: planar source depth (m) of every point ``rv_far_view.unproject_unbounded(view)`` returns (same order, float64)."""
    d = np.asarray(view.depth_m)
    h, w = d.shape
    s = int(view.stride)
    with np.errstate(invalid="ignore"):
        valid = np.isfinite(d) & (d > 0.0)
    if view.keep_mask is not None:
        valid &= np.asarray(view.keep_mask, bool)
    if s > 1:
        grid = np.zeros((h, w), bool)
        grid[::s, ::s] = True
        valid &= grid
    return d[valid].astype(np.float64)


def merged_source_depth(items) -> np.ndarray:
    """hatch bridge: planar source depth of the merged cloud (same order and ego-body cut as ``merged_neighbours``; budget None)."""
    order = {c: k for k, c in enumerate(_F.RV_FAR_RIG)}
    out = []
    for _cid, frame, _tf in sorted(items, key=lambda it: order[it[0]]):
        p, _c, _f = _F.unproject_unbounded(frame)
        body = _F.outside_ego_body(p)
        if body.any():
            out.append(source_depth(frame)[body])
    return np.concatenate(out) if out else np.empty((0,), np.float64)


_RECT_WRITE_CHUNK: int = 1 << 20  # render_gap_rects builds at most ~this many (point, row, col) writes at a time (~80 MB of int64 temporaries)


def _rect_writes(y0, y1, x0, x1):
    """Per-point inclusive integer rectangles -> flat (point index, row, col) writes."""
    hh = np.maximum(y1 - y0 + 1, 0)
    ww = np.maximum(x1 - x0 + 1, 0)
    cnt = hh * ww
    tot = int(cnt.sum())
    if tot == 0:
        e = np.empty(0, np.int64)
        return e, e, e
    src = np.repeat(np.arange(y0.size), cnt)
    start = np.cumsum(cnt) - cnt
    k = np.arange(tot) - np.repeat(start, cnt)
    w = ww[src]
    return src, y0[src] + k // w, x0[src] + k % w


def render_gap_rects(pts, cols, foot0, nbr, chase: CameraPose, sel, *, labels=None):
    """v5 elevated splats that fill exactly to the next *source* row / column. Every selected point covers the screen rectangle that reaches
    half way to its projected source neighbour in each of the four directions, so neighbouring rectangles tile with no gap and no overlap
    (a hillside seen at a grazing angle is contiguous, a wall close to the camera is its true pixel grid). A neighbour is bridged only while
    it is the same surface: ``c = clip((HI - d / foot) / (HI - LO), 0, 1)`` with d the 3-D distance to the neighbour and foot the larger
    source footprint. c = 1 bridges fully; 0 < c < 1 is drawn as a soft strip of alpha c (blended over the background, never over a
    drawn pixel); c = 0 (a depth edge) leaves the gap, the point is a ``ROW_GAP_MIN_RADIUS_PX`` dot. Returns (rgb, depth, observed, label,
    height, soft_rgb, soft_depth, soft_alpha) for the full frame; the caller composites (nearest wins)."""
    h, w = int(chase.height), int(chase.width)
    sel = np.asarray(sel, np.int64)
    c = (pts - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    zc = c[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = chase.cx + chase.fx * c[:, 0] / zc
        v = chase.cy - chase.fy * c[:, 1] / zc
    ok_all = np.isfinite(u) & np.isfinite(v) & (zc > chase.near_m)
    n = sel.size
    vs, us, zs = v[sel], u[sel], zc[sel]
    ext = {k: np.zeros(n) for k in ("up", "dn", "lf", "rt")}
    sext = {k: np.zeros(n) for k in ext}
    salpha = {k: np.zeros(n) for k in ext}
    lim = float(ROW_GAP_MAX_PX)
    for k in range(4):
        j = nbr[sel, k]
        jj = np.where(j >= 0, j, 0)
        okj = (j >= 0) & ok_all[jj] & ok_all[sel]
        d3 = np.linalg.norm(pts[jj] - pts[sel], axis=1)
        sc = np.maximum(np.maximum(foot0[sel], foot0[jj]), 1e-6)
        cn = np.where(okj, np.clip((ROW_GAP_CONNECT_HI - d3 / sc) / (ROW_GAP_CONNECT_HI - ROW_GAP_CONNECT_LO), 0.0, 1.0), 0.0)
        dv = np.where(okj, v[jj] - vs, 0.0)
        du = np.where(okj, u[jj] - us, 0.0)
        full = cn >= 0.999
        part = (cn > 0.0) & ~full
        for name, delta, neg in (("up", dv, True), ("dn", dv, False), ("lf", du, True), ("rt", du, False)):
            side = (delta < 0) if neg else (delta > 0)
            half = 0.5 * np.minimum(np.abs(delta), lim)
            ext[name] = np.maximum(ext[name], np.where(full & side, half, 0.0))
            soft = np.where(part & side, half, 0.0)
            better = soft > sext[name]
            sext[name] = np.where(better, soft, sext[name])
            salpha[name] = np.where(better, cn, salpha[name])
    rmin = float(ROW_GAP_MIN_RADIUS_PX)
    fy_, fx_ = np.floor(vs), np.floor(us)
    top = np.minimum(np.ceil(vs - np.maximum(ext["up"], rmin) - 0.5), fy_).astype(np.int64)
    bot = np.maximum(np.floor(vs + np.maximum(ext["dn"], rmin) - 0.5), fy_).astype(np.int64)
    lef = np.minimum(np.ceil(us - np.maximum(ext["lf"], rmin) - 0.5), fx_).astype(np.int64)
    rig = np.maximum(np.floor(us + np.maximum(ext["rt"], rmin) - 0.5), fx_).astype(np.int64)
    bg = np.asarray(_F.UNKNOWN_RGB, np.uint8)

    def paint(y0, y1, x0, x1, order_z):
        """Yield (point idx, row, col) writes in paint order (farthest first, ties by point index, nearest written last), in chunks of at most
        ~_RECT_WRITE_CHUNK rectangle pixels: the writes of all points at once were 1-4 GB (clip_015 t060: 13 M+ writes of int64 temporaries)."""
        cnt = np.maximum(y1 - y0 + 1, 0) * np.maximum(x1 - x0 + 1, 0)
        order = np.lexsort((np.arange(cnt.size), -order_z))
        cum = np.cumsum(cnt[order])
        a = 0
        while a < order.size:
            b = int(np.searchsorted(cum, (cum[a - 1] if a else 0) + int(_RECT_WRITE_CHUNK), side="right"))
            b = max(b, a + 1)
            idx = order[a:b]
            a = b
            ps, ys, xs = _rect_writes(y0[idx], y1[idx], x0[idx], x1[idx])
            if ps.size == 0:
                continue
            ps = idx[ps]
            keep = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
            if keep.any():
                yield ps[keep], ys[keep], xs[keep]

    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = bg
    out_depth = np.zeros((h, w), np.float32)
    out_obs = np.zeros((h, w), bool)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    out_hgt = np.zeros((h, w), np.float32)
    cols_u8 = np.asarray(cols, np.uint8)
    labels_flat = None if out_lab is None else np.asarray(labels).reshape(-1)
    for ps, ys, xs in paint(top, bot, lef, rig, zs):
        gi = sel[ps]
        out_rgb[ys, xs] = cols_u8[gi]
        out_depth[ys, xs] = zs[ps].astype(np.float32)
        out_obs[ys, xs] = True
        if out_lab is not None:
            out_lab[ys, xs] = labels_flat[gi].astype(np.int32)
        out_hgt[ys, xs] = pts[gi, 2].astype(np.float32)
    s_rgb = np.zeros((h, w, 3), np.float32)
    s_dep = np.zeros((h, w), np.float32)
    s_alp = np.zeros((h, w), np.float32)
    strips = (  # soft strips just beyond the core rectangle, in the direction of a partly connected neighbour
        ("up", lambda e: (np.ceil(vs - e - 0.5).astype(np.int64), top - 1, lef, rig)),
        ("dn", lambda e: (bot + 1, np.floor(vs + e - 0.5).astype(np.int64), lef, rig)),
        ("lf", lambda e: (top, bot, np.ceil(us - e - 0.5).astype(np.int64), lef - 1)),
        ("rt", lambda e: (top, bot, rig + 1, np.floor(us + e - 0.5).astype(np.int64))),
    )
    for name, geo in strips:
        e = sext[name]
        if not (e > 0).any():
            continue
        y0, y1, x0, x1 = geo(e)
        on = e > 0
        y0, y1, x0, x1 = (np.where(on, a, 1) for a in (y0, y1, x0, x1))  # empty ranges where there is no soft neighbour
        y1 = np.where(on, y1, y0 - 1)
        for ps, ys, xs in paint(y0, y1, x0, x1, zs):
            gi = sel[ps]
            s_rgb[ys, xs] = cols_u8[gi]
            s_dep[ys, xs] = zs[ps]
            s_alp[ys, xs] = salpha[name][ps]
    return out_rgb, out_depth, out_obs, out_lab, out_hgt, s_rgb, s_dep, s_alp


def inpaint_sky(sc, chase: CameraPose, *, reach_h: int = SKY_INPAINT_REACH_H_PX, reach_v: int = SKY_INPAINT_REACH_V_PX,
                dome_m: float = SKY_DOME_M):
    """v5: fill an empty pixel with the nearest sky colour (of its own row) only when it lies inside the sky-ray footprint: above the horizon
    row, the nearest drawn pixel to its left AND to its right is dome (each within ``reach_h`` px) and the nearest drawn pixel above it is
    dome (within ``reach_v`` px). A pixel with no dome beside / above it (above the dome, an open notch, a tunnel ceiling, the band
    under the dome) is never filled. Filled pixels get depth ``SKY_INPAINT_DEPTH_M``."""
    obs = np.asarray(sc.observed, bool)
    dep = np.asarray(sc.depth_m)
    H, W = obs.shape
    dome = obs & (dep >= 0.9 * dome_m)
    if not dome.any():
        return sc
    row = np.arange(H)[:, None] * np.ones((1, W), np.int64)
    col = np.arange(W)[None, :] * np.ones((H, 1), np.int64)
    big = 10 * (H + W)
    lo_c = np.maximum.accumulate(np.where(obs, col, -big), axis=1)  # nearest drawn px to the left (incl. itself)
    hi_c = np.minimum.accumulate(np.where(obs, col, big)[:, ::-1], axis=1)[:, ::-1]
    up_r = np.maximum.accumulate(np.where(obs, row, -big), axis=0)
    lo_x = np.clip(lo_c, 0, W - 1)
    hi_x = np.clip(hi_c, 0, W - 1)
    up_y = np.clip(up_r, 0, H - 1)
    rr = np.arange(H)[:, None]
    left_dome = (lo_c >= 0) & dome[rr, lo_x] & (col - lo_c <= reach_h)
    right_dome = (hi_c < W) & dome[rr, hi_x] & (hi_c - col <= reach_h)
    up_dome = (up_r >= 0) & dome[up_y, col] & (row - up_r <= reach_v)
    cand = ~obs & left_dome & right_dome & up_dome & (row < _F.horizon_v(chase))
    if not cand.any():
        return sc
    y, x = np.nonzero(cand)
    # the nearest sky seeds of the row: mean colour of the dome pixels within +-SKY_INPAINT_SEED_PX of the pixel (a single neighbour is noisy: haze, cloud)
    k = int(SKY_INPAINT_SEED_PX)
    rgbf = np.asarray(sc.rgb, np.float64)
    wgt = np.pad(dome.astype(np.float64), ((0, 0), (k + 1, k)))
    cw = np.cumsum(wgt, axis=1)
    sw = cw[:, 2 * k + 1:] - cw[:, :W]
    mean = np.zeros((H, W, 3))
    for c in range(3):
        vv = np.pad(np.where(dome, rgbf[..., c], 0.0), ((0, 0), (k + 1, k)))
        cv = np.cumsum(vv, axis=1)
        mean[..., c] = (cv[:, 2 * k + 1:] - cv[:, :W]) / np.maximum(sw, 1e-9)
    near = np.where(x - lo_c[y, x] <= hi_c[y, x] - x, lo_c[y, x], hi_c[y, x])
    rgb = np.asarray(sc.rgb).copy()
    nd = dep.copy()
    rgb[y, x] = np.where((sw[y, x] > 0)[:, None], np.rint(mean[y, x]), rgb[y, near]).astype(np.uint8)
    nd[y, x] = SKY_INPAINT_DEPTH_M
    return _F.SplatRender(rgb, nd.astype(dep.dtype), obs | cand, sc.label, sc.point_count, sc.height_m)


def _step_veto(obs, surf, depth) -> np.ndarray:
    """rv-splats: empty pixels on a run (vertical OR horizontal) whose two drawn ends differ in depth by more than
    max(BRIDGE_STEP_ABS_M, BRIDGE_STEP_REL x the nearer end): the area a nearer object (a lead car) hides. Never bridged on either axis."""
    H, W = obs.shape
    veto = np.zeros((H, W), bool)
    big = 10 * (H + W)
    for axis in (0, 1):
        o = obs if axis == 0 else obs.T
        sf = surf if axis == 0 else surf.T
        dep = (depth if axis == 0 else depth.T).astype(np.float64)
        n0 = o.shape[0]
        pos = np.arange(n0)[:, None] * np.ones((1, o.shape[1]), np.int64)
        prv = np.maximum.accumulate(np.where(o, pos, -big), axis=0)
        nxt = np.minimum.accumulate(np.where(o, pos, big)[::-1], axis=0)[::-1]
        y, x = np.nonzero(~o & (prv >= 0) & (nxt < n0))
        a, b = prv[y, x], nxt[y, x]
        ok = sf[a, x] & sf[b, x]
        y, x, a, b = y[ok], x[ok], a[ok], b[ok]
        da, db = dep[a, x], dep[b, x]
        jump = np.abs(da - db) > np.maximum(BRIDGE_STEP_ABS_M, BRIDGE_STEP_REL * np.minimum(da, db))
        if axis == 0:
            veto[y[jump], x[jump]] = True
        else:
            veto[x[jump], y[jump]] = True
    return veto


def bridge_disocclusions(rgb, depth, obs, hgt, *, dome_m: float = SKY_DOME_M, ground_z_m: float = ELEV_GROUND_Z_M):
    """v5: terrain that no camera saw (a terrace top behind a rim, the lee of a bank) leaves empty runs between two *elevated* surfaces in
    a chase column / row. Such a run is neither a source row gap nor a stretched splat; it is softly bridged: the colour is the linear blend
    of the two sides (no single colour is dragged across it, so no streaks), the alpha is 1 for runs <= ``BRIDGE_FULL_PX`` and fades to 0 at
    ``BRIDGE_MAX_PX``, and 0 when the two sides are at very different ranges (``BRIDGE_REL_*``: an object edge against what is behind it).
    Ground, dome and empty-on-one-side runs are never bridged. Vertical runs first, then horizontal. Returns new (rgb, depth, observed, height)."""
    H, W = obs.shape
    elev = obs & (hgt >= ground_z_m) & (depth > 0) & (depth < 0.9 * dome_m)
    surf = obs & (depth > 0) & (depth < 0.9 * dome_m)  # any drawn surface that is not the dome
    bg = np.asarray(_F.UNKNOWN_RGB, np.float64)
    o_rgb = rgb.astype(np.float64)
    out_rgb, out_dep, out_obs, out_hgt = o_rgb.copy(), depth.copy(), obs.copy(), hgt.copy()
    big = 10 * (H + W)
    veto = _step_veto(obs, surf, depth)  # rv-splats: never fill across a depth jump (the area behind a lead car stays empty)
    for axis in (0, 1):
        e = elev if axis == 0 else elev.T
        sf = surf if axis == 0 else surf.T
        o = obs if axis == 0 else obs.T
        n0 = e.shape[0]
        pos = np.arange(n0)[:, None] * np.ones((1, e.shape[1]), np.int64)
        prv = np.maximum.accumulate(np.where(o, pos, -big), axis=0)
        nxt = np.minimum.accumulate(np.where(o, pos, big)[::-1], axis=0)[::-1]
        cand = ~o & (prv >= 0) & (nxt < n0) & ~(veto if axis == 0 else veto.T)
        y, x = np.nonzero(cand)
        a, b = prv[y, x], nxt[y, x]
        okb = sf[a, x] & sf[b, x] & (e[a, x] | e[b, x] | (b - a - 1 <= BRIDGE_FULL_PX))  # ground on both sides: only a pinhole-sized run (below)
        y, x, a, b = y[okb], x[okb], a[okb], b[okb]
        if y.size == 0:
            continue
        g = b - a - 1
        da = (depth if axis == 0 else depth.T)[a, x].astype(np.float64)
        db = (depth if axis == 0 else depth.T)[b, x].astype(np.float64)
        rel = np.abs(da - db) / np.minimum(da, db)
        al_rel = np.where(rel <= BRIDGE_REL_HI, 1.0, np.clip(1.0 - (1.0 - BRIDGE_EDGE_ALPHA) * (rel - BRIDGE_REL_HI) / (BRIDGE_REL_EDGE - BRIDGE_REL_HI), 0.0, 1.0))
        al_rel = np.where(rel > BRIDGE_REL_EDGE, np.clip(BRIDGE_EDGE_ALPHA * (BRIDGE_REL_END - rel) / (BRIDGE_REL_END - BRIDGE_REL_EDGE), 0.0, BRIDGE_EDGE_ALPHA), al_rel)
        mx = np.where(rel > BRIDGE_REL_HI, BRIDGE_EDGE_MAX_PX, BRIDGE_MAX_PX)  # a depth step is bridged over short runs only (a long one would be a streak)
        al = al_rel * np.clip((mx - g) / (mx - float(BRIDGE_FULL_PX)), 0.0, 1.0)
        grd = ~(e[a, x] & e[b, x])  # a run with the ground on either side is bridged only when it is small and the two sides are one surface
        al = np.where(grd, np.where((g <= BRIDGE_FULL_PX) & (rel <= BRIDGE_REL_LO), 1.0, 0.0), al)
        keep = al > 0.02
        y, x, a, b, g, al, da, db, rel = y[keep], x[keep], a[keep], b[keep], g[keep], al[keep], da[keep], db[keep], rel[keep]
        t = (y - a) / (b - a).astype(np.float64)
        ca = (o_rgb if axis == 0 else o_rgb.transpose(1, 0, 2))[a, x]
        cb = (o_rgb if axis == 0 else o_rgb.transpose(1, 0, 2))[b, x]
        col = (1.0 - t)[:, None] * ca + t[:, None] * cb
        wf = np.clip((rel - BRIDGE_REL_LO) / (BRIDGE_REL_HI - BRIDGE_REL_LO), 0.0, 1.0)[:, None]  # a depth step: the farther surface continues behind the nearer rim, never the rim itself
        col = (1.0 - wf) * col + wf * np.where((da >= db)[:, None], ca, cb)
        ha = (hgt if axis == 0 else hgt.T)[a, x]
        hb = (hgt if axis == 0 else hgt.T)[b, x]
        yy, xx = (y, x) if axis == 0 else (x, y)
        free = ~out_obs[yy, xx] & (np.abs(out_rgb[yy, xx] - bg[None, :]).max(axis=1) < 1.0)
        yy, xx, col, al, da, db, ha, hb = yy[free], xx[free], col[free], al[free], da[free], db[free], ha[free], hb[free]
        # every column (row) is bridged on its own, so smooth the fill colour ACROSS the runs (box filter over filled pixels only): no streaks
        fw = np.zeros((H, W))
        fc = np.zeros((H, W, 3))
        fw[yy, xx] = 1.0
        fc[yy, xx] = col
        k = int(BRIDGE_SMOOTH_PX) // 2
        ax = 1 if axis == 0 else 0
        pad = [(0, 0), (0, 0)]
        pad[ax] = (k + 1, k)
        n_ax = W if axis == 0 else H
        cw = np.cumsum(np.pad(fw, pad), axis=ax)
        sw = np.take(cw, np.arange(2 * k + 1, 2 * k + 1 + n_ax), axis=ax) - np.take(cw, np.arange(0, n_ax), axis=ax)
        sw_f = sw[yy, xx]
        sm = np.empty_like(col)
        for c3 in range(3):
            cc = np.cumsum(np.pad(fc[..., c3], pad), axis=ax)
            sc3 = np.take(cc, np.arange(2 * k + 1, 2 * k + 1 + n_ax), axis=ax) - np.take(cc, np.arange(0, n_ax), axis=ax)
            sm[:, c3] = sc3[yy, xx] / np.maximum(sw_f, 1e-9)
        col = al[:, None] * sm + (1.0 - al[:, None]) * bg[None, :]
        out_rgb[yy, xx] = col
        out_dep[yy, xx] = np.maximum(da, db)
        out_hgt[yy, xx] = np.minimum(ha, hb)
        out_obs[yy, xx] = al >= 0.1
    return np.clip(np.rint(out_rgb), 0, 255).astype(np.uint8), out_dep.astype(depth.dtype), out_obs, out_hgt.astype(hgt.dtype)


FADE_LEVELS: int = 12  # alpha is quantised to this many layers for the composite


ROUND_SPLAT_DEPTH_REL: float = 0.03  # rv-splats: splat pixels within this x the front depth (+ ROUND_SPLAT_DEPTH_ABS_M) of a pixel are one surface and blend
ROUND_SPLAT_DEPTH_ABS_M: float = 0.15
ROUND_SPLAT_CHUNK: int = 6_000_000  # max (point, pixel) writes per chunk: bounds the memory of a 2 M point frame


HATCH_BRIDGE_TAU: float = 0.35  # plane test: a pair's inverse-depth step may differ from its neighbours' steps by this fraction ...
HATCH_BRIDGE_EPS: float = 0.01  # ... plus this fraction of the pair's inverse depth (a fronto-parallel wall has ~0 steps)
HATCH_BRIDGE_MAX_SPAN_PX: float = 24.0  # never bridge a pair whose chase-view spacing is wider than this (largest same-plane gap seen on clip015: 34 px, one 103 px outlier)
HATCH_BRIDGE_MAX_POINTS: int = 16  # inserted points per pair


def hatch_bridge_points(pts: np.ndarray, cols: np.ndarray, foot: np.ndarray, depth_m: np.ndarray, neighbours: np.ndarray, chase: CameraPose, *,
                        size_px: float, solid: np.ndarray | None = None, labels: np.ndarray | None = None):
    """Elongated same-surface bridge for the round-splat path (hatch lines on grazing ground).

    ``foot`` is the (already limited) footprint the round splats are drawn with, ``depth_m`` the planar source-camera depth of every point,
    ``neighbours`` the (N, 4) source-grid table (next row, previous row, next column, previous column; -1 = none). For every 4-neighbour source
    pair whose two round splats do not touch in the chase view (centre spacing > mean diameter + 1 px) and whose spacing is <= HATCH_BRIDGE_MAX_SPAN_PX,
    the pair is bridged iff both are one locally planar surface: for any plane 1/z is affine in the pixel, so the pair's inverse-depth step must match the
    steps on its two outer sides (|d - ref| <= TAU * max(|d|, |ref|) + EPS * 1/z, every outer side that exists must agree, at least one must exist).
    A depth edge (an occluder against what is behind it) breaks that, so nothing is ever drawn across a depth jump. Inserted points are linear
    interpolations of position and colour, with the smaller of the two feet. Source points are never moved. Returns (pts, cols, foot, labels|None).
    Only valid when nothing was thinned (same restriction as ``neighbours``)."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    n = p.shape[0]
    empty = (np.empty((0, 3)), np.empty((0, 3), np.uint8), np.empty((0,)), None if labels is None else np.empty((0,), np.asarray(labels).dtype))
    if n == 0:
        return empty
    nb = np.asarray(neighbours)
    d = np.asarray(depth_m, np.float64).reshape(-1)
    if nb.shape != (n, 4) or d.shape[0] != n:
        raise ValueError(f"neighbours {nb.shape} / depth {d.shape} / pts {p.shape} mismatch")
    f = np.asarray(foot, np.float64).reshape(-1)
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    z = c[:, 2]
    rmax = float(_F.RV_FAR_MAX_SPLAT_RADIUS_PX)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = chase.cx + chase.fx * c[:, 0] / z
        v = chase.cy - chase.fy * c[:, 1] / z
        diam = np.maximum(float(size_px), np.minimum(chase.fy * f / z, 2.0 * rmax))
        inv = np.where(np.isfinite(d) & (d > 0.0), 1.0 / d, np.nan)
        vis = np.isfinite(u) & np.isfinite(v) & np.isfinite(f) & (z > chase.near_m) & (u > -rmax) & (u < chase.width + rmax) & (v > -rmax) & (v < chase.height + rmax)
    if solid is not None:
        vis &= np.asarray(solid, bool)
    cols_u = np.asarray(cols, np.uint8).reshape(-1, 3)
    lab = None if labels is None else np.asarray(labels).reshape(-1)
    P, C, Fo, L = [], [], [], []
    for nxt, prv in ((0, 1), (2, 3)):  # each pair once: (point, its next row) and (point, its next column)
        ia = np.nonzero(vis & (nb[:, nxt] >= 0))[0]
        ib = nb[ia, nxt].astype(np.int64)
        keep = vis[ib]
        ia, ib = ia[keep], ib[keep]
        if ia.size == 0:
            continue
        sp = np.hypot(u[ia] - u[ib], v[ia] - v[ib])
        mean_d = 0.5 * (diam[ia] + diam[ib])
        sel = (sp > mean_d + 1.0) & (sp <= HATCH_BRIDGE_MAX_SPAN_PX)
        ia, ib, sp, mean_d = ia[sel], ib[sel], sp[sel], mean_d[sel]
        if ia.size == 0:
            continue
        ip = nb[ia, prv].astype(np.int64)  # outer neighbour on a's side
        iq = nb[ib, nxt].astype(np.int64)  # outer neighbour on b's side
        wa, wb = inv[ia], inv[ib]
        with np.errstate(invalid="ignore"):
            dw = wb - wa
            refp = np.where(ip >= 0, wa - inv[np.maximum(ip, 0)], np.nan)
            refn = np.where(iq >= 0, inv[np.maximum(iq, 0)] - wb, np.nan)
            fp, fn = np.isfinite(refp), np.isfinite(refn)
            tol = HATCH_BRIDGE_EPS * np.fmin(wa, wb)

            def agrees(ref):
                return np.abs(dw - ref) <= HATCH_BRIDGE_TAU * np.fmax(np.abs(dw), np.abs(ref)) + tol

            same = np.isfinite(dw) & (fp | fn) & (agrees(refp) | ~fp) & (agrees(refn) | ~fn)
        ia, ib, sp, mean_d = ia[same], ib[same], sp[same], mean_d[same]
        if ia.size == 0:
            continue
        m = np.clip(np.ceil(sp / np.maximum(mean_d, float(size_px))).astype(np.int64) - 1, 1, HATCH_BRIDGE_MAX_POINTS)
        for k in range(1, HATCH_BRIDGE_MAX_POINTS + 1):
            t_sel = m >= k
            if not t_sel.any():
                break
            a, b = ia[t_sel], ib[t_sel]
            t = (k / (m[t_sel] + 1.0))[:, None]
            P.append(p[a] + t * (p[b] - p[a]))
            C.append(np.rint(cols_u[a].astype(np.float64) + t * (cols_u[b].astype(np.float64) - cols_u[a])).astype(np.uint8))
            Fo.append(np.fmin(f[a], f[b]))
            if lab is not None:
                L.append(lab[a])
    if not P:
        return empty
    return np.concatenate(P), np.concatenate(C), np.concatenate(Fo), None if lab is None else np.concatenate(L)


def render_round_splats(pts: np.ndarray, cols: np.ndarray, foot: np.ndarray, chase: CameraPose, *, size_px: float,
                        labels: np.ndarray | None = None, max_radius_px: float | None = None):
    """rv-splats: round, soft-edged splats instead of square dots. A point covers a disc of diameter max(``size_px``, its footprint in
    px) (footprint capped at ``2 x max_radius_px``, default ``rv_far_view.RV_FAR_MAX_SPLAT_RADIUS_PX``), centred on its sub-pixel
    projection. Two passes: a z-buffer (front depth per pixel), then only splat pixels on the front surface (within
    ``ROUND_SPLAT_DEPTH_REL`` / ``_ABS_M``) blend their colour with a Gaussian weight (sigma = radius / 2): neighbouring splats of one
    surface merge, a far splat never bleeds over a nearer surface. Label / height come from the front-most point. Returns a SplatRender."""
    h, w = int(chase.height), int(chase.width)
    rmax = float(_F.RV_FAR_MAX_SPLAT_RADIUS_PX if max_radius_px is None else max_radius_px)
    out_rgb = np.empty((h, w, 3), np.uint8)
    out_rgb[:] = np.asarray(_F.UNKNOWN_RGB, np.uint8)
    out_lab = np.full((h, w), -1, np.int32) if labels is not None else None
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if p.shape[0] == 0:
        return _F.SplatRender(out_rgb, np.zeros((h, w), np.float32), np.zeros((h, w), bool), out_lab, 0, np.zeros((h, w), np.float32))
    c = (p - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T
    zc = c[:, 2]
    f = np.asarray(foot, np.float64).reshape(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = np.all(np.isfinite(c), axis=1) & np.isfinite(f) & (zc > chase.near_m) & (zc <= chase.far_m)
        u = chase.cx + chase.fx * c[:, 0] / zc
        v = chase.cy - chase.fy * c[:, 1] / zc
        rad = 0.5 * np.maximum(float(size_px), np.minimum(chase.fy * f / zc, 2.0 * rmax))
    ok &= np.isfinite(u) & np.isfinite(v) & (u > -rmax - 1) & (u < w + rmax + 1) & (v > -rmax - 1) & (v < h + rmax + 1)
    idx = np.nonzero(ok)[0]
    u, v, zc, rad = u[idx], v[idx], zc[idx], rad[idx]
    kk = np.ceil(rad).astype(np.int64)
    zbuf = np.full(h * w, np.inf)

    def writes(sel, k):
        offs = np.arange(-k, k + 1, dtype=np.int64)
        dy, dx = (a.reshape(-1) for a in np.meshgrid(offs, offs, indexing="ij"))
        px = np.floor(u[sel])[:, None].astype(np.int64) + dx[None, :]
        py = np.floor(v[sel])[:, None].astype(np.int64) + dy[None, :]
        d2 = (px + 0.5 - u[sel, None]) ** 2 + (py + 0.5 - v[sel, None]) ** 2
        r = rad[sel, None]
        keep = ((d2 <= r * r) | ((dx == 0) & (dy == 0))[None, :]) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
        src = np.broadcast_to(sel[:, None], keep.shape)[keep]
        sig = np.maximum(0.5 * rad[sel], 0.35)
        wt = np.exp(-0.5 * d2[keep] / sig[np.nonzero(keep)[0]] ** 2)
        return src, (py * w + px)[keep], wt

    def chunks():
        for k in np.unique(kk):
            sel_all = np.nonzero(kk == k)[0]
            step = max(1, ROUND_SPLAT_CHUNK // (2 * int(k) + 1) ** 2)
            for s0 in range(0, sel_all.size, step):
                yield writes(sel_all[s0:s0 + step], int(k))

    for src, flat, _wt in chunks():
        np.minimum.at(zbuf, flat, zc[src])
    acc = np.zeros((h * w, 3))
    wsum = np.zeros(h * w)
    cc = np.asarray(cols, np.uint8).reshape(-1, 3)[idx].astype(np.float64)
    best = np.full(h * w, -1, np.int64)
    for src, flat, wt in chunks():
        zf = zbuf[flat]
        front = zc[src] <= zf * (1.0 + ROUND_SPLAT_DEPTH_REL) + ROUND_SPLAT_DEPTH_ABS_M
        src, flat, wt = src[front], flat[front], wt[front]
        wsum += np.bincount(flat, wt, minlength=h * w)
        for ch in range(3):
            acc[:, ch] += np.bincount(flat, wt * cc[src, ch], minlength=h * w)
        top = zc[src] == zbuf[flat]
        best[flat[top]] = src[top]
    obs = wsum > 0
    rgb = out_rgb.reshape(-1, 3)
    rgb[obs] = np.clip(np.rint(acc[obs] / wsum[obs, None]), 0, 255).astype(np.uint8)
    depth = np.where(obs, zbuf, 0.0).astype(np.float32)
    hgt = np.zeros(h * w, np.float32)
    has = best >= 0
    hgt[has] = p[idx[best[has]], 2].astype(np.float32)
    if out_lab is not None:
        out_lab.reshape(-1)[has] = np.asarray(labels).reshape(-1)[idx[best[has]]].astype(np.int32)
    return _F.SplatRender(rgb.reshape(h, w, 3), depth.reshape(h, w), obs.reshape(h, w), out_lab, int(idx.size), hgt.reshape(h, w))


def render_far(pts: np.ndarray, cols: np.ndarray, foot: np.ndarray, chase: CameraPose, *, labels: np.ndarray | None = None,
               fade: bool = True, limit_foot: bool = True, close_gaps: bool = False, neighbours: np.ndarray | None = None,
               sky_fill: bool = True, bridge_gaps: bool = True, splat_px: float | None = None, bridge_depth_m: np.ndarray | None = None):
    """``rv_far_view.render_splats`` for the opt-in far path: far splats limited to dots (limit_far_foot) and occluders faded
    (occluder_alpha). Opaque points render as usual; faded points are drawn in ``FADE_LEVELS`` alpha layers and blended over what
    is behind them (never over something nearer). ``close_gaps`` (opt-in, default off since v4): ``close_backdrop``. v4 also caps elevated
    splats (``limit_elevated_foot``).

    v5 ``neighbours`` (``source_neighbours`` / ``merged_neighbours``, (N, 4), optional): elevated points within ``FAR_FOOT_BEYOND_M`` are drawn
    by ``render_gap_rects`` (filled exactly to the next source row / column, soft alpha edge, depth edges left empty) instead of the capped
    square, so a hillside has no stripes. Without it the v4 capped splat is used. ``bridge_gaps`` (default on, only with ``neighbours``): ``bridge_disocclusions``, the soft alpha bridge over runs no camera saw between two elevated surfaces. ``sky_fill`` (default on): ``inpaint_sky``, empty pixels
    enclosed by dome take the nearest sky colour, nothing outside that footprint. Returns a SplatRender (labels / height from the opaque layer).

    rv-splats ``splat_px`` (default None = the path above, unchanged): every opaque point is drawn by ``render_round_splats`` with that
    minimum diameter (the gap rectangles and the disocclusion bridge are not used); faded points, sky inpaint as above.

    hatch bridge (default off): with ``splat_px``, ``neighbours`` and ``bridge_depth_m`` (planar source depth of every point, ``merged_source_depth``), opaque
    same-surface neighbour pairs whose round splats do not touch are bridged by inserted points (``hatch_bridge_points``). Never across a depth jump."""
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    cols = np.asarray(cols, np.uint8).reshape(-1, 3)
    foot = np.asarray(foot, np.float64)
    foot0 = foot
    zc = (pts - np.asarray(chase.pos, np.float64)[None, :]) @ chase.rotation_matrix().T[:, 2] if len(pts) else np.zeros(0)
    if limit_foot:
        foot = limit_far_foot(np.where(zc > 0.9 * SKY_DOME_M, foot * DOME_FOOT_GAIN, foot), pts, chase)
        foot = limit_elevated_foot(foot, pts, chase)
    alpha = occluder_alpha(pts, chase) if fade else np.ones(len(pts), np.float32)
    solid = alpha >= 0.999
    rect = np.zeros(len(pts), bool)
    if neighbours is not None and len(pts) and splat_px is None:
        nbr = np.asarray(neighbours)
        if nbr.shape != (len(pts), 4):
            raise ValueError(f"neighbours {nbr.shape} / pts {pts.shape} mismatch")
        rect = solid & np.isfinite(zc) & (zc > 0.0) & (zc <= FAR_FOOT_BEYOND_M) & (pts[:, 2] >= ELEV_GROUND_Z_M)
    plain = solid & ~rect
    if splat_px is None:
        base = _F.render_splats(pts[plain], cols[plain], foot[plain], chase, labels=None if labels is None else np.asarray(labels)[plain])
    else:
        bp, bc, bf = pts[plain], cols[plain], foot[plain]
        bl = None if labels is None else np.asarray(labels)[plain]
        if bridge_depth_m is not None and neighbours is not None and len(pts):
            ep, ec, ef, el = hatch_bridge_points(pts, cols, foot, bridge_depth_m, neighbours, chase, size_px=float(splat_px), solid=plain, labels=labels)
            if len(ep):
                bp, bc, bf = np.concatenate([bp, ep]), np.concatenate([bc, ec]), np.concatenate([bf, ef])
                bl = None if bl is None else np.concatenate([bl, el])
        base = render_round_splats(bp, bc, bf, chase, size_px=float(splat_px), labels=bl)
    if rect.any():
        r_rgb, r_dep, r_obs, r_lab, r_hgt, s_rgb, s_dep, s_alp = render_gap_rects(
            pts, cols, np.asarray(foot0, np.float64), nbr, chase, np.nonzero(rect)[0], labels=labels)
        take = r_obs & (~base.observed | (r_dep < base.depth_m))
        rgb0, dep0, obs0 = base.rgb.copy(), base.depth_m.copy(), base.observed.copy()
        lab0 = None if base.label is None else base.label.copy()
        hgt0 = base.height_m.copy()
        rgb0[take], dep0[take], obs0[take], hgt0[take] = r_rgb[take], r_dep[take], True, r_hgt[take]
        if lab0 is not None:
            lab0[take] = r_lab[take]
        soft = (s_alp > 0.02) & ~obs0  # soft edge: a partly connected neighbour fades in over the background, never over a drawn pixel
        if soft.any():
            a = s_alp[soft][:, None]
            rgb0[soft] = np.rint(a * s_rgb[soft] + (1.0 - a) * rgb0[soft].astype(np.float32)).astype(np.uint8)
            dep0[soft] = s_dep[soft]
            hgt0[soft] = ELEV_GROUND_Z_M  # soft strips come only from elevated points
            obs0[soft] = s_alp[soft] >= 0.1
        base = _F.SplatRender(rgb0, dep0, obs0, lab0, base.point_count + int(rect.sum()), hgt0)
    if close_gaps:
        base = close_backdrop(base, chase)
    if bridge_gaps and neighbours is not None and splat_px is None:
        b_rgb, b_dep, b_obs, b_hgt = bridge_disocclusions(base.rgb, base.depth_m, base.observed, base.height_m)
        base = _F.SplatRender(b_rgb, b_dep, b_obs, base.label, base.point_count, b_hgt)
    if solid.all():
        out = base
    else:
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
        out = _F.SplatRender(np.clip(np.rint(rgb), 0, 255).astype(np.uint8), depth, obs, base.label, n, base.height_m)
    return inpaint_sky(out, chase) if sky_fill else out


def render_memory_far(pts, rgb, foot, age_s, chase: CameraPose, observed: np.ndarray, *, fade: bool = True,
                      dilate_px: int = _F.MEMORY_DILATE_PX, voxel_m: float = _F.MEMORY_VOXEL_M, renderer=None):
    """v7: ``rv_far_view.render_memory`` with the occluder fade (the opt-in far path's memory layer).

    The fresh cloud is faded by ``render_far`` but the memory layer was drawn opaque (``occluder_alpha`` never saw its points), so a tunnel
    ceiling that lay between the chase camera and the ego, seen only on earlier ticks, was filled in at alpha 1. Here the memory points get
    the same ``occluder_alpha`` (points already in the chase frame, like ``render_memory``): solid points render as usual; faded ones are drawn
    in ``FADE_LEVELS`` alpha layers, most transparent first, blended over what the solid memory layer shows (never over something nearer).
    With nothing faded (or ``fade=False``) the result is ``render_memory`` exactly. ``label`` = age in ms, as in ``render_memory``.
    ``renderer`` goes to every ``render_memory`` call (rv-splats round splats; None = square tiles)."""
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    cols = np.asarray(rgb, np.uint8).reshape(-1, 3)
    ft = np.asarray(foot, np.float64).reshape(-1)
    age = np.asarray(age_s, np.float64).reshape(-1)
    alpha = occluder_alpha(p, chase) if (fade and len(p)) else np.ones(len(p), np.float32)
    solid = alpha >= 0.999
    base = _F.render_memory(p[solid], cols[solid], ft[solid], age[solid], chase, observed, dilate_px=dilate_px, voxel_m=voxel_m, renderer=renderer)
    if solid.all():
        return base
    rgbf = base.rgb.astype(np.float64)
    depth = base.depth_m.copy()
    obs = base.observed.copy()
    label = base.label.copy() if base.label is not None else np.zeros(obs.shape, np.int32)
    idx = np.nonzero(~solid)[0]
    lvl = np.clip(np.rint((alpha[idx] - FADE_ALPHA_FLOOR) / (1.0 - FADE_ALPHA_FLOOR) * (FADE_LEVELS - 1)).astype(np.int64), 0, FADE_LEVELS - 1)
    n = int(solid.sum())
    for k in range(FADE_LEVELS):
        sel = idx[lvl == k]
        if sel.size == 0:
            continue
        a_k = FADE_ALPHA_FLOOR + (1.0 - FADE_ALPHA_FLOOR) * k / (FADE_LEVELS - 1)
        lay = _F.render_memory(p[sel], cols[sel], ft[sel], age[sel], chase, observed, dilate_px=dilate_px, voxel_m=voxel_m, renderer=renderer)
        show = lay.observed & (~base.observed | (lay.depth_m < base.depth_m))
        rgbf[show] = a_k * lay.rgb[show].astype(np.float64) + (1.0 - a_k) * rgbf[show]
        new = show & ~obs
        depth[new] = lay.depth_m[new]
        label[new] = lay.label[new]
        obs |= show
        n += int(sel.size)
    return _F.SplatRender(np.clip(np.rint(rgbf), 0, 255).astype(np.uint8), depth, obs, label, n, base.height_m)


_far_to_cap = far_to_cap  # the flag argument above shadows the function name inside hires_depth_source
