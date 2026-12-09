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

from python.viz.reality_view_c import CameraPose

FAR_DEFAULT: bool = False  # opt-in: default output is the legacy behaviour
LEGACY_FAR_M: float = 120.0  # old net previews (rv_multicam_preview "v2": drop depth >= 120 m)
HEAD_FAR_CLASS_M: float = 250.0  # == python.train.depth_hires.FAR_CLASS_M (pinned by test)
NO_HIT_FRAC: float = 0.995  # a recorded pixel at the sensor far plane is "no hit": cap just inside it
U16_CM_MAX_M: float = 655.35
SKY_BLUE_DELTA: int = 0  # optional colour guard: a far-filled pixel with B - R >= 0 and B > SKY_BLUE_MIN is sky, not terrain
SKY_BLUE_MIN: int = 150  # tuned on clip_015 (rv_far_depth.md): sky leak 31% -> 7% of far pixels, legit far surface -4%
GROUND_MARGIN: float = 1.1

__all__ = [
    "FAR_DEFAULT",
    "GROUND_MARGIN",
    "HEAD_FAR_CLASS_M",
    "LEGACY_FAR_M",
    "depth_cap_m",
    "far_to_cap",
    "ground_range_cap",
    "hires_depth_source",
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
                       rgb: np.ndarray | None = None, near_margin_cells: float = 0.0, near_ring_m: float = 100.0,
                       sky_dome_m: float | None = None) -> np.ndarray:  # FAIL-FIRST STUB: new kwargs accepted, ignored
    """``depth_hires`` head output (metres + far logit, e.g. 48x64) -> planar depth (out_hw) with NaN = no point.

    Default (``far_to_cap=False``) is the legacy rule: far cells, sky and metres >= ``LEGACY_FAR_M`` are NaN.
    ``rgb`` (optional, RGB uint8 at ``out_hw``) only matters with ``far_to_cap``: a far-filled pixel whose colour is
    bright and not warm (B >= R, B > 150) is treated as sky (the net's sky mask is coarse, so far cells under a missed sky block
    would otherwise draw sky at the far range). Metric (<= cap) pixels are never touched by it.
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
    if rgb is not None:
        c = np.asarray(rgb)
        if c.shape != tuple(out_hw) + (3,):
            raise ValueError(f"rgb {c.shape} != {tuple(out_hw)} + (3,)")
        r, b = c[..., 0].astype(np.int32), c[..., 2].astype(np.int32)
        far_fill = far_up & ~((b - r >= SKY_BLUE_DELTA) & (b > SKY_BLUE_MIN))
    out, drawn = _far_to_cap(out, far_fill, sk, cap, gcap)
    if rgb is not None:
        out = np.where(far_up & ~drawn & ~sk, np.nan, out)  # a far cell that failed the guard is not drawn at all
    return np.where(sk | bad_up, np.nan, out).astype(np.float32)


SKY_DOME_M: float = 1000.0
FAR_SPLAT_MAX_RADIUS_PX: int = 1
DOME_SPLAT_MAX_RADIUS_PX: int = 3
FADE_ALPHA_FLOOR: float = 0.1
FADE_MIN_HEIGHT_M: float = 0.5
FADE_TARGETS = ((0.0, 0.0, 0.8), (0.0, 10.0, 1.0), (0.0, 25.0, 1.0), (0.0, 50.0, 1.0))


def limit_far_foot(foot, pts, chase, **kw):  # FAIL-FIRST STUB: identity
    return np.asarray(foot, np.float64)


def occluder_alpha(pts, chase, targets=FADE_TARGETS, **kw):  # FAIL-FIRST STUB: nothing fades
    return np.ones(np.asarray(pts).reshape(-1, 3).shape[0], np.float32)


def render_far(pts, cols, foot, chase, *, labels=None, fade=True, limit_foot=True):  # FAIL-FIRST STUB: plain render
    from python.viz import rv_far_view as _F

    return _F.render_splats(pts, cols, foot, chase, labels=labels)


_far_to_cap = far_to_cap  # the flag argument above shadows the function name inside hires_depth_source
