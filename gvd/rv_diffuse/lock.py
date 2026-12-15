"""Call-site lock: hold the LOCKED pixels, whatever mask the smoother was given (numpy + OpenCV only).

GVD ruling (9:24 AM CT, Dec 15): locked bit-exact = layers {1 observed, 3 memory, 4 sky}; free = {0 unfilled, 2 renderer hole fill (a true hole),
5 shadow}. Hole-region ACs are measured on layers {0, 2}. This module is the ONE place those sets are defined (drawn_mask, hole_mask); the zero-shot
runner, the judge and the RV hook (scripts/rv_far_preview.py) all call it, and a test pins LOCKED_LAYERS to data.tri_from_pair.

History (why it exists): RVSmoother.smooth locked only the tri-state's VALID px, and the runner's tri came from layer codes (VALID = layer 1 only, 0-9 % of
px), so a zero-shot model repainted ~90 % of a frame (beige mush) while the pair's drawn mask was 0.99. #361's strict default (d7da1f2) now copies VALID,
MEMORY and sky itself, so on the real model this lock is a belt-and-braces second line; it still does the work for stand-in smoothers and strict=False.
gvd/rv_diffuse/model.py is Redesigner's #361 code and is not edited.

modes:  hard (default)  out = where(lock, rv, out): locked px bit-exact, the model only fills the free px.
        off             no lock (comparison only; never used by the hook).
        (a "low" mode, project_lowband over the whole lock, failed its pre-registered bars and was removed.)

crops:  crop_plan / smooth_crops run the model only on padded, 64-snapped boxes around the {0,2} holes (docs/rv_diffuse_crop_prereg.md).
        Needs OpenCV (connected components): crop_plan raises RuntimeError without it.
"""
from __future__ import annotations

import numpy as np

try:  # OpenCV is already a dependency of the package (consistency.py); only used for connected components here
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

MODES = ("hard", "off")

# hole crops (docs/rv_diffuse_crop_prereg.md, fixed before any measurement)
CROP_PAD = 32        # px of context around each hole component, at the run resolution
CROP_SNAP = 64       # crop edges snapped outward to multiples of 64 (SDXS pad_multiple; a multiple of 8), then clipped to the frame
CROP_FULL_FRAC = 0.5  # summed crop area > 50 % of the frame -> run the full frame


LOCKED_LAYERS = (1, 3, 4)  # GVD ruling 9:24 AM CT: observed, memory, sky are restored bit-exact; 0 unfilled, 2 hole fill, 5 shadow stay free
FREE_HOLE_LAYERS = (0, 2)  # hole-region ACs are measured here


def drawn_mask(valid: np.ndarray | None = None, layers: dict | None = None, layer: np.ndarray | None = None) -> np.ndarray:
    """THE locked-pixel definition, shared by the zero-shot runner and the RV hook (GVD ruling 9:24 AM CT):
    locked = layer codes {1 observed, 3 memory, 4 sky}; free = {0 unfilled, 2 renderer hole fill, 5 shadow}.
    Pair path: pass the pair's `layer` codes. Render path: pass the layer masks dict (locked = observed | memory | sky).
    Only when neither is available does it fall back to valid > 0 (pairs without layer codes)."""
    if layer is not None:
        return np.isin(np.asarray(layer), LOCKED_LAYERS)
    if layers is not None:
        d = np.zeros(np.asarray(layers["observed"]).shape, bool)
        for k in ("observed", "memory", "sky"):
            d |= np.asarray(layers[k], bool)
        return d
    if valid is not None:
        return np.asarray(valid) > 0
    raise ValueError("drawn_mask needs layer, layers or valid")


def hole_mask(layer: np.ndarray | None = None, valid: np.ndarray | None = None) -> np.ndarray:
    """Hole-region px for the ACs: layer codes {0 unfilled, 2 hole fill}. Only when a pair has no layer codes: valid == 0 (the labelled fallback)."""
    if layer is not None:
        return np.isin(np.asarray(layer), FREE_HOLE_LAYERS)
    if valid is not None:
        return np.asarray(valid) == 0
    raise ValueError("hole_mask needs layer or valid")


def apply_lock(out: np.ndarray, rv: np.ndarray, lock: np.ndarray, mode: str = "hard") -> np.ndarray:
    """Composite the smoother output with rv on the lock mask. Returns uint8 HxWx3 (the same `out` object only when nothing changes)."""
    if mode not in MODES:
        raise ValueError(f"lock mode must be one of {MODES}, got {mode!r}")
    lock = np.asarray(lock, bool)
    if out.shape != rv.shape or lock.ndim != 2 or lock.shape != rv.shape[:2] or out.dtype != np.uint8 or rv.dtype != np.uint8:
        raise ValueError(f"out/rv must be same-shape HxWx3 uint8 and lock HxW, got {out.shape} {out.dtype} {rv.shape} {rv.dtype} {lock.shape}")
    if mode == "off" or not lock.any():
        return out
    return np.where(lock[..., None], rv, out)


def _components(hole: np.ndarray) -> list[tuple[int, int, int, int]]:
    """8-connected hole components -> bboxes (y0, y1, x0, x1), end exclusive."""
    n, _lab, st, _c = cv2.connectedComponentsWithStats(hole.astype(np.uint8), connectivity=8)
    return [(int(y), int(y + h), int(x), int(x + w)) for x, y, w, h, _a in st[1:n]]


def _touch(a, b) -> bool:
    return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]


def crop_plan(hole: np.ndarray, pad: int = CROP_PAD, snap: int = CROP_SNAP, full_frac: float = CROP_FULL_FRAC) -> dict:
    """Where to run the model (prereg rule). Returns {'mode': 'skip'|'crops'|'full', 'boxes': [(y0, y1, x0, x1)], 'area_frac'}.
    skip: no hole px. full: frame not /8, or summed box area > full_frac. crops: padded, snapped, merged boxes."""
    if cv2 is None:
        raise RuntimeError("crop_plan needs OpenCV (cv2) for the hole connected components; install opencv-python or run the full-frame path (crop_holes=False)")
    hole = np.asarray(hole, bool)
    H, W = hole.shape
    if not hole.any():
        return {"mode": "skip", "boxes": [], "area_frac": 0.0}
    if H % 8 or W % 8:
        return {"mode": "full", "boxes": [(0, H, 0, W)], "area_frac": 1.0, "reason": "frame not a multiple of 8"}
    boxes = [(max(0, (y0 - pad) // snap * snap), min(H, -(-(y1 + pad) // snap) * snap),
              max(0, (x0 - pad) // snap * snap), min(W, -(-(x1 + pad) // snap) * snap)) for y0, y1, x0, x1 in _components(hole)]
    merged = True
    while merged:  # overlap or touch (gap 0) -> union bbox, until stable
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _touch(boxes[i], boxes[j]):
                    a, b = boxes[i], boxes.pop(j)
                    boxes[i] = (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))
                    merged = True
                    break
            if merged:
                break
    area = sum((y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in boxes) / float(H * W)
    if area > full_frac:
        return {"mode": "full", "boxes": [(0, H, 0, W)], "area_frac": area}
    return {"mode": "crops", "boxes": sorted(boxes), "area_frac": area}


def smooth_crops(smooth_fn, rv: np.ndarray, tri: np.ndarray, hole: np.ndarray, **plan_kw) -> tuple[np.ndarray, dict]:
    """Run smooth_fn(rv_crop, tri_crop) -> uint8 crop only where crop_plan says, paste back into a copy of rv. No hole px -> no call, rv copy.
    The caller still applies the hard lock (apply_lock) on the full frame afterwards."""
    plan = crop_plan(hole, **plan_kw)
    if plan["mode"] == "skip":
        return rv.copy(), plan
    if plan["mode"] == "full":
        return smooth_fn(rv, tri), plan
    out = rv.copy()
    for y0, y1, x0, x1 in plan["boxes"]:
        out[y0:y1, x0:x1] = smooth_fn(np.ascontiguousarray(rv[y0:y1, x0:x1]), np.ascontiguousarray(tri[y0:y1, x0:x1]))
    return out, plan
