"""Opt-in depth support / confidence masks, static vs moving split, per-frame validity (TRAINING / OFFLINE ONLY).

Label-quality reference is the published SPECTRA data format
(https://litis-spectra.univ-rouen.fr/format.html); no SPECTRA data is read or needed:

* depth/support/*.png (8 bit): 0 = measured, 1..254 = filled (distance in pixels to the
  nearest measured pixel), 255 = no depth.
* depth/moving/*.png (8 bit): 255 = depth on an object the live sweep shows moving, 0 = not.
* depth/frames.csv: one row of per-frame diagnostics per depth frame; some frames have empty
  depth and must be gated.

GVD's recorded BeamNG depth (uint16 cm, 0 = invalid; metres with NaN = no return in Reality View)
is a per-pixel sensor render, so without a support / sparse map every valid pixel counts as
observed and nothing is filled. Nothing in this module runs unless a caller opts in
(support_ref=True in occ_labels.build_occ_labels, rv_far_view.unproject_unbounded /
merge_cameras, occ_shards.recording_to_shards / --support-mask-ref).

NumPy only, deterministic, NaN/Inf-safe.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SUPPORT_MEASURED = 0
SUPPORT_FILLED_MAX = 254
SUPPORT_NO_DEPTH = 255
MOVING_VALUE = 255

DEFAULT_BORDER_PX = 4
# Confidence bands: observed in [OBSERVED_BORDER_MIN, 1], filled in (0, FILLED_CONF_MAX], invalid 0.
OBSERVED_BORDER_MIN = 0.75
FILLED_CONF_MAX = 0.5
FILLED_DECAY_PX = 16.0
DEFAULT_MOVING_DILATE_PX = 2

# Per-frame validity thresholds.
MAX_INVALID_FRAC = 0.80
MIN_OBSERVED_FRAC_OF_VALID = 0.05
MAX_MOVING_FRAC_OF_VALID = 0.50
VALIDITY_FLAGS = (
    "empty_depth",
    "nonfinite_depth",
    "high_invalid_fraction",
    "low_observed_support",
    "border_only_depth",
    "excessive_moving",
)


def _as_depth(depth: Any) -> np.ndarray:
    d = np.asarray(depth)
    if d.ndim != 2:
        raise ValueError(f"depth must be 2-D, got shape {d.shape}")
    return d


def _same_shape(name: str, a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    if a.shape != tuple(shape):
        raise ValueError(f"{name} shape {a.shape} does not match depth shape {tuple(shape)}")
    return a


def valid_depth_mask(depth: Any, *, zero_is_invalid: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(valid, nonfinite): valid = finite and > 0 (zero_is_invalid False: >= 0)."""
    d = _as_depth(depth)
    kind = d.dtype.kind
    if kind in ("i", "u", "b"):
        if not zero_is_invalid and kind in ("u", "b"):
            valid = np.ones(d.shape, dtype=bool)
        else:
            valid = np.asarray((d > 0) if zero_is_invalid else (d >= 0), dtype=bool)
        return valid, np.zeros(d.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        f = d if kind == "f" else d.astype(np.float64)
        finite = np.isfinite(f)
        valid = finite & ((f > 0.0) if zero_is_invalid else (f >= 0.0))
    return valid, ~finite


def border_band(shape: tuple[int, int], border_px: int = DEFAULT_BORDER_PX) -> np.ndarray:
    """True within border_px pixels of any image edge."""
    h, w = int(shape[0]), int(shape[1])
    b = max(0, int(border_px))
    m = np.zeros((h, w), dtype=bool)
    if b <= 0:
        return m
    m[:b, :] = True
    m[max(0, h - b):, :] = True
    m[:, :b] = True
    m[:, max(0, w - b):] = True
    return m


def _border_ramp(shape: tuple[int, int], border_px: int) -> np.ndarray:
    """0 on the image edge .. 1 at border_px from every edge (1 everywhere if border_px <= 0)."""
    h, w = int(shape[0]), int(shape[1])
    b = int(border_px)
    if b <= 0 or h == 0 or w == 0:
        return np.ones((h, w), dtype=np.float64)
    rows = np.minimum(np.arange(h), np.arange(h)[::-1])[:, None]
    cols = np.minimum(np.arange(w), np.arange(w)[::-1])[None, :]
    dist = np.minimum(rows, cols).astype(np.float64)
    return np.clip(dist / float(b), 0.0, 1.0)


def dilate_mask(mask: Any, radius_px: int) -> np.ndarray:
    """Square (Chebyshev) dilation by radius_px; radius <= 0 returns a copy."""
    m = np.asarray(mask, dtype=bool)
    r = int(radius_px)
    if r < 0:
        raise ValueError(f"dilation radius must be >= 0, got {radius_px!r}")
    if r == 0 or m.size == 0:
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


def _distance_to(observed: np.ndarray) -> np.ndarray:
    """Euclidean pixel distance to the nearest observed pixel (inf if none). Uses cv2 when importable."""
    if not observed.any():
        return np.full(observed.shape, np.inf)
    try:
        import cv2  # optional: already a GVD dependency for image IO
        return cv2.distanceTransform((~observed).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).astype(np.float64)
    except Exception:  # pragma: no cover - fallback
        oy, ox = np.nonzero(observed)
        yy, xx = np.mgrid[0:observed.shape[0], 0:observed.shape[1]]
        out = np.full(observed.shape, np.inf)
        for y, x in zip(oy, ox):
            out = np.minimum(out, np.hypot(yy - y, xx - x))
        return out


@dataclass(frozen=True)
class SupportMasks:
    """Per-pixel depth support of one frame."""

    confidence: np.ndarray     # float32 [0, 1]
    observed_mask: np.ndarray  # bool: measured depth
    filled_mask: np.ndarray    # bool: filled / interpolated depth
    valid_mask: np.ndarray     # bool: observed | filled
    border_mask: np.ndarray    # bool: within border_px of an image edge
    fill_distance_px: np.ndarray  # float32: px distance to nearest observed (0 on observed, inf on invalid)


def depth_support(
    depth: Any,
    *,
    support: Any | None = None,
    sparse: Any | None = None,
    zero_is_invalid: bool = True,
    border_px: int = DEFAULT_BORDER_PX,
) -> SupportMasks:
    """Border-aware per-pixel depth support / confidence.

    * support: SPECTRA-style 8-bit map (0 measured, 1..254 filled px distance, 255 no depth).
    * sparse: depth holding only measured samples (same units as depth); valid depth pixels
      that are not valid in sparse are filled, fill distance = distance to the nearest sample.
    * neither: every valid depth pixel is observed (GVD BeamNG sensor depth).
    Confidence: observed = OBSERVED_BORDER_MIN + (1 - OBSERVED_BORDER_MIN) * border ramp (1 in the interior);
    filled = FILLED_CONF_MAX * exp(-(d - 1) / FILLED_DECAY_PX) in (0, FILLED_CONF_MAX]; invalid = 0.
    With a support map, support == 255 (SUPPORT_NO_DEPTH) is invalid: not valid, confidence 0.
    """
    d = _as_depth(depth)
    valid, _nonfinite = valid_depth_mask(d, zero_is_invalid=zero_is_invalid)
    shape = d.shape
    fill_d = np.zeros(shape, dtype=np.float64)
    if support is not None and sparse is not None:
        raise ValueError("pass support or sparse, not both")
    if support is not None:
        s = _same_shape("support", np.asarray(support), shape)
        if s.dtype.kind not in "uib":
            raise ValueError("support must be an integer SPECTRA-style map")
        valid = valid & (s != SUPPORT_NO_DEPTH)  # SPECTRA 255 = no depth, even where dense depth is > 0
        observed = valid & (s == SUPPORT_MEASURED)
        filled = valid & ~observed
        sv = s.astype(np.float64)
        # out-of-range signed values (< 0 or > 254) count as the far end, as in rv_far_view.support_ref_drop
        fill_d = np.where(filled, np.where((sv >= 1) & (sv <= SUPPORT_FILLED_MAX), sv, float(SUPPORT_FILLED_MAX)), 0.0)
    elif sparse is not None:
        sp = _same_shape("sparse", np.asarray(sparse), shape)
        sp_valid, _ = valid_depth_mask(sp, zero_is_invalid=zero_is_invalid)
        observed = valid & sp_valid
        filled = valid & ~observed
        dist = _distance_to(observed)
        fill_d = np.where(filled, dist, 0.0)
    else:
        observed = valid.copy()
        filled = np.zeros(shape, dtype=bool)
    valid_out = observed | filled
    ramp = _border_ramp(shape, border_px)
    conf = np.zeros(shape, dtype=np.float64)
    conf[observed] = (OBSERVED_BORDER_MIN + (1.0 - OBSERVED_BORDER_MIN) * ramp)[observed]
    if filled.any():
        fd = np.where(np.isfinite(fill_d), fill_d, float(SUPPORT_FILLED_MAX))
        fc = FILLED_CONF_MAX * np.exp(-np.maximum(fd - 1.0, 0.0) / FILLED_DECAY_PX)
        conf[filled] = np.clip(fc[filled], np.finfo(np.float32).tiny, FILLED_CONF_MAX)
    conf = np.where(valid_out, conf, 0.0)
    fd_out = np.where(observed, 0.0, np.where(filled, fill_d, np.inf))
    return SupportMasks(
        confidence=np.clip(conf, 0.0, 1.0).astype(np.float32),
        observed_mask=observed,
        filled_mask=filled,
        valid_mask=valid_out,
        border_mask=border_band(shape, border_px),
        fill_distance_px=fd_out.astype(np.float32),
    )


def moving_from_spectra(moving: Any) -> np.ndarray:
    """SPECTRA moving map (255 = moving) or bool mask -> bool."""
    m = np.asarray(moving)
    if m.dtype == bool:
        return m
    if m.dtype.kind not in "uib":
        raise ValueError("moving mask must be bool or integer")
    return (m == MOVING_VALUE) if m.size and int(m.max()) > 1 else m.astype(bool)


@dataclass(frozen=True)
class StaticMovingSplit:
    static_mask: np.ndarray   # bool: valid depth not on / near a moving object
    moving_mask: np.ndarray   # bool: moving objects dilated by the margin (may cover invalid pixels)
    valid_mask: np.ndarray    # bool


def static_moving_split(
    depth: Any,
    *,
    moving: Any | None = None,
    sem: Any | None = None,
    dynamic_ids: Iterable[int] = (),
    boxes: Sequence[Sequence[float]] = (),
    dilate_px: int = DEFAULT_MOVING_DILATE_PX,
    valid: Any | None = None,
    zero_is_invalid: bool = True,
) -> StaticMovingSplit:
    """Separate static geometry from moving objects.

    Moving = union of moving (SPECTRA 255 map or bool), sem pixels whose id is in dynamic_ids,
    and 2D boxes (x0, y0, x1, y1) (half-open), then dilated by dilate_px so object-boundary
    pixels do not bleed into static splats / voxels. static = valid & ~moving; the two are disjoint.
    """
    d = _as_depth(depth)
    shape = d.shape
    r = int(dilate_px)
    if r < 0:
        raise ValueError(f"dilate_px must be >= 0, got {dilate_px!r}")
    if valid is None:
        v, _ = valid_depth_mask(d, zero_is_invalid=zero_is_invalid)
    else:
        v = _same_shape("valid", np.asarray(valid, dtype=bool), shape)
    mv = np.zeros(shape, dtype=bool)
    if moving is not None:
        mv |= _same_shape("moving", moving_from_spectra(moving), shape)
    ids = [int(i) for i in dynamic_ids]
    if sem is not None and ids:
        mv |= np.isin(_same_shape("sem", np.asarray(sem), shape), ids)
    for box in boxes or ():
        x0, y0, x1, y1 = (float(c) for c in box)
        if not all(math.isfinite(c) for c in (x0, y0, x1, y1)):
            continue
        xa, xb = int(math.floor(min(x0, x1))), int(math.ceil(max(x0, x1)))
        ya, yb = int(math.floor(min(y0, y1))), int(math.ceil(max(y0, y1)))
        xa, ya = max(0, xa), max(0, ya)
        xb, yb = min(shape[1], xb), min(shape[0], yb)
        if xb > xa and yb > ya:
            mv[ya:yb, xa:xb] = True
    mv = dilate_mask(mv, r)
    return StaticMovingSplit(static_mask=v & ~mv, moving_mask=mv, valid_mask=v)


@dataclass
class FrameValidity:
    """Per-frame depth validity diagnostics (SPECTRA frames.csv style)."""

    is_valid: bool
    flags: dict[str, bool]
    height: int
    width: int
    n_pixels: int
    n_valid: int
    n_nonfinite: int
    n_observed: int
    n_filled: int
    n_moving: int
    valid_frac: float
    invalid_frac: float
    nonfinite_frac: float
    observed_frac_of_valid: float
    filled_frac_of_valid: float
    border_frac_of_valid: float
    moving_frac_of_valid: float
    support_mean_valid: float
    thresholds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"is_valid": bool(self.is_valid), "flags": {k: bool(self.flags[k]) for k in VALIDITY_FLAGS}}
        for k in ("height", "width", "n_pixels", "n_valid", "n_nonfinite", "n_observed", "n_filled", "n_moving"):
            out[k] = int(getattr(self, k))
        for k in ("valid_frac", "invalid_frac", "nonfinite_frac", "observed_frac_of_valid", "filled_frac_of_valid",
                  "border_frac_of_valid", "moving_frac_of_valid", "support_mean_valid"):
            out[k] = float(getattr(self, k))
        out["thresholds"] = {k: float(v) for k, v in self.thresholds.items()}
        return out

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)


def _moving_union(shape, moving, sem, dynamic_ids, boxes, dilate_px) -> np.ndarray:
    dummy = np.ones(shape, dtype=np.float64)
    return static_moving_split(dummy, moving=moving, sem=sem, dynamic_ids=dynamic_ids, boxes=boxes,
                               dilate_px=dilate_px, valid=np.ones(shape, dtype=bool)).moving_mask


def frame_validity(
    depth: Any,
    *,
    support: Any | None = None,
    sparse: Any | None = None,
    moving: Any | None = None,
    sem: Any | None = None,
    dynamic_ids: Iterable[int] = (),
    boxes: Sequence[Sequence[float]] = (),
    moving_dilate_px: int = 0,
    zero_is_invalid: bool = True,
    border_px: int = DEFAULT_BORDER_PX,
    max_invalid_frac: float = MAX_INVALID_FRAC,
    min_observed_frac_of_valid: float = MIN_OBSERVED_FRAC_OF_VALID,
    max_moving_frac_of_valid: float = MAX_MOVING_FRAC_OF_VALID,
) -> FrameValidity:
    """Strict per-frame validity report. is_valid is False when any flag except nonfinite_depth is set
    (a few non-finite pixels, e.g. Reality View's NaN no-return sky, are reported but do not fail the frame;
    an all-non-finite frame fails as empty_depth)."""
    d = _as_depth(depth)
    h, w = int(d.shape[0]), int(d.shape[1])
    n = h * w
    sm = depth_support(d, support=support, sparse=sparse, zero_is_invalid=zero_is_invalid, border_px=border_px)
    _v, nonfinite = valid_depth_mask(d, zero_is_invalid=zero_is_invalid)
    valid = sm.valid_mask
    n_valid = int(valid.sum())
    mv = _moving_union(d.shape, moving, sem, dynamic_ids, boxes, moving_dilate_px)
    n_moving = int((mv & valid).sum())
    n_border = int((sm.border_mask & valid).sum())
    n_obs = int(sm.observed_mask.sum())
    n_fill = int(sm.filled_mask.sum())

    def frac(a: int, b: int) -> float:
        return float(a) / float(b) if b else 0.0

    valid_frac = frac(n_valid, n)
    obs_of_valid = frac(n_obs, n_valid)
    mov_of_valid = frac(n_moving, n_valid)
    flags = {
        "empty_depth": n_valid == 0,
        "nonfinite_depth": bool(nonfinite.any()),
        "high_invalid_fraction": n_valid > 0 and (1.0 - valid_frac) > float(max_invalid_frac),
        "low_observed_support": n_valid > 0 and obs_of_valid < float(min_observed_frac_of_valid),
        "border_only_depth": n_valid > 0 and n_border == n_valid,
        "excessive_moving": n_valid > 0 and mov_of_valid > float(max_moving_frac_of_valid),
    }
    is_valid = not any(v for k, v in flags.items() if k != "nonfinite_depth")
    return FrameValidity(
        is_valid=bool(is_valid),
        flags=flags,
        height=h, width=w, n_pixels=n, n_valid=n_valid, n_nonfinite=int(nonfinite.sum()),
        n_observed=n_obs, n_filled=n_fill, n_moving=n_moving,
        valid_frac=valid_frac, invalid_frac=(1.0 - valid_frac) if n else 0.0,
        nonfinite_frac=frac(int(nonfinite.sum()), n),
        observed_frac_of_valid=obs_of_valid, filled_frac_of_valid=frac(n_fill, n_valid),
        border_frac_of_valid=frac(n_border, n_valid), moving_frac_of_valid=mov_of_valid,
        support_mean_valid=float(sm.confidence[valid].mean()) if n_valid else 0.0,
        thresholds={"border_px": float(border_px), "max_invalid_frac": float(max_invalid_frac),
                    "min_observed_frac_of_valid": float(min_observed_frac_of_valid),
                    "max_moving_frac_of_valid": float(max_moving_frac_of_valid),
                    "moving_dilate_px": float(moving_dilate_px)},
    )


def static_keep_mask(
    depth: Any,
    *,
    support: Any | None = None,
    sparse: Any | None = None,
    moving: Any | None = None,
    sem: Any | None = None,
    dynamic_ids: Iterable[int] = (),
    boxes: Sequence[Sequence[float]] = (),
    moving_dilate_px: int = DEFAULT_MOVING_DILATE_PX,
    min_support: float = 0.0,
    zero_is_invalid: bool = True,
    border_px: int = DEFAULT_BORDER_PX,
) -> tuple[np.ndarray, FrameValidity]:
    """Opt-in hook helper: (keep, diagnostics).

    keep = static pixels (moving objects + margin removed) whose support confidence is >= min_support
    (0 keeps every static pixel, filled ones included). Invalid pixels are never kept, so AND-ing keep
    into an existing validity / keep mask only removes pixels.
    """
    sm = depth_support(depth, support=support, sparse=sparse, zero_is_invalid=zero_is_invalid, border_px=border_px)
    sp = static_moving_split(depth, moving=moving, sem=sem, dynamic_ids=dynamic_ids, boxes=boxes,
                             dilate_px=moving_dilate_px, valid=sm.valid_mask)
    keep = sp.static_mask & sm.valid_mask
    if float(min_support) > 0.0:
        keep &= sm.confidence >= float(min_support)
    diag = frame_validity(depth, support=support, sparse=sparse, moving=moving, sem=sem, dynamic_ids=dynamic_ids,
                          boxes=boxes, moving_dilate_px=moving_dilate_px, zero_is_invalid=zero_is_invalid,
                          border_px=border_px)
    return keep, diag


def diagnostics_by_camera(reports: Mapping[str, FrameValidity]) -> dict[str, Any]:
    """JSON-ready {cam: report}."""
    return {str(k): v.to_dict() for k, v in reports.items()}
