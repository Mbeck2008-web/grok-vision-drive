"""Call-site lock: hold the DRAWN (valid) pixels, whatever mask the smoother was given (numpy + OpenCV only).

Why: RVSmoother.smooth only locks the px its tri-state calls VALID (observed this tick). Tracer's pairs carry a binary `valid` = the DRAWN mask
(observed + memory + hole/sky/shadow fills, 0.99 of px) and the runner derived the tri-state from `layer`, where VALID is only 6-9 % of px; MEMORY
and UNKNOWN are "free", so a zero-shot model repainted everything else (beige mush over valid = 0.99). The guard held what it was given; the mask was wrong.
This module is the override at the call site (gvd/rv_diffuse/model.py is Redesigner's #361 code and is not edited).

modes:  hard (default)  out = where(lock, rv, out): drawn px bit-exact, the model only fills what was never drawn.
        (a "low" mode, project_lowband over the whole lock, was measured against the pre-registered bars and FAILED them: lowpass max 4.1-6.1 > 2.0 on the
         real frames, MAD 2.0 > 0.5 on the random-weight synthetic; removed, see notes/rv-diff-weights/lock_low_mode_measured.log)
        off             no lock (the pre-fix behaviour; comparison only).
"""
from __future__ import annotations

import numpy as np

from . import UNKNOWN

MODES = ("hard", "off")


def lock_mask(valid: np.ndarray | None, tri: np.ndarray | None = None) -> np.ndarray:
    """Bool HxW of drawn px: valid > 0 (binary 0/1 drawn mask or tri-state 0/1/2), else tri != UNKNOWN."""
    if valid is not None:
        return np.asarray(valid) > 0
    if tri is None:
        raise ValueError("lock_mask needs valid or tri")
    return np.asarray(tri) != UNKNOWN


def drawn_mask(valid: np.ndarray | None = None, layers: dict | None = None) -> np.ndarray:
    """THE definition of "drawn" px, used by the zero-shot runner and the RV hook alike: pair valid > 0, or in the render path every px the
    scene filled (observed | hole | memory | sky | shadow). Never tri != UNKNOWN: that misses the fills (layer 2 etc.)."""
    if valid is not None:
        return np.asarray(valid) > 0
    if layers is not None:
        d = np.zeros(np.asarray(layers["observed"]).shape, bool)
        for k in ("observed", "hole", "memory", "sky", "shadow"):
            d |= np.asarray(layers[k], bool)
        return d
    raise ValueError("drawn_mask needs valid or layers")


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
