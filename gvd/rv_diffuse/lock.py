"""Call-site lock: hold the LOCKED pixels (layers 1 observed, 3 memory, 4 sky; GVD ruling 9:24 AM CT), whatever mask the smoother was given, whatever mask the smoother was given (numpy + OpenCV only).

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


def hole_mask(layer: np.ndarray) -> np.ndarray:
    """Hole-region px for the ACs: layer codes {0 unfilled, 2 hole fill}."""
    return np.isin(np.asarray(layer), FREE_HOLE_LAYERS)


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
