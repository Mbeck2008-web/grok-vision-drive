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
"""
from __future__ import annotations

import numpy as np

MODES = ("hard", "off")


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
