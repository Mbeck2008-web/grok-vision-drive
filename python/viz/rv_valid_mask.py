"""Reality View pixel-state mask: every rendered RV pixel is exactly one of valid / filled-from-memory / unknown.

Offline / test process only (NumPy, no GT reads, no control-loop or safety-path imports). It never touches RGB: the mask is a
separate uint8 array built from the layer tags the renderer already produces, and 'overlay' is a separate pure function.

States (closed set, uint8) and what sets each (scripts/rv_far_preview.render_tick):
  VALID    2  current-tick observation: the splat render's 'observed' pixels (rv_far_view.render_splats / rv_far_depth.render_far).
  MEMORY   1  colour from an earlier tick's world memory: rv_far_view.fill_unobserved's filled pixels.
  UNKNOWN  0  everything else. That includes pixels the later fills colour (small-hole interpolation, sky model, ground shadow):
              they are renderer output, not an observation of that pixel, so the mask does not call them valid.
Precedence valid > memory > unknown is the numeric order of the codes, so 'mark' is a masked max: a pixel never goes down, and
the result does not depend on the order the layers are marked in. The ribbon / ego / HUD drawn over the scene are annotations;
the mask describes the scene layer underneath them.
"""
from __future__ import annotations

import numpy as np

UNKNOWN: int = 0
MEMORY: int = 1
VALID: int = 2
STATES: tuple[int, ...] = (UNKNOWN, MEMORY, VALID)
STATE_NAMES: dict[int, str] = {UNKNOWN: "unknown", MEMORY: "memory", VALID: "valid"}
OVERLAY_RGB: dict[int, tuple[int, int, int]] = {MEMORY: (255, 190, 0), UNKNOWN: (0, 140, 255)}  # VALID is never tinted
OVERLAY_ALPHA: float = 0.55


def new_state(shape: tuple[int, int]) -> np.ndarray:
    """All-UNKNOWN state for an (h, w) frame: nothing has been observed yet."""
    return np.zeros((int(shape[0]), int(shape[1])), np.uint8)


def _check_state(state: np.ndarray) -> None:
    if not isinstance(state, np.ndarray) or state.dtype != np.uint8 or state.ndim != 2:
        raise TypeError("state must be a 2-D uint8 array")


def mark(state: np.ndarray, mask: np.ndarray, value: int) -> np.ndarray:
    """Raise 'state' to 'value' where 'mask'; a pixel already at a higher state keeps it. In place; returns 'state'."""
    _check_state(state)
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_ or mask.shape != state.shape:
        raise ValueError("mask must be a bool array of the state's shape")
    if isinstance(value, bool) or value not in STATES:
        raise ValueError(f"{value!r} is not a state")
    np.maximum(state, np.uint8(value), out=state, where=mask)
    return state


def from_layers(observed: np.ndarray, memory: np.ndarray | None = None) -> np.ndarray:
    """State from the two layer masks (each (h, w) bool). Overlap resolves by precedence: valid wins."""
    obs = np.asarray(observed, bool)
    st = new_state(obs.shape)
    if memory is not None:
        mark(st, np.asarray(memory, bool), MEMORY)
    mark(st, obs, VALID)
    return st


def counts(state: np.ndarray) -> dict:
    """{'total', 'valid', 'memory', 'unknown', 'pct': {...}}; raises ValueError for a value outside the closed set."""
    _check_state(state)
    if state.size and int(state.max()) > VALID:
        raise ValueError("state holds a value outside {unknown, memory, valid}")
    n = {STATE_NAMES[s]: int((state == s).sum()) for s in STATES}
    total = int(state.size)
    out = {"total": total, "valid": n["valid"], "memory": n["memory"], "unknown": n["unknown"]}
    out["pct"] = {k: (round(100.0 * out[k] / total, 3) if total else 0.0) for k in ("valid", "memory", "unknown")}
    return out


def overlay(img_rgb: np.ndarray, state: np.ndarray, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    """A NEW image with MEMORY / UNKNOWN pixels tinted; VALID pixels and 'img_rgb' itself are never changed."""
    _check_state(state)
    img = np.asarray(img_rgb)
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[:2] != state.shape:
        raise ValueError("img_rgb must be uint8 (h, w, 3) matching the state")
    out = img.copy()
    a = float(alpha)
    for s, col in OVERLAY_RGB.items():
        sel = state == s
        if sel.any():
            out[sel] = np.clip(np.rint(img[sel].astype(np.float64) * (1.0 - a) + np.asarray(col, np.float64) * a), 0, 255).astype(np.uint8)
    return out
