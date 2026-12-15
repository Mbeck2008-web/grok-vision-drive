"""Reality View smoother hook: wire RVSmoother into the RV output behind a flag that is OFF by default.

  --rv-smooth {off,sdxs,lcm}   (scripts/rv_far_preview.py; one call site after the scene is final, before ribbon/ego/HUD)

Contract (spec /workspace/shared-cache/handoffs/rv_diff_next_historian2.md, AC docs/rv_diffuse_hook_prereg.md):
  * mode off -> make_hook() returns None: no object, no import of torch/diffusers/transformers, output byte-identical to before;
  * any failure (weights missing, OOM, exception, bad output, bad mask) -> the RAW frame object is returned and ONE log line is
    written; after a failure the hook stays disabled (it never retries, so it can never stall the frame loop);
  * time budget: skip the frame when elapsed + predicted smoothing cost > budget (prediction = EMA of past calls, no history = run once);
    after retry_every consecutive skips it runs again to refresh the estimate; elapsed alone over budget always skips;
  * the DRAWN pixels (lock mask: everything the scene filled; default tri != UNKNOWN) are composited back from the raw frame after every
    smoothing (lock_mode "hard", default): out = where(lock, rv, smoothed), bit-exact. RVSmoother itself only holds the VALID px of the tri-state
    (observed this tick); MEMORY and the classical fills stay "free" there, which is how a zero-shot model repainted ~90 % of a frame whose
    pair valid mask was 0.99 (#362 quality blocker, docs/rv_diffuse_lock_prereg.md). lock_mode "off" keeps the old 2db8300 guard (VALID-only
    8x8 block-mean projection) for comparison only.
Viz layer only: nothing here is imported by the supervisor, run_vision or any heartbeat/AEB/engage module. torch and diffusers are
imported lazily, only when a mode other than off actually loads a checkpoint.
"""
from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np

from . import LOWBAND_BOUND, MEMORY, UNKNOWN, VALID
from .lock import MODES as LOCK_MODES, apply_lock

MODES = ("off", "sdxs", "lcm")
CHECKPOINTS = {"sdxs": "sdxs-512-dreamshaper", "lcm": "sd15-inpaint-lcm"}  # keys of gvd/rv_diffuse/checkpoints.json
RETRY_EVERY = 30
EMA = 0.5


def tri_from_masks(observed: np.ndarray, memory: np.ndarray | None = None) -> np.ndarray:
    """Tri-state mask (0 UNKNOWN / 1 MEMORY / 2 VALID): observed -> VALID, memory -> MEMORY, everything else UNKNOWN."""
    tri = np.full(observed.shape, UNKNOWN, np.uint8)
    if memory is not None:
        tri[np.asarray(memory, bool)] = MEMORY
    tri[np.asarray(observed, bool)] = VALID
    return tri


def _default_checkpoint_loader(name: str, weights_root: str | None):
    from .model import RVSmoother  # lazy: pulls torch (and diffusers inside the backbone)

    return RVSmoother.from_pretrained(name, weights_root=weights_root)  # never downloads


class SmoothHook:
    def __init__(self, mode: str, *, steps: int = 1, budget_s: float = 0.0, weights_root: str | None = None,
                 loader: Callable[[], Any] | None = None, checkpoint_loader: Callable[[str, str | None], Any] | None = None,
                 log: Callable[[str], None] | None = None, clock: Callable[[], float] | None = None, retry_every: int = RETRY_EVERY,
                 lock_mode: str = "hard"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode != "off" and not (isinstance(steps, int) and 1 <= steps <= 4):
            raise ValueError("steps must be an integer in 1..4")
        if lock_mode not in LOCK_MODES:
            raise ValueError(f"lock_mode must be one of {LOCK_MODES}, got {lock_mode!r}")
        self.lock_mode = lock_mode
        if budget_s < 0:
            raise ValueError("budget_s must be >= 0 (0 = no budget)")
        self.mode, self.steps, self.budget_s = mode, int(steps), float(budget_s)
        self.weights_root = weights_root
        self._loader = loader
        self._ckpt_loader = checkpoint_loader or _default_checkpoint_loader
        self._log = log or (lambda s: print(s, flush=True))
        self._clock = clock or time.perf_counter
        self.retry_every = int(retry_every)
        self._smoother: Any = None
        self._failed = False
        self._pred: float | None = None
        self._skips_in_row = 0
        self.stats = {"applied": 0, "skipped_budget": 0, "guard_applied": 0, "failed": False}
        self.last: dict = {"status": "off" if mode == "off" else "idle"}

    # -- failure: log once, then disabled for good
    def _fail(self, msg: str) -> None:
        if not self._failed:
            self._log(f"[GVD] rv-smooth: disabled ({msg}); raw RV frames from here on")
        self._failed = True
        self.stats["failed"] = True
        self.last = {"status": "failed"}

    def warm(self) -> bool:
        """Load the checkpoint now (call before the frame loop). False = unavailable (already logged once)."""
        if self.mode == "off" or self._failed:
            return False
        if self._smoother is None:
            try:
                self._smoother = self._loader() if self._loader else self._ckpt_loader(CHECKPOINTS[self.mode], self.weights_root)
            except Exception as exc:  # noqa: BLE001  anything: missing weights, OOM, import error
                self._fail(f"load failed: {type(exc).__name__}: {exc}")
                return False
        return True

    def apply(self, rv: np.ndarray, tri: np.ndarray, elapsed_s: float = 0.0, lock: np.ndarray | None = None) -> np.ndarray:
        """Smoothed frame, or the SAME rv object when off / skipped / failed. lock = bool HxW drawn px (default tri != UNKNOWN)."""
        if self.mode == "off":
            return rv
        if self._failed:
            self.last = {"status": "failed"}  # a dead hook is never reported as a budget skip
            return rv
        try:
            ok_in = (isinstance(rv, np.ndarray) and rv.dtype == np.uint8 and rv.ndim == 3 and rv.shape[2] == 3 and isinstance(tri, np.ndarray)
                     and tri.shape == rv.shape[:2] and tri.dtype == np.uint8 and (tri.size == 0 or int(tri.max()) <= VALID))
            if lock is not None and not (isinstance(lock, np.ndarray) and lock.shape == rv.shape[:2] and lock.dtype == np.bool_):
                ok_in = False
            if not ok_in:
                self._fail("bad input (rv must be HxWx3 uint8, mask HxW uint8 in 0..2, lock HxW bool, all the same size)")
                return rv
            if self.budget_s > 0:
                if elapsed_s >= self.budget_s:
                    return self._skip(rv)
                if self._pred is not None and elapsed_s + self._pred > self.budget_s and self._skips_in_row < self.retry_every:
                    return self._skip(rv)
            if not self.warm():
                return rv
            t0 = self._clock()
            out = self._smoother.smooth(rv, tri, steps=self.steps)
            dt = self._clock() - t0
            if not (isinstance(out, np.ndarray) and out.dtype == np.uint8 and out.shape == rv.shape):
                self._fail(f"smoother returned {getattr(out, 'dtype', None)} {getattr(out, 'shape', None)}, need uint8 {rv.shape}")
                return rv
            status = "applied"
            if self.lock_mode == "hard":
                locked = apply_lock(out, rv, (tri != UNKNOWN) if lock is None else lock, "hard")
                if not np.array_equal(locked, out):
                    self.stats["guard_applied"] += 1  # the smoother repainted drawn px; they were put back
                    status = "applied+lock"
                out = locked
            else:  # "off": the pre-lock guard, VALID px only (comparison / regression tests)
                vm = tri == VALID
                if vm.any():
                    from .consistency import block_deviation, project_lowband, to_uint8  # numpy + OpenCV only

                    if block_deviation(out, rv, vm) > LOWBAND_BOUND:
                        out = to_uint8(project_lowband(out, rv, vm))
                        self.stats["guard_applied"] += 1
                        status = "applied+guard"
            self._pred = dt if self._pred is None else EMA * dt + (1.0 - EMA) * self._pred
            self._skips_in_row = 0
            self.stats["applied"] += 1
            self.last = {"status": status, "smooth_ms": round(dt * 1e3, 2), "steps": self.steps}
            return out
        except Exception as exc:  # noqa: BLE001  a smoother must never take the frame loop down
            self._fail(f"{type(exc).__name__}: {exc}")
            return rv

    def _skip(self, rv: np.ndarray) -> np.ndarray:
        self._skips_in_row += 1
        self.stats["skipped_budget"] += 1
        self.last = {"status": "skipped_budget"}
        return rv


def make_hook(mode: str, **kw) -> SmoothHook | None:
    """None when mode is off (the caller then runs exactly the old code path)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return None
    return SmoothHook(mode, **kw)
