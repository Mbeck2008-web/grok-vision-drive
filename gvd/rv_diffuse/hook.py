"""Reality View smoother hook: wire RVSmoother into the RV output behind a flag that is OFF by default.

  --rv-smooth {off,sdxs,lcm}   (scripts/rv_far_preview.py; one call site after the scene is final, before ribbon/ego/HUD)

Contract (spec /workspace/shared-cache/handoffs/rv_diff_next_historian2.md, AC docs/rv_diffuse_hook_prereg.md):
  * mode off -> make_hook() returns None: no object, no import of torch/diffusers/transformers, output byte-identical to before;
  * any failure (weights missing, OOM, exception, bad output, bad mask, AND a model failure that RVSmoother.smooth swallows into its own runtime
    fallback) -> the RAW frame object is returned and ONE log line is written; after a failure the hook stays disabled (it never retries, so it can
    never stall the frame loop). #361's smooth() returns rv unchanged on exception / timeout / RSS cap instead of raising, so the hook detects that
    itself (see _smooth: return_status=True when the smoother has it, else last_status, else the fallback counter delta);
  * time budget: skip the frame when elapsed + predicted smoothing cost > budget (prediction = EMA of past calls, no history = run once);
    after retry_every consecutive skips it runs again to refresh the estimate; elapsed alone over budget always skips;
  * LOCKED pixels (the caller's lock mask = lock.drawn_mask: layers {1 observed, 3 memory, 4 sky}; GVD ruling 9:24 AM CT) are composited back from the raw
    frame after every smoothing: out = where(lock, rv, smoothed), bit-exact. Free (the model may change them): layer 0 unfilled, layer 2 renderer
    hole fill, layer 5 shadow. The lock is REQUIRED (no default); the old VALID-only 8x8 block-mean guard ("off" mode, which let the mush through) is gone.
    The mask definition is ONE, shared with lock.py and the zero-shot runner.
Viz layer only: nothing here is imported by the supervisor, run_vision or any heartbeat/AEB/engage module. torch and diffusers are
imported lazily, only when a mode other than off actually loads a checkpoint.
"""
from __future__ import annotations

import inspect
import time
from typing import Any, Callable

import numpy as np

from . import UNKNOWN, VALID
from .lock import apply_lock

MODES = ("off", "sdxs", "lcm")
CHECKPOINTS = {"sdxs": "sdxs-512-dreamshaper", "lcm": "sd15-inpaint-lcm"}  # keys of gvd/rv_diffuse/checkpoints.json
RETRY_EVERY = 30
EMA = 0.5
CROP_MARGIN = 32  # context px around a hole group (amendment 8)
CROP_GAP = 32     # hole boxes closer than this are smoothed as one crop


def _fallback_info(st: Any) -> tuple[Any, Any] | None:
    """(reason, error) when a smoother status says it fell back to rv, else None.

    #361's format (gvd.rv_diffuse.fallback.make_status): {"applied": bool, "fallback": bool, "reason": None|"exception"|"timeout"|"rss", "error": str|None}.
    Also accepted: an object with the same attributes, a str ("fallback"), or {"status": "fallback"}."""
    if st is None:
        return None
    if isinstance(st, str):
        s, flag, reason, err = st, None, None, None
    elif isinstance(st, dict):
        s, flag, reason, err = st.get("status", st.get("state")), st.get("fallback"), st.get("reason"), st.get("error")
        if flag is None and st.get("applied") is False:
            flag = True
    else:
        s, flag, reason, err = getattr(st, "status", getattr(st, "state", None)), getattr(st, "fallback", None), getattr(st, "reason", None), getattr(st, "error", None)
        if flag is None and getattr(st, "applied", None) is False:
            flag = True
    if flag is True or (isinstance(s, str) and s.lower() in ("fallback", "fell_back", "failed")):
        return reason, err
    return None


def _last_status_attr(sm: Any) -> Any:
    """The smoother's own last-status attribute (#361: last_smooth_status; older/other: last_status), or None."""
    for name in ("last_smooth_status", "last_status"):  # a falsy but present status ({}) is a status, not "absent"
        v = getattr(sm, name, None)
        if v is not None:
            return v
    return None


def _status_snapshot(st: Any) -> Any:
    """A value copy of a status (dict, or an object with attributes), so a status mutated in place by this call is seen as refreshed (N8, dict and non-dict)."""
    if isinstance(st, dict):
        return ("dict", dict(st))
    d = getattr(st, "__dict__", None)
    if isinstance(d, dict):
        return ("obj", dict(d))
    return ("same", st) if st is None or isinstance(st, (str, int, float, bool, tuple)) else ("id", id(st))


def _fallback_total() -> int | None:
    """#361's process-wide runtime-fallback counter (gvd.rv_diffuse.fallback), or None when that module is not there."""
    try:
        from .fallback import fallback_stats
    except ImportError:
        return None
    return int(fallback_stats().get("total", 0))


def _default_checkpoint_loader(name: str, weights_root: str | None):
    from .model import RVSmoother  # lazy: pulls torch (and diffusers inside the backbone)

    return RVSmoother.from_pretrained(name, weights_root=weights_root)  # never downloads


class SmoothHook:
    def __init__(self, mode: str, *, steps: int = 1, budget_s: float = 0.0, weights_root: str | None = None,
                 loader: Callable[[], Any] | None = None, checkpoint_loader: Callable[[str, str | None], Any] | None = None,
                 log: Callable[[str], None] | None = None, clock: Callable[[], float] | None = None, retry_every: int = RETRY_EVERY):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if mode != "off" and not (isinstance(steps, int) and 1 <= steps <= 4):
            raise ValueError("steps must be an integer in 1..4")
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
        self._crop_repainted = False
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

    @staticmethod
    def hole_crops(tri: np.ndarray, lock: np.ndarray, margin: int = CROP_MARGIN, gap: int = CROP_GAP) -> list:
        """Crops [(y0, y1, x0, x1)] that together contain every true hole (tri == UNKNOWN and not locked), each grown by 'margin' px of context and clipped to the frame.
        Holes are grouped by 8-connected components; boxes closer than 'gap' px are merged (repeated until stable). Returns [] when there is no true hole."""
        hole = (tri == UNKNOWN) & ~lock
        if not hole.any():
            return []
        h, w = hole.shape
        boxes = _component_boxes(hole)
        changed = True
        while changed:
            changed = False
            out: list = []
            for b in boxes:
                for i, o in enumerate(out):
                    if b[0] <= o[1] + gap and o[0] <= b[1] + gap and b[2] <= o[3] + gap and o[2] <= b[3] + gap:
                        out[i] = (min(o[0], b[0]), max(o[1], b[1]), min(o[2], b[2]), max(o[3], b[3]))
                        changed = True
                        break
                else:
                    out.append(b)
            boxes = out
        return [(max(0, y0 - margin), min(h, y1 + margin), max(0, x0 - margin), min(w, x1 + margin)) for (y0, y1, x0, x1) in boxes]

    def _smooth_crops(self, rv: np.ndarray, tri: np.ndarray, lock: np.ndarray) -> tuple[Any, tuple[Any, Any] | None, int]:
        """Amendment 8: smooth only the crops that contain true holes; paste every unlocked px of each crop (holes included) into a copy of rv; px outside every crop stay raw.
        Returns (out, fallback, n_crops). No true hole -> rv unchanged, no model call. A fallback in any crop is returned as the frame's fallback."""
        crops = self.hole_crops(tri, lock)
        if not crops:
            return rv.copy(), None, 0
        hole = (tri == UNKNOWN) & ~lock
        res = rv.copy()
        repainted = False
        for (y0, y1, x0, x1) in crops:
            sub_rv = np.ascontiguousarray(rv[y0:y1, x0:x1])
            sub_tri = np.ascontiguousarray(tri[y0:y1, x0:x1])
            out, fb = self._smooth(sub_rv, sub_tri)
            if fb is not None:
                return out, fb, len(crops)
            if not (isinstance(out, np.ndarray) and out.dtype == np.uint8 and out.shape == sub_rv.shape):
                return out, None, len(crops)  # apply() rejects it (bad output) exactly as for the full frame
            m = ~lock[y0:y1, x0:x1]  # every unlocked px of the crop takes the model's output, as in the full-frame path (the lock restore decides the rest)
            dst = res[y0:y1, x0:x1]
            dst[m] = out[m]
            if not np.array_equal(out[lock[y0:y1, x0:x1]], sub_rv[lock[y0:y1, x0:x1]]):
                repainted = True  # the smoother repainted drawn px inside this crop; apply_lock puts them back
        self._crop_repainted = repainted
        return res, None, len(crops)

    def _smooth(self, rv: np.ndarray, tri: np.ndarray) -> tuple[Any, tuple[Any, Any] | None]:
        """Run the smoother; returns (out, fallback) where fallback is None or (reason, error) when the smoother swallowed a model failure.

        Detection, most explicit first; an EXPLICIT status always wins, the counter is only a fallback when no status exists at all:
        (1) smooth(..., return_status=True) -> (out, status) when the signature names return_status (#361 e3d0920);
        (2) smoother.last_smooth_status (#361) or last_status, but only if it was refreshed by THIS call (a status object that is
        identical to the one seen before the call is stale: it belongs to an earlier call or another hook, N8);
        (3) only when (1) and (2) produced no status: the delta of #361's fallback counter (gvd.rv_diffuse.fallback.fallback_stats()['total'],
        process-wide, so another thread's fallback would trip it; the hook is single-threaded viz). An explicit healthy status is NOT
        overridden by the counter (N7: another RVSmoother instance or thread bumping the process-wide counter must not disable this hook).
        A bare "out == rv" is NOT used: strict smoothing legitimately
        returns rv when the frame has no true holes. The smoother gets a COPY of rv so an in-place smoother cannot corrupt the bit-exact restore."""
        sm = self._smoother
        src = rv.copy()
        before = _fallback_total()
        try:
            named = "return_status" in inspect.signature(sm.smooth).parameters
        except (TypeError, ValueError):
            named = False
        st = None
        prev = _last_status_attr(sm)
        prev_copy = _status_snapshot(prev)
        if named:
            res = sm.smooth(src, tri, steps=self.steps, return_status=True)
            if isinstance(res, tuple) and len(res) == 2:
                out, st = res
            else:
                out = res
        else:
            out = sm.smooth(src, tri, steps=self.steps)
            st = _last_status_attr(sm)
            if st is not None and st is prev and _status_snapshot(st) == prev_copy:
                st = None  # not refreshed by this call: stale (N8), do not read it as this call's result
        fb = _fallback_info(st)
        if fb is None and st is None and before is not None:  # counter = last resort, only when no explicit status exists (N7)
            after = _fallback_total()
            if after is not None and after > before:
                fb = ("counter", "runtime fallback counter increased")
        return out, fb

    def apply(self, rv: np.ndarray, tri: np.ndarray, elapsed_s: float = 0.0, lock: np.ndarray | None = None) -> np.ndarray:
        """Smoothed frame, or the SAME rv object when off / skipped / failed. lock = bool HxW drawn px (lock.drawn_mask). REQUIRED: without it the
        drawn set is undefined (tri != UNKNOWN misses the fills), so a missing lock returns the raw frame and disables the hook."""
        if self.mode == "off":
            return rv
        if self._failed:  # _fail() already set last = failed; a dead hook is never reported as a budget skip
            return rv
        try:
            ok_in = (isinstance(rv, np.ndarray) and rv.dtype == np.uint8 and rv.ndim == 3 and rv.shape[2] == 3 and isinstance(tri, np.ndarray)
                     and tri.shape == rv.shape[:2] and tri.dtype == np.uint8 and (tri.size == 0 or int(tri.max()) <= VALID))
            if not (isinstance(lock, np.ndarray) and lock.ndim == 2 and lock.shape == rv.shape[:2] and lock.dtype == np.bool_):
                ok_in = False
            if not ok_in:
                self._fail("bad input (rv must be HxWx3 uint8, mask HxW uint8 in 0..2, lock HxW bool REQUIRED, all the same size)")
                return rv
            if self.budget_s > 0:
                if elapsed_s >= self.budget_s:
                    return self._skip(rv)
                if self._pred is not None and elapsed_s + self._pred > self.budget_s and self._skips_in_row < self.retry_every:
                    return self._skip(rv)
            if not self.warm():
                return rv
            t0 = self._clock()
            out, fb, n_crops = self._smooth_crops(rv, tri, lock)
            dt = self._clock() - t0
            if fb is not None:  # the model failed inside smooth() and it returned rv: that is OUR failure (log once, disable, raw frames)
                self._fail(f"smoother fell back to raw ({fb[0] or 'unknown'}: {fb[1] or 'no error text'})")
                return rv
            if not (isinstance(out, np.ndarray) and out.dtype == np.uint8 and out.shape == rv.shape):
                self._fail(f"smoother returned {getattr(out, 'dtype', None)} {getattr(out, 'shape', None)}, need uint8 {rv.shape}")
                return rv
            status = "applied"
            locked = apply_lock(out, rv, lock, "hard")
            if not np.array_equal(locked, out) or self._crop_repainted:
                self.stats["guard_applied"] += 1  # the smoother repainted drawn px; they were put back
                status = "applied+lock"
            out = locked
            self._pred = dt if self._pred is None else EMA * dt + (1.0 - EMA) * self._pred
            self._skips_in_row = 0
            self.stats["applied"] += 1
            self.last = {"status": status, "smooth_ms": round(dt * 1e3, 2), "steps": self.steps, "crops": n_crops}
            return out
        except Exception as exc:  # noqa: BLE001  a smoother must never take the frame loop down
            self._fail(f"{type(exc).__name__}: {exc}")
            return rv

    def _skip(self, rv: np.ndarray) -> np.ndarray:
        self._skips_in_row += 1
        self.stats["skipped_budget"] += 1
        self.last = {"status": "skipped_budget"}
        return rv


def _component_boxes(mask: np.ndarray) -> list:
    """Bounding boxes (y0, y1, x0, x1), exclusive ends, of the 8-connected components of a bool mask. Pure numpy/python (no cv2 dependency here)."""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    boxes = []
    ys, xs = np.nonzero(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        seen[sy, sx] = True
        stack = [(sy, sx)]
        y0 = y1 = sy
        x0 = x1 = sx
        while stack:
            y, x = stack.pop()
            y0, y1, x0, x1 = min(y0, y), max(y1, y), min(x0, x), max(x1, x)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        boxes.append((y0, y1 + 1, x0, x1 + 1))
    return boxes


def make_hook(mode: str, **kw) -> SmoothHook | None:
    """None when mode is off (the caller then runs exactly the old code path)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "off":
        return None
    return SmoothHook(mode, **kw)
