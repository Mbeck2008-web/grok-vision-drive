"""Per-camera update-rate log: BeamNG's requested update time / priority and a rolling repeat%.

What it writes (one JSON object per line, ``"kind": "cam_rate"``, ``"ev"`` names the row):

* ``attach``  the first time a camera object is read (also after a respawn re-attach):
  ``requested_update_s`` = ``Camera.get_requested_update_time()``, ``update_priority`` =
  ``Camera.get_update_priority()`` (0 = highest). A value is ``null`` when the getter is missing
  (old beamngpy) or raised; ``getters`` says which exist.
* ``getters`` every ``GETTER_PERIOD_S`` (30 s) of clock time: the same two values per camera, plus
  the rolling repeat% and the error counters.
* ``regime``  every ``REGIME_PERIOD_S`` (1 s): per camera ``repeat_pct`` / ``n`` / ``n_repeat`` over
  the last ``WINDOW_FRAMES`` frames. ``render_fps`` is only present when a render getter was
  injected and returned a number.
* ``render``  once at the start: ``render_fps='unmeasured'`` plus the reason. beamngpy 1.36 has
  no game-engine frame-time / fps getter (only ``set_fps_limit``) and the mod exposes none, so
  there is no render number. No sim_t-vs-wall proxy is computed: that measures physics keeping
  up, not render rate.

Repeat definition = the analyzer's (``analyze_loopprof.unique_from_state``): a saved frame is a
repeat when its ``frame_sig`` equals the previous frame's. ``frame_sig`` is
``python.data.capture_stamp.frame_sig``, the same signature the recorder stamps ``cap_how`` with.
The first frame of a camera has no predecessor: counted in ``n``, never a repeat. A frame whose
signature could not be computed is skipped (``n_nosig``) and does not break the chain.

Cost: per frame one dict lookup, one string compare and one clock read. The two getters are GE
socket round trips and run only at attach and every 30 s, never per tick. Every getter, render
getter, sink write and the observe body itself is exception-guarded with a counter, so a failure
here can never stop the recorder loop.

Rows go to the sink file (append, one open per row) and the attach / getters / render rows are
echoed once to the rig log as ``collect cam_rate {json}``.
"""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

GETTER_PERIOD_S = 30.0
REGIME_PERIOD_S = 1.0
WINDOW_FRAMES = 100
KIND = "cam_rate"
RENDER_UNMEASURED = "unmeasured"
RENDER_UNMEASURED_REASON = (
    "beamngpy 1.36 has no game-engine frame-time/fps getter (only set_fps_limit) and the gvd mod "
    "exposes none; no sim_t-vs-wall proxy is emitted"
)


class _CamState:
    __slots__ = ("cam", "prev_sig", "win", "n_repeat", "n_frames", "n_nosig")

    def __init__(self, cam: Any, window: int) -> None:
        self.cam = cam
        self.prev_sig: str | None = None
        self.win: deque[int] = deque(maxlen=window)
        self.n_repeat = 0  # repeats currently inside the window
        self.n_frames = 0  # frames seen, whole run
        self.n_nosig = 0

    def push(self, sig: str | None) -> None:
        if sig is None:
            self.n_nosig += 1
            return
        rep = 1 if (self.prev_sig is not None and sig == self.prev_sig) else 0
        self.prev_sig = sig
        self.n_frames += 1
        if len(self.win) == self.win.maxlen:
            self.n_repeat -= self.win[0]
        self.win.append(rep)
        self.n_repeat += rep

    def regime(self) -> dict[str, Any]:
        n = len(self.win)
        return {
            "repeat_pct": (100.0 * self.n_repeat / n) if n else None,
            "n": n,
            "n_repeat": self.n_repeat,
        }


def _call_getter(cam: Any, name: str) -> tuple[bool, float | None, bool]:
    """(getter exists, value or None, raised or returned a non-number)."""
    fn = getattr(cam, name, None)
    if not callable(fn):
        return False, None, False
    try:
        v = fn()
        if isinstance(v, bool):
            return True, None, True
        out = float(v)
        if out != out or out in (float("inf"), float("-inf")):
            return True, None, True
        return True, out, False
    except Exception:  # noqa: BLE001 - a getter must never reach the recorder loop
        return True, None, True


class CamRateLog:
    def __init__(
        self,
        sink: Path | str | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        window: int = WINDOW_FRAMES,
        getter_period_s: float = GETTER_PERIOD_S,
        regime_period_s: float = REGIME_PERIOD_S,
        render_fps_getter: Callable[[], Any] | None = None,
        echo: Callable[[str], None] | None = None,
    ) -> None:
        self.sink = Path(sink) if sink is not None else None
        self._clock = clock
        self._wall = wall
        self._window = max(1, int(window))
        self._getter_period = float(getter_period_s)
        self._regime_period = float(regime_period_s)
        self._render_getter = render_fps_getter
        self._echo = echo if echo is not None else (lambda line: print(line, flush=True))
        self._cams: dict[str, _CamState] = {}
        self._next_getters: float | None = None
        self._next_regime: float | None = None
        self._render_logged = False
        self.getter_errors: dict[str, dict[str, int]] = {}
        self.render_getter_errors = 0
        self.sink_errors = 0
        self.internal_errors = 0
        self.rows = 0

    # -- output ------------------------------------------------------------------------------
    def _emit(self, row: dict[str, Any], *, echo: bool) -> None:
        row = {"kind": KIND, **row, "t_mono": round(self._clock(), 6), "t_wall": round(self._wall(), 6)}
        text = json.dumps(row, sort_keys=True, separators=(",", ":"))
        self.rows += 1
        if self.sink is not None:
            try:
                with open(self.sink, "a", encoding="utf-8", newline="\n") as handle:
                    handle.write(text + "\n")
            except Exception:  # noqa: BLE001
                self.sink_errors += 1
        if echo:
            try:
                self._echo(f"collect {KIND} {text}")
            except Exception:  # noqa: BLE001
                self.sink_errors += 1

    # -- getters -----------------------------------------------------------------------------
    def _read_getters(self, cid: str, cam: Any) -> dict[str, Any]:
        errs = self.getter_errors.setdefault(cid, {"rut": 0, "prio": 0})
        have_r, rut, bad_r = _call_getter(cam, "get_requested_update_time")
        have_p, prio, bad_p = _call_getter(cam, "get_update_priority")
        errs["rut"] += int(bad_r)
        errs["prio"] += int(bad_p)
        return {
            "requested_update_s": rut,
            "update_priority": prio,
            "getters": {"rut": have_r, "prio": have_p},
        }

    def _errors_snapshot(self) -> dict[str, Any]:
        return {
            "getter_errors": {cid: dict(v) for cid, v in sorted(self.getter_errors.items())},
            "render_getter_errors": self.render_getter_errors,
            "sink_errors": self.sink_errors,
            "internal_errors": self.internal_errors,
        }

    # -- the hook ----------------------------------------------------------------------------
    def observe(self, cid: str, cam: Any, sig: str | None) -> None:
        """One saved frame of camera ``cid`` with signature ``sig``. Never raises."""
        try:
            self._observe(str(cid), cam, sig)
        except Exception:  # noqa: BLE001
            self.internal_errors += 1

    def _observe(self, cid: str, cam: Any, sig: str | None) -> None:
        now = self._clock()
        if not self._render_logged:
            self._render_logged = True
            if self._render_getter is None:
                self._emit(
                    {"ev": "render", "render_fps": RENDER_UNMEASURED, "reason": RENDER_UNMEASURED_REASON},
                    echo=True,
                )
        st = self._cams.get(cid)
        if st is None or st.cam is not cam:
            # First read, or a re-attach after respawn: a new sensor, a new chain, a fresh attach row.
            st = _CamState(cam, self._window)
            self._cams[cid] = st
            self._emit({"ev": "attach", "cam": cid, **self._read_getters(cid, cam)}, echo=True)
        st.push(sig)
        if self._next_getters is None:
            self._next_getters = now + self._getter_period
            self._next_regime = now + self._regime_period
        if now >= self._next_getters:
            self._next_getters = now + self._getter_period
            cams: dict[str, Any] = {}
            for k, s in self._cams.items():
                cams[k] = {**self._read_getters(k, s.cam), **s.regime(), "n_frames": s.n_frames, "n_nosig": s.n_nosig}
            self._emit({"ev": "getters", "cams": cams, **self._errors_snapshot()}, echo=True)
        if self._next_regime is not None and now >= self._next_regime:
            self._next_regime = now + self._regime_period
            row: dict[str, Any] = {"ev": "regime", "cams": {k: s.regime() for k, s in self._cams.items()}}
            if self._render_getter is not None:
                row["render_fps"] = self._read_render()
            self._emit(row, echo=False)

    def _read_render(self) -> float | None:
        try:
            v = self._render_getter()  # type: ignore[misc]
            if v is None or isinstance(v, bool):
                return None
            out = float(v)
            return out if out == out and out not in (float("inf"), float("-inf")) else None
        except Exception:  # noqa: BLE001
            self.render_getter_errors += 1
            return None


_LOG: CamRateLog | None = None


def configure(sink: Path | str | None, **kw: Any) -> CamRateLog:
    """Turn the log on for this run (a fresh log; the previous one is dropped)."""
    global _LOG
    _LOG = CamRateLog(sink, **kw)
    return _LOG


def reset() -> None:
    global _LOG
    _LOG = None


def current() -> CamRateLog | None:
    return _LOG


def observe(cid: str, cam: Any, sig: str | None) -> None:
    """Recorder hook. A no-op until ``configure`` was called (tests and other callers see no change)."""
    log = _LOG
    if log is not None:
        log.observe(cid, cam, sig)
