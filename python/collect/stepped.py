"""``collect_scene_lanes.py --stepped``: pause BeamNG, step N physics ticks, read settled frames.

The wall-clock recorder reads the cameras while physics runs, so a frame is
older than the pose by an unknown render lag (0.1-0.3 s, 1-3 m at 10 m/s).
Stepped mode removes the unknown: the sim is paused, ``control.step(N, wait=True)``
advances exactly one tick period, then every camera is re-read until two
consecutive reads match (BeamNG renders a paused frame some wall time after the
step; a read right after ``step`` is not final, live: 60/60 ticks differ on a
0.3 s re-read). Pose is read while still paused, so image and pose share one sim time.

Clock: the pose rows' ``ego.sim_t`` is BeamNG's State sensor time (obj:getSimTime()).
It runs a constant ~0.667 s ahead of the Timer sensor. Every stepped stamp uses
that same State.time (``row["stepped"]["sim_t"]`` is a copy of ``row["ego"]["sim_t"]``);
``check_one_clock`` rejects a row that mixes in any other clock.

Signature: ``python.train.stale_frame_qc.frame_signature`` when it is importable
(not on main yet); else ``_local_signature``, the same definition byte for byte
(sha256 over repr((shape, dtype.str)) + bytes). TODO: drop ``_local_signature`` once stale_frame_qc is on main.
"""
from __future__ import annotations

import hashlib
from typing import Any, Callable

import numpy as np

CLOCK = "state.time"
SETTLE_RULE = "two_consecutive_equal_signatures"
DEFAULT_FPS = 60
DEFAULT_MAX_READS = 6
DEFAULT_GAP_S = 0.1


def steps_per_tick(period_s: float, fps: int = DEFAULT_FPS) -> int:
    """Physics steps in one tick period (0.1 s at 60 fps is 6). Not a whole number of steps is an error."""
    n = float(period_s) * float(fps)
    steps = int(round(n))
    if steps < 1 or abs(n - steps) > 1e-6:
        raise ValueError(f"tick period {period_s} s is not a whole number of steps at {fps} fps ({n:.4f})")
    return steps


def _local_signature(frame: Any) -> str:
    """stale_frame_qc.frame_signature on an array (origin/gvd/stale-frame-qc 399e655), byte for byte."""
    arr = np.ascontiguousarray(frame)
    h = hashlib.sha256()
    h.update(repr((tuple(int(v) for v in arr.shape), arr.dtype.str)).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def signature_fn() -> tuple[Callable[[Any], str], str]:
    """(signature function, name). stale_frame_qc's when importable, else the local sha256."""
    try:
        from python.train.stale_frame_qc import frame_signature  # type: ignore[import-not-found]

        return frame_signature, "python.train.stale_frame_qc.frame_signature"
    except Exception:
        return _local_signature, "local twin of stale_frame_qc.frame_signature (sha256 repr((shape,dtype.str))+bytes)"


class Stepper:
    """Paused, deterministic BeamNG: ``step()`` advances one tick period; ``close()`` always resumes."""

    def __init__(self, bng: Any, *, period_s: float = 0.1, fps: int = DEFAULT_FPS,
                 max_reads: int = DEFAULT_MAX_READS, gap_s: float = DEFAULT_GAP_S) -> None:
        self.bng = bng
        self.period_s = float(period_s)
        self.fps = int(fps)
        self.steps = steps_per_tick(self.period_s, self.fps)
        self.max_reads = max(2, int(max_reads))
        self.gap_s = max(0.0, float(gap_s))
        self.sig, sig_name = signature_fn()
        self.paused = False
        self._touched = False
        # "paused" (engaged) -> "settled" (cameras settled this tick) -> "stepped" (sim advanced).
        self.phase = "idle"
        # Goes into collect.json (run.pin["stepped"]); the counters are updated live.
        self.meta: dict[str, Any] = {
            "stepped": True,
            "steps_per_tick": self.steps,
            "fps": self.fps,
            "tick_period_s": self.period_s,
            "settle_rule": f"{SETTLE_RULE}(max_reads={self.max_reads},gap_s={self.gap_s})",
            "signature": sig_name,
            "clock": CLOCK,
            "stamp_mode": "stepped_sim_t",
            "bracket": "cams.<cid>.cap_lo=cap_est=cap_hi=ego.sim_t, cap_unc_s 0, cap_clock sim_state "
                       "(capture_stamp.stepped_stamp); unsettled or stale frames unstamped",
            "ticks": 0,
            "unsettled_frames": 0,
            "max_reads_seen": 0,
        }

    def engage(self) -> None:
        """set_deterministic + pause, once per (re)entry. Call after the car has settled."""
        if self.paused:
            return
        self._touched = True
        self.bng.settings.set_deterministic(self.fps)
        self.bng.control.pause()
        self.paused = True
        self.phase = "paused"

    def step(self) -> None:
        self.engage()
        self.bng.control.step(self.steps, wait=True)
        self.phase = "stepped"

    def mark_settled(self) -> None:
        """Cameras for this tick are settled; the per-tick poll block may run now."""
        self.phase = "settled"

    def require_settled(self, what: str) -> None:
        """Guard for anything polled per tick (vehicle state, traffic): after the settle, before the next step.

        Tick order in --stepped mode: step -> settle cams -> poll block (all of it, one sim time) -> row.
        A poll between ``step`` and the settle would read a pose the cameras have not caught up with.
        """
        if self.phase != "settled":
            raise RuntimeError(f"stepped: {what} before the camera settle (phase={self.phase}); it must come after settle_frames")

    def release(self) -> None:
        """Run the sim in real time again (level load, teleport, settle waits)."""
        if self.paused:
            self.paused = False
            self.phase = "idle"
            self.bng.control.resume()

    def close(self) -> None:
        """Always resume on exit, even when pause() itself failed half way."""
        if not self._touched:
            return
        self.paused = False
        try:
            self.bng.control.resume()
        except Exception as exc:  # noqa: BLE001 - exit path; say so, do not mask the real error
            print(f"collect stepped resume failed: {type(exc).__name__}: {exc}", flush=True)

    def note(self, info: dict[str, dict[str, Any]]) -> None:
        self.meta["ticks"] += 1
        for entry in info.values():
            self.meta["unsettled_frames"] += 0 if entry["settled"] else 1
            self.meta["max_reads_seen"] = max(self.meta["max_reads_seen"], int(entry["reads"]))


def settle_frames(
    poll: Callable[[], tuple[dict[str, Any], dict[str, Any], dict[str, str]]],
    sig: Callable[[Any], str],
    *,
    sleep: Callable[[float], None],
    now: Callable[[], float],
    max_reads: int = DEFAULT_MAX_READS,
    gap_s: float = DEFAULT_GAP_S,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, dict[str, Any]]]:
    """Re-read every camera until its last two reads match, at most ``max_reads`` times.

    Returns the last read's frames, stamps and drop reasons, plus per camera
    ``reads`` (the read that began the final run of matches; ``max_reads`` and
    ``settled False`` when none did), ``settle_s`` (wall seconds from the first
    read's start to that read), ``settled`` and ``first_differs`` (the first read
    was not the settled picture). A camera that hit the cap is never ``settled``.
    """
    t0 = now()
    last: dict[str, str] = {}
    first: dict[str, str] = {}
    since: dict[str, tuple[int, float] | None] = {}
    frames: dict[str, Any] = {}
    stamps: dict[str, Any] = {}
    reasons: dict[str, str] = {}
    reads = 0
    while reads < int(max_reads):
        frames, stamps, reasons = poll()
        reads += 1
        t = now() - t0
        for cid, image in frames.items():
            s = sig(image)
            first.setdefault(cid, s)
            if last.get(cid) == s:
                if since.get(cid) is None:
                    since[cid] = (reads, t)
            else:
                since[cid] = None
            last[cid] = s
        if frames and all(since.get(cid) is not None for cid in frames):
            break
        if reads < int(max_reads) and gap_s > 0.0:
            sleep(gap_s)
    info: dict[str, dict[str, Any]] = {}
    for cid in frames:
        got = since.get(cid)
        info[cid] = {
            "reads": got[0] if got else reads,
            "settle_s": round(got[1], 4) if got else round(now() - t0, 4),
            "settled": got is not None,
            "first_differs": first[cid] != last[cid],
            "sig": last[cid],
        }
    return frames, stamps, reasons, info


def stepped_block(sim_t: Any, steps: int, info: dict[str, dict[str, Any]], prev_sig: dict[str, str]) -> dict[str, Any]:
    """The row's ``stepped`` entry. ``sim_t`` MUST be the value written as ``ego.sim_t`` (State.time)."""
    cams: dict[str, Any] = {}
    for cid, entry in info.items():
        cams[cid] = {
            "reads": entry["reads"],
            "settle_s": entry["settle_s"],
            "settled": bool(entry["settled"]),
            "first_differs": bool(entry["first_differs"]),
            "same_as_prev_tick": prev_sig.get(cid) == entry["sig"],
        }
        prev_sig[cid] = entry["sig"]
    ok = isinstance(sim_t, (int, float)) and not isinstance(sim_t, bool)
    return {
        "clock": CLOCK if ok else None,
        "sim_t": float(sim_t) if ok else None,
        "steps": int(steps),
        "reads": max((e["reads"] for e in info.values()), default=0),
        "settle_s": round(max((e["settle_s"] for e in info.values()), default=0.0), 4),
        "unsettled": sorted(cid for cid, e in info.items() if not e["settled"]),
        "cams": cams,
    }


def check_one_clock(row: dict[str, Any]) -> None:
    """Raise ValueError unless the row's stamp is the pose row's own State.time.

    Fails closed: no stepped block, no clock, a clock that is not State.time, a
    missing ``ego.sim_t``, or a stamp that differs from it all raise.
    """
    block = row.get("stepped")
    ego_t = (row.get("ego") or {}).get("sim_t")
    if not isinstance(block, dict):
        raise ValueError("row has no stepped block")
    if block.get("clock") != CLOCK:
        raise ValueError(f"stamp clock is {block.get('clock')!r}, pose rows use {CLOCK!r}")
    if ego_t is None or block.get("sim_t") is None:
        raise ValueError("no sim clock on the row (ego.sim_t or stepped.sim_t is None)")
    if float(block["sim_t"]) != float(ego_t):
        raise ValueError(f"stamp sim_t {block['sim_t']} != pose ego.sim_t {ego_t}: two clocks mixed")
