"""--sim-stamp (default off): camera frames stamped in the pose's own clock.

The pose of a row is read from BeamNG's State sensor; its clock is State.time (ego.sim_t,
capture_stamp.CLOCK_SIM). Unstepped, a camera is read on the perf_counter clock (cams.<cid>.pc_before /
pc_after, python/data/capture_stamp.capture_bracket) a variable 0.1-0.3 s before the pose. This module maps
each camera read window onto the sim clock through the two ego polls around it:

    anchor = (perf middle of the ego poll, ego.sim_t)        one per tick (ego.sim_pc is written)
    sim(pc) = s0 + (pc - p0) * (s1 - s0) / (p1 - p0)         previous tick's anchor -> this tick's

so sim_lo/sim_hi are the read window in sim seconds and sim_est its middle. Never extrapolated: a read
outside the two anchors, a missing anchor or window, sim time not advancing, or anchors more than
MAX_STAMP_AGE_S apart -> sim_how "none" and sim_* None (row pose fallback). A re-served picture
(capture_bracket cap_how "repeat": same frame signature as the camera's previous read) keeps the previous
read's sim stamp, sim_how "repeat". The wall clock stays where it was (cams.<cid>.t, row t).

Each stamp declares its own uncertainty: the State sample can sit anywhere inside the ego read window, or up to
state_age_s before it (a cached State; clip015's State.time is on a 0.1 s grid), and the picture anywhere inside the
camera's read window, or up to render_age_s before it, so sim_unc_s = k * (max ego half-window of the two anchors +
state_age_s + camera half-window + render_age_s), k = sim s per perf s (the larger of this interval's k and the previous
interval's: an anchor's offset is in sim seconds at its own local rate). The two ages are DECLARED bounds (recorder args
--sim-state-age-s / --sim-render-age-s, both default 0.1 = unproven, conservative: every live stamp is then "wide" until
the live probes P-A / P-B establish smaller bounds; docs/c017_sim_stamp_prereg.md Amendment 4 B1) and are written next to
each stamp (sim_state_age_s, sim_render_age_s). A stamp with sim_unc_s > SIM_UNC_MAX_S (0.02 s, the bar) is sim_how
"wide": it is written, but the loader does not use it (row pose fallback). A repeat of a wide stamp stays wide.
(Traced in logs/c017/trace_inwindow.log: the pose error equals k * (true sample instant - window middle),
which the recorder cannot observe; it cannot be fixed at the source, only bounded and declared.)

Assumes the sim rate is ~constant inside one tick. The estimate itself is not shifted by the ages (only the declared
uncertainty grows).
"""
from __future__ import annotations

import math
from typing import Any, Mapping, MutableMapping, Sequence

from python.data.capture_stamp import CLOCK_SIM, MAX_STAMP_AGE_S, _finite, ego_pose_at

SIM_KEYS = ("sim_lo", "sim_est", "sim_hi", "sim_how", "sim_clock", "sim_unc_s", "sim_state_age_s", "sim_render_age_s")
DEFAULT_STATE_AGE_S = 0.1  # unproven; clip015 State.time sits on a 0.1 s grid (a cached State can be that old)
DEFAULT_RENDER_AGE_S = 0.1  # unproven; clip015 re-serves frames at ~0.125 s read gaps
SIM_UNC_MAX_S = 0.02  # the preregistered bar; a stamp declaring more is "wide" and not used
USABLE_HOW = ("read", "repeat")


def _age(v: Any, name: str) -> float:
    a = _finite(v)
    if a is None or a < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
    return float(a)


def _none(how: str = "none", state_age_s: float = DEFAULT_STATE_AGE_S, render_age_s: float = DEFAULT_RENDER_AGE_S) -> dict[str, Any]:
    return {"sim_lo": None, "sim_est": None, "sim_hi": None, "sim_how": how, "sim_clock": None, "sim_unc_s": None,
            "sim_state_age_s": state_age_s, "sim_render_age_s": render_age_s}


def map_window(prev: tuple[float, ...] | None, cur: tuple[float, ...] | None,
               pc_before: Any, pc_after: Any, state_age_s: float = DEFAULT_STATE_AGE_S,
               render_age_s: float = DEFAULT_RENDER_AGE_S) -> dict[str, Any]:
    """Sim stamp of one read window between two anchors (perf, sim[, half-window of that ego read]).

    sim_how "read" (declared uncertainty within the bar), "wide" (above it) or "none"."""
    state_age_s, render_age_s = _age(state_age_s, "state_age_s"), _age(render_age_s, "render_age_s")
    b, a = _finite(pc_before), _finite(pc_after)
    if prev is None or cur is None or b is None or a is None or a < b:
        return _none(state_age_s=state_age_s, render_age_s=render_age_s)
    p0, s0 = prev[0], prev[1]
    p1, s1 = cur[0], cur[1]
    hw = max(float(prev[2]) if len(prev) > 2 else 0.0, float(cur[2]) if len(cur) > 2 else 0.0)
    if not (p1 > p0 and s1 > s0) or p1 - p0 > MAX_STAMP_AGE_S:
        return _none(state_age_s=state_age_s, render_age_s=render_age_s)
    if not (p0 <= b and a <= p1):
        return _none(state_age_s=state_age_s, render_age_s=render_age_s)
    k = (s1 - s0) / (p1 - p0)
    # The anchors' own offsets (half-window, State age) are in sim seconds at the LOCAL rate of each anchor; the interpolation weights them
    # (1-w, w), so the error is bounded by the larger anchor rate. The previous interval's rate (anchor[3], when known) is the earlier anchor's.
    k_unc = max(k, float(prev[3])) if len(prev) > 3 and prev[3] is not None and math.isfinite(float(prev[3])) else k
    lo, hi = s0 + (b - p0) * k, s0 + (a - p0) * k
    unc = k_unc * (hw + state_age_s + 0.5 * (a - b) + render_age_s)
    return {"sim_lo": round(lo, 6), "sim_est": round(0.5 * (lo + hi), 6), "sim_hi": round(hi, 6),
            "sim_how": "read" if unc <= SIM_UNC_MAX_S else "wide", "sim_clock": CLOCK_SIM, "sim_unc_s": round(unc, 6),
            "sim_state_age_s": state_age_s, "sim_render_age_s": render_age_s}


class SimStamper:
    """Per-run state: the previous tick's ego anchor and each camera's last sim stamp."""

    def __init__(self, state_age_s: float = DEFAULT_STATE_AGE_S, render_age_s: float = DEFAULT_RENDER_AGE_S) -> None:
        self.state_age_s, self.render_age_s = _age(state_age_s, "state_age_s"), _age(render_age_s, "render_age_s")
        self.prev: tuple[float, float, float, float | None] | None = None
        self.last: dict[str, dict[str, Any]] = {}

    def _rate_to(self, pc: float, s: float) -> float | None:
        """k of the interval ending at this anchor (None without a valid previous anchor)."""
        if self.prev is None or not (pc > self.prev[0] and s > self.prev[1]):
            return None
        return (s - self.prev[1]) / (pc - self.prev[0])

    def tick(self, stamps: MutableMapping[str, Any], ego_pc0: Any, ego_pc1: Any, sim_t: Any) -> float | None:
        """Stamp every camera read of this tick in place; returns this tick's ego anchor perf (ego.sim_pc)."""
        b, a, s = _finite(ego_pc0), _finite(ego_pc1), _finite(sim_t)
        cur = None if b is None or a is None or s is None or a < b else (0.5 * (a + b), s, 0.5 * (a - b), self._rate_to(0.5 * (a + b), s))
        for cid, st in stamps.items():
            if not isinstance(st, MutableMapping):
                continue
            key = str(cid)
            if st.get("cap_how") == "repeat" and key in self.last:
                fields = dict(self.last[key])
                if fields.get("sim_how") == "read":
                    fields["sim_how"] = "repeat"  # a repeat of a wide (or none) stamp stays wide (none)
            else:
                fields = map_window(self.prev, cur, st.get("pc_before"), st.get("pc_after"), self.state_age_s, self.render_age_s)
                self.last[key] = fields
            st.update(fields)
        self.prev = cur
        return None if cur is None else round(cur[0], 6)


def cam_sim_t(row: Mapping[str, Any], cam: str) -> float | None:
    """The camera's sim-clock capture estimate, or None (old clip, flag off, unstamped, or a "wide" stamp)."""
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams, Mapping) else None
    if not isinstance(meta, Mapping) or meta.get("sim_clock") != CLOCK_SIM or meta.get("sim_how") not in USABLE_HOW:
        return None
    return _finite(meta.get("sim_est"))


def pose_at_cam(rows: Sequence[Mapping[str, Any]], k: int, cam: str) -> dict[str, Any] | None:
    """Ego pose at the camera's sim stamp (capture_stamp.ego_pose_at on ego.sim_t); None -> use the row pose."""
    t = cam_sim_t(rows[k], cam)
    return None if t is None else ego_pose_at(rows, k, t, CLOCK_SIM)
