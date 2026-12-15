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

Assumes the sim rate is ~constant inside one tick and that the frame was rendered inside its read
window (shared-memory render age is not modelled; see docs/c017_sim_stamp_prereg.md).
"""
from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Sequence

from python.data.capture_stamp import CLOCK_SIM, MAX_STAMP_AGE_S, _finite, ego_pose_at

SIM_KEYS = ("sim_lo", "sim_est", "sim_hi", "sim_how", "sim_clock")


def _none(how: str = "none") -> dict[str, Any]:
    return {"sim_lo": None, "sim_est": None, "sim_hi": None, "sim_how": how, "sim_clock": None}


def map_window(prev: tuple[float, float] | None, cur: tuple[float, float] | None,
               pc_before: Any, pc_after: Any) -> dict[str, Any]:
    """Sim stamp of one read window between two (perf, sim) anchors; sim_how "read" or "none"."""
    b, a = _finite(pc_before), _finite(pc_after)
    if prev is None or cur is None or b is None or a is None or a < b:
        return _none()
    (p0, s0), (p1, s1) = prev, cur
    if not (p1 > p0 and s1 > s0) or p1 - p0 > MAX_STAMP_AGE_S:
        return _none()
    if not (p0 <= b and a <= p1):
        return _none()
    k = (s1 - s0) / (p1 - p0)
    lo, hi = s0 + (b - p0) * k, s0 + (a - p0) * k
    return {"sim_lo": round(lo, 6), "sim_est": round(0.5 * (lo + hi), 6), "sim_hi": round(hi, 6),
            "sim_how": "read", "sim_clock": CLOCK_SIM}


class SimStamper:
    """Per-run state: the previous tick's ego anchor and each camera's last sim stamp."""

    def __init__(self) -> None:
        self.prev: tuple[float, float] | None = None
        self.last: dict[str, dict[str, Any]] = {}

    def tick(self, stamps: MutableMapping[str, Any], ego_pc0: Any, ego_pc1: Any, sim_t: Any) -> float | None:
        """Stamp every camera read of this tick in place; returns this tick's ego anchor perf (ego.sim_pc)."""
        b, a, s = _finite(ego_pc0), _finite(ego_pc1), _finite(sim_t)
        cur = None if b is None or a is None or s is None or a < b else (0.5 * (a + b), s)
        for cid, st in stamps.items():
            if not isinstance(st, MutableMapping):
                continue
            key = str(cid)
            if st.get("cap_how") == "repeat" and key in self.last:
                fields = dict(self.last[key])
                if fields.get("sim_est") is not None:
                    fields["sim_how"] = "repeat"
            else:
                fields = map_window(self.prev, cur, st.get("pc_before"), st.get("pc_after"))
                self.last[key] = fields
            st.update(fields)
        self.prev = cur
        return None if cur is None else round(cur[0], 6)


def cam_sim_t(row: Mapping[str, Any], cam: str) -> float | None:
    """The camera's sim-clock capture estimate, or None (old clip, flag off, unstamped)."""
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams, Mapping) else None
    if not isinstance(meta, Mapping) or meta.get("sim_clock") != CLOCK_SIM:
        return None
    return _finite(meta.get("sim_est"))


def pose_at_cam(rows: Sequence[Mapping[str, Any]], k: int, cam: str) -> dict[str, Any] | None:
    """Ego pose at the camera's sim stamp (capture_stamp.ego_pose_at on ego.sim_t); None -> use the row pose."""
    t = cam_sim_t(rows[k], cam)
    return None if t is None else ego_pose_at(rows, k, t, CLOCK_SIM)
