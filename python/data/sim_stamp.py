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
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Sequence

from python.data.capture_stamp import CLOCK_SIM, MAX_STAMP_AGE_S, _finite, ego_pose_at

SIM_KEYS = ("sim_lo", "sim_est", "sim_hi", "sim_how", "sim_clock", "sim_unc_s", "sim_state_age_s", "sim_render_age_s", "sim_rate_max_s",
            "sim_probe_ref", "sim_probe_sha256")
DEFAULT_STATE_AGE_S = 0.1  # unproven; clip015 State.time sits on a 0.1 s grid (a cached State can be that old)
DEFAULT_RENDER_AGE_S = 0.1  # unproven; clip015 re-serves frames at ~0.125 s read gaps
DEFAULT_RATE_MAX_S = 3.0  # unproven declared ceiling on sim s per perf s (clip015: 0.3 sim s steps over 0.12 s wall gaps = 2.5); Amendment 5b
AGE_FLOOR_S = 0.1  # committed floor (Amendment 5 F1; RATIFIED by GVD 11:35): declared ages below it, or a ceiling below DEFAULT_RATE_MAX_S, need verified probe results
SIM_UNC_MAX_S = 0.02  # the preregistered bar; a stamp declaring more is "wide" and not used
USABLE_HOW = ("read", "repeat")


def _age(v: Any, name: str) -> float:
    a = _finite(v)
    if a is None or a < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
    return float(a)


def _rate(v: Any) -> float | None:
    if v is None:
        return None
    r = _finite(v)
    if r is None or r <= 0.0:
        raise ValueError(f"rate_max_s must be a finite number > 0, got {v!r}")
    return float(r)


def _none(how: str = "none", state_age_s: float = DEFAULT_STATE_AGE_S, render_age_s: float = DEFAULT_RENDER_AGE_S,
          rate_max_s: float | None = None) -> dict[str, Any]:
    return {"sim_lo": None, "sim_est": None, "sim_hi": None, "sim_how": how, "sim_clock": None, "sim_unc_s": None,
            "sim_state_age_s": state_age_s, "sim_render_age_s": render_age_s, "sim_rate_max_s": rate_max_s}


def map_window(prev: tuple[float, ...] | None, cur: tuple[float, ...] | None,
               pc_before: Any, pc_after: Any, state_age_s: float = DEFAULT_STATE_AGE_S,
               render_age_s: float = DEFAULT_RENDER_AGE_S, rate_max_s: float | None = None) -> dict[str, Any]:
    """Sim stamp of one read window between two anchors (perf, sim[, half-window of that ego read]).

    sim_how "read" (declared uncertainty within the bar), "wide" (above it) or "none"."""
    state_age_s, render_age_s = _age(state_age_s, "state_age_s"), _age(render_age_s, "render_age_s")
    rate_max_s = _rate(rate_max_s)
    b, a = _finite(pc_before), _finite(pc_after)
    if prev is None or cur is None or b is None or a is None or a < b:
        return _none(state_age_s=state_age_s, render_age_s=render_age_s, rate_max_s=rate_max_s)
    p0, s0 = prev[0], prev[1]
    p1, s1 = cur[0], cur[1]
    hw = max(float(prev[2]) if len(prev) > 2 else 0.0, float(cur[2]) if len(cur) > 2 else 0.0)
    if not (p1 > p0 and s1 > s0) or p1 - p0 > MAX_STAMP_AGE_S:
        return _none(state_age_s=state_age_s, render_age_s=render_age_s, rate_max_s=rate_max_s)
    if not (p0 <= b and a <= p1):
        return _none(state_age_s=state_age_s, render_age_s=render_age_s, rate_max_s=rate_max_s)
    k = (s1 - s0) / (p1 - p0)
    # The anchors' own offsets (half-window, State age) are in sim seconds at the LOCAL rate of each anchor; the interpolation weights them
    # (1-w, w), so the error is bounded by the larger anchor rate. The previous interval's rate (anchor[3], when known) is the earlier anchor's.
    k_unc = max(k, float(prev[3])) if len(prev) > 3 and prev[3] is not None and math.isfinite(float(prev[3])) else k
    if rate_max_s is not None:
        k_unc = max(k_unc, rate_max_s)  # a DECLARED ceiling on the local rate (Amendment 5b): the neighbour-rate max above is only a fit
    lo, hi = s0 + (b - p0) * k, s0 + (a - p0) * k
    unc = k_unc * (hw + state_age_s + 0.5 * (a - b) + render_age_s)
    if rate_max_s is not None:
        # chord term (N2, Amendment 7): the sim rate may change INSIDE the anchor interval. If it stays within [0, ceiling], the true sim time
        # differs from the chord by at most ceiling * (p1 - p0).
        unc += rate_max_s * (p1 - p0)
    return {"sim_lo": round(lo, 6), "sim_est": round(0.5 * (lo + hi), 6), "sim_hi": round(hi, 6),
            "sim_how": "read" if unc <= SIM_UNC_MAX_S else "wide", "sim_clock": CLOCK_SIM, "sim_unc_s": round(unc, 6),
            "sim_state_age_s": state_age_s, "sim_render_age_s": render_age_s, "sim_rate_max_s": rate_max_s}


class SimStamper:
    """Per-run state: the previous tick's ego anchor and each camera's last sim stamp."""

    def __init__(self, state_age_s: float = DEFAULT_STATE_AGE_S, render_age_s: float = DEFAULT_RENDER_AGE_S,
                 rate_max_s: float | None = DEFAULT_RATE_MAX_S, probe_ref: str | None = None, probe_sha256: str | None = None) -> None:
        self.state_age_s, self.render_age_s = _age(state_age_s, "state_age_s"), _age(render_age_s, "render_age_s")
        self.rate_max_s = _rate(rate_max_s)
        self.probe_ref, self.probe_sha256 = probe_ref, probe_sha256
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
                fields = map_window(self.prev, cur, st.get("pc_before"), st.get("pc_after"), self.state_age_s, self.render_age_s, self.rate_max_s)
                fields["sim_probe_ref"], fields["sim_probe_sha256"] = self.probe_ref, self.probe_sha256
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
    if not meta.get("sim_probe_ref") or not meta.get("sim_probe_sha256"):
        return None  # N3: a stamp from a recording without --sim-probe-ref is never used as exact (the loader cannot verify ages itself)
    return _finite(meta.get("sim_est"))


def pose_at_cam(rows: Sequence[Mapping[str, Any]], k: int, cam: str) -> dict[str, Any] | None:
    """Ego pose at the camera's sim stamp (capture_stamp.ego_pose_at on ego.sim_t); None -> use the row pose."""
    t = cam_sim_t(rows[k], cam)
    return None if t is None else ego_pose_at(rows, k, t, CLOCK_SIM)


# ---- declared ages / ceiling must be backed by probe results before a live checker will judge a recording (Amendment 5 F1 / 5b) -----------------

PROBE_SCHEMA = "c017_probe_v1"
PROBE_MIN_N = 100  # RATIFIED by GVD 11:35
PROBES = (("P-A", "state_age_max_s", "sim_state_age_s"), ("P-B", "render_age_max_s", "sim_render_age_s"), ("P-R", "sim_rate_max", "sim_rate_max_s"))


def read_probe(ref: str, sha: str, clip_dir: Path, repo: Path) -> tuple[dict[str, float] | None, list[str]]:
    """Verify a probe-results file named by a stamp: found, sha256 equal to the one recorded, schema valid. Returns ({stamp key: measured max}, reasons)."""
    cands = [Path(ref)] if Path(ref).is_absolute() else [Path(clip_dir) / ref, Path(repo) / ref]
    path = next((c for c in cands if c.is_file()), None)
    if path is None:
        return None, [f"probe results file {ref!r} not found"]
    try:
        raw = path.read_bytes()
    except OSError:
        return None, [f"probe results file {ref!r} unreadable"]
    if hashlib.sha256(raw).hexdigest() != sha:
        return None, [f"probe results file {ref!r} sha256 does not match the sim_probe_sha256 recorded on the stamps (edited after recording?)"]
    try:
        doc = json.loads(raw.decode("utf-8"))
        assert isinstance(doc, dict) and doc.get("schema") == PROBE_SCHEMA and isinstance(doc.get("probes"), dict)
    except (ValueError, AssertionError, UnicodeDecodeError):
        return None, [f"probe results file {ref!r} is not a {PROBE_SCHEMA} document"]
    out: dict[str, float] = {}
    for name, field, key in PROBES:
        p = doc["probes"].get(name)
        v = _finite(p.get(field)) if isinstance(p, dict) else None
        n = p.get("n") if isinstance(p, dict) else None
        if v is None or v < 0.0 or (key == "sim_rate_max_s" and v <= 0.0) or not isinstance(n, int) or isinstance(n, bool) or n < PROBE_MIN_N:
            return None, [f"probe results file {ref!r}: probe {name} needs a finite {field} and n >= {PROBE_MIN_N}"]
        out[key] = float(v)
    return out, []


def ages_gate(metas: Sequence[Mapping[str, Any]], clip_dir: Path, repo: Path) -> tuple[list[str], dict[str, Any]]:
    """NOT JUDGED reasons for the declared ages / rate ceiling of a stamped recording. No verified probe reference = never judged."""
    why: list[str] = []
    st = [m for m in metas if isinstance(m, Mapping) and "sim_how" in m]
    info: dict[str, Any] = {"declared_ages_state_render": [], "declared_rate_max": []}
    if not st:
        return why, info
    trip, bad_age, bad_rate = set(), 0, 0
    for m in st:
        a, b, r = _finite(m.get("sim_state_age_s")), _finite(m.get("sim_render_age_s")), _finite(m.get("sim_rate_max_s"))
        bad_age += a is None or b is None or a < 0 or b < 0
        bad_rate += r is None or r <= 0
        trip.add((a, b, r, m.get("sim_probe_ref"), m.get("sim_probe_sha256")))
    info["declared_ages_state_render"] = sorted({(t[0], t[1]) for t in trip if t[0] is not None and t[1] is not None})
    info["declared_rate_max"] = sorted({t[2] for t in trip if t[2] is not None})
    if bad_age:
        why.append(f"{bad_age} stamped frames carry no valid declared ages (sim_state_age_s / sim_render_age_s): not judged")
    if bad_rate:
        why.append(f"{bad_rate} stamped frames carry no valid declared sim_rate_max_s (rate ceiling): not judged")
    if bad_age or bad_rate:
        return why, info
    refs = {(t[3], t[4]) for t in trip}
    if len(refs) > 1:
        why.append("stamps reference more than one probe results file (or only some do): not judged")
        return why, info
    ref, sha = next(iter(refs))
    if ref is None or sha is None:
        low = any(t[0] < AGE_FLOOR_S or t[1] < AGE_FLOOR_S or t[2] < DEFAULT_RATE_MAX_S for t in trip)
        why.append(("declared ages / rate ceiling are below the committed floor (%.1f s, %.1f s, %.1f) with no probe results: refused" % (AGE_FLOOR_S, AGE_FLOOR_S, DEFAULT_RATE_MAX_S))
                   if low else "declared ages / rate ceiling are unproven (no probe results P-A / P-B / P-R referenced): not judged")
        return why, info
    measured, reasons = read_probe(str(ref), str(sha), Path(clip_dir), Path(repo))
    if measured is None:
        return why + reasons, info
    info["probe_measured"] = measured
    for t in trip:
        for i, key in enumerate(("sim_state_age_s", "sim_render_age_s", "sim_rate_max_s")):
            if t[i] < measured[key]:
                why.append(f"declared {key} {t[i]} is below the probe-measured maximum {measured[key]}")
    return why, info


def observed_rate_gate(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], dict[str, Any]]:
    """NOT JUDGED reasons when the OBSERVED local sim rate of a stamped recording exceeds the declared ceiling (GVD ruling 11:35, Amendment 6).

    Observed rate of an interval = (ego.sim_t[i] - ego.sim_t[i-1]) / (ego.sim_pc[i] - ego.sim_pc[i-1]) between consecutive rows, both recorded.
    Nothing is clamped: the declared ceiling is only compared. Fail closed: a stamped row without a finite ego.sim_pc / ego.sim_t, or a recording
    with no usable interval, is NOT JUDGED too. Sim time standing still or going back is rate 0 (not over)."""
    why: list[str] = []
    info: dict[str, Any] = {}
    stamped_rows = [r for r in rows if isinstance(r, Mapping) and isinstance(r.get("cams"), Mapping)
                    and any(isinstance(m, Mapping) and "sim_how" in m for m in r["cams"].values())]
    if not stamped_rows:
        return why, info
    anchors: list[tuple[float, float] | None] = []
    missing = 0
    for r in rows:
        ego = r.get("ego") if isinstance(r, Mapping) and isinstance(r.get("ego"), Mapping) else {}
        pc, st = _finite(ego.get("sim_pc")), _finite(ego.get("sim_t"))
        anchors.append(None if pc is None or st is None else (pc, st))
    for r in stamped_rows:
        ego = r.get("ego") if isinstance(r.get("ego"), Mapping) else {}
        missing += _finite(ego.get("sim_pc")) is None or _finite(ego.get("sim_t")) is None
    if missing:
        why.append(f"{missing} stamped rows carry no finite ego.sim_pc / ego.sim_t: the observed sim rate cannot be computed, not judged")
        return why, info
    declared = [_finite(m.get("sim_rate_max_s")) for r in stamped_rows for m in r["cams"].values() if isinstance(m, Mapping) and "sim_how" in m]
    declared = [d for d in declared if d is not None and d > 0]
    if not declared:
        return why, info  # ages_gate already reports the missing ceiling
    ceiling = min(declared)
    rates = []
    back = 0
    for a, b in zip(anchors, anchors[1:]):
        if a is None or b is None or not b[0] > a[0]:
            continue
        if b[1] < a[1]:
            back += 1
        rates.append(max(0.0, (b[1] - a[1]) / (b[0] - a[0])))
    if not rates:
        why.append("no interval between consecutive ego anchors with advancing perf time: the observed sim rate cannot be computed, not judged")
        return why, info
    info["observed_rate_max"] = round(max(rates), 6)
    if back:
        why.append(f"{back} ego intervals have sim time going backwards: not judged")
    info["observed_rate_intervals"] = len(rates)
    over = sum(k > ceiling for k in rates)
    if over:
        why.append(f"{over} of {len(rates)} ego intervals have an observed sim rate over the declared ceiling {ceiling} (max observed {max(rates):.4f}): not judged")
    return why, info
