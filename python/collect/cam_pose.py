"""Ego pose at the camera's capture stamp, for offline labels (#297 Fix 1a). Train/eval only.

Labels are geometry in the ego frame of the image the trainer sees, so they must be computed at the
pose the car had when the camera captured that image, not at the pose read on the same tick. The
recorder pairs a camera read with the tick's ego read, and on the old clips that read is a cached
frame ~0.27-0.46 s older than the pose (logs/p297r4/REPORT_41f7d2d.md), so a label at the paired
pose sits metres off the paint in the pixels.

Rule (GVD ruling, 2026-12-01; same idea as Historian's traffic_sync, copied, not imported):

* The image stamp is ``cams.<cid>.cap_est`` in the clock the recorder declares in ``cams.<cid>.cap_clock``
  (gvd/recorder-capture-stamp: ``perf`` unstepped, ``sim_state`` under --stepped); a clock not in
  ``CAPTURE_STAMPS`` is a mismatch. An undeclared stamp is taken as the first listed clock (perf).
* The pose samples are taken in the SAME clock (perf: the middle of ``ego.pc_before/pc_after``;
  sim_state: ``ego.sim_t``; wall: ``row.t``). Two clocks are never joined with an offset (live
  ``ego.sim_t`` runs 0.667 s ahead of the Timer sensor; ``row.t`` is wall time).
* The pose is interpolated between the two adjacent rows of one drive that bracket the stamp, with a
  gap of at most ``MAX_BRACKET_S``. Never extrapolated.
* Anything else FAILS CLOSED: ``status = "untrainable"`` with a ``reason``. The paired pose is never
  used as a silent fallback; label writers mark the row ``trainable: false`` and the trainer masks it.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# (cams.<cid> key, clock) pairs the labeler accepts; the recorder's cap_clock picks one. First = undeclared default.
CAPTURE_STAMPS: tuple[tuple[str, str], ...] = (("cap_est", "perf"), ("cap_est", "sim_state"))
# The recorder's declared-clock field (python/data/capture_stamp.STAMP_KEYS on the stamp branch).
CLOCK_FIELD = "cap_clock"
# Under --stepped the stamp and the pose samples are sim time (a slow step stretches perf/wall).
STEPPED_STAMPS: tuple[tuple[str, str], ...] = (("cap_est", "sim_state"),)
MAX_BRACKET_S = 0.5
SEARCH_ROWS = 6

# Reasons a row's labels are not trainable.
NO_CAP_EST = "no_cap_est"            # old clips: no capture stamp at all
CAP_BRACKET_ONLY = "cap_bracket_only"  # cap_lo/cap_hi bracket written, but no point stamp
CLOCK_MISMATCH = "clock_mismatch"    # stamp clock is not the clock any pose sample is in
NO_BRACKET = "no_bracket"            # stamp outside every adjacent pose pair (would extrapolate) or gap too big
NO_POSE = "no_pose"                  # bracketing rows lack pos/dir
REASONS = (NO_CAP_EST, CAP_BRACKET_ONLY, CLOCK_MISMATCH, NO_BRACKET, NO_POSE)


def _f(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _vec(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    out = [_f(v) for v in value[:3]]
    return None if any(v is None for v in out) else out  # type: ignore[return-value]


def _ego(row: Mapping[str, Any]) -> Mapping[str, Any]:
    ego = row.get("ego")
    return ego if isinstance(ego, Mapping) else {}


def sample_time(row: Mapping[str, Any], clock: str) -> float | None:
    """When this row's ego pose was read, in ``clock``; None when not recorded in that clock."""
    ego = _ego(row)
    if clock == "perf":
        lo, hi = _f(ego.get("pc_before")), _f(ego.get("pc_after"))
        return None if lo is None or hi is None or hi < lo else 0.5 * (lo + hi)
    if clock == "sim_state":
        return _f(ego.get("sim_t"))
    if clock == "wall":
        return _f(row.get("t"))
    return None


def image_stamp(row: Mapping[str, Any], cam: str, stamps: Sequence[tuple[str, str]]) -> tuple[float, str] | str:
    """``(t, clock)`` of the camera image, or a not-trainable reason."""
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams, Mapping) else None
    if not isinstance(meta, Mapping):
        return NO_CAP_EST
    declared = meta.get(CLOCK_FIELD)
    stamped = False
    for key, clock in stamps:
        t = _f(meta.get(key))
        if t is None:
            continue
        stamped = True
        said = declared if declared is not None else meta.get(f"{key}_clock")
        if said is None or str(said) == clock:
            return t, clock
    if stamped:
        return CLOCK_MISMATCH  # the recorder says the stamp is in a clock we do not pair: never converted
    if meta.get("cap_lo") is not None or meta.get("cap_hi") is not None:
        return CAP_BRACKET_ONLY
    return NO_CAP_EST


def _adjacent(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Consecutive rows of one drive (next index when indexed, same segment/spawn: no teleport between)."""
    ia, ib = a.get("i"), b.get("i")
    if isinstance(ia, int) and isinstance(ib, int) and ib != ia + 1:
        return False
    return all(a.get(k) == b.get(k) for k in ("segment", "spawn_type", "source", "source_root"))


def _lerp(a: Sequence[float], b: Sequence[float], w: float) -> list[float]:
    return [x + (y - x) * w for x, y in zip(a, b)]


def _nlerp(a: Sequence[float], b: Sequence[float], w: float) -> list[float] | None:
    v = _lerp(a, b, w)
    n = math.sqrt(sum(x * x for x in v))
    return None if n < 1e-9 else [x / n for x in v]


def camera_pose(
    rows: Sequence[Mapping[str, Any]],
    k: int,
    *,
    cam: str = "main",
    stamps: Sequence[tuple[str, str]] = CAPTURE_STAMPS,
    max_bracket_s: float = MAX_BRACKET_S,
) -> dict[str, Any]:
    """Ego pose at the capture stamp of ``rows[k]``'s ``cam`` image (rows of one clip, in order)."""
    got = image_stamp(rows[k], cam, stamps)
    if isinstance(got, str):
        return {"status": "untrainable", "reason": got}
    t_img, clock = got
    lo = k
    while lo > 0 and k - lo < SEARCH_ROWS and _adjacent(rows[lo - 1], rows[lo]):
        lo -= 1
    hi = k
    while hi + 1 < len(rows) and hi - k < SEARCH_ROWS and _adjacent(rows[hi], rows[hi + 1]):
        hi += 1
    times = [sample_time(rows[j], clock) for j in range(lo, hi + 1)]
    if all(t is None for t in times):
        # The stamp is in a clock no pose around it was read in (e.g. perf stamp, wall-only rows).
        return {"status": "untrainable", "reason": CLOCK_MISMATCH, "clock": clock}
    pairs = [(j, j) for j in range(lo, hi + 1) if times[j - lo] == t_img]  # the stamp IS a pose sample (w=0)
    pairs += [(j, j + 1) for j in range(lo, hi)]
    for j, j1 in pairs:
        ta, tb = times[j - lo], times[j1 - lo]
        if ta is None or tb is None or not (ta <= t_img <= tb) or tb - ta > max_bracket_s:
            continue
        ea, eb = _ego(rows[j]), _ego(rows[j1])
        pa, pb = _vec(ea.get("pos")), _vec(eb.get("pos"))
        da, db = _vec(ea.get("dir")), _vec(eb.get("dir"))
        if pa is None or pb is None or da is None or db is None or len(pa) != len(pb) or len(da) != len(db):
            return {"status": "untrainable", "reason": NO_POSE, "clock": clock}
        w = 0.0 if tb == ta else (t_img - ta) / (tb - ta)
        d = _nlerp(da, db, w)
        if d is None:
            return {"status": "untrainable", "reason": NO_POSE, "clock": clock}
        ego = {"pos": _lerp(pa, pb, w), "dir": d}
        ua, ub = _vec(ea.get("up")), _vec(eb.get("up"))
        if ua is not None and ub is not None and len(ua) == len(ub):
            ego["up"] = _nlerp(ua, ub, w)
        return {"status": "camera", "clock": clock, "t_img": t_img, "w": w, "from": [j, j1], "ego": ego}
    return {"status": "untrainable", "reason": NO_BRACKET, "clock": clock}


def camera_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    cam: str = "main",
    stamps: Sequence[tuple[str, str]] = CAPTURE_STAMPS,
) -> list[tuple[dict[str, Any] | None, dict[str, Any]]]:
    """Per row: (a copy of the row with its ego pose moved to the camera stamp, or None; the status)."""
    out: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []
    for k, row in enumerate(rows):
        got = camera_pose(rows, k, cam=cam, stamps=stamps)
        if got["status"] != "camera":
            out.append((None, got))
            continue
        moved = dict(row)
        ego = dict(_ego(row))
        ego.update(got["ego"])
        moved["ego"] = ego
        # Top-level synthetic pose fields would win nowhere (ego_pose reads row["ego"] first), drop them anyway.
        for key in ("pos", "dir", "direction"):
            moved.pop(key, None)
        out.append((moved, got))
    return out


def untrainable(t: Any, status: Mapping[str, Any]) -> dict[str, Any]:
    """A sidecar row with no label geometry: the trainer masks it (``trainable: false``)."""
    return {"t": t, "trainable": False, "untrainable_reason": str(status.get("reason") or NO_CAP_EST)}


def mark_trainable(row: dict[str, Any], status: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["trainable"] = True
    out["pose_src"] = f"camera:{status.get('clock')}"
    return out
