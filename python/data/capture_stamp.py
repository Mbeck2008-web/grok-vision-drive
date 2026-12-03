"""Per-camera capture stamp on the pose's own clock, and its consumers (recorder / offline only).

Runtime (``run_vision.py``, ``perception/*``, ``planning/*``, ``control/*``) must
not import this module; nothing here touches heartbeat, AEB, or engage.

Every stamped camera row carries ``cap_lo``, ``cap_hi``, ``cap_est``,
``cap_unc_s`` and ``cap_clock``: the clock the three times are in, which is
always the clock of the pose they get paired with (``sample_time``). Names
follow ``python/train/traffic_sync.FIELD_CLOCKS``:

* ``sim_state`` (``--stepped``): BeamNG State.time, the value the row writes as
  ``ego.sim_t``. The sim is paused after ``step``, the cameras are re-read until
  two reads match, then the pose is read, still paused. The picture is the
  paused sim state, so cap_lo = cap_est = cap_hi = ego.sim_t and cap_unc_s = 0
  (``stepped_stamp``). Not settled, no sim_t, or a moving car whose picture is
  the previous tick's: unstamped.
* ``perf`` (unstepped): beamngpy 1.36 gives a camera frame no sim time and no
  frame number (logs/stamp_beamngpy_clock.txt), so the buffer's arrival is
  bracketed on the host ``time.perf_counter()``, the clock of ``ego.pc_before/
  pc_after``: ``cap_hi`` = end of this read (the pixels existed by then);
  ``cap_lo`` = start of this camera's previous read when the pixels differ from
  it (they were written after it began); a repeat keeps its bracket; the first
  read, or a read after a failed one, has no lower bound: unstamped.
  ``cap_est`` is the bracket middle and ``cap_unc_s`` its half width: a declared
  uncertainty, never a fitted offset. This bounds when the buffer ARRIVED, not
  when the GE sampled the scene; render latency before the buffer write is not
  visible to the host, so an unstepped clip is label-grade only if landmark
  reprojection over the whole bracket says so (``clip_label_grade``).

The recorder's bracket ("changed" vs "repeat") uses ``frame_sig_strided``: every
SIG_STRIDE-th row/column, guaranteed to catch a change that covers one SIG_STRIDE x
SIG_STRIDE block (see SIG_STRIDE). ``frame_sig`` stays stale-frame QC's full ``frame_signature`` definition (sha256 over
repr((shape, dtype.str)) + pixel bytes), via ``python.data.frame_signature.frame_signature``
(a dependency-free module, the same definition as stale_frame_qc).

A missing, non-finite, inverted or other-clock stamp is an unstamped frame:
consumers fall back to the row pose marked "unstamped"; nothing raises, waits,
converts between clocks, or extrapolates.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from python.data.frame_signature import frame_signature

# Label-grade gate (Skeptic AC): worst-case landmark reprojection p95 over the
# bracket above this, or missing, is not label-grade. Fail-closed.
LABEL_GRADE_P95_M = 0.25
QC_FILE = "capture_stamp_qc.json"
NOT_LABEL_GRADE = "not_label_grade"

STAMP_KEYS = ("pc_before", "pc_after", "cap_lo", "cap_hi", "cap_est", "cap_unc_s", "cap_how", "cap_clock")
# Clock names (python/train/traffic_sync.FIELD_CLOCKS): the stamp is in the clock of the pose it pairs with.
CLOCK_PERF = "perf"  # time.perf_counter(): cams cap_* and ego.pc_before/pc_after (unstepped)
CLOCK_SIM = "sim_state"  # BeamNG State.time == ego.sim_t (--stepped; stepped.CLOCK "state.time")
CLOCKS = (CLOCK_PERF, CLOCK_SIM)
# A stamp more than this before its own row's pose read is not this tick's frame (or not this clock).
MAX_STAMP_AGE_S = 1.0


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def frame_sig(image: Any) -> str | None:
    """Stale-frame QC's signature definition; None when it fails (no lower bound, never a crash)."""
    try:
        return str(frame_signature(image))
    except Exception:  # noqa: BLE001
        return None


# frame_sig_strided samples every SIG_STRIDE-th row and column (all channels). Guaranteed
# bound: any change that alters every pixel of one SIG_STRIDE x SIG_STRIDE block (anywhere,
# any alignment) changes the sig, because such a block always holds one sampled pixel. A
# change that touches no sampled pixel (e.g. a (SIG_STRIDE-1)^2 block between samples) is
# NOT caught; it reads as "repeat" and keeps the previous bracket.
SIG_STRIDE = 4


def frame_sig_strided(image: Any, stride: int = SIG_STRIDE) -> str | None:
    """sha256 over (stride, full shape, dtype) + the pixels at rows/cols 0, s, 2s, ...; None on failure.

    The recorder's capture-bracket sig (_fetch_camera). Not stale_frame_qc's full-frame
    ``frame_sig``: the two values are never compared with each other.
    """
    try:
        import hashlib

        import numpy as np

        s = int(stride)
        arr = np.asarray(image)
        if s < 1 or arr.ndim < 2:
            return None
        sample = np.ascontiguousarray(arr[::s, ::s])
        h = hashlib.sha256()
        h.update(repr(("strided", s, tuple(int(v) for v in arr.shape), arr.dtype.str)).encode("ascii"))
        h.update(sample.tobytes())
        return h.hexdigest()
    except Exception:  # noqa: BLE001
        return None


def capture_bracket(
    prev: Mapping[str, Any] | None, pc_before: Any, pc_after: Any, sig: str | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(stamp fields for this frame, state for the camera's next read). Never raises."""
    b, a = _finite(pc_before), _finite(pc_after)
    out: dict[str, Any] = {"pc_before": b, "pc_after": a, "cap_lo": None, "cap_hi": None, "cap_est": None,
                           "cap_unc_s": None, "cap_how": "none", "cap_clock": None}
    if b is None or a is None or a < b:
        return out, {}  # failed bracket: unstamped, and no bound carried across the gap
    prev = prev or {}
    prev_b = _finite(prev.get("pc_before"))
    if prev_b is not None and prev_b > b:
        prev_b = None
    if sig is not None and prev_b is not None and prev.get("sig") == sig and prev.get("cap_lo") is not None:
        lo, hi, how = prev["cap_lo"], prev["cap_hi"], "repeat"
    elif sig is not None and prev_b is not None and prev.get("sig") is not None:
        lo, hi, how = round(prev_b, 6), round(a, 6), "changed"
    else:
        lo, hi, how = None, round(a, 6), "first"
    out.update(cap_lo=lo, cap_hi=hi, cap_how=how,
               cap_unc_s=None if lo is None else round(0.5 * (hi - lo), 6),
               # Bracket middle with its half width declared; no lower bound -> no estimate, no clock.
               cap_est=None if lo is None else round(0.5 * (lo + hi), 6),
               cap_clock=None if lo is None else CLOCK_PERF)
    return out, {"pc_before": b, "sig": sig, "cap_lo": lo, "cap_hi": hi}


def stepped_stamp(sim_t: Any, cam_info: Mapping[str, Any], speed_mps: Any) -> dict[str, Any]:
    """``--stepped`` stamp for one camera: the paused step's sim time (== ego.sim_t), or unstamped.

    ``cam_info`` is the camera's ``row["stepped"]["cams"][cid]`` entry. Unstamped when
    the camera did not settle, sim_t is missing, or the settled picture equals the
    previous tick's while the car is moving (or its speed is unknown): a stale buffer.
    """
    t = _finite(sim_t)
    none = {"cap_lo": None, "cap_hi": None, "cap_est": None, "cap_unc_s": None, "cap_clock": None}
    if not cam_info.get("settled"):
        return {**none, "cap_how": "unsettled"}
    if t is None:
        return {**none, "cap_how": "no_sim_t"}
    v = _finite(speed_mps)
    if cam_info.get("same_as_prev_tick") and (v is None or abs(v) > STILL_MPS):
        return {**none, "cap_how": "stale"}
    return {"cap_lo": t, "cap_hi": t, "cap_est": t, "cap_unc_s": 0.0, "cap_how": "stepped", "cap_clock": CLOCK_SIM}


# Below this speed one tick moves < 5 mm: an unchanged picture is the current one.
STILL_MPS = 0.05


@dataclass(frozen=True)
class CapturedFrame:
    """Capture-worker contract (Redesigner's workers <-> Tracer's tick loop): ``latest(cid)`` returns this or None.

    ``cap_est`` is on the tick loop's stamp clock (the worker never calls its own
    time.time()); ``sim_frame_id`` is the sim frame the picture shows; ``sig`` is
    ``frame_sig``. Read fields by name only.
    """

    frame: Any
    seq: int
    sim_frame_id: int | None
    cap_est: float | None
    sig: str | None


def admit_captured(
    cf: CapturedFrame | None, *, after_seq: int | None, pose_sim_frame_id: int | None, max_skew_frames: int = 1
) -> tuple[CapturedFrame | None, str | None]:
    """(frame, None) when the worker frame may enter this tick, else (None, reason): recorded MISSING, never substituted.

    stale: ``seq`` not newer than ``after_seq`` (the last seq seen before this step).
    off_frame: no sim frame id on either side, or more than ``max_skew_frames`` from the pose's.
    """
    if cf is None:
        return None, "missing"
    if after_seq is not None and not int(cf.seq) > int(after_seq):
        return None, "stale"
    if cf.sim_frame_id is None or pose_sim_frame_id is None:
        return None, "off_frame"
    if abs(int(cf.sim_frame_id) - int(pose_sim_frame_id)) > int(max_skew_frames):
        return None, "off_frame"
    if _finite(cf.cap_est) is None:
        return None, "no_cap_est"
    return cf, None


def _cam_meta(row: Mapping[str, Any], cam: str) -> Mapping[str, Any] | None:
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam)
    return meta if isinstance(meta, Mapping) else None


def cam_stamp(row: Mapping[str, Any], cam: str) -> tuple[float, float, float, str] | None:
    """(cap_lo, cap_est, cap_hi, clock) of the frame, or None (unstamped). Needs lo <= est <= hi and a known clock."""
    meta = _cam_meta(row, cam)
    if meta is None or meta.get("cap_clock") not in CLOCKS:
        return None
    lo, est, hi = _finite(meta.get("cap_lo")), _finite(meta.get("cap_est")), _finite(meta.get("cap_hi"))
    if lo is None or est is None or hi is None or not lo <= est <= hi:
        return None
    return lo, est, hi, str(meta["cap_clock"])


def cam_bracket(row: Mapping[str, Any], cam: str) -> tuple[float, float] | None:
    """The frame's perf-clock [cap_lo, cap_hi], or None (unstamped or another clock)."""
    st = cam_stamp(row, cam)
    if st is None or st[3] != CLOCK_PERF:
        return None
    return st[0], st[2]


def sample_time(row: Mapping[str, Any], clock: str) -> float | None:
    """When the row's ego pose was read, in ``clock`` (traffic_sync.sample_time); None if not recorded in it."""
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    if clock == CLOCK_PERF:
        w = ego_window(row)
        return None if w is None else 0.5 * (w[0] + w[1])
    if clock == CLOCK_SIM:
        return _finite(ego.get("sim_t"))
    return None


def stamp_clock_ok(row: Mapping[str, Any], cam: str) -> bool:
    """The camera stamp is in the clock of this row's pose: a known clock the row's ego was read in.

    A stepped (``sim_state``) stamp must BE the row's ego.sim_t (read paused, same step).
    """
    st = cam_stamp(row, cam)
    if st is None:
        return False
    own = sample_time(row, st[3])
    if own is None:
        return False
    meta = _cam_meta(row, cam) or {}
    if st[3] == CLOCK_SIM and meta.get("cap_how") == "stepped" and not st[0] == st[1] == st[2] == own:
        return False
    # The frame is read before this row's pose, within MAX_STAMP_AGE_S on the same clock; anything
    # else is a value from another clock (or another tick) carried under this name.
    end = own
    if st[3] == CLOCK_PERF:
        win = ego_window(row)
        end = own if win is None else win[1]
    return end - MAX_STAMP_AGE_S <= st[1] and st[2] <= end + 1e-6


def ego_window(row: Mapping[str, Any]) -> tuple[float, float] | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    b, a = _finite(ego.get("pc_before")), _finite(ego.get("pc_after"))
    if b is None or a is None or a < b:
        return None
    return b, a


def _pos_dir(row: Mapping[str, Any]) -> tuple[list[float], list[float]] | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    pos, d = ego.get("pos"), ego.get("dir")
    if not isinstance(pos, Sequence) or not isinstance(d, Sequence) or len(pos) < 3 or len(d) < 3:
        return None
    p = [_finite(v) for v in pos[:3]]
    q = [_finite(v) for v in d[:3]]
    if any(v is None for v in p + q):
        return None
    return [float(v) for v in p], [float(v) for v in q]  # type: ignore[arg-type]


def _wrap(x: float) -> float:
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def ego_pose_at(rows: Sequence[Mapping[str, Any]], k: int, t: float, clock: str = CLOCK_PERF) -> dict[str, Any] | None:
    """Ego pose at time ``t`` in ``clock``, interpolated between ego reads near row ``k`` (same segment).

    Each ego read is at its ``sample_time`` in that clock (perf: the middle of its
    window; sim_state: ego.sim_t). None when ``t`` is not between two such reads:
    never extrapolated, never converted from another clock.
    """
    for j in range(max(0, k - 2), min(len(rows) - 1, k + 1)):
        r0, r1 = rows[j], rows[j + 1]
        if r0.get("segment") != r1.get("segment"):
            continue
        t0, t1 = sample_time(r0, clock), sample_time(r1, clock)
        p0, p1 = _pos_dir(r0), _pos_dir(r1)
        if t0 is None or t1 is None or p0 is None or p1 is None:
            continue
        if not (t1 > t0 and t0 <= t <= t1):
            continue
        al = (t - t0) / (t1 - t0)
        pos = [p0[0][i] + al * (p1[0][i] - p0[0][i]) for i in range(3)]
        y0, y1 = math.atan2(p0[1][1], p0[1][0]), math.atan2(p1[1][1], p1[1][0])
        yw = y0 + al * _wrap(y1 - y0)
        dz = p0[1][2] + al * (p1[1][2] - p0[1][2])
        return {"pos": pos, "dir": [math.cos(yw), math.sin(yw), dz], "t": t}
    return None


def pose_bracket(rows: Sequence[Mapping[str, Any]], k: int, cam: str) -> dict[str, Any] | None:
    """Ego poses over the frame's capture bracket, in the stamp's own clock.

    ``how`` "stamped": ``poses`` = [pose at lo, pose at cap_est, pose at hi],
    ``unc_m`` = half the lo-hi distance, ``clock`` the stamp clock. A perf bracket
    is widened by the ego read's half-window (the pose was read somewhere in it);
    a sim_state stamp is exact. Otherwise ``how`` "unstamped" and the row's own pose
    as the only entry (never extrapolated). None only without a row pose.
    """
    own = _pos_dir(rows[k])
    if own is None:
        return None
    fallback = {"how": "unstamped", "poses": [{"pos": own[0], "dir": own[1], "t": None}], "unc_m": None}
    st = cam_stamp(rows[k], cam)
    if st is None or not stamp_clock_ok(rows[k], cam):
        return fallback
    lo, est, hi, clock = st
    pad = 0.0
    if clock == CLOCK_PERF:
        win = ego_window(rows[k])
        if win is None:
            return fallback
        pad = 0.5 * (win[1] - win[0])
    lo, hi = lo - pad, hi + pad
    poses = [ego_pose_at(rows, k, t, clock) for t in (lo, est, hi)]
    if any(p is None for p in poses):
        return fallback
    unc = 0.5 * math.dist(poses[0]["pos"][:2], poses[2]["pos"][:2])  # type: ignore[index]
    return {"how": "stamped", "clock": clock, "poses": poses, "unc_m": unc, "lo": lo, "hi": hi}


def cap_unc_summary(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per camera: stamped/unstamped counts, clocks, cap_how counts, and cap_unc_s p50/p95/max (s)."""
    out: dict[str, dict[str, Any]] = {}
    unc: dict[str, list[float]] = {}
    for row in rows:
        cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
        for cid, meta in cams.items():
            if not isinstance(meta, Mapping) or str(cid).endswith(("_depth", "_sem")):
                continue
            rec = out.setdefault(str(cid), {"rows": 0, "stamped": 0, "clocks": {}, "how": {}})
            rec["rows"] += 1
            how = str(meta.get("cap_how"))
            rec["how"][how] = rec["how"].get(how, 0) + 1
            if stamp_clock_ok(row, str(cid)):
                rec["stamped"] += 1
                c = str(meta.get("cap_clock"))
                rec["clocks"][c] = rec["clocks"].get(c, 0) + 1
                u = _finite(meta.get("cap_unc_s"))
                if u is not None:
                    unc.setdefault(str(cid), []).append(u)
    for cid, rec in out.items():
        v = unc.get(cid, [])
        rec["cap_unc_s"] = None if not v else {"p50": round(_q(v, 0.5), 6), "p95": round(_q(v, 0.95), 6),
                                                "max": round(max(v), 6), "n": len(v)}
    return out


def _q(values: list[float], p: float) -> float:
    v = sorted(values)
    return float(v[min(len(v) - 1, max(0, int(math.ceil(p * len(v))) - 1))])


def stamp_latency_ms(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per camera, tick (``row.tick_pc``) minus the bracket, ms: p50/p99/max of the
    upper bound (tick - cap_lo), of the lower bound (tick - cap_hi), and of the half-width."""
    acc: dict[str, dict[str, list[float]]] = {}
    miss: dict[str, int] = {}
    for row in rows:
        tick = _finite(row.get("tick_pc"))
        cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
        for cid in cams:
            br = cam_bracket(row, str(cid))
            if br is None or tick is None:
                miss[str(cid)] = miss.get(str(cid), 0) + 1
                continue
            a = acc.setdefault(str(cid), {"max_lat": [], "min_lat": [], "unc": []})
            a["max_lat"].append((tick - br[0]) * 1000.0)
            a["min_lat"].append((tick - br[1]) * 1000.0)
            a["unc"].append((br[1] - br[0]) * 500.0)
    out: dict[str, dict[str, Any]] = {}
    for cid in sorted(set(acc) | set(miss)):
        a = acc.get(cid, {"max_lat": [], "min_lat": [], "unc": []})
        rec: dict[str, Any] = {"n": len(a["unc"]), "unstamped": miss.get(cid, 0)}
        for key, v in a.items():
            rec[key] = None if not v else {"p50": round(_q(v, 0.5), 3), "p99": round(_q(v, 0.99), 3),
                                           "max": round(max(v), 3)}
        out[cid] = rec
    return out


def label_grade(p95_worst_m: Any, n: Any = None) -> dict[str, Any]:
    """Fail-closed on the worst-case-over-bracket reprojection p95: label-grade only if measured, n >= 1, <= 0.25 m."""
    p = _finite(p95_worst_m)
    count = _finite(n)
    if p is None or count is None or count < 1:
        return {"label_grade": False, "reason": NOT_LABEL_GRADE, "detail": "no stamped landmark reprojection"}
    if p > LABEL_GRADE_P95_M:
        return {"label_grade": False, "reason": NOT_LABEL_GRADE,
                "detail": f"worst-case reprojection p95 {p:.3f} m > {LABEL_GRADE_P95_M} m"}
    return {"label_grade": True, "reason": None, "detail": f"worst-case reprojection p95 {p:.3f} m"}


def clip_label_grade(clip_dir: Path | str) -> dict[str, Any]:
    """The clip's grade from its ``capture_stamp_qc.json``. Missing or unreadable: not label-grade."""
    try:
        data = json.loads((Path(clip_dir) / QC_FILE).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — fail closed
        return {"label_grade": False, "reason": NOT_LABEL_GRADE, "detail": f"no readable {QC_FILE}"}
    reproj = data.get("reproj") if isinstance(data, Mapping) and isinstance(data.get("reproj"), Mapping) else {}
    return label_grade(reproj.get("p95_worst_m"), reproj.get("n"))
