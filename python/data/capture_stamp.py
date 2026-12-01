"""Per-camera capture stamp as a bracket, and its consumers (recorder / offline only).

Runtime (``run_vision.py``, ``perception/*``, ``planning/*``, ``control/*``) must
not import this module; nothing here touches heartbeat, AEB, or engage.

beamngpy 1.36 gives a camera frame no sim time and no frame number
(``stream_raw`` returns the shared-memory pixels only; see
logs/stamp_beamngpy_clock.txt), so the capture instant cannot be read. It is
bracketed on the recorder host's ``time.perf_counter()`` (the same clock for
camera reads, the ego read and the tick):

* ``cap_hi`` = end of this read (``pc_after``): the pixels existed by then.
* ``cap_lo`` = start of this camera's previous read (``pc_before``) when the
  pixels differ from that read: they were written after it began. A frame
  identical to the previous read is the same picture and keeps its bracket
  (``cap_how`` "repeat"). The first read, or a read after a failed one, has no
  lower bound: unstamped.
* ``cap_unc_s`` = (cap_hi - cap_lo) / 2. No point inside the bracket is
  claimed as the capture time.

"Identical" is ``python.train.stale_frame_qc.frame_signature`` (sha256 over
shape + dtype + pixel bytes; Redesigner's stale-frame QC owns it). The
recorder calls it on the array it hands to the PNG writer, so the recorder's
repeat and the QC's stale frame are the same test.

A missing, non-finite or inverted bracket is an unstamped frame: consumers
fall back to the row pose marked "unstamped"; nothing raises or waits.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# Label-grade gate (Skeptic AC): worst-case landmark reprojection p95 over the
# bracket above this, or missing, is not label-grade. Fail-closed.
LABEL_GRADE_P95_M = 0.25
QC_FILE = "capture_stamp_qc.json"
NOT_LABEL_GRADE = "not_label_grade"

STAMP_KEYS = ("pc_before", "pc_after", "cap_lo", "cap_hi", "cap_unc_s", "cap_how")


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def frame_sig(image: Any) -> str | None:
    """Stale-frame QC's canonical signature; None when unavailable (no lower bound, never a crash)."""
    try:
        from python.train.stale_frame_qc import frame_signature
        import numpy as np

        return str(frame_signature(np.asarray(image)))
    except Exception:  # noqa: BLE001
        return None


def capture_bracket(
    prev: Mapping[str, Any] | None, pc_before: Any, pc_after: Any, sig: str | None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(stamp fields for this frame, state for the camera's next read). Never raises."""
    b, a = _finite(pc_before), _finite(pc_after)
    out: dict[str, Any] = {"pc_before": b, "pc_after": a, "cap_lo": None, "cap_hi": None,
                           "cap_unc_s": None, "cap_how": "none"}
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
               cap_unc_s=None if lo is None else round(0.5 * (hi - lo), 6))
    return out, {"pc_before": b, "sig": sig, "cap_lo": lo, "cap_hi": hi}


def cam_bracket(row: Mapping[str, Any], cam: str) -> tuple[float, float] | None:
    """The frame's [cap_lo, cap_hi] (perf seconds), or None (unstamped)."""
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams.get(cam), Mapping) else None
    if meta is None:
        return None
    lo, hi = _finite(meta.get("cap_lo")), _finite(meta.get("cap_hi"))
    if lo is None or hi is None or hi < lo:
        return None
    return lo, hi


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


def ego_pose_at(rows: Sequence[Mapping[str, Any]], k: int, t: float) -> dict[str, Any] | None:
    """Ego pose at host time ``t``, interpolated between ego reads near row ``k`` (same segment).

    Each ego read is placed at the middle of its window. None when ``t`` is not
    between two such reads: never extrapolated.
    """
    for j in range(max(0, k - 2), min(len(rows) - 1, k + 1)):
        r0, r1 = rows[j], rows[j + 1]
        if r0.get("segment") != r1.get("segment"):
            continue
        w0, w1 = ego_window(r0), ego_window(r1)
        p0, p1 = _pos_dir(r0), _pos_dir(r1)
        if w0 is None or w1 is None or p0 is None or p1 is None:
            continue
        t0, t1 = 0.5 * sum(w0), 0.5 * sum(w1)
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
    """Ego poses over the frame's capture bracket, widened by the ego read's half-window.

    ``how`` "stamped": ``poses`` = [pose at lo, pose at mid, pose at hi] and
    ``unc_m`` = half the lo-hi distance. Otherwise ``how`` "unstamped" and the
    row's own pose as the only entry (never extrapolated). None only without a row pose.
    """
    own = _pos_dir(rows[k])
    if own is None:
        return None
    fallback = {"how": "unstamped", "poses": [{"pos": own[0], "dir": own[1], "t": None}], "unc_m": None}
    br = cam_bracket(rows[k], cam)
    win = ego_window(rows[k])
    if br is None or win is None:
        return fallback
    pad = 0.5 * (win[1] - win[0])
    lo, hi = br[0] - pad, br[1] + pad
    poses = [ego_pose_at(rows, k, t) for t in (lo, 0.5 * (lo + hi), hi)]
    if any(p is None for p in poses):
        return fallback
    unc = 0.5 * math.dist(poses[0]["pos"][:2], poses[2]["pos"][:2])  # type: ignore[index]
    return {"how": "stamped", "poses": poses, "unc_m": unc, "lo": lo, "hi": hi}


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
