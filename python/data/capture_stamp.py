"""Per-camera capture stamp: a bracket on one clock, an estimate inside it, and its consumers.

Offline / recorder-side only. Runtime (``run_vision.py``, ``perception/*``,
``planning/*``, ``control/*``) must not import this module; nothing here touches
heartbeat, AEB, or engage.

Why: ``cams.<cid>.t`` is ``time.time()`` right after ``stream_raw()``, a ~5 us
shared-memory copy. The picture in that buffer was rendered by the game engine
*before* the copy, at an instant the copy cannot see. ``row.t`` is later still
(after the vehicle poll). Neither is the capture time.

Clock: every field below is ``time.perf_counter()`` seconds on the recorder host
(monotonic and sub-microsecond on Windows, unlike ``time.monotonic()``'s
15.6 ms). Camera reads, the ego (vehicle) read and the tick share that clock.

Bracket per camera frame (``cams.<cid>``):

* ``cap_hi`` = ``pc_after`` of this read. The pixels existed by then. Hard bound.
* ``cap_lo``: when the pixels differ from this camera's previous read, they were
  rendered after that read began, so ``cap_lo`` = previous read's ``pc_before``
  (hard bound). When the pixels are identical to the previous read, it is the
  same picture, so it keeps the previous frame's bracket and estimate
  (``cap_how`` "repeat"). The first read of a camera has no lower bound.
* ``cap_est`` (the stamp) is a documented estimate inside [cap_lo, cap_hi]:
  - ``poll`` / ``poll_raw`` (a GE round trip that renders on request): midpoint
    of the read call.
  - ``stream_raw`` with a known positive ``requested_update_time`` U: the GE
    re-renders the buffer every U, so the expected age at the read is U/2:
    ``pc_before - U/2``, clamped into the bracket. This assumes the GE keeps its
    requested rate; landmark reprojection on fresh clips is what proves it.
  - otherwise the midpoint of [cap_lo, cap_hi].
  - no lower bound and no rule above: no stamp (``cap_est`` None).

Anything missing, non-finite, or inverted gives ``cap_est`` None: the frame is
*unstamped* and consumers fall back to the row pose, marked "unstamped". A
stamp is never fabricated and a bad bracket never raises.

The ego read is bracketed the same way (``ego.pc_before`` / ``ego.pc_after``,
estimate = midpoint); the tick is ``row.tick_pc`` (perf at ``row.t``).
"""
from __future__ import annotations

import json
import math
import zlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# Label-grade gate (Skeptic AC): landmark reprojection p95 above this, or missing,
# is not label-grade. Fail-closed.
LABEL_GRADE_P95_M = 0.25
QC_FILE = "capture_stamp_qc.json"
NOT_LABEL_GRADE = "not_label_grade"

STAMP_KEYS = ("pc_before", "pc_after", "cap_lo", "cap_hi", "cap_est", "cap_how")


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def content_sig(image: Any) -> int | None:
    """Cheap pixel identity: crc32 of every 8th full row (~20 us at 640x480). None if unreadable.

    A change confined to the skipped rows reads as a repeat, so the frame keeps
    the previous capture (an older stamp, never a newer one).
    """
    try:
        arr = np.asarray(image)
        if arr.ndim >= 2:
            arr = arr[::8]
        return int(zlib.crc32(np.ascontiguousarray(arr)))
    except Exception:  # noqa: BLE001 — no signature means no lower bound, never a crash
        return None


def capture_bracket(
    prev: Mapping[str, Any] | None,
    pc_before: Any,
    pc_after: Any,
    sig: int | None,
    *,
    how: str = "stream_raw",
    update_s: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(stamp fields for this frame, state to keep for the camera's next read).

    ``prev`` is the state returned for this camera's previous read (or None).
    Never raises; a bad window gives ``cap_est`` None.
    """
    b, a = _finite(pc_before), _finite(pc_after)
    out: dict[str, Any] = {"pc_before": b, "pc_after": a, "cap_lo": None, "cap_hi": None,
                           "cap_est": None, "cap_how": "none"}
    if b is None or a is None or a < b:
        # Failed bracket: unstamped. Forget the previous read so a later frame
        # cannot borrow a lower bound across the gap.
        return out, {}
    prev = prev or {}
    prev_b = _finite(prev.get("pc_before"))
    if prev_b is not None and prev_b > b:
        prev_b = None  # clock went backwards (should not happen): no bound
    if sig is not None and prev.get("sig") == sig and prev_b is not None and prev.get("cap_est") is not None:
        # Same picture as the previous read: same capture.
        out.update(cap_lo=prev.get("cap_lo"), cap_hi=prev.get("cap_hi"), cap_est=prev.get("cap_est"), cap_how="repeat")
    else:
        lo = prev_b if sig is not None and prev.get("sig") is not None else None
        hi = a
        u = _finite(update_s)
        est: float | None
        if how in ("poll", "poll_raw"):
            est, rule = 0.5 * (b + a), "call_mid"
            lo = b if lo is None else max(lo, b)
        elif u is not None and u > 0.0:
            est, rule = b - 0.5 * u, "update_half"
        elif lo is not None:
            est, rule = 0.5 * (lo + hi), "bracket_mid"
        else:
            est, rule = None, "none"
        if est is not None:
            if lo is not None:
                est = max(est, lo)
            est = min(est, hi)
        out.update(cap_lo=None if lo is None else round(lo, 6), cap_hi=round(hi, 6),
                   cap_est=None if est is None else round(est, 6), cap_how=rule)
    keep = {"pc_before": b, "sig": sig, "cap_lo": out["cap_lo"], "cap_hi": out["cap_hi"], "cap_est": out["cap_est"]}
    return out, keep


def cam_stamp(row: Mapping[str, Any], cam: str) -> float | None:
    """The frame's capture estimate (perf seconds), or None (unstamped)."""
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams.get(cam), Mapping) else None
    if meta is None:
        return None
    est, lo, hi = _finite(meta.get("cap_est")), _finite(meta.get("cap_lo")), _finite(meta.get("cap_hi"))
    if est is None or hi is None or est > hi + 1e-9 or (lo is not None and est < lo - 1e-9):
        return None
    return est


def ego_pc(row: Mapping[str, Any]) -> float | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    b, a = _finite(ego.get("pc_before")), _finite(ego.get("pc_after"))
    if b is None or a is None or a < b:
        return None
    return 0.5 * (a + b)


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


def pose_at_stamp(rows: Sequence[Mapping[str, Any]], k: int, cam: str) -> dict[str, Any] | None:
    """Ego pose at the frame's capture estimate.

    Interpolated between the two neighbouring rows (same segment) whose ego read
    brackets the stamp: ``how`` "stamped". Without a stamp, or when the stamp is
    not bracketed by ego reads, it is the row's own pose, ``how`` "unstamped"
    (never extrapolated). None only when the row has no pose at all.
    """
    own = _pos_dir(rows[k])
    if own is None:
        return None
    fallback = {"pos": own[0], "dir": own[1], "how": "unstamped", "stamp": None}
    ts = cam_stamp(rows[k], cam)
    if ts is None:
        return fallback
    for j in (k - 1, k):
        if j < 0 or j + 1 >= len(rows):
            continue
        r0, r1 = rows[j], rows[j + 1]
        if r0.get("segment") != r1.get("segment"):
            continue
        t0, t1 = ego_pc(r0), ego_pc(r1)
        p0, p1 = _pos_dir(r0), _pos_dir(r1)
        if t0 is None or t1 is None or p0 is None or p1 is None or not (t0 <= ts <= t1) or t1 <= t0:
            continue
        al = (ts - t0) / (t1 - t0)
        pos = [p0[0][i] + al * (p1[0][i] - p0[0][i]) for i in range(3)]
        y0, y1 = math.atan2(p0[1][1], p0[1][0]), math.atan2(p1[1][1], p1[1][0])
        yw = y0 + al * _wrap(y1 - y0)
        dz = p0[1][2] + al * (p1[1][2] - p0[1][2])
        return {"pos": pos, "dir": [math.cos(yw), math.sin(yw), dz], "how": "stamped", "stamp": ts, "alpha": al}
    return fallback


def _q(values: list[float], p: float) -> float:
    v = sorted(values)
    return float(v[min(len(v) - 1, max(0, int(math.ceil(p * len(v))) - 1))])


def stamp_latency_ms(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per camera: tick (``row.tick_pc``) minus capture stamp, ms: n, p50, p99, max, unstamped."""
    acc: dict[str, list[float]] = {}
    miss: dict[str, int] = {}
    for row in rows:
        tick = _finite(row.get("tick_pc"))
        cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
        for cid in cams:
            ts = cam_stamp(row, str(cid))
            if ts is None or tick is None:
                miss[str(cid)] = miss.get(str(cid), 0) + 1
                continue
            acc.setdefault(str(cid), []).append((tick - ts) * 1000.0)
    out: dict[str, dict[str, Any]] = {}
    for cid in sorted(set(acc) | set(miss)):
        v = acc.get(cid, [])
        out[cid] = {"n": len(v), "unstamped": miss.get(cid, 0),
                    "p50": round(_q(v, 0.5), 3) if v else None,
                    "p99": round(_q(v, 0.99), 3) if v else None,
                    "max": round(max(v), 3) if v else None}
    return out


def label_grade(p95_m: Any, n: Any = None) -> dict[str, Any]:
    """Fail-closed: label-grade only with a measured p95 <= LABEL_GRADE_P95_M on n >= 1."""
    p = _finite(p95_m)
    count = _finite(n)
    if p is None or (count is not None and count < 1):
        return {"label_grade": False, "reason": NOT_LABEL_GRADE, "detail": "no landmark reprojection p95"}
    if p > LABEL_GRADE_P95_M:
        return {"label_grade": False, "reason": NOT_LABEL_GRADE,
                "detail": f"landmark reprojection p95 {p:.3f} m > {LABEL_GRADE_P95_M} m"}
    return {"label_grade": True, "reason": None, "detail": f"landmark reprojection p95 {p:.3f} m"}


def clip_label_grade(clip_dir: Path | str) -> dict[str, Any]:
    """The clip's grade from its ``capture_stamp_qc.json``. Missing or unreadable: not label-grade."""
    path = Path(clip_dir) / QC_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — fail closed
        return {"label_grade": False, "reason": NOT_LABEL_GRADE, "detail": f"no readable {QC_FILE}"}
    if not isinstance(data, Mapping):
        return {"label_grade": False, "reason": NOT_LABEL_GRADE, "detail": f"bad {QC_FILE}"}
    reproj = data.get("reproj") if isinstance(data.get("reproj"), Mapping) else {}
    return label_grade(reproj.get("p95_m"), reproj.get("n"))
