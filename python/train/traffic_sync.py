"""Traffic boxes at the image's capture time (O14), and null traffic kept unknown (O15).

Training only; the live path never imports this.

Every recorded time field names its clock (``FIELD_CLOCKS``). Traffic is read
in the same game frame as the ego sample (``collect_scene_lanes._read_vehicle_ctl``
sends it ahead of the sensor poll), so one time per row stamps the ego pose and
every traffic car. ``sync_row`` moves both to the image time only when the
image stamp and the sample times are in the **same named clock**. A stamp in
another clock is never converted with an offset (the live BeamNG ``state.time``
runs 0.667 s ahead of the Timer sensor, so a fixed offset is a real hazard),
and the row is ``unstamped``.

Status per row (``row["traffic_sync"]["status"]``):

* ``synced``    - ego and every car interpolated to the stamp between the two
                  adjacent samples that bracket it. Never extrapolated.
* ``unstamped`` - no usable capture stamp in a matching clock: the state-time
                  pairing the recorder wrote (the row pose every other label
                  uses). Frames without a stamp fall back, they are not faked.
* ``unsynced``  - a stamp exists but no bracket (edge of the clip, a gap, a
                  respawn, a car seen in only one sample): object labels unknown.
* ``missing``   - the row's traffic is null (not sampled or the read failed):
                  object labels unknown, never "no cars".

``unsynced`` and ``missing`` set ``label_unsafe`` on the objects only
(``OBJECTS_UNSAFE``); lanes and the rest of the frame keep training.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

# Clock of every time field the recorder writes (see notes/traffic/archaeology.md).
FIELD_CLOCKS: dict[str, str] = {
    "row.t": "wall",                # time.time() right after the vehicle poll
    "cams.<cid>.t": "wall",         # time.time() after the camera buffer read (a read, not a render)
    "cams.<cid>.sensor_t": "camera_sensor",  # the camera reply's own stamp: clock unknown, None today
    "ego.sim_t": "sim_state",       # beamngpy State 'time' (obj:getSimTime); live: +0.667 s vs Timer
    "cams.<cid>.cap_est": "perf",   # capture-bracket estimate (time.perf_counter), when a recorder writes it
    "ego.pc_before/pc_after": "perf",  # perf_counter around the ego read, when a recorder writes it
}

# Image stamps tried in order: (cams.<cid> key, clock). Default: capture stamps only.
CAPTURE_STAMPS: tuple[tuple[str, str], ...] = (("cap_est", "perf"),)
# Under --stepped the capture stamp and the traffic/ego sample must be sim time, not
# perf or wall: a slow step stretches wall/perf, and the gap check would count that
# wait and mask good rows. The recorder that writes cap_est under --stepped is not
# on this branch (do not add capture_stamp here); callers pass STEPPED_STAMPS.
STEPPED_STAMPS: tuple[tuple[str, str], ...] = (("cap_est", "sim_state"),)
# Opt-in: the buffer-read wall time. Not proven to be capture time (T2); never the default.
READ_STAMPS: tuple[tuple[str, str], ...] = (("t", "wall"),)

# Max gap between the two samples of a bracket, in the stamp's declared clock.
# A gap of exactly MAX_BRACKET_S still syncs; anything above is traffic_unsynced.
# (The 2 Hz stub's 4 traffic rows are not rejected by this limit: brackets only
# join consecutive-index rows, and those samples have nulls between them.)
MAX_BRACKET_S = 0.5
SEARCH_ROWS = 6  # rows either side of k searched for the bracketing pair
OBJECTS_UNSAFE = {"missing": "traffic_missing", "unsynced": "traffic_unsynced"}


def _f(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _vec(value: Any, n: int = 3) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < n:
        return None
    out = [_f(v) for v in value[:n]]
    return None if any(v is None for v in out) else out  # type: ignore[return-value]


_ABSENT = "__absent__"


def traffic_field(row: Mapping[str, Any]) -> Any:
    """``row.traffic`` (or ``tags.traffic``); the ``_ABSENT`` sentinel when neither exists."""
    if "traffic" in row:
        return row.get("traffic")
    tags = row.get("tags")
    if isinstance(tags, Mapping) and "traffic" in tags:
        return tags.get("traffic")
    return _ABSENT


def sample_time(row: Mapping[str, Any], clock: str) -> float | None:
    """When the ego and the traffic of ``row`` were read, in ``clock``; None if not recorded in it."""
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    if clock == "perf":
        lo, hi = _f(ego.get("pc_before")), _f(ego.get("pc_after"))
        return None if lo is None or hi is None or hi < lo else 0.5 * (lo + hi)
    if clock == "wall":
        return _f(row.get("t"))
    if clock == "sim_state":
        return _f(ego.get("sim_t"))
    return None  # camera_sensor and anything unnamed: no sample is in that clock


def image_stamp(row: Mapping[str, Any], cam: str, stamps: Sequence[tuple[str, str]]) -> tuple[float, str] | None:
    cams = row.get("cams") if isinstance(row.get("cams"), Mapping) else {}
    meta = cams.get(cam) if isinstance(cams, Mapping) else None
    if not isinstance(meta, Mapping):
        return None
    for key, clock in stamps:
        t = _f(meta.get(key))
        if t is not None:
            return t, clock
    return None


def _ego(row: Mapping[str, Any]) -> tuple[list[float], list[float]] | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    pos, d = _vec(ego.get("pos")), _vec(ego.get("dir"))
    return None if pos is None or d is None else (pos, d)


def _lerp(a: Sequence[float], b: Sequence[float], w: float) -> list[float]:
    return [x + (y - x) * w for x, y in zip(a, b)]


def _nlerp(a: Sequence[float], b: Sequence[float], w: float) -> list[float] | None:
    v = _lerp(a, b, w)
    n = math.sqrt(sum(x * x for x in v))
    return None if n < 1e-9 else [x / n for x in v]


def _key(car: Mapping[str, Any]) -> Any:
    return ("id", car["id"]) if car.get("id") is not None else ("name", str(car.get("name") or ""))


def _cars_at(a: list[Any], b: list[Any], w: float) -> list[dict[str, Any]] | None:
    """Every car interpolated; None when any car is not in both samples or lacks a pose."""
    ka = {_key(c): c for c in a if isinstance(c, Mapping)}
    kb = {_key(c): c for c in b if isinstance(c, Mapping)}
    if set(ka) != set(kb) or len(ka) != len([c for c in a if isinstance(c, Mapping)]):
        return None
    out = []
    for k, ca in ka.items():
        cb = kb[k]
        pa, pb = _vec(ca.get("pos")), _vec(cb.get("pos"))
        da, db = _vec(ca.get("dir")), _vec(cb.get("dir"))
        if pa is None or pb is None or da is None or db is None:
            return None
        va, vb = _vec(ca.get("vel")), _vec(cb.get("vel"))
        d = _nlerp(da, db, w)
        if d is None:
            return None
        car = dict(ca if w < 0.5 else cb)
        car["pos"] = _lerp(pa, pb, w)
        car["dir"] = d
        car["vel"] = None if va is None or vb is None else _lerp(va, vb, w)
        car["heading_rad"] = None if d[0] == 0.0 and d[1] == 0.0 else math.atan2(d[1], d[0])
        out.append(car)
    return out


def _adjacent(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Consecutive rows of one drive: next index, same segment and spawn (no teleport between)."""
    ia, ib = a.get("i"), b.get("i")
    if not isinstance(ia, int) or not isinstance(ib, int) or ib != ia + 1:
        return False
    return all(a.get(k) == b.get(k) for k in ("segment", "spawn_type", "source", "source_root"))


def sync_row(
    rows: Sequence[Mapping[str, Any]],
    k: int,
    *,
    cam: str = "main",
    stamps: Sequence[tuple[str, str]] = CAPTURE_STAMPS,
    max_bracket_s: float = MAX_BRACKET_S,
) -> dict[str, Any]:
    """Traffic and ego for the image of ``rows[k]`` (rows of one clip, in order)."""
    row = rows[k]
    stamp = image_stamp(row, cam, stamps)
    if stamp is None:
        field = traffic_field(row)
        if field == _ABSENT:
            return {"status": "absent"}
        if not isinstance(field, list):
            return {"status": "missing"}
        return {"status": "unstamped", "clock": None, "t_img": None}
    t_img, clock = stamp
    unsynced = {"status": "unsynced", "clock": clock, "t_img": t_img}
    # The rows of this drive around k (adjacent, no gap or respawn): the image can be a few ticks old.
    lo = k
    while lo > 0 and k - lo < SEARCH_ROWS and _adjacent(rows[lo - 1], rows[lo]):
        lo -= 1
    hi = k
    while hi + 1 < len(rows) and hi - k < SEARCH_ROWS and _adjacent(rows[hi], rows[hi + 1]):
        hi += 1
    for j0 in range(lo, hi):
        a, b = rows[j0], rows[j0 + 1]
        # Gap is tb-ta in `clock` (the stamp's declared clock), never a mixed perf/wall delta.
        ta, tb = sample_time(a, clock), sample_time(b, clock)
        if ta is None or tb is None or not (ta <= t_img <= tb) or tb - ta > max_bracket_s:
            continue
        fa, fb = traffic_field(a), traffic_field(b)
        ea, eb = _ego(a), _ego(b)
        if not isinstance(fa, list) or not isinstance(fb, list) or ea is None or eb is None:
            return unsynced
        w = 0.0 if tb == ta else (t_img - ta) / (tb - ta)
        cars = _cars_at(fa, fb, w)
        d = _nlerp(ea[1], eb[1], w)
        if cars is None or d is None:
            return unsynced
        return {"status": "synced", "clock": clock, "t_img": t_img, "w": w, "from": [a.get("i"), b.get("i")],
                "ego": {"pos": _lerp(ea[0], eb[0], w), "dir": d}, "traffic": cars}
    return unsynced


def sync_traffic_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    cam: str = "main",
    stamps: Sequence[tuple[str, str]] = CAPTURE_STAMPS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Copies of ``rows`` with ``traffic_sync`` set; unknown object labels get ``label_unsafe``.

    Rows are taken in the given order; brackets only join adjacent rows of one drive.
    """
    out = [dict(r) for r in rows]
    counts: dict[str, int] = {}
    for k, row in enumerate(out):
        got = sync_row(out, k, cam=cam, stamps=stamps)
        status = got["status"]
        counts[status] = counts.get(status, 0) + 1
        if status == "absent":
            continue
        row["traffic_sync"] = got
        if status in OBJECTS_UNSAFE:
            row["objects_label_unsafe"] = OBJECTS_UNSAFE[status]
    return out, counts


def objects_known(row: Mapping[str, Any]) -> bool:
    """False when this row's object labels are unknown (null traffic or no time match)."""
    if row.get("objects_label_unsafe"):
        return False
    sync = row.get("traffic_sync")
    if isinstance(sync, Mapping):
        return sync.get("status") in ("synced", "unstamped")
    field = traffic_field(row)
    return field == _ABSENT or isinstance(field, list)


def clip_key(row: Mapping[str, Any]) -> str:
    """The recording a row came from: multi-root ``source``, else ``source_root``, else one root."""
    for key in ("source", "source_root"):
        if row.get(key) not in (None, ""):
            return str(row[key])
    return "<root>"


def mask_summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per clip: rows, rows whose objects term is masked, their share, and the status counts.

    Rows without a traffic key are not counted as masked (their objects come from tech, if any).
    """
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        c = out.setdefault(clip_key(row), {"rows": 0, "objects_masked": 0, "status": {}})
        c["rows"] += 1
        sync = row.get("traffic_sync")
        status = sync.get("status") if isinstance(sync, Mapping) else "absent"
        c["status"][status] = c["status"].get(status, 0) + 1
        if row.get("objects_label_unsafe"):
            c["objects_masked"] += 1
    for c in out.values():
        c["masked_share"] = round(c["objects_masked"] / c["rows"], 4) if c["rows"] else 0.0
    return out


def describe_mask(summary: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """One log line per clip (the loader prints these)."""
    lines = []
    for clip in sorted(summary):
        c = summary[clip]
        st = ",".join(f"{k}={v}" for k, v in sorted(c["status"].items()))
        lines.append(f"[GVD] traffic-sync clip={clip} rows={c['rows']} objects_masked={c['objects_masked']} "
                     f"share={c['masked_share']:.1%} {st}")
    return lines

