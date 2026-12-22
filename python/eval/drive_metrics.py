"""Offline driving safety & comfort scorecard for recorded BeamNG clips.

Pure NumPy + stdlib. Reads ``state.jsonl`` (+ optional ``gt.jsonl``) from a clip
directory and produces a strict-JSON scorecard; ``compare_scorecards`` diffs two
scorecards (baseline vs candidate) with deterministic regression flags.

Real clip schema (rv-preview / gvd-data recorders):
  state row: ``i``, ``t`` (wall clock), ``segment`` (str), ``ego`` {``sim_t``,
    ``speed_mps``, ``yaw_rate``, ``dir`` [x,y,z], ``pos``, ``vel``, ``damage``},
    ``pedals`` {``brake`` ...}, ``wheel`` {``steer`` ...}, ``traffic`` [ {``pos``, ``vel``} ] | None
  gt row: ``i``, ``t``, ``tech`` {``lane_gt`` [14] = center/left/right x at 5/10/20/30 m,
    heading_err, confidence; ``lane_gt_valid`` [14]; ``heading_err_rad``; ``off_road``}
Flat synthetic schemas (``sim_t``, ``speed``, ``yaw``, ``steer``, ``brake`` ...) are
accepted as fallbacks.

Time base: ``ego.sim_t`` -> ``sim_t`` -> ``t``. Rows with a non-finite timestamp are
dropped. A derivative / event link between consecutive kept rows exists only when
they share a segment and ``0 < dt <= max_gap_s``.

CLI:
  python -m python.eval.drive_metrics <clip_dir> [--json-out f] [--config c.json]
  python -m python.eval.drive_metrics --compare <base_clip> <cand_clip> [--json-out f]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = 1
_LOOKAHEADS_M = (5.0, 10.0, 20.0, 30.0)


# ------------------------------------------------------------------ config
@dataclass
class DriveMetricsConfig:
    max_gap_s: float = 0.5
    hard_brake_decel_mps2: float = 4.5
    hard_brake_pedal_thresh: float = 0.7
    spinout_yaw_rate_rps: float = 1.2
    yaw_spike_rps: float = 0.8
    severe_ttc_s: float = 1.5
    ttc_max_dist_m: float = 80.0
    ttc_lateral_corridor_m: float = 2.5
    off_road_lat_err_m: float = 2.0
    damage_eps: float = 1e-6
    regression_rel_tol: float = 0.05
    regression_abs_tol: float = 1e-3
    regression_tol: dict = field(default_factory=dict)

    _POSITIVE = ("max_gap_s", "hard_brake_decel_mps2", "spinout_yaw_rate_rps", "yaw_spike_rps",
                 "severe_ttc_s", "ttc_max_dist_m", "ttc_lateral_corridor_m", "off_road_lat_err_m")
    _NONNEG = ("damage_eps", "regression_rel_tol", "regression_abs_tol")

    def __post_init__(self) -> None:
        for f in fields(self):
            if f.name == "regression_tol":
                continue
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"{f.name} must be a real number, got {v!r}")
            v = float(v)
            if not math.isfinite(v):
                raise ValueError(f"{f.name} must be finite, got {v!r}")
            setattr(self, f.name, v)
        for name in self._POSITIVE:
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        for name in self._NONNEG:
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)!r}")
        if not 0.0 <= self.hard_brake_pedal_thresh <= 1.0:
            raise ValueError(f"hard_brake_pedal_thresh must be in [0, 1], got {self.hard_brake_pedal_thresh!r}")
        if self.yaw_spike_rps > self.spinout_yaw_rate_rps:
            raise ValueError("yaw_spike_rps must be <= spinout_yaw_rate_rps")
        if not isinstance(self.regression_tol, Mapping):
            raise ValueError("regression_tol must be a mapping metric -> abs tolerance")
        tol = {}
        for k, v in self.regression_tol.items():
            if k not in METRIC_DIRECTION:
                raise ValueError(f"regression_tol: unknown metric {k!r}")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0:
                raise ValueError(f"regression_tol[{k!r}] must be a finite number >= 0, got {v!r}")
            tol[str(k)] = float(v)
        self.regression_tol = tol

    @classmethod
    def from_mapping(cls, m: Mapping[str, Any] | None) -> "DriveMetricsConfig":
        if m is None:
            return cls()
        if not isinstance(m, Mapping):
            raise ValueError(f"config must be a JSON object / mapping, got {type(m).__name__}")
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(m) - names)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**dict(m))


# ------------------------------------------------------------------ helpers
def wrap_yaw(a: float) -> float:
    """Wrap angle to (-pi, pi]."""
    w = math.fmod(a + math.pi, 2.0 * math.pi)
    if w <= 0.0:
        w += 2.0 * math.pi
    return w - math.pi


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            return None
    if not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _flag(v: Any) -> bool | None:
    """Tri-state truthiness for bool / 0-1 / 'true'/'false' / None / NaN."""
    if v is None:
        return None
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "yes", "1", "1.0"):
            return True
        if s in ("false", "no", "0", "0.0"):
            return False
        return None
    n = _num(v)
    if n is None:
        return None
    return n > 0.5


def _get(row: Mapping[str, Any], *paths: str) -> Any:
    for p in paths:
        cur: Any = row
        ok = True
        for part in p.split("."):
            if isinstance(cur, Mapping) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok and cur is not None:
            return cur
    return None


def _vec2(v: Any) -> tuple[float, float] | None:
    if isinstance(v, Mapping):
        x, y = _num(v.get("x")), _num(v.get("y"))
    elif isinstance(v, (list, tuple)) and len(v) >= 2:
        x, y = _num(v[0]), _num(v[1])
    else:
        return None
    if x is None or y is None:
        return None
    return x, y


def _frame_key(v: Any) -> Any:
    """Hashable scalar frame key (int/str; integral finite float), else None."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    return None


def _seg_key(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return json.dumps(v, sort_keys=True, default=str)


def _rms(a: np.ndarray) -> float:
    """Overflow-safe RMS of a non-negative array: scale by max before squaring."""
    if a.size == 0:
        return 0.0
    m = float(np.max(a))
    if not m > 0.0:
        return 0.0
    return m * math.sqrt(float(np.mean((a / m) ** 2)))


def _hypot(x: float, y: float) -> float:
    """Overflow-safe hypot."""
    m = max(abs(x), abs(y))
    if m == 0.0:
        return 0.0
    if not math.isfinite(m):
        return math.inf
    return m * math.hypot(x / m, y / m)


def _stats(vals: Sequence[float]) -> dict:
    a = np.abs(np.asarray([v for v in vals if v is not None and math.isfinite(v)], dtype=np.float64))
    if a.size == 0:
        return {"rms": None, "p95": None, "max": None, "n": 0}
    return {
        "rms": _rms(a),
        "p95": float(np.percentile(a, 95.0)),
        "max": float(a.max()),
        "n": int(a.size),
    }


def _clean(o: Any) -> Any:
    """Replace non-finite floats with None recursively (strict JSON guarantee)."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def to_json(obj: Any, indent: int | None = 2) -> str:
    return json.dumps(_clean(obj), allow_nan=False, sort_keys=True, indent=indent)


def atomic_write_json(path: str | os.PathLike, obj: Any) -> None:
    path = Path(path)
    text = to_json(obj) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent or "."))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def load_jsonl(path: str | os.PathLike) -> tuple[list[dict], int]:
    """Return (dict rows, skipped line count). Bad JSON / non-dict lines are skipped."""
    rows: list[dict] = []
    bad = 0
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                bad += 1
                continue
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                bad += 1
    return rows, bad


# ------------------------------------------------------------------ parsing
@dataclass
class _Sample:
    idx: int
    t: float
    seg: Any
    speed: float | None
    yaw: float | None
    yaw_rate: float | None
    steer: float | None
    brake: float | None
    aeb: bool
    damage: float | None
    pos: tuple[float, float] | None
    vel: tuple[float, float] | None
    heading: tuple[float, float] | None
    actors: list
    frame: Any
    wall_t: float | None


def _parse_state_row(row: Mapping[str, Any], idx: int) -> _Sample | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    t = _num(ego.get("sim_t"))
    if t is None:
        t = _num(row.get("sim_t"))
    if t is None:
        t = _num(row.get("t"))
    if t is None:
        return None
    speed = _num(_get(row, "ego.speed_mps", "ego.speed", "speed_mps", "speed"))
    vel = _vec2(_get(row, "ego.vel", "vel"))
    if speed is None and vel is not None:
        speed = _num(_hypot(vel[0], vel[1]))
    d = _vec2(_get(row, "ego.dir", "dir"))
    heading = None
    yaw = None
    if d is not None:
        # scale first so huge finite components cannot overflow the norm
        dm_ = max(abs(d[0]), abs(d[1]))
        if dm_ >= 1e-9 and math.isfinite(dm_):
            sx, sy = d[0] / dm_, d[1] / dm_
            n = math.hypot(sx, sy)
            heading = (sx / n, sy / n)
            yaw = math.atan2(sy, sx)
        yaw = math.atan2(d[1], d[0])
    if yaw is None:
        y = _num(_get(row, "ego.yaw", "ego.heading_rad", "yaw", "heading_rad"))
        if y is not None:
            yaw = wrap_yaw(y)
            heading = (math.cos(yaw), math.sin(yaw))
    aeb = False
    for key in ("aeb", "aeb_active", "ego.aeb", "ego.aeb_active", "safety.aeb", "safety.aeb_active"):
        if _flag(_get(row, key)) is True:
            aeb = True
            break
    actors = _get(row, "traffic", "vehicles", "objects", "actors")
    frame = None
    for key in ("i", "frame", "frame_idx"):
        if key in row and row[key] is not None:
            frame = _frame_key(row[key])
            if frame is not None:
                break
    return _Sample(
        idx=idx,
        t=t,
        seg=_seg_key(_get(row, "segment_id", "segment", "ego.segment_id", "ego.segment")),
        speed=speed,
        yaw=yaw,
        yaw_rate=_num(_get(row, "ego.yaw_rate", "yaw_rate")),
        steer=_num(_get(row, "wheel.steer", "steer", "steering", "controls.steer")),
        brake=_num(_get(row, "pedals.brake", "brake", "controls.brake")),
        aeb=aeb,
        damage=_num(_get(row, "ego.damage", "damage")),
        pos=_vec2(_get(row, "ego.pos", "pos", "ego.position")),
        vel=vel,
        heading=heading,
        actors=actors if isinstance(actors, list) else [],
        frame=frame,
        wall_t=_num(row.get("t")),
    )


def _links(s: Sequence[_Sample], cfg: DriveMetricsConfig) -> list[bool]:
    """links[k] True iff sample k -> k+1 is a valid derivative/event link."""
    out = []
    for k in range(len(s) - 1):
        dt = s[k + 1].t - s[k].t
        out.append(s[k].seg == s[k + 1].seg and dt > 0.0 and dt <= cfg.max_gap_s)
    return out


# ------------------------------------------------------------------ comfort
def _interval_kinematics(s: Sequence[_Sample], links: Sequence[bool]):
    """Per link k (sample k -> k+1): midpoint time, a_lon, a_lat, steer_rate (None if unavailable)."""
    n = len(links)
    tm = [None] * n
    a_lon = [None] * n
    a_lat = [None] * n
    steer_rate = [None] * n
    yaw_rate_iv = [None] * n
    for k in range(n):
        if not links[k]:
            continue
        a, b = s[k], s[k + 1]
        dt = b.t - a.t
        tm[k] = 0.5 * (a.t + b.t)
        if a.speed is not None and b.speed is not None:
            a_lon[k] = (b.speed - a.speed) / dt
        if a.yaw_rate is not None and b.yaw_rate is not None:
            yr = 0.5 * (a.yaw_rate + b.yaw_rate)
        elif a.yaw is not None and b.yaw is not None:
            yr = wrap_yaw(b.yaw - a.yaw) / dt
        elif a.yaw_rate is not None or b.yaw_rate is not None:
            yr = a.yaw_rate if a.yaw_rate is not None else b.yaw_rate
        else:
            yr = None
        yaw_rate_iv[k] = yr
        if yr is not None and a.speed is not None and b.speed is not None:
            a_lat[k] = 0.5 * (a.speed + b.speed) * yr
        if a.steer is not None and b.steer is not None:
            steer_rate[k] = (b.steer - a.steer) / dt
    return tm, a_lon, a_lat, steer_rate, yaw_rate_iv


def _jerk(tm, acc, links):
    """Jerk on consecutive valid intervals that are themselves linked (k -> k+1 linked)."""
    out = []
    for k in range(len(acc) - 1):
        if acc[k] is None or acc[k + 1] is None or not links[k + 1]:
            continue
        dt = tm[k + 1] - tm[k]
        if dt > 0.0:
            out.append((acc[k + 1] - acc[k]) / dt)
    return out


# ------------------------------------------------------------------ events
def _episodes(active: Sequence[bool], s: Sequence[_Sample], links: Sequence[bool]) -> tuple[int, float]:
    """Count contiguous active runs and their durations.

    Run duration = t_last - t_first (a single-sample run has duration 0). Two active
    samples join one run only via a valid link.
    """
    n = len(s)
    count = 0
    dur = 0.0
    k = 0
    while k < n:
        if not active[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and active[j + 1] and links[j]:
            j += 1
        count += 1
        dur += s[j].t - s[k].t
        k = j + 1
    return count, dur


def _sample_yaw_rate(s: Sequence[_Sample], links, yaw_rate_iv) -> list[float | None]:
    out: list[float | None] = []
    for k, smp in enumerate(s):
        if smp.yaw_rate is not None:
            out.append(smp.yaw_rate)
            continue
        cand = []
        if k < len(yaw_rate_iv) and links[k] and smp.yaw is not None and s[k + 1].yaw is not None:
            cand.append(wrap_yaw(s[k + 1].yaw - smp.yaw) / (s[k + 1].t - smp.t))
        if k > 0 and links[k - 1] and smp.yaw is not None and s[k - 1].yaw is not None:
            cand.append(wrap_yaw(smp.yaw - s[k - 1].yaw) / (smp.t - s[k - 1].t))
        out.append(sum(cand) / len(cand) if cand else None)
    return out


def _ttc_frame(smp: _Sample, cfg: DriveMetricsConfig) -> float | None:
    if smp.pos is None or smp.heading is None:
        return None
    fx, fy = smp.heading
    rx, ry = fy, -fx  # right vector (x right, y forward convention)
    evx, evy = smp.vel if smp.vel is not None else (
        (smp.speed * fx, smp.speed * fy) if smp.speed is not None else (None, None))
    if evx is None:
        return None
    best = None
    for a in smp.actors:
        if not isinstance(a, Mapping):
            continue
        ap = _vec2(a.get("pos"))
        av = _vec2(a.get("vel"))
        if ap is None or av is None:
            continue
        dx, dy = ap[0] - smp.pos[0], ap[1] - smp.pos[1]
        lon = dx * fx + dy * fy
        lat = dx * rx + dy * ry
        if not (math.isfinite(lon) and math.isfinite(lat)):
            continue
        if lon <= 0.0 or lon > cfg.ttc_max_dist_m or abs(lat) > cfg.ttc_lateral_corridor_m:
            continue
        closing = (evx - av[0]) * fx + (evy - av[1]) * fy
        if closing <= 1e-6:
            continue
        ttc = lon / closing
        if not math.isfinite(ttc):
            continue
        if best is None or ttc < best:
            best = ttc
    return best


def _damage(s: Sequence[_Sample], links, cfg) -> tuple[float, int]:
    total = 0.0
    events = 0
    in_rise = False
    prev: float | None = None
    for k, smp in enumerate(s):
        linked_prev = k > 0 and links[k - 1]
        if not linked_prev:
            prev = None
            in_rise = False
        if smp.damage is None:
            continue
        if prev is not None:
            inc = smp.damage - prev
            if inc > cfg.damage_eps:
                total += inc
                if not in_rise:
                    events += 1
                in_rise = True
            else:
                in_rise = False
        prev = smp.damage
    return total, events


# ------------------------------------------------------------------ lane gt
def _lane_from_gt_row(g: Mapping[str, Any]) -> tuple[float | None, bool | None, bool]:
    """Return (lateral error m or None, off_road flag, row carries lane info)."""
    tech = g.get("tech") if isinstance(g.get("tech"), Mapping) else None
    src = tech if tech is not None and ("lane_gt" in tech or "off_road" in tech) else g
    lg = src.get("lane_gt")
    off = _flag(src.get("off_road"))
    has = lg is not None or "off_road" in src or "lateral_error_m" in src
    err: float | None = None
    if isinstance(lg, Mapping):
        lv = _flag(lg.get("lane_valid", lg.get("valid")))
        if lv is not False:
            err = _num(lg.get("lateral_error_m"))
            if err is None:
                cx = _num(lg.get("center_x"))
                err = -cx if cx is not None else None
        if off is None:
            off = _flag(lg.get("off_road"))
    elif isinstance(lg, (list, tuple)) and len(lg) >= 4:
        valid = src.get("lane_gt_valid")
        ok = True
        if isinstance(valid, (list, tuple)) and len(valid) >= 4:
            ok = _flag(valid[0]) is True and _flag(valid[3]) is True
        elif valid is not None and not isinstance(valid, (list, tuple)):
            ok = _flag(valid) is True
        c5, c10 = _num(lg[0]), _num(lg[3])
        if ok and c5 is not None and c10 is not None:
            # c(y) = -offset + y*sin(h)  =>  offset = c10 - 2*c5 (extrapolate to the ego)
            err = c10 - 2.0 * c5
    elif lg is None:
        err = _num(src.get("lateral_error_m"))
    return err, off, has


def _lane_metrics(samples: Sequence[_Sample], gt_rows: list[dict] | None, links, cfg) -> dict:
    empty = {"has_gt": False, "lane_valid_samples": 0, "lane_center_rmse_m": None, "lane_center_p95_m": None,
             "lane_center_max_m": None, "off_road_event_count": None, "off_road_duration_s": None,
             "off_road_fraction": None}
    if not gt_rows:
        return empty
    parsed = []
    any_lane = False
    for g in gt_rows:
        err, off, has = _lane_from_gt_row(g)
        any_lane = any_lane or has
        key = None
        for kk in ("i", "frame", "frame_idx"):
            if kk in g and g[kk] is not None:
                key = _frame_key(g[kk])
                if key is not None:
                    break
        parsed.append((key, _num(g.get("sim_t")), _num(g.get("t")), err, off))
    if not any_lane:
        return empty
    by_frame: dict = {}
    for key, _, _, err, off in parsed:
        if key is not None and key not in by_frame:
            by_frame[key] = (err, off)
    gt_sim = [(st, err, off) for _, st, _, err, off in parsed if st is not None]
    gt_wall = sorted([(wt, err, off) for _, _, wt, err, off in parsed if wt is not None], key=lambda x: x[0])
    wall_ts = np.asarray([w[0] for w in gt_wall], dtype=np.float64)

    errs: list[float] = []
    active: list[bool] = []
    matched = 0
    known = 0  # samples with a valid lateral error OR a valid off_road flag
    for k, smp in enumerate(samples):
        hit = None
        if smp.frame is not None and smp.frame in by_frame:
            hit = by_frame[smp.frame]
        elif gt_sim:
            best = min(gt_sim, key=lambda x: abs(x[0] - smp.t))
            if abs(best[0] - smp.t) <= cfg.max_gap_s:
                hit = (best[1], best[2])
        elif smp.wall_t is not None and wall_ts.size:
            j = int(np.searchsorted(wall_ts, smp.wall_t))
            cands = [c for c in (j - 1, j) if 0 <= c < wall_ts.size]
            c = min(cands, key=lambda c: abs(wall_ts[c] - smp.wall_t))
            if abs(wall_ts[c] - smp.wall_t) <= cfg.max_gap_s:
                hit = (gt_wall[c][1], gt_wall[c][2])
        elif smp.frame is None and k < len(parsed):
            hit = (parsed[k][3], parsed[k][4])
        if hit is None:
            active.append(False)
            continue
        err, off = hit
        if err is not None:
            errs.append(err)
            matched += 1
        if err is not None or off is not None:
            known += 1
        is_off = (off is True) or (err is not None and abs(err) > cfg.off_road_lat_err_m)
        active.append(bool(is_off) and (err is not None or off is not None))
    if matched == 0 and not any(active):
        out = dict(empty)
        return out
    cnt, dur = _episodes(active, samples, links)
    a = np.abs(np.asarray(errs, dtype=np.float64))
    denom = known
    return {
        "has_gt": True,
        "lane_valid_samples": matched,
        "lane_center_rmse_m": _rms(a) if a.size else None,
        "lane_center_p95_m": float(np.percentile(a, 95.0)) if a.size else None,
        "lane_center_max_m": float(a.max()) if a.size else None,
        "off_road_event_count": cnt,
        "off_road_duration_s": dur,
        "off_road_fraction": float(sum(active) / denom) if denom else None,
    }


# ------------------------------------------------------------------ evaluate
def evaluate_rows(state_rows: Iterable[Any], gt_rows: list[dict] | None = None,
                  cfg: DriveMetricsConfig | None = None, clip: str | None = None,
                  skipped_lines: int = 0) -> dict:
    cfg = cfg or DriveMetricsConfig()
    rows = list(state_rows)
    samples: list[_Sample] = []
    bad = 0
    nonmono = 0
    last_t: dict = {}
    for idx, r in enumerate(rows):
        if not isinstance(r, Mapping):
            bad += 1
            continue
        smp = _parse_state_row(r, idx)
        if smp is None:
            bad += 1
            continue
        # Duplicate / backwards timestamps inside a segment (double-logged or reordered
        # rows) are dropped: they carry no new time and would poison derivatives.
        if smp.seg in last_t and smp.t <= last_t[smp.seg]:
            nonmono += 1
            continue
        last_t[smp.seg] = smp.t
        samples.append(smp)
    links = _links(samples, cfg)
    tm, a_lon, a_lat, steer_rate, yr_iv = _interval_kinematics(samples, links)
    comfort = {
        "a_lat": _stats(a_lat),
        "a_lon": _stats(a_lon),
        "j_lat": _stats(_jerk(tm, a_lat, links)),
        "j_lon": _stats(_jerk(tm, a_lon, links)),
        "steer_rate": _stats(steer_rate),
    }

    # hard brake / AEB
    n = len(samples)
    hb = [False] * n
    aeb = [smp.aeb for smp in samples]
    for k, smp in enumerate(samples):
        if smp.aeb or (smp.brake is not None and smp.brake >= cfg.hard_brake_pedal_thresh):
            hb[k] = True
    for k in range(len(links)):
        if links[k] and a_lon[k] is not None and a_lon[k] <= -cfg.hard_brake_decel_mps2:
            hb[k] = True
            hb[k + 1] = True
    hb_count, hb_dur = _episodes(hb, samples, links)
    aeb_count, aeb_dur = _episodes(aeb, samples, links)

    # TTC
    ttc = [_ttc_frame(smp, cfg) for smp in samples]
    finite = [x for x in ttc if x is not None]
    severe = [x is not None and x < cfg.severe_ttc_s for x in ttc]
    sev_count, sev_dur = _episodes(severe, samples, links)

    dmg_delta, collisions = _damage(samples, links, cfg)

    yr_s = _sample_yaw_rate(samples, links, yr_iv)
    yr_f = [abs(x) for x in yr_s if x is not None]
    spike = [x is not None and abs(x) >= cfg.yaw_spike_rps for x in yr_s]
    spin = [x is not None and abs(x) >= cfg.spinout_yaw_rate_rps for x in yr_s]
    spike_count, _ = _episodes(spike, samples, links)
    spin_count, spin_dur = _episodes(spin, samples, links)

    safety = {
        "min_ttc_s": float(min(finite)) if finite else None,
        "ttc_hazard_frames": len(finite),
        "severe_ttc_count": sev_count,
        "severe_ttc_duration_s": sev_dur,
        "hard_brake_event_count": hb_count,
        "hard_brake_duration_s": hb_dur,
        "aeb_event_count": aeb_count,
        "aeb_duration_s": aeb_dur,
        "damage_delta": dmg_delta,
        "collision_event_count": collisions,
        "max_abs_yaw_rate_rps": float(max(yr_f)) if yr_f else None,
        "yaw_spike_event_count": spike_count,
        "spinout_event_count": spin_count,
        "spinout_duration_s": spin_dur,
    }
    lane = _lane_metrics(samples, gt_rows, links, cfg)
    segs = []
    for smp in samples:
        if not segs or segs[-1] != smp.seg:
            segs.append(smp.seg)
    duration = 0.0
    for k, ok in enumerate(links):
        if ok:
            duration += samples[k + 1].t - samples[k].t
    out = {
        "schema_version": SCHEMA_VERSION,
        "clip": {
            "path": clip,
            "rows_total": len(rows) + skipped_lines,
            "rows_used": n,
            "rows_dropped": bad + skipped_lines + nonmono,
            "rows_nonmonotonic": nonmono,
            "segments": len(segs),
            "linked_duration_s": duration,
            "has_gt_file": gt_rows is not None,
        },
        "config": {f.name: getattr(cfg, f.name) for f in fields(cfg)},
        "comfort": comfort,
        "safety": safety,
        "lane": lane,
    }
    return _clean(out)


def evaluate_clip(clip_dir: str | os.PathLike, cfg: DriveMetricsConfig | None = None) -> dict:
    d = Path(clip_dir)
    state = d / "state.jsonl" if d.is_dir() else d
    if not state.is_file():
        raise FileNotFoundError(f"state.jsonl not found: {state}")
    rows, bad = load_jsonl(state)
    gt_path = state.parent / "gt.jsonl"
    gt = load_jsonl(gt_path)[0] if gt_path.is_file() else None
    return evaluate_rows(rows, gt, cfg, clip=str(d), skipped_lines=bad)


# ------------------------------------------------------------------ compare
METRIC_DIRECTION: dict[str, str] = {}
for _k in ("a_lat", "a_lon", "j_lat", "j_lon", "steer_rate"):
    for _s in ("rms", "p95", "max"):
        METRIC_DIRECTION[f"comfort.{_k}.{_s}"] = "lower"
for _k in ("severe_ttc_count", "severe_ttc_duration_s", "hard_brake_event_count", "hard_brake_duration_s",
           "aeb_event_count", "aeb_duration_s", "damage_delta", "collision_event_count",
           "max_abs_yaw_rate_rps", "yaw_spike_event_count", "spinout_event_count", "spinout_duration_s"):
    METRIC_DIRECTION[f"safety.{_k}"] = "lower"
METRIC_DIRECTION["safety.min_ttc_s"] = "higher_none_best"
for _k in ("lane_center_rmse_m", "lane_center_p95_m", "lane_center_max_m", "off_road_event_count",
           "off_road_duration_s", "off_road_fraction"):
    METRIC_DIRECTION[f"lane.{_k}"] = "lower"


def _metric(card: Mapping[str, Any], name: str) -> float | None:
    cur: Any = card
    for p in name.split("."):
        if not isinstance(cur, Mapping) or p not in cur:
            return None
        cur = cur[p]
    return _num(cur)


def compare_scorecards(base: Mapping[str, Any], cand: Mapping[str, Any],
                       cfg: DriveMetricsConfig | None = None) -> dict:
    cfg = cfg or DriveMetricsConfig()
    metrics = []
    regressions = []
    improved = []
    for name in sorted(METRIC_DIRECTION):
        direction = METRIC_DIRECTION[name]
        b = _metric(base, name)
        c = _metric(cand, name)
        entry = {"metric": name, "direction": direction, "base": b, "cand": c,
                 "delta": None, "pct_delta": None, "status": "unchanged"}
        tol = cfg.regression_tol.get(name)
        status = "unchanged"
        reason = None
        if direction == "higher_none_best":
            if b is None and c is None:
                pass
            elif b is None and c is not None:
                status, reason = "regressed", "new closing hazard (None -> finite min TTC)"
            elif b is not None and c is None:
                status, reason = "improved", "closing hazard cleared (finite -> None min TTC)"
            else:
                entry["delta"] = c - b
                t = tol if tol is not None else max(cfg.regression_abs_tol, cfg.regression_rel_tol * abs(b))
                if c < b - t:
                    status, reason = "regressed", "min TTC decreased"
                elif c > b + t:
                    status, reason = "improved", "min TTC increased"
        else:
            if b is None or c is None:
                if b is None and c is None:
                    status = "unchanged"
                else:
                    status, reason = "incomparable", "metric missing on one side"
            else:
                d = c - b
                entry["delta"] = d
                t = tol if tol is not None else max(cfg.regression_abs_tol, cfg.regression_rel_tol * abs(b))
                if d > t:
                    status, reason = "regressed", "lower-is-better metric increased"
                elif d < -t:
                    status, reason = "improved", "lower-is-better metric decreased"
        if b is not None and c is not None and b != 0.0:
            entry["pct_delta"] = 100.0 * (c - b) / abs(b)
        entry["status"] = status
        metrics.append(entry)
        if status == "regressed":
            regressions.append({"metric": name, "base": b, "cand": c, "delta": entry["delta"],
                                "threshold": tol, "reason": reason})
        elif status == "improved":
            improved.append({"metric": name, "base": b, "cand": c, "delta": entry["delta"], "reason": reason})
    verdict = "REGRESS" if regressions else ("PASS" if improved else "UNCHANGED")
    return _clean({"schema_version": SCHEMA_VERSION, "verdict": verdict, "metrics": metrics,
                   "regressions": regressions, "improved": improved,
                   "regression_rel_tol": cfg.regression_rel_tol, "regression_abs_tol": cfg.regression_abs_tol})


# ------------------------------------------------------------------ summary / CLI
def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.{nd}f}"


def format_summary(card: Mapping[str, Any]) -> str:
    c = card["clip"]
    lines = [f"clip: {c.get('path')}  rows={c.get('rows_used')}/{c.get('rows_total')} "
             f"segments={c.get('segments')} linked={_fmt(c.get('linked_duration_s'), 2)}s"]
    for k in ("a_lat", "a_lon", "j_lat", "j_lon", "steer_rate"):
        s = card["comfort"][k]
        lines.append(f"  comfort {k:<10} rms={_fmt(s['rms'])} p95={_fmt(s['p95'])} max={_fmt(s['max'])}")
    sf = card["safety"]
    lines.append(f"  safety  min_ttc_s={_fmt(sf['min_ttc_s'])} severe_ttc={sf['severe_ttc_count']} "
                 f"hard_brake={sf['hard_brake_event_count']} ({_fmt(sf['hard_brake_duration_s'], 2)}s) "
                 f"aeb={sf['aeb_event_count']}")
    lines.append(f"  safety  damage_delta={_fmt(sf['damage_delta'])} collisions={sf['collision_event_count']} "
                 f"max_yaw_rate={_fmt(sf['max_abs_yaw_rate_rps'])} yaw_spikes={sf['yaw_spike_event_count']} "
                 f"spinouts={sf['spinout_event_count']}")
    ln = card["lane"]
    if ln.get("has_gt"):
        lines.append(f"  lane    rmse={_fmt(ln['lane_center_rmse_m'])} p95={_fmt(ln['lane_center_p95_m'])} "
                     f"max={_fmt(ln['lane_center_max_m'])} off_road={ln['off_road_event_count']} "
                     f"valid={ln['lane_valid_samples']}")
    else:
        lines.append("  lane    no lane GT")
    return "\n".join(lines).encode("ascii", "replace").decode("ascii")


def format_compare(cmp: Mapping[str, Any]) -> str:
    lines = [f"verdict: {cmp['verdict']}  regressions={len(cmp['regressions'])} improved={len(cmp['improved'])}"]
    for m in cmp["metrics"]:
        if m["status"] in ("regressed", "improved"):
            tag = "REGR" if m["status"] == "regressed" else "impr"
            lines.append(f"  {tag} {m['metric']:<34} base={_fmt(m['base'])} cand={_fmt(m['cand'])} "
                         f"delta={_fmt(m['delta'])}")
    return "\n".join(lines).encode("ascii", "replace").decode("ascii")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m python.eval.drive_metrics",
                                 description="Offline driving safety & comfort scorecard")
    ap.add_argument("clip", nargs="?", help="clip directory (state.jsonl [+ gt.jsonl])")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "CAND"), help="compare two clip directories")
    ap.add_argument("--json-out", help="write strict JSON result here")
    ap.add_argument("--config", help="JSON file with DriveMetricsConfig overrides")
    args = ap.parse_args(argv)
    try:
        cfg = DriveMetricsConfig()
        if args.config:
            with open(args.config, "r", encoding="utf-8") as f:
                cfg = DriveMetricsConfig.from_mapping(json.load(f))
        if args.compare:
            base = evaluate_clip(args.compare[0], cfg)
            cand = evaluate_clip(args.compare[1], cfg)
            result = {"base": base, "cand": cand, "compare": compare_scorecards(base, cand, cfg)}
            print(format_summary(base))
            print(format_summary(cand))
            print(format_compare(result["compare"]))
        elif args.clip:
            result = evaluate_clip(args.clip, cfg)
            print(format_summary(result))
        else:
            ap.error("clip or --compare required")
            return 2
        if args.json_out:
            atomic_write_json(args.json_out, result)
    except (OSError, ValueError) as e:
        print(f"error: {e}".encode("ascii", "replace").decode("ascii"), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
