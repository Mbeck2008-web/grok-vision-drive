"""Closed-loop RL Phase 3c: opt-in Sim-Rewind Clean Teacher Rollout Orchestrator.

Consumes #388-style hard-failure records (needs_sim_rewind=True) plus the recorded
BeamNG state rows (>= 15 s pre-event context), picks a safe pre-failure rewind
checkpoint t_rewind = t_event - rewind_lead_s that still keeps >= 15 s of context,
emits a JSON BeamNG rewind + clean teacher rollout job spec, runs it on a
deterministic offline stub sim (or hands it to an injectable live BeamNGpy
transport), validates that the recovered teacher rollout cleared the failure, and
exports #381-compatible (chosen, rejected) hindsight records.

Ego-frame alignment: chosen (teacher rollout) and rejected (recorded drive) are
BOTH anchored at the rewind checkpoint sample (t_rewind): same world pose, same
body heading, same timestamp, so both plans start at (0, 0, 0) in the identical
ego frame and downstream DPO compares like with like.

Pure stdlib + numpy, torch-free, CPU-only. Default OFF (SimRewindConfig.enabled=False).
Never imports beamngpy and never touches a live BeamNG session.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from python.train.plan_labels import (
    DEFAULT_ACCEL_LOOKAHEAD_S,
    DEFAULT_MAX_GAP_S,
    DEFAULT_MIN_SPEED_MPS,
    DEFAULT_STEER_LOOKAHEAD_S,
    PLAN_HORIZON_S,
    PLAN_STEPS,
    PLAN_T_IDXS,
    extract_lookahead_action,
    extract_plan_labels_from_arrays,
    wrap_yaw,
)

JOB_KIND = "gvd_sim_rewind_teacher_job"
JOB_SCHEMA_VERSION = 1
HARD_MIN_CONTEXT_S = 15.0
_EPS = 1e-9
CHECKPOINT_POS_TOL_M = 0.05
CHECKPOINT_YAW_TOL_RAD = 0.01


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _xy(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        x, y = _finite(value.get("x")), _finite(value.get("y"))
        return None if x is None or y is None else (x, y)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        x, y = _finite(value[0]), _finite(value[1])
        return None if x is None or y is None else (x, y)
    return None


# --------------------------------------------------------------------------- config


@dataclass
class SimRewindConfig:
    """Bounds for rewind checkpoint selection, teacher rollout and validation."""

    enabled: bool = False
    rewind_lead_s: float = 3.0
    min_context_s: float = HARD_MIN_CONTEXT_S
    max_gap_s: float = DEFAULT_MAX_GAP_S
    stable_yaw_rate_rps: float = 0.8
    stable_sideslip_rad: float = 0.26  # ~15 deg
    min_stable_speed_mps: float = 0.5
    damage_threshold: float = 0.05
    dt_s: float = 0.05
    seed: int = 0
    teacher_a_lat_max_mps2: float = 2.5
    teacher_a_lon_min_mps2: float = -3.0
    teacher_a_lon_max_mps2: float = 1.5
    teacher_cruise_speed_mps: float | None = None
    obstacle_margin_m: float = 1.0
    obstacle_corridor_m: float = 3.0
    obstacle_time_window_s: float = 1.0
    # validation gates
    min_safe_clearance_m: float = 2.0
    max_offroad_lat_m: float = 2.5
    max_yaw_rate_rps: float = 1.2
    max_heading_dev_rad: float = 0.6
    max_a_lat_mps2: float = 3.5
    max_a_lon_mps2: float = 4.5
    max_speed_mps: float = 40.0
    max_trace_gap_s: float = 0.5

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_context_s) or self.min_context_s < HARD_MIN_CONTEXT_S:
            raise ValueError(f"min_context_s must be >= {HARD_MIN_CONTEXT_S}, got {self.min_context_s}")
        for name in (
            "rewind_lead_s",
            "max_gap_s",
            "stable_yaw_rate_rps",
            "stable_sideslip_rad",
            "dt_s",
            "teacher_a_lat_max_mps2",
            "teacher_a_lon_max_mps2",
            "min_safe_clearance_m",
            "max_offroad_lat_m",
            "max_yaw_rate_rps",
            "max_heading_dev_rad",
            "max_a_lat_mps2",
            "max_a_lon_mps2",
            "max_speed_mps",
            "max_trace_gap_s",
        ):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v <= 0.0:
                raise ValueError(f"{name} must be finite > 0, got {v}")
        if not math.isfinite(self.teacher_a_lon_min_mps2) or self.teacher_a_lon_min_mps2 >= 0.0:
            raise ValueError("teacher_a_lon_min_mps2 must be finite < 0")
        if self.dt_s > self.max_trace_gap_s:
            raise ValueError("dt_s must be <= max_trace_gap_s")
        if isinstance(self.seed, bool) or int(self.seed) != self.seed:
            raise ValueError("seed must be an int")


# --------------------------------------------------------------------------- parsing


def parse_state_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Parse recorded GVD state rows into arrays (same field fallbacks as #381/#388)."""
    n = len(rows)
    sim_t = np.full(n, np.nan)
    pos = np.full((n, 2), np.nan)
    yaw = np.full(n, np.nan)
    speed = np.full(n, np.nan)
    yaw_rate = np.full(n, np.nan)
    damage = np.full(n, np.nan)
    vel_yaw = np.full(n, np.nan)
    segs: list[Any] = [None] * n
    has_seg = False
    obstacles: list[tuple[float, float, float, float]] = []  # (t, x, y, radius)
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else row
        t_i = _finite(ego.get("sim_t"))
        if t_i is None:
            t_i = _finite(row.get("sim_t"))
        if t_i is not None:
            sim_t[i] = t_i
        p = _xy(ego.get("pos")) or _xy(ego.get("position"))
        if p is not None:
            pos[i] = p
        d = _xy(ego.get("dir"))
        if d is not None and math.hypot(*d) >= 1e-6:
            yaw[i] = float(wrap_yaw(math.atan2(d[1], d[0])))
        else:
            ry = _finite(ego.get("yaw"))
            if ry is None:
                ry = _finite(ego.get("heading_rad"))
            if ry is not None:
                yaw[i] = float(wrap_yaw(ry))
        sp = _finite(ego.get("speed_mps"))
        if sp is None:
            sp = _finite(ego.get("speed"))
        vel = _xy(ego.get("vel"))
        if sp is None and vel is not None:
            sp = math.hypot(*vel)
        if sp is not None:
            speed[i] = sp
        yr = _finite(ego.get("yaw_rate"))
        if yr is not None:
            yaw_rate[i] = yr
        dm = _finite(ego.get("damage"))
        if dm is not None:
            damage[i] = dm
        if vel is not None and math.hypot(*vel) >= 0.5:
            vel_yaw[i] = math.atan2(vel[1], vel[0])
        if row.get("segment") is not None:
            segs[i] = row.get("segment")
            has_seg = True
        traffic = row.get("traffic")
        if isinstance(traffic, list) and t_i is not None:
            for ob in traffic:
                if not isinstance(ob, Mapping):
                    continue
                op = _xy(ob.get("pos")) or _xy(ob.get("position"))
                if op is None:
                    continue
                ln = _finite(ob.get("length_m")) or 4.6
                wd = _finite(ob.get("width_m")) or 2.0
                obstacles.append((t_i, op[0], op[1], 0.5 * math.hypot(ln, wd)))
    return {
        "sim_t": sim_t,
        "pos": pos,
        "yaw": yaw,
        "speed": speed,
        "yaw_rate": yaw_rate,
        "damage": damage,
        "vel_yaw": vel_yaw,
        "segment": segs if has_seg else None,
        "obstacles": obstacles,
    }


def _valid_mask(a: Mapping[str, Any]) -> np.ndarray:
    return (
        np.isfinite(a["sim_t"])
        & np.isfinite(a["pos"][:, 0])
        & np.isfinite(a["pos"][:, 1])
        & np.isfinite(a["yaw"])
        & np.isfinite(a["speed"])
    )


def _prev_valid(valid: np.ndarray, j: int) -> int:
    """Index of the closest valid sample strictly before j (-1 if none)."""
    i = j - 1
    while i >= 0 and not valid[i]:
        i -= 1
    return i


def _linked(a: Mapping[str, Any], valid: np.ndarray, j: int, max_gap_s: float = DEFAULT_MAX_GAP_S) -> bool:
    """True if sample j is continuous with the previous valid sample (isolated invalid
    samples are bridged only if the time gap across them stays <= max gap; same gap /
    segment rules as #381 runs)."""
    if j <= 0 or j >= len(valid) or not valid[j]:
        return False
    i = _prev_valid(valid, j)
    if i < 0:
        return False
    dt = float(a["sim_t"][j] - a["sim_t"][i])
    if not math.isfinite(dt) or dt <= 0.0 or dt > float(max_gap_s):
        return False
    seg = a["segment"]
    if seg is not None and seg[j] != seg[i]:
        return False
    return True


def _context_start(a: Mapping[str, Any], valid: np.ndarray, idx: int, max_gap_s: float = DEFAULT_MAX_GAP_S) -> int:
    s = idx
    while True:
        p = _prev_valid(valid, s)
        if p < 0 or not _linked(a, valid, s, max_gap_s):
            return s
        s = p


def _normalize_record(record: Any) -> dict[str, Any] | None:
    if isinstance(record, (str, bytes)):
        try:
            record = json.loads(record)
        except (ValueError, TypeError):
            return None
    if isinstance(record, Mapping):
        return dict(record)
    to_dict = getattr(record, "to_dict", None)
    if callable(to_dict):
        d = to_dict()
        return dict(d) if isinstance(d, Mapping) else None
    return None


def _resolve_event(rec: Mapping[str, Any], a: Mapping[str, Any]) -> tuple[int | None, str | None]:
    n = len(a["sim_t"])
    fi = rec.get("frame_index")
    if fi is None:
        fi = rec.get("frame")
    if fi is not None:
        if isinstance(fi, bool) or not isinstance(fi, (int, np.integer)):
            return None, "invalid_event_time"
        if fi < 0 or fi >= n:
            return None, "invalid_event_time"
        if not np.isfinite(a["sim_t"][int(fi)]):
            return None, "invalid_event_time"
        return int(fi), None
    t_ev = None
    for key in ("t_event", "sim_t"):
        if key in rec and rec.get(key) is not None:
            t_ev = _finite(rec.get(key))
            if t_ev is None:
                return None, "invalid_event_time"
            break
    if t_ev is None or n == 0:
        return None, "invalid_event_time"
    ts = a["sim_t"]
    finite = np.isfinite(ts)
    if not finite.any():
        return None, "invalid_event_time"
    idx = int(np.nanargmin(np.abs(np.where(finite, ts, np.nan) - t_ev)))
    return idx, None


# --------------------------------------------------------------------------- checkpoint


@dataclass
class RewindCheckpoint:
    ok: bool
    reason_codes: list[str] = field(default_factory=list)
    event_index: int = -1
    t_event: float = float("nan")
    t_rewind_target: float = float("nan")
    frame_index: int = -1
    t_rewind: float = float("nan")
    pos: tuple[float, float] = (float("nan"), float("nan"))
    yaw_rad: float = float("nan")
    speed_mps: float = float("nan")
    yaw_rate_rps: float = float("nan")
    pre_rewind_context_s: float = 0.0
    context_start_index: int = -1
    walked_earlier: bool = False
    unstable_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pos"] = [float(self.pos[0]), float(self.pos[1])]
        return d


def _stability_reasons(a: Mapping[str, Any], valid: np.ndarray, j: int, cfg: SimRewindConfig, base_damage: float) -> list[str]:
    reasons: list[str] = []
    if not valid[j]:
        return ["non_finite_state"]
    yr = a["yaw_rate"][j]
    if not np.isfinite(yr):
        # derive from heading change to neighbours when the logged yaw rate is missing
        if (
            0 < j < len(a["yaw"]) - 1
            and np.isfinite(a["yaw"][j - 1])
            and np.isfinite(a["yaw"][j + 1])
            and np.isfinite(a["sim_t"][j - 1])
            and np.isfinite(a["sim_t"][j + 1])
        ):
            dt = float(a["sim_t"][j + 1] - a["sim_t"][j - 1])
            yr = float(wrap_yaw(a["yaw"][j + 1] - a["yaw"][j - 1])) / dt if dt > 0 else float("nan")
    if not np.isfinite(yr):
        reasons.append("non_finite_yaw_rate")
    elif abs(float(yr)) > cfg.stable_yaw_rate_rps:
        reasons.append("yaw_rate_unstable")
    vy = a["vel_yaw"][j]
    if np.isfinite(vy):
        slip = abs(float(wrap_yaw(vy - a["yaw"][j])))
        if slip > cfg.stable_sideslip_rad:
            reasons.append("sideslip_unstable")
    if float(a["speed"][j]) < cfg.min_stable_speed_mps:
        reasons.append("standstill")
    dm = a["damage"][j]
    if np.isfinite(dm) and math.isfinite(base_damage) and float(dm) - base_damage > cfg.damage_threshold:
        reasons.append("damaged")
    return reasons


def compute_rewind_checkpoint(
    record: Any,
    state_rows: Sequence[Mapping[str, Any]],
    config: SimRewindConfig | None = None,
    *,
    arrays: Mapping[str, Any] | None = None,
) -> RewindCheckpoint:
    """Pick the latest stable pre-failure sample at or before t_event - rewind_lead_s
    that still keeps >= min_context_s (>= 15 s) of continuous pre-rewind context."""
    cfg = config or SimRewindConfig()
    rec = _normalize_record(record)
    if rec is None:
        return RewindCheckpoint(ok=False, reason_codes=["invalid_record"])
    a = arrays if arrays is not None else parse_state_rows(state_rows)
    n = len(a["sim_t"])
    if n == 0:
        return RewindCheckpoint(ok=False, reason_codes=["empty_state"])
    ev, err = _resolve_event(rec, a)
    if ev is None:
        return RewindCheckpoint(ok=False, reason_codes=[err or "invalid_event_time"])
    valid = _valid_mask(a)
    t_event = float(a["sim_t"][ev])
    target = t_event - float(cfg.rewind_lead_s)
    cp = RewindCheckpoint(ok=False, event_index=ev, t_event=t_event, t_rewind_target=target)

    # context available at the event bounds what any rewind can preserve
    gap = float(cfg.max_gap_s)
    ev_start = _context_start(a, valid, ev, gap) if valid[ev] else ev
    # nominal: latest sample strictly before the event with sim_t <= target
    j = ev - 1
    while j >= 0 and ((not valid[j]) or a["sim_t"][j] > target + _EPS):
        j -= 1
    if j < 0:
        cp.reason_codes = ["insufficient_pre_rewind_context"]
        return cp
    nominal = j
    base_damage = float(a["damage"][ev_start]) if np.isfinite(a["damage"][ev_start]) else float("nan")

    seen_unstable: list[str] = []
    context_blocked = False
    while j >= 0:
        if j < ev_start or not _connected_forward(a, valid, j, ev, gap):
            break
        ctx = float(a["sim_t"][j] - a["sim_t"][_context_start(a, valid, j, gap)]) if valid[j] else 0.0
        if ctx < cfg.min_context_s - 1e-6:
            context_blocked = True
            break
        bad = _stability_reasons(a, valid, j, cfg, base_damage)
        if not bad:
            s = _context_start(a, valid, j, gap)
            cp.ok = True
            cp.frame_index = j
            cp.t_rewind = float(a["sim_t"][j])
            cp.pos = (float(a["pos"][j, 0]), float(a["pos"][j, 1]))
            cp.yaw_rad = float(a["yaw"][j])
            cp.speed_mps = float(a["speed"][j])
            yr = a["yaw_rate"][j]
            cp.yaw_rate_rps = float(yr) if np.isfinite(yr) else 0.0
            cp.pre_rewind_context_s = float(a["sim_t"][j] - a["sim_t"][s])
            cp.context_start_index = s
            cp.walked_earlier = j != nominal
            cp.unstable_reasons = sorted(set(seen_unstable))
            return cp
        seen_unstable.extend(bad)
        j -= 1
        while j >= 0 and not valid[j]:
            seen_unstable.append("non_finite_state")
            j -= 1
    cp.unstable_reasons = sorted(set(seen_unstable))
    if seen_unstable:
        cp.reason_codes = ["no_safe_rewind_checkpoint"]
        if context_blocked:
            cp.reason_codes.append("insufficient_pre_rewind_context")
    else:
        cp.reason_codes = ["insufficient_pre_rewind_context"]
    return cp


def _connected_forward(
    a: Mapping[str, Any], valid: np.ndarray, j: int, ev: int, max_gap_s: float = DEFAULT_MAX_GAP_S
) -> bool:
    """Every valid sample in (j, ev] is continuous with its previous valid sample."""
    for k in range(j + 1, ev + 1):
        if valid[k] and not _linked(a, valid, k, max_gap_s):
            return False
    return True


# --------------------------------------------------------------------------- job spec


def _next_valid(valid: np.ndarray, j: int) -> int:
    """Index of the closest valid sample strictly after j (len(valid) if none)."""
    i = j + 1
    n = len(valid)
    while i < n and not valid[i]:
        i += 1
    return i


def _reference_path(
    a: Mapping[str, Any], valid: np.ndarray, k: int, ev: int, max_gap_s: float = DEFAULT_MAX_GAP_S
) -> dict[str, list[float]]:
    """Reference path for the teacher: recorded positions from the context start through
    the end of the event's continuous run (the driven road geometry)."""
    n = len(a["sim_t"])
    s = _context_start(a, valid, k, max_gap_s)
    e = ev
    while True:
        nx = _next_valid(valid, e)
        if nx >= n or not _linked(a, valid, nx, max_gap_s):
            break
        e = nx
    # bridged isolated invalid samples are skipped: every emitted point must be finite
    idx = [i for i in range(s, e + 1) if valid[i]]
    return {
        "t": [float(a["sim_t"][i]) for i in idx],
        "x": [float(a["pos"][i, 0]) for i in idx],
        "y": [float(a["pos"][i, 1]) for i in idx],
        "rewind_path_index": int(sum(1 for i in idx if i < k)),
    }


def build_job_spec(
    record: Any,
    checkpoint: RewindCheckpoint,
    state_rows: Sequence[Mapping[str, Any]],
    config: SimRewindConfig | None = None,
    *,
    arrays: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config or SimRewindConfig()
    if not checkpoint.ok:
        raise ValueError("cannot build a job spec from a rejected checkpoint")
    rec = _normalize_record(record) or {}
    a = arrays if arrays is not None else parse_state_rows(state_rows)
    valid = _valid_mask(a)
    k = checkpoint.frame_index
    ref = _reference_path(a, valid, k, checkpoint.event_index, float(cfg.max_gap_s))
    obs = [
        {"t": float(t), "x": float(x), "y": float(y), "radius_m": float(r)}
        for (t, x, y, r) in a["obstacles"]
        if t >= a["sim_t"][checkpoint.context_start_index] - _EPS
    ]
    cruise = cfg.teacher_cruise_speed_mps
    if cruise is None:
        sp = a["speed"][checkpoint.context_start_index : k + 1]
        sp = sp[np.isfinite(sp)]
        cruise = float(np.percentile(sp, 75)) if sp.size else checkpoint.speed_mps
        cruise = max(float(cruise), float(checkpoint.speed_mps))
    rollout_end = max(checkpoint.t_event + PLAN_HORIZON_S, checkpoint.t_rewind + PLAN_HORIZON_S)
    return {
        "kind": JOB_KIND,
        "schema_version": JOB_SCHEMA_VERSION,
        "event_id": str(rec.get("event_id") or rec.get("id") or ""),
        "clip_id": str(rec.get("clip_id") or rec.get("clip") or ""),
        "sim_rewind_reasons": [str(x) for x in (rec.get("sim_rewind_reasons") or [])],
        "t_event": float(checkpoint.t_event),
        "event_index": int(checkpoint.event_index),
        "t_rewind": float(checkpoint.t_rewind),
        "t_rewind_target": float(checkpoint.t_rewind_target),
        "rewind_index": int(k),
        "pre_rewind_context_s": float(checkpoint.pre_rewind_context_s),
        "rollout_end_t": float(rollout_end),
        "seed": int(cfg.seed),
        "dt_s": float(cfg.dt_s),
        "checkpoint": {
            "pos": [float(checkpoint.pos[0]), float(checkpoint.pos[1])],
            "yaw_rad": float(checkpoint.yaw_rad),
            "speed_mps": float(checkpoint.speed_mps),
            "yaw_rate_rps": float(checkpoint.yaw_rate_rps),
        },
        "teacher": {
            "controller": "curvature_speed_bounded_path_tracker",
            "a_lat_max_mps2": float(cfg.teacher_a_lat_max_mps2),
            "a_lon_min_mps2": float(cfg.teacher_a_lon_min_mps2),
            "a_lon_max_mps2": float(cfg.teacher_a_lon_max_mps2),
            "cruise_speed_mps": float(cruise),
            "obstacle_margin_m": float(cfg.obstacle_margin_m),
            "obstacle_corridor_m": float(cfg.obstacle_corridor_m),
            "obstacle_time_window_s": float(cfg.obstacle_time_window_s),
        },
        "reference_path": ref,
        "obstacles": obs,
    }


def validate_job_spec(job: Any) -> dict[str, Any]:
    if not isinstance(job, Mapping):
        raise ValueError("job spec must be a mapping")
    if job.get("kind") != JOB_KIND:
        raise ValueError(f"job kind must be {JOB_KIND!r}")
    for key in ("t_event", "t_rewind", "rollout_end_t"):
        if _finite(job.get(key)) is None:
            raise ValueError(f"job.{key} must be finite")
    if float(job["t_rewind"]) >= float(job["t_event"]):
        raise ValueError("job.t_rewind must be before job.t_event")
    if float(job["rollout_end_t"]) < float(job["t_event"]) + PLAN_HORIZON_S - 1e-6:
        raise ValueError("job.rollout_end_t must be >= t_event + PLAN_HORIZON_S")
    cp = job.get("checkpoint")
    if not isinstance(cp, Mapping):
        raise ValueError("job.checkpoint missing")
    pos = cp.get("pos")
    if not isinstance(pos, (list, tuple)) or len(pos) < 2 or _finite(pos[0]) is None or _finite(pos[1]) is None:
        raise ValueError("job.checkpoint.pos must be finite [x, y]")
    for key in ("yaw_rad", "speed_mps"):
        if _finite(cp.get(key)) is None:
            raise ValueError(f"job.checkpoint.{key} must be finite")
    ref = job.get("reference_path")
    if not isinstance(ref, Mapping) or len(ref.get("x") or []) < 2 or len(ref.get("x") or []) != len(ref.get("y") or []):
        raise ValueError("job.reference_path must hold >= 2 points")
    if not all(_finite(v) is not None for v in list(ref["x"]) + list(ref["y"])):
        raise ValueError("job.reference_path must be finite")
    json.dumps(job, allow_nan=False)
    return dict(job)


def _atomic_write_text(path: Path | str, text: str) -> None:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_write_json(path: Path | str, obj: Any) -> None:
    _atomic_write_text(path, json.dumps(obj, sort_keys=True, indent=1, allow_nan=False) + "\n")


def atomic_write_jsonl(path: Path | str, records: Sequence[Mapping[str, Any]]) -> None:
    lines = [json.dumps(r, sort_keys=True, allow_nan=False) for r in records]
    _atomic_write_text(path, "".join(line + "\n" for line in lines))


def load_job_spec(path: Path | str) -> dict[str, Any]:
    job = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_job_spec(job)


# --------------------------------------------------------------------------- stub backend


def _dedupe_path(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keep = [0]
    for i in range(1, len(x)):
        if math.hypot(x[i] - x[keep[-1]], y[i] - y[keep[-1]]) > 0.02:
            keep.append(i)
    xs, ys = x[keep], y[keep]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))])
    return xs, ys, s


PATH_STEP_M = 0.5
PATH_CURV_BASE_M = 1.5


def _resample_path(x: np.ndarray, y: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop sub-2 cm jitter, then resample the polyline at a fixed arc-length step so
    heading/curvature estimates are not dominated by standstill GPS-like jitter."""
    xd, yd, sd = _dedupe_path(x, y)
    if len(xd) < 2 or sd[-1] < step:
        return xd, yd, sd
    sq = np.arange(0.0, sd[-1], step)
    if sd[-1] - sq[-1] > 0.25 * step:
        sq = np.concatenate([sq, [sd[-1]]])
    else:
        sq[-1] = sd[-1]
    return np.interp(sq, sd, xd), np.interp(sq, sd, yd), sq


def _path_curvature(xs: np.ndarray, ys: np.ndarray, s_arr: np.ndarray, base_m: float) -> np.ndarray:
    """Curvature = d(heading)/ds with heading from a chord spanning +-base_m along the path."""
    n = len(xs)
    if n < 3:
        return np.zeros(n)
    head = np.empty(n)
    for i in range(n):
        s0 = max(s_arr[0], s_arr[i] - base_m)
        s1 = min(s_arr[-1], s_arr[i] + base_m)
        dx = float(np.interp(s1, s_arr, xs) - np.interp(s0, s_arr, xs))
        dy = float(np.interp(s1, s_arr, ys) - np.interp(s0, s_arr, ys))
        head[i] = math.atan2(dy, dx) if (dx != 0.0 or dy != 0.0) else (head[i - 1] if i else 0.0)
    head = np.unwrap(head)
    return np.gradient(head, s_arr)


class StubSimRewindBackend:
    """Deterministic offline stand-in for a BeamNG rewind + clean teacher rollout.

    Starts at the rewind checkpoint pose/speed and drives a pure-pursuit path tracker
    along the recorded reference path with curvature- and obstacle-bounded speed
    (kinematic bicycle, bounded yaw response), past t_event + PLAN_HORIZON_S.
    """

    name = "stub"

    def __init__(self, lookahead_m: float = 3.0, wheelbase_m: float = 2.6, yaw_gain: float = 6.0) -> None:
        self.lookahead_m = float(lookahead_m)
        self.wheelbase_m = float(wheelbase_m)
        self.yaw_gain = float(yaw_gain)

    def run(self, job: Mapping[str, Any], state_rows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
        job = validate_job_spec(job)
        rng = np.random.default_rng(int(job.get("seed", 0)))  # reserved: rollout itself is noise-free
        _ = rng.random()
        ref = job["reference_path"]
        xs, ys, s_arr = _resample_path(np.asarray(ref["x"], float), np.asarray(ref["y"], float), PATH_STEP_M)
        cp = job["checkpoint"]
        px, py = float(cp["pos"][0]), float(cp["pos"][1])
        psi = float(cp["yaw_rad"])
        v = max(0.0, float(cp["speed_mps"]))
        tch = job.get("teacher") or {}
        a_lat_max = float(tch.get("a_lat_max_mps2", 2.5))
        a_lon_min = float(tch.get("a_lon_min_mps2", -3.0))
        a_lon_max = float(tch.get("a_lon_max_mps2", 1.5))
        cruise = float(tch.get("cruise_speed_mps", max(v, 1.0)))
        margin = float(tch.get("obstacle_margin_m", 1.0))
        corridor = float(tch.get("obstacle_corridor_m", 3.0))
        dt = float(job.get("dt_s", 0.05))
        t = float(job["t_rewind"])
        t_end = float(job["rollout_end_t"])

        # curvature along path (central differences on heading)
        kappa = _path_curvature(xs, ys, s_arr, PATH_CURV_BASE_M)

        # obstacles projected onto path, time-aware: a traffic pose observed at time t_ob
        # only constrains the teacher while its own clock is within obstacle_time_window_s.
        obs_s: list[tuple[float, float, float]] = []
        t_win = float(tch.get("obstacle_time_window_s", 1.0))
        for ob in job.get("obstacles") or []:
            ox, oy = float(ob["x"]), float(ob["y"])
            d = np.hypot(xs - ox, ys - oy)
            j = int(np.argmin(d))
            if d[j] <= corridor:
                obs_s.append((float(s_arr[j]), float(ob.get("radius_m", 2.5)), float(ob.get("t", t))))

        def path_at(s: float) -> tuple[float, float]:
            return float(np.interp(s, s_arr, xs)), float(np.interp(s, s_arr, ys))

        prog = {"s": None}

        def proj_s(x: float, y: float) -> tuple[float, float]:
            """Nearest path point; when the path revisits a neighbourhood, prefer the
            candidate closest to the previous progress (forward-biased)."""
            cands: list[tuple[float, float]] = []
            for i in range(len(xs) - 1):
                ax, ay = xs[i], ys[i]
                dx, dy = xs[i + 1] - ax, ys[i + 1] - ay
                L2 = dx * dx + dy * dy
                u = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
                qx, qy = ax + u * dx, ay + u * dy
                cands.append((math.hypot(x - qx, y - qy), float(s_arr[i] + u * math.sqrt(L2))))
            if not cands:
                return 0.0, float("inf")
            dmin = min(c[0] for c in cands)
            near = [c for c in cands if c[0] <= dmin + 1.0]
            if prog["s"] is None:
                best = min(near, key=lambda c: c[0])
            else:
                best = min(near, key=lambda c: abs(c[1] - prog["s"]) + 0.5 * c[0])
            prog["s"] = best[1]
            return best[1], best[0]

        s_cur, _ = proj_s(px, py)
        out = {"t": [], "pos": [], "yaw": [], "speed": [], "yaw_rate": [], "a_lat": [], "a_lon": []}
        r_prev = 0.0
        max_steps = int((t_end - t) / dt) + 4
        for _step in range(max_steps):
            s_cur, _lat = proj_s(px, py)
            out["t"].append(float(t))
            out["pos"].append([float(px), float(py)])
            out["yaw"].append(float(wrap_yaw(psi)))
            out["speed"].append(float(v))
            if t >= t_end - _EPS or s_cur >= s_arr[-1] - 0.05:
                out["yaw_rate"].append(float(r_prev))
                out["a_lat"].append(float(v * r_prev))
                out["a_lon"].append(0.0)
                break
            # speed target: curvature bound ahead (preview) and cruise
            v_tar = cruise
            look = s_cur
            while look <= min(s_arr[-1], s_cur + max(5.0, v * 2.0)):
                k_ = abs(float(np.interp(look, s_arr, kappa)))
                if k_ > 1e-4:
                    v_tar = min(v_tar, math.sqrt(a_lat_max / k_))
                look += 0.5
            for so, rad, t_ob in obs_s:
                if abs(t - t_ob) > t_win:
                    continue
                gap = so - s_cur - rad - 2.3 - margin - float(job.get("_stop_gap_extra", 0.0))
                v_stop = math.sqrt(max(0.0, 2.0 * abs(a_lon_min) * 0.8 * max(0.0, gap)))
                v_tar = min(v_tar, v_stop)
            a_cmd = max(a_lon_min, min(a_lon_max, (v_tar - v) / max(dt, 1e-3)))
            # steering: pure pursuit
            ld = max(self.lookahead_m, 0.6 * v)
            tx, ty = path_at(min(s_arr[-1], s_cur + ld))
            alpha = float(wrap_yaw(math.atan2(ty - py, tx - px) - psi))
            dist = max(1e-3, math.hypot(tx - px, ty - py))
            delta = math.atan2(2.0 * self.wheelbase_m * math.sin(alpha), dist)
            r_kin = v * math.tan(delta) / self.wheelbase_m
            r = r_prev + (r_kin - r_prev) * min(1.0, self.yaw_gain * dt)
            # integrate
            v_new = max(0.0, v + a_cmd * dt)
            v_mid = 0.5 * (v + v_new)
            psi_new = psi + r * dt
            px += v_mid * dt * math.cos(0.5 * (psi + psi_new))
            py += v_mid * dt * math.sin(0.5 * (psi + psi_new))
            out["yaw_rate"].append(float(r))
            out["a_lat"].append(float(v * r))
            out["a_lon"].append(float((v_new - v) / dt))
            psi, v, r_prev = psi_new, v_new, r
            t += dt
        out["backend"] = self.name
        out["seed"] = int(job.get("seed", 0))
        return out


# --------------------------------------------------------------------------- live transport hook


class BeamNGPyRewindTransport:
    """Hook for live BeamNGpy rewind + teacher rollout on Desktop-IQU45.

    Default OFF. Builds a JSON command payload and, only when enabled and an
    injectable client callable is supplied, hands the payload to that client.
    Never imports beamngpy, never opens a connection, never stops/kills a session.
    """

    def __init__(self, enabled: bool = False, client: Callable[[dict[str, Any]], Any] | None = None) -> None:
        self.enabled = bool(enabled)
        self.client = client

    def build_payload(self, job: Mapping[str, Any]) -> dict[str, Any]:
        job = validate_job_spec(job)
        cp = job["checkpoint"]
        yaw = float(cp["yaw_rad"])
        return {
            "kind": "beamngpy_rewind_teacher_rollout",
            "event_id": job.get("event_id", ""),
            "clip_id": job.get("clip_id", ""),
            "commands": [
                {"op": "pause_physics"},
                {
                    "op": "rewind_to_checkpoint",
                    "sim_t": float(job["t_rewind"]),
                    "pos": [float(cp["pos"][0]), float(cp["pos"][1])],
                    "dir": [math.cos(yaw), math.sin(yaw)],
                    "yaw_rad": yaw,
                    "speed_mps": float(cp["speed_mps"]),
                    "reset_damage": False,
                },
                {
                    "op": "teacher_rollout",
                    "controller": (job.get("teacher") or {}).get("controller", "curvature_speed_bounded_path_tracker"),
                    "from_t": float(job["t_rewind"]),
                    "until_t": float(job["rollout_end_t"]),
                    "limits": dict(job.get("teacher") or {}),
                    "seed": int(job.get("seed", 0)),
                },
                {"op": "collect_trace", "fields": ["sim_t", "pos", "dir", "speed_mps", "yaw_rate"]},
                {"op": "resume_physics"},
            ],
        }

    def execute(self, job: Mapping[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {"status": "disabled", "payload": None}
        payload = self.build_payload(job)
        if self.client is None:
            return {"status": "payload_ready", "payload": payload}
        resp = self.client(payload)
        return {"status": "submitted", "payload": payload, "response": resp}


# --------------------------------------------------------------------------- validation


@dataclass
class RolloutValidation:
    ok: bool
    violations: list[str]
    metrics: dict[str, float]


def _trace_arrays(trace: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None] | None:
    try:
        t = np.asarray(trace["t"], dtype=np.float64).reshape(-1)
        pos = np.asarray(trace["pos"], dtype=np.float64)
        yaw = np.asarray(trace["yaw"], dtype=np.float64).reshape(-1)
        speed = np.asarray(trace["speed"], dtype=np.float64).reshape(-1)
    except (KeyError, TypeError, ValueError):
        return None
    if pos.ndim != 2 or pos.shape[1] < 2:
        return None
    n = len(t)
    if n < 2 or pos.shape[0] != n or len(yaw) != n or len(speed) != n:
        return None
    yr = None
    if trace.get("yaw_rate") is not None:
        try:
            yr = np.asarray(trace["yaw_rate"], dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            return None
        if len(yr) != n:
            return None
    return t, pos[:, :2], yaw, speed, yr


def _cross_track(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    out = np.full(len(points), np.inf)
    for i, (x, y) in enumerate(points):
        best = float("inf")
        for j in range(len(path) - 1):
            ax, ay = path[j]
            dx, dy = path[j + 1] - path[j]
            L2 = dx * dx + dy * dy
            u = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
            best = min(best, math.hypot(x - (ax + u * dx), y - (ay + u * dy)))
        out[i] = best
    return out


def path_metrics(trace: Mapping[str, Any], job: Mapping[str, Any], state_rows: Sequence[Mapping[str, Any]] | None = None,
                 arrays: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Kinematic + geometric metrics of a rollout trace (used for before/after comparison)."""
    ta = _trace_arrays(trace)
    if ta is None:
        return {}
    t, pos, yaw, speed, yr = ta
    finite = np.isfinite(t) & np.isfinite(pos).all(axis=1) & np.isfinite(yaw) & np.isfinite(speed)
    dt = np.diff(t)
    ok_dt = np.isfinite(dt) & (dt > 0)
    # non-finite samples are masked to 0 before kinematic arithmetic (no RuntimeWarning);
    # they are still reported through all_finite=0 so validation rejects the trace.
    yaw_c = np.where(np.isfinite(yaw), yaw, 0.0)
    speed_c = np.where(np.isfinite(speed), speed, 0.0)
    dyaw = wrap_yaw(np.diff(np.unwrap(yaw_c)))
    yr_kin = np.where(ok_dt, dyaw / np.where(ok_dt, dt, 1.0), 0.0)
    cands = [np.abs(yr_kin)]
    if yr is not None and np.all(np.isfinite(yr)):
        cands.append(np.abs(yr))
    max_yr = float(max(float(c.max()) if c.size else 0.0 for c in cands))
    v_mid = 0.5 * (speed_c[1:] + speed_c[:-1])
    a_lat = np.abs(v_mid * yr_kin)
    a_lon = np.where(ok_dt, np.diff(speed_c) / np.where(ok_dt, dt, 1.0), 0.0)
    ref = job["reference_path"]
    path = np.stack([np.asarray(ref["x"], float), np.asarray(ref["y"], float)], axis=1)
    lat = _cross_track(pos, path) if np.all(np.isfinite(pos)) else np.array([float("inf")])
    # heading vs direction of travel
    dev = 0.0
    diverged = 0.0
    for i in range(len(t) - 1):
        dx, dy = pos[i + 1] - pos[i]
        if math.hypot(dx, dy) > 0.05 and np.isfinite(yaw[i]):
            d = abs(float(wrap_yaw(math.atan2(dy, dx) - yaw[i])))
            dev = max(dev, d)
    if dev > math.pi / 2:
        diverged = 1.0
    # clearance to obstacles
    obs = list(job.get("obstacles") or [])
    if state_rows is not None:
        ra = parse_state_rows(state_rows)
        seen = {(round(o["t"], 6), round(o["x"], 6), round(o["y"], 6)) for o in obs}
        for (t_, x_, y_, r_) in ra["obstacles"]:
            key = (round(t_, 6), round(x_, 6), round(y_, 6))
            if key not in seen:
                obs.append({"t": float(t_), "x": float(x_), "y": float(y_), "radius_m": float(r_)})
                seen.add(key)
    min_clear = float("inf")
    for ob in obs:
        ot = float(ob["t"])
        j = int(np.argmin(np.abs(t - ot))) if len(t) else 0
        if abs(float(t[j]) - ot) > 0.5:
            continue
        d = math.hypot(pos[j, 0] - float(ob["x"]), pos[j, 1] - float(ob["y"])) - float(ob.get("radius_m", 2.5)) - 1.0
        min_clear = min(min_clear, d)
    return {
        "max_abs_yaw_rate_rps": max_yr,
        "max_abs_a_lat_mps2": float(a_lat.max()) if a_lat.size else 0.0,
        "max_abs_a_lon_mps2": float(np.abs(a_lon).max()) if a_lon.size else 0.0,
        "min_a_lon_mps2": float(a_lon.min()) if a_lon.size else 0.0,
        "max_abs_lat_err_m": float(lat.max()),
        "max_heading_dev_rad": float(dev),
        "yaw_diverged": diverged,
        "min_clearance_m": float(min_clear),
        "obstacles_checked": float(len(obs)),
        "min_speed_mps": float(np.nanmin(speed)),
        "max_speed_mps": float(np.nanmax(speed)),
        "t_start": float(t[0]),
        "t_end": float(t[-1]),
        "all_finite": float(bool(finite.all()) and (yr is None or bool(np.all(np.isfinite(yr))))),
    }


def validate_teacher_rollout(
    trace: Mapping[str, Any],
    job: Mapping[str, Any],
    state_rows: Sequence[Mapping[str, Any]] | None,
    config: SimRewindConfig | None = None,
    *,
    arrays: Mapping[str, Any] | None = None,
) -> RolloutValidation:
    cfg = config or SimRewindConfig()
    v: list[str] = []
    ta = _trace_arrays(trace) if isinstance(trace, Mapping) else None
    if ta is None:
        return RolloutValidation(False, ["invalid_trace"], {})
    t, pos, yaw, speed, yr = ta
    m = path_metrics(trace, job, state_rows, arrays)
    if not m.get("all_finite", 0.0):
        return RolloutValidation(False, ["non_finite_trace"], m)
    dt = np.diff(t)
    if np.any(dt <= 0.0):
        v.append("non_monotonic_time")
    elif np.any(dt > cfg.max_trace_gap_s + 1e-9):
        v.append("trace_gap_too_large")
    if abs(float(t[0]) - float(job["t_rewind"])) > 1e-6:
        v.append("rollout_not_from_checkpoint")
    # shared ego-frame alignment: the rollout must start at the checkpoint pose/heading
    cpj = job.get("checkpoint") if isinstance(job.get("checkpoint"), Mapping) else {}
    cp_pos = cpj.get("pos")
    cp_yaw = _finite(cpj.get("yaw_rad"))
    if (
        not isinstance(cp_pos, (list, tuple, np.ndarray))
        or len(cp_pos) < 2
        or _finite(cp_pos[0]) is None
        or _finite(cp_pos[1]) is None
        or math.hypot(float(pos[0, 0]) - float(cp_pos[0]), float(pos[0, 1]) - float(cp_pos[1])) > CHECKPOINT_POS_TOL_M
    ):
        v.append("rollout_start_pose_mismatch")
    if cp_yaw is None or abs(float(wrap_yaw(float(yaw[0]) - cp_yaw))) > CHECKPOINT_YAW_TOL_RAD:
        v.append("rollout_start_yaw_mismatch")
    need_end = max(float(job["t_event"]) + PLAN_HORIZON_S, float(job["t_rewind"]) + PLAN_HORIZON_S)
    if float(t[-1]) < need_end - 1e-6:
        v.append("rollout_too_short")
    if m["min_speed_mps"] < -1e-6 or m["max_speed_mps"] > cfg.max_speed_mps:
        v.append("speed_out_of_bounds")
    if math.isfinite(m["min_clearance_m"]) and m["min_clearance_m"] < cfg.min_safe_clearance_m:
        v.append("collision_not_cleared")
    if m["max_abs_lat_err_m"] > cfg.max_offroad_lat_m:
        v.append("off_road_not_cleared")
    if m["max_abs_yaw_rate_rps"] > cfg.max_yaw_rate_rps:
        v.append("spin_out_not_cleared")
    if m["max_heading_dev_rad"] > cfg.max_heading_dev_rad:
        v.append("yaw_divergence")
    if m["max_abs_a_lat_mps2"] > cfg.max_a_lat_mps2:
        v.append("comfort_a_lat_exceeded")
    if m["max_abs_a_lon_mps2"] > cfg.max_a_lon_mps2:
        v.append("comfort_a_lon_exceeded")
    return RolloutValidation(not v, v, m)


# --------------------------------------------------------------------------- hindsight records


def _plan_target(
    sim_t: np.ndarray, pos: np.ndarray, yaw: np.ndarray, speed: np.ndarray, max_gap_s: float = DEFAULT_MAX_GAP_S
) -> dict[str, Any]:
    plan, mask = extract_plan_labels_from_arrays(
        sim_t=sim_t, pos=pos, yaw=yaw, speed=speed, t_idxs=PLAN_T_IDXS, max_gap_s=max_gap_s
    )
    p0, m0 = plan[0].astype(np.float32), mask[0].astype(np.float32)
    act = extract_lookahead_action(
        p0, m0,
        steer_lookahead_s=DEFAULT_STEER_LOOKAHEAD_S,
        accel_lookahead_s=DEFAULT_ACCEL_LOOKAHEAD_S,
        t_idxs=PLAN_T_IDXS,
        min_speed_mps=DEFAULT_MIN_SPEED_MPS,
    )
    return {
        "plan_traj": p0.tolist(),
        "plan_mask": m0.tolist(),
        "plan_action": [float(np.float32(act["a_lat"])), float(np.float32(act["a_lon"]))],
        "plan_action_valid": [float(act["valid_lat"]), float(act["valid_lon"])],
        "plan_curvature": float(np.float32(act["curvature"])),
    }


def build_hindsight_record(
    rec: Mapping[str, Any],
    cp: RewindCheckpoint,
    job: Mapping[str, Any],
    trace: Mapping[str, Any],
    val: RolloutValidation,
    a: Mapping[str, Any],
    backend_name: str,
    config: SimRewindConfig | None = None,
) -> dict[str, Any]:
    cfg = config or SimRewindConfig()
    gap = float(cfg.max_gap_s)
    k = cp.frame_index
    rejected = _plan_target(a["sim_t"][k:], a["pos"][k:], a["yaw"][k:], a["speed"][k:], gap)
    tt = np.asarray(trace["t"], float)
    tp = np.asarray(trace["pos"], float)[:, :2]
    ty = np.asarray(trace["yaw"], float)
    ts = np.asarray(trace["speed"], float)
    chosen = _plan_target(tt, tp, ty, ts, gap)
    # recorded drive over the same window as the teacher rollout, for before/after metrics
    valid = _valid_mask(a)
    n = len(a["sim_t"])
    ridx = [k]
    e = k
    while True:
        nx = _next_valid(valid, e)
        if nx >= n or not _linked(a, valid, nx, gap) or a["sim_t"][nx] > tt[-1] + _EPS:
            break
        ridx.append(nx)
        e = nx
    rsel = np.asarray(ridx, dtype=int)
    rec_trace = {
        "t": a["sim_t"][rsel].tolist(),
        "pos": a["pos"][rsel].tolist(),
        "yaw": a["yaw"][rsel].tolist(),
        "speed": a["speed"][rsel].tolist(),
        "yaw_rate": [float(x) for x in a["yaw_rate"][rsel]],
    }
    if not all(math.isfinite(x) for x in rec_trace["yaw_rate"]):
        rec_trace.pop("yaw_rate")
    rm = path_metrics(rec_trace, job, arrays=a)
    ch = np.asarray(chosen["plan_traj"], float)
    rj = np.asarray(rejected["plan_traj"], float)
    both = (np.asarray(chosen["plan_mask"]) >= 0.5) & (np.asarray(rejected["plan_mask"]) >= 0.5)
    d = np.hypot(ch[both, 0] - rj[both, 0], ch[both, 1] - rj[both, 1]) if both.any() else np.zeros(1)
    metrics = {
        "ade_m": _finite(d.mean()),
        "fde_m": _finite(d[-1]),
        "delta_a_lat": _finite(chosen["plan_action"][0] - rejected["plan_action"][0]),
        "delta_a_lon": _finite(chosen["plan_action"][1] - rejected["plan_action"][1]),
        "recorded_max_abs_yaw_rate_rps": _finite(rm.get("max_abs_yaw_rate_rps")),
        "teacher_max_abs_yaw_rate_rps": _finite(val.metrics.get("max_abs_yaw_rate_rps")),
        "recorded_max_abs_lat_err_m": _finite(rm.get("max_abs_lat_err_m")),
        "teacher_max_abs_lat_err_m": _finite(val.metrics.get("max_abs_lat_err_m")),
        "recorded_max_abs_a_lat_mps2": _finite(rm.get("max_abs_a_lat_mps2")),
        "teacher_max_abs_a_lat_mps2": _finite(val.metrics.get("max_abs_a_lat_mps2")),
        "recorded_max_abs_a_lon_mps2": _finite(rm.get("max_abs_a_lon_mps2")),
        "teacher_max_abs_a_lon_mps2": _finite(val.metrics.get("max_abs_a_lon_mps2")),
        "recorded_max_heading_dev_rad": _finite(rm.get("max_heading_dev_rad")),
        "teacher_max_heading_dev_rad": _finite(val.metrics.get("max_heading_dev_rad")),
        "teacher_min_clearance_m": _finite(val.metrics.get("min_clearance_m")),
    }
    return {
        "schema": "gvd_sim_rewind_hindsight_v1",
        "event_id": str(rec.get("event_id") or rec.get("id") or ""),
        "clip_id": str(rec.get("clip_id") or rec.get("clip") or ""),
        "severity": str(rec.get("severity") or "bad"),
        "reason": str(rec.get("reason") or ""),
        "sim_rewind_reasons": [str(x) for x in (rec.get("sim_rewind_reasons") or [])],
        "t_event": float(cp.t_event),
        "event_index": int(cp.event_index),
        "t_rewind": float(cp.t_rewind),
        "rewind_index": int(k),
        "anchor": "t_rewind",
        "anchor_t": float(cp.t_rewind),
        "ego_frame": "rewind_checkpoint_body_frame (x right, y forward, yaw CCW+)",
        "pre_rewind_context_s": float(cp.pre_rewind_context_s),
        "plan_steps": int(PLAN_STEPS),
        "plan_horizon_s": float(PLAN_HORIZON_S),
        "chosen": chosen,
        "rejected": rejected,
        "needs_sim_rewind": False,
        "resolved_sim_rewind": True,
        "feasibility_ok": True,
        "relabel_source": "sim_rewind_teacher",
        "backend": backend_name,
        "validation": {"ok": bool(val.ok), "violations": list(val.violations)},
        "metrics": metrics,
    }


# --------------------------------------------------------------------------- orchestration


@dataclass
class SimRewindResult:
    status: str  # disabled | skipped | rejected | ok
    reason_codes: list[str] = field(default_factory=list)
    event_id: str = ""
    checkpoint: dict[str, Any] | None = None
    job_spec: dict[str, Any] | None = None
    trace: dict[str, Any] | None = None
    validation: dict[str, Any] | None = None
    record: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason_codes": list(self.reason_codes),
            "event_id": self.event_id,
            "checkpoint": self.checkpoint,
            "validation": self.validation,
            "metrics": (self.record or {}).get("metrics"),
        }


def orchestrate_sim_rewind(
    record: Any,
    state_rows: Sequence[Mapping[str, Any]],
    *,
    config: SimRewindConfig | None = None,
    backend: Any = None,
) -> SimRewindResult:
    cfg = config or SimRewindConfig()
    if not cfg.enabled:
        return SimRewindResult(status="disabled", reason_codes=["disabled"])
    rec = _normalize_record(record)
    if rec is None:
        return SimRewindResult(status="rejected", reason_codes=["invalid_record"])
    eid = str(rec.get("event_id") or rec.get("id") or "")
    if rec.get("needs_sim_rewind") is not True:
        return SimRewindResult(status="skipped", reason_codes=["not_needs_sim_rewind"], event_id=eid)
    a = parse_state_rows(state_rows)
    cp = compute_rewind_checkpoint(rec, state_rows, cfg, arrays=a)
    if not cp.ok:
        return SimRewindResult(status="rejected", reason_codes=list(cp.reason_codes), event_id=eid, checkpoint=cp.to_dict())
    job = build_job_spec(rec, cp, state_rows, cfg, arrays=a)
    be = backend if backend is not None else StubSimRewindBackend()
    try:
        trace = be.run(job, state_rows)
    except Exception as exc:  # backend failure is a clean rejection, never a partial record
        return SimRewindResult(status="rejected", reason_codes=["backend_error", type(exc).__name__], event_id=eid,
                               checkpoint=cp.to_dict(), job_spec=job)
    val = validate_teacher_rollout(trace, job, state_rows, cfg, arrays=a)
    vdict = {"ok": bool(val.ok), "violations": list(val.violations), "metrics": dict(val.metrics)}
    if not val.ok:
        return SimRewindResult(status="rejected", reason_codes=list(val.violations), event_id=eid,
                               checkpoint=cp.to_dict(), job_spec=job, trace=trace, validation=vdict)
    out = build_hindsight_record(rec, cp, job, trace, val, a, str(getattr(be, "name", type(be).__name__)), cfg)
    for side in ("chosen", "rejected"):
        if not np.all(np.isfinite(np.asarray(out[side]["plan_traj"], float))):
            return SimRewindResult(status="rejected", reason_codes=["non_finite_plan"], event_id=eid,
                                   checkpoint=cp.to_dict(), job_spec=job, validation=vdict)
    if float(np.sum(np.asarray(out["chosen"]["plan_mask"]))) < PLAN_STEPS - 0.5:
        return SimRewindResult(status="rejected", reason_codes=["chosen_plan_incomplete"], event_id=eid,
                               checkpoint=cp.to_dict(), job_spec=job, validation=vdict)
    return SimRewindResult(status="ok", event_id=eid, checkpoint=cp.to_dict(), job_spec=job, trace=trace,
                           validation=vdict, record=out)


def orchestrate_clip(
    state_rows: Sequence[Mapping[str, Any]],
    records: Sequence[Any],
    *,
    config: SimRewindConfig | None = None,
    backend: Any = None,
    out_path: Path | str | None = None,
) -> list[SimRewindResult]:
    cfg = config or SimRewindConfig()
    results = [orchestrate_sim_rewind(r, state_rows, config=cfg, backend=backend) for r in records]
    if out_path is not None and cfg.enabled:
        atomic_write_jsonl(out_path, [r.record for r in results if r.status == "ok" and r.record is not None])
    return results


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Closed-loop RL Phase 3c sim-rewind teacher rollout orchestrator (opt-in).")
    p.add_argument("--enable", action="store_true", help="opt in (default OFF: no-op)")
    p.add_argument("--clip-dir", type=Path, required=True)
    p.add_argument("--records-jsonl", type=Path, required=True, help="#388 relabeled records JSONL")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rewind-lead-s", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--job-dir", type=Path, default=None, help="optional dir to export job specs")
    args = p.parse_args(argv)
    if not args.enable:
        print("[sim-rewind] disabled (pass --enable to run); nothing written")
        return 0
    rows = [json.loads(l) for l in (args.clip_dir / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [json.loads(l) for l in args.records_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    cfg = SimRewindConfig(enabled=True, rewind_lead_s=args.rewind_lead_s, seed=args.seed)
    res = orchestrate_clip(rows, recs, config=cfg, out_path=args.out)
    if args.job_dir is not None:
        for i, r in enumerate(res):
            if r.job_spec is not None:
                atomic_write_json(args.job_dir / f"job_{i:04d}.json", r.job_spec)
    counts = {s: sum(1 for r in res if r.status == s) for s in ("ok", "rejected", "skipped", "disabled")}
    print(f"[sim-rewind] processed={len(res)} {counts} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
