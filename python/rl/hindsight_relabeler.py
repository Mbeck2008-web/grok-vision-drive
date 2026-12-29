"""Offline counterfactual / hindsight trajectory relabeler for Closed-loop RL Phase 2.

Given a flagged bad/non_ideal segment and recorded state.jsonl (+ optional gt.jsonl),
produces preference pairs (chosen = hindsight ideal, rejected = actual recorded action)
matching the #381 python/train/plan_labels.py contract (33-point quadratic 10 s ego-frame
horizon (x, y, yaw, speed) + lookahead (a_lat, a_lon, curvature)), and marks hard-failure
segments that require BeamNG sim-rewind teacher rollouts.

Torch-free, standalone, opt-in (zero side effects on existing training or live paths).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from python.train.plan_labels import (
    DEFAULT_ACCEL_LOOKAHEAD_S,
    DEFAULT_MAX_GAP_S,
    DEFAULT_MIN_SPEED_MPS,
    DEFAULT_STEER_LOOKAHEAD_S,
    PLAN_FEAT,
    PLAN_HORIZON_S,
    PLAN_STEPS,
    PLAN_T_IDXS,
    extract_lookahead_action,
    extract_plan_labels_from_arrays,
    lat_accel_to_curvature,
    wrap_yaw,
)


def _finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _xy(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        x, y = _finite_float(value.get("x")), _finite_float(value.get("y"))
        return None if x is None or y is None else (x, y)
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) >= 2:
        x, y = _finite_float(value[0]), _finite_float(value[1])
        return None if x is None or y is None else (x, y)
    return None


VALID_SEVERITIES: tuple[str, ...] = ("non_ideal", "bad", "critical")


@dataclass(frozen=True)
class FlaggedSegment:
    """Schema-flexible description of a flagged driving segment (non_ideal/bad/critical)."""

    event_id: str
    severity: str
    reason: str
    t_event: float | None = None
    frame_index: int | None = None
    clip_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("event_id must be non-empty")
        if self.severity not in VALID_SEVERITIES:
            raise ValueError(f"severity must be one of {VALID_SEVERITIES}, got {self.severity!r}")
        if self.t_event is None and self.frame_index is None:
            raise ValueError("either t_event or frame_index must be provided")
        if self.t_event is not None and not math.isfinite(float(self.t_event)):
            raise ValueError(f"t_event must be finite, got {self.t_event!r}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FlaggedSegment":
        event_id = str(data.get("event_id") or data.get("id") or "")
        severity = str(data.get("severity") or "non_ideal")
        reason = str(data.get("reason") or data.get("type") or "unknown")
        t_ev = _finite_float(data.get("t_event"))
        if t_ev is None:
            t_ev = _finite_float(data.get("sim_t"))
        if t_ev is None:
            t_ev = _finite_float(data.get("t"))
        fi_raw = data.get("frame_index")
        if fi_raw is None:
            fi_raw = data.get("frame")
        if fi_raw is None:
            fi_raw = data.get("i")
        fi = int(fi_raw) if fi_raw is not None and not isinstance(fi_raw, bool) else None
        clip_id = str(data.get("clip_id") or data.get("clip") or "")
        meta = dict(data.get("metadata") or {})
        return cls(
            event_id=event_id,
            severity=severity,
            reason=reason,
            t_event=t_ev,
            frame_index=fi,
            clip_id=clip_id,
            metadata=meta,
        )


@dataclass(frozen=True)
class RelabelConfig:
    """Configuration & physical feasibility bounds for offline hindsight relabeling."""

    min_context_s: float = 15.0
    min_future_s: float = 2.0
    horizon_s: float = PLAN_HORIZON_S
    t_idxs: tuple[float, ...] = PLAN_T_IDXS
    max_gap_s: float = DEFAULT_MAX_GAP_S
    steer_lookahead_s: float = DEFAULT_STEER_LOOKAHEAD_S
    accel_lookahead_s: float = DEFAULT_ACCEL_LOOKAHEAD_S
    min_speed_mps: float = DEFAULT_MIN_SPEED_MPS
    a_lat_max_mps2: float = 3.5
    a_lat_hard_limit_mps2: float = 6.0
    a_lon_min_mps2: float = -4.5
    a_lon_max_mps2: float = 2.5
    a_lon_hard_min_mps2: float = -8.0
    max_recoverable_lat_m: float = 2.5
    max_recoverable_heading_rad: float = 0.65
    max_recoverable_yaw_rate_rps: float = 1.2
    damage_delta_threshold: float = 0.05
    min_ttc_s: float = 2.5
    hard_ttc_s: float = 0.8
    recovery_time_s: float = 3.5
    target_speed_cap_mps: float | None = None
    lookback_s: float = 2.0
    post_event_s: float = 0.5
    burn_in_s: float = 3.0
    credit_peak_offset_s: float = 1.0
    credit_sigma_s: float = 0.6

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_context_s) or self.min_context_s < 0.0:
            raise ValueError(f"min_context_s must be finite >= 0, got {self.min_context_s}")
        if not math.isfinite(self.min_future_s) or self.min_future_s <= 0.0:
            raise ValueError(f"min_future_s must be finite > 0, got {self.min_future_s}")
        if not math.isfinite(self.a_lat_max_mps2) or self.a_lat_max_mps2 <= 0.0:
            raise ValueError(f"a_lat_max_mps2 must be finite > 0, got {self.a_lat_max_mps2}")
        if not math.isfinite(self.a_lat_hard_limit_mps2) or self.a_lat_hard_limit_mps2 < self.a_lat_max_mps2:
            raise ValueError("a_lat_hard_limit_mps2 must be >= a_lat_max_mps2")
        if not math.isfinite(self.a_lon_min_mps2) or self.a_lon_min_mps2 >= 0.0:
            raise ValueError("a_lon_min_mps2 must be finite < 0")
        if not math.isfinite(self.a_lon_max_mps2) or self.a_lon_max_mps2 <= 0.0:
            raise ValueError("a_lon_max_mps2 must be finite > 0")
        if not math.isfinite(self.recovery_time_s) or self.recovery_time_s <= 0.0:
            raise ValueError("recovery_time_s must be finite > 0")
        if not math.isfinite(self.a_lon_hard_min_mps2) or self.a_lon_hard_min_mps2 > self.a_lon_min_mps2:
            raise ValueError(
                f"a_lon_hard_min_mps2 must be finite and <= a_lon_min_mps2 ({self.a_lon_min_mps2}), "
                f"got {self.a_lon_hard_min_mps2}"
            )
        for _name in ("max_gap_s", "horizon_s", "min_ttc_s", "hard_ttc_s", "credit_sigma_s"):
            _val = float(getattr(self, _name))
            if not math.isfinite(_val) or _val <= 0.0:
                raise ValueError(f"{_name} must be finite > 0, got {_val}")
        for _name in ("lookback_s", "post_event_s", "burn_in_s", "credit_peak_offset_s"):
            _val = float(getattr(self, _name))
            if not math.isfinite(_val) or _val < 0.0:
                raise ValueError(f"{_name} must be finite >= 0, got {_val}")


@dataclass
class PlanTarget:
    """#381 plan_labels.py compatible trajectory + lookahead action bundle."""

    plan_traj: np.ndarray  # float32 (K, 4) -> (x, y, yaw, speed)
    plan_mask: np.ndarray  # float32 (K,)
    plan_action: np.ndarray  # float32 (2,) -> (a_lat, a_lon)
    plan_action_valid: np.ndarray  # float32 (2,) -> (valid_lat, valid_lon)
    plan_curvature: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_traj": np.asarray(self.plan_traj, dtype=np.float32).tolist(),
            "plan_mask": np.asarray(self.plan_mask, dtype=np.float32).tolist(),
            "plan_action": np.asarray(self.plan_action, dtype=np.float32).tolist(),
            "plan_action_valid": np.asarray(self.plan_action_valid, dtype=np.float32).tolist(),
            "plan_curvature": float(self.plan_curvature),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PlanTarget":
        return cls(
            plan_traj=np.asarray(data["plan_traj"], dtype=np.float32),
            plan_mask=np.asarray(data["plan_mask"], dtype=np.float32),
            plan_action=np.asarray(data["plan_action"], dtype=np.float32),
            plan_action_valid=np.asarray(data["plan_action_valid"], dtype=np.float32),
            plan_curvature=float(data["plan_curvature"]),
        )


@dataclass
class RelabeledSegment:
    """Output preference pair + metadata for a flagged segment."""

    event_id: str
    clip_id: str
    severity: str
    reason: str
    t_event: float
    frame_index: int
    context_s: float
    context_complete: bool
    context_frames: int
    future_s: float
    chosen: PlanTarget
    rejected: PlanTarget
    needs_sim_rewind: bool
    sim_rewind_reasons: list[str]
    feasibility_ok: bool
    relabel_source: str
    metrics: dict[str, float]
    causal_window_start_s: float | None = None
    causal_window_end_s: float | None = None
    burn_in_start_s: float | None = None
    burn_in_frame_indices: list[int] = field(default_factory=list)
    active_frame_indices: list[int] = field(default_factory=list)
    causal_credit_weights: list[float] = field(default_factory=list)
    clip_dir: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "clip_id": self.clip_id,
            "severity": self.severity,
            "reason": self.reason,
            "t_event": float(self.t_event),
            "frame_index": int(self.frame_index),
            "context_s": float(self.context_s),
            "context_complete": bool(self.context_complete),
            "context_frames": int(self.context_frames),
            "future_s": float(self.future_s),
            "chosen": self.chosen.to_dict(),
            "rejected": self.rejected.to_dict(),
            "needs_sim_rewind": bool(self.needs_sim_rewind),
            "sim_rewind_reasons": list(self.sim_rewind_reasons),
            "feasibility_ok": bool(self.feasibility_ok),
            "relabel_source": self.relabel_source,
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "causal_window_start_s": (
                None if self.causal_window_start_s is None else float(self.causal_window_start_s)
            ),
            "causal_window_end_s": (
                None if self.causal_window_end_s is None else float(self.causal_window_end_s)
            ),
            "burn_in_start_s": None if self.burn_in_start_s is None else float(self.burn_in_start_s),
            "burn_in_frame_indices": [int(i) for i in self.burn_in_frame_indices],
            "active_frame_indices": [int(i) for i in self.active_frame_indices],
            "causal_credit_weights": [float(w) for w in self.causal_credit_weights],
            **({"clip_dir": str(self.clip_dir)} if self.clip_dir is not None else {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RelabeledSegment":
        return cls(
            event_id=str(data["event_id"]),
            clip_id=str(data.get("clip_id", "")),
            severity=str(data["severity"]),
            reason=str(data["reason"]),
            t_event=float(data["t_event"]),
            frame_index=int(data["frame_index"]),
            context_s=float(data["context_s"]),
            context_complete=bool(data["context_complete"]),
            context_frames=int(data["context_frames"]),
            future_s=float(data["future_s"]),
            chosen=PlanTarget.from_dict(data["chosen"]),
            rejected=PlanTarget.from_dict(data["rejected"]),
            needs_sim_rewind=bool(data["needs_sim_rewind"]),
            sim_rewind_reasons=list(data.get("sim_rewind_reasons", [])),
            feasibility_ok=bool(data["feasibility_ok"]),
            relabel_source=str(data["relabel_source"]),
            metrics={k: float(v) for k, v in (data.get("metrics") or {}).items()},
            causal_window_start_s=_finite_float(data.get("causal_window_start_s")),
            causal_window_end_s=_finite_float(data.get("causal_window_end_s")),
            burn_in_start_s=_finite_float(data.get("burn_in_start_s")),
            burn_in_frame_indices=[int(i) for i in (data.get("burn_in_frame_indices") or [])],
            active_frame_indices=[int(i) for i in (data.get("active_frame_indices") or [])],
            causal_credit_weights=[float(w) for w in (data.get("causal_credit_weights") or [])],
            clip_dir=None if data.get("clip_dir") is None else str(data.get("clip_dir")),
        )


def _extract_arrays(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    sim_t = np.full((n,), np.nan, dtype=np.float64)
    pos = np.full((n, 2), np.nan, dtype=np.float64)
    yaw = np.full((n,), np.nan, dtype=np.float64)
    speed = np.full((n,), np.nan, dtype=np.float64)
    yaw_rate = np.full((n,), np.nan, dtype=np.float64)
    damage = np.full((n,), np.nan, dtype=np.float64)
    segments: list[Any] = [None] * n
    has_segment = False

    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            continue
        ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else row
        t_i = _finite_float(ego.get("sim_t"))
        if t_i is None:
            t_i = _finite_float(row.get("sim_t"))
        if t_i is None:
            t_i = _finite_float(row.get("t"))
        if t_i is not None:
            sim_t[i] = t_i

        p_i = _xy(ego.get("pos")) or _xy(ego.get("position"))
        if p_i is not None:
            pos[i, 0], pos[i, 1] = p_i

        d_i = _xy(ego.get("dir"))
        th_i: float | None = None
        if d_i is not None and math.hypot(d_i[0], d_i[1]) >= 1e-6:
            th_i = float(wrap_yaw(math.atan2(d_i[1], d_i[0])))
        if th_i is None:
            raw_y = _finite_float(ego.get("yaw"))
            if raw_y is None:
                raw_y = _finite_float(ego.get("heading_rad"))
            if raw_y is not None:
                th_i = float(wrap_yaw(raw_y))
        if th_i is not None:
            yaw[i] = th_i

        sp_i = _finite_float(ego.get("speed_mps"))
        if sp_i is None:
            sp_i = _finite_float(ego.get("speed"))
        if sp_i is None:
            vel = _xy(ego.get("vel"))
            if vel is not None:
                sp_i = math.hypot(vel[0], vel[1])
        if sp_i is not None:
            speed[i] = sp_i

        yr_i = _finite_float(ego.get("yaw_rate"))
        if yr_i is not None:
            yaw_rate[i] = yr_i

        dmg_i = _finite_float(ego.get("damage"))
        if dmg_i is not None:
            damage[i] = dmg_i

        seg_i = row.get("segment")
        segments[i] = seg_i
        if seg_i is not None:
            has_segment = True

    return {
        "sim_t": sim_t,
        "pos": pos,
        "yaw": yaw,
        "speed": speed,
        "yaw_rate": yaw_rate,
        "damage": damage,
        "segment": segments if has_segment else None,
    }


def _resolve_anchor_index(segment: FlaggedSegment, sim_t: np.ndarray, n: int) -> int:
    if segment.frame_index is not None:
        idx = int(segment.frame_index)
        if idx < 0 or idx >= n:
            raise ValueError(f"frame_index {idx} out of range [0, {n - 1}]")
        return idx
    assert segment.t_event is not None
    finite_mask = np.isfinite(sim_t)
    if not np.any(finite_mask):
        raise ValueError("No finite timestamps in state_rows to resolve t_event")
    diffs = np.where(finite_mask, np.abs(sim_t - float(segment.t_event)), np.inf)
    return int(np.argmin(diffs))


def _match_gt_row(
    anchor: int,
    state_row: Mapping[str, Any],
    gt_rows: Sequence[Mapping[str, Any]] | None,
) -> Mapping[str, Any] | None:
    if not gt_rows:
        return None
    row_i = state_row.get("i")
    if anchor < len(gt_rows) and isinstance(gt_rows[anchor], Mapping):
        if row_i is None or gt_rows[anchor].get("i") == row_i:
            return gt_rows[anchor]
    if row_i is not None:
        for g in gt_rows:
            if isinstance(g, Mapping) and g.get("i") == row_i:
                return g
    t_s = _finite_float(state_row.get("t"))
    if t_s is not None:
        best_g = None
        best_dt = 0.25
        for g in gt_rows:
            if not isinstance(g, Mapping):
                continue
            tg = _finite_float(g.get("t"))
            if tg is not None and abs(tg - t_s) < best_dt:
                best_dt = abs(tg - t_s)
                best_g = g
        return best_g
    return None


def _extract_lane_gt_poly(gt_row: Mapping[str, Any] | None) -> tuple[np.ndarray | None, float | None, bool]:
    """Return (poly_coeffs_low_to_high [c0, c1, c2], heading_err_rad, off_road)."""
    if not gt_row:
        return None, None, False
    tech = gt_row.get("tech") if isinstance(gt_row.get("tech"), Mapping) else gt_row
    off_road = bool(tech.get("off_road") is True)
    heading_err = _finite_float(tech.get("heading_err_rad"))
    lane_gt = tech.get("lane_gt")
    lane_valid = tech.get("lane_gt_valid")
    lookaheads = tech.get("gt_lookahead_m") or [5.0, 10.0, 20.0, 30.0]

    if isinstance(lane_gt, (list, tuple)) and isinstance(lane_valid, (list, tuple)):
        ys: list[float] = []
        xs: list[float] = []
        for k, la in enumerate(lookaheads):
            idx = 3 * k
            if idx >= len(lane_gt) or idx >= len(lane_valid):
                break
            valid_k = _finite_float(lane_valid[idx])
            if valid_k is not None and valid_k >= 0.5:
                cx = _finite_float(lane_gt[idx])
                la_f = _finite_float(la)
                if cx is not None and la_f is not None:
                    ys.append(la_f)
                    xs.append(cx)
        if len(ys) >= 1:
            y_arr = np.asarray(ys, dtype=np.float64)
            x_arr = np.asarray(xs, dtype=np.float64)
            if len(ys) >= 3:
                # Degree-2 ridge fit x(y) = c0 + c1*y + c2*y^2
                A = np.column_stack([np.ones_like(y_arr), y_arr, y_arr * y_arr])
                reg = np.diag([1e-6, 1e-4, 1e-2])
                coeffs = np.linalg.solve(A.T @ A + reg, A.T @ x_arr)
            elif len(ys) == 2:
                A = np.column_stack([np.ones_like(y_arr), y_arr])
                reg = np.diag([1e-6, 1e-4])
                c = np.linalg.solve(A.T @ A + reg, A.T @ x_arr)
                coeffs = np.array([c[0], c[1], 0.0], dtype=np.float64)
            else:
                coeffs = np.array([x_arr[0], 0.0, 0.0], dtype=np.float64)
            return coeffs, heading_err, off_road
    return None, heading_err, off_road


def _segment_bounds(anchor: int, segment_col: Sequence[Any] | None, n: int) -> tuple[int, int]:
    """Inclusive [lo, hi] index range of the contiguous segment run containing ``anchor``.

    Without a segment column the whole clip is one run. Keeps hard-failure windows
    (TTC / damage / yaw rate) from bleeding across ``segment`` boundaries.
    """
    if segment_col is None:
        return 0, n - 1
    seg_id = segment_col[anchor]
    lo = anchor
    while lo > 0 and segment_col[lo - 1] == seg_id:
        lo -= 1
    hi = anchor
    while hi + 1 < n and segment_col[hi + 1] == seg_id:
        hi += 1
    return lo, hi


def _estimate_min_ttc(
    state_rows: Sequence[Mapping[str, Any]],
    anchor: int,
    sim_t: np.ndarray,
    segment_col: Sequence[Any] | None = None,
) -> float:
    """Estimate minimum forward TTC [s] to same-corridor lead traffic in [t_ev - 0.5 s, t_ev + 2.0 s].

    The window is bounded by sim_t (not frame counts) so it is identical in physical
    seconds at any clip rate, and never crosses a segment boundary.
    """
    if not np.isfinite(sim_t[anchor]):
        return float("inf")
    t_ev = float(sim_t[anchor])
    min_ttc = float("inf")
    seg_lo, seg_hi = _segment_bounds(anchor, segment_col, len(state_rows))
    for idx in range(seg_lo, seg_hi + 1):
        if not np.isfinite(sim_t[idx]):
            continue  # rows without a timestamp cannot be placed in the time window
        if sim_t[idx] < t_ev - 0.5 or sim_t[idx] > t_ev + 2.0:
            continue
        row = state_rows[idx]
        ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else row
        epos = _xy(ego.get("pos"))
        edir = _xy(ego.get("dir"))
        esp = _finite_float(ego.get("speed_mps"))
        traffic = row.get("traffic")
        if epos is None or edir is None or esp is None or not isinstance(traffic, (list, tuple)):
            continue
        norm = math.hypot(edir[0], edir[1])
        if norm < 1e-6:
            continue
        fx, fy = edir[0] / norm, edir[1] / norm
        rx, ry = fy, -fx
        for veh in traffic:
            if not isinstance(veh, Mapping):
                continue
            vpos = _xy(veh.get("pos"))
            if vpos is None:
                continue
            dx = vpos[0] - epos[0]
            dy = vpos[1] - epos[1]
            fwd = dx * fx + dy * fy
            lat = dx * rx + dy * ry
            if fwd <= 0.1 or fwd > 80.0 or abs(lat) > 2.2:
                continue
            vvel = _xy(veh.get("vel"))
            lead_fwd_v = (vvel[0] * fx + vvel[1] * fy) if vvel is not None else 0.0
            closing = esp - lead_fwd_v
            if closing > 0.25:
                ttc = fwd / closing
                if ttc < min_ttc:
                    min_ttc = ttc
    return min_ttc


def _compute_context(
    anchor: int,
    sim_t: np.ndarray,
    pos: np.ndarray,
    yaw: np.ndarray,
    speed: np.ndarray,
    segment_col: Sequence[Any] | None,
    max_gap_s: float,
) -> tuple[float, int, int]:
    """Walk backwards from anchor over monotonic, valid frames; return (context_s, context_frames, start_idx)."""
    if not np.isfinite(sim_t[anchor]):
        return 0.0, 0, anchor
    t_ev = float(sim_t[anchor])
    start = anchor
    while start > 0:
        prev = start - 1
        if not (
            np.isfinite(sim_t[prev])
            and np.isfinite(pos[prev, 0])
            and np.isfinite(pos[prev, 1])
            and np.isfinite(yaw[prev])
            and np.isfinite(speed[prev])
        ):
            break
        dt = float(sim_t[start] - sim_t[prev])
        if dt <= 0.0 or dt > max_gap_s:
            break
        if segment_col is not None and segment_col[prev] != segment_col[start]:
            break
        start = prev
    context_s = max(0.0, t_ev - float(sim_t[start]))
    return context_s, (anchor - start + 1), start


def _compute_max_a_lat_and_min_a_lon(plan: np.ndarray, mask: np.ndarray, t_grid: np.ndarray) -> tuple[float, float]:
    max_alat = 0.0
    min_alon = 0.0
    k = plan.shape[0]
    for i in range(1, k):
        if mask[i] < 0.5 or mask[i - 1] < 0.5:
            continue
        dt = float(t_grid[i] - t_grid[i - 1])
        if dt <= 1e-9:
            continue
        dyaw = float(wrap_yaw(float(plan[i, 2]) - float(plan[i - 1, 2])))
        v_mid = 0.5 * (float(plan[i, 3]) + float(plan[i - 1, 3]))
        alat = abs(v_mid * (dyaw / dt))
        if alat > max_alat:
            max_alat = alat
        alon = (float(plan[i, 3]) - float(plan[i - 1, 3])) / dt
        if alon < min_alon:
            min_alon = alon
    return max_alat, min_alon


def _shape_speed_profile(
    t_grid: np.ndarray,
    v0: float,
    v_cap_profile: np.ndarray,
    a_lon_min: float,
    a_lon_max: float,
) -> np.ndarray:
    """Compute smooth rate-limited speed profile starting at v0 respecting [a_lon_min, a_lon_max].

    1. Backward pass on the caps first: lower each earlier cap so a downstream low-speed
       cap (e.g. a curve) can be reached with deceleration no harder than a_lon_min.
    2. Forward pass from v0: track the (backward-propagated) caps within the accel/decel limits.
    """
    k = len(t_grid)
    # Backward pass on v_cap_profile: v_lim[i] <= v_lim[i+1] + |a_lon_min| * dt
    v_lim = np.asarray([max(0.0, float(c)) for c in v_cap_profile], dtype=np.float64)
    for i in range(k - 2, -1, -1):
        dt = max(0.0, float(t_grid[i + 1] - t_grid[i]))
        v_max_back = v_lim[i + 1] - a_lon_min * dt  # a_lon_min < 0 -> + |a_lon_min| * dt
        if v_lim[i] > v_max_back:
            v_lim[i] = max(0.0, v_max_back)
    # Forward pass from v0 within [a_lon_min, a_lon_max]
    v = np.empty((k,), dtype=np.float64)
    v[0] = max(0.0, float(v0))
    for i in range(1, k):
        dt = float(t_grid[i] - t_grid[i - 1])
        v_hi = v[i - 1] + a_lon_max * dt
        v_lo = max(0.0, v[i - 1] + a_lon_min * dt)
        v[i] = max(v_lo, min(v_hi, float(v_lim[i])))
    return v


def _eval_center_poly(coeffs: np.ndarray, y: np.ndarray) -> np.ndarray:
    return coeffs[0] + coeffs[1] * y + coeffs[2] * (y * y)


def _build_chosen_trajectory(
    *,
    t_grid: np.ndarray,
    v0: float,
    rej_plan: np.ndarray,
    rej_mask: np.ndarray,
    lane_coeffs: np.ndarray | None,
    v_target: float,
    config: RelabelConfig,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Solve a physically feasible counterfactual 10 s ego-frame trajectory on t_grid."""
    k = len(t_grid)
    chosen_mask = np.where(rej_mask >= 0.5, 1.0, 0.0).astype(np.float32)
    if chosen_mask[0] < 0.5:
        chosen_mask[0] = 1.0

    if v0 < 0.05 and v_target < 0.05:
        traj = np.zeros((k, PLAN_FEAT), dtype=np.float32)
        return traj, chosen_mask, ("lane_gt" if lane_coeffs is not None else "pre_event_spline")

    # Determine reference lateral function x_ref(y) and source tag
    if lane_coeffs is not None:
        source = "lane_gt"
        # Smooth Hermite blend from ego (0,0) onto lane centerline x_center(y)
        x_fn = lambda y_arr, t_arr, t_rec: _hermite_blend(t_arr, t_rec) * _eval_center_poly(lane_coeffs, y_arr)
    else:
        source = "pre_event_spline"
        valid_idx = np.where(rej_mask >= 0.5)[0]
        if valid_idx.size >= 4:
            yv = rej_plan[valid_idx, 1].astype(np.float64)
            xv = rej_plan[valid_idx, 0].astype(np.float64)
            # Fit smooth degree-2/3 polynomial anchored at (0,0) with slope 0: x(y) = c2*y^2 + c3*y^3
            # Heavy regularization damps high-frequency steering oscillations while preserving steady curves.
            y_scale = max(float(np.max(np.abs(yv))), 10.0)
            yn = yv / y_scale
            A = np.column_stack([yn * yn, yn * yn * yn])
            reg = np.diag([0.08, 0.5])
            c = np.linalg.solve(A.T @ A + reg, A.T @ xv)
            c2, c3 = float(c[0]) / (y_scale ** 2), float(c[1]) / (y_scale ** 3)
            x_fn = lambda y_arr, t_arr, t_rec: c2 * (y_arr ** 2) + c3 * (y_arr ** 3)
        else:
            x_fn = lambda y_arr, t_arr, t_rec: np.zeros_like(y_arr)

    # Adaptive recovery time + curvature-bounded speed profile (2 iterations)
    t_rec = float(config.recovery_time_s)
    v_cap = np.full((k,), max(0.0, float(v_target)), dtype=np.float64)
    best_traj = np.zeros((k, PLAN_FEAT), dtype=np.float64)

    for _attempt in range(3):
        v_prof = _shape_speed_profile(t_grid, v0, v_cap, config.a_lon_min_mps2, config.a_lon_max_mps2)
        # Integrate forward distance y(t)
        y = np.zeros((k,), dtype=np.float64)
        for i in range(1, k):
            dt = float(t_grid[i] - t_grid[i - 1])
            y[i] = y[i - 1] + 0.5 * (v_prof[i - 1] + v_prof[i]) * dt
        x = x_fn(y, t_grid, t_rec)
        x[0] = 0.0
        y[0] = 0.0

        # Tangent heading in GVD ego frame: x right, y forward, yaw CCW positive -> yaw = atan2(-dx, dy)
        yaw = np.zeros((k,), dtype=np.float64)
        for i in range(1, k):
            if i < k - 1:
                dx = x[i + 1] - x[i - 1]
                dy = y[i + 1] - y[i - 1]
            else:
                dx = x[i] - x[i - 1]
                dy = y[i] - y[i - 1]
            if math.hypot(dx, dy) > 1e-6:
                yaw[i] = float(wrap_yaw(math.atan2(-dx, dy)))
            else:
                yaw[i] = yaw[i - 1]

        traj = np.zeros((k, PLAN_FEAT), dtype=np.float64)
        traj[:, 0] = x
        traj[:, 1] = y
        traj[:, 2] = yaw
        traj[:, 3] = v_prof
        best_traj = traj

        # Check lateral accel along path; if exceeding comfort limit, slow down & lengthen recovery
        max_alat, _ = _compute_max_a_lat_and_min_a_lon(traj, chosen_mask, t_grid)
        if max_alat <= config.a_lat_max_mps2:
            break
        t_rec = min(8.0, t_rec * 1.45)
        # Curvature-based speed cap
        new_cap = np.full((k,), max(0.0, float(v_target)), dtype=np.float64)
        for i in range(1, k):
            dt = float(t_grid[i] - t_grid[i - 1])
            ds = math.hypot(x[i] - x[i - 1], y[i] - y[i - 1])
            if ds > 1e-4 and dt > 1e-9:
                dyaw = abs(float(wrap_yaw(yaw[i] - yaw[i - 1])))
                kappa = dyaw / ds
                if kappa > 1e-4:
                    v_lim = math.sqrt(config.a_lat_max_mps2 / kappa)
                    new_cap[i] = min(new_cap[i], v_lim)
        v_cap = new_cap

    # Zero out masked entries (matches plan_labels.py contract: zero NaNs)
    out_traj = np.where(chosen_mask[:, None] >= 0.5, best_traj, 0.0).astype(np.float32)
    return out_traj, chosen_mask, source


def compute_causal_credit_weights(
    sim_t: np.ndarray | Sequence[float],
    t_event: float,
    *,
    lookback_s: float = 2.0,
    post_event_s: float = 0.5,
    peak_offset_s: float = 1.0,
    sigma_s: float = 0.6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly causal pre-mistake window mask and normalized Gaussian credit weights.

    Active frames lie in [t_event - lookback_s, t_event + post_event_s].
    Frames strictly after t_event + post_event_s or with non-finite timestamps
    receive weight 0.0 (zero future leakage, zero NaN/Inf).
    """
    t_ev = float(t_event)
    if not math.isfinite(t_ev):
        raise ValueError(f"t_event must be finite, got {t_event!r}")
    if not math.isfinite(float(lookback_s)) or float(lookback_s) < 0.0:
        raise ValueError(f"lookback_s must be finite >= 0, got {lookback_s!r}")
    if not math.isfinite(float(post_event_s)) or float(post_event_s) < 0.0:
        raise ValueError(f"post_event_s must be finite >= 0, got {post_event_s!r}")
    if not math.isfinite(float(peak_offset_s)) or float(peak_offset_s) < 0.0:
        raise ValueError(f"peak_offset_s must be finite >= 0, got {peak_offset_s!r}")
    if not math.isfinite(float(sigma_s)) or float(sigma_s) <= 0.0:
        raise ValueError(f"sigma_s must be finite > 0, got {sigma_s!r}")

    t_arr = np.asarray(sim_t, dtype=np.float64)
    finite = np.isfinite(t_arr)
    t_lo = t_ev - float(lookback_s) - 1e-9
    t_hi = t_ev + float(post_event_s) + 1e-9
    mask = finite & (t_arr >= t_lo) & (t_arr <= t_hi)
    weights = np.zeros_like(t_arr, dtype=np.float64)
    if np.any(mask):
        t_peak = t_ev - float(peak_offset_s)
        z = (t_arr[mask] - t_peak) / float(sigma_s)
        raw = 0.5 + 1.5 * np.exp(-0.5 * z * z)
        total = float(np.sum(raw))
        if total > 0.0 and math.isfinite(total):
            weights[mask] = raw / total
    return mask, weights


def extract_causal_window_indices(
    sim_t: np.ndarray | Sequence[float],
    anchor_idx: int,
    *,
    lookback_s: float = 2.0,
    post_event_s: float = 0.5,
    burn_in_s: float = 3.0,
    peak_offset_s: float = 1.0,
    sigma_s: float = 0.6,
    seg_start: int = 0,
    seg_end: int | None = None,
) -> tuple[list[int], list[int], np.ndarray]:
    """Return (burn_in_indices, active_indices, active_credit_weights) for a segment.

    Burn-in covers [t_event - lookback_s - burn_in_s, t_event - lookback_s) and
    active TBPTT covers [t_event - lookback_s, t_event + post_event_s].
    """
    t_arr = np.asarray(sim_t, dtype=np.float64)
    n = int(t_arr.shape[0])
    lo = max(0, int(seg_start))
    hi = n - 1 if seg_end is None else min(n - 1, int(seg_end))
    if n == 0 or anchor_idx < lo or anchor_idx > hi or not math.isfinite(float(t_arr[anchor_idx])):
        return [], [], np.zeros((0,), dtype=np.float64)

    t_ev = float(t_arr[anchor_idx])
    sub_t = t_arr[lo : hi + 1]
    act_mask, all_w = compute_causal_credit_weights(
        sub_t,
        t_ev,
        lookback_s=lookback_s,
        post_event_s=post_event_s,
        peak_offset_s=peak_offset_s,
        sigma_s=sigma_s,
    )
    finite = np.isfinite(sub_t)
    t_act_lo = t_ev - float(lookback_s) - 1e-9
    t_burn_lo = t_ev - float(lookback_s) - float(burn_in_s) - 1e-9
    burn_mask = finite & (sub_t >= t_burn_lo) & (sub_t < t_act_lo)

    burn_indices = [int(lo + i) for i in np.flatnonzero(burn_mask)]
    active_local = np.flatnonzero(act_mask)
    active_indices = [int(lo + i) for i in active_local]
    active_weights = np.asarray(all_w[active_local], dtype=np.float64)
    return burn_indices, active_indices, active_weights


def _hermite_blend(t_arr: np.ndarray, t_rec: float) -> np.ndarray:
    u = np.clip(t_arr / max(float(t_rec), 1e-3), 0.0, 1.0)
    return 3.0 * (u * u) - 2.0 * (u * u * u)


def relabel_segment(
    segment: FlaggedSegment | Mapping[str, Any],
    state_rows: Sequence[Mapping[str, Any]],
    *,
    gt_rows: Sequence[Mapping[str, Any]] | None = None,
    config: RelabelConfig | None = None,
) -> RelabeledSegment:
    """Relabel a single flagged segment into a (chosen, rejected) #381 plan preference pair."""
    cfg = config or RelabelConfig()
    seg = segment if isinstance(segment, FlaggedSegment) else FlaggedSegment.from_dict(segment)
    n = len(state_rows)
    if n == 0:
        raise ValueError("state_rows must be non-empty")

    arrs = _extract_arrays(state_rows)
    sim_t = arrs["sim_t"]
    pos = arrs["pos"]
    yaw = arrs["yaw"]
    speed = arrs["speed"]
    yaw_rate = arrs["yaw_rate"]
    damage = arrs["damage"]
    seg_col = arrs["segment"]

    anchor = _resolve_anchor_index(seg, sim_t, n)
    t_ev = float(sim_t[anchor]) if np.isfinite(sim_t[anchor]) else float(seg.t_event or 0.0)
    t_grid = np.asarray(cfg.t_idxs, dtype=np.float64)
    k = int(t_grid.shape[0])

    # Context extraction (>= 15.0 s target)
    context_s, context_frames, ctx_start = _compute_context(
        anchor, sim_t, pos, yaw, speed, seg_col, cfg.max_gap_s
    )
    context_complete = bool(context_s >= cfg.min_context_s - 1e-6)

    # Check anchor validity (corrupt pose/speed/time)
    anchor_valid = bool(
        np.isfinite(sim_t[anchor])
        and np.isfinite(pos[anchor, 0])
        and np.isfinite(pos[anchor, 1])
        and np.isfinite(yaw[anchor])
        and np.isfinite(speed[anchor])
    )

    # Extract exact #381 rejected trajectory over the full clip arrays (no fixed frame-count
    # window, which truncated 100 Hz clips); #381 itself bounds the horizon by sim_t.
    plan_all, mask_all = extract_plan_labels_from_arrays(
        sim_t=sim_t,
        pos=pos,
        yaw=yaw,
        speed=speed,
        segment=seg_col,
        t_idxs=cfg.t_idxs,
        max_gap_s=cfg.max_gap_s,
    )
    rej_plan = plan_all[anchor].astype(np.float32)
    rej_mask = mask_all[anchor].astype(np.float32)
    rej_act = extract_lookahead_action(
        rej_plan,
        rej_mask,
        steer_lookahead_s=cfg.steer_lookahead_s,
        accel_lookahead_s=cfg.accel_lookahead_s,
        t_idxs=cfg.t_idxs,
        min_speed_mps=cfg.min_speed_mps,
    )
    rejected = PlanTarget(
        plan_traj=rej_plan,
        plan_mask=rej_mask,
        plan_action=np.asarray([rej_act["a_lat"], rej_act["a_lon"]], dtype=np.float32),
        plan_action_valid=np.asarray([rej_act["valid_lat"], rej_act["valid_lon"]], dtype=np.float32),
        plan_curvature=float(rej_act["curvature"]),
    )

    valid_steps = np.where(rej_mask >= 0.5)[0]
    future_s = float(t_grid[int(valid_steps[-1])]) if valid_steps.size > 0 else 0.0

    # Match gt.jsonl for lane centerline, heading error, off_road
    gt_row = _match_gt_row(anchor, state_rows[anchor], gt_rows)
    lane_coeffs, heading_err, off_road = _extract_lane_gt_poly(gt_row)

    # Hard-failure detection -> needs_sim_rewind
    sim_rewind_reasons: list[str] = []
    if seg.severity == "critical":
        sim_rewind_reasons.append("critical_severity")
    if not anchor_valid:
        sim_rewind_reasons.append("corrupt_window")
    if future_s < cfg.min_future_s - 1e-6:
        sim_rewind_reasons.append("truncated_future")

    # Damage delta in [t_event - 2s, t_event + 5s]
    dmg_vals: list[float] = []
    seg_lo, seg_hi = _segment_bounds(anchor, seg_col, n)
    for idx in range(seg_lo, seg_hi + 1):
        if np.isfinite(sim_t[idx]) and np.isfinite(damage[idx]):
            if t_ev - 2.0 <= sim_t[idx] <= t_ev + 5.0:
                dmg_vals.append(float(damage[idx]))
    damage_delta = (max(dmg_vals) - min(dmg_vals)) if len(dmg_vals) >= 2 else 0.0
    if damage_delta > cfg.damage_delta_threshold or seg.reason in ("collision", "crash"):
        sim_rewind_reasons.append("collision_damage")

    if off_road or seg.reason == "off_road":
        sim_rewind_reasons.append("off_road")

    lat_err_0 = abs(float(lane_coeffs[0])) if lane_coeffs is not None else 0.0
    if lat_err_0 > cfg.max_recoverable_lat_m:
        sim_rewind_reasons.append("severe_lateral_departure")

    if heading_err is not None and abs(heading_err) > cfg.max_recoverable_heading_rad:
        sim_rewind_reasons.append("severe_heading_error")

    # Peak yaw rate in [t_event - 1s, t_event + 3s]
    yr_vals: list[float] = []
    for idx in range(seg_lo, seg_hi + 1):
        if np.isfinite(sim_t[idx]) and np.isfinite(yaw_rate[idx]):
            if t_ev - 1.0 <= sim_t[idx] <= t_ev + 3.0:
                yr_vals.append(abs(float(yaw_rate[idx])))
    max_yaw_rate = max(yr_vals) if yr_vals else 0.0
    if max_yaw_rate > cfg.max_recoverable_yaw_rate_rps:
        sim_rewind_reasons.append("spin_out")

    min_ttc = _estimate_min_ttc(state_rows, anchor, sim_t, seg_col)
    if min_ttc < cfg.hard_ttc_s:
        sim_rewind_reasons.append("severe_ttc_blocked")

    # Desired speed target for counterfactual
    v0 = float(speed[anchor]) if np.isfinite(speed[anchor]) else 0.0
    ctx_speeds = speed[ctx_start : anchor + 1]
    ctx_finite = ctx_speeds[np.isfinite(ctx_speeds)]
    v_cruise = float(np.median(ctx_finite)) if ctx_finite.size > 0 else v0

    v_target = v0
    meta_target = _finite_float(seg.metadata.get("target_speed_mps"))
    if meta_target is not None:
        v_target = max(0.0, meta_target)
    elif cfg.target_speed_cap_mps is not None:
        v_target = min(v0, max(0.0, float(cfg.target_speed_cap_mps)))
    elif seg.reason == "speed_overshoot":
        v_target = min(v0 * 0.85, v_cruise)
    if min_ttc < cfg.min_ttc_s or seg.reason == "ttc_aeb":
        v_target = min(v_target, max(0.0, v0 * 0.5))

    # Solve counterfactual chosen trajectory
    if not anchor_valid:
        chosen_traj = np.zeros((k, PLAN_FEAT), dtype=np.float32)
        chosen_mask = np.zeros((k,), dtype=np.float32)
        relabel_source = "sim_rewind_required"
    else:
        chosen_traj, chosen_mask, relabel_source = _build_chosen_trajectory(
            t_grid=t_grid,
            v0=v0,
            rej_plan=rej_plan,
            rej_mask=rej_mask,
            lane_coeffs=lane_coeffs,
            v_target=v_target,
            config=cfg,
        )

    chosen_act = extract_lookahead_action(
        chosen_traj,
        chosen_mask,
        steer_lookahead_s=cfg.steer_lookahead_s,
        accel_lookahead_s=cfg.accel_lookahead_s,
        t_idxs=cfg.t_idxs,
        min_speed_mps=cfg.min_speed_mps,
    )
    chosen = PlanTarget(
        plan_traj=chosen_traj,
        plan_mask=chosen_mask,
        plan_action=np.asarray([chosen_act["a_lat"], chosen_act["a_lon"]], dtype=np.float32),
        plan_action_valid=np.asarray([chosen_act["valid_lat"], chosen_act["valid_lon"]], dtype=np.float32),
        plan_curvature=float(chosen_act["curvature"]),
    )

    # Feasibility check on chosen trajectory
    rej_max_alat, _ = _compute_max_a_lat_and_min_a_lon(rej_plan, rej_mask, t_grid)
    cho_max_alat, cho_min_alon = _compute_max_a_lat_and_min_a_lon(chosen_traj, chosen_mask, t_grid)
    feasibility_ok = bool(
        anchor_valid
        and np.all(np.isfinite(chosen_traj))
        and cho_max_alat <= cfg.a_lat_hard_limit_mps2 + 1e-6
        and cho_min_alon >= cfg.a_lon_hard_min_mps2 - 1e-6
    )
    if not feasibility_ok and "infeasible_counterfactual" not in sim_rewind_reasons:
        sim_rewind_reasons.append("infeasible_counterfactual")

    needs_sim_rewind = bool(len(sim_rewind_reasons) > 0)
    # Preference & improvement metrics
    both_valid = (rej_mask >= 0.5) & (chosen_mask >= 0.5)
    if np.any(both_valid):
        dists = np.hypot(
            chosen_traj[both_valid, 0] - rej_plan[both_valid, 0],
            chosen_traj[both_valid, 1] - rej_plan[both_valid, 1],
        )
        ade_m = float(np.mean(dists))
        fde_m = float(dists[-1])
    else:
        ade_m, fde_m = 0.0, 0.0

    if lane_coeffs is not None and np.any(both_valid):
        eval_mask = both_valid & (t_grid >= min(cfg.recovery_time_s, max(future_s * 0.5, 0.5)))
        if not np.any(eval_mask):
            eval_mask = both_valid
        rej_lat_err = float(np.mean(np.abs(rej_plan[eval_mask, 0] - _eval_center_poly(lane_coeffs, rej_plan[eval_mask, 1]))))
        cho_lat_err = float(np.mean(np.abs(chosen_traj[eval_mask, 0] - _eval_center_poly(lane_coeffs, chosen_traj[eval_mask, 1]))))
    else:
        rej_lat_err = float(np.mean(np.abs(rej_plan[both_valid, 0]))) if np.any(both_valid) else 0.0
        cho_lat_err = float(np.mean(np.abs(chosen_traj[both_valid, 0]))) if np.any(both_valid) else 0.0

    metrics = {
        "delta_a_lat": float(chosen.plan_action[0] - rejected.plan_action[0]),
        "delta_a_lon": float(chosen.plan_action[1] - rejected.plan_action[1]),
        "ade_m": ade_m,
        "fde_m": fde_m,
        "rejected_max_a_lat": float(rej_max_alat),
        "chosen_max_a_lat": float(cho_max_alat),
        "rejected_lat_err_m": float(rej_lat_err),
        "chosen_lat_err_m": float(cho_lat_err),
        "min_ttc_s": float(min_ttc) if math.isfinite(min_ttc) else -1.0,
        "max_yaw_rate_rps": float(max_yaw_rate),
        "damage_delta": float(damage_delta),
    }

    burn_indices, active_indices, active_weights = extract_causal_window_indices(
        sim_t,
        anchor,
        lookback_s=cfg.lookback_s,
        post_event_s=cfg.post_event_s,
        burn_in_s=cfg.burn_in_s,
        peak_offset_s=cfg.credit_peak_offset_s,
        sigma_s=cfg.credit_sigma_s,
        seg_start=seg_lo,
        seg_end=seg_hi,
    )
    cw_start = float(sim_t[active_indices[0]]) if active_indices else float(t_ev - cfg.lookback_s)
    cw_end = float(sim_t[active_indices[-1]]) if active_indices else float(t_ev + cfg.post_event_s)
    bi_start = float(sim_t[burn_indices[0]]) if burn_indices else float(t_ev - cfg.lookback_s - cfg.burn_in_s)

    return RelabeledSegment(
        event_id=seg.event_id,
        clip_id=seg.clip_id,
        severity=seg.severity,
        reason=seg.reason,
        t_event=t_ev,
        frame_index=anchor,
        context_s=context_s,
        context_complete=context_complete,
        context_frames=context_frames,
        future_s=future_s,
        chosen=chosen,
        rejected=rejected,
        needs_sim_rewind=needs_sim_rewind,
        sim_rewind_reasons=sim_rewind_reasons,
        feasibility_ok=feasibility_ok,
        relabel_source=relabel_source,
        metrics=metrics,
        causal_window_start_s=cw_start,
        causal_window_end_s=cw_end,
        burn_in_start_s=bi_start,
        burn_in_frame_indices=burn_indices,
        active_frame_indices=active_indices,
        causal_credit_weights=[float(w) for w in active_weights.tolist()],
    )


def load_clip_rows(clip_dir: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Load state.jsonl (required) and gt.jsonl (optional) from a BeamNG clip directory."""
    cdir = Path(clip_dir)
    state_path = cdir / "state.jsonl"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing state.jsonl in {cdir}")
    state_rows: list[dict[str, Any]] = []
    with state_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                state_rows.append(json.loads(line))
    gt_path = cdir / "gt.jsonl"
    gt_rows: list[dict[str, Any]] | None = None
    if gt_path.exists():
        gt_rows = []
        with gt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    gt_rows.append(json.loads(line))
    return state_rows, gt_rows


def relabel_clip(
    clip_dir: Path | str,
    segments: Sequence[FlaggedSegment | Mapping[str, Any]],
    *,
    config: RelabelConfig | None = None,
    out_path: Path | str | None = None,
) -> list[RelabeledSegment]:
    """Relabel all flagged segments for a clip directory and optionally export atomically to JSONL."""
    state_rows, gt_rows = load_clip_rows(clip_dir)
    clip_dir_str = str(Path(clip_dir))
    results = [relabel_segment(s, state_rows, gt_rows=gt_rows, config=config) for s in segments]
    for item in results:
        item.clip_dir = clip_dir_str
    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".relabel_", suffix=".jsonl.tmp", dir=str(dst.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                for item in results:
                    f.write(json.dumps(item.to_dict(), sort_keys=True, allow_nan=False) + "\n")
            os.replace(tmp_name, dst)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline RL hindsight trajectory relabeler (opt-in).")
    parser.add_argument("--clip-dir", type=Path, required=True, help="BeamNG clip directory with state.jsonl")
    parser.add_argument("--events-jsonl", type=Path, required=True, help="Flagged events JSONL")
    parser.add_argument("--out", type=Path, required=True, help="Output relabeled preference JSONL")
    parser.add_argument("--min-context-s", type=float, default=15.0)
    args = parser.parse_args(argv)
    events = [json.loads(l) for l in args.events_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    cfg = RelabelConfig(min_context_s=args.min_context_s)
    results = relabel_clip(args.clip_dir, events, config=cfg, out_path=args.out)
    n_rewind = sum(1 for r in results if r.needs_sim_rewind)
    print(f"[relabel] processed={len(results)} solved={len(results) - n_rewind} needs_sim_rewind={n_rewind} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
