"""Closed-loop RL Phase 1: automated action-quality & mistake flagger (offline, torch-free).

Tags every frame and grouped event as ``good`` | ``non_ideal`` | ``bad`` across:
  - ``lane_drift`` (lane center offset, heading error, off-road)
  - ``harsh_steer`` (steer rate |d steer / dt|)
  - ``steer_oscillation`` (rapid sign reversals of steer delta in sliding window)
  - ``longitudinal_jerk`` (|da/dt|)
  - ``ttc_near_collision`` / ``aeb_active`` / ``collision_damage``
  - ``speed_overshoot`` / ``curvature_overshoot`` (lateral accel |v * yaw_rate| & |yaw_rate|)
  - ``player_override`` / ``disengage``

Groups nearby flagged frames into ``FlaggedEvent`` segments and extracts >=15 s pre-event
run-up context windows (including seamlessly across ``ContinuousLogger`` chunk boundaries).

Read-only on input recordings; never touches the live safety path (heartbeat/AEB/engage).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from python.rl.continuous_logger import (
    _atomic_write_json,
    _dumps_strict,
    _finite_float,
    extract_session_context_with_gt,
    iter_session_gt_rows,
    iter_session_rows,
    load_session_chunks,
)

MIN_CONTEXT_PRE_S = 15.0
LABELS = ("good", "non_ideal", "bad")
_LABEL_RANK = {"good": 0, "non_ideal": 1, "bad": 2}
_AUTO_DRIVERS = frozenset({"gvd", "beamng_ai", "policy", "autopilot", "ai"})
_HUMAN_DRIVERS = frozenset({"human", "player", "manual", "user"})
_OVERRIDE_REASONS = frozenset({"player_steer", "player_brake", "player_throttle"})


def load_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank or half-written trailing lines safely."""
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except ValueError:
                continue
            if isinstance(item, dict):
                out.append(item)
    return out


@dataclass(frozen=True)
class FlaggerConfig:
    """Thresholds and context-window settings for ``mistake_flagger``."""

    # Lane drift
    lane_drift_non_ideal_m: float = 0.75
    lane_drift_bad_m: float = 1.35
    heading_err_non_ideal_rad: float = 0.25
    heading_err_bad_rad: float = 0.45

    # Harsh steer / oscillation / jerk
    steer_rate_non_ideal: float = 1.5
    steer_rate_bad: float = 2.5
    oscillation_window_s: float = 2.0
    oscillation_min_delta: float = 0.08
    oscillation_reversals_non_ideal: int = 3
    oscillation_reversals_bad: int = 5
    jerk_non_ideal_mps3: float = 6.0
    jerk_bad_mps3: float = 12.0

    # TTC / damage
    ttc_non_ideal_s: float = 3.0
    ttc_bad_s: float = 1.5
    damage_delta_bad: float = 0.05
    damage_abs_bad: float = 0.10

    # Speed / curvature overshoot
    speed_overshoot_non_ideal_mps: float = 3.0
    speed_overshoot_bad_mps: float = 6.0
    lat_accel_non_ideal_mps2: float = 4.0
    lat_accel_bad_mps2: float = 6.0
    yaw_rate_non_ideal_rad_s: float = 0.75
    yaw_rate_bad_rad_s: float = 1.20

    # Derivative dt bounds (guards spawn/teleport/clock jitter)
    min_dt_s: float = 0.02
    max_dt_s: float = 2.0

    # Event grouping & >=15 s pre-event run-up context
    merge_gap_s: float = 2.0
    context_pre_s: float = 15.0
    context_post_s: float = 5.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.context_pre_s) or self.context_pre_s < MIN_CONTEXT_PRE_S:
            raise ValueError(
                f"context_pre_s must be finite and >= {MIN_CONTEXT_PRE_S} s, got {self.context_pre_s}"
            )
        if not math.isfinite(self.context_post_s) or self.context_post_s < 0.0:
            raise ValueError(f"context_post_s must be finite and >= 0, got {self.context_post_s}")
        if not math.isfinite(self.merge_gap_s) or self.merge_gap_s < 0.0:
            raise ValueError(f"merge_gap_s must be finite and >= 0, got {self.merge_gap_s}")
        if self.min_dt_s <= 0.0 or self.max_dt_s <= self.min_dt_s:
            raise ValueError(f"invalid dt bounds: min_dt_s={self.min_dt_s}, max_dt_s={self.max_dt_s}")
        pairs = (
            ("lane_drift", self.lane_drift_non_ideal_m, self.lane_drift_bad_m),
            ("heading_err", self.heading_err_non_ideal_rad, self.heading_err_bad_rad),
            ("steer_rate", self.steer_rate_non_ideal, self.steer_rate_bad),
            ("jerk", self.jerk_non_ideal_mps3, self.jerk_bad_mps3),
            ("speed_overshoot", self.speed_overshoot_non_ideal_mps, self.speed_overshoot_bad_mps),
            ("lat_accel", self.lat_accel_non_ideal_mps2, self.lat_accel_bad_mps2),
            ("yaw_rate", self.yaw_rate_non_ideal_rad_s, self.yaw_rate_bad_rad_s),
        )
        for name, lo, hi in pairs:
            if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
                raise ValueError(f"invalid {name} thresholds: non_ideal={lo}, bad={hi}")
        if not (math.isfinite(self.ttc_bad_s) and math.isfinite(self.ttc_non_ideal_s) and 0.0 < self.ttc_bad_s <= self.ttc_non_ideal_s):
            raise ValueError(f"invalid ttc thresholds: bad={self.ttc_bad_s}, non_ideal={self.ttc_non_ideal_s}")


@dataclass(frozen=True)
class FrameFlagResult:
    index: int
    i: int
    t: float
    sim_t: float | None
    label: str
    reasons: tuple[str, ...]
    metrics: dict[str, float | None]


@dataclass(frozen=True)
class FlaggedEvent:
    event_id: str
    severity: str
    reasons: tuple[str, ...]
    t_start: float
    t_end: float
    t_peak: float
    i_start: int
    i_end: int
    frame_start_idx: int
    frame_end_idx: int
    n_frames: int
    context_t_start: float
    context_t_end: float
    context_span_s: float
    has_full_pre_context: bool
    context_frame_start_idx: int
    context_frame_end_idx: int

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["reasons"] = list(self.reasons)
        return d


@dataclass(frozen=True)
class FlagReport:
    frames: list[FrameFlagResult]
    events: list[FlaggedEvent]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": dict(self.summary),
            "events": [e.to_dict() for e in self.events],
        }


def _upgrade(cur: str, cand: str) -> str:
    return cand if _LABEL_RANK[cand] > _LABEL_RANK[cur] else cur


def _extract_lane_info(
    row: Mapping[str, Any],
    gt_row: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, bool]:
    """Return ``(lane_offset_m, heading_err_rad, off_road)``."""
    lane_off: float | None = None
    heading_err: float | None = None
    off_road = bool(row.get("off_road"))

    planner = row.get("planner") if isinstance(row.get("planner"), Mapping) else {}
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}

    for src in (row, planner, ego):
        if lane_off is None:
            lane_off = _finite_float(src.get("lane_offset_m"))
        if heading_err is None:
            heading_err = _finite_float(src.get("heading_err_rad"))
        if not off_road and bool(src.get("off_road")):
            off_road = True

    if gt_row is not None:
        tech = gt_row.get("tech") if isinstance(gt_row.get("tech"), Mapping) else {}
        if not off_road and bool(tech.get("off_road")):
            off_road = True
        if heading_err is None:
            heading_err = _finite_float(tech.get("heading_err_rad"))
        if lane_off is None:
            lgt = tech.get("lane_gt")
            lval = tech.get("lane_gt_valid")
            if isinstance(lgt, Sequence) and isinstance(lval, Sequence) and len(lgt) >= 1 and len(lval) >= 1:
                # Lookahead 0 (5 m) SLOT_CENTER = index 0; fallback to 10 m SLOT_CENTER = index 3
                for slot in (0, 3):
                    if slot < len(lgt) and slot < len(lval):
                        v_flag = _finite_float(lval[slot])
                        val = _finite_float(lgt[slot])
                        if v_flag is not None and v_flag > 0.0 and val is not None:
                            lane_off = val
                            break

    return lane_off, heading_err, off_road


def _extract_steer(row: Mapping[str, Any]) -> float | None:
    wheel = row.get("wheel") if isinstance(row.get("wheel"), Mapping) else {}
    for cand in (wheel.get("steer"), row.get("steer")):
        v = _finite_float(cand)
        if v is not None:
            return v
    capture = row.get("capture") if isinstance(row.get("capture"), Mapping) else {}
    return _finite_float(capture.get("steer"))


def _extract_speed(row: Mapping[str, Any]) -> float | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    for cand in (ego.get("speed_mps"), ego.get("speed"), row.get("speed_mps")):
        v = _finite_float(cand)
        if v is not None:
            return v
    vel = ego.get("vel")
    if isinstance(vel, (list, tuple)) and len(vel) >= 2:
        vx, vy = _finite_float(vel[0]), _finite_float(vel[1])
        if vx is not None and vy is not None:
            return math.hypot(vx, vy)
    return None


def _extract_yaw_rate(row: Mapping[str, Any]) -> float | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    v = _finite_float(ego.get("yaw_rate"))
    if v is not None:
        return v
    imu = row.get("imu") if isinstance(row.get("imu"), Mapping) else {}
    return _finite_float(imu.get("yaw_rate"))


def _extract_speed_limit(row: Mapping[str, Any]) -> float | None:
    ai_cmd = row.get("ai_cmd") if isinstance(row.get("ai_cmd"), Mapping) else {}
    planner = row.get("planner") if isinstance(row.get("planner"), Mapping) else {}
    for cand in (
        ai_cmd.get("set_speed_mps"),
        planner.get("target_speed_mps"),
        row.get("speed_limit_mps"),
    ):
        v = _finite_float(cand)
        if v is not None and v > 0.0:
            return v
    return None


def _extract_ttc(row: Mapping[str, Any]) -> float | None:
    planner = row.get("planner") if isinstance(row.get("planner"), Mapping) else {}
    for cand in (planner.get("ttc_lead"), row.get("ttc_lead"), row.get("ttc_s")):
        v = _finite_float(cand)
        if v is not None and v >= 0.0:
            return v
    return None


def _is_aeb_active(row: Mapping[str, Any]) -> bool:
    planner = row.get("planner") if isinstance(row.get("planner"), Mapping) else {}
    aeb = str(planner.get("aeb") or row.get("aeb") or "off").strip().lower()
    if aeb == "brake":
        return True
    cmd_reason = str(row.get("cmd_reason") or "").strip().lower()
    return "aeb" in cmd_reason


def flag_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    gt_rows: Sequence[Mapping[str, Any]] | None = None,
    config: FlaggerConfig | None = None,
) -> FlagReport:
    """Tag every row as ``good`` | ``non_ideal`` | ``bad`` and group events with >=15 s context."""
    cfg = config or FlaggerConfig()
    gt_by_i: dict[Any, Mapping[str, Any]] = {}
    if gt_rows:
        for g in gt_rows:
            if isinstance(g, Mapping) and g.get("i") is not None:
                gt_by_i[g["i"]] = g

    frames: list[FrameFlagResult] = []
    prev_t: float | None = None
    prev_sim_t: float | None = None
    prev_steer: float | None = None
    prev_speed: float | None = None
    prev_accel: float | None = None
    prev_damage: float | None = None
    prev_engaged: bool | None = None
    prev_driver: str | None = None
    prev_segment: Any = None
    prev_steer_sign: int = 0
    reversal_times: deque[float] = deque()

    def _reset_kinematics() -> None:
        nonlocal prev_t, prev_sim_t, prev_steer, prev_speed, prev_accel, prev_steer_sign
        prev_t = None
        prev_sim_t = None
        prev_steer = None
        prev_speed = None
        prev_accel = None
        prev_steer_sign = 0
        reversal_times.clear()

    for idx, row in enumerate(rows):
        ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
        t = _finite_float(row.get("t"))
        sim_t = _finite_float(ego.get("sim_t"))
        if sim_t is None:
            sim_t = _finite_float(row.get("sim_t"))
        if t is None:
            t = sim_t if sim_t is not None else float(idx)
        row_i = int(row["i"]) if isinstance(row.get("i"), int) and not isinstance(row.get("i"), bool) else idx

        seg = row.get("segment")
        settle = bool(row.get("settle")) or bool(row.get("recover"))
        if idx > 0 and (seg != prev_segment or settle):
            _reset_kinematics()
        prev_segment = seg

        gt_row = gt_by_i.get(row.get("i"))
        lane_off, heading_err, off_road = _extract_lane_info(row, gt_row)
        steer = _extract_steer(row)
        speed = _extract_speed(row)
        yaw_rate = _extract_yaw_rate(row)
        speed_limit = _extract_speed_limit(row)
        ttc = _extract_ttc(row)
        aeb_active = _is_aeb_active(row)
        damage = _finite_float(ego.get("damage"))
        if damage is None:
            damage = _finite_float(row.get("damage"))

        label = "good"
        reasons: list[str] = []

        def _mark(sev: str, reason: str) -> None:
            nonlocal label
            label = _upgrade(label, sev)
            if reason not in reasons:
                reasons.append(reason)

        # 1. Lane drift
        if off_road:
            _mark("bad", "lane_drift")
        if lane_off is not None:
            abs_off = abs(lane_off)
            if abs_off >= cfg.lane_drift_bad_m:
                _mark("bad", "lane_drift")
            elif abs_off >= cfg.lane_drift_non_ideal_m:
                _mark("non_ideal", "lane_drift")
        if heading_err is not None:
            abs_h = abs(heading_err)
            if abs_h >= cfg.heading_err_bad_rad:
                _mark("bad", "lane_drift")
            elif abs_h >= cfg.heading_err_non_ideal_rad:
                _mark("non_ideal", "lane_drift")

        # Compute clean dt (prefer sim_t when monotonic, else wall t)
        dt: float | None = None
        if not settle:
            if sim_t is not None and prev_sim_t is not None and sim_t > prev_sim_t:
                dt = sim_t - prev_sim_t
            elif prev_t is not None and t > prev_t:
                dt = t - prev_t
            if dt is not None and (dt < cfg.min_dt_s or dt > cfg.max_dt_s):
                _reset_kinematics()
                dt = None

        # 2. Harsh steer / oscillation / longitudinal jerk
        steer_rate: float | None = None
        jerk: float | None = None
        accel: float | None = None
        if dt is not None:
            if steer is not None and prev_steer is not None:
                d_steer = steer - prev_steer
                steer_rate = abs(d_steer) / dt
                if steer_rate >= cfg.steer_rate_bad:
                    _mark("bad", "harsh_steer")
                elif steer_rate >= cfg.steer_rate_non_ideal:
                    _mark("non_ideal", "harsh_steer")

                if abs(d_steer) >= cfg.oscillation_min_delta:
                    sign = 1 if d_steer > 0.0 else -1
                    if prev_steer_sign != 0 and sign != prev_steer_sign:
                        reversal_times.append(t)
                    prev_steer_sign = sign
                cutoff = t - cfg.oscillation_window_s
                while reversal_times and reversal_times[0] < cutoff:
                    reversal_times.popleft()
                n_rev = len(reversal_times)
                if n_rev >= cfg.oscillation_reversals_bad:
                    _mark("bad", "steer_oscillation")
                elif n_rev >= cfg.oscillation_reversals_non_ideal:
                    _mark("non_ideal", "steer_oscillation")

            if speed is not None and prev_speed is not None:
                accel = (speed - prev_speed) / dt
                if prev_accel is not None:
                    jerk = abs(accel - prev_accel) / dt
                    if jerk >= cfg.jerk_bad_mps3:
                        _mark("bad", "longitudinal_jerk")
                    elif jerk >= cfg.jerk_non_ideal_mps3:
                        _mark("non_ideal", "longitudinal_jerk")

        if not settle:
            prev_t = t
            prev_sim_t = sim_t
            if steer is not None:
                prev_steer = steer
            if speed is not None:
                prev_speed = speed
            if accel is not None:
                prev_accel = accel

        # 3. TTC / AEB / collision damage
        if aeb_active:
            _mark("bad", "aeb_active")
        if ttc is not None:
            if ttc < cfg.ttc_bad_s:
                _mark("bad", "ttc_near_collision")
            elif ttc < cfg.ttc_non_ideal_s:
                _mark("non_ideal", "ttc_near_collision")
        if damage is not None:
            if prev_damage is None:
                if damage >= cfg.damage_abs_bad:
                    _mark("bad", "collision_damage")
            else:
                if (damage - prev_damage) > cfg.damage_delta_bad:
                    _mark("bad", "collision_damage")
            prev_damage = damage

        # 4. Speed & curvature overshoot
        speed_overshoot: float | None = None
        if speed is not None and speed_limit is not None:
            speed_overshoot = speed - speed_limit
            if speed_overshoot >= cfg.speed_overshoot_bad_mps:
                _mark("bad", "speed_overshoot")
            elif speed_overshoot >= cfg.speed_overshoot_non_ideal_mps:
                _mark("non_ideal", "speed_overshoot")

        lat_accel: float | None = None
        if speed is not None and yaw_rate is not None:
            lat_accel = abs(speed * yaw_rate)
            if lat_accel >= cfg.lat_accel_bad_mps2:
                _mark("bad", "curvature_overshoot")
            elif lat_accel >= cfg.lat_accel_non_ideal_mps2:
                _mark("non_ideal", "curvature_overshoot")
        if yaw_rate is not None:
            abs_yr = abs(yaw_rate)
            if abs_yr >= cfg.yaw_rate_bad_rad_s:
                _mark("bad", "curvature_overshoot")
            elif abs_yr >= cfg.yaw_rate_non_ideal_rad_s:
                _mark("non_ideal", "curvature_overshoot")

        # 5. Player override / disengage
        disengage_reason = str(row.get("disengage_reason") or "none").strip().lower()
        engaged_raw = row.get("engaged")
        engaged = bool(engaged_raw) if isinstance(engaged_raw, bool) else None
        driver = str(row.get("driver") or "").strip().lower()

        is_override_reason = disengage_reason in _OVERRIDE_REASONS or disengage_reason.startswith("player_")
        if is_override_reason or bool(row.get("override")):
            _mark("bad", "player_override")
        elif prev_driver in _AUTO_DRIVERS and driver in _HUMAN_DRIVERS:
            _mark("bad", "player_override")
        elif prev_engaged is True and engaged is False:
            if disengage_reason in ("none", "", "user_toggle", "manual_toggle"):
                _mark("non_ideal", "disengage")
            else:
                _mark("bad", "disengage")

        if engaged is not None:
            prev_engaged = engaged
        if driver:
            prev_driver = driver

        frames.append(
            FrameFlagResult(
                index=idx,
                i=row_i,
                t=t,
                sim_t=sim_t,
                label=label,
                reasons=tuple(reasons),
                metrics={
                    "lane_offset_m": lane_off,
                    "heading_err_rad": heading_err,
                    "steer_rate": steer_rate,
                    "jerk_mps3": jerk,
                    "ttc_s": ttc,
                    "damage": damage,
                    "speed_overshoot_mps": speed_overshoot,
                    "lat_accel_mps2": lat_accel,
                    "yaw_rate_rad_s": yaw_rate,
                },
            )
        )

    events = _group_events(frames, cfg)
    reason_counts: dict[str, int] = {}
    label_counts = {"good": 0, "non_ideal": 0, "bad": 0}
    for fr in frames:
        label_counts[fr.label] += 1
        for r in fr.reasons:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    summary = {
        "total_frames": len(frames),
        "good": label_counts["good"],
        "non_ideal": label_counts["non_ideal"],
        "bad": label_counts["bad"],
        "n_events": len(events),
        "n_bad_events": sum(1 for e in events if e.severity == "bad"),
        "n_non_ideal_events": sum(1 for e in events if e.severity == "non_ideal"),
        "reason_counts": reason_counts,
    }
    return FlagReport(frames=frames, events=events, summary=summary)


def _group_events(frames: Sequence[FrameFlagResult], cfg: FlaggerConfig) -> list[FlaggedEvent]:
    """Group adjacent flagged frames (gap <= merge_gap_s) and compute >=15 s context bounds."""
    groups: list[list[FrameFlagResult]] = []
    for fr in frames:
        if fr.label == "good":
            continue
        if groups and (fr.t - groups[-1][-1].t) <= cfg.merge_gap_s:
            groups[-1].append(fr)
        else:
            groups.append([fr])

    events: list[FlaggedEvent] = []
    for eid_num, grp in enumerate(groups):
        sev = "bad" if any(f.label == "bad" for f in grp) else "non_ideal"
        reason_set: set[str] = set()
        for f in grp:
            reason_set.update(f.reasons)
        first = grp[0]
        last = grp[-1]
        # Peak frame: first frame of highest severity in the event
        peak = next((f for f in grp if f.label == sev), first)

        ctx_t0 = first.t - cfg.context_pre_s
        ctx_t1 = last.t + cfg.context_post_s

        ctx_start_idx = first.index
        while ctx_start_idx > 0 and frames[ctx_start_idx].t > ctx_t0 + 1e-9:
            ctx_start_idx -= 1
        ctx_end_idx = last.index
        while ctx_end_idx + 1 < len(frames) and frames[ctx_end_idx + 1].t <= ctx_t1 + 1e-9:
            ctx_end_idx += 1

        actual_pre_span = max(0.0, first.t - frames[ctx_start_idx].t)
        has_full = actual_pre_span >= cfg.context_pre_s - 1e-6

        events.append(
            FlaggedEvent(
                event_id=f"evt_{eid_num:04d}",
                severity=sev,
                reasons=tuple(sorted(reason_set)),
                t_start=first.t,
                t_end=last.t,
                t_peak=peak.t,
                i_start=first.i,
                i_end=last.i,
                frame_start_idx=first.index,
                frame_end_idx=last.index,
                n_frames=len(grp),
                context_t_start=ctx_t0,
                context_t_end=ctx_t1,
                context_span_s=actual_pre_span,
                has_full_pre_context=has_full,
                context_frame_start_idx=ctx_start_idx,
                context_frame_end_idx=ctx_end_idx,
            )
        )
    return events


def _load_recording_rows(recording_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Load state (+ optional gt) rows from either a ContinuousLogger session or a clip dir."""
    if load_session_chunks(recording_dir):
        rows = [row for _cid, row in iter_session_rows(recording_dir)]
        gt_rows = [g for _cid, g in iter_session_gt_rows(recording_dir)]
        return rows, (gt_rows if gt_rows else None)
    state_path = recording_dir / "state.jsonl"
    if not state_path.is_file():
        raise FileNotFoundError(f"no chunks/ or state.jsonl found under {recording_dir}")
    rows = load_jsonl(state_path)
    gt_path = recording_dir / "gt.jsonl"
    gt_rows = load_jsonl(gt_path) if gt_path.is_file() else None
    return rows, gt_rows


def flag_recording(recording_dir: Path | str, *, config: FlaggerConfig | None = None) -> FlagReport:
    """Flag a ContinuousLogger session dir or a standard BeamNG clip dir."""
    rows, gt_rows = _load_recording_rows(Path(recording_dir))
    return flag_rows(rows, gt_rows=gt_rows, config=config)


def export_flagged_segments(
    recording_dir: Path | str,
    out_dir: Path | str,
    *,
    report: FlagReport | None = None,
    config: FlaggerConfig | None = None,
    fsync: bool = False,
) -> list[Path]:
    """Atomically export each flagged event with its >=15 s pre-event run-up context.

    Writes ``<out_dir>/<event_id>/{event.json, state.jsonl[, gt.jsonl]}`` via temp-dir
    staging + ``os.replace``.
    """
    cfg = config or FlaggerConfig()
    src = Path(recording_dir)
    dst_root = Path(out_dir)
    dst_root.mkdir(parents=True, exist_ok=True)
    rep = report if report is not None else flag_recording(src, config=cfg)

    is_session = bool(load_session_chunks(src))
    clip_rows: list[dict[str, Any]] | None = None
    clip_gt_by_i: dict[Any, dict[str, Any]] = {}
    if not is_session:
        clip_rows, clip_gt = _load_recording_rows(src)
        for g in (clip_gt or []):
            if g.get("i") is not None:
                clip_gt_by_i[g["i"]] = g

    exported: list[Path] = []
    for ev in rep.events:
        if is_session:
            ev_pre_s = max(0.0, float(ev.t_start) - float(ev.context_t_start))
            ev_post_s = max(0.0, float(ev.context_t_end) - float(ev.t_end))
            seg_rows, seg_gt = extract_session_context_with_gt(
                src,
                event_t_start=ev.t_start,
                event_t_end=ev.t_end,
                pre_s=ev_pre_s if (report is not None and config is None) else cfg.context_pre_s,
                post_s=ev_post_s if (report is not None and config is None) else cfg.context_post_s,
            )
        else:
            assert clip_rows is not None
            seg_rows = clip_rows[ev.context_frame_start_idx : ev.context_frame_end_idx + 1]
            seg_gt = [clip_gt_by_i[r["i"]] for r in seg_rows if r.get("i") in clip_gt_by_i]

        final_dir = dst_root / ev.event_id
        stage_dir = dst_root / f".{ev.event_id}.{os.getpid()}.{time.time_ns()}.tmp"
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            with (stage_dir / "state.jsonl").open("w", encoding="utf-8") as fh:
                for r in seg_rows:
                    fh.write(_dumps_strict(r) + "\n")
                fh.flush()
                if fsync:
                    os.fsync(fh.fileno())
            if seg_gt:
                with (stage_dir / "gt.jsonl").open("w", encoding="utf-8") as fh:
                    for g in seg_gt:
                        fh.write(_dumps_strict(g) + "\n")
                    fh.flush()
                    if fsync:
                        os.fsync(fh.fileno())
            ev_payload = ev.to_dict()
            ev_payload["n_context_rows"] = len(seg_rows)
            ev_payload["n_context_gt_rows"] = len(seg_gt)
            _atomic_write_json(stage_dir / "event.json", ev_payload, fsync=fsync)
            if final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            os.replace(stage_dir, final_dir)
            exported.append(final_dir)
        except Exception:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise
    return exported
