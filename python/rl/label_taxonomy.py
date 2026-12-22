"""Directional and situational RL mistake-label taxonomy for GVD.

This module defines a 39-label driving-mistake taxonomy spanning lateral,
turning/curvature, longitudinal/lead-car, intersection/signal/route, and
stability/safety failures. Coarse non-directional labels such as ``lane_drift``
are intentionally forbidden; every directional failure encodes its exact side.

Sign conventions (matching ``python.debug.gt_geom`` and BeamNG state logs):
- ``lane_offset_m``: positive = ego RIGHT of lane center, negative = ego LEFT.
- ``lane_gt`` (ego frame): +x = RIGHT, +y = FORWARD at lookaheads 5/10/20/30 m.
  Slot 12 is ``heading_err_rad`` (+ = ego pointing LEFT of road tangent);
  slot 13 is confidence in [0, 1].
- ``steer`` (BeamNG normalized ``wheel.steer`` in [-1, 1]):
  negative = steering LEFT, positive = steering RIGHT.
- ``steer_angle_deg`` (BeamNG ``wheel.steer_angle_deg``):
  positive = steering LEFT, negative = steering RIGHT.
- ``yaw_rate_rad_s`` (right-handed Z-up):
  positive = CCW (turning LEFT), negative = CW (turning RIGHT).
- ``curvature_inv_m``:
  positive = LEFT turn, negative = RIGHT turn.
- ``a_lon_mps2``: positive = accelerating forward, negative = decelerating.
- ``a_lat_mps2``: positive = rightward lateral accel, negative = leftward.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Severities, categories, and sign conventions
# ---------------------------------------------------------------------------

SEVERITIES: tuple[str, ...] = ("good", "non_ideal", "bad", "critical")
SEVERITY_RANK: dict[str, int] = {name: idx for idx, name in enumerate(SEVERITIES)}

CATEGORIES: tuple[str, ...] = (
    "lateral",
    "turning",
    "longitudinal",
    "intersection",
    "stability",
)

SIGN_CONVENTIONS: dict[str, str] = {
    "lane_offset_m": "+ right of lane center, - left of lane center",
    "lane_gt_x_m": "ego frame +x right, +y forward (5/10/20/30 m triples + heading_err + conf)",
    "heading_err_rad": "+ ego pointing left of road tangent, - pointing right",
    "steer": "BeamNG normalized wheel.steer in [-1, 1]: - left, + right",
    "steer_angle_deg": "BeamNG wheel.steer_angle_deg: + left, - right",
    "yaw_rate_rad_s": "Z-up right-handed rad/s: + CCW (left), - CW (right)",
    "curvature_inv_m": "1/m: + left curve, - right curve",
    "a_lon_mps2": "m/s^2: + forward accel, - braking/decel",
    "a_lat_mps2": "m/s^2: + rightward, - leftward",
}

DEFAULT_LOOKAHEADS_M: tuple[float, float, float, float] = (5.0, 10.0, 20.0, 30.0)


@dataclass(frozen=True)
class LabelSpec:
    """Static metadata for one mistake label."""

    name: str
    category: str
    default_severity: str
    direction: str  # "left", "right", or "none"
    hud_short: str
    description: str


_RAW_SPECS: tuple[LabelSpec, ...] = (
    # Lateral (6)
    LabelSpec("lane_drift_left", "lateral", "non_ideal", "left", "DRIFT L", "Ego drifted left of lane center."),
    LabelSpec("lane_drift_right", "lateral", "non_ideal", "right", "DRIFT R", "Ego drifted right of lane center."),
    LabelSpec("crossed_centerline_left", "lateral", "bad", "left", "X-LINE L", "Ego crossed the left lane boundary/centerline."),
    LabelSpec("crossed_shoulder_right", "lateral", "bad", "right", "X-SHLD R", "Ego crossed the right lane boundary/shoulder."),
    LabelSpec("off_road_left", "lateral", "critical", "left", "OFFRD L", "Ego left the roadway to the left."),
    LabelSpec("off_road_right", "lateral", "critical", "right", "OFFRD R", "Ego left the roadway to the right."),
    # Turning / curvature (9)
    LabelSpec("understeer_left", "turning", "bad", "left", "USTR L", "Insufficient yaw response during a left turn."),
    LabelSpec("understeer_right", "turning", "bad", "right", "USTR R", "Insufficient yaw response during a right turn."),
    LabelSpec("oversteer_left", "turning", "bad", "left", "OSTR L", "Excessive yaw response during a left turn."),
    LabelSpec("oversteer_right", "turning", "bad", "right", "OSTR R", "Excessive yaw response during a right turn."),
    LabelSpec("cut_corner_left", "turning", "non_ideal", "left", "CUT L", "Ego cut toward the inside of a left turn."),
    LabelSpec("cut_corner_right", "turning", "non_ideal", "right", "CUT R", "Ego cut toward the inside of a right turn."),
    LabelSpec("wide_turn_left", "turning", "non_ideal", "left", "WIDE L", "Ego tracked wide toward the outside of a left turn."),
    LabelSpec("wide_turn_right", "turning", "non_ideal", "right", "WIDE R", "Ego tracked wide toward the outside of a right turn."),
    LabelSpec("wrong_turn_direction", "turning", "critical", "none", "WRONG TRN", "Ego steered opposite to the required turn direction."),
    # Longitudinal / lead-car (10)
    LabelSpec("stopped_car_overshoot", "longitudinal", "critical", "none", "STOP CAR", "Ego overshot or failed to stop for a stopped lead vehicle."),
    LabelSpec("late_braking_lead_car", "longitudinal", "bad", "none", "LATE BRK", "Late braking while closing on a lead vehicle."),
    LabelSpec("tailgating_lead_car", "longitudinal", "non_ideal", "none", "TAILGATE", "Following a lead vehicle with unsafe time headway."),
    LabelSpec("cut_in_late_yield", "longitudinal", "bad", "none", "CUTIN YLD", "Late yield/braking for a vehicle cutting into ego lane."),
    LabelSpec("phantom_brake", "longitudinal", "bad", "none", "PHNT BRK", "Strong braking with no obstacle, signal, or sharp curve."),
    LabelSpec("unnecessary_hard_brake", "longitudinal", "non_ideal", "none", "HARD BRK", "Excessively hard braking despite ample stopping margin."),
    LabelSpec("harsh_accel", "longitudinal", "non_ideal", "none", "HARSH ACC", "Excessive forward acceleration."),
    LabelSpec("speeding_over_limit", "longitudinal", "non_ideal", "none", "SPEEDING", "Ego speed exceeded the posted/target speed limit."),
    LabelSpec("too_slow_impeding", "longitudinal", "non_ideal", "none", "TOO SLOW", "Ego drove far below speed limit on clear road."),
    LabelSpec("longitudinal_jerk", "longitudinal", "non_ideal", "none", "LON JERK", "Abrupt longitudinal acceleration change (jerk)."),
    # Intersection / signal / route (5)
    LabelSpec("stop_sign_overshoot", "intersection", "bad", "none", "STOP OVR", "Ego crossed past a stop-sign line without stopping."),
    LabelSpec("stop_sign_rolling", "intersection", "non_ideal", "none", "ROLL STOP", "Ego rolled through a stop sign without a full stop."),
    LabelSpec("red_light_violation", "intersection", "critical", "none", "RED LIGHT", "Ego entered an intersection against a red traffic signal."),
    LabelSpec("missed_route_turn", "intersection", "bad", "none", "MISS TRN", "Ego missed a required route turn."),
    LabelSpec("wrong_lane_for_turn", "intersection", "non_ideal", "none", "WRNG LANE", "Ego approached a required turn from the wrong lane."),
    # Stability / safety (9)
    LabelSpec("harsh_steer_left", "stability", "non_ideal", "left", "H-STR L", "Abrupt steering rate to the left."),
    LabelSpec("harsh_steer_right", "stability", "non_ideal", "right", "H-STR R", "Abrupt steering rate to the right."),
    LabelSpec("steering_oscillation", "stability", "bad", "none", "STR OSC", "Repeated rapid steering reversals."),
    LabelSpec("spinout_yaw", "stability", "critical", "none", "SPINOUT", "Extreme yaw rate or slip angle indicating loss of control."),
    LabelSpec("collision_front", "stability", "critical", "none", "COLL FRT", "Frontal collision detected."),
    LabelSpec("collision_side_left", "stability", "critical", "left", "COLL L", "Left-side collision detected."),
    LabelSpec("collision_side_right", "stability", "critical", "right", "COLL R", "Right-side collision detected."),
    LabelSpec("collision_rear", "stability", "critical", "none", "COLL REAR", "Rear collision detected."),
    LabelSpec("aeb_triggered", "stability", "critical", "none", "AEB", "Automatic emergency braking activated."),
)

TAXONOMY: dict[str, LabelSpec] = {spec.name: spec for spec in _RAW_SPECS}
ALL_LABELS: tuple[str, ...] = tuple(spec.name for spec in _RAW_SPECS)
LABELS_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    cat: tuple(spec.name for spec in _RAW_SPECS if spec.category == cat)
    for cat in CATEGORIES
}
HUD_SHORT_LABELS: dict[str, str] = {spec.name: spec.hud_short for spec in _RAW_SPECS}


def get_label_spec(label: str) -> LabelSpec:
    """Return the :class:`LabelSpec` for ``label``, raising ``KeyError`` if unknown."""
    if label not in TAXONOMY:
        raise KeyError(f"unknown RL mistake label: {label!r}")
    return TAXONOMY[label]


def hud_short_label(label: str) -> str:
    """Return the concise ASCII HUD short label for ``label``."""
    return get_label_spec(label).hud_short


def max_severity(severities: Iterable[str]) -> str:
    """Return the worst severity across ``severities`` (defaults to ``'good'``)."""
    worst = "good"
    worst_rank = 0
    for sev in severities:
        rank = SEVERITY_RANK.get(sev)
        if rank is None:
            raise ValueError(f"unknown severity: {sev!r}")
        if rank > worst_rank:
            worst = sev
            worst_rank = rank
    return worst


def make_event_id(clip_id: str, index: int) -> str:
    """Build a deterministic namespaced event ID ``<clip_id>_ev_0000``."""
    if not isinstance(index, int) or isinstance(index, bool) or index < 0:
        raise ValueError(f"event index must be a non-negative int, got {index!r}")
    clean = str(clip_id).strip()
    if not clean:
        clean = "unknown_clip"
    return f"{clean}_ev_{index:04d}"


# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaxonomyThresholds:
    """Deterministic classification thresholds for all 39 mistake labels."""

    # Lateral
    default_lane_width_m: float = 3.6
    lane_drift_m: float = 0.45
    lane_cross_margin_m: float = 0.0
    off_road_margin_m: float = 0.35

    # Turning / curvature
    turn_min_speed_mps: float = 2.0
    turn_min_curvature_inv_m: float = 0.015
    turn_min_steer: float = 0.12
    turn_min_expected_yaw_rad_s: float = 0.15
    understeer_yaw_ratio: float = 0.60
    oversteer_yaw_ratio: float = 1.45
    oversteer_min_yaw_rad_s: float = 0.25
    cut_corner_offset_m: float = 0.50
    wide_turn_offset_m: float = 0.50
    wrong_turn_steer_min: float = 0.15

    # Longitudinal / lead-car
    stopped_lead_speed_mps: float = 1.0
    stopped_car_min_ego_speed_mps: float = 1.0
    stopped_car_overshoot_gap_m: float = 4.0
    comfortable_decel_mps2: float = 4.5
    late_braking_ttc_s: float = 2.0
    late_braking_decel_mps2: float = -3.5
    late_braking_unbraked_ttc_s: float = 1.5
    tailgating_min_speed_mps: float = 5.0
    tailgating_time_headway_s: float = 1.0
    cut_in_late_yield_ttc_s: float = 2.5
    cut_in_min_brake: float = 0.25
    phantom_brake_min_speed_mps: float = 3.0
    phantom_brake_decel_mps2: float = -3.0
    phantom_brake_min_pedal: float = 0.25
    phantom_brake_clear_dist_m: float = 40.0
    phantom_brake_signal_dist_m: float = 35.0
    unnecessary_hard_brake_decel_mps2: float = -5.5
    unnecessary_hard_brake_safe_ttc_s: float = 4.0
    harsh_accel_mps2: float = 4.0
    speeding_margin_mps: float = 3.0
    too_slow_min_limit_mps: float = 8.0
    too_slow_ratio: float = 0.55
    longitudinal_jerk_mps3: float = 6.0

    # Intersection / signal / route
    stop_sign_overshoot_m: float = 0.5
    stop_sign_rolling_window_m: float = 3.0
    stop_sign_rolling_min_speed_mps: float = 1.0
    stop_sign_rolling_max_speed_mps: float = 6.0
    red_light_min_speed_mps: float = 1.0
    red_light_past_window_m: float = -10.0
    missed_route_turn_dist_m: float = 5.0

    # Stability / safety
    harsh_steer_min_speed_mps: float = 2.0
    harsh_steer_rate_per_s: float = 2.5
    oscillation_window_s: float = 2.0
    oscillation_min_reversals: int = 3
    oscillation_min_step: float = 0.12
    spinout_min_speed_mps: float = 3.0
    spinout_yaw_rate_rad_s: float = 1.2
    spinout_slip_rad: float = 0.45
    collision_damage_delta: float = 0.005


DEFAULT_THRESHOLDS = TaxonomyThresholds()


# ---------------------------------------------------------------------------
# Numeric helpers & nested lane_gt extraction
# ---------------------------------------------------------------------------


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _bool_or_none(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    return None


@dataclass(frozen=True)
class LaneGeometry:
    """Lane geometry decoded from ``gt_row["tech"]["lane_gt"]`` or scalars."""

    lane_offset_m: float | None = None
    lane_width_m: float | None = None
    heading_err_rad: float | None = None
    curvature_inv_m: float | None = None
    off_road: bool | None = None
    center_x_5m: float | None = None
    left_x_5m: float | None = None
    right_x_5m: float | None = None
    valid_lookaheads: int = 0


def _unwrap_tech_dict(gt_row: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if not isinstance(gt_row, Mapping):
        return None
    nested = gt_row.get("tech")
    if isinstance(nested, Mapping):
        return nested
    return gt_row


def _estimate_curvature_from_centers(
    ys: Sequence[float],
    xs: Sequence[float],
) -> float | None:
    """Estimate signed road curvature (1/m; + left, - right) from ego-frame (y, x)."""
    if len(ys) < 3 or len(xs) < 3:
        return None
    y_arr = np.asarray(ys, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64)
    if not (np.all(np.isfinite(y_arr)) and np.all(np.isfinite(x_arr))):
        return None
    if float(np.max(y_arr) - np.min(y_arr)) < 1.0:
        return None
    # Fit x(y) = a*y^2 + b*y + c; in ego frame (+x right, +y forward),
    # a left curve bends toward -x so x'' = 2*a < 0 => kappa = -2*a / (1 + b^2)^1.5 > 0.
    coeffs = np.polyfit(y_arr, x_arr, deg=2)
    a, b = float(coeffs[0]), float(coeffs[1])
    denom = (1.0 + b * b) ** 1.5
    if not math.isfinite(denom) or denom <= 0.0:
        return None
    kappa = -(2.0 * a) / denom
    return kappa if math.isfinite(kappa) else None


def extract_lane_geometry(
    gt_row: Mapping[str, Any] | None,
    *,
    fallback_lane_width_m: float | None = None,
) -> LaneGeometry:
    """Extract ego lane offset, width, heading error, and curvature.

    Supports both nested ``gt_row["tech"]["lane_gt"]`` (as recorded in
    ``gt.jsonl``) and flat ``{"lane_gt": ..., "lane_gt_valid": ...}`` dicts.
    Invalid or non-finite slots are ignored rather than treated as 0.
    """
    tech = _unwrap_tech_dict(gt_row)
    if tech is None:
        return LaneGeometry(lane_width_m=_finite_float(fallback_lane_width_m))

    off_road = _bool_or_none(tech.get("off_road"))
    heading_err = _finite_float(tech.get("heading_err_rad"))
    explicit_offset = _finite_float(tech.get("lane_offset_m"))
    explicit_width = _finite_float(tech.get("lane_width_m"))
    explicit_curv = _finite_float(tech.get("curvature_inv_m"))

    raw_gt = tech.get("lane_gt")
    raw_valid = tech.get("lane_gt_valid")
    raw_ys = tech.get("gt_lookahead_m")
    lookaheads = DEFAULT_LOOKAHEADS_M
    if isinstance(raw_ys, Sequence) and not isinstance(raw_ys, (str, bytes)) and len(raw_ys) >= 4:
        parsed_ys = [_finite_float(v) for v in raw_ys[:4]]
        if all(v is not None and v > 0.0 for v in parsed_ys):
            lookaheads = tuple(float(v) for v in parsed_ys)  # type: ignore[arg-type]

    center_x_5m: float | None = None
    left_x_5m: float | None = None
    right_x_5m: float | None = None
    valid_ys: list[float] = []
    valid_xs: list[float] = []
    lane_width_m = explicit_width if (explicit_width is not None and explicit_width > 0.0) else None

    if isinstance(raw_gt, Sequence) and not isinstance(raw_gt, (str, bytes)) and len(raw_gt) >= 12:
        has_mask = (
            isinstance(raw_valid, Sequence)
            and not isinstance(raw_valid, (str, bytes))
            and len(raw_valid) >= 12
        )

        def _slot(idx: int) -> float | None:
            if idx >= len(raw_gt):
                return None
            if has_mask:
                mv = _finite_float(raw_valid[idx]) if idx < len(raw_valid) else None
                if mv is None or mv <= 0.0:
                    return None
            return _finite_float(raw_gt[idx])

        for k, y_m in enumerate(lookaheads):
            cx = _slot(3 * k)
            if cx is not None:
                valid_ys.append(y_m)
                valid_xs.append(cx)
                if k == 0:
                    center_x_5m = cx
        left_x_5m = _slot(1)
        right_x_5m = _slot(2)
        if lane_width_m is None and left_x_5m is not None and right_x_5m is not None:
            w = right_x_5m - left_x_5m
            if w > 0.5:
                lane_width_m = w
        if heading_err is None and len(raw_gt) >= 13:
            heading_err = _slot(12)

    if lane_width_m is None:
        fw = _finite_float(fallback_lane_width_m)
        if fw is not None and fw > 0.5:
            lane_width_m = fw

    lane_offset_m = explicit_offset
    if lane_offset_m is None and center_x_5m is not None:
        if heading_err is not None:
            # Inverse of ego_center_x(offset, h, y) = -offset + y * sin(h).
            lane_offset_m = -(center_x_5m - lookaheads[0] * math.sin(heading_err))
        elif len(valid_ys) >= 2 and valid_ys[1] > valid_ys[0]:
            # Linear extrapolation back to y = 0 m from the first two lookaheads.
            slope = (valid_xs[1] - valid_xs[0]) / (valid_ys[1] - valid_ys[0])
            c0 = valid_xs[0] - slope * valid_ys[0]
            lane_offset_m = -c0
        else:
            lane_offset_m = -center_x_5m

    curvature = explicit_curv
    if curvature is None and len(valid_ys) >= 3:
        curvature = _estimate_curvature_from_centers(valid_ys, valid_xs)

    return LaneGeometry(
        lane_offset_m=lane_offset_m,
        lane_width_m=lane_width_m,
        heading_err_rad=heading_err,
        curvature_inv_m=curvature,
        off_road=off_road,
        center_x_5m=center_x_5m,
        left_x_5m=left_x_5m,
        right_x_5m=right_x_5m,
        valid_lookaheads=len(valid_ys),
    )


# ---------------------------------------------------------------------------
# Frame observation & extraction from real clip rows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameObservation:
    """Normalized per-frame inputs to the deterministic mistake classifier."""

    frame_idx: int = 0
    timestamp_s: float = 0.0
    dt_s: float | None = None
    sim_t_s: float | None = None

    # Ego kinematics
    speed_mps: float | None = None
    yaw_rate_rad_s: float | None = None
    slip_angle_rad: float | None = None
    a_lon_mps2: float | None = None
    a_lat_mps2: float | None = None
    jerk_lon_mps3: float | None = None

    # Controls
    steer: float | None = None  # BeamNG normalized: - left, + right
    steer_rate_per_s: float | None = None
    throttle: float | None = None
    brake: float | None = None

    # Lane & road geometry
    lane_offset_m: float | None = None  # + right, - left
    lane_width_m: float | None = None
    heading_err_rad: float | None = None
    curvature_inv_m: float | None = None  # + left, - right
    off_road: bool | None = None
    speed_limit_mps: float | None = None

    # Lead vehicle & cut-in
    lead_dist_m: float | None = None  # longitudinal gap ahead (>0)
    lead_speed_mps: float | None = None
    lead_rel_speed_mps: float | None = None  # ego_speed - lead_speed (>0 closing)
    lead_ttc_s: float | None = None
    cut_in_active: bool = False
    predicted_stop_overshoot_m: float | None = None

    # Signals & route
    stop_sign_dist_m: float | None = None  # signed: >0 ahead, <0 passed
    stop_sign_stopped_before: bool = False
    red_light_dist_m: float | None = None  # signed: >0 ahead, <0 passed
    red_light_active: bool = False
    required_turn_dir: str | None = None  # "left", "right", or None
    missed_route_turn: bool = False
    route_turn_overshoot_m: float | None = None
    wrong_lane_for_turn: bool = False

    # Safety & collisions
    damage: float | None = None
    damage_delta: float | None = None
    collision_side: str | None = None  # "front", "left", "right", "rear"
    aeb_active: bool = False


def _ego_basis_xy(ego: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    d = ego.get("dir")
    if not isinstance(d, Sequence) or len(d) < 2:
        return None
    fx = _finite_float(d[0])
    fy = _finite_float(d[1])
    if fx is None or fy is None:
        return None
    norm = math.hypot(fx, fy)
    if norm < 1e-6:
        return None
    fx /= norm
    fy /= norm
    # Right-handed Z-up: forward=(fx, fy), right=(fy, -fx).
    return fx, fy, fy, -fx


def _extract_lead_and_collision(
    ego: Mapping[str, Any],
    traffic: Any,
    *,
    lane_width_m: float,
    prev_traffic_by_id: Mapping[Any, tuple[float, float]] | None = None,
) -> tuple[float | None, float | None, float | None, float | None, bool, str | None, dict[Any, tuple[float, float]]]:
    """Project traffic vehicles into ego frame for lead-car, cut-in, and contact side."""
    basis = _ego_basis_xy(ego)
    pos = ego.get("pos")
    ego_speed = _finite_float(ego.get("speed_mps")) or 0.0
    curr_map: dict[Any, tuple[float, float]] = {}
    if basis is None or not isinstance(pos, Sequence) or len(pos) < 2 or not isinstance(traffic, Sequence):
        return None, None, None, None, False, None, curr_map

    ex = _finite_float(pos[0])
    ey = _finite_float(pos[1])
    if ex is None or ey is None:
        return None, None, None, None, False, None, curr_map

    fx, fy, rx, ry = basis
    corridor_half = max(1.6, 0.55 * lane_width_m)

    best_gap: float | None = None
    best_lead_speed: float | None = None
    best_rel_speed: float | None = None
    cut_in_active = False
    closest_contact_dist = float("inf")
    contact_side: str | None = None

    for tv in traffic:
        if not isinstance(tv, Mapping):
            continue
        tpos = tv.get("pos")
        if not isinstance(tpos, Sequence) or len(tpos) < 2:
            continue
        tx = _finite_float(tpos[0])
        ty = _finite_float(tpos[1])
        if tx is None or ty is None:
            continue
        dx = tx - ex
        dy = ty - ey
        lon = dx * fx + dy * fy
        lat = dx * rx + dy * ry
        tid = tv.get("id", tv.get("name"))
        if tid is not None:
            curr_map[tid] = (lon, lat)

        tlen = _finite_float(tv.get("length_m")) or 4.5
        twid = _finite_float(tv.get("width_m")) or 2.0
        gap = lon - 0.5 * tlen - 2.25  # approximate bumper-to-bumper gap

        # Track closest nearby vehicle to attribute damage-delta collision side.
        dist = math.hypot(lon, lat)
        if dist < closest_contact_dist and dist < max(6.5, tlen + 2.5):
            closest_contact_dist = dist
            if abs(lat) > abs(lon) * 0.8 and abs(lat) <= twid + 2.0:
                contact_side = "right" if lat > 0.0 else "left"
            else:
                contact_side = "front" if lon >= 0.0 else "rear"

        if lon > 0.0 and abs(lat) <= corridor_half:
            tvel = tv.get("vel")
            t_lon_v = 0.0
            if isinstance(tvel, Sequence) and len(tvel) >= 2:
                vx = _finite_float(tvel[0]) or 0.0
                vy = _finite_float(tvel[1]) or 0.0
                t_lon_v = vx * fx + vy * fy
            bumper_gap = max(0.0, gap)
            if best_gap is None or bumper_gap < best_gap:
                best_gap = bumper_gap
                best_lead_speed = max(0.0, t_lon_v)
                best_rel_speed = ego_speed - t_lon_v
            if prev_traffic_by_id is not None and tid in prev_traffic_by_id:
                _, prev_lat = prev_traffic_by_id[tid]
                if abs(prev_lat) > corridor_half and abs(lat) <= corridor_half and bumper_gap < 35.0:
                    cut_in_active = True

    ttc: float | None = None
    if best_gap is not None and best_rel_speed is not None and best_rel_speed > 0.1:
        ttc = best_gap / best_rel_speed

    return best_gap, best_lead_speed, best_rel_speed, ttc, cut_in_active, contact_side, curr_map


def _extract_nearest_signals(
    ego: Mapping[str, Any],
    signal_row: Mapping[str, Any] | None,
) -> tuple[float | None, float | None, bool]:
    """Project nearby stop signs and red traffic lights into ego longitudinal distance."""
    if not isinstance(signal_row, Mapping):
        return None, None, False
    signals = signal_row.get("signals")
    if not isinstance(signals, Mapping):
        return None, None, False
    basis = _ego_basis_xy(ego)
    pos = ego.get("pos")
    if basis is None or not isinstance(pos, Sequence) or len(pos) < 2:
        return None, None, False
    ex = _finite_float(pos[0])
    ey = _finite_float(pos[1])
    if ex is None or ey is None:
        return None, None, False
    fx, fy, rx, ry = basis

    best_stop: float | None = None
    best_red: float | None = None
    red_active = False

    for _ctrl, junctions in signals.items():
        if not isinstance(junctions, Mapping):
            continue
        for _jname, items in junctions.items():
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
                continue
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                spos = item.get("pos")
                if not isinstance(spos, Mapping):
                    continue
                sx = _finite_float(spos.get("x"))
                sy = _finite_float(spos.get("y"))
                if sx is None or sy is None:
                    continue
                dx = sx - ex
                dy = sy - ey
                lon = dx * fx + dy * fy
                lat = dx * rx + dy * ry
                if abs(lat) > 6.0 or lon < -10.0 or lon > 60.0:
                    continue
                state = str(item.get("state") or "").lower()
                inst = str(item.get("instance") or "").lower()
                if "stop" in state or "stop" in inst:
                    if best_stop is None or abs(lon) < abs(best_stop):
                        best_stop = lon
                elif "red" in state:
                    if best_red is None or abs(lon) < abs(best_red):
                        best_red = lon
                        red_active = True

    return best_stop, best_red, red_active


def extract_frame_observation(
    state_row: Mapping[str, Any],
    gt_row: Mapping[str, Any] | None = None,
    signal_row: Mapping[str, Any] | None = None,
    *,
    prev_obs: FrameObservation | None = None,
    prev_traffic_by_id: Mapping[Any, tuple[float, float]] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[FrameObservation, dict[Any, tuple[float, float]]]:
    """Build a :class:`FrameObservation` from raw GVD clip rows.

    Returns ``(observation, current_traffic_map)`` so callers processing a
    sequence can pass ``current_traffic_map`` into the next frame for cut-in
    detection.
    """
    ego = state_row.get("ego") if isinstance(state_row.get("ego"), Mapping) else {}
    wheel = state_row.get("wheel") if isinstance(state_row.get("wheel"), Mapping) else {}
    pedals = state_row.get("pedals") if isinstance(state_row.get("pedals"), Mapping) else {}
    road = state_row.get("road") if isinstance(state_row.get("road"), Mapping) else {}
    ai_cmd = state_row.get("ai_cmd") if isinstance(state_row.get("ai_cmd"), Mapping) else {}
    imu = state_row.get("imu") if isinstance(state_row.get("imu"), Mapping) else {}
    ext = extra if isinstance(extra, Mapping) else {}

    frame_idx = int(state_row.get("i", (prev_obs.frame_idx + 1) if prev_obs is not None else 0))
    ts = _finite_float(state_row.get("t"))
    if ts is None:
        ts = 0.0 if prev_obs is None else prev_obs.timestamp_s

    sim_t = _finite_float(ego.get("sim_t"))
    dt_s: float | None = None
    if sim_t is not None and prev_obs is not None and prev_obs.sim_t_s is not None:
        delta_sim = sim_t - prev_obs.sim_t_s
        if delta_sim > 1e-4:
            dt_s = delta_sim
    if dt_s is None:
        dt_s = _finite_float(state_row.get("dt_s"))
    if dt_s is None and prev_obs is not None:
        delta_t = ts - prev_obs.timestamp_s
        if delta_t > 1e-4:
            dt_s = delta_t
    if dt_s is not None and dt_s <= 1e-4:
        dt_s = None

    speed = _finite_float(ego.get("speed_mps"))
    yaw_rate = _finite_float(ego.get("yaw_rate"))
    steer = _finite_float(wheel.get("steer"))
    throttle = _finite_float(pedals.get("throttle"))
    brake = _finite_float(pedals.get("brake"))
    damage = _finite_float(ego.get("damage"))

    # Slip angle from ego heading vs velocity vector when moving.
    slip_angle: float | None = None
    edir = ego.get("dir")
    evel = ego.get("vel")
    if (
        speed is not None
        and speed >= 2.0
        and isinstance(edir, Sequence)
        and len(edir) >= 2
        and isinstance(evel, Sequence)
        and len(evel) >= 2
    ):
        dx = _finite_float(edir[0])
        dy = _finite_float(edir[1])
        vx = _finite_float(evel[0])
        vy = _finite_float(evel[1])
        if dx is not None and dy is not None and vx is not None and vy is not None:
            if math.hypot(dx, dy) > 1e-4 and math.hypot(vx, vy) > 1.0:
                h_car = math.atan2(dy, dx)
                h_vel = math.atan2(vy, vx)
                slip_angle = math.atan2(math.sin(h_vel - h_car), math.cos(h_vel - h_car))

    # Longitudinal accel, jerk, steer rate, damage delta from consecutive frames.
    a_lon: float | None = _finite_float(ext.get("a_lon_mps2"))
    if a_lon is None and prev_obs is not None and dt_s is not None:
        if speed is not None and prev_obs.speed_mps is not None:
            a_lon = (speed - prev_obs.speed_mps) / dt_s

    a_lat = _finite_float(ext.get("a_lat_mps2"))
    if a_lat is None:
        g_sm = imu.get("g_smoothed") if isinstance(imu.get("g_smoothed"), Mapping) else {}
        a_lat = _finite_float(g_sm.get("x"))
        if a_lat is None and speed is not None and yaw_rate is not None:
            # Left turn (+yaw_rate) produces leftward (-a_lat) centripetal accel.
            a_lat = -speed * yaw_rate

    jerk_lon = _finite_float(ext.get("jerk_lon_mps3"))
    if jerk_lon is None and prev_obs is not None and dt_s is not None:
        if a_lon is not None and prev_obs.a_lon_mps2 is not None:
            jerk_lon = (a_lon - prev_obs.a_lon_mps2) / dt_s

    steer_rate = _finite_float(ext.get("steer_rate_per_s"))
    if steer_rate is None and prev_obs is not None and dt_s is not None:
        if steer is not None and prev_obs.steer is not None:
            steer_rate = (steer - prev_obs.steer) / dt_s

    damage_delta = _finite_float(ext.get("damage_delta"))
    if damage_delta is None and prev_obs is not None and damage is not None and prev_obs.damage is not None:
        damage_delta = max(0.0, damage - prev_obs.damage)

    # Lane geometry (supports nested gt_row["tech"]["lane_gt"] and fallback state_row["tech"]).
    gt_source = gt_row if gt_row is not None else (state_row if isinstance(state_row.get("tech"), Mapping) else None)
    road_lane_w = _finite_float(road.get("lane_width_m"))
    lane_geom = extract_lane_geometry(gt_source, fallback_lane_width_m=road_lane_w)
    effective_lane_w = lane_geom.lane_width_m or road_lane_w or DEFAULT_THRESHOLDS.default_lane_width_m

    speed_limit = _finite_float(ext.get("speed_limit_mps"))
    if speed_limit is None:
        speed_limit = _finite_float(road.get("speed_limit_mps"))
    if speed_limit is None and str(ai_cmd.get("speed_mode") or "").lower() == "limit":
        speed_limit = _finite_float(ai_cmd.get("set_speed_mps"))

    (
        lead_dist,
        lead_speed,
        lead_rel,
        lead_ttc,
        cut_in_detected,
        contact_side,
        curr_traffic_map,
    ) = _extract_lead_and_collision(
        ego,
        state_row.get("traffic"),
        lane_width_m=effective_lane_w,
        prev_traffic_by_id=prev_traffic_by_id,
    )

    stop_dist, red_dist, red_active = _extract_nearest_signals(ego, signal_row)

    obs = FrameObservation(
        frame_idx=frame_idx,
        timestamp_s=ts,
        dt_s=dt_s,
        sim_t_s=sim_t,
        speed_mps=speed,
        yaw_rate_rad_s=yaw_rate,
        slip_angle_rad=_finite_float(ext.get("slip_angle_rad")) if ext.get("slip_angle_rad") is not None else slip_angle,
        a_lon_mps2=a_lon,
        a_lat_mps2=a_lat,
        jerk_lon_mps3=jerk_lon,
        steer=steer,
        steer_rate_per_s=steer_rate,
        throttle=throttle,
        brake=brake,
        lane_offset_m=_finite_float(ext.get("lane_offset_m")) if ext.get("lane_offset_m") is not None else lane_geom.lane_offset_m,
        lane_width_m=lane_geom.lane_width_m,
        heading_err_rad=lane_geom.heading_err_rad,
        curvature_inv_m=_finite_float(ext.get("curvature_inv_m")) if ext.get("curvature_inv_m") is not None else lane_geom.curvature_inv_m,
        off_road=_bool_or_none(ext.get("off_road")) if ext.get("off_road") is not None else lane_geom.off_road,
        speed_limit_mps=speed_limit,
        lead_dist_m=_finite_float(ext.get("lead_dist_m")) if ext.get("lead_dist_m") is not None else lead_dist,
        lead_speed_mps=_finite_float(ext.get("lead_speed_mps")) if ext.get("lead_speed_mps") is not None else lead_speed,
        lead_rel_speed_mps=_finite_float(ext.get("lead_rel_speed_mps")) if ext.get("lead_rel_speed_mps") is not None else lead_rel,
        lead_ttc_s=_finite_float(ext.get("lead_ttc_s")) if ext.get("lead_ttc_s") is not None else lead_ttc,
        cut_in_active=bool(ext.get("cut_in_active", cut_in_detected)),
        predicted_stop_overshoot_m=_finite_float(ext.get("predicted_stop_overshoot_m")),
        stop_sign_dist_m=_finite_float(ext.get("stop_sign_dist_m")) if ext.get("stop_sign_dist_m") is not None else stop_dist,
        stop_sign_stopped_before=bool(ext.get("stop_sign_stopped_before", False)),
        red_light_dist_m=_finite_float(ext.get("red_light_dist_m")) if ext.get("red_light_dist_m") is not None else red_dist,
        red_light_active=bool(ext.get("red_light_active", red_active)),
        required_turn_dir=ext.get("required_turn_dir"),
        missed_route_turn=bool(ext.get("missed_route_turn", False)),
        route_turn_overshoot_m=_finite_float(ext.get("route_turn_overshoot_m")),
        wrong_lane_for_turn=bool(ext.get("wrong_lane_for_turn", False)),
        damage=damage,
        damage_delta=damage_delta,
        collision_side=ext.get("collision_side") or contact_side,
        aeb_active=bool(ext.get("aeb_active", False)),
    )
    return obs, curr_traffic_map


# ---------------------------------------------------------------------------
# Deterministic classifier
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameClassification:
    """Deterministic classification output for one frame."""

    frame_idx: int
    timestamp_s: float
    labels: tuple[str, ...]
    severity: str
    hud_labels: tuple[str, ...]
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MistakeEvent:
    """Contiguous mistake span with a namespaced ID ``<clip_id>_ev_0000``."""

    event_id: str
    clip_id: str
    label: str
    category: str
    severity: str
    direction: str
    hud_short: str
    start_frame: int
    end_frame: int
    start_t: float
    end_t: float
    peak_value: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "clip_id": self.clip_id,
            "label": self.label,
            "category": self.category,
            "severity": self.severity,
            "direction": self.direction,
            "hud_short": self.hud_short,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_t": self.start_t,
            "end_t": self.end_t,
            "peak_value": self.peak_value,
        }


@dataclass(frozen=True)
class ClipClassification:
    """Full sequence/clip classification summary."""

    clip_id: str
    frame_count: int
    worst_severity: str
    frames: tuple[FrameClassification, ...]
    events: tuple[MistakeEvent, ...]
    label_counts: dict[str, int]
    category_counts: dict[str, int]
    severity_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "frame_count": self.frame_count,
            "worst_severity": self.worst_severity,
            "event_count": len(self.events),
            "label_counts": dict(self.label_counts),
            "category_counts": dict(self.category_counts),
            "severity_counts": dict(self.severity_counts),
            "events": [ev.to_dict() for ev in self.events],
        }


def _count_steer_reversals(
    history: Sequence[FrameObservation],
    current: FrameObservation,
    *,
    window_s: float,
    min_step: float,
) -> int:
    """Count sign reversals in steering deltas over the trailing ``window_s``."""
    pts: list[float] = []
    t_min = current.timestamp_s - window_s
    for item in history:
        if item.timestamp_s >= t_min and item.steer is not None and math.isfinite(item.steer):
            pts.append(item.steer)
    if current.steer is not None and math.isfinite(current.steer):
        pts.append(current.steer)
    if len(pts) < 4:
        return 0
    reversals = 0
    last_dir = 0
    anchor = pts[0]
    for s in pts[1:]:
        diff = s - anchor
        if abs(diff) >= min_step:
            cur_dir = 1 if diff > 0.0 else -1
            if last_dir != 0 and cur_dir != last_dir:
                reversals += 1
            last_dir = cur_dir
            anchor = s
    return reversals


def _resolve_ttc(obs: FrameObservation) -> float | None:
    if obs.lead_ttc_s is not None and math.isfinite(obs.lead_ttc_s) and obs.lead_ttc_s >= 0.0:
        return obs.lead_ttc_s
    if obs.lead_dist_m is not None and obs.lead_dist_m >= 0.0:
        rel = obs.lead_rel_speed_mps
        if rel is None and obs.speed_mps is not None and obs.lead_speed_mps is not None:
            rel = obs.speed_mps - obs.lead_speed_mps
        if rel is not None and math.isfinite(rel) and rel > 0.1:
            return obs.lead_dist_m / rel
    return None


def classify_frame(
    obs: FrameObservation,
    *,
    thresholds: TaxonomyThresholds = DEFAULT_THRESHOLDS,
    history: Sequence[FrameObservation] = (),
) -> FrameClassification:
    """Deterministically classify a single :class:`FrameObservation`."""
    th = thresholds
    found: list[str] = []
    label_peaks: dict[str, float] = {}

    def _add(label: str, peak: float | None = None) -> None:
        if label not in found:
            found.append(label)
        if peak is not None and math.isfinite(peak):
            prev = label_peaks.get(label)
            if prev is None or abs(peak) > abs(prev):
                label_peaks[label] = peak

    speed = _finite_float(obs.speed_mps)
    yaw_rate = _finite_float(obs.yaw_rate_rad_s)
    steer = _finite_float(obs.steer)
    steer_rate = _finite_float(obs.steer_rate_per_s)
    brake = _finite_float(obs.brake)
    a_lon = _finite_float(obs.a_lon_mps2)
    jerk_lon = _finite_float(obs.jerk_lon_mps3)
    lat_off = _finite_float(obs.lane_offset_m)
    lane_w = _finite_float(obs.lane_width_m) or th.default_lane_width_m
    if lane_w <= 0.5:
        lane_w = th.default_lane_width_m
    half_w = 0.5 * lane_w
    curv = _finite_float(obs.curvature_inv_m)
    ttc = _resolve_ttc(obs)

    # ------------------------------------------------------------------
    # 1. Lateral (6 labels)
    # ------------------------------------------------------------------
    if obs.off_road is True:
        # Determine side from lane_offset_m, else heading_err_rad, else steer.
        if lat_off is not None and lat_off != 0.0:
            side = "right" if lat_off > 0.0 else "left"
        elif obs.heading_err_rad is not None and math.isfinite(obs.heading_err_rad) and obs.heading_err_rad != 0.0:
            side = "left" if obs.heading_err_rad > 0.0 else "right"
        elif steer is not None and steer != 0.0:
            side = "right" if steer > 0.0 else "left"
        else:
            side = "right"
        _add(f"off_road_{side}", lat_off)
    elif lat_off is not None:
        abs_off = abs(lat_off)
        if abs_off >= half_w + th.off_road_margin_m:
            _add("off_road_right" if lat_off > 0.0 else "off_road_left", lat_off)
        elif abs_off >= half_w - th.lane_cross_margin_m:
            _add("crossed_shoulder_right" if lat_off > 0.0 else "crossed_centerline_left", lat_off)
        elif abs_off >= th.lane_drift_m:
            _add("lane_drift_right" if lat_off > 0.0 else "lane_drift_left", lat_off)

    # ------------------------------------------------------------------
    # 2. Turning / curvature (9 labels)
    # ------------------------------------------------------------------
    req_dir = obs.required_turn_dir.lower() if isinstance(obs.required_turn_dir, str) else None
    if req_dir not in ("left", "right"):
        req_dir = None

    if speed is not None and speed >= th.turn_min_speed_mps:
        # Wrong turn direction: commanded turn vs actual steer (BeamNG: - left, + right)
        if req_dir is not None and steer is not None:
            if req_dir == "left" and steer >= th.wrong_turn_steer_min:
                _add("wrong_turn_direction", steer)
            elif req_dir == "right" and steer <= -th.wrong_turn_steer_min:
                _add("wrong_turn_direction", steer)
        elif curv is not None and abs(curv) >= th.turn_min_curvature_inv_m and steer is not None:
            # Curve left (+curv) requires steer < 0; curve right (-curv) requires steer > 0.
            if curv > 0.0 and steer >= th.wrong_turn_steer_min:
                _add("wrong_turn_direction", steer)
            elif curv < 0.0 and steer <= -th.wrong_turn_steer_min:
                _add("wrong_turn_direction", steer)

        if curv is not None and abs(curv) >= th.turn_min_curvature_inv_m:
            turn_side = "left" if curv > 0.0 else "right"
            expected_yaw = speed * curv  # + left, - right
            # Understeer / oversteer require matching turn direction & meaningful expected yaw.
            if yaw_rate is not None and abs(expected_yaw) >= th.turn_min_expected_yaw_rad_s:
                # Project actual yaw along expected turn direction (+ = turning into curve).
                dir_sign = 1.0 if curv > 0.0 else -1.0
                actual_along = dir_sign * yaw_rate
                expected_mag = abs(expected_yaw)
                ratio = actual_along / expected_mag
                steering_into_turn = (
                    steer is None
                    or (turn_side == "left" and steer <= -th.turn_min_steer)
                    or (turn_side == "right" and steer >= th.turn_min_steer)
                )
                if steering_into_turn and ratio < th.understeer_yaw_ratio:
                    _add(f"understeer_{turn_side}", ratio)
                elif ratio > th.oversteer_yaw_ratio and abs(yaw_rate) >= th.oversteer_min_yaw_rad_s:
                    _add(f"oversteer_{turn_side}", ratio)

            # Cut corner (inside of curve) vs wide turn (outside of curve).
            if lat_off is not None:
                if turn_side == "left":
                    # Inside of left turn is LEFT (-lat_off); outside is RIGHT (+lat_off).
                    if lat_off <= -th.cut_corner_offset_m:
                        _add("cut_corner_left", lat_off)
                    elif lat_off >= th.wide_turn_offset_m:
                        _add("wide_turn_left", lat_off)
                else:
                    # Inside of right turn is RIGHT (+lat_off); outside is LEFT (-lat_off).
                    if lat_off >= th.cut_corner_offset_m:
                        _add("cut_corner_right", lat_off)
                    elif lat_off <= -th.wide_turn_offset_m:
                        _add("wide_turn_right", lat_off)

    # ------------------------------------------------------------------
    # 3. Longitudinal / lead-car (10 labels)
    # ------------------------------------------------------------------
    lead_dist = _finite_float(obs.lead_dist_m)
    lead_speed = _finite_float(obs.lead_speed_mps)
    stop_dist = _finite_float(obs.stop_sign_dist_m)
    red_dist = _finite_float(obs.red_light_dist_m)

    # Stopped car overshoot
    if obs.predicted_stop_overshoot_m is not None and obs.predicted_stop_overshoot_m > 0.0:
        _add("stopped_car_overshoot", obs.predicted_stop_overshoot_m)
    elif (
        lead_dist is not None
        and lead_speed is not None
        and lead_speed <= th.stopped_lead_speed_mps
        and speed is not None
        and speed >= th.stopped_car_min_ego_speed_mps
    ):
        stopping_dist = (speed * speed) / (2.0 * th.comfortable_decel_mps2)
        if lead_dist <= th.stopped_car_overshoot_gap_m or stopping_dist > lead_dist + 0.5:
            _add("stopped_car_overshoot", stopping_dist - lead_dist)

    # Cut-in late yield
    if obs.cut_in_active and ttc is not None and ttc <= th.cut_in_late_yield_ttc_s:
        if (brake is None or brake < th.cut_in_min_brake) or (a_lon is not None and a_lon <= th.late_braking_decel_mps2):
            _add("cut_in_late_yield", ttc)

    # Late braking for lead car
    if ttc is not None and 0.0 < ttc <= th.late_braking_ttc_s:
        hard_late = a_lon is not None and a_lon <= th.late_braking_decel_mps2
        unbraked_late = ttc <= th.late_braking_unbraked_ttc_s and (brake is None or brake < 0.25)
        if hard_late or unbraked_late:
            _add("late_braking_lead_car", ttc)

    # Tailgating lead car
    if (
        lead_dist is not None
        and lead_dist > 0.0
        and speed is not None
        and speed >= th.tailgating_min_speed_mps
    ):
        headway_s = lead_dist / speed
        if headway_s < th.tailgating_time_headway_s:
            _add("tailgating_lead_car", headway_s)

    # Phantom brake vs unnecessary hard brake
    has_lead_near = lead_dist is not None and lead_dist <= th.phantom_brake_clear_dist_m
    has_signal_near = (
        (stop_dist is not None and -2.0 <= stop_dist <= th.phantom_brake_signal_dist_m)
        or (obs.red_light_active and red_dist is not None and -2.0 <= red_dist <= th.phantom_brake_signal_dist_m)
    )
    has_sharp_curve = curv is not None and abs(curv) >= th.turn_min_curvature_inv_m
    is_braking = (a_lon is not None and a_lon <= th.phantom_brake_decel_mps2) or (
        brake is not None and brake >= th.phantom_brake_min_pedal
    )
    if (
        is_braking
        and speed is not None
        and speed >= th.phantom_brake_min_speed_mps
        and not has_lead_near
        and not has_signal_near
        and not has_sharp_curve
        and not obs.cut_in_active
        and not obs.aeb_active
    ):
        _add("phantom_brake", a_lon if a_lon is not None else -(brake or 0.0))

    if a_lon is not None and a_lon <= th.unnecessary_hard_brake_decel_mps2 and not obs.aeb_active:
        imminent = (
            (ttc is not None and ttc <= th.unnecessary_hard_brake_safe_ttc_s)
            or obs.cut_in_active
            or (stop_dist is not None and 0.0 <= stop_dist <= 15.0)
            or (obs.red_light_active and red_dist is not None and 0.0 <= red_dist <= 15.0)
        )
        if not imminent:
            _add("unnecessary_hard_brake", a_lon)

    # Harsh accel
    if a_lon is not None and a_lon >= th.harsh_accel_mps2:
        _add("harsh_accel", a_lon)

    # Speeding / too slow
    limit = _finite_float(obs.speed_limit_mps)
    if speed is not None and limit is not None and limit > 0.0:
        if speed > limit + th.speeding_margin_mps:
            _add("speeding_over_limit", speed - limit)
        elif (
            limit >= th.too_slow_min_limit_mps
            and speed < limit * th.too_slow_ratio
            and not has_lead_near
            and not has_signal_near
            and not has_sharp_curve
            and not obs.aeb_active
            and not (a_lon is not None and a_lon >= 0.8)
        ):
            _add("too_slow_impeding", limit - speed)

    # Longitudinal jerk
    if jerk_lon is not None and abs(jerk_lon) >= th.longitudinal_jerk_mps3:
        _add("longitudinal_jerk", jerk_lon)

    # ------------------------------------------------------------------
    # 4. Intersection / signal / route (5 labels)
    # ------------------------------------------------------------------
    if stop_dist is not None and speed is not None and not obs.stop_sign_stopped_before:
        if -10.0 <= stop_dist < -th.stop_sign_overshoot_m and speed >= th.stop_sign_rolling_min_speed_mps:
            _add("stop_sign_overshoot", stop_dist)
        elif (
            abs(stop_dist) <= th.stop_sign_rolling_window_m
            and th.stop_sign_rolling_min_speed_mps <= speed <= th.stop_sign_rolling_max_speed_mps
        ):
            _add("stop_sign_rolling", speed)

    if (
        obs.red_light_active
        and red_dist is not None
        and th.red_light_past_window_m <= red_dist <= 0.0
        and speed is not None
        and speed >= th.red_light_min_speed_mps
    ):
        _add("red_light_violation", red_dist)

    if obs.missed_route_turn or (
        obs.route_turn_overshoot_m is not None and obs.route_turn_overshoot_m >= th.missed_route_turn_dist_m
    ):
        _add("missed_route_turn", obs.route_turn_overshoot_m)

    if obs.wrong_lane_for_turn:
        _add("wrong_lane_for_turn", 1.0)

    # ------------------------------------------------------------------
    # 5. Stability / safety (9 labels)
    # ------------------------------------------------------------------
    if steer_rate is not None and speed is not None and speed >= th.harsh_steer_min_speed_mps:
        if steer_rate <= -th.harsh_steer_rate_per_s:
            _add("harsh_steer_left", steer_rate)
        elif steer_rate >= th.harsh_steer_rate_per_s:
            _add("harsh_steer_right", steer_rate)

    if history:
        reversals = _count_steer_reversals(
            history,
            obs,
            window_s=th.oscillation_window_s,
            min_step=th.oscillation_min_step,
        )
        if reversals >= th.oscillation_min_reversals:
            _add("steering_oscillation", float(reversals))

    slip = _finite_float(obs.slip_angle_rad)
    if speed is not None and speed >= th.spinout_min_speed_mps:
        if (yaw_rate is not None and abs(yaw_rate) >= th.spinout_yaw_rate_rad_s) or (
            slip is not None and abs(slip) >= th.spinout_slip_rad
        ):
            peak = yaw_rate if (yaw_rate is not None and abs(yaw_rate) >= th.spinout_yaw_rate_rad_s) else slip
            _add("spinout_yaw", peak)

    dmg_delta = _finite_float(obs.damage_delta)
    explicit_side = obs.collision_side.lower() if isinstance(obs.collision_side, str) else None
    if dmg_delta is not None and dmg_delta >= th.collision_damage_delta:
        side_map = {
            "front": "collision_front",
            "left": "collision_side_left",
            "right": "collision_side_right",
            "rear": "collision_rear",
        }
        _add(side_map.get(explicit_side or "front", "collision_front"), dmg_delta)

    if obs.aeb_active:
        _add("aeb_triggered", 1.0)

    # Sort labels deterministically by taxonomy order.
    order = {name: i for i, name in enumerate(ALL_LABELS)}
    sorted_labels = tuple(sorted(found, key=lambda n: order[n]))
    sev = max_severity(TAXONOMY[n].default_severity for n in sorted_labels) if sorted_labels else "good"
    hud = tuple(TAXONOMY[n].hud_short for n in sorted_labels)

    return FrameClassification(
        frame_idx=obs.frame_idx,
        timestamp_s=obs.timestamp_s,
        labels=sorted_labels,
        severity=sev,
        hud_labels=hud,
        metrics={
            "lane_offset_m": lat_off,
            "lane_width_m": lane_w,
            "curvature_inv_m": curv,
            "lead_ttc_s": ttc,
            "peaks": label_peaks,
        },
    )


def classify_sequence(
    clip_id: str,
    observations: Sequence[FrameObservation],
    *,
    thresholds: TaxonomyThresholds = DEFAULT_THRESHOLDS,
    merge_gap_frames: int = 1,
) -> ClipClassification:
    """Classify a full sequence of frames and emit namespaced :class:`MistakeEvent`s."""
    if merge_gap_frames < 0:
        raise ValueError(f"merge_gap_frames must be >= 0, got {merge_gap_frames}")

    frames: list[FrameClassification] = []
    history: list[FrameObservation] = []
    stopped_near_sign = False
    prev_stop_dist: float | None = None

    for obs in observations:
        # Track whether ego came to a stop near a stop sign before crossing it.
        eff_obs = obs
        if obs.stop_sign_dist_m is not None:
            # Reset memory when a new stop sign is approached (sign crossed from <=0 to >0
            # or distance jumped positively by >5m).
            if prev_stop_dist is not None and (
                (prev_stop_dist <= 0.0 and obs.stop_sign_dist_m > 0.0)
                or (obs.stop_sign_dist_m - prev_stop_dist > 5.0)
            ):
                stopped_near_sign = False
            if 0.0 <= obs.stop_sign_dist_m <= 5.0 and obs.speed_mps is not None and obs.speed_mps < 0.5:
                stopped_near_sign = True
            elif obs.stop_sign_dist_m > 15.0:
                stopped_near_sign = False
            if stopped_near_sign and not obs.stop_sign_stopped_before:
                eff_obs = FrameObservation(
                    **{**obs.__dict__, "stop_sign_stopped_before": True},
                )
            prev_stop_dist = obs.stop_sign_dist_m
        else:
            stopped_near_sign = False
            prev_stop_dist = None

        fc = classify_frame(eff_obs, thresholds=thresholds, history=history)
        frames.append(fc)
        history.append(eff_obs)
        # Keep history bounded to oscillation window + small buffer.
        cutoff = eff_obs.timestamp_s - (thresholds.oscillation_window_s + 1.0)
        while len(history) > 1 and history[0].timestamp_s < cutoff:
            history.pop(0)

    # Merge contiguous frames per label into MistakeEvent spans.
    open_spans: dict[str, dict[str, Any]] = {}
    closed_spans: list[dict[str, Any]] = []

    for fc in frames:
        peaks = fc.metrics.get("peaks") if isinstance(fc.metrics, Mapping) else {}
        active_now = set(fc.labels)
        for lbl in list(open_spans.keys()):
            span = open_spans[lbl]
            if lbl not in active_now and (fc.frame_idx - span["end_frame"]) > merge_gap_frames:
                closed_spans.append(open_spans.pop(lbl))

        for lbl in fc.labels:
            pk = peaks.get(lbl) if isinstance(peaks, Mapping) else None
            if lbl in open_spans and (fc.frame_idx - open_spans[lbl]["end_frame"]) <= (merge_gap_frames + 1):
                span = open_spans[lbl]
                span["end_frame"] = fc.frame_idx
                span["end_t"] = fc.timestamp_s
                if pk is not None and (span["peak_value"] is None or abs(pk) > abs(span["peak_value"])):
                    span["peak_value"] = pk
            else:
                if lbl in open_spans:
                    closed_spans.append(open_spans.pop(lbl))
                open_spans[lbl] = {
                    "label": lbl,
                    "start_frame": fc.frame_idx,
                    "end_frame": fc.frame_idx,
                    "start_t": fc.timestamp_s,
                    "end_t": fc.timestamp_s,
                    "peak_value": pk,
                }

    closed_spans.extend(open_spans.values())
    order = {name: i for i, name in enumerate(ALL_LABELS)}
    closed_spans.sort(key=lambda s: (s["start_frame"], order[s["label"]]))

    events: list[MistakeEvent] = []
    label_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {cat: 0 for cat in CATEGORIES}
    severity_counts: dict[str, int] = {sev: 0 for sev in SEVERITIES}

    for idx, span in enumerate(closed_spans):
        spec = TAXONOMY[span["label"]]
        ev = MistakeEvent(
            event_id=make_event_id(clip_id, idx),
            clip_id=clip_id,
            label=spec.name,
            category=spec.category,
            severity=spec.default_severity,
            direction=spec.direction,
            hud_short=spec.hud_short,
            start_frame=span["start_frame"],
            end_frame=span["end_frame"],
            start_t=span["start_t"],
            end_t=span["end_t"],
            peak_value=span["peak_value"],
        )
        events.append(ev)
        label_counts[spec.name] = label_counts.get(spec.name, 0) + 1
        category_counts[spec.category] += 1

    for fc in frames:
        severity_counts[fc.severity] += 1

    worst = max_severity(fc.severity for fc in frames) if frames else "good"
    return ClipClassification(
        clip_id=clip_id,
        frame_count=len(frames),
        worst_severity=worst,
        frames=tuple(frames),
        events=tuple(events),
        label_counts=label_counts,
        category_counts=category_counts,
        severity_counts=severity_counts,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows




def _state_row_time_s(row: Mapping[str, Any], fallback_idx: int) -> float:
    for key in ("sim_t", "sim_time_s", "t", "timestamp_s"):
        val = _finite_float(row.get(key))
        if val is not None:
            return val
    return float(fallback_idx) * 0.1


def _advance_traffic_snapshot(traffic: Sequence[Any], elapsed_s: float) -> list[Any]:
    """Advance each vehicle's world (x, y) position by velocity * elapsed_s."""
    out: list[Any] = []
    dt = elapsed_s if (math.isfinite(elapsed_s) and 0.0 <= elapsed_s <= 2.0) else 0.0
    for tv in traffic:
        if not isinstance(tv, Mapping):
            continue
        item = dict(tv)
        pos = tv.get("pos")
        vel = tv.get("vel")
        if (
            dt > 0.0
            and isinstance(pos, Sequence)
            and len(pos) >= 2
            and isinstance(vel, Sequence)
            and len(vel) >= 2
        ):
            px, py = _finite_float(pos[0]), _finite_float(pos[1])
            vx, vy = _finite_float(vel[0]), _finite_float(vel[1])
            if px is not None and py is not None and vx is not None and vy is not None:
                new_pos = list(pos)
                new_pos[0] = px + vx * dt
                new_pos[1] = py + vy * dt
                item["pos"] = new_pos
        out.append(item)
    return out


def carry_forward_sparse_traffic(
    states: Sequence[Mapping[str, Any]],
    *,
    max_stale_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Carry forward last logged traffic across empty ``traffic: []`` rows within ``max_stale_s``.

    BeamNG recordings such as clip015 log traffic sparsely (~1 in 3 rows). Carrying
    forward the last logged snapshot (advancing positions by velocity * dt) prevents
    false ``phantom_brake`` / ``unnecessary_hard_brake`` labels on intermediate rows.
    """
    out: list[dict[str, Any]] = []
    last_traffic: list[Any] | None = None
    last_t: float | None = None

    for idx, st in enumerate(states):
        row = dict(st)
        t_now = _state_row_time_s(row, idx)
        raw_traffic = row.get("traffic")
        if isinstance(raw_traffic, Sequence) and not isinstance(raw_traffic, (str, bytes)) and len(raw_traffic) > 0:
            last_traffic = list(raw_traffic)
            last_t = t_now
        elif (
            (
                raw_traffic is None
                or (
                    isinstance(raw_traffic, Sequence)
                    and not isinstance(raw_traffic, (str, bytes))
                    and len(raw_traffic) == 0
                )
            )
            and last_traffic is not None
            and last_t is not None
        ):
            elapsed = t_now - last_t
            if 0.0 <= elapsed <= max_stale_s:
                row["traffic"] = _advance_traffic_snapshot(last_traffic, elapsed)
        out.append(row)
    return out


def classify_clip_dir(
    clip_dir: str | Path,
    *,
    clip_id: str | None = None,
    thresholds: TaxonomyThresholds = DEFAULT_THRESHOLDS,
    merge_gap_frames: int = 1,
) -> ClipClassification:
    """Read-only classifier for a GVD clip directory (``state.jsonl`` + optional ``gt.jsonl`` / ``signals.jsonl``)."""
    root = Path(clip_dir)
    state_path = root / "state.jsonl"
    if not state_path.is_file():
        raise FileNotFoundError(f"missing state.jsonl in {root}")

    states = _read_jsonl(state_path)
    gt_path = root / "gt.jsonl"
    sig_path = root / "signals.jsonl"

    gt_by_i: dict[int, dict[str, Any]] = {}
    gt_list: list[dict[str, Any]] = []
    if gt_path.is_file():
        gt_list = _read_jsonl(gt_path)
        for pos, row in enumerate(gt_list):
            key = row.get("i", pos)
            if isinstance(key, int):
                gt_by_i[key] = row

    sig_list: list[dict[str, Any]] = _read_jsonl(sig_path) if sig_path.is_file() else []

    eff_states = carry_forward_sparse_traffic(states, max_stale_s=1.0)
    obs_list: list[FrameObservation] = []
    prev_obs: FrameObservation | None = None
    prev_traffic: dict[Any, tuple[float, float]] = {}

    for pos, st in enumerate(eff_states):
        idx = st.get("i", pos)
        gt_row = gt_by_i.get(idx) if isinstance(idx, int) else None
        if gt_row is None and pos < len(gt_list):
            gt_row = gt_list[pos]
        sig_row = sig_list[pos] if pos < len(sig_list) else None
        obs, prev_traffic = extract_frame_observation(
            st,
            gt_row=gt_row,
            signal_row=sig_row,
            prev_obs=prev_obs,
            prev_traffic_by_id=prev_traffic,
        )
        obs_list.append(obs)
        prev_obs = obs

    resolved_id = clip_id if clip_id is not None else root.name
    return classify_sequence(
        resolved_id,
        obs_list,
        thresholds=thresholds,
        merge_gap_frames=merge_gap_frames,
    )
