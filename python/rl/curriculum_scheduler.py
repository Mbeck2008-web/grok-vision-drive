"""Deterministic closed-loop RL curriculum scheduler and session auto-grader.

Ingests per-session mistake-label counts matching GVD's 39-label directional
taxonomy, computes recency-weighted failure rates per driving category,
adaptively ranks and samples procedural training scenarios with a guaranteed
exploration floor (preventing regression on mastered scenarios), and evaluates
graduation gates from seed BC through closed-loop RL tiers.

Pure stdlib + numpy only (torch-free, beamngpy-free, 0 VRAM, Windows-safe).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Canonical taxonomy, categories, scenarios, and RL tiers
# ---------------------------------------------------------------------------

CATEGORIES: tuple[str, ...] = (
    "lateral",
    "turning",
    "longitudinal",
    "intersection",
    "stability",
)

SEVERITIES: tuple[str, ...] = ("good", "non_ideal", "bad", "critical")
SEVERITY_RANK: dict[str, int] = {name: idx for idx, name in enumerate(SEVERITIES)}

SCENARIOS: tuple[str, ...] = (
    "cut_in",
    "stopped_car",
    "curve_speed",
    "intersection_turn",
    "lane_keep",
    "merge",
)

# Maps PR #390 procedural_scenarios.SCENARIO_TYPES onto canonical curriculum scenarios.
PROCEDURAL_SCENARIO_ALIASES: dict[str, str] = {
    "cut_in": "cut_in",
    "lead_hard_brake": "stopped_car",
    "stalled_obstacle": "stopped_car",
    "lane_merge": "merge",
    "sharp_curve": "curve_speed",
    "occlusion_reveal": "intersection_turn",
}


def normalize_scenario_name(name: str) -> str:
    """Normalize a canonical scenario or PR #390 procedural_scenarios type."""
    key = str(name)
    if key in SCENARIOS:
        return key
    return PROCEDURAL_SCENARIO_ALIASES.get(key, key)

RL_TIERS: tuple[str, ...] = (
    "seed_bc",
    "offline_dpo",
    "guided_rl",
    "closed_loop_rl",
    "graduated",
)

# Maps each of the 39 mistake labels -> (category, default_severity, target_scenarios).
LABEL_METADATA: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # Lateral (6)
    "lane_drift_left": ("lateral", "non_ideal", ("lane_keep", "merge")),
    "lane_drift_right": ("lateral", "non_ideal", ("lane_keep", "merge")),
    "crossed_centerline_left": ("lateral", "bad", ("lane_keep", "curve_speed")),
    "crossed_shoulder_right": ("lateral", "bad", ("lane_keep", "merge")),
    "off_road_left": ("lateral", "critical", ("lane_keep", "curve_speed")),
    "off_road_right": ("lateral", "critical", ("lane_keep", "curve_speed")),
    # Turning / curvature (9)
    "understeer_left": ("turning", "bad", ("curve_speed", "intersection_turn")),
    "understeer_right": ("turning", "bad", ("curve_speed", "intersection_turn")),
    "oversteer_left": ("turning", "bad", ("curve_speed", "intersection_turn")),
    "oversteer_right": ("turning", "bad", ("curve_speed", "intersection_turn")),
    "cut_corner_left": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
    "cut_corner_right": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
    "wide_turn_left": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
    "wide_turn_right": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
    "wrong_turn_direction": ("turning", "critical", ("intersection_turn", "curve_speed")),
    # Longitudinal / lead-car (10)
    "stopped_car_overshoot": ("longitudinal", "critical", ("stopped_car",)),
    "late_braking_lead_car": ("longitudinal", "bad", ("stopped_car", "cut_in")),
    "tailgating_lead_car": ("longitudinal", "non_ideal", ("stopped_car", "cut_in")),
    "cut_in_late_yield": ("longitudinal", "bad", ("cut_in", "merge")),
    "phantom_brake": ("longitudinal", "bad", ("lane_keep", "stopped_car")),
    "unnecessary_hard_brake": ("longitudinal", "non_ideal", ("stopped_car", "lane_keep")),
    "harsh_accel": ("longitudinal", "non_ideal", ("lane_keep", "merge")),
    "speeding_over_limit": ("longitudinal", "non_ideal", ("curve_speed", "lane_keep")),
    "too_slow_impeding": ("longitudinal", "non_ideal", ("merge", "lane_keep")),
    "longitudinal_jerk": ("longitudinal", "non_ideal", ("stopped_car", "lane_keep")),
    # Intersection / signal / route (5)
    "stop_sign_overshoot": ("intersection", "bad", ("intersection_turn", "stopped_car")),
    "stop_sign_rolling": ("intersection", "non_ideal", ("intersection_turn",)),
    "red_light_violation": ("intersection", "critical", ("intersection_turn",)),
    "missed_route_turn": ("intersection", "bad", ("intersection_turn",)),
    "wrong_lane_for_turn": ("intersection", "non_ideal", ("intersection_turn", "merge")),
    # Stability / safety (9)
    "harsh_steer_left": ("stability", "non_ideal", ("lane_keep", "curve_speed")),
    "harsh_steer_right": ("stability", "non_ideal", ("lane_keep", "curve_speed")),
    "steering_oscillation": ("stability", "bad", ("lane_keep", "curve_speed")),
    "spinout_yaw": ("stability", "critical", ("curve_speed",)),
    "collision_front": ("stability", "critical", ("stopped_car", "cut_in")),
    "collision_side_left": ("stability", "critical", ("cut_in", "merge")),
    "collision_side_right": ("stability", "critical", ("cut_in", "merge")),
    "collision_rear": ("stability", "critical", ("stopped_car", "merge")),
    "aeb_triggered": ("stability", "critical", ("stopped_car", "cut_in")),
}

ALL_TAXONOMY_LABELS: tuple[str, ...] = tuple(LABEL_METADATA.keys())


# ---------------------------------------------------------------------------
# Configuration & graduation gates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TierGate:
    """Graduation gate criteria to advance out of ``from_tier`` into ``to_tier``."""

    from_tier: str
    to_tier: str
    min_sessions: int
    min_total_frames: int
    min_scenarios_covered: int
    min_mean_score: float
    max_critical_rate_per_1k: float
    max_bad_rate_per_1k: float
    max_category_rate_per_1k: float


DEFAULT_TIER_GATES: dict[str, TierGate] = {
    "seed_bc": TierGate(
        from_tier="seed_bc",
        to_tier="offline_dpo",
        min_sessions=6,
        min_total_frames=1200,
        min_scenarios_covered=4,
        min_mean_score=60.0,
        max_critical_rate_per_1k=2.0,
        max_bad_rate_per_1k=12.0,
        max_category_rate_per_1k=25.0,
    ),
    "offline_dpo": TierGate(
        from_tier="offline_dpo",
        to_tier="guided_rl",
        min_sessions=10,
        min_total_frames=2500,
        min_scenarios_covered=5,
        min_mean_score=72.0,
        max_critical_rate_per_1k=0.5,
        max_bad_rate_per_1k=6.0,
        max_category_rate_per_1k=14.0,
    ),
    "guided_rl": TierGate(
        from_tier="guided_rl",
        to_tier="closed_loop_rl",
        min_sessions=14,
        min_total_frames=4000,
        min_scenarios_covered=6,
        min_mean_score=82.0,
        max_critical_rate_per_1k=0.1,
        max_bad_rate_per_1k=2.5,
        max_category_rate_per_1k=7.0,
    ),
    "closed_loop_rl": TierGate(
        from_tier="closed_loop_rl",
        to_tier="graduated",
        min_sessions=20,
        min_total_frames=6000,
        min_scenarios_covered=6,
        min_mean_score=90.0,
        max_critical_rate_per_1k=0.0,
        max_bad_rate_per_1k=0.5,
        max_category_rate_per_1k=2.5,
    ),
}


@dataclass(frozen=True)
class SchedulerConfig:
    """Configuration for session grading, adaptive sampling, and graduation."""

    rate_scale_frames: float = 1000.0
    severity_weights: Mapping[str, float] = field(
        default_factory=lambda: {"non_ideal": 1.0, "bad": 3.0, "critical": 8.0}
    )
    score_decay_scale: float = 25.0
    pass_score_min: float = 75.0
    warn_score_min: float = 50.0
    window_sessions: int = 24
    recency_decay: float = 0.90  # in (0, 1]; 1.0 = equal weight over window
    exploration_floor: float = 0.05  # minimum probability per scenario
    unseen_scenario_bonus: float = 2.0  # priority bonus for 0-session scenarios
    direct_scenario_weight: float = 0.5  # weight of failures observed inside scenario itself
    demotion_critical_rate_per_1k: float = 5.0
    strict_labels: bool = False

    def __post_init__(self) -> None:
        def _finite_float(val: Any, name: str) -> float:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"{name} must be finite numeric, got {val!r}")
            try:
                f = float(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be finite numeric, got {val!r}") from exc
            if not math.isfinite(f):
                raise ValueError(f"{name} must be finite numeric, got {val!r}")
            return f

        rsf = _finite_float(self.rate_scale_frames, "rate_scale_frames")
        if rsf <= 0.0:
            raise ValueError(f"rate_scale_frames must be positive finite, got {self.rate_scale_frames!r}")
        sds = _finite_float(self.score_decay_scale, "score_decay_scale")
        if sds <= 0.0:
            raise ValueError(f"score_decay_scale must be positive finite, got {self.score_decay_scale!r}")
        if isinstance(self.window_sessions, bool) or not isinstance(self.window_sessions, int) or self.window_sessions < 1:
            raise ValueError(f"window_sessions must be an int >= 1, got {self.window_sessions!r}")
        rd = _finite_float(self.recency_decay, "recency_decay")
        if not (0.0 < rd <= 1.0):
            raise ValueError(f"recency_decay must be in (0, 1], got {self.recency_decay!r}")
        max_floor = 1.0 / len(SCENARIOS)
        ef = _finite_float(self.exploration_floor, "exploration_floor")
        if not (0.0 <= ef <= max_floor):
            raise ValueError(
                f"exploration_floor must be in [0, {max_floor:.6f}], got {self.exploration_floor!r}"
            )
        usb = _finite_float(self.unseen_scenario_bonus, "unseen_scenario_bonus")
        if usb < 0.0:
            raise ValueError(f"unseen_scenario_bonus must be >= 0, got {self.unseen_scenario_bonus!r}")
        dsw = _finite_float(self.direct_scenario_weight, "direct_scenario_weight")
        if dsw < 0.0:
            raise ValueError(f"direct_scenario_weight must be >= 0, got {self.direct_scenario_weight!r}")
        dcr = _finite_float(self.demotion_critical_rate_per_1k, "demotion_critical_rate_per_1k")
        if dcr < 0.0:
            raise ValueError(
                f"demotion_critical_rate_per_1k must be finite >= 0, got {self.demotion_critical_rate_per_1k!r}"
            )
        psm = _finite_float(self.pass_score_min, "pass_score_min")
        if not (0.0 <= psm <= 100.0):
            raise ValueError(f"pass_score_min must be in [0, 100], got {self.pass_score_min!r}")
        wsm = _finite_float(self.warn_score_min, "warn_score_min")
        if not (0.0 <= wsm <= 100.0):
            raise ValueError(f"warn_score_min must be in [0, 100], got {self.warn_score_min!r}")
        if wsm > psm:
            raise ValueError(
                f"warn_score_min ({self.warn_score_min}) must be <= pass_score_min ({self.pass_score_min})"
            )
        if not isinstance(self.severity_weights, Mapping):
            raise ValueError(f"severity_weights must be a Mapping, got {type(self.severity_weights).__name__}")
        for sev_key in ("non_ideal", "bad", "critical"):
            w = self.severity_weights.get(sev_key)
            wf = _finite_float(w, f"severity_weights[{sev_key!r}]")
            if wf < 0.0:
                raise ValueError(f"severity_weights[{sev_key!r}] must be finite >= 0, got {w!r}")


DEFAULT_CONFIG = SchedulerConfig()


# ---------------------------------------------------------------------------
# Data records & sanitization
# ---------------------------------------------------------------------------


_MAX_SAFE_COUNT = 1_000_000_000
_MAX_SAFE_RATE = 1e12


def _finite_nonneg(val: float, cap: float = _MAX_SAFE_RATE) -> float:
    if not math.isfinite(val):
        return cap if val > 0.0 else 0.0
    if val <= 0.0:
        return 0.0
    return min(val, cap)


def _clean_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    if isinstance(val, int):
        if val <= 0:
            return 0
        return min(val, _MAX_SAFE_COUNT)
    try:
        f = float(val)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(f) or f <= 0.0:
        return 0
    if f >= float(_MAX_SAFE_COUNT):
        return _MAX_SAFE_COUNT
    return int(round(f))


def _clean_nonneg_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


@dataclass(frozen=True)
class SessionRecord:
    """Per-session mistake-label summary ingested by the auto-grader and scheduler."""

    session_id: str
    scenario: str
    frame_count: int
    label_counts: Mapping[str, int]
    distance_km: float | None = None
    tier: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.scenario, str) and self.scenario:
            object.__setattr__(self, "scenario", normalize_scenario_name(self.scenario))


def session_from_classification_dict(
    session_id: str,
    scenario: str,
    data: Mapping[str, Any],
    *,
    distance_km: float | None = None,
    tier: str | None = None,
) -> SessionRecord:
    """Adapt a ``ClipClassification.to_dict()`` payload into a :class:`SessionRecord`."""
    if not isinstance(data, Mapping):
        data = {}
    frame_count = _clean_nonneg_int(data.get("frame_count", 0))
    raw_counts = data.get("label_counts")
    counts: dict[str, int] = {}
    if isinstance(raw_counts, Mapping):
        for k, v in raw_counts.items():
            c = _clean_nonneg_int(v)
            if c > 0:
                counts[str(k)] = c
    return SessionRecord(
        session_id=str(session_id),
        scenario=str(scenario),
        frame_count=frame_count,
        label_counts=counts,
        distance_km=_clean_nonneg_float(distance_km),
        tier=tier,
    )


@dataclass(frozen=True)
class SessionGrade:
    """Auto-grader output for a single driving session."""

    session_id: str
    scenario: str
    frame_count: int
    total_mistakes: int
    score: float  # bounded [0.0, 100.0]
    status: str  # "pass", "warn", "fail"
    worst_severity: str  # "good", "non_ideal", "bad", "critical"
    category_counts: dict[str, int]
    category_rates_per_1k: dict[str, float]
    severity_counts: dict[str, int]
    severity_rates_per_1k: dict[str, float]
    weighted_penalty_per_1k: float
    unknown_label_count: int
    top_labels: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "scenario": self.scenario,
            "frame_count": self.frame_count,
            "total_mistakes": self.total_mistakes,
            "score": self.score,
            "status": self.status,
            "worst_severity": self.worst_severity,
            "category_counts": dict(self.category_counts),
            "category_rates_per_1k": dict(self.category_rates_per_1k),
            "severity_counts": dict(self.severity_counts),
            "severity_rates_per_1k": dict(self.severity_rates_per_1k),
            "weighted_penalty_per_1k": self.weighted_penalty_per_1k,
            "unknown_label_count": self.unknown_label_count,
            "top_labels": [[lbl, cnt] for lbl, cnt in self.top_labels],
        }


def grade_session(
    record: SessionRecord,
    *,
    config: SchedulerConfig = DEFAULT_CONFIG,
) -> SessionGrade:
    """Deterministically grade a single :class:`SessionRecord`."""
    frames = _clean_nonneg_int(record.frame_count)
    cat_counts: dict[str, int] = {cat: 0 for cat in CATEGORIES}
    sev_counts: dict[str, int] = {"non_ideal": 0, "bad": 0, "critical": 0}
    valid_labels: list[tuple[str, int]] = []
    unknown_count = 0

    raw_map = record.label_counts if isinstance(record.label_counts, Mapping) else {}
    for raw_lbl, raw_cnt in raw_map.items():
        lbl = str(raw_lbl)
        cnt = _clean_nonneg_int(raw_cnt)
        if cnt <= 0:
            continue
        meta = LABEL_METADATA.get(lbl)
        if meta is None:
            if config.strict_labels:
                raise KeyError(f"unknown RL mistake label: {lbl!r}")
            unknown_count += cnt
            continue
        cat, sev, _targets = meta
        cat_counts[cat] += cnt
        sev_counts[sev] += cnt
        valid_labels.append((lbl, cnt))

    total_mistakes = sum(cat_counts.values())
    scale = (config.rate_scale_frames / frames) if frames > 0 else 0.0

    cat_rates = {cat: _finite_nonneg(cat_counts[cat] * scale) for cat in CATEGORIES}
    sev_rates = {sev: _finite_nonneg(sev_counts[sev] * scale) for sev in ("non_ideal", "bad", "critical")}

    weighted_penalty = _finite_nonneg(
        sum(
            sev_rates[sev] * float(config.severity_weights.get(sev, 1.0))
            for sev in ("non_ideal", "bad", "critical")
        )
    )
    if frames == 0:
        score = 0.0 if total_mistakes > 0 else 100.0
    else:
        raw_score = 100.0 * math.exp(-weighted_penalty / config.score_decay_scale)
        score = max(0.0, min(100.0, raw_score))
    if unknown_count > 0 and total_mistakes == 0:
        score = min(score, config.warn_score_min)

    if sev_counts["critical"] > 0:
        worst_sev = "critical"
    elif sev_counts["bad"] > 0:
        worst_sev = "bad"
    elif sev_counts["non_ideal"] > 0:
        worst_sev = "non_ideal"
    else:
        worst_sev = "good"

    if worst_sev == "critical" or score < config.warn_score_min:
        status = "fail"
    elif score < config.pass_score_min or worst_sev == "bad" or unknown_count > 0:
        status = "warn"
    else:
        status = "pass"

    valid_labels.sort(key=lambda pair: (-pair[1], pair[0]))

    return SessionGrade(
        session_id=record.session_id,
        scenario=record.scenario,
        frame_count=frames,
        total_mistakes=total_mistakes,
        score=score,
        status=status,
        worst_severity=worst_sev,
        category_counts=cat_counts,
        category_rates_per_1k=cat_rates,
        severity_counts=sev_counts,
        severity_rates_per_1k=sev_rates,
        weighted_penalty_per_1k=weighted_penalty,
        unknown_label_count=unknown_count,
        top_labels=tuple(valid_labels[:5]),
    )


# ---------------------------------------------------------------------------
# Adaptive curriculum scheduler & graduation evaluator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScenarioRank:
    """Ranked priority and sampling probability for one procedural scenario."""

    scenario: str
    probability: float
    raw_priority: float
    session_count: int
    top_driving_labels: tuple[str, ...]


@dataclass(frozen=True)
class GraduationEvaluation:
    """Tier graduation gate evaluation result."""

    current_tier: str
    next_tier: str
    action: str  # "promote", "hold", "demote"
    passed: bool
    session_count: int
    total_frames: int
    scenarios_covered: int
    mean_score: float
    critical_rate_per_1k: float
    bad_rate_per_1k: float
    worst_category_rate_per_1k: float
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_tier": self.current_tier,
            "next_tier": self.next_tier,
            "action": self.action,
            "passed": self.passed,
            "session_count": self.session_count,
            "total_frames": self.total_frames,
            "scenarios_covered": self.scenarios_covered,
            "mean_score": self.mean_score,
            "critical_rate_per_1k": self.critical_rate_per_1k,
            "bad_rate_per_1k": self.bad_rate_per_1k,
            "worst_category_rate_per_1k": self.worst_category_rate_per_1k,
            "blocking_reasons": list(self.blocking_reasons),
        }


@dataclass(frozen=True)
class CurriculumPlan:
    """Full snapshot of category rates, ranked scenarios, sampled batch, and graduation."""

    current_tier: str
    window_session_count: int
    category_failure_rates_per_1k: dict[str, float]
    rankings: tuple[ScenarioRank, ...]
    sampled_scenarios: tuple[str, ...]
    graduation: GraduationEvaluation

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_tier": self.current_tier,
            "window_session_count": self.window_session_count,
            "category_failure_rates_per_1k": dict(self.category_failure_rates_per_1k),
            "rankings": [
                {
                    "scenario": r.scenario,
                    "probability": r.probability,
                    "raw_priority": r.raw_priority,
                    "session_count": r.session_count,
                    "top_driving_labels": list(r.top_driving_labels),
                }
                for r in self.rankings
            ],
            "sampled_scenarios": list(self.sampled_scenarios),
            "graduation": self.graduation.to_dict(),
        }


class CurriculumScheduler:
    """Stateful deterministic closed-loop RL curriculum scheduler."""

    def __init__(
        self,
        *,
        current_tier: str = "seed_bc",
        config: SchedulerConfig = DEFAULT_CONFIG,
        tier_gates: Mapping[str, TierGate] | None = None,
    ) -> None:
        if current_tier not in RL_TIERS:
            raise ValueError(f"unknown RL tier {current_tier!r}; expected one of {RL_TIERS}")
        self._tier = current_tier
        self._config = config
        self._tier_gates: dict[str, TierGate] = dict(
            DEFAULT_TIER_GATES if tier_gates is None else tier_gates
        )
        self._records: list[SessionRecord] = []
        self._grades: list[SessionGrade] = []

    @property
    def current_tier(self) -> str:
        return self._tier

    @property
    def config(self) -> SchedulerConfig:
        return self._config

    @property
    def session_count(self) -> int:
        return len(self._records)

    @property
    def grades(self) -> tuple[SessionGrade, ...]:
        return tuple(self._grades)

    def ingest(self, record: SessionRecord) -> SessionGrade:
        """Grade and append one session record."""
        grade = grade_session(record, config=self._config)
        self._records.append(record)
        self._grades.append(grade)
        return grade

    def ingest_many(self, records: Sequence[SessionRecord]) -> tuple[SessionGrade, ...]:
        """Grade and append a sequence of session records in order."""
        return tuple(self.ingest(r) for r in records)

    def _window(self) -> tuple[list[SessionRecord], list[SessionGrade], list[float]]:
        w = self._config.window_sessions
        recs = self._records[-w:]
        grds = self._grades[-w:]
        n = len(recs)
        decay = self._config.recency_decay
        # Oldest gets decay**(n-1), newest gets 1.0.
        weights = [decay ** (n - 1 - idx) for idx in range(n)]
        return recs, grds, weights

    def category_failure_rates(self) -> dict[str, float]:
        """Compute recency-weighted failure rates (events / 1k frames) per category."""
        _recs, grds, weights = self._window()
        if not grds:
            return {cat: 0.0 for cat in CATEGORIES}

        weighted_frames = sum(w * g.frame_count for w, g in zip(weights, grds))
        if weighted_frames <= 0.0:
            return {cat: 0.0 for cat in CATEGORIES}

        out: dict[str, float] = {}
        for cat in CATEGORIES:
            weighted_cnt = sum(w * g.category_counts[cat] for w, g in zip(weights, grds))
            out[cat] = _finite_nonneg((weighted_cnt / weighted_frames) * self._config.rate_scale_frames)
        return out

    def rank_scenarios(self) -> tuple[ScenarioRank, ...]:
        """Rank all 6 procedural scenarios and compute exploration-floored probabilities."""
        recs, grds, weights = self._window()
        cfg = self._config

        scenario_session_counts: dict[str, int] = {sc: 0 for sc in SCENARIOS}
        scenario_pressure: dict[str, float] = {sc: 0.0 for sc in SCENARIOS}
        scenario_label_contrib: dict[str, dict[str, float]] = {sc: {} for sc in SCENARIOS}

        for rec, grd, w in zip(recs, grds, weights):
            if rec.scenario in scenario_session_counts:
                scenario_session_counts[rec.scenario] += 1
                # Direct scenario failure pressure.
                scenario_pressure[rec.scenario] += w * cfg.direct_scenario_weight * grd.weighted_penalty_per_1k

            scale = (cfg.rate_scale_frames / grd.frame_count) if grd.frame_count > 0 else 0.0
            rec_map = rec.label_counts if isinstance(rec.label_counts, Mapping) else {}
            for raw_lbl, raw_cnt in rec_map.items():
                lbl = str(raw_lbl)
                cnt = _clean_nonneg_int(raw_cnt)
                if cnt <= 0:
                    continue
                meta = LABEL_METADATA.get(lbl)
                if meta is None:
                    continue
                _cat, sev, targets = meta
                sev_w = float(cfg.severity_weights.get(sev, 1.0))
                contrib = w * (cnt * scale) * sev_w / max(1, len(targets))
                for sc in targets:
                    if sc in scenario_pressure:
                        scenario_pressure[sc] += contrib
                        scenario_label_contrib[sc][lbl] = scenario_label_contrib[sc].get(lbl, 0.0) + contrib

        # Add unseen-scenario exploration bonus so unvisited scenarios are tested early.
        raw_priorities: dict[str, float] = {}
        for sc in SCENARIOS:
            bonus = cfg.unseen_scenario_bonus if scenario_session_counts[sc] == 0 else 0.0
            raw_priorities[sc] = _finite_nonneg(scenario_pressure[sc] + bonus)

        n_sc = len(SCENARIOS)
        floor = cfg.exploration_floor
        residual = max(0.0, 1.0 - n_sc * floor)
        total_raw = sum(raw_priorities.values())

        probs: dict[str, float] = {}
        if total_raw <= 0.0:
            uniform = 1.0 / n_sc
            for sc in SCENARIOS:
                probs[sc] = uniform
        else:
            for sc in SCENARIOS:
                probs[sc] = floor + residual * (raw_priorities[sc] / total_raw)

        # Normalize to exact sum == 1.0 against floating-point rounding drift.
        p_sum = sum(probs.values())
        if p_sum > 0.0:
            for sc in SCENARIOS:
                probs[sc] /= p_sum

        ranks: list[ScenarioRank] = []
        for sc in SCENARIOS:
            lbl_map = scenario_label_contrib[sc]
            top_lbls = tuple(
                k for k, _v in sorted(lbl_map.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            )
            ranks.append(
                ScenarioRank(
                    scenario=sc,
                    probability=probs[sc],
                    raw_priority=raw_priorities[sc],
                    session_count=scenario_session_counts[sc],
                    top_driving_labels=top_lbls,
                )
            )
        ranks.sort(key=lambda r: (-r.probability, r.scenario))
        return tuple(ranks)

    def sample_next_scenarios(self, count: int, *, seed: int) -> tuple[str, ...]:
        """Deterministically sample ``count`` procedural scenarios using a seeded RNG."""
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"count must be a non-negative int, got {count!r}")
        if count == 0:
            return ()
        rank_map = {r.scenario: r.probability for r in self.rank_scenarios()}
        probs = np.asarray([rank_map[sc] for sc in SCENARIOS], dtype=np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        total = float(probs.sum())
        if not math.isfinite(total) or total <= 0.0:
            probs = np.full((len(SCENARIOS),), 1.0 / len(SCENARIOS), dtype=np.float64)
        else:
            probs = probs / total

        rng = np.random.Generator(np.random.PCG64(int(seed)))
        indices = rng.choice(len(SCENARIOS), size=count, replace=True, p=probs)
        return tuple(SCENARIOS[int(i)] for i in indices)

    def evaluate_graduation(self, *, apply_transition: bool = False) -> GraduationEvaluation:
        """Evaluate whether the current tier passes graduation (or triggers demotion)."""
        recs, grds, weights = self._window()
        n_sessions = len(grds)
        total_frames = sum(g.frame_count for g in grds)
        covered = len({r.scenario for r in recs if r.scenario in SCENARIOS})

        if n_sessions > 0:
            w_sum = sum(weights)
            mean_score = sum(w * g.score for w, g in zip(weights, grds)) / w_sum
        else:
            mean_score = 0.0

        weighted_frames = sum(w * g.frame_count for w, g in zip(weights, grds))
        if weighted_frames > 0.0:
            crit_rate = _finite_nonneg(
                sum(w * g.severity_counts["critical"] for w, g in zip(weights, grds))
                / weighted_frames
                * self._config.rate_scale_frames
            )
            bad_rate = _finite_nonneg(
                sum(w * g.severity_counts["bad"] for w, g in zip(weights, grds))
                / weighted_frames
                * self._config.rate_scale_frames
            )
        else:
            crit_rate = 0.0
            bad_rate = 0.0

        cat_rates = self.category_failure_rates()
        worst_cat_rate = max(cat_rates.values()) if cat_rates else 0.0

        tier_idx = RL_TIERS.index(self._tier)

        # Check regression demotion for tiers above seed_bc.
        if (
            tier_idx > 0
            and n_sessions >= 3
            and total_frames > 0
            and crit_rate > self._config.demotion_critical_rate_per_1k
        ):
            prev_tier = RL_TIERS[tier_idx - 1]
            reason = (
                f"critical rate {crit_rate:.2f}/1k exceeded demotion limit "
                f"{self._config.demotion_critical_rate_per_1k:.2f}/1k"
            )
            if apply_transition:
                self._tier = prev_tier
            return GraduationEvaluation(
                current_tier=RL_TIERS[tier_idx],
                next_tier=prev_tier,
                action="demote",
                passed=False,
                session_count=n_sessions,
                total_frames=total_frames,
                scenarios_covered=covered,
                mean_score=mean_score,
                critical_rate_per_1k=crit_rate,
                bad_rate_per_1k=bad_rate,
                worst_category_rate_per_1k=worst_cat_rate,
                blocking_reasons=(reason,),
            )

        # Already at top tier.
        if self._tier == RL_TIERS[-1] or self._tier not in self._tier_gates:
            return GraduationEvaluation(
                current_tier=self._tier,
                next_tier=self._tier,
                action="hold",
                passed=True,
                session_count=n_sessions,
                total_frames=total_frames,
                scenarios_covered=covered,
                mean_score=mean_score,
                critical_rate_per_1k=crit_rate,
                bad_rate_per_1k=bad_rate,
                worst_category_rate_per_1k=worst_cat_rate,
                blocking_reasons=(),
            )

        gate = self._tier_gates[self._tier]
        reasons: list[str] = []
        if n_sessions < gate.min_sessions:
            reasons.append(f"sessions {n_sessions} < {gate.min_sessions}")
        if total_frames < gate.min_total_frames:
            reasons.append(f"frames {total_frames} < {gate.min_total_frames}")
        if covered < gate.min_scenarios_covered:
            reasons.append(f"scenarios_covered {covered} < {gate.min_scenarios_covered}")
        if mean_score < gate.min_mean_score:
            reasons.append(f"mean_score {mean_score:.1f} < {gate.min_mean_score:.1f}")
        if crit_rate > gate.max_critical_rate_per_1k:
            reasons.append(f"critical_rate {crit_rate:.2f}/1k > {gate.max_critical_rate_per_1k:.2f}/1k")
        if bad_rate > gate.max_bad_rate_per_1k:
            reasons.append(f"bad_rate {bad_rate:.2f}/1k > {gate.max_bad_rate_per_1k:.2f}/1k")
        if worst_cat_rate > gate.max_category_rate_per_1k:
            reasons.append(f"worst_category_rate {worst_cat_rate:.2f}/1k > {gate.max_category_rate_per_1k:.2f}/1k")
        if any(g.unknown_label_count > 0 and g.total_mistakes == 0 for g in grds):
            reasons.append("coarse_or_unknown_only_sessions_in_window")

        passed = len(reasons) == 0
        next_tier = gate.to_tier if passed else self._tier
        action = "promote" if passed else "hold"
        if passed and apply_transition:
            self._tier = gate.to_tier

        return GraduationEvaluation(
            current_tier=gate.from_tier,
            next_tier=next_tier,
            action=action,
            passed=passed,
            session_count=n_sessions,
            total_frames=total_frames,
            scenarios_covered=covered,
            mean_score=mean_score,
            critical_rate_per_1k=crit_rate,
            bad_rate_per_1k=bad_rate,
            worst_category_rate_per_1k=worst_cat_rate,
            blocking_reasons=tuple(reasons),
        )

    def build_plan(
        self,
        batch_size: int = 6,
        *,
        seed: int = 0,
        apply_transition: bool = False,
    ) -> CurriculumPlan:
        """Produce a full curriculum plan: rates, ranked scenarios, sampled batch, and graduation."""
        cat_rates = self.category_failure_rates()
        rankings = self.rank_scenarios()
        sampled = self.sample_next_scenarios(batch_size, seed=seed)
        grad = self.evaluate_graduation(apply_transition=apply_transition)
        return CurriculumPlan(
            current_tier=self._tier,
            window_session_count=min(len(self._records), self._config.window_sessions),
            category_failure_rates_per_1k=cat_rates,
            rankings=rankings,
            sampled_scenarios=sampled,
            graduation=grad,
        )
