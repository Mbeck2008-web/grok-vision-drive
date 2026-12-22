"""Offline tests for ``python.rl.curriculum_scheduler``."""

from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.rl.curriculum_scheduler import (
    ALL_TAXONOMY_LABELS,
    CATEGORIES,
    DEFAULT_CONFIG,
    DEFAULT_TIER_GATES,
    LABEL_METADATA,
    RL_TIERS,
    SCENARIOS,
    SEVERITIES,
    CurriculumScheduler,
    SchedulerConfig,
    SessionRecord,
    grade_session,
    session_from_classification_dict,
)


def test_taxonomy_mapping_and_scenarios_complete() -> None:
    assert len(ALL_TAXONOMY_LABELS) == 39
    assert SCENARIOS == (
        "cut_in",
        "stopped_car",
        "curve_speed",
        "intersection_turn",
        "lane_keep",
        "merge",
    )
    assert RL_TIERS == (
        "seed_bc",
        "offline_dpo",
        "guided_rl",
        "closed_loop_rl",
        "graduated",
    )
    targeted_scenarios: set[str] = set()
    for lbl, (cat, sev, targets) in LABEL_METADATA.items():
        assert lbl != "lane_drift"
        assert cat in CATEGORIES
        assert sev in ("non_ideal", "bad", "critical")
        assert len(targets) >= 1
        for sc in targets:
            assert sc in SCENARIOS
            targeted_scenarios.add(sc)
    assert targeted_scenarios == set(SCENARIOS)


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        SchedulerConfig(rate_scale_frames=0.0)
    with pytest.raises(ValueError):
        SchedulerConfig(score_decay_scale=-1.0)
    with pytest.raises(ValueError):
        SchedulerConfig(window_sessions=0)
    with pytest.raises(ValueError):
        SchedulerConfig(recency_decay=0.0)
    with pytest.raises(ValueError):
        SchedulerConfig(recency_decay=1.5)
    with pytest.raises(ValueError):
        SchedulerConfig(exploration_floor=0.25)  # > 1/6
    with pytest.raises(ValueError):
        SchedulerConfig(exploration_floor=-0.01)
    with pytest.raises(ValueError):
        SchedulerConfig(unseen_scenario_bonus=-1.0)
    with pytest.raises(ValueError):
        SchedulerConfig(direct_scenario_weight=-0.5)
    with pytest.raises(ValueError):
        CurriculumScheduler(current_tier="nonexistent_tier")


def test_grade_session_clean_and_failure_rates() -> None:
    clean = SessionRecord("s0", "lane_keep", 500, {})
    g_clean = grade_session(clean)
    assert g_clean.score == pytest.approx(100.0)
    assert g_clean.status == "pass"
    assert g_clean.worst_severity == "good"
    assert g_clean.total_mistakes == 0
    assert all(v == 0.0 for v in g_clean.category_rates_per_1k.values())

    # 2 non_ideal lateral + 1 bad longitudinal in 500 frames:
    # rates/1k: lateral=4.0, longitudinal=2.0; penalty = 4*1 + 2*3 = 10.0.
    rec = SessionRecord(
        "s1",
        "stopped_car",
        500,
        {"lane_drift_left": 2, "late_braking_lead_car": 1},
    )
    g = grade_session(rec)
    assert g.category_rates_per_1k["lateral"] == pytest.approx(4.0)
    assert g.category_rates_per_1k["longitudinal"] == pytest.approx(2.0)
    assert g.weighted_penalty_per_1k == pytest.approx(10.0)
    assert g.score == pytest.approx(100.0 * math.exp(-10.0 / DEFAULT_CONFIG.score_decay_scale))
    assert g.worst_severity == "bad"
    assert g.status == "warn"
    assert g.top_labels[0] == ("lane_drift_left", 2)

    # Any critical label forces status="fail".
    crit = SessionRecord("s2", "stopped_car", 2000, {"stopped_car_overshoot": 1})
    g_crit = grade_session(crit)
    assert g_crit.worst_severity == "critical"
    assert g_crit.status == "fail"
    assert json.loads(json.dumps(g_crit.to_dict()))["worst_severity"] == "critical"


def test_grade_session_nan_zero_frames_and_unknown_labels() -> None:
    nan = float("nan")
    inf = float("inf")
    # Zero frames with no mistakes -> 100.0; with mistakes -> 0.0 (no ZeroDivisionError).
    assert grade_session(SessionRecord("z0", "lane_keep", 0, {})).score == 100.0
    assert grade_session(SessionRecord("z1", "lane_keep", 0, {"lane_drift_left": 2})).score == 0.0

    # NaN / Inf / negative / bool counts + unknown labels safely ignored when strict_labels=False.
    messy = SessionRecord(
        "m0",
        "cut_in",
        1000,
        {
            "lane_drift_left": nan,  # type: ignore[dict-item]
            "lane_drift_right": inf,  # type: ignore[dict-item]
            "harsh_accel": -5,
            "aeb_triggered": True,  # type: ignore[dict-item]
            "totally_made_up_label": 3,
            "cut_in_late_yield": 2,
        },
    )
    gm = grade_session(messy)
    assert gm.total_mistakes == 2
    assert gm.unknown_label_count == 3
    assert math.isfinite(gm.score)

    strict_cfg = SchedulerConfig(strict_labels=True)
    with pytest.raises(KeyError):
        grade_session(messy, config=strict_cfg)

    # Adapter from ClipClassification.to_dict().
    adapted = session_from_classification_dict(
        "clip_000",
        "cut_in",
        {"frame_count": 269, "label_counts": {"lane_drift_right": 1, "harsh_steer_left": 1}},
        distance_km=0.5,
        tier="seed_bc",
    )
    assert adapted.frame_count == 269
    assert adapted.label_counts == {"lane_drift_right": 1, "harsh_steer_left": 1}
    assert adapted.distance_km == pytest.approx(0.5)


def test_adaptive_ranking_targets_worst_failure_modes_with_exploration_floor() -> None:
    cfg = SchedulerConfig(exploration_floor=0.05, unseen_scenario_bonus=2.0)
    sched = CurriculumScheduler(config=cfg)

    # Empty scheduler -> uniform 1/6.
    init_ranks = sched.rank_scenarios()
    assert len(init_ranks) == 6
    for r in init_ranks:
        assert r.probability == pytest.approx(1.0 / 6.0, abs=1e-9)

    # Visit all 6 scenarios so unseen bonus doesn't dominate; inject heavy stopped-car failures.
    for sc in SCENARIOS:
        sched.ingest(SessionRecord(f"base_{sc}", sc, 500, {}))
    sched.ingest(
        SessionRecord(
            "fail_stop",
            "stopped_car",
            500,
            {"stopped_car_overshoot": 6, "late_braking_lead_car": 4},
        )
    )
    ranks = sched.rank_scenarios()
    assert ranks[0].scenario == "stopped_car"
    assert "stopped_car_overshoot" in ranks[0].top_driving_labels
    assert sum(r.probability for r in ranks) == pytest.approx(1.0, abs=1e-9)
    # Every mastered scenario still respects the exploration floor!
    for r in ranks:
        assert r.probability >= cfg.exploration_floor - 1e-12

    # Curve-speed failures push curve_speed to top in a fresh scheduler.
    sched_curve = CurriculumScheduler(config=cfg)
    for sc in SCENARIOS:
        sched_curve.ingest(SessionRecord(f"c_{sc}", sc, 500, {}))
    sched_curve.ingest(
        SessionRecord("c_fail", "curve_speed", 500, {"understeer_left": 5, "spinout_yaw": 3})
    )
    assert sched_curve.rank_scenarios()[0].scenario == "curve_speed"

    # Unseen scenario bonus prioritizes an unvisited scenario over a mastered 0-mistake scenario.
    sched_unseen = CurriculumScheduler(config=cfg)
    sched_unseen.ingest(SessionRecord("only_lk", "lane_keep", 500, {}))
    rmap = {r.scenario: r for r in sched_unseen.rank_scenarios()}
    assert rmap["merge"].probability > rmap["lane_keep"].probability


def test_recency_decay_and_deterministic_sampling() -> None:
    cfg = SchedulerConfig(recency_decay=0.5, exploration_floor=0.05)
    sched = CurriculumScheduler(config=cfg)
    for sc in SCENARIOS:
        sched.ingest(SessionRecord(f"init_{sc}", sc, 500, {}))
    # Old failure in curve_speed, then 4 clean sessions, then recent failure in intersection_turn.
    sched.ingest(SessionRecord("old_curve", "curve_speed", 500, {"spinout_yaw": 2}))
    for i in range(4):
        sched.ingest(SessionRecord(f"clean_{i}", "lane_keep", 500, {}))
    sched.ingest(SessionRecord("new_int", "intersection_turn", 500, {"red_light_violation": 2}))

    ranks = sched.rank_scenarios()
    assert ranks[0].scenario == "intersection_turn"

    # Deterministic seeded RNG: identical seed -> identical samples.
    s1 = sched.sample_next_scenarios(20, seed=12345)
    s2 = sched.sample_next_scenarios(20, seed=12345)
    s3 = sched.sample_next_scenarios(20, seed=99999)
    assert s1 == s2
    assert s1 != s3
    assert sched.sample_next_scenarios(0, seed=1) == ()
    with pytest.raises(ValueError):
        sched.sample_next_scenarios(-1, seed=1)
    with pytest.raises(ValueError):
        sched.sample_next_scenarios(True, seed=1)  # type: ignore[arg-type]

    # Large sample verifies exploration floor keeps mastered scenarios sampled.
    big = sched.sample_next_scenarios(600, seed=7)
    counts = Counter(big)
    assert counts["intersection_turn"] > counts["merge"]
    for sc in SCENARIOS:
        assert counts[sc] > 0


def test_graduation_gates_promotion_blocking_and_demotion() -> None:
    sched = CurriculumScheduler(current_tier="seed_bc")

    # Initially blocked by sessions, frames, coverage, mean_score.
    ev0 = sched.evaluate_graduation()
    assert ev0.action == "hold"
    assert ev0.passed is False
    assert any("sessions" in r for r in ev0.blocking_reasons)
    assert any("frames" in r for r in ev0.blocking_reasons)
    assert any("scenarios_covered" in r for r in ev0.blocking_reasons)

    # Promote step-by-step across all 4 gates: seed_bc -> offline_dpo -> guided_rl -> closed_loop_rl -> graduated.
    expected_path = ["offline_dpo", "guided_rl", "closed_loop_rl", "graduated"]
    idx = 0
    for target in expected_path:
        gate = DEFAULT_TIER_GATES[sched.current_tier]
        # Ingest enough clean sessions across all 6 scenarios to satisfy the gate.
        needed_sessions = max(gate.min_sessions, 6)
        frames_each = max(300, (gate.min_total_frames // needed_sessions) + 50)
        for k in range(needed_sessions):
            sc = SCENARIOS[k % len(SCENARIOS)]
            sched.ingest(SessionRecord(f"promo_{idx}", sc, frames_each, {}))
            idx += 1
        plan = sched.build_plan(batch_size=6, seed=idx, apply_transition=True)
        assert plan.graduation.action == "promote"
        assert plan.graduation.passed is True
        assert plan.graduation.blocking_reasons == ()
        assert sched.current_tier == target
        # Plan is JSON-serializable.
        assert json.loads(json.dumps(plan.to_dict()))["current_tier"] == target

    # Top tier holds cleanly.
    top_ev = sched.evaluate_graduation()
    assert top_ev.current_tier == "graduated"
    assert top_ev.action == "hold"
    assert top_ev.passed is True

    # Regression demotion from guided_rl -> offline_dpo when critical rate spikes.
    reg = CurriculumScheduler(current_tier="guided_rl")
    for k in range(4):
        reg.ingest(SessionRecord(f"bad_{k}", "stopped_car", 200, {"collision_front": 3}))
    dem = reg.evaluate_graduation(apply_transition=True)
    assert dem.action == "demote"
    assert dem.passed is False
    assert dem.next_tier == "offline_dpo"
    assert reg.current_tier == "offline_dpo"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-W", "error"]))


def test_graduation_individual_rate_caps_and_custom_scenario_safe() -> None:
    # Enough sessions/frames/coverage, but critical_rate > 2.0/1k blocks seed_bc -> offline_dpo.
    sched = CurriculumScheduler(current_tier="seed_bc")
    for idx, sc in enumerate(SCENARIOS):
        # 6 sessions x 250 frames = 1500 frames; 4 critical events -> 2.67/1k (> 2.0/1k).
        counts = {"stopped_car_overshoot": 1} if idx < 4 else {}
        sched.ingest(SessionRecord(f"crit_{idx}", sc, 250, counts))
    ev = sched.evaluate_graduation()
    assert ev.passed is False
    assert ev.action == "hold"
    assert any("critical_rate" in r for r in ev.blocking_reasons)

    # Custom scenario string does not crash or inflate canonical scenarios_covered.
    sched2 = CurriculumScheduler(current_tier="seed_bc")
    sched2.ingest(SessionRecord("cust_0", "custom_parking_lot", 500, {"lane_drift_left": 1}))
    ev2 = sched2.evaluate_graduation()
    assert ev2.scenarios_covered == 0
    assert sched2.category_failure_rates()["lateral"] == pytest.approx(2.0)

    # Max exploration floor (1/6) produces exact uniform distribution regardless of failures.
    sched_uni = CurriculumScheduler(config=SchedulerConfig(exploration_floor=1.0 / len(SCENARIOS)))
    sched_uni.ingest(SessionRecord("u0", "stopped_car", 100, {"collision_front": 50}))
    for r in sched_uni.rank_scenarios():
        assert r.probability == pytest.approx(1.0 / len(SCENARIOS), abs=1e-9)
