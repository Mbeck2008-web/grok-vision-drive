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



def test_r4_config_range_string_and_scenario_mutant_killers() -> None:
    """Kills N16/R11, N17/R12, N18/R13, R02b, R16, R18."""
    # N16 / R11: negative demotion_critical_rate_per_1k rejected.
    with pytest.raises(ValueError):
        SchedulerConfig(demotion_critical_rate_per_1k=-1.0)
    # N17 / R12: pass_score_min out of [0, 100] rejected.
    with pytest.raises(ValueError):
        SchedulerConfig(pass_score_min=150.0)
    with pytest.raises(ValueError):
        SchedulerConfig(warn_score_min=-1.0, pass_score_min=-1.0)
    # N18 / R13: warn_score_min out of [0, 100] rejected.
    with pytest.raises(ValueError):
        SchedulerConfig(warn_score_min=-1.0, pass_score_min=50.0)
    with pytest.raises(ValueError):
        SchedulerConfig(warn_score_min=150.0, pass_score_min=100.0)
    # R02b: string config values rejected.
    with pytest.raises(ValueError):
        SchedulerConfig(rate_scale_frames="1000")  # type: ignore[arg-type]
    # R16: warn_score_min == pass_score_min is accepted.
    eq_cfg = SchedulerConfig(warn_score_min=75.0, pass_score_min=75.0)
    assert eq_cfg.warn_score_min == 75.0
    assert eq_cfg.pass_score_min == 75.0
    # R18: non-str scenario is left unchanged (not coerced to str).
    rec_int = SessionRecord("s_int", 5, 100, {})  # type: ignore[arg-type]
    assert rec_int.scenario == 5
    rec_none = SessionRecord("s_none", None, 100, {})  # type: ignore[arg-type]
    assert rec_none.scenario is None


def test_r4_coarse_unknown_status_cap_zeroframe_and_promotion_block() -> None:
    """Kills N23, R23, R25, and both R3 Nits (frames==0 cap + high warn_score_min promotion block)."""
    # N23 + R23: unknown + known non_ideal keeps uncapped score (~96.08) AND status must be "warn" (not "pass").
    rec_mix = SessionRecord("s_mix", "city_cruise", 1000, {"lane_drift": 3, "lane_drift_left": 1})
    g_mix = grade_session(rec_mix)
    assert g_mix.score > 90.0
    assert g_mix.status == "warn"

    # R25: a single unknown label with no known mistakes is capped to warn_score_min.
    rec_one = SessionRecord("s_one", "city_cruise", 1000, {"lane_drift": 1})
    g_one = grade_session(rec_one)
    assert g_one.score == pytest.approx(DEFAULT_CONFIG.warn_score_min)
    assert g_one.status == "warn"

    # N23 (second witness): warn_score_min == pass_score_min == 75 -> coarse-only is still "warn".
    eq_cfg = SchedulerConfig(warn_score_min=75.0, pass_score_min=75.0)
    g_eq = grade_session(rec_one, config=eq_cfg)
    assert g_eq.score == pytest.approx(75.0)
    assert g_eq.status == "warn"

    # Nit 1: frames == 0 coarse-only session is ALSO capped to warn_score_min (not 100.0).
    rec_zero = SessionRecord("s_zero", "city_cruise", 0, {"lane_drift": 1})
    g_zero = grade_session(rec_zero)
    assert g_zero.score == pytest.approx(DEFAULT_CONFIG.warn_score_min)
    assert g_zero.status == "warn"

    # Nit 2: even with warn_score_min == pass_score_min == 75 (>= seed_bc min_mean_score=60),
    # coarse-only sessions cannot promote; also mixed clean + zero-frame coarse cannot promote.
    sched_hi = CurriculumScheduler(config=eq_cfg)
    for i in range(6):
        sc = SCENARIOS[i % len(SCENARIOS)]
        sched_hi.ingest(SessionRecord(f"c_{i}", sc, 1000, {"lane_drift": 2}))
    ev_hi = sched_hi.evaluate_graduation()
    assert ev_hi.action == "hold"
    assert ev_hi.passed is False
    assert "coarse_or_unknown_only_sessions_in_window" in ev_hi.blocking_reasons

    # Known mistakes + unknown labels do NOT trigger the coarse-only block when scores/rates pass.
    sched_known = CurriculumScheduler(config=eq_cfg)
    for i in range(6):
        sc = SCENARIOS[i % len(SCENARIOS)]
        sched_known.ingest(SessionRecord(f"k_{i}", sc, 1000, {"lane_drift": 1, "lane_drift_left": 1}))
    ev_known = sched_known.evaluate_graduation()
    assert "coarse_or_unknown_only_sessions_in_window" not in ev_known.blocking_reasons


def test_r4_graduation_bad_rate_cap_strict_json() -> None:
    """Kills R27: graduation bad_rate_per_1k capped at 1e12 and passes strict JSON (allow_nan=False)."""
    cfg = SchedulerConfig(rate_scale_frames=1e308)
    sched = CurriculumScheduler(config=cfg)
    for i in range(6):
        sc = SCENARIOS[i % len(SCENARIOS)]
        sched.ingest(SessionRecord(f"b_{i}", sc, 1, {"crossed_centerline_left": 10**9}))
    plan = sched.build_plan(batch_size=3, seed=0)
    assert plan.graduation.bad_rate_per_1k == pytest.approx(1e12)
    encoded = json.dumps(plan.to_dict(), allow_nan=False)
    assert "1000000000000.0" in encoded or "1e+12" in encoded


def test_r5_kill_remaining_6_graduation_mutants() -> None:
    """Tests-only R5: kills Q02, Q03, Q08, Q09, Q11, Q16."""
    eq_cfg = SchedulerConfig(warn_score_min=75.0, pass_score_min=75.0, window_sessions=6)

    # Q02, Q09: 1 coarse (oldest) + 5 clean -> holds with coarse_or_unknown_only_sessions_in_window.
    sched_oldest = CurriculumScheduler(config=eq_cfg)
    sched_oldest.ingest(SessionRecord("c_old", SCENARIOS[0], 1000, {"lane_drift": 1}))
    for i in range(1, 6):
        sched_oldest.ingest(SessionRecord(f"clean_o_{i}", SCENARIOS[i % len(SCENARIOS)], 1000, {}))
    ev_old = sched_oldest.evaluate_graduation()
    assert ev_old.action == "hold"
    assert ev_old.passed is False
    assert "coarse_or_unknown_only_sessions_in_window" in ev_old.blocking_reasons

    # Q16: 5 clean + 1 coarse (newest) -> holds with coarse_or_unknown_only_sessions_in_window.
    sched_newest = CurriculumScheduler(config=eq_cfg)
    for i in range(5):
        sched_newest.ingest(SessionRecord(f"clean_n_{i}", SCENARIOS[i % len(SCENARIOS)], 1000, {}))
    sched_newest.ingest(SessionRecord("c_new", SCENARIOS[5 % len(SCENARIOS)], 1000, {"lane_drift": 1}))
    ev_new = sched_newest.evaluate_graduation()
    assert ev_new.action == "hold"
    assert ev_new.passed is False
    assert "coarse_or_unknown_only_sessions_in_window" in ev_new.blocking_reasons

    # Q03: 6 coarse sessions each with a single unknown label ({"lane_drift": 1}) at warn=75 -> holds.
    sched_q03 = CurriculumScheduler(config=eq_cfg)
    for i in range(6):
        sched_q03.ingest(SessionRecord(f"c1_{i}", SCENARIOS[i % len(SCENARIOS)], 1000, {"lane_drift": 1}))
    ev_q03 = sched_q03.evaluate_graduation()
    assert ev_q03.action == "hold"
    assert ev_q03.passed is False
    assert "coarse_or_unknown_only_sessions_in_window" in ev_q03.blocking_reasons

    # Q11: 5 clean (>=1200 total frames) + 1 zero-frame coarse session -> holds.
    sched_q11 = CurriculumScheduler(config=eq_cfg)
    for i in range(5):
        sched_q11.ingest(SessionRecord(f"clean_z_{i}", SCENARIOS[i % len(SCENARIOS)], 400, {}))
    sched_q11.ingest(SessionRecord("c_zero", SCENARIOS[5 % len(SCENARIOS)], 0, {"lane_drift": 1}))
    ev_q11 = sched_q11.evaluate_graduation()
    assert ev_q11.action == "hold"
    assert ev_q11.passed is False
    assert "coarse_or_unknown_only_sessions_in_window" in ev_q11.blocking_reasons

    # Q08: window_sessions=6: 1 coarse session followed by 6 clean -> coarse ages out, promotes with no coarse reason.
    sched_q08 = CurriculumScheduler(config=eq_cfg)
    sched_q08.ingest(SessionRecord("c_aged_out", SCENARIOS[0], 1000, {"lane_drift": 1}))
    for i in range(6):
        sched_q08.ingest(SessionRecord(f"clean_w_{i}", SCENARIOS[i % len(SCENARIOS)], 1000, {}))
    ev_q08 = sched_q08.evaluate_graduation()
    assert ev_q08.action == "promote"
    assert ev_q08.passed is True
    assert "coarse_or_unknown_only_sessions_in_window" not in ev_q08.blocking_reasons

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


def test_r2_kill_all_mutants_and_edge_hardening() -> None:
    import numpy as np
    from python.rl.curriculum_scheduler import PROCEDURAL_SCENARIO_ALIASES, normalize_scenario_name

    # M25 & M26: exact literal table pinning category, severity, and target scenarios for ALL 39 labels.
    expected_39: dict[str, tuple[str, str, tuple[str, ...]]] = {
        "lane_drift_left": ("lateral", "non_ideal", ("lane_keep", "merge")),
        "lane_drift_right": ("lateral", "non_ideal", ("lane_keep", "merge")),
        "crossed_centerline_left": ("lateral", "bad", ("lane_keep", "curve_speed")),
        "crossed_shoulder_right": ("lateral", "bad", ("lane_keep", "merge")),
        "off_road_left": ("lateral", "critical", ("lane_keep", "curve_speed")),
        "off_road_right": ("lateral", "critical", ("lane_keep", "curve_speed")),
        "understeer_left": ("turning", "bad", ("curve_speed", "intersection_turn")),
        "understeer_right": ("turning", "bad", ("curve_speed", "intersection_turn")),
        "oversteer_left": ("turning", "bad", ("curve_speed", "intersection_turn")),
        "oversteer_right": ("turning", "bad", ("curve_speed", "intersection_turn")),
        "cut_corner_left": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
        "cut_corner_right": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
        "wide_turn_left": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
        "wide_turn_right": ("turning", "non_ideal", ("curve_speed", "intersection_turn")),
        "wrong_turn_direction": ("turning", "critical", ("intersection_turn", "curve_speed")),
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
        "stop_sign_overshoot": ("intersection", "bad", ("intersection_turn", "stopped_car")),
        "stop_sign_rolling": ("intersection", "non_ideal", ("intersection_turn",)),
        "red_light_violation": ("intersection", "critical", ("intersection_turn",)),
        "missed_route_turn": ("intersection", "bad", ("intersection_turn",)),
        "wrong_lane_for_turn": ("intersection", "non_ideal", ("intersection_turn", "merge")),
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
    assert LABEL_METADATA == expected_39

    # M04: window slice keeps most-recent W sessions (drops old scenario from coverage/counts).
    s_win = CurriculumScheduler(config=SchedulerConfig(window_sessions=3))
    s_win.ingest(SessionRecord("old_merge", "merge", 500, {}))
    for i in range(3):
        s_win.ingest(SessionRecord(f"lk_{i}", "lane_keep", 500, {}))
    rmap_win = {r.scenario: r for r in s_win.rank_scenarios()}
    assert rmap_win["merge"].session_count == 0
    assert s_win.evaluate_graduation().scenarios_covered == 1

    # M06: pin exact PCG64 sample sequence for seed=5.
    s_rng = CurriculumScheduler()
    got_seq = s_rng.sample_next_scenarios(12, seed=5)
    ref_rng = np.random.Generator(np.random.PCG64(5))
    ref_idx = ref_rng.choice(len(SCENARIOS), size=12, replace=True, p=np.full(len(SCENARIOS), 1.0 / len(SCENARIOS)))
    assert got_seq == tuple(SCENARIOS[int(i)] for i in ref_idx)

    # M09: negative frame_count with mistakes grades as 0 frames (score 0.0 / fail).
    g_neg = grade_session(SessionRecord("neg", "lane_keep", -5, {"lane_drift_left": 3}))
    assert g_neg.frame_count == 0
    assert g_neg.score == 0.0
    assert g_neg.status == "fail"

    # M10: exact min_sessions boundary (5 holds, 6 promotes).
    s_m10 = CurriculumScheduler(current_tier="seed_bc")
    for k in range(5):
        s_m10.ingest(SessionRecord(f"s_{k}", SCENARIOS[k % 4], 300, {}))
    ev5 = s_m10.evaluate_graduation()
    assert ev5.action == "hold"
    assert any("sessions" in r for r in ev5.blocking_reasons)
    s_m10.ingest(SessionRecord("s_5", SCENARIOS[1], 300, {}))
    assert s_m10.evaluate_graduation().action == "promote"

    # M13: mean_score is the ONLY blocker on offline_dpo -> must hold!
    s_m13 = CurriculumScheduler(current_tier="offline_dpo")
    # 5 non_ideal labels x3 = 15 mistakes/1k (wait: spread across 5 categories -> 3/1k each < 14/1k cap,
    # bad=0, crit=0, weighted_penalty=15 -> score = 100*exp(-15/25) = 54.88 < 72.0!).
    five_cat_non_ideal = {
        "lane_drift_left": 3,
        "cut_corner_left": 3,
        "harsh_accel": 3,
        "stop_sign_rolling": 3,
        "harsh_steer_left": 3,
    }
    for k in range(12):
        s_m13.ingest(SessionRecord(f"ms_{k}", SCENARIOS[k % 6], 1000, five_cat_non_ideal))
    ev_m13 = s_m13.evaluate_graduation()
    assert ev_m13.action == "hold"
    assert len(ev_m13.blocking_reasons) == 1
    assert "mean_score" in ev_m13.blocking_reasons[0]

    # M15: max_bad_rate_per_1k blocks guided_rl.
    s_m15 = CurriculumScheduler(current_tier="guided_rl")
    for k in range(14):
        s_m15.ingest(SessionRecord(f"b_{k}", SCENARIOS[k % 6], 1000, {"late_braking_lead_car": 3}))
    ev_m15 = s_m15.evaluate_graduation()
    assert ev_m15.action == "hold"
    assert any("bad_rate" in r for r in ev_m15.blocking_reasons)

    # M16: max_category_rate_per_1k blocks closed_loop_rl.
    s_m16 = CurriculumScheduler(current_tier="closed_loop_rl")
    for k in range(20):
        s_m16.ingest(SessionRecord(f"c_{k}", SCENARIOS[k % 6], 1000, {"lane_drift_left": 3}))
    ev_m16 = s_m16.evaluate_graduation()
    assert ev_m16.action == "hold"
    assert any("worst_category_rate" in r for r in ev_m16.blocking_reasons)

    # M17: seed_bc NEVER demotes (even with high critical rate & apply_transition=True).
    s_m17 = CurriculumScheduler(current_tier="seed_bc")
    for k in range(4):
        s_m17.ingest(SessionRecord(f"sb_{k}", "stopped_car", 200, {"collision_front": 3}))
    ev_m17 = s_m17.evaluate_graduation(apply_transition=True)
    assert ev_m17.action == "hold"
    assert ev_m17.next_tier == "seed_bc"
    assert s_m17.current_tier == "seed_bc"

    # M18: demotion requires >= 3 sessions (2 sessions with high crit must hold).
    s_m18 = CurriculumScheduler(current_tier="guided_rl")
    for k in range(2):
        s_m18.ingest(SessionRecord(f"d2_{k}", "stopped_car", 200, {"collision_front": 3}))
    assert s_m18.evaluate_graduation().action == "hold"

    # M22 & M23: exact target-split (/ len(targets)) and direct_scenario_weight pressure.
    s_m22 = CurriculumScheduler(
        config=SchedulerConfig(unseen_scenario_bonus=0.0, direct_scenario_weight=0.5, recency_decay=1.0)
    )
    # 1 lane_drift_left in 500 frames -> rate=2.0/1k, penalty=2.0, 2 targets (lane_keep, merge).
    # Each target gets 2.0 / 2 = 1.0; merge ALSO gets direct pressure 0.5 * 2.0 = 1.0 -> total 2.0 vs 1.0!
    s_m22.ingest(SessionRecord("sp_0", "merge", 500, {"lane_drift_left": 1}))
    rm22 = {r.scenario: r for r in s_m22.rank_scenarios()}
    assert rm22["lane_keep"].raw_priority == pytest.approx(1.0)
    assert rm22["merge"].raw_priority == pytest.approx(2.0)

    # Minor 14: huge counts (10**400, 1e308) never raise OverflowError, never emit Infinity JSON,
    # and never fall back to uniform!
    g_huge_int = grade_session(SessionRecord("h1", "stopped_car", 10**400, {"stopped_car_overshoot": 10**400}))
    assert math.isfinite(g_huge_int.weighted_penalty_per_1k)
    s_huge = CurriculumScheduler()
    for sc in SCENARIOS:
        s_huge.ingest(SessionRecord(f"ok_{sc}", sc, 500, {}))
    s_huge.ingest(SessionRecord("h2", "stopped_car", 1, {"stopped_car_overshoot": 1e308}))  # type: ignore[dict-item]
    plan_huge = s_huge.build_plan(batch_size=6, seed=1)
    # Strict JSON (allow_nan=False) succeeds, and stopped_car stays #1 (not uniform fallback)!
    json.dumps(plan_huge.to_dict(), allow_nan=False)
    assert plan_huge.rankings[0].scenario == "stopped_car"
    assert plan_huge.rankings[0].probability > plan_huge.rankings[-1].probability

    # Minor 15: non-Mapping payloads never crash.
    assert session_from_classification_dict("a", "lane_keep", None).frame_count == 0  # type: ignore[arg-type]
    assert session_from_classification_dict("b", "lane_keep", [1, 2]).frame_count == 0  # type: ignore[arg-type]
    bad_rec = SessionRecord("c", "lane_keep", 100, ["not", "a", "dict"])  # type: ignore[arg-type]
    assert grade_session(bad_rec).total_mistakes == 0
    s_nm = CurriculumScheduler()
    s_nm.ingest(bad_rec)
    assert len(s_nm.rank_scenarios()) == 6

    # Nit 17: SchedulerConfig validates window_sessions type, demotion cap, score mins, severity_weights.
    with pytest.raises(ValueError):
        SchedulerConfig(window_sessions=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SchedulerConfig(window_sessions=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SchedulerConfig(demotion_critical_rate_per_1k=float("nan"))
    with pytest.raises(ValueError):
        SchedulerConfig(pass_score_min=40.0, warn_score_min=60.0)
    with pytest.raises(ValueError):
        SchedulerConfig(severity_weights={"non_ideal": -1.0, "bad": 3.0, "critical": 8.0})

    # Nit 18: coarse/unknown-only session downgrades status from "pass" to "warn".
    g_coarse = grade_session(SessionRecord("coarse", "lane_keep", 500, {"lane_drift": 5}))
    assert g_coarse.unknown_label_count == 5
    assert g_coarse.status == "warn"

    # Nit 19: PR #390 procedural_scenarios alias normalization.
    assert PROCEDURAL_SCENARIO_ALIASES["lane_merge"] == "merge"
    assert normalize_scenario_name("sharp_curve") == "curve_speed"
    assert normalize_scenario_name("lead_hard_brake") == "stopped_car"
    assert normalize_scenario_name("cut_in") == "cut_in"


def test_r3_negative_float_str_and_overflow_counts() -> None:
    """Kills M09/N02 (negative float & str frame_count/label_counts) and N04 (Fraction OverflowError)."""
    from fractions import Fraction

    # Negative float and str frame_count must clamp to 0 (not negative -> pass)
    for bad_frames in (-5.0, "-5", "-5.5"):
        g = grade_session(
            SessionRecord(
                session_id="neg_f",
                scenario="lane_keep",
                frame_count=bad_frames,  # type: ignore[arg-type]
                label_counts={"lane_drift_left": 3},
            )
        )
        assert g.frame_count == 0
        assert g.status == "fail"

    # Negative float and str label counts must clamp to 0
    g2 = grade_session(
        SessionRecord(
            session_id="neg_l",
            scenario="lane_keep",
            frame_count=100,
            label_counts={"lane_drift_left": -3.5, "lane_drift_right": "-4"},  # type: ignore[dict-item]
        )
    )
    assert g2.total_mistakes == 0
    assert g2.score == 100.0

    # N04: Fraction(10**400) triggers OverflowError in float() -> cleaned to 0 without raising
    g3 = grade_session(
        SessionRecord(
            session_id="frac_huge",
            scenario="lane_keep",
            frame_count=100,
            label_counts={"lane_drift_left": Fraction(10**400)},  # type: ignore[dict-item]
        )
    )
    assert g3.total_mistakes == 0


def test_r3_finite_nonneg_caps_and_strict_json_under_extreme_scales() -> None:
    """Kills N05, N06, N08, N09, N10 and Nit 5 (evaluate_graduation crit/bad rate capping)."""
    # N05, N08, N09, Nit 5: rate_scale_frames=1e308 caps grade, window, and graduation rates at 1e12
    cfg_rate = SchedulerConfig(rate_scale_frames=1e308)
    sched_rate = CurriculumScheduler(current_tier="seed_bc", config=cfg_rate)
    g = sched_rate.ingest(
        SessionRecord(
            session_id="r_huge",
            scenario="lane_keep",
            frame_count=1,
            label_counts={"lane_drift_left": 1, "collision_front": 10**9},
        )
    )
    assert g.category_rates_per_1k['lateral'] == pytest.approx(1e12)
    assert g.severity_rates_per_1k["critical"] == pytest.approx(1e12)
    cat_rates = sched_rate.category_failure_rates()
    assert cat_rates['lateral'] == pytest.approx(1e12)
    grad = sched_rate.evaluate_graduation()
    assert grad.critical_rate_per_1k == pytest.approx(1e12)
    assert grad.bad_rate_per_1k == pytest.approx(0.0)
    plan_json = json.dumps(sched_rate.build_plan().to_dict(), allow_nan=False)
    assert "Infinity" not in plan_json and "NaN" not in plan_json

    # N06, N10: severity_weights=1e308 caps penalty at 1e12, score=0, finite priorities/probabilities
    cfg_w = SchedulerConfig(
        severity_weights={"non_ideal": 1e308, "bad": 1e308, "critical": 1e308}
    )
    sched_w = CurriculumScheduler(current_tier="seed_bc", config=cfg_w)
    gw = sched_w.ingest(
        SessionRecord(
            session_id="w_huge",
            scenario="lane_keep",
            frame_count=1,
            label_counts={"lane_drift_left": 5},
        )
    )
    assert gw.weighted_penalty_per_1k == pytest.approx(1e12)
    assert gw.score == 0.0
    plan_w = sched_w.build_plan()
    assert all(math.isfinite(s.raw_priority) and math.isfinite(s.probability) for s in plan_w.rankings)
    assert sum(s.probability for s in plan_w.rankings) == pytest.approx(1.0)
    json.dumps(plan_w.to_dict(), allow_nan=False)


def test_r3_config_validation_nan_non_mapping_bool_and_huge_int() -> None:
    """Kills N17, N18, N20, N22 and Nit 4 (huge-int config raises ValueError, not OverflowError)."""
    with pytest.raises(ValueError):
        SchedulerConfig(pass_score_min=float("nan"))  # N17
    with pytest.raises(ValueError):
        SchedulerConfig(warn_score_min=float("nan"))  # N18
    with pytest.raises(ValueError):
        SchedulerConfig(severity_weights=[1.0, 3.0, 8.0])  # type: ignore[arg-type]  # N20
    with pytest.raises(ValueError):
        SchedulerConfig(severity_weights={"non_ideal": True, "bad": 3.0, "critical": 8.0})  # type: ignore[dict-item]  # N22
    # Nit 4: 10**400 in float config fields must raise ValueError (never OverflowError)
    with pytest.raises(ValueError):
        SchedulerConfig(severity_weights={"non_ideal": 10**400, "bad": 3.0, "critical": 8.0})
    with pytest.raises(ValueError):
        SchedulerConfig(demotion_critical_rate_per_1k=10**400)
    with pytest.raises(ValueError):
        SchedulerConfig(pass_score_min=10**400)
    with pytest.raises(ValueError):
        SchedulerConfig(warn_score_min=10**400)


def test_r3_scenario_aliases_all_entries_and_ingest_normalization() -> None:
    """Kills N27, N28 and Minor 3: all 6 PR #390 aliases normalize automatically on ingest."""
    expected_map = {
        "lane_merge": "merge",
        "sharp_curve": "curve_speed",
        "stalled_obstacle": "stopped_car",
        "occlusion_reveal": "intersection_turn",
        "lead_hard_brake": "stopped_car",
        "cut_in": "cut_in",
    }
    from python.rl.curriculum_scheduler import normalize_scenario_name

    for raw, canon in expected_map.items():
        assert normalize_scenario_name(raw) == canon
    for canon in SCENARIOS:
        assert normalize_scenario_name(canon) == canon

    # Ingesting raw PR #390 scenario names covers all 5 canonical scenarios!
    sched = CurriculumScheduler(current_tier="seed_bc")
    for idx, raw in enumerate(("lane_merge", "sharp_curve", "stalled_obstacle", "occlusion_reveal", "cut_in")):
        sched.ingest(SessionRecord(session_id=f"s{idx}", scenario=raw, frame_count=1000, label_counts={}))
    grad = sched.evaluate_graduation()
    assert grad.scenarios_covered == 5


def test_r3_coarse_only_window_cannot_promote() -> None:
    """Nit 6: coarse/unknown-only sessions are capped below pass_score_min and cannot promote."""
    sched = CurriculumScheduler(current_tier="seed_bc")
    for idx in range(6):
        g = sched.ingest(
            SessionRecord(
                session_id=f"coarse_{idx}",
                scenario=SCENARIOS[idx % len(SCENARIOS)],
                frame_count=1000,
                label_counts={"lane_drift": 3},
            )
        )
        assert g.status == "warn"
        assert g.score < sched.config.pass_score_min
    grad = sched.evaluate_graduation()
    assert grad.action != "promote"
