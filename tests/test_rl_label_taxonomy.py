"""Unit and real-clip tests for ``python.rl.label_taxonomy``."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.debug.gt_geom import ego_center_x
from python.rl.label_taxonomy import (
    ALL_LABELS,
    CATEGORIES,
    DEFAULT_THRESHOLDS,
    HUD_SHORT_LABELS,
    LABELS_BY_CATEGORY,
    SEVERITIES,
    SEVERITY_RANK,
    SIGN_CONVENTIONS,
    TAXONOMY,
    FrameObservation,
    TaxonomyThresholds,
    classify_clip_dir,
    classify_frame,
    classify_sequence,
    extract_frame_observation,
    extract_lane_geometry,
    get_label_spec,
    hud_short_label,
    make_event_id,
    max_severity,
)

EXPECTED_39_LABELS: tuple[str, ...] = (
    # Lateral (6)
    "lane_drift_left",
    "lane_drift_right",
    "crossed_centerline_left",
    "crossed_shoulder_right",
    "off_road_left",
    "off_road_right",
    # Turning / curvature (9)
    "understeer_left",
    "understeer_right",
    "oversteer_left",
    "oversteer_right",
    "cut_corner_left",
    "cut_corner_right",
    "wide_turn_left",
    "wide_turn_right",
    "wrong_turn_direction",
    # Longitudinal / lead-car (10)
    "stopped_car_overshoot",
    "late_braking_lead_car",
    "tailgating_lead_car",
    "cut_in_late_yield",
    "phantom_brake",
    "unnecessary_hard_brake",
    "harsh_accel",
    "speeding_over_limit",
    "too_slow_impeding",
    "longitudinal_jerk",
    # Intersection / signal / route (5)
    "stop_sign_overshoot",
    "stop_sign_rolling",
    "red_light_violation",
    "missed_route_turn",
    "wrong_lane_for_turn",
    # Stability / safety (9)
    "harsh_steer_left",
    "harsh_steer_right",
    "steering_oscillation",
    "spinout_yaw",
    "collision_front",
    "collision_side_left",
    "collision_side_right",
    "collision_rear",
    "aeb_triggered",
)


def test_taxonomy_completeness_and_metadata() -> None:
    assert len(ALL_LABELS) == 39
    assert set(ALL_LABELS) == set(EXPECTED_39_LABELS)
    assert "lane_drift" not in TAXONOMY
    with pytest.raises(KeyError):
        get_label_spec("lane_drift")

    assert SEVERITIES == ("good", "non_ideal", "bad", "critical")
    assert SEVERITY_RANK == {"good": 0, "non_ideal": 1, "bad": 2, "critical": 3}
    assert set(CATEGORIES) == {"lateral", "turning", "longitudinal", "intersection", "stability"}
    assert sum(len(v) for v in LABELS_BY_CATEGORY.values()) == 39

    # HUD short labels: unique, non-empty, ASCII (cp1252-safe), concise.
    shorts = list(HUD_SHORT_LABELS.values())
    assert len(shorts) == len(set(shorts)) == 39
    for name, spec in TAXONOMY.items():
        assert spec.name == name
        assert spec.category in CATEGORIES
        assert spec.default_severity in ("non_ideal", "bad", "critical")
        assert spec.direction in ("left", "right", "none")
        assert 1 <= len(spec.hud_short) <= 12
        spec.hud_short.encode("ascii")
        assert hud_short_label(name) == spec.hud_short
        if name.endswith("_left"):
            assert spec.direction == "left"
        elif name.endswith("_right"):
            assert spec.direction == "right"

    for key in (
        "lane_offset_m",
        "lane_gt_x_m",
        "heading_err_rad",
        "steer",
        "yaw_rate_rad_s",
        "curvature_inv_m",
    ):
        assert key in SIGN_CONVENTIONS and SIGN_CONVENTIONS[key]


def test_severity_and_event_id_helpers() -> None:
    assert max_severity([]) == "good"
    assert max_severity(["good", "non_ideal"]) == "non_ideal"
    assert max_severity(["non_ideal", "bad", "good"]) == "bad"
    assert max_severity(["bad", "critical", "non_ideal"]) == "critical"
    with pytest.raises(ValueError):
        max_severity(["unknown"])

    assert make_event_id("clip015", 0) == "clip015_ev_0000"
    assert make_event_id("clip_000_cut_in_west_coast_usa", 42) == "clip_000_cut_in_west_coast_usa_ev_0042"
    assert make_event_id("   ", 3) == "unknown_clip_ev_0003"
    with pytest.raises(ValueError):
        make_event_id("clip015", -1)
    with pytest.raises(ValueError):
        make_event_id("clip015", True)  # type: ignore[arg-type]


def test_clean_frame_is_good() -> None:
    obs = FrameObservation(
        frame_idx=5,
        timestamp_s=1.0,
        speed_mps=12.0,
        speed_limit_mps=14.0,
        yaw_rate_rad_s=0.0,
        steer=0.0,
        steer_rate_per_s=0.0,
        a_lon_mps2=0.1,
        jerk_lon_mps3=0.2,
        lane_offset_m=0.05,
        lane_width_m=3.6,
        curvature_inv_m=0.0,
        off_road=False,
        lead_dist_m=30.0,
        lead_speed_mps=12.0,
        damage=0.0,
        damage_delta=0.0,
    )
    fc = classify_frame(obs)
    assert fc.labels == ()
    assert fc.hud_labels == ()
    assert fc.severity == "good"


def test_all_lateral_labels_directional() -> None:
    # Lane width 3.6 -> half_w = 1.8.
    # +lane_offset_m = RIGHT, -lane_offset_m = LEFT.
    cases = [
        (-0.60, False, "lane_drift_left", "non_ideal"),
        (+0.60, False, "lane_drift_right", "non_ideal"),
        (-1.85, False, "crossed_centerline_left", "bad"),
        (+1.85, False, "crossed_shoulder_right", "bad"),
        (-2.25, False, "off_road_left", "critical"),
        (+2.25, False, "off_road_right", "critical"),
        (-0.20, True, "off_road_left", "critical"),
        (+0.20, True, "off_road_right", "critical"),
    ]
    for offset, off_road, expected, exp_sev in cases:
        fc = classify_frame(
            FrameObservation(
                lane_offset_m=offset,
                lane_width_m=3.6,
                off_road=off_road,
            )
        )
        assert fc.labels == (expected,), f"offset={offset} off_road={off_road} -> {fc.labels}"
        assert fc.severity == exp_sev
        assert fc.hud_labels == (HUD_SHORT_LABELS[expected],)


def test_all_turning_and_curvature_labels() -> None:
    # Left curve (+curvature): expected yaw > 0, BeamNG steer < 0.
    # Right curve (-curvature): expected yaw < 0, BeamNG steer > 0.
    speed = 10.0
    curv_l = +0.05  # expected_yaw = +0.50 rad/s
    curv_r = -0.05  # expected_yaw = -0.50 rad/s

    assert "understeer_left" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_l, steer=-0.30, yaw_rate_rad_s=+0.15)
    ).labels
    assert "understeer_right" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_r, steer=+0.30, yaw_rate_rad_s=-0.15)
    ).labels
    assert "oversteer_left" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_l, steer=-0.20, yaw_rate_rad_s=+0.90)
    ).labels
    assert "oversteer_right" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_r, steer=+0.20, yaw_rate_rad_s=-0.90)
    ).labels

    # Cut corner (inside) vs wide turn (outside)
    assert "cut_corner_left" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_l, steer=-0.20, yaw_rate_rad_s=+0.50, lane_offset_m=-0.70)
    ).labels
    assert "wide_turn_left" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_l, steer=-0.20, yaw_rate_rad_s=+0.50, lane_offset_m=+0.70)
    ).labels
    assert "cut_corner_right" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_r, steer=+0.20, yaw_rate_rad_s=-0.50, lane_offset_m=+0.70)
    ).labels
    assert "wide_turn_right" in classify_frame(
        FrameObservation(speed_mps=speed, curvature_inv_m=curv_r, steer=+0.20, yaw_rate_rad_s=-0.50, lane_offset_m=-0.70)
    ).labels

    # Wrong turn direction: required left but steering right (+steer), and vice versa.
    assert "wrong_turn_direction" in classify_frame(
        FrameObservation(speed_mps=speed, required_turn_dir="left", steer=+0.25)
    ).labels
    assert "wrong_turn_direction" in classify_frame(
        FrameObservation(speed_mps=speed, required_turn_dir="right", steer=-0.25)
    ).labels
    # Matching required turn direction does NOT trigger wrong_turn_direction.
    assert "wrong_turn_direction" not in classify_frame(
        FrameObservation(speed_mps=speed, required_turn_dir="left", steer=-0.25)
    ).labels


def test_all_longitudinal_and_lead_car_labels() -> None:
    # 1. stopped_car_overshoot (both physical stopping distance and explicit overshoot)
    assert "stopped_car_overshoot" in classify_frame(
        FrameObservation(speed_mps=10.0, lead_dist_m=6.0, lead_speed_mps=0.0)
    ).labels
    assert "stopped_car_overshoot" in classify_frame(
        FrameObservation(speed_mps=5.0, predicted_stop_overshoot_m=2.3)
    ).labels

    # 2. late_braking_lead_car
    assert "late_braking_lead_car" in classify_frame(
        FrameObservation(speed_mps=15.0, lead_dist_m=10.0, lead_speed_mps=8.0, a_lon_mps2=-4.2)
    ).labels

    # 3. tailgating_lead_car
    assert "tailgating_lead_car" in classify_frame(
        FrameObservation(speed_mps=15.0, lead_dist_m=8.0, lead_speed_mps=15.0)
    ).labels

    # 4. cut_in_late_yield
    assert "cut_in_late_yield" in classify_frame(
        FrameObservation(speed_mps=14.0, lead_dist_m=10.0, lead_speed_mps=8.0, cut_in_active=True, brake=0.05)
    ).labels

    # 5. phantom_brake (braking on clear straight road)
    fc_ph = classify_frame(
        FrameObservation(speed_mps=12.0, brake=0.45, a_lon_mps2=-3.8)
    )
    assert "phantom_brake" in fc_ph.labels
    # Not phantom brake when a lead car is close ahead.
    assert "phantom_brake" not in classify_frame(
        FrameObservation(speed_mps=12.0, brake=0.45, a_lon_mps2=-3.8, lead_dist_m=15.0, lead_speed_mps=6.0)
    ).labels

    # 6. unnecessary_hard_brake (hard brake with generous TTC)
    assert "unnecessary_hard_brake" in classify_frame(
        FrameObservation(speed_mps=12.0, a_lon_mps2=-6.0, lead_dist_m=50.0, lead_speed_mps=11.0)
    ).labels

    # 7. harsh_accel
    assert "harsh_accel" in classify_frame(FrameObservation(speed_mps=8.0, a_lon_mps2=4.5)).labels

    # 8. speeding_over_limit
    assert "speeding_over_limit" in classify_frame(
        FrameObservation(speed_mps=20.0, speed_limit_mps=15.0)
    ).labels

    # 9. too_slow_impeding (and suppressed when accelerating from rest)
    assert "too_slow_impeding" in classify_frame(
        FrameObservation(speed_mps=4.0, speed_limit_mps=15.0, a_lon_mps2=0.0)
    ).labels
    assert "too_slow_impeding" not in classify_frame(
        FrameObservation(speed_mps=4.0, speed_limit_mps=15.0, a_lon_mps2=1.5)
    ).labels

    # 10. longitudinal_jerk
    assert "longitudinal_jerk" in classify_frame(FrameObservation(jerk_lon_mps3=-7.5)).labels


def test_all_intersection_signal_route_labels() -> None:
    assert "stop_sign_overshoot" in classify_frame(
        FrameObservation(speed_mps=5.0, stop_sign_dist_m=-1.5, stop_sign_stopped_before=False)
    ).labels
    assert "stop_sign_rolling" in classify_frame(
        FrameObservation(speed_mps=2.5, stop_sign_dist_m=0.5, stop_sign_stopped_before=False)
    ).labels
    # Stopped before crossing suppresses both stop-sign violations.
    fc_ok = classify_frame(
        FrameObservation(speed_mps=2.5, stop_sign_dist_m=-1.2, stop_sign_stopped_before=True)
    )
    assert "stop_sign_overshoot" not in fc_ok.labels
    assert "stop_sign_rolling" not in fc_ok.labels

    assert "red_light_violation" in classify_frame(
        FrameObservation(speed_mps=6.0, red_light_active=True, red_light_dist_m=-1.0)
    ).labels
    assert "missed_route_turn" in classify_frame(
        FrameObservation(missed_route_turn=True)
    ).labels
    assert "missed_route_turn" in classify_frame(
        FrameObservation(route_turn_overshoot_m=6.0)
    ).labels
    assert "wrong_lane_for_turn" in classify_frame(
        FrameObservation(wrong_lane_for_turn=True)
    ).labels


def test_all_stability_and_safety_labels() -> None:
    # Harsh steer left (-) vs right (+)
    assert "harsh_steer_left" in classify_frame(
        FrameObservation(speed_mps=10.0, steer_rate_per_s=-3.0)
    ).labels
    assert "harsh_steer_right" in classify_frame(
        FrameObservation(speed_mps=10.0, steer_rate_per_s=+3.0)
    ).labels

    # Steering oscillation via sequence history
    osc_steers = [0.0, -0.25, +0.25, -0.25, +0.25]
    osc_obs = [
        FrameObservation(frame_idx=i, timestamp_s=0.2 * i, speed_mps=10.0, steer=s)
        for i, s in enumerate(osc_steers)
    ]
    osc_res = classify_sequence("osc_clip", osc_obs)
    assert "steering_oscillation" in osc_res.label_counts

    # Spinout (yaw rate or slip angle)
    assert "spinout_yaw" in classify_frame(
        FrameObservation(speed_mps=10.0, yaw_rate_rad_s=1.5)
    ).labels
    assert "spinout_yaw" in classify_frame(
        FrameObservation(speed_mps=10.0, slip_angle_rad=-0.6)
    ).labels

    # Collisions (all 4 sides)
    for side, expected in (
        ("front", "collision_front"),
        ("left", "collision_side_left"),
        ("right", "collision_side_right"),
        ("rear", "collision_rear"),
    ):
        fc = classify_frame(FrameObservation(damage_delta=0.05, collision_side=side))
        assert expected in fc.labels
        assert fc.severity == "critical"

    # AEB triggered
    fc_aeb = classify_frame(FrameObservation(aeb_active=True))
    assert "aeb_triggered" in fc_aeb.labels
    assert fc_aeb.severity == "critical"


def test_nested_gt_row_tech_lane_gt_extraction() -> None:
    # Exact round-trip against gt_geom.ego_center_x!
    true_offset = +0.75  # ego 0.75 m RIGHT of lane center
    true_heading = +0.08  # ego pointing LEFT of road
    true_width = 3.8
    half = 0.5 * true_width
    ys = (5.0, 10.0, 20.0, 30.0)
    lane_gt: list[float] = []
    valid: list[float] = []
    for y in ys:
        cx = ego_center_x(true_offset, true_heading, y)
        lane_gt.extend([cx, cx - half, cx + half])
        valid.extend([1.0, 1.0, 1.0])
    lane_gt.extend([true_heading, 1.0])
    valid.extend([1.0, 1.0])

    nested_row = {
        "i": 42,
        "t": 100.0,
        "tech": {
            "lane_gt": lane_gt,
            "lane_gt_valid": valid,
            "gt_lookahead_m": list(ys),
            "heading_err_rad": true_heading,
            "off_road": False,
        },
    }
    geom = extract_lane_geometry(nested_row)
    assert geom.lane_offset_m == pytest.approx(true_offset, abs=1e-6)
    assert geom.lane_width_m == pytest.approx(true_width, abs=1e-6)
    assert geom.heading_err_rad == pytest.approx(true_heading, abs=1e-6)
    assert geom.valid_lookaheads == 4
    assert geom.curvature_inv_m == pytest.approx(0.0, abs=1e-6)

    # Flat fallback also works.
    flat_geom = extract_lane_geometry(nested_row["tech"])
    assert flat_geom.lane_offset_m == pytest.approx(true_offset, abs=1e-6)

    # Curved left road (-x bends more negative with y^2) => positive curvature.
    curv_gt: list[float] = []
    for y in ys:
        cx = -0.02 * (y * y)  # kappa = +0.04 1/m (left curve)
        curv_gt.extend([cx, cx - 1.8, cx + 1.8])
    curv_gt.extend([float("nan"), 1.0])
    curv_valid = [1.0] * 12 + [0.0, 1.0]
    g_curv = extract_lane_geometry({"tech": {"lane_gt": curv_gt, "lane_gt_valid": curv_valid}})
    assert g_curv.curvature_inv_m is not None and g_curv.curvature_inv_m > 0.03

    # Invalid / all-NaN lane_gt must NOT be treated as centered (offset must be None).
    nan_row = {
        "tech": {
            "lane_gt": [float("nan")] * 13 + [0.0],
            "lane_gt_valid": [0.0] * 13 + [1.0],
            "off_road": None,
        }
    }
    g_nan = extract_lane_geometry(nan_row)
    assert g_nan.lane_offset_m is None
    assert g_nan.valid_lookaheads == 0


def test_sequence_merging_determinism_and_stop_memory() -> None:
    # 1-frame gap merged with merge_gap_frames=1; 2-frame gap split into 2 events.
    obs = [
        FrameObservation(frame_idx=0, timestamp_s=0.0, lane_offset_m=-0.7, lane_width_m=3.6),
        FrameObservation(frame_idx=1, timestamp_s=0.2, lane_offset_m=0.0, lane_width_m=3.6),
        FrameObservation(frame_idx=2, timestamp_s=0.4, lane_offset_m=-0.8, lane_width_m=3.6),
        FrameObservation(frame_idx=3, timestamp_s=0.6, lane_offset_m=0.0, lane_width_m=3.6),
        FrameObservation(frame_idx=4, timestamp_s=0.8, lane_offset_m=0.0, lane_width_m=3.6),
        FrameObservation(frame_idx=5, timestamp_s=1.0, lane_offset_m=-0.9, lane_width_m=3.6),
    ]
    res1 = classify_sequence("my_clip", obs, merge_gap_frames=1)
    res2 = classify_sequence("my_clip", obs, merge_gap_frames=1)
    assert json.dumps(res1.to_dict(), sort_keys=True) == json.dumps(res2.to_dict(), sort_keys=True)
    assert len(res1.events) == 2
    assert res1.events[0].event_id == "my_clip_ev_0000"
    assert (res1.events[0].start_frame, res1.events[0].end_frame) == (0, 2)
    assert res1.events[1].event_id == "my_clip_ev_0001"
    assert (res1.events[1].start_frame, res1.events[1].end_frame) == (5, 5)

    # Full stop before stop sign suppresses overshoot on subsequent crossing.
    stop_obs = [
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=0.1, stop_sign_dist_m=1.5),
        FrameObservation(frame_idx=1, timestamp_s=0.5, speed_mps=3.0, stop_sign_dist_m=-1.5),
    ]
    stop_res = classify_sequence("stop_ok", stop_obs)
    assert "stop_sign_overshoot" not in stop_res.label_counts
    assert "stop_sign_rolling" not in stop_res.label_counts

    with pytest.raises(ValueError):
        classify_sequence("bad", obs, merge_gap_frames=-1)


def test_extract_frame_observation_cut_in_and_nan_resilience() -> None:
    # Traffic car moves from lat=+3.5 (adjacent right lane) to lat=+0.5 (ego corridor).
    base_state = {
        "i": 0,
        "t": 10.0,
        "ego": {"speed_mps": 15.0, "yaw_rate": 0.0, "damage": 0.0, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "sim_t": 1.0},
        "wheel": {"steer": 0.0},
        "pedals": {"throttle": 0.2, "brake": 0.0},
        "road": {"lane_width_m": 3.6},
        "traffic": [{"id": 7, "pos": [3.5, 16.0, 0.0], "vel": [0.0, 8.0, 0.0], "length_m": 4.5, "width_m": 2.0}],
    }
    obs0, tmap0 = extract_frame_observation(base_state)
    state1 = {
        **base_state,
        "i": 1,
        "t": 10.2,
        "ego": {**base_state["ego"], "sim_t": 1.2},
        "traffic": [{"id": 7, "pos": [0.4, 15.0, 0.0], "vel": [0.0, 8.0, 0.0], "length_m": 4.5, "width_m": 2.0}],
    }
    obs1, _ = extract_frame_observation(state1, prev_obs=obs0, prev_traffic_by_id=tmap0)
    assert obs1.cut_in_active is True
    fc1 = classify_frame(obs1)
    assert "cut_in_late_yield" in fc1.labels

    # NaN / Inf resilience: no exceptions, no false labels.
    nan = float("nan")
    inf = float("inf")
    fc_nan = classify_frame(
        FrameObservation(
            speed_mps=nan,
            yaw_rate_rad_s=inf,
            slip_angle_rad=-inf,
            a_lon_mps2=nan,
            jerk_lon_mps3=inf,
            steer=nan,
            steer_rate_per_s=inf,
            brake=nan,
            lane_offset_m=nan,
            lane_width_m=nan,
            curvature_inv_m=nan,
            speed_limit_mps=nan,
            lead_dist_m=nan,
            lead_speed_mps=nan,
            damage_delta=nan,
        )
    )
    assert fc_nan.labels == ()
    assert fc_nan.severity == "good"


@pytest.mark.parametrize(
    "clip_path,expected_id,min_frames",
    [
        (
            Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"),
            "clip_000_cut_in_west_coast_usa",
            200,
        ),
        (
            Path("/workspace/rv-preview/v2src/clip015"),
            "clip015",
            150,
        ),
    ],
)
def test_real_clips_read_only(clip_path: Path, expected_id: str, min_frames: int) -> None:
    if not (clip_path / "state.jsonl").is_file():
        pytest.skip(f"real clip not mounted on this runner: {clip_path}")
    res = classify_clip_dir(clip_path)
    assert res.clip_id == expected_id
    assert res.frame_count >= min_frames
    assert res.worst_severity in SEVERITIES
    assert sum(res.severity_counts.values()) == res.frame_count
    # All emitted event IDs are properly namespaced and labels are valid taxonomy members.
    for idx, ev in enumerate(res.events):
        assert ev.event_id == f"{expected_id}_ev_{idx:04d}"
        assert ev.label in TAXONOMY
        assert ev.label != "lane_drift"
        assert ev.hud_short == HUD_SHORT_LABELS[ev.label]
        assert ev.start_frame <= ev.end_frame
    # Determinism check on real clip.
    res_again = classify_clip_dir(clip_path)
    assert res.to_dict() == res_again.to_dict()
    if expected_id == "clip_000_cut_in_west_coast_usa":
        # clip_000 has nested gt_row["tech"]["lane_gt"] valid frames (f242..f268) showing rightward drift.
        assert "lane_drift_right" in res.label_counts




def test_edge_branches_and_negative_guards(tmp_path: Path) -> None:
    # 2-point extrapolation when heading_err_rad is absent:
    # c(y) = -1.0 + 0.05*y => c(5)=-0.75, c(10)=-0.50 => c(0)=-1.0 => lane_offset_m=+1.0.
    gt_2pt = [-0.75, -2.55, 1.05, -0.50, -2.30, 1.30] + [float("nan")] * 7 + [1.0]
    valid_2pt = [1.0] * 6 + [0.0] * 7 + [1.0]
    g2 = extract_lane_geometry({"tech": {"lane_gt": gt_2pt, "lane_gt_valid": valid_2pt}})
    assert g2.lane_offset_m == pytest.approx(1.0, abs=1e-6)
    assert g2.valid_lookaheads == 2

    # Single-lookahead fallback (only 5m valid) => -center_x_5m.
    gt_1pt = [0.65, -1.15, 2.45] + [float("nan")] * 10 + [1.0]
    valid_1pt = [1.0] * 3 + [0.0] * 10 + [1.0]
    g1 = extract_lane_geometry({"tech": {"lane_gt": gt_1pt, "lane_gt_valid": valid_1pt}})
    assert g1.lane_offset_m == pytest.approx(-0.65, abs=1e-6)
    assert g1.valid_lookaheads == 1

    # off_road=True side fallback via heading_err_rad and steer when lane_offset_m is None.
    assert "off_road_left" in classify_frame(FrameObservation(off_road=True, heading_err_rad=+0.2)).labels
    assert "off_road_right" in classify_frame(FrameObservation(off_road=True, heading_err_rad=-0.2)).labels
    assert "off_road_left" in classify_frame(FrameObservation(off_road=True, steer=-0.3)).labels
    assert "off_road_right" in classify_frame(FrameObservation(off_road=True, steer=+0.3)).labels

    # wrong_turn_direction inferred from road curvature when required_turn_dir is None.
    assert "wrong_turn_direction" in classify_frame(
        FrameObservation(speed_mps=10.0, curvature_inv_m=+0.05, steer=+0.25)
    ).labels
    assert "wrong_turn_direction" in classify_frame(
        FrameObservation(speed_mps=10.0, curvature_inv_m=-0.05, steer=-0.25)
    ).labels
    assert "wrong_turn_direction" not in classify_frame(
        FrameObservation(speed_mps=10.0, curvature_inv_m=+0.05, steer=-0.25)
    ).labels

    # late_braking_lead_car unbraked branch (ttc <= 1.5, brake < 0.25).
    assert "late_braking_lead_car" in classify_frame(
        FrameObservation(speed_mps=15.0, lead_dist_m=10.0, lead_speed_mps=5.0, brake=0.05)
    ).labels

    # Necessary hard braking (short TTC) must NOT be flagged as unnecessary_hard_brake.
    assert "unnecessary_hard_brake" not in classify_frame(
        FrameObservation(speed_mps=15.0, a_lon_mps2=-6.5, lead_dist_m=12.0, lead_speed_mps=5.0)
    ).labels

    # Smooth monotonic steering and tiny jitter must NOT trigger steering_oscillation.
    smooth = [
        FrameObservation(frame_idx=i, timestamp_s=0.2 * i, speed_mps=10.0, steer=0.05 * i)
        for i in range(6)
    ]
    assert "steering_oscillation" not in classify_sequence("smooth", smooth).label_counts
    jitter = [
        FrameObservation(frame_idx=i, timestamp_s=0.2 * i, speed_mps=10.0, steer=0.03 * (1 if i % 2 else -1))
        for i in range(8)
    ]
    assert "steering_oscillation" not in classify_sequence("jitter", jitter).label_counts

    # Missing state.jsonl raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        classify_clip_dir(tmp_path)



def test_sparse_traffic_carry_forward_synthetic() -> None:
    """Major fix: unpolled None traffic rows carry lead car forward with (vx, vy) * dt."""
    from python.rl.label_taxonomy import carry_forward_sparse_traffic

    # Pattern: T, None, None (matches real clip015 ~1-in-3 logging cadence).
    states = [
        {
            "i": 0,
            "t": 0.0,
            "ego": {"pos": [0.0, 0.0, 0.0], "vel": [0.0, 8.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 8.0},
            "pedals": {"brake": 0.5, "throttle": 0.0, "steer": 0.0},
            "traffic": [{"id": 1, "pos": [0.0, 15.0, 0.0], "vel": [1.0, 2.0, 0.0]}],
        },
        {
            "i": 1,
            "t": 0.2,
            "ego": {"pos": [0.0, 1.6, 0.0], "vel": [0.0, 6.5, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 6.5},
            "pedals": {"brake": 0.5, "throttle": 0.0, "steer": 0.0},
            "traffic": None,
        },
        {
            "i": 2,
            "t": 0.4,
            "ego": {"pos": [0.0, 2.8, 0.0], "vel": [0.0, 5.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 5.0},
            "pedals": {"brake": 0.5, "throttle": 0.0, "steer": 0.0},
            "traffic": None,
        },
    ]
    carried = carry_forward_sparse_traffic(states, max_stale_s=1.0)
    assert len(carried[1]["traffic"]) == 1
    assert len(carried[2]["traffic"]) == 1
    # Lead vehicle position advanced by (vx, vy) * dt: x=0+1*0.4=0.4 (kills n13), y=15+2*0.4=15.8.
    assert carried[2]["traffic"][0]["pos"][0] == pytest.approx(0.4)
    assert carried[2]["traffic"][0]["pos"][1] == pytest.approx(15.8)

    obs_list = []
    prev_obs = None
    prev_tr: dict = {}
    for row in carried:
        obs, prev_tr = extract_frame_observation(row, prev_obs=prev_obs, prev_traffic_by_id=prev_tr)
        obs_list.append(obs)
        prev_obs = obs
    res = classify_sequence("sparse_clip", obs_list)
    for fc in res.frames:
        assert "phantom_brake" not in fc.labels
        assert "unnecessary_hard_brake" not in fc.labels


def test_clip015_no_false_phantom_brake_f156_173() -> None:
    """Real clip015 regression: braking for real lead car on f156-173 must not trigger phantom/unnecessary brake."""
    clip015 = Path("/workspace/rv-preview/v2src/clip015")
    if not clip015.is_dir():
        pytest.skip("clip015 not present")
    res = classify_clip_dir(clip015)
    for fc in res.frames:
        if 156 <= fc.frame_idx <= 173:
            assert "phantom_brake" not in fc.labels, f"false phantom_brake at f{fc.frame_idx}"
            assert "unnecessary_hard_brake" not in fc.labels, f"false unnecessary_hard_brake at f{fc.frame_idx}"


def test_clip000_worst_severity_critical() -> None:
    """Kills m08: clip_000 has red_light_violation -> worst_severity must be critical."""
    clip000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
    if not clip000.is_dir():
        pytest.skip("clip_000 not present")
    res = classify_clip_dir(clip000)
    assert res.worst_severity == "critical"


def test_stop_sign_memory_resets_for_next_sign_without_none_gap() -> None:
    """Minor fix: stopping at sign 1 must not suppress rolling/overshoot at sign 2 when dist stays non-None."""
    seq = [
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=0.1, stop_sign_dist_m=1.0),
        FrameObservation(frame_idx=1, timestamp_s=0.5, speed_mps=3.0, stop_sign_dist_m=-2.0),
        FrameObservation(frame_idx=2, timestamp_s=1.0, speed_mps=6.0, stop_sign_dist_m=-9.0),
        FrameObservation(frame_idx=3, timestamp_s=1.5, speed_mps=6.0, stop_sign_dist_m=12.0),
        FrameObservation(frame_idx=4, timestamp_s=2.0, speed_mps=6.0, stop_sign_dist_m=2.0),
        FrameObservation(frame_idx=5, timestamp_s=2.5, speed_mps=6.0, stop_sign_dist_m=-2.0),
    ]
    res = classify_sequence("two_signs", seq)
    assert "stop_sign_rolling" in res.frames[4].labels
    assert "stop_sign_overshoot" in res.frames[5].labels


def test_mutant_killers_lane_gt_valid_mask_and_heading_slot12() -> None:
    """Kills m06 (lane_gt valid mask) and m23 (heading slot 12 valid mask)."""
    from python.rl.label_taxonomy import extract_lane_geometry

    # Lookahead center slots are 0, 3, 6, 9; slot 3 has finite 9.9 but valid[3]==0.
    # Heading slot 12 has finite 0.5 but valid[12]==0.
    lane_gt = [0.2, -1.6, 2.0, 9.9, 0.0, 0.0, 0.2, -1.6, 2.0, 0.2, -1.6, 2.0, 0.5, 3.6]
    valid = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 1]
    row = {"tech": {"lane_gt": lane_gt, "lane_gt_valid": valid}}
    dec = extract_lane_geometry(row)
    assert dec.valid_lookaheads == 3
    assert dec.heading_err_rad is None
    assert dec.lane_offset_m == pytest.approx(-0.2)


def test_mutant_killer_m08_red_light_severity_critical() -> None:
    """Kills m08: red_light_violation severity must be critical (not bad)."""
    assert get_label_spec("red_light_violation").default_severity == "critical"
    fc = classify_frame(
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=8.0, red_light_active=True, red_light_dist_m=-1.5)
    )
    assert "red_light_violation" in fc.labels
    assert fc.severity == "critical"


def test_mutant_killer_m15_lane_drift_threshold_boundary() -> None:
    """Kills m15: lane_drift_m = 0.45 boundary (0.35 -> no drift, 0.45 -> lane_drift_right)."""
    fc_ok = classify_frame(
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=10.0, lane_offset_m=0.35, lane_width_m=3.6)
    )
    assert "lane_drift_right" not in fc_ok.labels
    fc_drift = classify_frame(
        FrameObservation(frame_idx=1, timestamp_s=0.1, speed_mps=10.0, lane_offset_m=0.45, lane_width_m=3.6)
    )
    assert "lane_drift_right" in fc_drift.labels


def test_mutant_killer_m24_sim_t_preferred_over_wall_clock() -> None:
    """Kills m24: dt_s and a_lon prefer sim_t delta over wall-clock t / dt_s."""
    row0 = {
        "i": 0,
        "t": 100.0,
        "dt_s": 0.5,
        "ego": {"pos": [0.0, 0.0, 0.0], "vel": [0.0, 5.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 5.0, "sim_t": 10.0},
    }
    row1 = {
        "i": 1,
        "t": 100.5,
        "dt_s": 0.5,
        "ego": {"pos": [0.0, 1.0, 0.0], "vel": [0.0, 5.1, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 5.1, "sim_t": 10.2},
    }
    obs0, tr0 = extract_frame_observation(row0)
    obs1, _ = extract_frame_observation(row1, prev_obs=obs0, prev_traffic_by_id=tr0)
    assert obs1.dt_s == pytest.approx(0.2)
    assert obs1.a_lon_mps2 == pytest.approx((5.1 - 5.0) / 0.2)


def test_logged_empty_traffic_clears_carry_forward_and_keeps_phantom_brake() -> None:
    """Minor P1: logged [] means 'no traffic' and clears saved snapshot; phantom_brake is kept."""
    from python.rl.label_taxonomy import carry_forward_sparse_traffic

    states = [
        {
            "i": 0,
            "t": 0.0,
            "ego": {"pos": [0.0, 0.0, 0.0], "vel": [0.0, 12.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 12.0},
            "pedals": {"brake": 0.0, "throttle": 0.2, "steer": 0.0},
            "traffic": [{"id": 1, "pos": [0.0, 20.0, 0.0], "vel": [0.0, 12.0, 0.0]}],
        },
        {
            "i": 1,
            "t": 0.3,
            "ego": {"pos": [0.0, 3.6, 0.0], "vel": [0.0, 10.5, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 10.5},
            "pedals": {"brake": 0.6, "throttle": 0.0, "steer": 0.0},
            "traffic": [],
        },
        {
            "i": 2,
            "t": 0.5,
            "ego": {"pos": [0.0, 6.0, 0.0], "vel": [0.0, 9.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 9.0},
            "pedals": {"brake": 0.6, "throttle": 0.0, "steer": 0.0},
            "traffic": None,
        },
    ]
    carried = carry_forward_sparse_traffic(states, max_stale_s=1.0)
    assert carried[1]["traffic"] == []
    assert carried[2]["traffic"] is None

    obs_list = []
    prev_obs = None
    prev_tr: dict = {}
    for row in carried:
        obs, prev_tr = extract_frame_observation(row, prev_obs=prev_obs, prev_traffic_by_id=prev_tr)
        obs_list.append(obs)
        prev_obs = obs
    res = classify_sequence("empty_logged", obs_list)
    assert "phantom_brake" in res.frames[1].labels
    assert "phantom_brake" in res.frames[2].labels


def test_carry_forward_staleness_and_edge_mutants(tmp_path: Path) -> None:
    """Kills n03, n04, n05, n06, n07, n09, n17, n18, n19."""
    import json
    from python.rl.label_taxonomy import carry_forward_sparse_traffic

    car = {"id": 1, "pos": [10.0, 20.0, 0.0], "vel": [1.0, 2.0, 0.0]}

    # n03: elapsed == 1.0s exact IS carried; 1.01s is NOT carried.
    exact = carry_forward_sparse_traffic(
        [
            {"t": 0.0, "traffic": [car]},
            {"t": 1.0, "traffic": None},
            {"t": 1.01, "traffic": None},
        ],
        max_stale_s=1.0,
    )
    assert exact[1]["traffic"] is not None
    assert exact[2]["traffic"] is None

    # n04: elapsed == 0.0s (duplicate timestamp) IS carried.
    dup_t = carry_forward_sparse_traffic([{"t": 2.0, "traffic": [car]}, {"t": 2.0, "traffic": None}])
    assert dup_t[1]["traffic"] is not None

    # n05: negative elapsed (backward time) is NOT carried.
    back_t = carry_forward_sparse_traffic([{"t": 5.0, "traffic": [car]}, {"t": 4.5, "traffic": None}])
    assert back_t[1]["traffic"] is None

    # n06 & n07: default max_stale_s=1.0 blocks 1.5s and 3.0s gaps.
    stale_def = carry_forward_sparse_traffic(
        [{"t": 0.0, "traffic": [car]}, {"t": 1.5, "traffic": None}, {"t": 3.0, "traffic": None}]
    )
    assert stale_def[1]["traffic"] is None
    assert stale_def[2]["traffic"] is None

    # n17: non-dict junk items in traffic list are dropped during snapshot advance.
    junk = carry_forward_sparse_traffic([{"t": 0.0, "traffic": [car, 5, "bad"]}, {"t": 0.5, "traffic": None}])
    assert len(junk[1]["traffic"]) == 1
    assert isinstance(junk[1]["traffic"][0], dict)

    # n18: rows without time keys fall back to idx * 0.1 (dt=0.1 -> x advances by +0.1).
    no_t = carry_forward_sparse_traffic([{"traffic": [car]}, {"traffic": None}])
    assert no_t[1]["traffic"][0]["pos"][0] == pytest.approx(10.1)

    # n19: sim_t is preferred over wall t (sim_t gap 5s > 1s blocks carry even though t gap is 0.2s).
    pref_sim = carry_forward_sparse_traffic(
        [
            {"sim_t": 0.0, "t": 100.0, "traffic": [car]},
            {"sim_t": 5.0, "t": 100.2, "traffic": None},
        ]
    )
    assert pref_sim[1]["traffic"] is None

    # n09: classify_clip_dir wires max_stale_s=1.0 (not 10s).
    # Stopped lead at y=40 stays 26m ahead of ego at y=14 across the 2.5s gap:
    # with max_stale_s=1.0 the lead expires -> phantom_brake emitted;
    # if mutated to max_stale_s=10.0 the lead stays carried at y=40 -> phantom_brake suppressed!
    clip_dir = tmp_path / "stale_clip"
    clip_dir.mkdir()
    rows = [
        {
            "i": 0,
            "t": 0.0,
            "sim_t": 0.0,
            "ego": {"pos": [0.0, 0.0, 0.0], "vel": [0.0, 6.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 6.0},
            "pedals": {"brake": 0.0, "throttle": 0.2, "steer": 0.0},
            "traffic": [{"id": 1, "pos": [0.0, 40.0, 0.0], "vel": [0.0, 0.0, 0.0]}],
        },
        {
            "i": 1,
            "t": 2.4,
            "sim_t": 2.4,
            "ego": {"pos": [0.0, 13.4, 0.0], "vel": [0.0, 6.0, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 6.0},
            "pedals": {"brake": 0.0, "throttle": 0.2, "steer": 0.0},
            "traffic": None,
        },
        {
            "i": 2,
            "t": 2.5,
            "sim_t": 2.5,
            "ego": {"pos": [0.0, 14.0, 0.0], "vel": [0.0, 5.2, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": 5.2},
            "pedals": {"brake": 0.6, "throttle": 0.0, "steer": 0.0},
            "traffic": None,
        },
    ]
    (clip_dir / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    clip_res = classify_clip_dir(clip_dir)
    assert "phantom_brake" in clip_res.frames[2].labels


def test_stop_sign_backup_and_reset_boundary_mutants() -> None:
    """Minor P2 + kills n21, n23, n27."""
    # Minor P2: backing away from the SAME stop sign after stopping must NOT reset stopped_near_sign.
    backup_seq = [
        FrameObservation(frame_idx=i, timestamp_s=0.1 * i, speed_mps=spd, stop_sign_dist_m=dist)
        for i, (spd, dist) in enumerate([(3.0, 6.0), (0.1, 2.0), (0.2, 8.5), (3.0, 2.0), (3.0, -1.0)])
    ]
    res_backup = classify_sequence("stop_backup", backup_seq)
    assert "stop_sign_rolling" not in res_backup.label_counts
    assert "stop_sign_overshoot" not in res_backup.label_counts

    # n21: negative-to-positive crossing (-2.0 -> +2.0, jump=4m) resets memory for the next sign.
    neg_to_pos = [
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=0.1, stop_sign_dist_m=2.0),
        FrameObservation(frame_idx=1, timestamp_s=0.5, speed_mps=3.0, stop_sign_dist_m=-2.0),
        FrameObservation(frame_idx=2, timestamp_s=1.0, speed_mps=3.0, stop_sign_dist_m=2.0),
        FrameObservation(frame_idx=3, timestamp_s=1.5, speed_mps=3.0, stop_sign_dist_m=-1.5),
    ]
    res_n21 = classify_sequence("stop_n21", neg_to_pos)
    assert "stop_sign_rolling" in res_n21.frames[2].labels
    assert "stop_sign_overshoot" in res_n21.frames[3].labels

    # n23: prev == 0.0 -> +3.0 resets memory (<= 0.0, not < 0.0).
    zero_to_pos = [
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=0.1, stop_sign_dist_m=0.0),
        FrameObservation(frame_idx=1, timestamp_s=0.5, speed_mps=3.0, stop_sign_dist_m=3.0),
    ]
    res_n23 = classify_sequence("stop_n23", zero_to_pos)
    assert "stop_sign_rolling" in res_n23.frames[1].labels

    # n27: -2.0 -> 0.0 at rolling speed does NOT reset (> 0.0, not >= 0.0).
    neg_to_zero = [
        FrameObservation(frame_idx=0, timestamp_s=0.0, speed_mps=0.1, stop_sign_dist_m=2.0),
        FrameObservation(frame_idx=1, timestamp_s=0.5, speed_mps=3.0, stop_sign_dist_m=-2.0),
        FrameObservation(frame_idx=2, timestamp_s=1.0, speed_mps=3.0, stop_sign_dist_m=0.0),
    ]
    res_n27 = classify_sequence("stop_n27", neg_to_zero)
    assert "stop_sign_rolling" not in res_n27.frames[2].labels

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q", "-W", "error"]))
