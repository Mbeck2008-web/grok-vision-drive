#!/usr/bin/env python3
"""Offline unit & invariant tests for Closed-loop RL Phase 2:
  - python/rl/hindsight_relabeler.py
  - python/rl/replay_buffer.py

CPU-only, torch-free, zero external clip files required in CI.
Optionally supports --real-clip <dir> for manual verification on recorded BeamNG clips.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.train.plan_labels import (  # noqa: E402
    DEFAULT_ACCEL_LOOKAHEAD_S,
    DEFAULT_STEER_LOOKAHEAD_S,
    PLAN_FEAT,
    PLAN_HORIZON_S,
    PLAN_STEPS,
    PLAN_T_IDXS,
    extract_lookahead_action,
    extract_plan_labels,
    wrap_yaw,
)
from python.rl.hindsight_relabeler import (  # noqa: E402
    FlaggedSegment,
    PlanTarget,
    RelabelConfig,
    RelabeledSegment,
    load_clip_rows,
    relabel_clip,
    relabel_segment,
)
from python.rl.replay_buffer import (  # noqa: E402
    MixedReplayBuffer,
    ReplayEntry,
    RetrainTriggerConfig,
    RetrainTriggerDecision,
)


def _make_synthetic_drive(
    *,
    duration_s: float = 35.0,
    dt: float = 0.1,
    speed_mps: float = 12.0,
    accel_mps2: float = 0.0,
    yaw_rate_rps: float = 0.0,
    drift_start_s: float | None = None,
    drift_peak_m: float = 0.0,
    drift_duration_s: float = 4.0,
    osc_start_s: float | None = None,
    osc_amp_m: float = 0.0,
    damage_at_s: float | None = None,
    damage_val: float = 0.0,
    off_road_at_s: float | None = None,
    spin_at_s: float | None = None,
    spin_yaw_rate: float = 0.0,
    lead_ttc_at_s: float | None = None,
    lead_dist_m: float = 100.0,
    lead_speed_mps: float = 0.0,
    include_gt: bool = True,
    start_sim_t: float = 100.0,
) -> tuple[list[dict], list[dict]]:
    """Generate a physically consistent synthetic BeamNG state.jsonl + gt.jsonl pair.

    Base road runs along world +Y (heading theta = pi/2), so:
      - world +X is ego right (+x in GVD ego frame)
      - world +Y is ego forward (+y in GVD ego frame)
    When yaw_rate_rps != 0, ego drives a constant-curvature arc (CCW for > 0, i.e. left turn).
    """
    n = int(round(duration_s / dt)) + 1
    state_rows: list[dict] = []
    gt_rows: list[dict] = []

    wx, wy = 0.0, 0.0
    theta = math.pi / 2.0  # facing +Y

    xs: list[float] = []
    ys: list[float] = []
    ths: list[float] = []
    vs: list[float] = []
    yrs: list[float] = []

    for i in range(n):
        t_rel = i * dt
        v_cur = max(0.0, speed_mps + accel_mps2 * t_rel)
        yr_cur = yaw_rate_rps
        if spin_at_s is not None and abs(t_rel - spin_at_s) <= 0.5:
            yr_cur = spin_yaw_rate
        lat_off = 0.0
        if drift_start_s is not None and t_rel >= drift_start_s:
            u = min(1.0, (t_rel - drift_start_s) / max(drift_duration_s, 0.1))
            lat_off = drift_peak_m * (3.0 * u * u - 2.0 * u * u * u)
        if osc_start_s is not None and t_rel >= osc_start_s:
            tau = t_rel - osc_start_s
            lat_off += osc_amp_m * math.sin(2.0 * math.pi * 0.45 * tau) * math.exp(-0.15 * tau)

        xs.append(wx + lat_off)
        ys.append(wy)
        ths.append(theta)
        vs.append(v_cur)
        yrs.append(yr_cur)

        wx += v_cur * math.cos(theta) * dt
        wy += v_cur * math.sin(theta) * dt
        theta = float(wrap_yaw(theta + yr_cur * dt))

    if drift_start_s is not None or osc_start_s is not None:
        for i in range(n):
            i0 = max(0, i - 1)
            i1 = min(n - 1, i + 1)
            dx = xs[i1] - xs[i0]
            dy = ys[i1] - ys[i0]
            if math.hypot(dx, dy) > 1e-6:
                ths[i] = float(wrap_yaw(math.atan2(dy, dx)))
        for i in range(n):
            i0 = max(0, i - 1)
            i1 = min(n - 1, i + 1)
            dth = float(wrap_yaw(ths[i1] - ths[i0]))
            if spin_at_s is None or abs(i * dt - spin_at_s) > 0.5:
                yrs[i] = dth / max((i1 - i0) * dt, 1e-6)

    for i in range(n):
        t_rel = i * dt
        sim_t = start_sim_t + t_rel
        dmg = 0.0
        if damage_at_s is not None and t_rel >= damage_at_s:
            dmg = damage_val

        traffic = []
        if lead_ttc_at_s is not None and abs(t_rel - lead_ttc_at_s) <= 2.0:
            fx, fy = math.cos(ths[i]), math.sin(ths[i])
            traffic.append(
                {
                    "name": "lead_1",
                    "pos": [xs[i] + fx * lead_dist_m, ys[i] + fy * lead_dist_m, 0.0],
                    "vel": [fx * lead_speed_mps, fy * lead_speed_mps, 0.0],
                    "dir": [fx, fy, 0.0],
                }
            )

        state_rows.append(
            {
                "i": i,
                "t": 1700000000.0 + sim_t,
                "ego": {
                    "sim_t": sim_t,
                    "pos": [xs[i], ys[i], 0.0],
                    "dir": [math.cos(ths[i]), math.sin(ths[i]), 0.0],
                    "speed_mps": vs[i],
                    "yaw_rate": yrs[i],
                    "damage": dmg,
                },
                "wheel": {"steer": 0.0},
                "pedals": {"throttle": 0.2, "brake": 0.0},
                "road": {"lane_width_m": 3.6, "lanes_here": 2},
                "traffic": traffic,
            }
        )

        if include_gt:
            fx, fy = math.cos(ths[i]), math.sin(ths[i])
            rx, ry = fy, -fx
            lane_gt = []
            lane_valid = []
            for la in (5.0, 10.0, 20.0, 30.0):
                dx_w = 0.0 - xs[i]
                dy_w = la
                cx_ego = dx_w * rx + dy_w * ry
                lane_gt.extend([cx_ego, cx_ego - 1.8, cx_ego + 1.8])
                lane_valid.extend([1.0, 1.0, 1.0])
            heading_err = float(wrap_yaw(ths[i] - math.pi / 2.0))
            is_off = bool(off_road_at_s is not None and t_rel >= off_road_at_s)
            lane_gt.extend([heading_err, 0.0 if is_off else 1.0])
            lane_valid.extend([1.0, 1.0])
            gt_rows.append(
                {
                    "i": i,
                    "t": 1700000000.0 + sim_t,
                    "tech": {
                        "gt_lookahead_m": [5.0, 10.0, 20.0, 30.0],
                        "lane_gt": lane_gt,
                        "lane_gt_valid": lane_valid,
                        "heading_err_rad": heading_err,
                        "off_road": is_off,
                    },
                }
            )

    return state_rows, gt_rows


class TestPlanLabelsContractParity(unittest.TestCase):
    """Verify exact #381 plan_labels.py contract parity for rejected & chosen targets."""

    def test_rejected_matches_plan_labels_bit_exact_curved_braking(self):
        state_rows, _ = _make_synthetic_drive(
            duration_s=35.0,
            dt=0.1,
            speed_mps=15.0,
            accel_mps2=-0.3,
            yaw_rate_rps=0.12,
            include_gt=False,
        )
        t_idx = 200
        t_event = state_rows[t_idx]["ego"]["sim_t"]
        seg = FlaggedSegment(
            event_id="ev_curve_1",
            severity="non_ideal",
            reason="speed_overshoot",
            t_event=t_event,
            clip_id="synth_curve",
        )
        res = relabel_segment(seg, state_rows, gt_rows=None)

        ref_plan, ref_mask = extract_plan_labels(state_rows)
        ref_act = extract_lookahead_action(ref_plan[t_idx], ref_mask[t_idx])

        self.assertEqual(res.rejected.plan_traj.shape, (PLAN_STEPS, PLAN_FEAT))
        self.assertEqual(res.rejected.plan_mask.shape, (PLAN_STEPS,))
        self.assertEqual(res.chosen.plan_traj.shape, (PLAN_STEPS, PLAN_FEAT))
        self.assertEqual(res.chosen.plan_mask.shape, (PLAN_STEPS,))

        np.testing.assert_allclose(res.rejected.plan_traj, ref_plan[t_idx], atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(res.rejected.plan_mask, ref_mask[t_idx], atol=1e-6, rtol=1e-6)
        self.assertAlmostEqual(float(res.rejected.plan_action[0]), ref_act["a_lat"], places=5)
        self.assertAlmostEqual(float(res.rejected.plan_action[1]), ref_act["a_lon"], places=5)
        self.assertEqual(float(res.rejected.plan_action_valid[0]), 1.0)
        self.assertEqual(float(res.rejected.plan_action_valid[1]), 1.0)

        self.assertGreater(float(res.rejected.plan_action[0]), 0.8)
        self.assertLess(float(res.rejected.plan_action[1]), -0.25)
        self.assertLess(float(res.rejected.plan_traj[15, 0]), -0.5)
        self.assertGreater(float(res.rejected.plan_traj[15, 1]), 5.0)
        self.assertGreater(float(res.rejected.plan_traj[15, 2]), 0.1)

        chosen_act_check = extract_lookahead_action(res.chosen.plan_traj, res.chosen.plan_mask)
        self.assertAlmostEqual(float(res.chosen.plan_action[0]), chosen_act_check["a_lat"], places=5)
        self.assertAlmostEqual(float(res.chosen.plan_action[1]), chosen_act_check["a_lon"], places=5)
        self.assertTrue(np.all(np.isfinite(res.chosen.plan_traj)))
        self.assertTrue(np.all(np.isfinite(res.chosen.plan_action)))
        # Left-turn curved drive -> chosen must also turn LEFT (a_lat > 0, yaw > 0, x < 0)
        self.assertGreater(float(res.chosen.plan_action[0]), 0.3)
        self.assertGreater(float(res.chosen.plan_traj[15, 2]), 0.05)

    def test_right_turn_sign_convention(self):
        state_rows, _ = _make_synthetic_drive(
            duration_s=30.0, dt=0.1, speed_mps=10.0, yaw_rate_rps=-0.10, include_gt=False
        )
        t_idx = 180
        seg = FlaggedSegment(
            event_id="ev_right",
            severity="non_ideal",
            reason="lane_drift",
            frame_index=t_idx,
            clip_id="synth_right",
        )
        res = relabel_segment(seg, state_rows)
        self.assertAlmostEqual(float(res.rejected.plan_action[0]), -1.0, places=2)
        self.assertGreater(float(res.rejected.plan_traj[15, 0]), 0.3)
        self.assertLess(float(res.rejected.plan_traj[15, 2]), -0.05)


class TestCounterfactualRelabeling(unittest.TestCase):
    """Verify counterfactual solver improves trajectory, obeys bounds, and checks >=15s context."""

    def test_lane_drift_with_gt_recovers_to_centerline(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0,
            dt=0.1,
            speed_mps=12.0,
            drift_start_s=16.0,
            drift_peak_m=1.4,
            drift_duration_s=3.0,
            include_gt=True,
        )
        t_idx = 180
        seg = FlaggedSegment(
            event_id="ev_drift_1",
            severity="bad",
            reason="lane_drift",
            frame_index=t_idx,
            clip_id="synth_drift",
        )
        cfg = RelabelConfig(min_context_s=15.0, a_lat_max_mps2=3.0)
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows, config=cfg)

        self.assertTrue(res.context_complete)
        self.assertGreaterEqual(res.context_s, 17.9)
        self.assertFalse(res.needs_sim_rewind)
        self.assertEqual(res.sim_rewind_reasons, [])
        self.assertTrue(res.feasibility_ok)
        self.assertEqual(res.relabel_source, "lane_gt")

        self.assertAlmostEqual(float(res.chosen.plan_traj[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(res.chosen.plan_traj[0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(res.chosen.plan_traj[0, 2]), 0.0, places=5)

        self.assertLess(res.metrics["chosen_lat_err_m"], res.metrics["rejected_lat_err_m"])
        self.assertLess(res.metrics["chosen_lat_err_m"], 0.25)
        self.assertGreater(res.metrics["ade_m"], 0.2)
        self.assertLessEqual(res.metrics["chosen_max_a_lat"], cfg.a_lat_max_mps2 + 0.25)
        self.assertGreater(float(np.max(np.abs(res.chosen.plan_traj - res.rejected.plan_traj))), 0.3)
        # Ego drifted right (+X) -> lane center is left (-x) -> chosen must steer LEFT (a_lat > 0, yaw > 0, x < 0)
        self.assertGreater(float(res.chosen.plan_action[0]), 0.05)
        self.assertLess(float(res.chosen.plan_traj[12, 0]), -0.1)
        self.assertGreater(float(res.chosen.plan_traj[12, 2]), 0.01)

    def test_short_context_flags_context_incomplete(self):
        state_rows, gt_rows = _make_synthetic_drive(duration_s=25.0, dt=0.1, speed_mps=10.0)
        seg = FlaggedSegment(
            event_id="ev_short_ctx",
            severity="non_ideal",
            reason="lane_drift",
            frame_index=80,
            clip_id="synth_short",
        )
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        self.assertFalse(res.context_complete)
        self.assertAlmostEqual(res.context_s, 8.0, places=1)

    def test_harsh_steer_oscillation_smoothed_without_gt(self):
        state_rows, _ = _make_synthetic_drive(
            duration_s=35.0,
            dt=0.1,
            speed_mps=10.0,
            osc_start_s=17.5,
            osc_amp_m=0.5,
            include_gt=False,
        )
        seg = FlaggedSegment(
            event_id="ev_osc",
            severity="non_ideal",
            reason="harsh_steer_osc",
            frame_index=180,
            clip_id="synth_osc",
        )
        res = relabel_segment(seg, state_rows, gt_rows=None)
        self.assertTrue(res.context_complete)
        self.assertFalse(res.needs_sim_rewind)
        self.assertEqual(res.relabel_source, "pre_event_spline")
        self.assertLess(res.metrics["chosen_max_a_lat"], res.metrics["rejected_max_a_lat"])

    def test_speed_overshoot_reduces_speed_within_a_lon_bounds(self):
        state_rows, gt_rows = _make_synthetic_drive(duration_s=35.0, dt=0.1, speed_mps=22.0)
        seg = FlaggedSegment(
            event_id="ev_speed",
            severity="non_ideal",
            reason="speed_overshoot",
            frame_index=180,
            clip_id="synth_speed",
            metadata={"target_speed_mps": 15.0},
        )
        cfg = RelabelConfig(a_lon_min_mps2=-3.5)
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows, config=cfg)
        self.assertFalse(res.needs_sim_rewind)
        self.assertLess(float(res.chosen.plan_action[1]), -0.5)
        self.assertGreaterEqual(float(res.chosen.plan_action[1]), cfg.a_lon_min_mps2 - 0.1)
        self.assertAlmostEqual(float(res.chosen.plan_traj[-1, 3]), 15.0, places=1)
        self.assertAlmostEqual(float(res.rejected.plan_traj[-1, 3]), 22.0, places=1)


class TestHardFailureSimRewindDetection(unittest.TestCase):
    """Verify hard-failure conditions accurately trigger needs_sim_rewind=True."""

    def test_collision_damage_triggers_sim_rewind(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0, dt=0.1, speed_mps=12.0, damage_at_s=18.2, damage_val=0.45
        )
        seg = FlaggedSegment("ev_crash", "bad", "collision", frame_index=180, clip_id="c1")
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        self.assertTrue(res.needs_sim_rewind)
        self.assertIn("collision_damage", res.sim_rewind_reasons)

    def test_off_road_and_severe_lat_err_triggers_sim_rewind(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0,
            dt=0.1,
            speed_mps=12.0,
            drift_start_s=15.0,
            drift_peak_m=3.8,
            drift_duration_s=2.0,
            off_road_at_s=17.5,
        )
        seg = FlaggedSegment("ev_offroad", "bad", "off_road", frame_index=180, clip_id="c2")
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        self.assertTrue(res.needs_sim_rewind)
        self.assertIn("off_road", res.sim_rewind_reasons)
        self.assertIn("severe_lateral_departure", res.sim_rewind_reasons)

    def test_spin_out_triggers_sim_rewind(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0, dt=0.1, speed_mps=15.0, spin_at_s=18.0, spin_yaw_rate=2.1
        )
        seg = FlaggedSegment("ev_spin", "bad", "harsh_steer_osc", frame_index=180, clip_id="c3")
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        self.assertTrue(res.needs_sim_rewind)
        self.assertIn("spin_out", res.sim_rewind_reasons)

    def test_truncated_future_triggers_sim_rewind(self):
        state_rows, gt_rows = _make_synthetic_drive(duration_s=20.0, dt=0.1, speed_mps=10.0)
        seg = FlaggedSegment("ev_trunc", "bad", "ttc_aeb", frame_index=192, clip_id="c4")
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        self.assertTrue(res.needs_sim_rewind)
        self.assertIn("truncated_future", res.sim_rewind_reasons)

    def test_severe_ttc_triggers_sim_rewind(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0,
            dt=0.1,
            speed_mps=15.0,
            lead_ttc_at_s=18.0,
            lead_dist_m=6.0,
            lead_speed_mps=0.0,
        )
        seg = FlaggedSegment("ev_ttc", "bad", "ttc_aeb", frame_index=180, clip_id="c5")
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        self.assertTrue(res.needs_sim_rewind)
        self.assertIn("severe_ttc_blocked", res.sim_rewind_reasons)
    def test_infeasible_counterfactual_triggers_sim_rewind(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0, dt=0.1, speed_mps=20.0, drift_start_s=16.0, drift_peak_m=2.0, drift_duration_s=2.0
        )
        # Tight hard limit so even smoothed maneuver is infeasible
        cfg = RelabelConfig(a_lat_max_mps2=0.1, a_lat_hard_limit_mps2=0.15, a_lon_min_mps2=-0.2, a_lon_hard_min_mps2=-0.3)
        seg = FlaggedSegment("ev_infeas", "bad", "lane_drift", frame_index=180, clip_id="c6")
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows, config=cfg)
        self.assertFalse(res.feasibility_ok)
        self.assertTrue(res.needs_sim_rewind)
        self.assertIn("infeasible_counterfactual", res.sim_rewind_reasons)


class TestEdgeCasesAndClipIO(unittest.TestCase):
    """Edge cases: empty, NaN/Inf, non-monotonic, zero-speed, round-trip JSONL."""

    def test_empty_and_nan_and_zero_speed(self):
        seg = FlaggedSegment("ev_empty", "bad", "lane_drift", frame_index=0)
        with self.assertRaises(ValueError):
            relabel_segment(seg, [])

        state_rows, gt_rows = _make_synthetic_drive(duration_s=25.0, dt=0.1, speed_mps=0.0)
        res_stop = relabel_segment(
            FlaggedSegment("ev_stop", "non_ideal", "override", frame_index=160),
            state_rows,
            gt_rows=gt_rows,
        )
        self.assertTrue(np.all(np.isfinite(res_stop.chosen.plan_traj)))
        self.assertAlmostEqual(float(res_stop.chosen.plan_action[0]), 0.0, places=5)
        self.assertAlmostEqual(float(res_stop.chosen.plan_action[1]), 0.0, places=5)

        bad_rows, _ = _make_synthetic_drive(duration_s=25.0, dt=0.1, speed_mps=10.0)
        bad_rows[160]["ego"]["pos"] = [float("nan"), 10.0, 0.0]
        res_nan = relabel_segment(
            FlaggedSegment("ev_nan", "bad", "lane_drift", frame_index=160),
            bad_rows,
        )
        self.assertTrue(res_nan.needs_sim_rewind)
        self.assertIn("corrupt_window", res_nan.sim_rewind_reasons)
        self.assertTrue(np.all(np.isfinite(res_nan.chosen.plan_traj)))

    def test_non_monotonic_timestamps_handled(self):
        state_rows, gt_rows = _make_synthetic_drive(duration_s=30.0, dt=0.1, speed_mps=10.0)
        state_rows[150]["ego"]["sim_t"] = state_rows[149]["ego"]["sim_t"] - 0.5
        res = relabel_segment(
            FlaggedSegment("ev_nonmono", "non_ideal", "lane_drift", frame_index=180),
            state_rows,
            gt_rows=gt_rows,
        )
        self.assertFalse(res.context_complete)
        self.assertLess(res.context_s, 4.0)

    def test_relabel_clip_jsonl_roundtrip(self):
        tmp = Path(tempfile.mkdtemp(prefix="gvd_rl_relabel_"))
        try:
            state_rows, gt_rows = _make_synthetic_drive(
                duration_s=35.0, dt=0.1, speed_mps=12.0, drift_start_s=16.0, drift_peak_m=1.2
            )
            with (tmp / "state.jsonl").open("w", encoding="utf-8") as f:
                for r in state_rows:
                    f.write(json.dumps(r) + "\n")
            with (tmp / "gt.jsonl").open("w", encoding="utf-8") as f:
                for r in gt_rows:
                    f.write(json.dumps(r) + "\n")
            out_jsonl = tmp / "relabeled.jsonl"
            segs = [
                FlaggedSegment("s1", "bad", "lane_drift", frame_index=180, clip_id="clip_tmp"),
                FlaggedSegment("s2", "non_ideal", "speed_overshoot", frame_index=200, clip_id="clip_tmp"),
            ]
            results = relabel_clip(tmp, segs, out_path=out_jsonl)
            self.assertEqual(len(results), 2)
            self.assertTrue(out_jsonl.exists())
            lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            rt = RelabeledSegment.from_dict(lines[0])
            self.assertEqual(rt.event_id, "s1")
            np.testing.assert_allclose(rt.chosen.plan_traj, results[0].chosen.plan_traj, atol=1e-6)
            np.testing.assert_allclose(rt.rejected.plan_action, results[0].rejected.plan_action, atol=1e-6)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestMixedReplayBufferAndTriggers(unittest.TestCase):
    """Verify deterministic mixing, sim-rewind filtering, eviction, persistence, and retrain triggers."""

    def _populate(self, seed: int = 123, mistake_ratio: float = 0.4) -> MixedReplayBuffer:
        buf = MixedReplayBuffer(
            clean_capacity=50,
            mistake_capacity=30,
            mistake_ratio=mistake_ratio,
            seed=seed,
            trigger_config=RetrainTriggerConfig(min_interval_s=1800.0, mistake_count_threshold=200),
            last_retrain_s=1000.0,
        )
        for i in range(20):
            buf.add_clean(
                ReplayEntry(
                    segment_id=f"clean_{i}",
                    pool="clean",
                    clip_id="clip_c",
                    added_at_s=1000.0 + i,
                    severity="clean",
                    payload={"idx": i},
                )
            )
        for i in range(15):
            buf.add_mistake(
                ReplayEntry(
                    segment_id=f"mistake_{i}",
                    pool="mistake",
                    clip_id="clip_m",
                    added_at_s=1100.0 + i,
                    severity="bad",
                    needs_sim_rewind=(i >= 12),
                    payload={"idx": i},
                )
            )
        return buf

    def test_deterministic_seeding_and_mix_ratio(self):
        b1 = self._populate(seed=777, mistake_ratio=0.4)
        b2 = self._populate(seed=777, mistake_ratio=0.4)
        b3 = self._populate(seed=888, mistake_ratio=0.4)

        batch1 = b1.sample_batch(10)
        batch2 = b2.sample_batch(10)
        batch3 = b3.sample_batch(10)

        self.assertEqual([e.segment_id for e in batch1], [e.segment_id for e in batch2])
        self.assertNotEqual([e.segment_id for e in batch1], [e.segment_id for e in batch3])

        n_m = sum(1 for e in batch1 if e.pool == "mistake")
        n_c = sum(1 for e in batch1 if e.pool == "clean")
        self.assertEqual(n_m, 4)
        self.assertEqual(n_c, 6)

        for _ in range(10):
            for e in b1.sample_batch(12):
                self.assertFalse(e.needs_sim_rewind)

        seen_rewind = False
        for _ in range(30):
            if any(e.needs_sim_rewind for e in b1.sample_batch(15, include_sim_rewind=True)):
                seen_rewind = True
                break
        self.assertTrue(seen_rewind)

    def test_capacity_eviction_and_dedup(self):
        buf = MixedReplayBuffer(clean_capacity=3, mistake_capacity=2, seed=1)
        for i in range(5):
            buf.add_clean(ReplayEntry(f"c{i}", "clean", "clip", float(i), "clean", {"v": i}))
        self.assertEqual(buf.clean_count, 3)
        self.assertEqual([e.segment_id for e in buf.clean_entries], ["c2", "c3", "c4"])

        buf.add_clean(ReplayEntry("c3", "clean", "clip", 99.0, "clean", {"v": 99}))
        self.assertEqual(buf.clean_count, 3)
        self.assertEqual([e.payload["v"] for e in buf.clean_entries if e.segment_id == "c3"], [99])

    def test_atomic_save_load_bit_exact_rng(self):
        tmp = Path(tempfile.mkdtemp(prefix="gvd_rl_buf_"))
        try:
            buf = self._populate(seed=42, mistake_ratio=0.5)
            _ = buf.sample_batch(8)
            save_path = tmp / "replay_buffer.json"
            buf.save(save_path)

            reloaded = MixedReplayBuffer.load(save_path)
            b_orig = buf.sample_batch(10)
            b_load = reloaded.sample_batch(10)
            self.assertEqual([e.segment_id for e in b_orig], [e.segment_id for e in b_load])
            self.assertEqual(reloaded.clean_count, buf.clean_count)
            self.assertEqual(reloaded.mistake_count, buf.mistake_count)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_retrain_triggers_time_and_count_and_reset(self):
        cfg = RetrainTriggerConfig(min_interval_s=3600.0, mistake_count_threshold=200)
        buf = MixedReplayBuffer(trigger_config=cfg, last_retrain_s=1000.0, seed=5)

        d0 = buf.check_retrain_trigger(now_s=5000.0)
        self.assertFalse(d0.should_retrain)
        self.assertEqual(d0.new_mistakes, 0)
        self.assertAlmostEqual(d0.elapsed_s, 4000.0, places=3)

        buf.add_mistake(ReplayEntry("m0", "mistake", "c", 1100.0, "bad", {}))
        d_early = buf.check_retrain_trigger(now_s=4599.0)
        self.assertFalse(d_early.should_retrain)
        d_time = buf.check_retrain_trigger(now_s=4600.0)
        self.assertTrue(d_time.should_retrain)
        self.assertIn("time_window", d_time.reasons)
        self.assertNotIn("mistake_count", d_time.reasons)

        buf.mark_retrained(now_s=4600.0)
        d_post = buf.check_retrain_trigger(now_s=4605.0)
        self.assertFalse(d_post.should_retrain)
        self.assertEqual(d_post.new_mistakes, 0)

        d_back = buf.check_retrain_trigger(now_s=4000.0)
        self.assertEqual(d_back.elapsed_s, 0.0)
        self.assertFalse(d_back.should_retrain)

        with self.assertRaises(ValueError):
            buf.check_retrain_trigger(now_s=float("nan"))

        for i in range(199):
            buf.add_mistake(ReplayEntry(f"mc_{i}", "mistake", "c", 4601.0 + i * 0.01, "non_ideal", {}))
        self.assertFalse(buf.check_retrain_trigger(now_s=4610.0).should_retrain)
        buf.add_mistake(ReplayEntry("mc_199", "mistake", "c", 4610.0, "bad", {}))
        d_cnt = buf.check_retrain_trigger(now_s=4610.0)
        self.assertTrue(d_cnt.should_retrain)
        self.assertIn("mistake_count", d_cnt.reasons)
        self.assertEqual(d_cnt.new_mistakes, 200)

    def test_empty_pools_and_clamping(self):
        buf = MixedReplayBuffer(seed=1)
        self.assertEqual(buf.sample_batch(8), [])
        buf.add_clean(ReplayEntry("c0", "clean", "c", 1.0, "clean", {}))
        batch = buf.sample_batch(4)
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0].segment_id, "c0")
    def test_add_relabeled_and_from_dict(self):
        state_rows, gt_rows = _make_synthetic_drive(
            duration_s=35.0, dt=0.1, speed_mps=12.0, drift_start_s=16.0, drift_peak_m=1.2
        )
        seg = FlaggedSegment.from_dict({"id": "flex_1", "severity": "bad", "type": "lane_drift", "i": 180, "clip": "c_flex"})
        res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
        buf = MixedReplayBuffer(seed=9)
        buf.add_relabeled(res, added_at_s=500.0)
        self.assertEqual(buf.mistake_count, 1)
        self.assertEqual(buf.new_mistakes_since_retrain, 1)
        batch = buf.sample_batch(4)
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0].segment_id, "flex_1")


def _run_real_clip_smoke(clip_dir: Path) -> None:
    state_rows, gt_rows = load_clip_rows(clip_dir)
    n = len(state_rows)
    if n < 50:
        raise RuntimeError(f"Clip too short ({n} rows): {clip_dir}")
    t0 = float(state_rows[0]["ego"].get("sim_t", state_rows[0].get("t", 0.0)))
    anchor = n // 2
    for i, r in enumerate(state_rows):
        ti = float(r["ego"].get("sim_t", r.get("t", 0.0)))
        if ti - t0 >= 15.5:
            anchor = i
            break
    seg = FlaggedSegment(
        event_id="real_smoke_0",
        severity="non_ideal",
        reason="lane_drift",
        frame_index=anchor,
        clip_id=clip_dir.name,
    )
    res = relabel_segment(seg, state_rows, gt_rows=gt_rows)
    print(
        f"[real-clip] {clip_dir.name}: rows={n} anchor={anchor} context_s={res.context_s:.2f} "
        f"context_complete={res.context_complete} future_s={res.future_s:.2f} "
        f"source={res.relabel_source} rewind={res.needs_sim_rewind} "
        f"rej_act=({res.rejected.plan_action[0]:.3f},{res.rejected.plan_action[1]:.3f}) "
        f"cho_act=({res.chosen.plan_action[0]:.3f},{res.chosen.plan_action[1]:.3f}) "
        f"ade_m={res.metrics['ade_m']:.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--real-clip", type=Path, default=None, help="Optional BeamNG clip dir for smoke trace")
    args, _ = parser.parse_known_args()
    if args.real_clip is not None:
        _run_real_clip_smoke(args.real_clip)
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
