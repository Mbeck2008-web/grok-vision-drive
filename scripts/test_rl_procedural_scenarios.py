#!/usr/bin/env python3
"""Offline tests for Closed-loop RL Phase 3b: python/rl/procedural_scenarios.py.

CPU-only, torch-free, stdlib + numpy. Synthetic only, except an optional read-only
cross-check of recorded BeamNG clip conventions when those clips exist on the box
(visibly skipped elsewhere via gvd_test_env.skip_check).
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.rl import procedural_scenarios as ps  # noqa: E402
from python.rl.procedural_scenarios import (  # noqa: E402
    MIN_RUN_UP_S,
    SCENARIO_TYPES,
    ScenarioSpec,
    ValidationResult,
    export_beamng_spec,
    generate_scenario,
    generate_suite,
    load_beamng_spec,
    save_beamng_spec,
    validate_scenario,
)

PY = sys.executable
REAL_CLIPS = [
    Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"),
    Path("/workspace/rv-preview/drift_eval/clip_003_sharp_curve_west_coast_usa"),
    Path("/workspace/rv-preview/v2src/clip015"),
]


def _skip(name: str, reason: str) -> None:
    try:
        from gvd_test_env import skip_check  # type: ignore
    except Exception:  # pragma: no cover
        print(f"SKIP {name}: {reason}")
        return
    skip_check(name, reason)


def _codes(res: ValidationResult) -> set[str]:
    return {v.split(":", 1)[0] for v in res.violations}


def _spec(t: str = "cut_in", seed: int = 7, **kw) -> dict:
    return export_beamng_spec(generate_scenario(t, seed, **kw))


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="rl_scen_test_")
        self.tmp = Path(self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()
        self.assertFalse(self.tmp.exists())


class TestFamiliesAndGeneration(unittest.TestCase):
    def test_six_families(self) -> None:
        self.assertEqual(
            tuple(SCENARIO_TYPES),
            ("cut_in", "lead_hard_brake", "lane_merge", "sharp_curve", "stalled_obstacle", "occlusion_reveal"),
        )
        for t in SCENARIO_TYPES:
            s = generate_scenario(t, 1)
            self.assertIsInstance(s, ScenarioSpec)
            self.assertEqual(s.scenario_type, t)
            self.assertTrue(validate_scenario(s).ok, (t, validate_scenario(s).violations))

    def test_unknown_type_and_difficulty_rejected(self) -> None:
        with self.assertRaises(ValueError):
            generate_scenario("red_light_runner", 1)
        with self.assertRaises(ValueError):
            generate_scenario("cut_in", 1, difficulty="insane")

    def test_determinism_byte_identical(self) -> None:
        for t in SCENARIO_TYPES:
            a = json.dumps(export_beamng_spec(generate_scenario(t, 123)), sort_keys=True)
            b = json.dumps(export_beamng_spec(generate_scenario(t, 123)), sort_keys=True)
            self.assertEqual(a, b, t)

    def test_different_seeds_distinct(self) -> None:
        for t in SCENARIO_TYPES:
            seen = set()
            for seed in range(12):
                d = _spec(t, seed)
                d.pop("seed")
                d.pop("scenario_id")
                seen.add(json.dumps(d, sort_keys=True))
            self.assertGreaterEqual(len(seen), 10, (t, len(seen)))

    def test_global_rng_untouched(self) -> None:
        py_state = random.getstate()
        np_state = np.random.get_state()
        generate_suite(5, count_per_type=3)
        for t in SCENARIO_TYPES:
            generate_scenario(t, 99)
        self.assertEqual(random.getstate(), py_state)
        s2 = np.random.get_state()
        self.assertEqual(np_state[0], s2[0])
        self.assertTrue(np.array_equal(np_state[1], s2[1]))
        self.assertEqual(np_state[2:], s2[2:])

    def test_suite_covers_all_families_and_is_deterministic(self) -> None:
        a = generate_suite(11, count_per_type=4)
        b = generate_suite(11, count_per_type=4)
        self.assertEqual(len(a), 24)
        self.assertEqual({s.scenario_type for s in a}, set(SCENARIO_TYPES))
        self.assertEqual(
            [json.dumps(export_beamng_spec(s), sort_keys=True) for s in a],
            [json.dumps(export_beamng_spec(s), sort_keys=True) for s in b],
        )
        self.assertEqual(len({s.scenario_id for s in a}), 24)
        sub = generate_suite(3, count_per_type=2, types=["sharp_curve", "lane_merge"])
        self.assertEqual([s.scenario_type for s in sub], ["sharp_curve"] * 2 + ["lane_merge"] * 2)

    def test_all_difficulties_always_valid(self) -> None:
        for diff in ("easy", "medium", "hard"):
            for t in SCENARIO_TYPES:
                for seed in range(25):
                    s = generate_scenario(t, seed, difficulty=diff)
                    r = validate_scenario(s)
                    self.assertTrue(r.ok, (t, diff, seed, r.violations))
                    self.assertEqual(s.difficulty, diff)

    def test_difficulty_orders_ttc(self) -> None:
        for t in ("cut_in", "lead_hard_brake", "stalled_obstacle", "occlusion_reveal"):
            means = []
            for diff in ("easy", "medium", "hard"):
                vals = [validate_scenario(generate_scenario(t, s, difficulty=diff)).metrics["ttc_s"] for s in range(25)]
                means.append(sum(vals) / len(vals))
            self.assertGreater(means[0], means[1], t)
            self.assertGreater(means[1], means[2], t)

    def test_import_has_no_side_effects_and_default_off(self) -> None:
        self.assertIs(ps.DEFAULT_ENABLED, False)
        cfg = ps.ProceduralScenarioConfig()
        self.assertIs(cfg.enabled, False)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "x"
            self.assertEqual(ps.run_procedural_scenarios(cfg, seed=1, out_dir=out), [])
            self.assertFalse(out.exists())
            written = ps.run_procedural_scenarios(ps.ProceduralScenarioConfig(enabled=True), seed=1, out_dir=out)
            self.assertEqual(len(written), len(SCENARIO_TYPES))
            self.assertTrue(all(p.exists() for p in written))
        code = "import random; a=random.getstate(); import python.rl.procedural_scenarios; assert random.getstate()==a; print('ok')"
        p = subprocess.run([PY, "-c", code], cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        q = subprocess.run(
            [PY, "-c", "import sys; import python.rl.procedural_scenarios; print('torch' in sys.modules)"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(q.stdout.strip(), "False")

    def test_init_is_minimal(self) -> None:
        """python.rl package init must stay torch-free, beamngpy-free, and safety-isolated."""
        q = subprocess.run(
            [
                PY,
                "-c",
                "import sys, python.rl; "
                "bad = [m for m in ('torch', 'cv2', 'beamngpy', 'python.control', "
                "'python.runtime', 'python.run_vision') if m in sys.modules]; "
                "assert not bad, bad; print('ok')",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(q.returncode, 0, q.stderr)
        self.assertEqual(q.stdout.strip(), "ok")


class TestRunUpAndDuration(unittest.TestCase):
    def test_default_run_up_is_at_least_15(self) -> None:
        self.assertEqual(MIN_RUN_UP_S, 15.0)
        for t in SCENARIO_TYPES:
            self.assertGreaterEqual(generate_scenario(t, 2).timing.run_up_s, 15.0)

    def test_generator_rejects_short_run_up(self) -> None:
        for bad in (14.9, 10.0, 0.0, -1.0, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError, msg=repr(bad)):
                generate_scenario("cut_in", 1, run_up_s=bad)
        self.assertGreaterEqual(generate_scenario("cut_in", 1, run_up_s=15.0).timing.run_up_s, 15.0)
        self.assertEqual(generate_scenario("cut_in", 1, run_up_s=18.5).timing.run_up_s, 18.5)

    def test_validator_rejects_short_run_up(self) -> None:
        for bad in (14.9, 14.999, 10.0, 0.0, -3.0, float("nan"), float("inf")):
            d = _spec("lead_hard_brake", 3)
            d["timing"]["run_up_s"] = bad
            r = validate_scenario(d)
            self.assertFalse(r.ok, repr(bad))
            self.assertTrue(_codes(r) & {"run_up_too_short", "non_finite"}, (bad, r.violations))

    def test_duration_is_scenario_fit(self) -> None:
        totals = set()
        for t in SCENARIO_TYPES:
            for seed in range(6):
                s = generate_scenario(t, seed)
                tm = s.timing
                self.assertGreater(tm.event_duration_s, 0.0)
                self.assertGreater(tm.recovery_s, 0.0)
                self.assertAlmostEqual(tm.event_trigger_s, tm.run_up_s, places=9)
                self.assertAlmostEqual(tm.total_duration_s, tm.run_up_s + tm.event_duration_s + tm.recovery_s, places=6)
                r = validate_scenario(s)
                self.assertLessEqual(r.metrics["event_completion_s"], tm.event_duration_s + 1e-9)
                totals.add(round(tm.total_duration_s, 3))
        self.assertGreater(len(totals), 6, "durations must vary with scenario kinematics, not a fixed clip cap")

    def test_duration_violations(self) -> None:
        d = _spec("stalled_obstacle", 4)
        d["timing"]["total_duration_s"] = d["timing"]["run_up_s"] + d["timing"]["event_duration_s"]
        r = validate_scenario(d)
        self.assertIn("duration_fit", _codes(r))

        d = _spec("stalled_obstacle", 4)
        d["timing"]["event_duration_s"] = 0.0
        self.assertIn("event_duration_nonpositive", _codes(validate_scenario(d)))

        d = _spec("stalled_obstacle", 4)
        d["timing"]["recovery_s"] = -1.0
        self.assertIn("recovery_nonpositive", _codes(validate_scenario(d)))

        d = _spec("cut_in", 4)
        d["timing"]["event_duration_s"] = 0.5
        d["timing"]["total_duration_s"] = d["timing"]["run_up_s"] + 0.5 + d["timing"]["recovery_s"]
        self.assertIn("event_completion_exceeds_duration", _codes(validate_scenario(d)))

        d = _spec("sharp_curve", 4)
        d["road"]["segment_length_m"] = 50.0
        self.assertIn("road_too_short", _codes(validate_scenario(d)))
        # non-curve family: only the total-travel road-length check applies here
        d = _spec("lead_hard_brake", 4)
        d["road"]["segment_length_m"] = d["ego"]["speed_mps"] * d["timing"]["total_duration_s"] - 1.0
        self.assertIn("road_too_short", _codes(validate_scenario(d)))


class TestValidatorPhysics(unittest.TestCase):
    def test_result_structure_and_metrics(self) -> None:
        for t in SCENARIO_TYPES:
            r = validate_scenario(generate_scenario(t, 5))
            self.assertIsInstance(r, ValidationResult)
            self.assertTrue(r.ok)
            self.assertEqual(r.violations, [])
            for k in ("run_up_s", "total_duration_s", "ego_speed_mps", "a_lat_mps2", "ttc_s",
                      "req_decel_mps2", "stopping_dist_m", "total_distance_m", "min_clearance_m",
                      "event_completion_s"):
                self.assertIn(k, r.metrics, (t, k))
                self.assertTrue(math.isfinite(r.metrics[k]), (t, k, r.metrics[k]))

    def test_non_finite_anywhere_rejected(self) -> None:
        spots = [
            lambda d: d["ego"].__setitem__("speed_mps", float("nan")),
            lambda d: d["ego"].__setitem__("speed_mps", float("inf")),
            lambda d: d["actors"][0]["spawn"].__setitem__("s_m", float("nan")),
            lambda d: d["actors"][0]["waypoints"][3].__setitem__("s_m", float("inf")),
            lambda d: d["road"].__setitem__("lane_width_m", float("nan")),
            lambda d: d["timing"].__setitem__("recovery_s", float("nan")),
            lambda d: d["ego"]["waypoints"][2].__setitem__("d_m", float("-inf")),
        ]
        for i, fn in enumerate(spots):
            d = _spec("occlusion_reveal", 6)
            fn(d)
            r = validate_scenario(d)
            self.assertFalse(r.ok, i)
            self.assertIn("non_finite", _codes(r), (i, r.violations))

    def test_speed_bounds(self) -> None:
        for bad in (0.0, -5.0, 60.0):
            d = _spec("cut_in", 8)
            d["ego"]["speed_mps"] = bad
            r = validate_scenario(d)
            self.assertTrue(_codes(r) & {"ego_speed_out_of_bounds"}, (bad, r.violations))

    def test_sharp_curve_lateral_accel(self) -> None:
        s = generate_scenario("sharp_curve", 9, difficulty="hard")
        r = validate_scenario(s)
        v = s.ego.speed_mps
        R = s.road.curve_radius_m
        self.assertAlmostEqual(r.metrics["a_lat_mps2"], v * v / R, places=6)
        self.assertLessEqual(r.metrics["a_lat_mps2"], ps.MAX_A_LAT_MPS2)

        d = export_beamng_spec(s)
        d["road"]["curve_radius_m"] = 8.0  # v^2/8 far above budget at any generated speed
        r = validate_scenario(d)
        self.assertIn("lateral_accel_exceeded", _codes(r))
        self.assertGreater(r.metrics["a_lat_mps2"], ps.MAX_A_LAT_MPS2)

        d = export_beamng_spec(s)
        d["road"]["curve_radius_m"] = 0.0
        self.assertIn("curve_radius_nonpositive", _codes(validate_scenario(d)))
        d["road"]["curve_radius_m"] = -30.0
        self.assertIn("curve_radius_nonpositive", _codes(validate_scenario(d)))

    def test_lane_change_lateral_accel_uses_kinematics(self) -> None:
        d = _spec("cut_in", 10)
        actor = [a for a in d["actors"] if a["role"] == "cut_in_vehicle"][0]
        actor["maneuver"]["lateral_duration_s"] = 0.6  # violent swerve
        r = validate_scenario(d)
        self.assertIn("lateral_accel_exceeded", _codes(r))

    def test_longitudinal_bounds(self) -> None:
        d = _spec("lead_hard_brake", 11)
        lead = [a for a in d["actors"] if a["role"] == "lead_vehicle"][0]
        lead["maneuver"]["decel_mps2"] = 12.0
        self.assertIn("lead_decel_exceeded", _codes(validate_scenario(d)))

    def test_spawn_overlap_and_clearance(self) -> None:
        d = _spec("lead_hard_brake", 12)
        lead = [a for a in d["actors"] if a["role"] == "lead_vehicle"][0]
        lead["spawn"]["s_m"] = d["ego"]["spawn"]["s_m"] + 1.0  # overlapping boxes
        r = validate_scenario(d)
        self.assertIn("spawn_clearance", _codes(r))

        d = _spec("cut_in", 12)
        cut = [a for a in d["actors"] if a["role"] == "cut_in_vehicle"][0]
        cut["spawn"]["s_m"] = d["ego"]["spawn"]["s_m"]  # alongside, but moved into ego lane
        cut["spawn"]["lane"] = d["ego"]["lane"]
        cut["spawn"]["d_m"] = d["ego"]["spawn"]["d_m"]
        r = validate_scenario(d)
        self.assertIn("spawn_clearance", _codes(r))

    def test_lateral_lane_clearance(self) -> None:
        d = _spec("cut_in", 13)
        d["road"]["lane_width_m"] = 2.2  # narrower than vehicle width + clearance
        self.assertIn("lateral_clearance", _codes(validate_scenario(d)))

    def test_ttc_bounds(self) -> None:
        d = _spec("stalled_obstacle", 14)
        hz = [a for a in d["actors"] if a["role"] == "stalled_vehicle"][0]
        v = d["ego"]["speed_mps"]
        # instant crash: obstacle 0.4 s ahead at trigger
        shift = hz["trigger_gap_m"] - 0.4 * v
        hz["spawn"]["s_m"] -= shift
        r = validate_scenario(d)
        self.assertTrue(_codes(r) & {"ttc_too_low", "unsolvable_decel"}, r.violations)

        d = _spec("stalled_obstacle", 14)
        hz = [a for a in d["actors"] if a["role"] == "stalled_vehicle"][0]
        hz["spawn"]["s_m"] += 40.0 * v  # far away: trivial non-event
        r = validate_scenario(d)
        self.assertIn("ttc_too_high", _codes(r))

    def test_ttc_lower_bound_independent_of_decel(self) -> None:
        # Cut-in with a small closing speed: TTC 1.2 s < 1.5 s while the required decel stays solvable,
        # so only the TTC lower bound can reject it.
        d = _spec("cut_in", 18)
        cut = [a for a in d["actors"] if a["role"] == "cut_in_vehicle"][0]
        v = d["ego"]["speed_mps"]
        gap, ttc = 6.0, 1.2
        closing = gap / ttc
        shift = cut["trigger_gap_m"] - gap
        cut["spawn"]["s_m"] -= shift
        for w in cut["waypoints"]:
            w["s_m"] -= shift
        cut["trigger_gap_m"] = None
        new_vh = v - closing
        old_vh = cut["speed_mps"]
        cut["speed_mps"] = new_vh
        s0 = cut["spawn"]["s_m"]
        cut["spawn"]["s_m"] = s0 + (old_vh - new_vh) * d["timing"]["run_up_s"]
        for w in cut["waypoints"]:
            w["s_m"] = cut["spawn"]["s_m"] + new_vh * w["t_s"]
            w["speed_mps"] = new_vh
        r = validate_scenario(d)
        codes = _codes(r)
        self.assertIn("ttc_too_low", codes, r.violations)
        self.assertNotIn("unsolvable_decel", codes, r.violations)
        self.assertLessEqual(r.metrics["req_decel_mps2"], ps.MAX_SOLVABLE_DECEL_MPS2)

    def test_req_decel_solvability(self) -> None:
        # Hard braking lead with a short gap: TTC can still be inside the window while the
        # required ego deceleration exceeds the solvable limit.
        d = _spec("lead_hard_brake", 15)
        lead = [a for a in d["actors"] if a["role"] == "lead_vehicle"][0]
        lead["maneuver"]["decel_mps2"] = 7.8
        v = d["ego"]["speed_mps"]
        new_gap = 12.0  # TTC stays >= 1.5 s, but stopping behind the hard-braking lead needs > 6 m/s^2
        shift = lead["trigger_gap_m"] - new_gap
        lead["spawn"]["s_m"] -= shift
        r = validate_scenario(d)
        self.assertFalse(r.ok)
        self.assertIn("unsolvable_decel", _codes(r), r.violations)
        self.assertGreater(r.metrics["req_decel_mps2"], ps.MAX_SOLVABLE_DECEL_MPS2)

    def test_tampered_actor_trajectory_detected(self) -> None:
        d = _spec("cut_in", 16)
        d["actors"][0]["waypoints"][0]["d_m"] += 3.0
        self.assertIn("trajectory_mismatch", _codes(validate_scenario(d)))

    def test_tampered_metrics_detected(self) -> None:
        d = _spec("sharp_curve", 16)
        d["feasibility_metrics"]["a_lat_mps2"] += 1.0
        self.assertIn("metrics_mismatch", _codes(validate_scenario(d)))

    def test_collector_context(self) -> None:
        d = _spec("lane_merge", 17)
        self.assertGreaterEqual(d["collector"]["min_context_s"], 15.0)
        d["collector"]["min_context_s"] = 5.0
        self.assertIn("collector_context_short", _codes(validate_scenario(d)))

    def test_unknown_schema_or_type(self) -> None:
        d = _spec("lane_merge", 17)
        d["schema_version"] = 99
        self.assertIn("schema_version", _codes(validate_scenario(d)))
        d = _spec("lane_merge", 17)
        d["scenario_type"] = "ufo"
        self.assertIn("unknown_scenario_type", _codes(validate_scenario(d)))
        self.assertFalse(validate_scenario({"scenario_type": "cut_in"}).ok)
        self.assertFalse(validate_scenario(None).ok)


def _retime(d: dict) -> dict:
    """Recompute waypoints / collector duration after an edit and drop stored cross-check values,
    so a negative test exercises the edited invariant rather than stale waypoints or metrics."""
    times = ps._times(d["timing"]["total_duration_s"])
    d["ego"]["waypoints"] = ps._waypoints(lambda t: ps._ego_state(d["ego"], t), times)
    for a in d["actors"]:
        a["waypoints"] = ps._waypoints((lambda a: lambda t: ps._actor_state(a, t))(a), times)
        if a.get("trigger_gap_m") is not None:
            a["trigger_gap_m"] = None
    d["collector"]["target_duration_s"] = d["timing"]["total_duration_s"]
    d["feasibility_metrics"] = {}
    return d


def _role(d: dict, role: str) -> dict:
    return [a for a in d["actors"] if a["role"] == role][0]


def _extra_actor(d: dict, s_m: float, d_m: float) -> dict:
    """A stationary background vehicle (not a hazard role) placed at (s_m, d_m)."""
    import copy

    a = copy.deepcopy(d["actors"][0])
    a.update({"id": "bg", "role": "background_vehicle", "speed_mps": 0.0, "maneuver": {"kind": "static"},
              "trigger_gap_m": None})
    a["spawn"]["s_m"] = s_m
    a["spawn"]["d_m"] = d_m
    d["actors"].append(a)
    return a


class TestR2ValidatorContracts(unittest.TestCase):
    """R2 regressions for Skeptic PR #390 R1 fix list (items 1-3)."""

    def assertRejected(self, d: dict, code: str) -> ValidationResult:  # noqa: N802
        r = validate_scenario(d)
        self.assertFalse(r.ok, (code, r.violations))
        self.assertIn(code, _codes(r), r.violations)
        return r

    # ---- item 1 (Major): cut_in completion must include the lateral lane-change duration T
    def test_cut_in_completion_includes_lateral_duration(self) -> None:
        seen_T_gt_ttc = 0
        for diff in ("easy", "medium", "hard"):
            for seed in range(12):
                d = _spec("cut_in", seed, difficulty=diff)
                T = _role(d, "cut_in_vehicle")["maneuver"]["lateral_duration_s"]
                r = validate_scenario(d)
                self.assertTrue(r.ok, r.violations)
                self.assertGreaterEqual(r.metrics["event_completion_s"], T - 1e-6, (diff, seed))
                self.assertGreaterEqual(r.metrics["event_completion_s"], r.metrics["ttc_s"] - 1e-6)
                self.assertAlmostEqual(d["feasibility_metrics"]["event_completion_s"],
                                       r.metrics["event_completion_s"], places=3)
                if T > r.metrics["ttc_s"] + 0.2:
                    seen_T_gt_ttc += 1
                    # ttc < event_duration_s < T: the lane change has not finished -> must be rejected
                    mid = 0.5 * (T + r.metrics["ttc_s"])
                    e = _spec("cut_in", seed, difficulty=diff)
                    e["timing"]["event_duration_s"] = mid
                    e["timing"]["total_duration_s"] = e["timing"]["run_up_s"] + mid + e["timing"]["recovery_s"]
                    rr = self.assertRejected(_retime(e), "event_completion_exceeds_duration")
                    self.assertGreaterEqual(rr.metrics["event_completion_s"], T - 1e-6)
        self.assertGreater(seen_T_gt_ttc, 0, "need cut-ins with T > ttc to exercise the bug")

    def test_cut_in_hard_seed0_completion_is_max_T_ttc(self) -> None:
        d = _spec("cut_in", 0, difficulty="hard")
        T = _role(d, "cut_in_vehicle")["maneuver"]["lateral_duration_s"]
        r = validate_scenario(d)
        self.assertGreater(T, r.metrics["ttc_s"])
        self.assertAlmostEqual(r.metrics["event_completion_s"], T, places=3)

    # ---- item 2 (Minor): validator contract gaps
    def test_actor_dimensions_must_be_positive(self) -> None:
        for t in SCENARIO_TYPES:
            for key in ("length_m", "width_m"):
                for bad in (0.0, -1.0):
                    d = _spec(t, 3)
                    d["actors"][-1][key] = bad
                    self.assertRejected(_retime(d), "non_positive_geometry")
            for i in range(len(_spec(t, 3)["actors"])):
                d = _spec(t, 3)
                d["actors"][i]["width_m"] = 0.0
                self.assertRejected(_retime(d), "non_positive_geometry")

    def test_maneuver_kind_per_family(self) -> None:
        cases = [
            ("cut_in", "cut_in_vehicle", "static"),
            ("cut_in", "cut_in_vehicle", "constant"),
            ("lead_hard_brake", "lead_vehicle", "constant"),
            ("lead_hard_brake", "lead_vehicle", "static"),
            ("occlusion_reveal", "emerging_hazard", "static"),
            ("occlusion_reveal", "emerging_hazard", "lane_change"),
        ]
        for t, role, kind in cases:
            d = _spec(t, 2)
            _role(d, role)["maneuver"]["kind"] = kind
            self.assertRejected(_retime(d), "maneuver_kind")

    def test_stalled_vehicle_must_be_stationary_in_ego_lane(self) -> None:
        for sp in (0.5, 1.0, 10.0, -0.5):
            d = _spec("stalled_obstacle", 1)
            _role(d, "stalled_vehicle")["speed_mps"] = sp
            self.assertRejected(_retime(d), "stalled_not_stationary")
        for dd in (4.0, -4.0, 0.5):
            d = _spec("stalled_obstacle", 1)
            _role(d, "stalled_vehicle")["spawn"]["d_m"] = dd
            self.assertRejected(_retime(d), "stalled_lane_mismatch")

    def test_lead_vehicle_must_be_in_ego_lane(self) -> None:
        for dd in (4.0, -4.0):
            d = _spec("lead_hard_brake", 2)
            _role(d, "lead_vehicle")["spawn"]["d_m"] = dd
            self.assertRejected(_retime(d), "lead_lane_mismatch")

    def test_merge_target_lane_vehicle_must_be_in_target_lane(self) -> None:
        for seed in range(4):
            d = _spec("lane_merge", seed)
            tv = _role(d, "target_lane_vehicle")
            tv["spawn"]["d_m"] = -tv["spawn"]["d_m"]
            self.assertRejected(_retime(d), "target_lane_mismatch")

    def test_retime_helper_keeps_valid_specs_valid(self) -> None:
        for t in SCENARIO_TYPES:
            self.assertTrue(validate_scenario(_retime(_spec(t, 4))).ok, t)

    # ---- item 3: Skeptic mutants M01-M17
    def test_m01_trigger_time_equals_run_up(self) -> None:
        d = _spec("stalled_obstacle", 5)
        d["timing"]["event_trigger_s"] = d["timing"]["run_up_s"] + 0.5
        self.assertRejected(d, "trigger_time_mismatch")

    def test_m02_collector_target_duration_matches_total(self) -> None:
        d = _spec("lane_merge", 5)
        d["collector"]["target_duration_s"] = d["timing"]["total_duration_s"] + 1.0
        self.assertRejected(d, "collector_duration_mismatch")

    def test_m03_collector_context_not_above_run_up(self) -> None:
        d = _spec("lane_merge", 6)
        d["collector"]["min_context_s"] = d["timing"]["run_up_s"] + 1.0
        self.assertRejected(d, "collector_context_short")

    def test_m04_event_tag_matches_family(self) -> None:
        d = _spec("sharp_curve", 5)
        d["collector"]["expected_event_tag"] = "cut_in"
        self.assertRejected(d, "event_tag_mismatch")

    def test_m05_merge_taper_length(self) -> None:
        d = _spec("lane_merge", 7)
        T = d["ego"]["maneuver"]["lateral_duration_s"]
        d["road"]["merge_taper_length_m"] = 0.5 * d["ego"]["speed_mps"] * T
        self.assertRejected(d, "merge_taper_short")
        d["road"]["merge_taper_length_m"] = None
        self.assertRejected(d, "merge_taper_short")

    def test_m06_merge_single_lane_shift(self) -> None:
        for shift in (0.0, 2.0):
            d = _spec("lane_merge", 8)
            em = d["ego"]["maneuver"]
            sgn = 1.0 if em["target_d_m"] > 0 else -1.0
            em["target_d_m"] = sgn * shift * d["road"]["lane_width_m"]
            _role(d, "target_lane_vehicle")["spawn"]["d_m"] = em["target_d_m"]
            self.assertRejected(_retime(d), "merge_lateral_shift")

    def test_m07_curve_angle_range(self) -> None:
        for ang in (0.0, -30.0, 180.5, 270.0, None):
            d = _spec("sharp_curve", 5)
            d["road"]["curve_angle_deg"] = ang
            self.assertRejected(d, "curve_angle_invalid")

    def test_m08_curve_start_at_ego_trigger_position(self) -> None:
        for delta in (5.0, -5.0):
            d = _spec("sharp_curve", 6)
            d["road"]["curve_start_s_m"] += delta
            self.assertRejected(d, "curve_start_mismatch")

    def test_m09_cut_in_finishes_in_ego_lane(self) -> None:
        d = _spec("cut_in", 5)
        c = _role(d, "cut_in_vehicle")
        c["maneuver"]["target_d_m"] = c["spawn"]["d_m"]  # never leaves its own lane
        self.assertRejected(_retime(d), "cut_in_target_lane")

    def test_m10_cut_in_starts_in_adjacent_lane(self) -> None:
        d = _spec("cut_in", 6)
        _role(d, "cut_in_vehicle")["spawn"]["d_m"] = d["ego"]["spawn"]["d_m"]
        self.assertRejected(_retime(d), "cut_in_start_lane")

    def test_m11_reveal_emerge_ends_at_trigger(self) -> None:
        for delta in (0.5, -0.5):
            d = _spec("occlusion_reveal", 5)
            _role(d, "emerging_hazard")["maneuver"]["emerge_start_s"] += delta
            self.assertRejected(_retime(d), "reveal_time_mismatch")

    def test_m12_same_lane_gap_below_5m_during_run_up(self) -> None:
        # Background vehicle stopped behind ego, same lane, bumper gap 3 m (>= 0, < 5 m).
        d = _spec("lead_hard_brake", 5)
        _extra_actor(d, d["ego"]["spawn"]["s_m"] - 0.5 * (d["ego"]["length_m"] + d["actors"][0]["length_m"]) - 3.0,
                     d["ego"]["spawn"]["d_m"])
        r = self.assertRejected(_retime(d), "spawn_clearance")
        self.assertEqual(len(r.violations), 1, r.violations)

    def test_m13_adjacent_side_clearance_below_half_metre(self) -> None:
        # Static vehicle beside the ego lane on a normal 4 m lane grid: side gap 2.3 - 2.0 = 0.3 m.
        d = _spec("occlusion_reveal", 5)
        self.assertEqual(d["road"]["lane_width_m"], 4.0)
        _extra_actor(d, d["ego"]["spawn"]["s_m"] + 30.0, 2.3)
        r = self.assertRejected(_retime(d), "lateral_clearance")
        self.assertEqual(len(r.violations), 1, r.violations)
        ok = _spec("occlusion_reveal", 5)
        _extra_actor(ok, ok["ego"]["spawn"]["s_m"] + 30.0, 2.5)  # side gap exactly 0.5 m is allowed
        self.assertTrue(validate_scenario(_retime(ok)).ok)

    def test_m14_stored_trigger_gap_cross_check(self) -> None:
        for t, role in (("cut_in", "cut_in_vehicle"), ("stalled_obstacle", "stalled_vehicle"),
                        ("lead_hard_brake", "lead_vehicle"), ("occlusion_reveal", "emerging_hazard")):
            d = _spec(t, 5)
            _role(d, role)["trigger_gap_m"] += 2.0
            self.assertRejected(d, "trigger_gap_mismatch")

    def test_m15_waypoints_cover_full_duration(self) -> None:
        d = _spec("cut_in", 9)
        d["actors"][0]["waypoints"] = d["actors"][0]["waypoints"][:-4]
        self.assertLess(d["actors"][0]["waypoints"][-1]["t_s"], d["timing"]["total_duration_s"] - 1.0)
        self.assertRejected(d, "trajectory_mismatch")
        d = _spec("cut_in", 9)
        d["ego"]["waypoints"] = d["ego"]["waypoints"][1:]
        self.assertRejected(d, "trajectory_mismatch")

    def test_m16_unknown_difficulty_rejected(self) -> None:
        for bad in ("insane", "", None, 3):
            d = _spec("lead_hard_brake", 5)
            d["difficulty"] = bad
            self.assertRejected(d, "unknown_difficulty")

    def test_m17_cut_in_trigger_gap_below_5m_independent_of_ttc(self) -> None:
        # g = 4.0 m, closing 1.5 m/s -> TTC 2.67 s (>= 1.5) and req decel ~0.56 m/s^2 (solvable):
        # only the cut-in trigger-gap bound can reject it.
        d = _spec("cut_in", 5)
        c = _role(d, "cut_in_vehicle")
        v = d["ego"]["speed_mps"]
        gap, closing = 4.0, 1.5
        c["spawn"]["s_m"] -= c["trigger_gap_m"] - gap
        old = c["speed_mps"]
        c["speed_mps"] = v - closing
        c["spawn"]["s_m"] += (old - c["speed_mps"]) * d["timing"]["run_up_s"]
        r = self.assertRejected(_retime(d), "trigger_gap_short")
        self.assertEqual(_codes(r), {"trigger_gap_short"}, r.violations)
        self.assertGreaterEqual(r.metrics["ttc_s"], ps.MIN_TTC_S)


class TestExportLoad(TempDirCase):
    def test_export_schema(self) -> None:
        for t in SCENARIO_TYPES:
            d = _spec(t, 21)
            for k in ("schema_version", "scenario_id", "scenario_type", "seed", "difficulty", "map_name",
                      "timing", "ego", "actors", "road", "collector", "feasibility_metrics"):
                self.assertIn(k, d, (t, k))
            for k in ("run_up_s", "event_trigger_s", "event_duration_s", "recovery_s", "total_duration_s"):
                self.assertIn(k, d["timing"])
            self.assertEqual(d["map_name"], "west_coast_usa")
            self.assertTrue(d["actors"])
            for a in d["actors"]:
                for k in ("role", "spawn", "trigger_time_s", "maneuver", "waypoints"):
                    self.assertIn(k, a)
            self.assertEqual(d["collector"]["expected_event_tag"], ps.EVENT_TAGS[t])
            self.assertGreaterEqual(d["collector"]["min_context_s"], 15.0)
            json.dumps(d, allow_nan=False)

    def test_round_trip_and_revalidate(self) -> None:
        for t in SCENARIO_TYPES:
            s = generate_scenario(t, 22, difficulty="hard")
            p = save_beamng_spec(s, self.tmp / f"{t}.json")
            raw = p.read_text(encoding="utf-8")
            self.assertEqual(raw, json.dumps(json.loads(raw), sort_keys=True, indent=2, allow_nan=False) + "\n")
            back = load_beamng_spec(p)
            self.assertIsInstance(back, ScenarioSpec)
            self.assertEqual(export_beamng_spec(back), export_beamng_spec(s))
            self.assertTrue(validate_scenario(back).ok)
            self.assertEqual(back, s)

    def test_atomic_write_leaves_no_temp_and_preserves_on_failure(self) -> None:
        s = generate_scenario("cut_in", 23)
        target = self.tmp / "a.json"
        save_beamng_spec(s, target)
        before = target.read_bytes()
        orig = ps.os.replace

        def boom(*a, **k):
            raise OSError("simulated replace failure")

        ps.os.replace = boom
        try:
            with self.assertRaises(OSError):
                save_beamng_spec(generate_scenario("cut_in", 24), target)
        finally:
            ps.os.replace = orig
        self.assertEqual(target.read_bytes(), before)
        leftovers = [p.name for p in self.tmp.iterdir() if p.name != "a.json"]
        self.assertEqual(leftovers, [])

    def test_load_rejects_corrupt(self) -> None:
        p = self.tmp / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_beamng_spec(p)
        p.write_text("[1, 2]", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_beamng_spec(p)

    def test_cli(self) -> None:
        out = self.tmp / "cli"
        p = subprocess.run(
            [PY, "-m", "python.rl.procedural_scenarios", "--seed", "42", "--out-dir", str(out), "--count-per-type", "2"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        files = sorted(out.glob("*.json"))
        self.assertEqual(len(files), 12)
        for f in files:
            self.assertTrue(validate_scenario(load_beamng_spec(f)).ok, f.name)
        out2 = self.tmp / "cli2"
        subprocess.run(
            [PY, "-m", "python.rl.procedural_scenarios", "--seed", "42", "--out-dir", str(out2), "--count-per-type", "2"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60, check=True,
        )
        for f in files:
            self.assertEqual(f.read_bytes(), (out2 / f.name).read_bytes())
        bad = subprocess.run(
            [PY, "-m", "python.rl.procedural_scenarios", "--seed", "1", "--out-dir", str(self.tmp / "bad"), "--run-up-s", "14.9"],
            cwd=str(ROOT), capture_output=True, text=True, timeout=60,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertFalse((self.tmp / "bad").exists() and any((self.tmp / "bad").iterdir()))

    def test_validate_cli(self) -> None:
        p = save_beamng_spec(generate_scenario("sharp_curve", 3), self.tmp / "v.json")
        r = subprocess.run([PY, "-m", "python.rl.procedural_scenarios", "--validate", str(p)],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(p.read_text())
        d["timing"]["run_up_s"] = 14.9
        p.write_text(json.dumps(d))
        r = subprocess.run([PY, "-m", "python.rl.procedural_scenarios", "--validate", str(p)],
                           cwd=str(ROOT), capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0)


class TestRuntimeBudget(unittest.TestCase):
    def test_fast(self) -> None:
        t0 = time.perf_counter()
        generate_suite(1, count_per_type=5)
        self.assertLess(time.perf_counter() - t0, 5.0)


class TestRealClipConventions(unittest.TestCase):
    def test_recorded_clip_conventions(self) -> None:
        found = [c for c in REAL_CLIPS if (c / "clip_tags.json").exists()]
        if not found:
            _skip("real_clip_conventions", "no recorded BeamNG clips on this host")
            return
        suite = generate_suite(0, count_per_type=3)
        for c in found:
            tags = json.loads((c / "clip_tags.json").read_text(encoding="utf-8"))
            rows = [json.loads(l) for l in (c / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            speeds = [r["ego"]["speed_mps"] for r in rows if isinstance(r.get("ego"), dict)]
            moving = sorted(s for s in speeds if s > 1.0)
            lw = [r["road"]["lane_width_m"] for r in rows if isinstance(r.get("road"), dict) and r["road"].get("lane_width_m")]
            span = rows[-1]["t"] - rows[0]["t"]
            same_map = [s for s in suite if s.map_name == tags.get("map")]
            print(
                f"[real-clip] {c.name}: map={tags.get('map')} edge_case={tags.get('edge_case')} span_s={span:.1f} "
                f"moving_speed_med={moving[len(moving)//2] if moving else float('nan'):.2f} "
                f"lane_width={lw[0] if lw else 'n/a'} generated_same_map={len(same_map)}/{len(suite)}"
            )
            self.assertGreaterEqual(span, MIN_RUN_UP_S, "recorded clips carry >= 15 s of context")
            if tags.get("map") == "west_coast_usa":
                self.assertEqual(len(same_map), len(suite))
            if lw:
                med = sorted(lw)[len(lw) // 2]
                # road.lane_width_m is per-sample; wide values are multi-lane road widths, so only
                # compare clips whose median is a single-lane width.
                if med < 6.0:
                    self.assertTrue(3.0 <= med <= 5.5, f"recorded single-lane width {med} outside 3-5.5 m")
                    self.assertTrue(3.0 <= suite[0].road.lane_width_m <= 5.5)
            for s in suite:
                self.assertLessEqual(s.ego.speed_mps, ps.MAX_SPEED_MPS)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print(f"ALL {result.testsRun} RL procedural-scenario tests passed.")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
