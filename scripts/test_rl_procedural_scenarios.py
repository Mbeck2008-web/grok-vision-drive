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
        txt = (ROOT / "python" / "rl" / "__init__.py").read_text(encoding="utf-8")
        self.assertNotIn("import", txt)
        self.assertLessEqual(len([l for l in txt.splitlines() if l.strip()]), 1)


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
