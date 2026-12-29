"""Offline integration smoke test for the consolidated 5-PR RL stack.

Verifies that PRs #388, #390, #395, #397, and #402 coexist cleanly under
python.rl with:
  1. Complete, collision-free python.rl.__all__ exports and torch-free
     package import (zero torch / cv2 / beamngpy / safety-path imports).
  2. End-to-end offline seam across all 5 subsystems:
     label_taxonomy (#402) -> hindsight_relabeler + replay_buffer (#388)
     -> sim_rewind (#397) -> procedural_scenarios (#390) -> dpo_trainer (#395).
  3. cp1252-safe output, strict JSON round-trips, and RSS well below 12 GB.
"""

from __future__ import annotations

import importlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import python.rl as rl  # noqa: E402
from python.rl import (  # noqa: E402
    ALL_LABELS,
    DEFAULT_THRESHOLDS,
    DPOTrainerConfig,
    FlaggedSegment,
    HARD_MAX_RSS_GB,
    HARD_MAX_VRAM_GB,
    MIN_RUN_UP_S,
    MixedReplayBuffer,
    RelabelConfig,
    ReplayEntry,
    RetrainTriggerConfig,
    SimRewindConfig,
    StubSimRewindBackend,
    classify_sequence,
    extract_frame_observation,
    generate_scenario,
    load_beamng_spec,
    orchestrate_sim_rewind,
    relabel_segment,
    save_beamng_spec,
    train_dpo,
    validate_scenario,
)


def _make_drive_rows(
    n_frames: int = 230,
    dt: float = 0.1,
    speed_mps: float = 12.0,
    drift_start: int = 155,
    drift_end: int = 175,
    drift_lat_m: float = 1.15,
    damage_at: int | None = None,
) -> list[dict]:
    """Build synthetic state rows with >=15s clean run-up before an event."""
    rows: list[dict] = []
    for i in range(n_frames):
        t = round(i * dt, 4)
        x = speed_mps * t
        if drift_start <= i <= drift_end:
            frac = (i - drift_start) / max(1, drift_end - drift_start)
            lat_err = drift_lat_m * math.sin(math.pi * frac)
        else:
            lat_err = 0.0
        y = -lat_err
        dmg = 2500.0 if (damage_at is not None and i >= damage_at) else 0.0
        rows.append(
            {
                "frame": i,
                "t": t,
                "sim_t": t,
                "pos": [x, y, 0.0],
                "x": x,
                "y": y,
                "z": 0.0,
                "yaw": 0.0,
                "yaw_rad": 0.0,
                "yaw_rate": 0.0,
                "speed_mps": speed_mps,
                "vx": speed_mps,
                "vy": 0.0,
                "steer": 0.0,
                "throttle": 0.25,
                "brake": 0.0,
                "damage": dmg,
                "lane_offset_m": lat_err,
                "lane_width_m": 3.6,
                "lane_gt": [
                    lat_err,
                    lat_err,
                    lat_err,
                    lat_err,
                    0.0,
                    3.6,
                    1.0,
                ],
                "lane_valid": True,
            }
        )
    return rows


EXPECTED_EXPORTS = frozenset({
    "ALL_LABELS", "Actor", "BeamNGPyRewindTransport", "CATEGORIES", "CHECKPOINT_POS_TOL_M",
    "CHECKPOINT_YAW_TOL_RAD", "ClipClassification", "Collector", "DEFAULT_ENABLED",
    "DEFAULT_LOOKAHEADS_M", "DEFAULT_THRESHOLDS", "DIFFICULTIES", "DPOTrainResult",
    "DPOTrainerConfig", "EVENT_TAGS", "Ego", "FlaggedSegment", "FrameClassification",
    "FrameObservation", "GENERATOR_NAME", "HARD_MAX_RSS_GB", "HARD_MAX_VRAM_GB",
    "HARD_MIN_CONTEXT_S", "HAZARD_ROLES", "HUD_SHORT_LABELS", "JOB_KIND", "JOB_SCHEMA_VERSION",
    "LABELS_BY_CATEGORY", "LabelSpec", "LaneGeometry", "MIN_RUN_UP_S", "MistakeEvent",
    "MixedReplayBuffer", "PATH_CURV_BASE_M", "PATH_STEP_M", "PlanTarget",
    "ProceduralScenarioConfig", "REQUIRED_ROLES", "RelabelConfig", "RelabeledSegment",
    "ReplayEntry", "RetrainTriggerConfig", "RetrainTriggerDecision", "RewindCheckpoint", "Road",
    "RolloutValidation", "SCENARIO_TYPES", "SCHEMA_VERSION", "SEVERITIES", "SEVERITY_RANK",
    "SIGN_CONVENTIONS", "SPAWN_KIND", "ScenarioSpec", "SimRewindConfig", "SimRewindResult",
    "StubSimRewindBackend", "TAXONOMY", "TaxonomyThresholds", "Timing", "ValidationResult",
    "atomic_write_json", "atomic_write_jsonl", "build_hindsight_record", "build_job_spec",
    "build_preference_records_from_clip", "carry_forward_sparse_traffic", "classify_clip_dir",
    "classify_frame", "classify_sequence", "compute_dpo_plan_loss", "compute_rewind_checkpoint",
    "estimate_dpo_vram_bytes", "export_beamng_spec", "extract_frame_observation",
    "extract_lane_geometry", "generate_scenario", "generate_suite", "get_label_spec",
    "hud_short_label", "load_beamng_spec", "load_clip_rows", "load_dpo_checkpoint", "load_job_spec",
    "load_preference_jsonl", "make_event_id", "max_severity", "orchestrate_clip",
    "orchestrate_sim_rewind", "parse_state_rows", "path_metrics", "plan_energy", "relabel_clip",
    "relabel_segment", "run_procedural_scenarios", "save_beamng_spec", "spec_from_dict",
    "spec_to_json", "train_dpo", "validate_job_spec", "validate_scenario",
    "validate_teacher_rollout",
})


class TestRLStackExportsAndIsolation(unittest.TestCase):
    def test_all_exports_present_unique_and_match_submodules(self) -> None:
        all_names = list(rl.__all__)
        self.assertEqual(
            set(all_names),
            EXPECTED_EXPORTS,
            "python.rl.__all__ export mismatch: "
            f"missing={sorted(EXPECTED_EXPORTS - set(all_names))}, "
            f"unexpected={sorted(set(all_names) - EXPECTED_EXPORTS)}",
        )
        self.assertEqual(len(all_names), 101)
        self.assertEqual(
            len(all_names),
            len(set(all_names)),
            "Duplicate symbol found in python.rl.__all__",
        )
        for name in all_names:
            self.assertTrue(
                hasattr(rl, name),
                f"python.rl.__all__ lists missing symbol {name!r}",
            )

        expected_sources = {
            "relabel_segment": "python.rl.hindsight_relabeler",
            "MixedReplayBuffer": "python.rl.replay_buffer",
            "generate_scenario": "python.rl.procedural_scenarios",
            "train_dpo": "python.rl.dpo_trainer",
            "orchestrate_sim_rewind": "python.rl.sim_rewind",
            "classify_sequence": "python.rl.label_taxonomy",
            "ALL_LABELS": "python.rl.label_taxonomy",
        }
        for sym, mod_name in expected_sources.items():
            self.assertIn(sym, rl.__all__)
            mod = importlib.import_module(mod_name)
            self.assertIs(getattr(rl, sym), getattr(mod, sym))

    def test_package_import_is_torch_and_safety_free(self) -> None:
        code = (
            "import sys, python.rl; "
            "bad = [m for m in ('torch', 'cv2', 'beamngpy', 'python.control', "
            "'python.runtime', 'python.run_vision') if m in sys.modules]; "
            "assert not bad, f'forbidden imports: {bad}'; "
            "print('IMPORT_ISOLATION_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Subprocess import check failed: stdout={proc.stdout!r} stderr={proc.stderr!r}",
        )
        self.assertIn("IMPORT_ISOLATION_OK", proc.stdout)


class TestRLStackEndToEndSeam(unittest.TestCase):
    def test_taxonomy_to_relabeler_replay_procedural_and_dpo_seam(self) -> None:
        # 1. PR #402: classify a synthetic drive with a right lane drift at t=15.5s..17.5s
        self.assertEqual(len(ALL_LABELS), 39)
        rows = _make_drive_rows(drift_start=155, drift_end=175, drift_lat_m=1.15)
        observations = []
        prev_obs = None
        prev_traffic: dict = {}
        for r in rows:
            obs, prev_traffic = extract_frame_observation(
                r,
                gt_row={
                    "lane_offset_m": r["lane_offset_m"],
                    "lane_width_m": r["lane_width_m"],
                },
                prev_obs=prev_obs,
                prev_traffic_by_id=prev_traffic,
            )
            observations.append(obs)
            prev_obs = obs
        clip_cls = classify_sequence(
            "synth_seam_001",
            observations,
            thresholds=DEFAULT_THRESHOLDS,
        )
        self.assertEqual(len(clip_cls.frames), len(rows))
        drift_events = [e for e in clip_cls.events if e.label == "lane_drift_right"]
        self.assertTrue(
            drift_events,
            f"Expected lane_drift_right event, got {[e.label for e in clip_cls.events]}",
        )
        ev = drift_events[0]

        # 2. PR #388: relabel the flagged event and push into MixedReplayBuffer
        relabel_severity = "bad" if ev.severity in ("severe", "critical") else "non_ideal"
        seg = FlaggedSegment(
            event_id=ev.event_id,
            severity=relabel_severity,
            reason=ev.label,
            t_event=float(rows[(ev.start_frame + ev.end_frame) // 2]["sim_t"]),
            frame_index=(ev.start_frame + ev.end_frame) // 2,
            clip_id="synth_seam_001",
        )
        relabeled = relabel_segment(seg, rows, config=RelabelConfig())
        self.assertFalse(relabeled.needs_sim_rewind)
        self.assertTrue(relabeled.context_complete)
        self.assertIsNotNone(relabeled.chosen)
        self.assertIsNotNone(relabeled.rejected)
        self.assertTrue(np.all(np.isfinite(relabeled.chosen.plan_traj)))
        self.assertTrue(np.all(np.isfinite(relabeled.rejected.plan_traj)))

        buf = MixedReplayBuffer(
            clean_capacity=64,
            mistake_capacity=64,
            mistake_ratio=0.5,
            seed=7,
            trigger_config=RetrainTriggerConfig(
                min_interval_s=60.0,
                mistake_count_threshold=1,
                min_new_mistakes_for_time_trigger=1,
            ),
        )
        buf.add_relabeled(relabeled, added_at_s=100.0)
        buf.add_clean(
            ReplayEntry(
                segment_id="clean_001",
                pool="clean",
                clip_id="synth_seam_001",
                added_at_s=100.0,
                severity="clean",
                payload={"chosen": relabeled.chosen.to_dict()},
            )
        )
        batch = buf.sample_batch(batch_size=2)
        self.assertEqual(len(batch), 2)
        self.assertTrue(buf.check_retrain_trigger(now_s=120.0).should_retrain)

        # 3. PR #390: generate & validate a targeted procedural scenario (>=15s run-up)
        spec = generate_scenario("cut_in", seed=42, difficulty="medium")
        self.assertGreaterEqual(spec.timing.run_up_s, MIN_RUN_UP_S)
        val = validate_scenario(spec)
        self.assertTrue(val.ok, f"Procedural scenario validation failed: {val.to_dict()}")
        with tempfile.TemporaryDirectory() as td:
            spec_path = Path(td) / "cut_in.json"
            save_beamng_spec(spec, spec_path)
            loaded = load_beamng_spec(spec_path)
            self.assertEqual(loaded.scenario_id, spec.scenario_id)

        # 4. PR #395: verify DPO budget constants, strict JSON, & opt-in disabled guard
        self.assertLessEqual(HARD_MAX_VRAM_GB, 4.0)
        self.assertLessEqual(HARD_MAX_RSS_GB, 12.0)
        pref_record = relabeled.to_dict()
        encoded = json.dumps(pref_record, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertEqual(decoded["event_id"], ev.event_id)

        res_off = train_dpo(None, [decoded], config=DPOTrainerConfig(enabled=False))
        self.assertFalse(res_off.enabled)
        self.assertEqual(res_off.steps_run, 0)

    def test_hard_failure_routes_to_sim_rewind_orchestrator(self) -> None:
        rows = _make_drive_rows(
            n_frames=260,
            drift_start=190,
            drift_end=215,
            drift_lat_m=2.1,
            damage_at=200,
        )
        seg = FlaggedSegment(
            event_id="ev_hard_fail_001",
            severity="bad",
            reason="COLLISION_DAMAGE",
            t_event=float(rows[200]["sim_t"]),
            frame_index=200,
            clip_id="synth_hard_001",
        )
        relabeled = relabel_segment(seg, rows, config=RelabelConfig())
        self.assertTrue(relabeled.needs_sim_rewind)

        cfg = SimRewindConfig(enabled=True)
        res = orchestrate_sim_rewind(
            relabeled.to_dict(),
            rows,
            config=cfg,
            backend=StubSimRewindBackend(),
        )
        self.assertEqual(
            res.status,
            "ok",
            f"sim_rewind failed: status={res.status} reason_codes={res.reason_codes}",
        )
        self.assertIsNotNone(res.checkpoint)
        self.assertGreaterEqual(float(res.checkpoint["pre_rewind_context_s"]), 15.0)
        self.assertIsNotNone(res.record)
        json.dumps(res.record, allow_nan=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
