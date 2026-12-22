#!/usr/bin/env python3
"""Offline unit & invariant tests for Closed-loop RL Phase 3c:
  - python/rl/sim_rewind.py (Sim-Rewind Clean Teacher Rollout Orchestrator)

CPU-only, torch-free. The real BeamNG clip_003 check runs only when the clip is
present on the box (or via --real-clip <dir>); otherwise it is skipped via
gvd_test_env.skip_check so CI passes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from python.train.plan_labels import (  # noqa: E402
    PLAN_FEAT,
    PLAN_HORIZON_S,
    PLAN_STEPS,
    PLAN_T_IDXS,
    extract_lookahead_action,
    extract_plan_labels_from_arrays,
    wrap_yaw,
)
from python.rl.sim_rewind import (  # noqa: E402
    BeamNGPyRewindTransport,
    SimRewindConfig,
    StubSimRewindBackend,
    atomic_write_json,
    atomic_write_jsonl,
    build_job_spec,
    compute_rewind_checkpoint,
    load_job_spec,
    orchestrate_clip,
    orchestrate_sim_rewind,
    parse_state_rows,
    validate_teacher_rollout,
)

REAL_CLIP = Path("/workspace/rv-preview/drift_eval/clip_003_sharp_curve_west_coast_usa")
T0 = 1000.0


def synth_spin_drive(
    *,
    dt: float = 0.1,
    duration_s: float = 40.0,
    v: float = 6.0,
    turn: str = "left",
    radius_m: float = 6.0,
    spin_peak_rps: float = 2.0,
    t_curve_s: float = 22.0,
    stop_before_s: float = 0.0,
    damage_at_s: float | None = None,
    obstacles: list[tuple[float, float]] | None = None,
    nan_at_s: float | None = None,
) -> list[dict]:
    """Straight (heading +x) then a constant-radius turn; body yaw-rate spikes in the turn."""
    sgn = 1.0 if turn == "left" else -1.0
    n = int(round(duration_s / dt)) + 1
    rows = []
    x, y, th = 0.0, 0.0, 0.0
    for i in range(n):
        t = i * dt
        moving = t >= stop_before_s
        vi = v if moving else 0.0
        kappa = (sgn / radius_m) if t >= t_curve_s else 0.0
        if i > 0 and moving:
            th_prev = th
            th = th + kappa * vi * dt
            x += vi * dt * math.cos(0.5 * (th + th_prev))
            y += vi * dt * math.sin(0.5 * (th + th_prev))
        yr = kappa * vi
        if t_curve_s + 1.0 <= t <= t_curve_s + 3.0:
            phase = (t - (t_curve_s + 1.0)) / 2.0
            yr = yr + sgn * (spin_peak_rps - abs(kappa * vi)) * math.sin(math.pi * phase)
        dmg = 1.0 if (damage_at_s is not None and t >= damage_at_s) else 0.0
        ego = {
            "sim_t": T0 + t,
            "speed_mps": vi,
            "yaw_rate": yr,
            "damage": dmg,
            "pos": [x, y, 0.0],
            "dir": [math.cos(th), math.sin(th), 0.0],
            "vel": [vi * math.cos(th), vi * math.sin(th), 0.0],
        }
        if nan_at_s is not None and abs(t - nan_at_s) < 1e-9:
            ego["pos"] = [float("nan"), y, 0.0]
        row = {"i": i, "ego": ego, "segment": "synth#0"}
        if obstacles is not None:
            row["traffic"] = [
                {"name": f"obs{k}", "pos": [ox, oy, 0.0], "length_m": 4.6, "width_m": 2.0}
                for k, (ox, oy) in enumerate(obstacles)
            ]
        rows.append(row)
    return rows


def rewind_record(rows: list[dict], t_event_rel: float, reasons=("spin_out",), needs=True, **extra) -> dict:
    """#388-shaped needs_sim_rewind record (dict form, no import of #388)."""
    idx = int(round(t_event_rel / 0.1))
    rec = {
        "event_id": "evt_synth",
        "clip_id": "synth",
        "severity": "bad",
        "reason": reasons[0] if reasons else "spin_out",
        "t_event": rows[idx]["ego"]["sim_t"],
        "frame_index": idx,
        "context_s": t_event_rel,
        "context_complete": True,
        "needs_sim_rewind": needs,
        "sim_rewind_reasons": list(reasons),
        "chosen": {},
        "rejected": {},
    }
    rec.update(extra)
    return rec


def enabled_cfg(**kw) -> SimRewindConfig:
    kw.setdefault("enabled", True)
    return SimRewindConfig(**kw)


class TestDefaultOff(unittest.TestCase):
    def test_default_config_disabled(self):
        self.assertFalse(SimRewindConfig().enabled)

    def test_disabled_returns_disabled_and_no_record(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows)
        self.assertEqual(res.status, "disabled")
        self.assertIsNone(res.record)
        self.assertIsNone(res.job_spec)

    def test_disabled_clip_writes_nothing(self):
        rows = synth_spin_drive()
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "o.jsonl"
            res = orchestrate_clip(rows, [rewind_record(rows, 24.0)], out_path=out)
            self.assertFalse(out.exists())
            self.assertTrue(all(r.status == "disabled" for r in res))

    def test_cli_without_enable_is_noop(self):
        from python.rl import sim_rewind as sr

        rows = synth_spin_drive()
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            (td / "recs.jsonl").write_text(json.dumps(rewind_record(rows, 24.0)) + "\n")
            rc = sr.main(["--clip-dir", str(td), "--records-jsonl", str(td / "recs.jsonl"), "--out", str(td / "o.jsonl")])
            self.assertEqual(rc, 0)
            self.assertFalse((td / "o.jsonl").exists())
            rc = sr.main(["--enable", "--clip-dir", str(td), "--records-jsonl", str(td / "recs.jsonl"), "--out", str(td / "o.jsonl")])
            self.assertEqual(rc, 0)
            self.assertTrue((td / "o.jsonl").exists())


class TestInputSchema(unittest.TestCase):
    def test_not_needs_sim_rewind_skipped(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0, needs=False), rows, config=enabled_cfg())
        self.assertEqual(res.status, "skipped")
        self.assertIn("not_needs_sim_rewind", res.reason_codes)
        self.assertIsNone(res.record)

    def test_missing_flag_skipped(self):
        rows = synth_spin_drive()
        rec = rewind_record(rows, 24.0)
        del rec["needs_sim_rewind"]
        res = orchestrate_sim_rewind(rec, rows, config=enabled_cfg())
        self.assertEqual(res.status, "skipped")
        self.assertIn("not_needs_sim_rewind", res.reason_codes)

    def test_truthy_non_bool_flag_skipped(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0, needs="true"), rows, config=enabled_cfg())
        self.assertEqual(res.status, "skipped")

    def test_json_string_record_accepted(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind(json.dumps(rewind_record(rows, 24.0)), rows, config=enabled_cfg())
        self.assertEqual(res.status, "ok", res.reason_codes)

    def test_non_mapping_record_rejected(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind([1, 2], rows, config=enabled_cfg())
        self.assertEqual(res.status, "rejected")
        self.assertIn("invalid_record", res.reason_codes)

    def test_event_from_t_event_without_frame(self):
        rows = synth_spin_drive()
        rec = rewind_record(rows, 24.0)
        del rec["frame_index"]
        a = orchestrate_sim_rewind(rec, rows, config=enabled_cfg())
        b = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg())
        self.assertEqual(a.status, "ok", a.reason_codes)
        self.assertEqual(a.checkpoint["frame_index"], b.checkpoint["frame_index"])

    def test_nonfinite_t_event_rejected(self):
        rows = synth_spin_drive()
        rec = rewind_record(rows, 24.0)
        del rec["frame_index"]
        rec["t_event"] = float("nan")
        res = orchestrate_sim_rewind(rec, rows, config=enabled_cfg())
        self.assertEqual(res.status, "rejected")
        self.assertIn("invalid_event_time", res.reason_codes)

    def test_frame_out_of_range_rejected(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0, frame_index=10_000), rows, config=enabled_cfg())
        self.assertEqual(res.status, "rejected")
        self.assertIn("invalid_event_time", res.reason_codes)


class TestRewindCheckpoint(unittest.TestCase):
    def test_t_rewind_nominal(self):
        rows = synth_spin_drive()
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, enabled_cfg(rewind_lead_s=3.0))
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertAlmostEqual(cp.t_rewind_target, rec["t_event"] - 3.0, places=9)
        self.assertLessEqual(cp.t_rewind, rec["t_event"] - 3.0 + 1e-9)
        self.assertGreater(cp.t_rewind, rec["t_event"] - 3.0 - 0.1 - 1e-9)
        self.assertLess(cp.frame_index, rec["frame_index"])

    def test_context_boundary_exactly_15_ok(self):
        rows = synth_spin_drive()
        cp = compute_rewind_checkpoint(rewind_record(rows, 18.0), rows, enabled_cfg(rewind_lead_s=3.0))
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertAlmostEqual(cp.pre_rewind_context_s, 15.0, places=6)

    def test_context_below_15_rejected(self):
        rows = synth_spin_drive()
        cp = compute_rewind_checkpoint(rewind_record(rows, 17.9), rows, enabled_cfg(rewind_lead_s=3.0))
        self.assertFalse(cp.ok)
        self.assertIn("insufficient_pre_rewind_context", cp.reason_codes)

    def test_min_context_floor_cannot_go_below_15(self):
        with self.assertRaises(ValueError):
            SimRewindConfig(min_context_s=10.0)

    def test_unstable_nominal_walks_earlier(self):
        rows = synth_spin_drive()
        cp = compute_rewind_checkpoint(rewind_record(rows, 25.0), rows, enabled_cfg(rewind_lead_s=0.5))
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertTrue(cp.walked_earlier)
        self.assertLess(cp.t_rewind, rows[250]["ego"]["sim_t"] - 0.5 + 1e-9)
        self.assertLessEqual(abs(cp.yaw_rate_rps), SimRewindConfig().stable_yaw_rate_rps)
        self.assertGreaterEqual(cp.pre_rewind_context_s, 15.0)

    def test_no_stable_checkpoint_with_context_rejected(self):
        rows = synth_spin_drive()
        for r in rows[10:]:
            r["ego"]["yaw_rate"] = 1.8
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg())
        self.assertFalse(cp.ok)
        self.assertIn("no_safe_rewind_checkpoint", cp.reason_codes)

    def test_nan_checkpoint_rejected(self):
        rows = synth_spin_drive()
        for r in rows:
            r["ego"]["pos"] = [float("nan"), 0.0, 0.0]
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg())
        self.assertFalse(cp.ok)
        self.assertTrue(set(cp.reason_codes) & {"no_safe_rewind_checkpoint", "insufficient_pre_rewind_context"})

    def test_nan_only_at_nominal_walks_earlier(self):
        rows = synth_spin_drive(nan_at_s=21.0)
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg(rewind_lead_s=3.0))
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertNotEqual(cp.frame_index, 210)
        self.assertTrue(math.isfinite(cp.pos[0]))

    def test_damage_before_rewind_unstable(self):
        rows = synth_spin_drive(damage_at_s=5.0)
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0, reasons=("collision_damage",)), rows, enabled_cfg())
        self.assertFalse(cp.ok)
        self.assertIn("no_safe_rewind_checkpoint", cp.reason_codes)

    def test_standstill_checkpoint_unstable(self):
        rows = synth_spin_drive(stop_before_s=21.5)
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg())
        self.assertFalse(cp.ok)

    def test_checkpoint_speed_and_pose_from_row(self):
        rows = synth_spin_drive()
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg())
        e = rows[cp.frame_index]["ego"]
        self.assertAlmostEqual(cp.speed_mps, e["speed_mps"])
        self.assertAlmostEqual(cp.pos[0], e["pos"][0])
        self.assertAlmostEqual(cp.yaw_rad, math.atan2(e["dir"][1], e["dir"][0]))

    def test_rejected_checkpoint_propagates_no_record(self):
        rows = synth_spin_drive()
        res = orchestrate_sim_rewind(rewind_record(rows, 17.0), rows, config=enabled_cfg())
        self.assertEqual(res.status, "rejected")
        self.assertIn("insufficient_pre_rewind_context", res.reason_codes)
        self.assertIsNone(res.record)


class TestJobSpecAndBackends(unittest.TestCase):
    def _job(self, rows):
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, enabled_cfg())
        return build_job_spec(rec, cp, rows, enabled_cfg())

    def test_job_spec_fields_and_atomic_roundtrip(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        for k in ("kind", "event_id", "t_event", "t_rewind", "checkpoint", "rollout_end_t", "seed", "reference_path", "teacher"):
            self.assertIn(k, job)
        self.assertGreaterEqual(job["rollout_end_t"], job["t_event"] + PLAN_HORIZON_S - 1e-9)
        json.dumps(job)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "job.json"
            atomic_write_json(p, job)
            self.assertEqual(load_job_spec(p), json.loads(json.dumps(job, sort_keys=True)))
            self.assertEqual([f.name for f in Path(td).iterdir()], ["job.json"])

    def test_stub_deterministic_same_seed(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        a = StubSimRewindBackend().run(job, rows)
        b = StubSimRewindBackend().run(copy.deepcopy(job), rows)
        self.assertEqual(a["t"], b["t"])
        self.assertEqual(a["pos"], b["pos"])

    def test_stub_starts_at_checkpoint_and_runs_past_event_plus_horizon(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        tr = StubSimRewindBackend().run(job, rows)
        self.assertAlmostEqual(tr["t"][0], job["t_rewind"], places=9)
        self.assertAlmostEqual(tr["pos"][0][0], job["checkpoint"]["pos"][0], places=6)
        self.assertAlmostEqual(tr["pos"][0][1], job["checkpoint"]["pos"][1], places=6)
        self.assertAlmostEqual(tr["speed"][0], job["checkpoint"]["speed_mps"], places=6)
        self.assertGreaterEqual(tr["t"][-1], job["t_event"] + PLAN_HORIZON_S - 1e-6)

    def test_transport_default_off_and_no_beamngpy_import(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        calls = []
        tp = BeamNGPyRewindTransport(client=lambda payload: calls.append(payload))
        self.assertFalse(tp.enabled)
        out = tp.execute(job)
        self.assertEqual(out["status"], "disabled")
        self.assertEqual(calls, [])
        self.assertNotIn("beamngpy", sys.modules)
        src = (ROOT / "python" / "rl" / "sim_rewind.py").read_text()
        for line in src.splitlines():
            s = line.strip()
            if s.startswith("import beamngpy") or s.startswith("from beamngpy"):
                self.assertTrue(line.startswith((" ", "\t")), "beamngpy imported at module level")

    def test_transport_builds_payload_and_calls_injected_client(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        calls = []

        def client(payload):
            calls.append(payload)
            return {"ok": True}

        tp = BeamNGPyRewindTransport(enabled=True, client=client)
        payload = tp.build_payload(job)
        ops = [c["op"] for c in payload["commands"]]
        self.assertIn("rewind_to_checkpoint", ops)
        self.assertIn("teacher_rollout", ops)
        self.assertLess(ops.index("rewind_to_checkpoint"), ops.index("teacher_rollout"))
        rw = payload["commands"][ops.index("rewind_to_checkpoint")]
        self.assertEqual(rw["pos"][:2], job["checkpoint"]["pos"][:2])
        json.dumps(payload)
        out = tp.execute(job)
        self.assertEqual(len(calls), 1)
        self.assertEqual(out["status"], "submitted")

    def test_transport_rejects_bad_job(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        job["checkpoint"]["pos"] = [float("nan"), 0.0]
        tp = BeamNGPyRewindTransport(enabled=True, client=lambda p: None)
        with self.assertRaises(ValueError):
            tp.build_payload(job)

    def test_transport_without_client_only_builds(self):
        rows = synth_spin_drive()
        job = self._job(rows)
        out = BeamNGPyRewindTransport(enabled=True).execute(job)
        self.assertEqual(out["status"], "payload_ready")


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.rows = synth_spin_drive()
        self.cfg = enabled_cfg()
        rec = rewind_record(self.rows, 24.0)
        self.cp = compute_rewind_checkpoint(rec, self.rows, self.cfg)
        self.job = build_job_spec(rec, self.cp, self.rows, self.cfg)
        self.trace = StubSimRewindBackend().run(self.job, self.rows)

    def _validate(self, trace, rows=None):
        return validate_teacher_rollout(trace, self.job, rows if rows is not None else self.rows, self.cfg)

    def test_clean_teacher_passes(self):
        v = self._validate(self.trace)
        self.assertTrue(v.ok, v.violations)

    def test_recorded_spin_trace_fails_spin(self):
        arr = parse_state_rows(self.rows)
        k = self.cp.frame_index
        tr = {
            "t": [float(x) for x in arr["sim_t"][k:]],
            "pos": [[float(a), float(b)] for a, b in arr["pos"][k:]],
            "yaw": [float(x) for x in arr["yaw"][k:]],
            "speed": [float(x) for x in arr["speed"][k:]],
            "yaw_rate": [float(x) for x in arr["yaw_rate"][k:]],
        }
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("spin_out_not_cleared", v.violations)

    def test_collision_not_cleared(self):
        p = self.trace["pos"][len(self.trace["pos"]) // 3]
        rows = synth_spin_drive(obstacles=[(p[0], p[1] + 0.5)])
        v = self._validate(self.trace, rows)
        self.assertFalse(v.ok)
        self.assertIn("collision_not_cleared", v.violations)

    def test_far_obstacle_ok(self):
        rows = synth_spin_drive(obstacles=[(500.0, 500.0)])
        v = self._validate(self.trace, rows)
        self.assertTrue(v.ok, v.violations)
        self.assertGreater(v.metrics["min_clearance_m"], self.cfg.min_safe_clearance_m)

    def test_offroad_not_cleared(self):
        tr = copy.deepcopy(self.trace)
        tr["pos"] = [[x + 0.0, y + 4.0] for x, y in tr["pos"]]
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("off_road_not_cleared", v.violations)

    def test_comfort_alat_violation(self):
        tr = copy.deepcopy(self.trace)
        tr["speed"] = [s * 3.0 for s in tr["speed"]]
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertTrue({"comfort_a_lat_exceeded", "speed_out_of_bounds"} & set(v.violations))

    def test_comfort_alon_violation(self):
        tr = copy.deepcopy(self.trace)
        for i in range(1, len(tr["speed"])):
            tr["speed"][i] = 0.0 if i % 2 else tr["speed"][i]
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("comfort_a_lon_exceeded", v.violations)

    def test_non_monotonic_time_rejected(self):
        tr = copy.deepcopy(self.trace)
        tr["t"][5], tr["t"][6] = tr["t"][6], tr["t"][5]
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("non_monotonic_time", v.violations)

    def test_nan_in_trace_rejected(self):
        tr = copy.deepcopy(self.trace)
        tr["yaw"][7] = float("nan")
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("non_finite_trace", v.violations)

    def test_inf_in_trace_rejected(self):
        tr = copy.deepcopy(self.trace)
        tr["pos"][7][1] = float("inf")
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("non_finite_trace", v.violations)

    def test_truncated_rollout_rejected(self):
        tr = copy.deepcopy(self.trace)
        keep = next(i for i, t in enumerate(tr["t"]) if t > self.job["t_rewind"] + 2.0)
        for k in ("t", "pos", "yaw", "speed"):
            tr[k] = tr[k][:keep]
        if "yaw_rate" in tr:
            tr["yaw_rate"] = tr["yaw_rate"][:keep]
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertIn("rollout_too_short", v.violations)

    def test_yaw_divergence_reversal_rejected(self):
        tr = copy.deepcopy(self.trace)
        n = len(tr["yaw"])
        for i in range(n // 2, n):
            tr["yaw"][i] = float(wrap_yaw(tr["yaw"][i] + math.pi))
        v = self._validate(tr)
        self.assertFalse(v.ok)
        self.assertTrue({"spin_out_not_cleared", "yaw_divergence"} & set(v.violations))

    def test_failed_validation_emits_no_record(self):
        class BadBackend:
            name = "bad"

            def run(self, job, rows):
                tr = StubSimRewindBackend().run(job, rows)
                tr["pos"] = [[x, y + 5.0] for x, y in tr["pos"]]
                return tr

        res = orchestrate_sim_rewind(rewind_record(self.rows, 24.0), self.rows, config=self.cfg, backend=BadBackend())
        self.assertEqual(res.status, "rejected")
        self.assertIn("off_road_not_cleared", res.reason_codes)
        self.assertIsNone(res.record)


class TestHindsightRecords(unittest.TestCase):
    def _ok(self, turn="left"):
        rows = synth_spin_drive(turn=turn)
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg())
        self.assertEqual(res.status, "ok", res.reason_codes)
        return rows, res

    def test_shapes_and_finite(self):
        _, res = self._ok()
        rec = res.record
        for side in ("chosen", "rejected"):
            tr = np.asarray(rec[side]["plan_traj"])
            self.assertEqual(tr.shape, (PLAN_STEPS, PLAN_FEAT))
            self.assertEqual(len(rec[side]["plan_mask"]), PLAN_STEPS)
            self.assertTrue(np.all(np.isfinite(tr)))
            self.assertEqual(np.asarray(rec[side]["plan_action"]).shape, (2,))
            self.assertEqual(np.asarray(rec[side]["plan_action_valid"]).shape, (2,))
            self.assertTrue(math.isfinite(rec[side]["plan_curvature"]))
        self.assertTrue(np.all(np.asarray(rec["chosen"]["plan_mask"]) >= 0.5))
        json.dumps(rec, allow_nan=False)

    def test_anchor_at_rewind_origin(self):
        _, res = self._ok()
        rec = res.record
        self.assertEqual(rec["anchor"], "t_rewind")
        self.assertAlmostEqual(rec["anchor_t"], res.checkpoint["t_rewind"], places=9)
        for side in ("chosen", "rejected"):
            p0 = rec[side]["plan_traj"][0]
            self.assertAlmostEqual(p0[0], 0.0, places=5)
            self.assertAlmostEqual(p0[1], 0.0, places=5)
            self.assertAlmostEqual(p0[2], 0.0, places=5)
        self.assertAlmostEqual(rec["chosen"]["plan_traj"][0][3], rec["rejected"]["plan_traj"][0][3], places=4)

    def test_rejected_matches_381_recorded_labels_at_rewind(self):
        rows, res = self._ok()
        arr = parse_state_rows(rows)
        plan, mask = extract_plan_labels_from_arrays(
            sim_t=arr["sim_t"], pos=arr["pos"], yaw=arr["yaw"], speed=arr["speed"], t_idxs=PLAN_T_IDXS
        )
        k = res.checkpoint["frame_index"]
        got = np.asarray(res.record["rejected"]["plan_traj"], dtype=np.float32)
        np.testing.assert_array_equal(got, plan[k])
        np.testing.assert_array_equal(np.asarray(res.record["rejected"]["plan_mask"], dtype=np.float32), mask[k])
        act = extract_lookahead_action(plan[k], mask[k])
        self.assertAlmostEqual(res.record["rejected"]["plan_action"][0], act["a_lat"], places=5)
        self.assertAlmostEqual(res.record["rejected"]["plan_action"][1], act["a_lon"], places=5)
        self.assertAlmostEqual(res.record["rejected"]["plan_curvature"], act["curvature"], places=5)

    def test_chosen_lookahead_consistent_with_381(self):
        _, res = self._ok()
        ch = res.record["chosen"]
        act = extract_lookahead_action(np.asarray(ch["plan_traj"]), np.asarray(ch["plan_mask"]))
        self.assertAlmostEqual(ch["plan_action"][0], act["a_lat"], places=5)
        self.assertAlmostEqual(ch["plan_curvature"], act["curvature"], places=5)

    def test_left_turn_sign_convention(self):
        _, res = self._ok("left")
        ch = np.asarray(res.record["chosen"]["plan_traj"])
        # ~4 s into the horizon: past turn-in, before the 6 m circle wraps yaw beyond pi
        k = int(np.argmin(np.abs(np.asarray(PLAN_T_IDXS) - 4.0)))
        self.assertLess(ch[k, 0], 0.0)  # left turn -> x (right) negative
        self.assertGreater(ch[k, 2], 0.0)  # CCW positive

    def test_right_turn_sign_convention(self):
        _, res = self._ok("right")
        ch = np.asarray(res.record["chosen"]["plan_traj"])
        rj = np.asarray(res.record["rejected"]["plan_traj"])
        k = int(np.argmin(np.abs(np.asarray(PLAN_T_IDXS) - 4.0)))
        self.assertGreater(ch[k, 0], 0.0)  # right turn -> x (right) positive
        self.assertLess(ch[k, 2], 0.0)  # CW negative
        self.assertGreater(rj[k, 0], 0.0)
        self.assertLess(rj[k, 2], 0.0)

    def test_chosen_improves_over_rejected_spin(self):
        _, res = self._ok()
        m = res.record["metrics"]
        self.assertGreater(m["recorded_max_abs_yaw_rate_rps"], m["teacher_max_abs_yaw_rate_rps"])
        self.assertEqual(res.record["relabel_source"], "sim_rewind_teacher")
        self.assertFalse(res.record["needs_sim_rewind"])

    def test_jsonl_atomic_roundtrip_and_no_tmp_left(self):
        rows, res = self._ok()
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sub" / "out.jsonl"
            atomic_write_jsonl(p, [res.record])
            back = [json.loads(l) for l in p.read_text().splitlines()]
            self.assertEqual(back, [json.loads(json.dumps(res.record, sort_keys=True))])
            self.assertEqual([f.name for f in p.parent.iterdir()], ["out.jsonl"])

    def test_atomic_write_failure_keeps_previous_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.jsonl"
            p.write_text("previous\n")
            with self.assertRaises(ValueError):
                atomic_write_jsonl(p, [{"bad": float("nan")}])
            self.assertEqual(p.read_text(), "previous\n")
            self.assertEqual([f.name for f in Path(td).iterdir()], ["out.jsonl"])

    def test_orchestrate_clip_exports_only_ok(self):
        rows = synth_spin_drive()
        recs = [rewind_record(rows, 24.0), rewind_record(rows, 16.0), rewind_record(rows, 24.0, needs=False)]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "out.jsonl"
            res = orchestrate_clip(rows, recs, config=enabled_cfg(), out_path=p)
            self.assertEqual([r.status for r in res], ["ok", "rejected", "skipped"])
            self.assertEqual(len(p.read_text().splitlines()), 1)


class TestRealClip003(unittest.TestCase):
    def test_real_clip003_spin_recovery(self):
        clip = Path(os.environ.get("GVD_RL_REAL_CLIP", str(REAL_CLIP)))
        if not (clip / "state.jsonl").exists():
            try:
                import gvd_test_env  # type: ignore

                gvd_test_env.skip_check("real_clip003", f"clip not on this host: {clip}")
            except ImportError:
                pass
            self.skipTest("real clip_003 not present")
        run_real_clip(clip)


def run_real_clip(clip: Path, verbose: bool = False) -> dict:
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
    rec = {
        "event_id": "clip003_spin",
        "clip_id": clip.name,
        "severity": "bad",
        "reason": "spin_out",
        "frame_index": 182,
        "needs_sim_rewind": True,
        "sim_rewind_reasons": ["spin_out"],
    }
    res = orchestrate_sim_rewind(rec, rows, config=enabled_cfg())
    assert res.status == "ok", (res.status, res.reason_codes)
    assert res.checkpoint["pre_rewind_context_s"] >= 15.0
    r = res.record
    assert np.asarray(r["chosen"]["plan_traj"]).shape == (PLAN_STEPS, PLAN_FEAT)
    assert np.asarray(r["rejected"]["plan_traj"]).shape == (PLAN_STEPS, PLAN_FEAT)
    assert res.validation["metrics"]["min_speed_mps"] > 0.5, res.validation["metrics"]
    assert r["metrics"]["teacher_max_abs_yaw_rate_rps"] < r["metrics"]["recorded_max_abs_yaw_rate_rps"]
    if verbose:
        print(json.dumps(res.summary(), indent=1, sort_keys=True))
    return res.summary()


class TestExtraGates(unittest.TestCase):
    """Hardening for sideslip stability, yaw divergence, time-aware obstacles, NaN/Inf."""

    def test_sideslip_at_nominal_walks_earlier(self):
        rows = synth_spin_drive()
        # body heading rotated 0.5 rad vs velocity at the nominal rewind frame (t=21.0) only
        e = rows[210]["ego"]
        vx, vy = e["vel"][0], e["vel"][1]
        h = math.atan2(vy, vx) + 0.5
        e["dir"] = [math.cos(h), math.sin(h), 0.0]
        e["yaw_rate"] = 0.0
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg(rewind_lead_s=3.0))
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertNotEqual(cp.frame_index, 210)
        self.assertTrue(cp.walked_earlier)
        self.assertIn("sideslip_unstable", cp.unstable_reasons)

    def _setup(self):
        rows = synth_spin_drive()
        cfg = enabled_cfg()
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, cfg)
        job = build_job_spec(rec, cp, rows, cfg)
        return rows, cfg, job, StubSimRewindBackend().run(job, rows)

    def test_yaw_divergence_without_spin_rejected(self):
        rows, cfg, job, tr = self._setup()
        tr = copy.deepcopy(tr)
        # constant heading offset (crabbing): yaw rate unchanged, heading deviates from travel
        tr["yaw"] = [float(wrap_yaw(y + 1.0)) for y in tr["yaw"]]
        if "yaw_rate" in tr:
            tr.pop("yaw_rate")
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        # constant offset includes yaw[0] -> also trips the R2 start-heading gate
        self.assertEqual(v.violations, ["rollout_start_yaw_mismatch", "yaw_divergence"])

    def test_nan_checkpoint_speed_rejected(self):
        rows = synth_spin_drive()
        for r in rows:
            r["ego"]["speed_mps"] = float("nan")
            r["ego"]["vel"] = [float("nan"), 0.0, 0.0]
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg())
        self.assertFalse(cp.ok)

    def test_inf_speed_in_trace_rejected(self):
        rows, cfg, job, tr = self._setup()
        tr = copy.deepcopy(tr)
        tr["speed"][9] = float("inf")
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("non_finite_trace", v.violations)

    def test_rollout_not_from_checkpoint_rejected(self):
        rows, cfg, job, tr = self._setup()
        tr = copy.deepcopy(tr)
        tr["t"] = [t + 0.3 for t in tr["t"]]
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("rollout_not_from_checkpoint", v.violations)

    def test_speed_above_bound_rejected(self):
        rows, cfg, job, tr = self._setup()
        tr = copy.deepcopy(tr)
        tr["speed"] = [cfg.max_speed_mps + 5.0] * len(tr["speed"])
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("speed_out_of_bounds", v.violations)

    def test_negative_speed_rejected(self):
        rows, cfg, job, tr = self._setup()
        tr = copy.deepcopy(tr)
        tr["speed"][12] = -1.0
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("speed_out_of_bounds", v.violations)

    def test_trace_gap_rejected(self):
        rows, cfg, job, tr = self._setup()
        tr = copy.deepcopy(tr)
        drop = set(range(20, 40))
        for k in ("t", "pos", "yaw", "speed", "yaw_rate"):
            if k in tr:
                tr[k] = [x for i, x in enumerate(tr[k]) if i not in drop]
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("trace_gap_too_large", v.violations)

    def test_past_obstacle_on_revisited_path_does_not_stop_teacher(self):
        # obstacle observed long before the rewind, sitting on the path the teacher drives later
        rows = synth_spin_drive()
        cfg = enabled_cfg()
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, cfg)
        job = build_job_spec(rec, cp, rows, cfg)
        base = StubSimRewindBackend().run(job, rows)
        p = base["pos"][len(base["pos"]) // 2]
        job2 = copy.deepcopy(job)
        job2["obstacles"] = [{"t": job["t_rewind"] - 15.0, "x": p[0], "y": p[1], "radius_m": 2.5}]
        tr = StubSimRewindBackend().run(job2, rows)
        self.assertGreater(min(tr["speed"]), 0.5)
        self.assertEqual(tr["pos"], base["pos"])

    def test_present_obstacle_ahead_stops_teacher_short(self):
        rows = synth_spin_drive()
        cfg = enabled_cfg()
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, cfg)
        job = build_job_spec(rec, cp, rows, cfg)
        base = StubSimRewindBackend().run(job, rows)
        k = len(base["pos"]) // 2
        p = base["pos"][k]
        job2 = copy.deepcopy(job)
        job2["obstacles"] = [{"t": base["t"][k], "x": p[0], "y": p[1], "radius_m": 2.5}]
        tr = StubSimRewindBackend().run(job2, rows)
        v = validate_teacher_rollout(tr, job2, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("collision_not_cleared", v.violations)


class TestChosenMaskGuard(unittest.TestCase):
    """Defense-in-depth: an incomplete chosen #381 mask must never be exported, even if a
    backend/label edge case produced one (fault injected at the #381 label extractor)."""

    def test_incomplete_chosen_mask_rejected_no_record(self):
        from python.rl import sim_rewind as sr

        rows = synth_spin_drive()
        real = sr.extract_plan_labels_from_arrays

        def holed(**kw):
            plan, mask = real(**kw)
            mask = mask.copy()
            mask[0, -1] = 0.0  # last horizon step missing on the anchor row
            return plan, mask

        with mock.patch.object(sr, "extract_plan_labels_from_arrays", side_effect=holed):
            res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg())
        self.assertEqual(res.status, "rejected", res.reason_codes)
        self.assertIn("chosen_plan_incomplete", res.reason_codes)
        self.assertIsNone(res.record)
        # unpatched path still succeeds
        self.assertEqual(orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg()).status, "ok")


def _finite_tree(obj) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_finite_tree(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_finite_tree(v) for v in obj)
    return True


class TestR2ReviewFixes(unittest.TestCase):
    """Regression tests for Skeptic R1 fix list on PR #397 (items 1-6)."""

    # ---- item 1: missing / NaN yaw_rate must not crash _stability_reasons
    def test_item1_missing_yaw_rate_no_crash(self):
        from python.rl.sim_rewind import _stability_reasons, _valid_mask

        rows = synth_spin_drive()
        for r in rows:
            r["ego"].pop("yaw_rate", None)
        a = parse_state_rows(rows)
        valid = _valid_mask(a)
        cfg = enabled_cfg()
        for j in (1, 210, len(a["yaw"]) - 2):
            reasons = _stability_reasons(a, valid, j, cfg, 0.0)
            self.assertNotIn("non_finite_yaw_rate", reasons, (j, reasons))
        # last sample has no forward neighbour: cannot derive -> flagged, but must not crash
        self.assertIn("non_finite_yaw_rate", _stability_reasons(a, valid, len(a["yaw"]) - 1, cfg, 0.0))
        self.assertIsInstance(_stability_reasons(a, valid, 0, cfg, 0.0), list)
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, cfg)
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertEqual(cp.frame_index, 210)
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=cfg)
        self.assertEqual(res.status, "ok", res.reason_codes)

    def test_item1_nan_yaw_rate_derived_from_neighbours(self):
        from python.rl.sim_rewind import _stability_reasons, _valid_mask

        rows = synth_spin_drive()
        rows[210]["ego"]["yaw_rate"] = float("nan")
        a = parse_state_rows(rows)
        self.assertEqual(_stability_reasons(a, _valid_mask(a), 210, enabled_cfg(), 0.0), [])
        cp = compute_rewind_checkpoint(rewind_record(rows, 24.0), rows, enabled_cfg())
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertEqual(cp.frame_index, 210)

    def test_item1_nan_yaw_rate_at_last_sample_no_crash(self):
        from python.rl.sim_rewind import _stability_reasons, _valid_mask

        rows = synth_spin_drive()
        last = len(rows) - 1
        rows[last]["ego"]["yaw_rate"] = float("nan")
        a = parse_state_rows(rows)
        reasons = _stability_reasons(a, _valid_mask(a), last, enabled_cfg(), 0.0)
        self.assertIn("non_finite_yaw_rate", reasons)

    def test_item1_missing_yaw_rate_spinning_sample_detected(self):
        # heading-derived yaw rate must still catch a real spin when yaw_rate is absent
        from python.rl.sim_rewind import _stability_reasons, _valid_mask

        rows = synth_spin_drive()
        for r in rows:
            r["ego"].pop("yaw_rate", None)
        a = parse_state_rows(rows)
        j = 240  # t = 24.0 s, inside the spin
        reasons = _stability_reasons(a, _valid_mask(a), j, enabled_cfg(), 0.0)
        self.assertIn("yaw_rate_unstable", reasons)

    def test_item1_inf_neighbour_time_not_derived(self):
        # inf neighbour time would give dt=inf -> derived yaw rate 0 (falsely stable)
        from python.rl.sim_rewind import _stability_reasons, _valid_mask

        rows = synth_spin_drive()
        rows[210]["ego"]["yaw_rate"] = float("nan")
        for nb in (209, 211):
            a = parse_state_rows(rows)
            a["sim_t"] = a["sim_t"].copy()
            a["sim_t"][nb] = float("inf")
            reasons = _stability_reasons(a, _valid_mask(a), 210, enabled_cfg(), 0.0)
            self.assertIn("non_finite_yaw_rate", reasons, nb)

    def test_item1_nonfinite_neighbour_time_not_derived(self):
        from python.rl.sim_rewind import _stability_reasons, _valid_mask

        rows = synth_spin_drive()
        rows[210]["ego"]["yaw_rate"] = float("nan")
        a = parse_state_rows(rows)
        a["sim_t"] = a["sim_t"].copy()
        a["sim_t"][211] = float("nan")
        reasons = _stability_reasons(a, _valid_mask(a), 210, enabled_cfg(), 0.0)
        self.assertIn("non_finite_yaw_rate", reasons)

    # ---- item 2: bridged isolated NaN samples never leak into job / metrics / JSONL
    def _check_nan_e2e(self, nan_at):
        rows = synth_spin_drive(nan_at_s=nan_at)
        res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg())
        self.assertEqual(res.status, "ok", res.reason_codes)
        ref = res.job_spec["reference_path"]
        self.assertTrue(all(math.isfinite(x) for x in ref["t"] + ref["x"] + ref["y"]))
        nan_idx = int(round(nan_at / 0.1))
        self.assertEqual(len(ref["x"]), len(rows) - 1)
        k = res.checkpoint["frame_index"]
        a = parse_state_rows(rows)
        expect_rpi = sum(1 for i in range(k) if all(math.isfinite(v) for v in (a["pos"][i, 0], a["pos"][i, 1])))
        self.assertEqual(ref["rewind_path_index"], expect_rpi)
        rp = ref["rewind_path_index"]
        self.assertAlmostEqual(ref["x"][rp], res.checkpoint["pos"][0], places=9)
        self.assertAlmostEqual(ref["t"][rp], res.checkpoint["t_rewind"], places=9)
        m = res.record["metrics"]
        for key in ("recorded_max_abs_yaw_rate_rps", "recorded_max_abs_lat_err_m", "recorded_max_abs_a_lat_mps2",
                    "recorded_max_abs_a_lon_mps2", "recorded_max_heading_dev_rad"):
            self.assertIsNotNone(m[key], key)
            self.assertTrue(math.isfinite(m[key]), key)
        self.assertTrue(_finite_tree(res.record))
        self.assertTrue(_finite_tree(res.job_spec))
        json.dumps(res.record, allow_nan=False)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "o.jsonl"
            atomic_write_jsonl(out, [res.record])
            back = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
            self.assertEqual(len(back), 1)
        # recorded metrics must match the clean drive (bridged sample does not truncate the window)
        clean = orchestrate_sim_rewind(rewind_record(synth_spin_drive(), 24.0), synth_spin_drive(), config=enabled_cfg())
        self.assertEqual(clean.status, "ok")
        self.assertAlmostEqual(m["recorded_max_abs_yaw_rate_rps"], clean.record["metrics"]["recorded_max_abs_yaw_rate_rps"], places=6)

    def test_item2_nan_at_21_0_end_to_end(self):
        self._check_nan_e2e(21.0)

    def test_item2_nan_at_21_1_end_to_end(self):
        self._check_nan_e2e(21.1)

    def test_item2_nan_after_rewind_bridged_in_recorded_trace(self):
        # NaN right after the rewind sample used to truncate rec_trace to 1 sample
        rows0 = synth_spin_drive()
        cp = compute_rewind_checkpoint(rewind_record(rows0, 24.0), rows0, enabled_cfg())
        nan_t = (cp.frame_index + 1) * 0.1
        self._check_nan_e2e(round(nan_t, 6))

    def test_item2_metrics_none_when_unavailable_json_safe(self):
        from python.rl.sim_rewind import _finite

        self.assertIsNone(_finite(float("nan")))
        self.assertIsNone(_finite(float("inf")))

    def test_item2_nan_before_rewind_updates_rewind_path_index(self):
        rows = synth_spin_drive(nan_at_s=10.0)
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, enabled_cfg())
        self.assertTrue(cp.ok, cp.reason_codes)
        self.assertGreater(cp.frame_index, 100)
        job = build_job_spec(rec, cp, rows, enabled_cfg())
        ref = job["reference_path"]
        self.assertEqual(len(ref["x"]), len(rows) - 1)
        self.assertEqual(ref["rewind_path_index"], cp.frame_index - 1)
        rp = ref["rewind_path_index"]
        self.assertAlmostEqual(ref["t"][rp], cp.t_rewind, places=9)
        self.assertAlmostEqual(ref["x"][rp], cp.pos[0], places=9)
        res = orchestrate_sim_rewind(rec, rows, config=enabled_cfg())
        self.assertEqual(res.status, "ok", res.reason_codes)

    def test_item2_nan_after_event_bridged_in_reference_path(self):
        rows = synth_spin_drive(nan_at_s=25.0)  # isolated NaN after the event (24.0 s)
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, enabled_cfg())
        job = build_job_spec(rec, cp, rows, enabled_cfg())
        ref = job["reference_path"]
        self.assertEqual(len(ref["x"]), len(rows) - 1)
        self.assertAlmostEqual(ref["t"][-1], rows[-1]["ego"]["sim_t"], places=9)
        self.assertTrue(all(math.isfinite(x) for x in ref["t"] + ref["x"] + ref["y"]))

    def test_item2_unavailable_recorded_metrics_emit_none(self):
        from python.rl import sim_rewind as sr

        rows = synth_spin_drive()
        orig_pm = sr.path_metrics

        def recorded_unavailable(trace, *a, **k):
            # teacher validation keeps real metrics; recorded-drive metrics unavailable
            return orig_pm(trace, *a, **k) if isinstance(trace, dict) and "backend" in trace else {}

        with mock.patch.object(sr, "path_metrics", recorded_unavailable):
            res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg())
        self.assertEqual(res.status, "ok", res.reason_codes)
        for key, val in res.record["metrics"].items():
            if key.startswith("recorded_"):
                self.assertIsNone(val, key)
        json.dumps(res.record, allow_nan=False)
        with tempfile.TemporaryDirectory() as d:
            atomic_write_jsonl(Path(d) / "o.jsonl", [res.record])

    # ---- item 3: cfg.max_gap_s honoured
    def test_item3_custom_max_gap_s_changes_gap_behavior(self):
        rows = synth_spin_drive(dt=0.2)
        rec = rewind_record(synth_spin_drive(), 24.0)
        rec["frame_index"] = 120  # t = 24.0 s at dt=0.2
        rec["t_event"] = rows[120]["ego"]["sim_t"]
        self.assertTrue(compute_rewind_checkpoint(rec, rows, enabled_cfg()).ok)
        cp = compute_rewind_checkpoint(rec, rows, enabled_cfg(max_gap_s=0.15))
        self.assertFalse(cp.ok, cp.to_dict())
        self.assertIn("insufficient_pre_rewind_context", cp.reason_codes)
        res = orchestrate_sim_rewind(rec, rows, config=enabled_cfg(max_gap_s=0.15))
        self.assertEqual(res.status, "rejected")

    def test_item3_larger_max_gap_s_bridges_long_gap(self):
        rows = synth_spin_drive()
        # drop 1.2 s of samples (gap 1.3 s > default 1.0 s) early in the context
        rows = rows[:50] + rows[63:]
        rec = rewind_record(synth_spin_drive(), 24.0)
        rec.pop("frame_index")
        cp_def = compute_rewind_checkpoint(rec, rows, enabled_cfg())
        cp_big = compute_rewind_checkpoint(rec, rows, enabled_cfg(max_gap_s=1.5))
        self.assertFalse(cp_def.ok, cp_def.to_dict())
        self.assertTrue(cp_big.ok, cp_big.reason_codes)

    def test_item3_max_gap_s_bounds_reference_path(self):
        base = synth_spin_drive()
        rows = base[:300] + base[313:]  # 1.3 s hole after the event (> default 1.0 s)
        rec = rewind_record(base, 24.0)
        rec.pop("frame_index")
        cp = compute_rewind_checkpoint(rec, rows, enabled_cfg())
        self.assertTrue(cp.ok, cp.reason_codes)
        ref_def = build_job_spec(rec, cp, rows, enabled_cfg())["reference_path"]
        ref_big = build_job_spec(rec, cp, rows, enabled_cfg(max_gap_s=1.5))["reference_path"]
        self.assertAlmostEqual(ref_def["t"][-1], base[299]["ego"]["sim_t"], places=9)
        self.assertAlmostEqual(ref_big["t"][-1], base[-1]["ego"]["sim_t"], places=9)
        self.assertEqual(len(ref_big["x"]), len(rows))

    def test_item3_max_gap_s_reaches_plan_labels(self):
        from python.rl import sim_rewind as sr

        seen = {}
        orig = sr.extract_plan_labels_from_arrays

        def spy(**kw):
            seen.setdefault("gaps", []).append(kw.get("max_gap_s"))
            return orig(**kw)

        rows = synth_spin_drive()
        with mock.patch.object(sr, "extract_plan_labels_from_arrays", spy):
            res = orchestrate_sim_rewind(rewind_record(rows, 24.0), rows, config=enabled_cfg(max_gap_s=0.7))
        self.assertEqual(res.status, "ok", res.reason_codes)
        self.assertTrue(seen.get("gaps"))
        self.assertTrue(all(g == 0.7 for g in seen["gaps"]), seen)

    # ---- item 4: rollout must start at checkpoint pose and heading
    def _job(self):
        rows = synth_spin_drive()
        cfg = enabled_cfg()
        rec = rewind_record(rows, 24.0)
        cp = compute_rewind_checkpoint(rec, rows, cfg)
        job = build_job_spec(rec, cp, rows, cfg)
        return rows, cfg, job, StubSimRewindBackend().run(job, rows)

    def test_item4_clean_start_passes(self):
        rows, cfg, job, tr = self._job()
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertTrue(v.ok, v.violations)

    def test_item4_drifted_start_pos_rejected(self):
        rows, cfg, job, tr = self._job()
        tr = copy.deepcopy(tr)
        tr["pos"] = [[p[0] + 1.5, p[1]] for p in tr["pos"]]
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("rollout_start_pose_mismatch", v.violations)
        tr2 = copy.deepcopy(tr)
        tr2["pos"][0] = [job["checkpoint"]["pos"][0], job["checkpoint"]["pos"][1] + 0.2]
        v2 = validate_teacher_rollout(tr2, job, rows, cfg)
        self.assertIn("rollout_start_pose_mismatch", v2.violations)

    def test_item4_drifted_start_yaw_rejected(self):
        rows, cfg, job, tr = self._job()
        tr = copy.deepcopy(tr)
        tr["yaw"] = [float(wrap_yaw(y + 0.3)) for y in tr["yaw"]]
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertFalse(v.ok)
        self.assertIn("rollout_start_yaw_mismatch", v.violations)
        tr2 = copy.deepcopy(tr)
        tr2["yaw"][0] = float(wrap_yaw(job["checkpoint"]["yaw_rad"] + 0.05))
        self.assertIn("rollout_start_yaw_mismatch", validate_teacher_rollout(tr2, job, rows, cfg).violations)

    def test_item4_yaw_wraparound_equivalent_heading_ok(self):
        rows, cfg, job, tr = self._job()
        tr = copy.deepcopy(tr)
        tr["yaw"][0] = float(job["checkpoint"]["yaw_rad"] + 2.0 * math.pi)
        v = validate_teacher_rollout(tr, job, rows, cfg)
        self.assertNotIn("rollout_start_yaw_mismatch", v.violations)

    def test_item4_missing_checkpoint_rejected(self):
        rows, cfg, job, tr = self._job()
        job2 = copy.deepcopy(job)
        job2["checkpoint"] = dict(job2["checkpoint"])
        job2["checkpoint"].pop("yaw_rad")
        self.assertIn("rollout_start_yaw_mismatch", validate_teacher_rollout(tr, job2, rows, cfg).violations)

    # ---- item 5: no RuntimeWarning on non-finite traces
    def test_item5_inf_nan_trace_no_runtime_warning(self):
        import warnings

        rows, cfg, job, tr = self._job()
        for key, idx, val in (("speed", 9, float("inf")), ("speed", 9, float("nan")), ("speed", 0, float("inf")),
                              ("yaw", 5, float("inf")), ("yaw", 5, float("nan")), ("pos", 3, float("inf"))):
            t2 = copy.deepcopy(tr)
            if key == "pos":
                t2["pos"][idx] = [val, t2["pos"][idx][1]]
            else:
                t2[key][idx] = val
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                v = validate_teacher_rollout(t2, job, rows, cfg)
            self.assertEqual([str(x.message) for x in w if issubclass(x.category, RuntimeWarning)], [], (key, idx, val))
            self.assertFalse(v.ok)
            self.assertIn("non_finite_trace", v.violations)

    # ---- item 6: stub still deterministic / unchanged after dead-ternary removal
    def test_item6_stub_accel_command_unchanged(self):
        rows, cfg, job, tr = self._job()
        tr2 = StubSimRewindBackend().run(job, rows)
        self.assertEqual(tr["speed"], tr2["speed"])
        self.assertTrue(validate_teacher_rollout(tr, job, rows, cfg).ok)


def main() -> int:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--real-clip", type=Path, default=None)
    args, _ = parser.parse_known_args()
    if args.real_clip is not None:
        run_real_clip(args.real_clip, verbose=True)
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
