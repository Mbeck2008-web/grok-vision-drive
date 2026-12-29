#!/usr/bin/env python3
"""Tests for the standalone GVD Trainer UI app (python/ui/trainer_app.py).

Standalone (no pytest import needed), poison-pytest safe, cp1252 safe.
Run: python scripts/test_trainer_ui_app.py
"""
from __future__ import annotations

import ast
import http.client
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.ui import trainer_app as ta  # noqa: E402

APP_SRC = (ROOT / "python" / "ui" / "trainer_app.py").read_text(encoding="utf-8")
CLI_SRC_PATH = ROOT / "scripts" / "gvd_trainer_ui.py"


class FakeProc:
    _next = 4000

    def __init__(self) -> None:
        FakeProc._next += 1
        self.pid = FakeProc._next
        self.rc = None

    def poll(self):
        return self.rc


class Recorder:
    def __init__(self) -> None:
        self.calls = []
        self.kwargs = []

    def __call__(self, argv, **kw):
        self.calls.append(list(argv))
        self.kwargs.append(dict(kw))
        return FakeProc()


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="gvd_trainer_ui_"))
        self.ws = self.tmp / "ws"
        self.runs = self.tmp / "runs"
        self.ws.mkdir()
        self.runs.mkdir()
        (self.ws / "ds").mkdir()
        self.launcher = Recorder()
        self.live = False
        self.app = ta.TrainerApp(
            workspace_root=self.ws,
            runs_root=self.runs,
            launcher=self.launcher,
            beamng_detector=lambda: self.live,
            backend_checker=lambda kind, argv: None,
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def lora(self, **kw):
        cfg = {"dataset_path": "ds", "target": "driving_lora"}
        cfg.update(kw)
        return cfg

    def rl(self, **kw):
        cfg = {"map_name": "west_coast_usa", "scenario": "highway"}
        cfg.update(kw)
        return cfg


class TestImportSafety(unittest.TestCase):
    def test_no_heavy_imports_at_module_load(self):
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "import python.ui.trainer_app\n"
            "bad = [m for m in ('torch', 'cv2', 'beamngpy', 'numpy') if m in sys.modules]\n"
            "print('BAD', bad)\n"
        ) % str(ROOT)
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("BAD []", out.stdout)

    def test_sources_are_ascii(self):
        for p in (ROOT / "python" / "ui" / "trainer_app.py", CLI_SRC_PATH, Path(__file__)):
            data = p.read_bytes()
            self.assertTrue(all(b < 128 for b in data), f"non-ascii byte in {p}")

    def test_no_shell_true_and_no_kill_calls(self):
        for src in (APP_SRC, CLI_SRC_PATH.read_text(encoding="utf-8")):
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    for kw in node.keywords:
                        if kw.arg == "shell":
                            self.assertIsInstance(kw.value, ast.Constant)
                            self.assertIs(kw.value.value, False)
                    fn = node.func
                    name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                    self.assertNotIn(name, {"system", "kill", "terminate", "killpg"})
            self.assertNotIn("shell=True", src)


class TestLoopback(unittest.TestCase):
    def test_loopback_hosts_accepted(self):
        for h in ("127.0.0.1", "localhost", "::1", "LOCALHOST"):
            self.assertIn(ta.validate_bind_host(h), ta.LOOPBACK_HOSTS)

    def test_non_loopback_rejected(self):
        for h in ("0.0.0.0", "::", "192.168.1.5", "example.com", "", "127.0.0.2", "127.0.0.1.evil"):
            with self.assertRaises(ta.TrainerAppError, msg=h):
                ta.validate_bind_host(h)
        for h in (None, 1, True):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_bind_host(h)

    def test_server_refuses_non_loopback_bind(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            with self.assertRaises(ta.TrainerAppError):
                ta.TrainerServer(ta.TrainerApp(tmp, tmp), host="0.0.0.0", port=0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestStrictJson(unittest.TestCase):
    def test_rejects_nan_inf(self):
        for raw in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}', '{"a": 1e999}'):
            with self.assertRaises(ta.TrainerAppError, msg=raw):
                ta.loads_strict_json(raw)

    def test_rejects_malformed(self):
        for raw in ("{", "", "[1,", "nul"):
            with self.assertRaises(ta.TrainerAppError):
                ta.loads_strict_json(raw)

    def test_dumps_strict(self):
        with self.assertRaises(ValueError):
            ta.dumps_strict_json({"a": float("nan")})
        with self.assertRaises(ValueError):
            ta.dumps_strict_json({"a": float("inf")})
        self.assertEqual(json.loads(ta.dumps_strict_json({"b": 1, "a": [1, 2]})), {"a": [1, 2], "b": 1})


class TestPaths(Base):
    def test_good_relative_and_absolute_inside(self):
        p = ta.resolve_under_root(self.ws, "ds")
        self.assertEqual(p, (self.ws / "ds").resolve())
        p2 = ta.resolve_under_root(self.ws, str(self.ws / "ds"))
        self.assertEqual(p2, p)

    def test_traversal_null_control_rejected(self):
        bad = ["../x", "ds/../../x", "..", "ds/..", "a\x00b", "a\nb", "a\tb", "a\x7fb", "", "ds\\..\\x", "..\\x"]
        for raw in bad:
            with self.assertRaises(ta.TrainerAppError, msg=repr(raw)):
                ta.resolve_under_root(self.ws, raw)
        for raw in (None, 5, True, ["ds"]):
            with self.assertRaises(ta.TrainerAppError):
                ta.resolve_under_root(self.ws, raw)

    def test_absolute_outside_rejected(self):
        with self.assertRaises(ta.TrainerAppError):
            ta.resolve_under_root(self.ws, str(self.tmp))
        with self.assertRaises(ta.TrainerAppError):
            ta.resolve_under_root(self.ws, "/etc/passwd")

    def test_symlink_escape_rejected(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        link = self.ws / "lnk"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(ta.TrainerAppError):
            ta.resolve_under_root(self.ws, "lnk")
        with self.assertRaises(ta.TrainerAppError):
            ta.resolve_under_root(self.ws, "lnk/sub")
        inside = self.ws / "ok_lnk"
        inside.symlink_to(self.ws / "ds", target_is_directory=True)
        self.assertEqual(ta.resolve_under_root(self.ws, "ok_lnk"), (self.ws / "ds").resolve())


class TestLora(Base):
    def test_defaults_valid(self):
        cfg = ta.validate_lora_config(self.lora(), self.ws)
        self.assertEqual(cfg["dtype"], "fp32")
        self.assertEqual(cfg["rank"], 8)
        self.assertLessEqual(cfg["max_vram_gb"], 11.0)
        self.assertTrue(math.isfinite(cfg["estimated_vram_gb"]))

    def test_targets(self):
        for t in ("driving_lora", "rv_diffusion_lora"):
            self.assertEqual(ta.validate_lora_config(self.lora(target=t), self.ws)["target"], t)
        for t in ("other", "", None, 3):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_lora_config(self.lora(target=t), self.ws)

    def test_dtype_fp32_only(self):
        self.assertEqual(ta.validate_lora_config(self.lora(dtype="fp32"), self.ws)["dtype"], "fp32")
        for d in ("fp16", "bf16", "fp8", "int8", "FP32", "", None, 32):
            with self.assertRaises(ta.TrainerAppError, msg=repr(d)):
                ta.validate_lora_config(self.lora(dtype=d), self.ws)

    def test_bool_nan_inf_negative_huge_rejected(self):
        for key in ("rank", "alpha", "lr", "epochs", "batch_size", "max_vram_gb"):
            for bad in (True, False, float("nan"), float("inf"), float("-inf"), -1, 0, 10**400, "4", None):
                with self.assertRaises(ta.TrainerAppError, msg=f"{key}={bad!r}"):
                    ta.validate_lora_config(self.lora(**{key: bad}), self.ws)

    def test_int_fields_reject_float(self):
        for key in ("rank", "epochs", "batch_size"):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_lora_config(self.lora(**{key: 2.5}), self.ws)
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_lora_config(self.lora(**{key: 2.0}), self.ws)

    def test_max_vram_cap_11(self):
        ta.validate_lora_config(self.lora(max_vram_gb=11.0), self.ws)
        ta.validate_lora_config(self.lora(max_vram_gb=11), self.ws)
        for v in (11.01, 12, 24.0):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_lora_config(self.lora(max_vram_gb=v), self.ws)

    def test_estimate_deterministic_and_monotonic(self):
        a = ta.estimate_lora_vram_gb("driving_lora", 8, 16, 1)
        b = ta.estimate_lora_vram_gb("driving_lora", 8, 16, 1)
        self.assertEqual(a, b)
        self.assertGreater(ta.estimate_lora_vram_gb("driving_lora", 64, 16, 1), a)
        self.assertGreater(ta.estimate_lora_vram_gb("driving_lora", 8, 16, 8), a)
        self.assertGreater(ta.estimate_lora_vram_gb("rv_diffusion_lora", 8, 16, 1), a)
        self.assertGreater(a, 0.0)

    def test_estimate_over_budget_rejected(self):
        with self.assertRaises(ta.TrainerAppError):
            ta.validate_lora_config(self.lora(rank=256, batch_size=64, max_vram_gb=11.0), self.ws)
        est = ta.estimate_lora_vram_gb("driving_lora", 8, 16, 1)
        with self.assertRaises(ta.TrainerAppError):
            ta.validate_lora_config(self.lora(max_vram_gb=est / 2.0), self.ws)
        ok = ta.validate_lora_config(self.lora(max_vram_gb=est), self.ws)
        self.assertLessEqual(ok["estimated_vram_gb"], est + 1e-9)

    def test_unknown_key_and_non_dict_rejected(self):
        with self.assertRaises(ta.TrainerAppError):
            ta.validate_lora_config(self.lora(bogus=1), self.ws)
        for bad in ([], "x", None, 3):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_lora_config(bad, self.ws)

    def test_dataset_path_guarded(self):
        for bad in ("../ds", "ds\x00", str(self.tmp)):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_lora_config(self.lora(dataset_path=bad), self.ws)

    def test_preview_argv_list(self):
        res = self.app.lora_preview(self.lora())
        self.assertTrue(res["ok"])
        self.assertTrue(res["dry_run"])
        self.assertIsInstance(res["argv"], list)
        self.assertTrue(all(isinstance(a, str) for a in res["argv"]))
        self.assertIn("--dtype", res["argv"])
        self.assertEqual(res["argv"][res["argv"].index("--dtype") + 1], "fp32")
        self.assertIn("estimated_vram_gb", res)
        self.assertEqual(self.launcher.calls, [])

    def test_launch_dry_run_default_does_not_spawn(self):
        res = self.app.lora_launch(self.lora())
        self.assertTrue(res["dry_run"])
        self.assertFalse(res["launched"])
        self.assertEqual(self.launcher.calls, [])

    def test_launch_real_spawns_tracked_job(self):
        res = self.app.lora_launch(self.lora(dry_run=False))
        self.assertTrue(res["launched"])
        self.assertFalse(res["dry_run"])
        self.assertEqual(len(self.launcher.calls), 1)
        self.assertEqual(self.launcher.calls[0], res["argv"])
        self.assertIsInstance(res["job_id"], str)
        st = self.app.job_status(res["job_id"])
        self.assertEqual(st["kind"], "lora")
        self.assertEqual(st["state"], "running")

    def test_launch_dry_run_must_be_bool(self):
        for bad in (0, 1, "false", None):
            with self.assertRaises(ta.TrainerAppError):
                self.app.lora_launch(self.lora(dry_run=bad))
        self.assertEqual(self.launcher.calls, [])

    def test_invalid_launch_never_spawns(self):
        with self.assertRaises(ta.TrainerAppError):
            self.app.lora_launch(self.lora(dry_run=False, dtype="fp16"))
        self.assertEqual(self.launcher.calls, [])


class TestRL(Base):
    def test_defaults(self):
        cfg = ta.validate_rl_config(self.rl())
        self.assertEqual(cfg["beamng_version"], "0.41")
        self.assertGreaterEqual(cfg["runup_sec"], 15.0)
        self.assertIn(cfg["host"], ta.LOOPBACK_HOSTS)
        self.assertIsInstance(cfg["continuous_recording"], bool)
        self.assertIsInstance(cfg["auto_labeler"], bool)

    def test_runup_min_15(self):
        ta.validate_rl_config(self.rl(runup_sec=15.0))
        ta.validate_rl_config(self.rl(runup_sec=15))
        ta.validate_rl_config(self.rl(runup_sec=40.5))
        for bad in (14.99, 14, 0, -15, True, float("nan"), float("inf"), 10**400, "20", None):
            with self.assertRaises(ta.TrainerAppError, msg=repr(bad)):
                ta.validate_rl_config(self.rl(runup_sec=bad))

    def test_bool_fields_strict(self):
        for key in ("continuous_recording", "auto_labeler"):
            for v in (True, False):
                self.assertIs(ta.validate_rl_config(self.rl(**{key: v}))[key], v)
            for bad in (0, 1, "true", None, 1.0):
                with self.assertRaises(ta.TrainerAppError, msg=f"{key}={bad!r}"):
                    ta.validate_rl_config(self.rl(**{key: bad}))

    def test_names_and_version(self):
        for key in ("map_name", "scenario"):
            for bad in ("", "../x", "a/b", "a\\b", "a\x00", "a b;c", "x" * 200, 5, None, True):
                with self.assertRaises(ta.TrainerAppError, msg=f"{key}={bad!r}"):
                    ta.validate_rl_config(self.rl(**{key: bad}))
        with self.assertRaises(ta.TrainerAppError):
            ta.validate_rl_config(self.rl(beamng_version="0.35"))

    def test_host_port(self):
        with self.assertRaises(ta.TrainerAppError):
            ta.validate_rl_config(self.rl(host="0.0.0.0"))
        for bad in (0, 65536, -1, True, "25252", 1.5):
            with self.assertRaises(ta.TrainerAppError):
                ta.validate_rl_config(self.rl(port=bad))
        self.assertEqual(ta.validate_rl_config(self.rl(port=25252))["port"], 25252)

    def test_preview(self):
        res = self.app.rl_preview(self.rl())
        self.assertTrue(res["ok"])
        self.assertTrue(res["dry_run"])
        self.assertIsInstance(res["commands"], list)
        self.assertGreaterEqual(len(res["commands"]), 2)
        for cmd in res["commands"]:
            self.assertIsInstance(cmd["argv"], list)
            self.assertTrue(all(isinstance(a, str) for a in cmd["argv"]))
        self.assertFalse(res["live_beamng_detected"])
        self.assertEqual(self.launcher.calls, [])

    def test_launch_dry_default(self):
        res = self.app.rl_launch(self.rl())
        self.assertTrue(res["dry_run"])
        self.assertFalse(res["launched"])
        self.assertEqual(self.launcher.calls, [])

    def test_launch_real_when_no_live(self):
        res = self.app.rl_launch(self.rl(dry_run=False))
        self.assertTrue(res["launched"])
        self.assertGreaterEqual(len(self.launcher.calls), 1)
        self.assertFalse(res["live_beamng_detected"])
        st = self.app.rl_status()
        self.assertGreaterEqual(len(st["jobs"]), 1)

    def test_live_beamng_never_killed_or_relaunched(self):
        self.live = True
        res = self.app.rl_launch(self.rl(dry_run=False))
        self.assertTrue(res["live_beamng_detected"])
        self.assertFalse(res["launched"])
        self.assertTrue(res["attach_only"])
        self.assertTrue(res["warning"])
        self.assertEqual(self.launcher.calls, [])
        prev = self.app.rl_preview(self.rl())
        self.assertTrue(prev["live_beamng_detected"])
        st = self.app.rl_status()
        self.assertTrue(st["live_beamng_detected"])
        self.assertEqual(self.launcher.calls, [])

    def test_detector_failure_fails_closed(self):
        def boom():
            raise OSError("probe failed")
        app = ta.TrainerApp(self.ws, self.runs, launcher=self.launcher, beamng_detector=boom)
        res = app.rl_launch(self.rl(dry_run=False))
        self.assertFalse(res["launched"])
        self.assertEqual(self.launcher.calls, [])

    def test_default_detector_is_read_only(self):
        self.assertIsInstance(ta.detect_live_beamng(), bool)


def _write(p: Path, text: str) -> None:
    p.write_text(text, encoding="utf-8")


class TestMonitor(Base):
    def make_run(self, name="run_a"):
        d = self.runs / name
        d.mkdir()
        _write(d / "status.json", json.dumps({
            "schema_version": 1, "state": "running", "step": 120, "epoch": 3,
            "latest_checkpoint": "ckpt_120.pt", "mistakes_count": 2,
        }))
        _write(d / "run_summary.json", json.dumps({
            "schema_version": 1, "state": "running", "final_step": 100, "final_epoch": 2,
            "latest_checkpoint": "ckpt_100.pt",
        }))
        lines = [
            json.dumps({"step": 1, "epoch": 0, "metrics": {"loss": 2.0}}),
            "",
            "{broken json",
            json.dumps({"step": 2, "epoch": 0, "loss": 1.5}),
            json.dumps([1, 2]),
            json.dumps({"step": 3, "epoch": 1, "metrics": {"loss": float("nan")}}),
            json.dumps({"step": 4, "epoch": 1, "metrics": {"loss": 0.75}}),
            '{"step": 5, "epoch": 1, "metrics": {"loss": 0.',
        ]
        _write(d / "metrics.jsonl", "\n".join(lines))
        mlines = [
            json.dumps({"step": 2, "label": "late_brake"}),
            json.dumps({"step": 3, "labels": ["late_brake", "lane_departure"]}),
            "garbage",
            json.dumps({"step": 4, "kind": "overspeed"}),
            json.dumps({"step": 5, "label": "late_brake"}),
        ]
        _write(d / "mistakes.jsonl", "\n".join(mlines) + "\n")
        return d

    def test_full_run(self):
        self.make_run()
        res = self.app.monitor_run({"run": "run_a"})
        self.assertEqual(res["state"], "running")
        self.assertEqual(res["step"], 120)
        self.assertEqual(res["epoch"], 3)
        self.assertAlmostEqual(res["loss_latest"], 0.75)
        self.assertAlmostEqual(res["loss_min"], 0.75)
        self.assertEqual(res["mistake_count"], 4)
        self.assertEqual(res["top_mistake_labels"][0]["label"], "late_brake")
        self.assertEqual(res["top_mistake_labels"][0]["count"], 3)
        self.assertEqual(res["last_checkpoint"], "ckpt_120.pt")
        self.assertGreaterEqual(res["skipped_metrics_lines"], 3)
        self.assertEqual(res["skipped_mistakes_lines"], 1)
        self.assertIsInstance(res["warnings"], list)
        self.assertIsInstance(res["resume_command"], list)
        self.assertIn("--resume", res["resume_command"])
        json.dumps(res, allow_nan=False)

    def test_missing_files_tolerated(self):
        (self.runs / "empty").mkdir()
        res = self.app.monitor_run({"run": "empty"})
        self.assertIsNone(res["state"])
        self.assertIsNone(res["loss_latest"])
        self.assertEqual(res["mistake_count"], 0)
        self.assertTrue(res["warnings"])

    def test_corrupt_and_empty_json_tolerated(self):
        d = self.runs / "bad"
        d.mkdir()
        _write(d / "status.json", "{not json")
        _write(d / "run_summary.json", "")
        _write(d / "metrics.jsonl", "")
        _write(d / "mistakes.jsonl", "\n\n")
        res = self.app.monitor_run({"run": "bad"})
        self.assertTrue(any("status.json" in w for w in res["warnings"]))
        self.assertEqual(res["mistake_count"], 0)

    def test_summary_fallback(self):
        d = self.runs / "sum"
        d.mkdir()
        _write(d / "run_summary.json", json.dumps({"state": "completed", "final_step": 9, "final_epoch": 2,
                                                   "latest_checkpoint": "c9.pt"}))
        res = self.app.monitor_run({"run": "sum"})
        self.assertEqual(res["state"], "completed")
        self.assertEqual(res["step"], 9)
        self.assertEqual(res["last_checkpoint"], "c9.pt")

    def test_path_guards(self):
        self.make_run()
        for bad in ("../runs/run_a", "..", "run_a/../../x", "a\x00", str(self.tmp), "/etc"):
            with self.assertRaises(ta.TrainerAppError, msg=repr(bad)):
                self.app.monitor_run({"run": bad})
        outside = self.tmp / "outside_run"
        outside.mkdir()
        link = self.runs / "lnk"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        with self.assertRaises(ta.TrainerAppError):
            self.app.monitor_run({"run": "lnk"})

    def test_symlinked_file_escape_ignored(self):
        d = self.runs / "sf"
        d.mkdir()
        secret = self.tmp / "secret.json"
        _write(secret, json.dumps({"state": "failed", "step": 777}))
        try:
            (d / "status.json").symlink_to(secret)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        res = self.app.monitor_run({"run": "sf"})
        self.assertNotEqual(res["step"], 777)
        self.assertTrue(any("status.json" in w for w in res["warnings"]))

    def test_missing_run_404(self):
        with self.assertRaises(ta.TrainerAppError) as cm:
            self.app.monitor_run({"run": "nope"})
        self.assertEqual(cm.exception.status, 404)

    def test_list_runs(self):
        self.make_run("run_a")
        self.make_run("run_b")
        (self.runs / "not_a_run").mkdir()
        _write(self.runs / "file.txt", "x")
        res = self.app.monitor_runs()
        names = [r["name"] for r in res["runs"]]
        self.assertEqual(names, ["run_a", "run_b"])


class TestHtml(unittest.TestCase):
    def test_no_dangerous_dom_sinks(self):
        page = ta.build_trainer_html()
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            self.assertNotIn(sink, page, sink)
        for safe in ("createElement", "textContent", "replaceChildren"):
            self.assertIn(safe, page)

    def test_palette_and_panels(self):
        page = ta.build_trainer_html()
        self.assertIn("#0b1018", page)
        self.assertIn("#66d9ff", page)
        for token in ("LoRA", "Closed-Loop", "Unattended", "/api/lora/preview", "/api/rl/launch", "/api/monitor/run"):
            self.assertIn(token, page)
        self.assertTrue(all(ord(c) < 128 for c in page))

    def test_dynamic_dom_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        page = ta.build_trainer_html()
        scripts = re.findall(r"<script>(.*?)<\/script>", page, flags=re.S)
        self.assertTrue(scripts)
        harness = r"""
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const payload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
let violations = [];
class El {
  constructor(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this._text = ''; this.listeners = {}; this.value = ''; this.checked = false; this.id = ''; }
  set innerHTML(v) { violations.push('innerHTML'); }
  get innerHTML() { return ''; }
  set outerHTML(v) { violations.push('outerHTML'); }
  insertAdjacentHTML() { violations.push('insertAdjacentHTML'); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  appendChild(c) { this.children.push(c); return c; }
  replaceChildren(...c) { this.children = c; this._text = ''; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
  click() { for (const fn of (this.listeners['click'] || [])) fn({preventDefault(){}}); }
}
const ids = {};
global.document = {
  createElement: (t) => new El(t),
  getElementById: (id) => { if (!ids[id]) { ids[id] = new El('div'); ids[id].id = id; } return ids[id]; },
  write: () => violations.push('document.write'),
  addEventListener: () => {},
  body: new El('body'),
};
global.window = global;
global.setInterval = () => 0;
global.fetch = (url, opts) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(payload), text: () => Promise.resolve(JSON.stringify(payload)) });
(async () => {
  eval(src);
  await new Promise(r => setTimeout(r, 50));
  for (const id of Object.keys(ids)) { try { ids[id].click(); } catch (e) {} }
  await new Promise(r => setTimeout(r, 100));
  const all = Object.values(ids).map(e => e.textContent).join('\n');
  console.log(JSON.stringify({violations, text: all}));
})().catch(e => { console.log(JSON.stringify({error: String(e && e.stack || e)})); });
"""
        evil = "<img src=x onerror=alert(1)>"
        payload = {
            "ok": True, "dry_run": True, "launched": False, "argv": ["python", evil],
            "commands": [{"name": "beamng", "argv": [evil]}], "estimated_vram_gb": 3.0,
            "state": evil, "step": 5, "epoch": 1, "loss_latest": 0.5, "loss_min": 0.4,
            "mistake_count": 1, "top_mistake_labels": [{"label": evil, "count": 1}],
            "last_checkpoint": evil, "warnings": [evil], "resume_command": [evil],
            "runs": [{"name": evil, "state": evil}], "jobs": [], "live_beamng_detected": False,
            "warning": evil,
        }
        d = Path(tempfile.mkdtemp())
        try:
            (d / "h.js").write_text(harness, encoding="utf-8")
            (d / "p.js").write_text("\n".join(scripts), encoding="utf-8")
            (d / "d.json").write_text(json.dumps(payload), encoding="utf-8")
            out = subprocess.run([node, str(d / "h.js"), str(d / "p.js"), str(d / "d.json")],
                                 capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            res = json.loads(out.stdout.strip().splitlines()[-1])
            self.assertNotIn("error", res, res.get("error"))
            self.assertEqual(res["violations"], [])
        finally:
            shutil.rmtree(d, ignore_errors=True)


class ServerBase(Base):
    def setUp(self) -> None:
        super().setUp()
        self.server = ta.TrainerServer(self.app, host="127.0.0.1", port=0).start()

    def tearDown(self) -> None:
        self.server.stop()
        super().tearDown()

    def req(self, method, path, body=None, headers=None, raw=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        try:
            if raw is not None:
                data = raw
            elif body is not None:
                data = json.dumps(body).encode("utf-8")
            else:
                data = None
            hdrs = dict(headers or {})
            if data is not None and "Content-Type" not in hdrs:
                hdrs["Content-Type"] = "application/json"
            conn.request(method, path, body=data, headers=hdrs)
            resp = conn.getresponse()
            payload = resp.read()
            return resp.status, dict(resp.getheaders()), payload
        finally:
            conn.close()

    def jreq(self, method, path, body=None, **kw):
        st, hd, payload = self.req(method, path, body, **kw)
        return st, json.loads(payload.decode("utf-8"))


class TestHttp(ServerBase):
    def test_index_html(self):
        st, hd, body = self.req("GET", "/")
        self.assertEqual(st, 200)
        self.assertIn("text/html", hd.get("Content-Type", ""))
        self.assertEqual(hd.get("X-Content-Type-Options"), "nosniff")
        self.assertIn(b"GVD", body)
        self.assertNotIn(b"innerHTML", body)

    def test_health(self):
        st, js = self.jreq("GET", "/api/health")
        self.assertEqual(st, 200)
        self.assertTrue(js["ok"])

    def test_lora_preview_and_launch(self):
        st, js = self.jreq("POST", "/api/lora/preview", self.lora())
        self.assertEqual(st, 200)
        self.assertTrue(js["dry_run"])
        st, js = self.jreq("POST", "/api/lora/launch", self.lora())
        self.assertEqual(st, 200)
        self.assertFalse(js["launched"])
        st, js = self.jreq("POST", "/api/lora/launch", self.lora(dry_run=False))
        self.assertEqual(st, 200)
        self.assertTrue(js["launched"])
        st, js2 = self.jreq("GET", "/api/jobs/" + js["job_id"])
        self.assertEqual(st, 200)
        self.assertEqual(js2["job_id"], js["job_id"])

    def test_lora_validation_400(self):
        for bad in (self.lora(dtype="fp16"), self.lora(rank=True), self.lora(max_vram_gb=12),
                    self.lora(lr=float("nan")), self.lora(dataset_path="../x")):
            raw = json.dumps(bad).encode("utf-8")
            st, js = self.jreq("POST", "/api/lora/preview", raw=raw)
            self.assertEqual(st, 400, bad)
            self.assertFalse(js["ok"])

    def test_rl_endpoints(self):
        st, js = self.jreq("POST", "/api/rl/preview", self.rl())
        self.assertEqual(st, 200)
        st, js = self.jreq("POST", "/api/rl/launch", self.rl(runup_sec=5))
        self.assertEqual(st, 400)
        self.live = True
        st, js = self.jreq("POST", "/api/rl/launch", self.rl(dry_run=False))
        self.assertEqual(st, 200)
        self.assertTrue(js["live_beamng_detected"])
        self.assertFalse(js["launched"])
        self.assertEqual(self.launcher.calls, [])
        st, js = self.jreq("GET", "/api/rl/status")
        self.assertEqual(st, 200)
        self.assertTrue(js["live_beamng_detected"])

    def test_no_kill_endpoint(self):
        for path in ("/api/rl/kill", "/api/rl/stop", "/api/kill", "/api/beamng/kill"):
            st, _, _ = self.req("POST", path, body={})
            self.assertEqual(st, 404, path)
        self.assertEqual(self.launcher.calls, [])

    def test_monitor_endpoints(self):
        d = self.runs / "r1"
        d.mkdir()
        _write(d / "status.json", json.dumps({"state": "completed", "step": 7, "epoch": 1}))
        st, js = self.jreq("GET", "/api/monitor/run?run=r1")
        self.assertEqual(st, 200)
        self.assertEqual(js["step"], 7)
        st, js = self.jreq("POST", "/api/monitor/run", {"run": "r1"})
        self.assertEqual(st, 200)
        self.assertEqual(js["state"], "completed")
        st, js = self.jreq("GET", "/api/monitor/runs")
        self.assertEqual(st, 200)
        self.assertEqual([r["name"] for r in js["runs"]], ["r1"])
        st, js = self.jreq("GET", "/api/monitor/run?run=missing")
        self.assertEqual(st, 404)

    def test_monitor_traversal_400(self):
        for q in ("..", "../runs", "%2e%2e", "%2e%2e%2f", "r1%00", "%2e%2e%5c", "a%0ab"):
            st, js = self.jreq("GET", "/api/monitor/run?run=" + q)
            self.assertEqual(st, 400, q)
        st, js = self.jreq("POST", "/api/monitor/run", {"run": "../x"})
        self.assertEqual(st, 400)
        st, _, _ = self.req("GET", "/../etc/passwd")
        self.assertIn(st, (400, 404))
        st, _, _ = self.req("GET", "/%2e%2e/etc/passwd")
        self.assertEqual(st, 400)

    def test_oversize_413(self):
        big = b'{"dataset_path": "' + b"a" * (ta.MAX_BODY_BYTES + 10) + b'"}'
        st, js = self.jreq("POST", "/api/lora/preview", raw=big)
        self.assertEqual(st, 413)

    def test_malformed_body_400(self):
        for raw in (b"{", b"[1,2]", b'"str"', b"\xff\xfe", b'{"a": NaN}', b'{"rank": 1e999}'):
            st, js = self.jreq("POST", "/api/lora/preview", raw=raw)
            self.assertEqual(st, 400, raw)
        st, js = self.jreq("POST", "/api/lora/preview", raw=b"{}", headers={"Content-Length": "abc"})
        self.assertEqual(st, 400)

    def test_method_not_allowed_and_404(self):
        st, _, _ = self.req("GET", "/api/lora/preview")
        self.assertEqual(st, 405)
        st, _, _ = self.req("GET", "/api/nope")
        self.assertEqual(st, 404)

    def test_host_header_rebinding_rejected(self):
        st, _, _ = self.req("GET", "/api/health", headers={"Host": "evil.example"})
        self.assertEqual(st, 403)
        st, _, _ = self.req("GET", "/api/health", headers={"Host": "localhost:%d" % self.server.port})
        self.assertEqual(st, 200)

    def test_responses_strict_json(self):
        st, hd, body = self.req("GET", "/api/monitor/runs")
        self.assertNotIn(b"NaN", body)
        json.loads(body.decode("utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


class TestCli(unittest.TestCase):
    def test_cli_help_and_reject_non_loopback(self):
        env = dict(os.environ)
        out = subprocess.run([sys.executable, str(CLI_SRC_PATH), "--help"], capture_output=True, timeout=60, env=env)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn(b"loopback", out.stdout.lower())
        out = subprocess.run([sys.executable, str(CLI_SRC_PATH), "--host", "0.0.0.0", "--port", "0"],
                             capture_output=True, timeout=60, env=env)
        self.assertNotEqual(out.returncode, 0)

    def test_cli_serves(self):
        tmp = Path(tempfile.mkdtemp())
        proc = subprocess.Popen([sys.executable, str(CLI_SRC_PATH), "--host", "127.0.0.1", "--port", "0",
                                 "--workspace-root", str(tmp), "--runs-root", str(tmp)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(os.environ))
        try:
            line = proc.stdout.readline().decode("ascii", "replace")
            m = re.search(r"http://127\.0\.0\.1:(\d+)", line)
            self.assertIsNotNone(m, line)
            conn = http.client.HTTPConnection("127.0.0.1", int(m.group(1)), timeout=10)
            conn.request("GET", "/api/health")
            self.assertEqual(conn.getresponse().status, 200)
            conn.close()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            if proc.stdout:
                proc.stdout.close()
            shutil.rmtree(tmp, ignore_errors=True)


class TestMutationRegressions(Base):
    def test_diffusion_estimate_includes_target_weights(self):
        # 3.2 base + 2.2 weights + 0.096 adapter + 0.9 activation = 6.396 GB.
        self.assertAlmostEqual(ta.estimate_lora_vram_gb("rv_diffusion_lora", 8, 16, 1), 6.396)
        self.assertAlmostEqual(ta.estimate_lora_vram_gb("driving_lora", 8, 16, 1), 3.046)
        payload = self.lora(target="rv_diffusion_lora", max_vram_gb=6.0, dry_run=False)
        for call in (self.app.lora_preview, self.app.lora_launch):
            with self.assertRaisesRegex(ta.TrainerAppError, "exceeds max_vram_gb"):
                call(payload)
        self.assertEqual(self.launcher.calls, [])
        ok = self.app.lora_preview(self.lora(target="rv_diffusion_lora", max_vram_gb=6.396))
        self.assertAlmostEqual(ok["estimated_vram_gb"], 6.396)

    def test_lora_preview_never_spawns_even_when_dry_run_false(self):
        for dry in (True, False):
            with self.subTest(dry_run=dry):
                res = self.app.lora_preview(self.lora(dry_run=dry))
                self.assertIs(res["dry_run"], True)
                self.assertIs(res["launched"], False)
                self.assertEqual(self.launcher.calls, [])
                self.assertEqual(self.app.rl_status()["lora_jobs"], [])

    def test_live_session_dry_run_also_reports_attach_only(self):
        self.live = True
        for payload in (self.rl(), self.rl(dry_run=True), self.rl(dry_run=False)):
            res = self.app.rl_launch(payload)
            self.assertIs(res["attach_only"], True)
            self.assertIs(res["launched"], False)
            self.assertEqual(res["job_ids"], [])
            self.assertIn("attach-only", res["warning"])
        self.assertEqual(self.launcher.calls, [])

    def test_malformed_jsonl_lines_are_counted_exactly(self):
        d = self.runs / "counts"
        d.mkdir()
        _write(d / "metrics.jsonl", '{"step": 1, "loss": 2.0}\nnot-json\n{"step": 2, "loss": NaN}\n'
               '{"step": 3, "loss": 1e999}\n{"step": 4, "loss": 1.0}\n')
        _write(d / "mistakes.jsonl", 'bad\n{"label": "late_brake"}\n[broken\n')
        res = self.app.monitor_run({"run": "counts"})
        self.assertEqual(res["skipped_metrics_lines"], 3)
        self.assertEqual(res["skipped_mistakes_lines"], 2)
        self.assertEqual(res["metrics_rows"], 2)
        self.assertEqual(res["step"], 4)
        self.assertEqual(res["mistake_count"], 1)
        self.assertIn("skipped 3 malformed lines in metrics.jsonl", res["warnings"])
        self.assertIn("skipped 2 malformed lines in mistakes.jsonl", res["warnings"])


class TestAdditionalMutationRegressions(Base):
    def test_duplicate_keys_cannot_hide_nonstandard_json_constants(self):
        for token in ("NaN", "Infinity", "-Infinity"):
            raw = '{"a": ' + token + ', "a": 1}'
            with self.assertRaisesRegex(ta.TrainerAppError, "non-standard JSON constant"):
                ta.loads_strict_json(raw)

    def test_training_parameter_upper_bounds(self):
        # Use a small batch so the VRAM estimate does not mask the parameter limits.
        ta.validate_lora_config(self.lora(rank=256, alpha=0.001), self.ws)
        ta.validate_lora_config(self.lora(alpha=1024, lr=1.0), self.ws)
        for key, value, message in (
            ("rank", 257, "rank must be <= 256"),
            ("alpha", 1024.01, "alpha must be <= 1024"),
            ("lr", 1.01, "lr must be <= 1.0"),
        ):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ta.TrainerAppError, message):
                    self.app.lora_launch(self.lora(**{key: value, "dry_run": False}))
        self.assertEqual(ta.validate_rl_config(self.rl(runup_sec=3600))["runup_sec"], 3600)
        with self.assertRaisesRegex(ta.TrainerAppError, "runup_sec must be <= 3600"):
            self.app.rl_launch(self.rl(runup_sec=3600.01, dry_run=False))
        self.assertEqual(self.launcher.calls, [])

    def test_nonboolean_detector_results_prevent_rl_launch(self):
        for value in (None, 0, 1, "", "false", []):
            with self.subTest(value=value):
                self.live = value
                res = self.app.rl_launch(self.rl(dry_run=False))
                self.assertIs(res["live_beamng_detected"], True)
                self.assertIs(res["attach_only"], True)
                self.assertIs(res["launched"], False)
                self.assertIn("non-bool", res["warning"])
        self.assertEqual(self.launcher.calls, [])

    def test_monitor_rejects_run_path_that_is_a_file(self):
        _write(self.runs / "plain", "not a directory")
        with self.assertRaisesRegex(ta.TrainerAppError, "run path is not a directory"):
            self.app.monitor_run({"run": "plain"})

    def test_complete_json_without_final_newline_is_pending(self):
        d = self.runs / "tail"
        d.mkdir()
        _write(d / "metrics.jsonl", '{"step": 1, "loss": 2}\n{"step": 99, "loss": 0.1}')
        res = self.app.monitor_run({"run": "tail"})
        self.assertEqual(res["metrics_rows"], 1)
        self.assertEqual(res["step"], 1)
        self.assertEqual(res["loss_latest"], 2.0)
        self.assertEqual(res["skipped_metrics_lines"], 1)
        self.assertIn("partial trailing line in metrics.jsonl", res["warnings"])
        with open(d / "metrics.jsonl", "a", encoding="utf-8") as fh:
            fh.write("\n")
        res = self.app.monitor_run({"run": "tail"})
        self.assertEqual(res["metrics_rows"], 2)
        self.assertEqual(res["step"], 99)
        self.assertEqual(res["skipped_metrics_lines"], 0)

    def test_monitor_ignores_boolean_losses(self):
        d = self.runs / "bool"
        d.mkdir()
        _write(d / "metrics.jsonl", '{"loss": 2.0}\n{"loss": false}\n'
               '{"loss": true, "train_loss": 1.5}\n{"metrics": {"loss": true}}\n')
        res = self.app.monitor_run({"run": "bool"})
        self.assertEqual(res["loss_latest"], 1.5)
        self.assertEqual(res["loss_min"], 1.5)

    def test_current_status_overrides_summary_state(self):
        d = self.runs / "state"
        d.mkdir()
        _write(d / "status.json", '{"state": "paused"}')
        _write(d / "run_summary.json", '{"state": "completed"}')
        self.assertEqual(self.app.monitor_run({"run": "state"})["state"], "paused")
        _write(d / "status.json", '{"state": "unknown"}')
        self.assertEqual(self.app.monitor_run({"run": "state"})["state"], "completed")

    def test_list_runs_excludes_external_symlinks(self):
        outside = self.tmp / "outside"
        outside.mkdir()
        _write(outside / "status.json", '{"state": "running"}')
        inside = self.runs / "inside"
        inside.mkdir()
        _write(inside / "status.json", '{"state": "paused"}')
        try:
            (self.runs / "external").symlink_to(outside, target_is_directory=True)
            (self.runs / "alias").symlink_to(inside, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks unavailable")
        self.assertEqual(
            self.app.monitor_runs()["runs"],
            [{"name": "alias", "state": "paused", "step": 0},
             {"name": "inside", "state": "paused", "step": 0}],
        )

    def test_linux_detector_recognizes_beamng_process_names(self):
        from types import SimpleNamespace
        from unittest import mock

        proc = self.tmp / "proc"
        proc.mkdir()
        for pid, name in (("101", "python"), ("102", "BeamNG.tech.x64"), ("self", "beamng")):
            (proc / pid).mkdir()
            _write(proc / pid / "comm", name + "\n")
        (proc / "100").mkdir()  # Process exited before its name could be read.
        fake_os = SimpleNamespace(name="posix")
        with mock.patch.object(ta, "os", fake_os), mock.patch.object(ta, "Path", return_value=proc):
            self.assertIs(ta.detect_live_beamng(), True)
            (proc / "102" / "comm").unlink()
            self.assertIs(ta.detect_live_beamng(), False)

    def test_nonobject_monitor_files_report_expected_object(self):
        d = self.runs / "arrays"
        d.mkdir()
        _write(d / "status.json", "[]")
        _write(d / "run_summary.json", '"text"')
        res = self.app.monitor_run({"run": "arrays"})
        self.assertIsNone(res["state"])
        self.assertIn("corrupt status.json: expected JSON object", res["warnings"])
        self.assertIn("corrupt run_summary.json: expected JSON object", res["warnings"])

    def test_serialization_rejects_nonfinite_floats_with_specific_error(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "non-finite float cannot be serialized"):
                ta.dumps_strict_json({"nested": [value]})


class TestAdditionalHttpMutationRegressions(ServerBase):
    def test_url_rejects_encoded_illegal_characters(self):
        for path in ("/api/jobs/%00", "/api/jobs/%0a", "/api/jobs/%7f",
                     "/api/jobs/%5c", "/api/jobs/%ff"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ta.TrainerAppError, "illegal encoded character"):
                    ta.check_url_path(path)
                st, js = self.jreq("GET", path)
                self.assertEqual(st, 400)
                self.assertIn("illegal encoded character", js["error"])
        self.assertEqual(ta.check_url_path("/api/jobs/abc%5F1"), "/api/jobs/abc_1")

    def test_invalid_lora_targets_return_validation_errors(self):
        for target in ([], {}, ["driving_lora"]):
            with self.subTest(target=target):
                with self.assertRaisesRegex(ta.TrainerAppError, "target must be one of"):
                    self.app.lora_launch(self.lora(target=target, dry_run=False))
                st, _ = self.jreq("POST", "/api/lora/launch", self.lora(target=target, dry_run=False))
                self.assertEqual(st, 400)
        self.assertEqual(self.launcher.calls, [])

    def test_transfer_encoding_is_rejected(self):
        st, hd, body = self.req(
            "POST", "/api/lora/launch", raw=json.dumps(self.lora(dry_run=False)).encode("utf-8"),
            headers={"Transfer-Encoding": "chunked"},
        )
        self.assertEqual(st, 400)
        self.assertIn("chunked transfer encoding", json.loads(body)["error"])
        self.assertEqual(hd.get("Connection"), "close")
        self.assertEqual(self.launcher.calls, [])

    def test_nonobject_body_rejected_before_unknown_route(self):
        st, js = self.jreq("POST", "/api/unknown", raw=b"[1, 2]")
        self.assertEqual(st, 400)
        self.assertEqual(js["error"], "request JSON must be an object")
        st, _ = self.jreq("POST", "/api/unknown", raw=b"{}")
        self.assertEqual(st, 404)

    def test_unknown_job_and_missing_monitor_argument(self):
        st, js = self.jreq("GET", "/api/jobs/unknown")
        self.assertEqual(st, 404)
        self.assertEqual(js["error"], "job not found")
        st, js = self.jreq("POST", "/api/monitor/run", {})
        self.assertEqual(st, 400)
        self.assertEqual(js["error"], "run is required")

    def test_json_depth_limit(self):
        ok = "[" * 64 + "0" + "]" * 64
        self.assertEqual(ta.loads_strict_json(ok), json.loads(ok))
        too_deep = "[" * 65 + "0" + "]" * 65
        with self.assertRaisesRegex(ta.TrainerAppError, "JSON nesting too deep"):
            ta.loads_strict_json(too_deep)
        st, js = self.jreq("POST", "/api/monitor/run", raw=('{"a":' * 66 + "0" + "}" * 66).encode())
        self.assertEqual(st, 400)
        self.assertEqual(js["error"], "JSON nesting too deep")

    def test_truncated_request_body_is_rejected(self):
        client, server = socket.socketpair()
        try:
            client.sendall(b"{")
            client.shutdown(socket.SHUT_WR)
            handler_cls = self.server._make_handler()
            handler = handler_cls.__new__(handler_cls)
            handler.headers = http.client.HTTPMessage()
            handler.headers["Content-Length"] = "10"
            handler.close_connection = False
            with client, server.makefile("rb") as stream:
                handler.rfile = stream
                with self.assertRaisesRegex(ta.TrainerAppError, "truncated request body"):
                    handler._read_json_body()
                self.assertTrue(handler.close_connection)
        finally:
            client.close()
            server.close()

    def test_invalid_utf8_is_rejected_even_in_json_string(self):
        raw = b'{"dataset_path": "ds\xff"}'
        with self.assertRaisesRegex(ta.TrainerAppError, "not valid UTF-8"):
            ta.loads_strict_json(raw)
        st, js = self.jreq("POST", "/api/lora/launch", raw=raw)
        self.assertEqual(st, 400)
        self.assertIn("not valid UTF-8", js["error"])


class TestCrossOriginProtection(ServerBase):
    def test_non_json_posts_cannot_launch_processes(self):
        payload = json.dumps(self.lora(dry_run=False)).encode("utf-8")
        for ctype in ("text/plain", "application/x-www-form-urlencoded",
                      "multipart/form-data", "application/jsonp", ""):
            with self.subTest(ctype=ctype):
                st, hd, body = self.req("POST", "/api/lora/launch", raw=payload,
                                        headers={"Content-Type": ctype})
                self.assertEqual(st, 415)
                self.assertEqual(hd.get("Connection"), "close")
                self.assertIn("application/json", json.loads(body)["error"])
        st, _, _ = self.req("POST", "/api/rl/launch")
        self.assertEqual(st, 415)
        self.assertEqual(self.launcher.calls, [])

    def test_foreign_origins_cannot_launch_processes(self):
        for origin in ("https://example.com", "null", "http://127.0.0.1:1"):
            for path, payload in (
                ("/api/lora/launch", self.lora(dry_run=False)),
                ("/api/rl/launch", self.rl(dry_run=False)),
            ):
                with self.subTest(origin=origin, path=path):
                    st, hd, _ = self.req("POST", path, body=payload, headers={"Origin": origin})
                    self.assertEqual(st, 403)
                    self.assertEqual(hd.get("Connection"), "close")
        st, _, _ = self.req("POST", "/api/lora/launch", body=self.lora(dry_run=False),
                            headers={"Sec-Fetch-Site": "cross-site"})
        self.assertEqual(st, 403)
        self.assertEqual(self.launcher.calls, [])

    def test_same_origin_json_post_is_accepted(self):
        origin = "http://127.0.0.1:%d" % self.server.port
        st, js = self.jreq("POST", "/api/lora/launch", body=self.lora(dry_run=False),
                           headers={"Origin": origin, "Sec-Fetch-Site": "same-origin",
                                    "Content-Type": "Application/JSON; charset=utf-8"})
        self.assertEqual(st, 200)
        self.assertIs(js["launched"], True)
        self.assertEqual(len(self.launcher.calls), 1)


class TestBackendAvailability(ServerBase):
    RL_FLAGS = ["--map", "--scenario", "--host", "--port", "--runup-sec",
                "--continuous-recording", "--auto-labeler"]

    def setUp(self) -> None:
        super().setUp()
        from unittest import mock
        self.backend = self.tmp / "backend"
        self.backend.mkdir()
        patcher = mock.patch.object(ta, "BACKEND_ROOT", self.backend, create=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app.backend_checker = getattr(ta, "default_backend_checker", None)

    def put(self, rel: str, text: str = "") -> Path:
        p = self.backend / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def supervisor(self, flags, extra: str = "") -> Path:
        lines = ["import argparse", "ap = argparse.ArgumentParser()"]
        lines += [f"ap.add_argument(\n    {flag!r},\n)" for flag in flags]
        return self.put("python/run_vision.py", "\n".join(lines) + "\n" + extra + "ap.parse_args()\n")

    def snapshot(self):
        return sorted(str(p.relative_to(self.tmp)) for p in self.tmp.rglob("*") if self.backend not in p.parents and p != self.backend)

    def assert_blocked(self, kind: str, payload: dict) -> dict:
        before = self.snapshot()
        with mock_popen() as popen:
            st, js = self.jreq("POST", f"/api/{kind}/launch", dict(payload, dry_run=False))
        self.assertEqual(st, 409, js)
        self.assertEqual(set(js), {"ok", "error", "detail"})
        self.assertIs(js["ok"], False)
        self.assertEqual(js["error"], "backend_missing")
        self.assertIsInstance(js["detail"], str)
        self.assertTrue(js["detail"])
        self.assertEqual(self.launcher.calls, [])
        popen.assert_not_called()
        self.assertEqual(self.app._jobs, {})
        self.assertEqual(self.snapshot(), before)
        launch = getattr(self.app, kind + "_launch")
        with self.assertRaises(ta.TrainerAppError) as cm:
            launch(dict(payload, dry_run=False))
        self.assertEqual(cm.exception.status, 409)
        self.assertEqual(self.launcher.calls, [])
        self.assertEqual(self.app._jobs, {})
        return js

    def test_missing_lora_blocks_live_launch(self):
        js = self.assert_blocked("lora", self.lora(output_dir="new_output"))
        self.assertEqual(js["detail"], "python/train/lora_finetune.py")
        (self.backend / "python/train/lora_finetune.py").mkdir(parents=True)
        self.assert_blocked("lora", self.lora())

    def test_missing_rl_flags_block_before_beamng(self):
        self.supervisor(["--map", "--host", "--port", "--runup-sec", "--continuous-recording"])
        js = self.assert_blocked("rl", self.rl(continuous_recording=True, auto_labeler=True))
        self.assertIn("python/run_vision.py", js["detail"])
        self.assertEqual(re.findall(r"--[a-z][a-z-]*", js["detail"]), ["--scenario", "--auto-labeler"])

    def test_missing_supervisor_blocks_rl(self):
        js = self.assert_blocked("rl", self.rl())
        self.assertEqual(js["detail"], "python/run_vision.py")

    def test_present_backends_launch(self):
        marker = self.tmp / "executed"
        code = f"open({str(marker)!r}, 'w').write('executed')\n"
        self.put("python/train/lora_finetune.py", code)
        self.supervisor(self.RL_FLAGS, code)
        for kind, payload in (("lora", self.lora()), ("rl", self.rl(continuous_recording=True, auto_labeler=True))):
            with self.subTest(kind=kind):
                prev = getattr(self.app, kind + "_preview")(payload)
                self.assertIs(prev["backend_ready"], True)
                self.assertIsNone(prev["backend_reason"])
        self.assertFalse(marker.exists())
        st, js = self.jreq("POST", "/api/lora/launch", self.lora(dry_run=False))
        self.assertEqual(st, 200, js)
        self.assertTrue(js["launched"])
        st, js = self.jreq("POST", "/api/rl/launch", self.rl(dry_run=False, continuous_recording=True, auto_labeler=True))
        self.assertEqual(st, 200, js)
        self.assertTrue(js["launched"])
        self.assertEqual(len(self.launcher.calls), 3)
        self.assertEqual(len(self.app._jobs), 3)
        self.assertFalse(marker.exists())

    def test_preview_and_dry_run_report_backend_status(self):
        for ready in (False, True):
            if ready:
                self.put("python/train/lora_finetune.py")
                self.supervisor(self.RL_FLAGS)
            for kind, payload in (("lora", self.lora()), ("rl", self.rl())):
                for action in ("preview", "launch"):
                    with self.subTest(ready=ready, kind=kind, action=action):
                        st, js = self.jreq("POST", f"/api/{kind}/{action}", dict(payload, dry_run=True))
                        self.assertEqual(st, 200, js)
                        self.assertTrue(js["ok"])
                        self.assertFalse(js["launched"])
                        self.assertIs(js["backend_ready"], ready)
                        if ready:
                            self.assertIsNone(js["backend_reason"])
                        else:
                            self.assertIn("lora_finetune.py" if kind == "lora" else "run_vision.py", js["backend_reason"])
        self.assertEqual(self.launcher.calls, [])
        self.assertEqual(self.app._jobs, {})

    def test_only_real_argument_declarations_count(self):
        decoys = "\n".join([
            '# ap.add_argument("--map")',
            '"""',
            'ap.add_argument("--scenario")',
            '"""',
            'ap.add_argument("-H", help="--host")',
            'other.other("--runup-sec")',
            'ap.add_argument("-p", "--port")',
            'ap.add_argument("--continuous-recording-extra")',
        ])
        self.put("python/run_vision.py",
                 "import argparse\nap = argparse.ArgumentParser()\n" + decoys + "\nap.parse_args()\n")
        js = self.assert_blocked("rl", self.rl(continuous_recording=True, auto_labeler=False))
        self.assertEqual(
            re.findall(r"--[a-z][a-z-]*", js["detail"]),
            ["--map", "--scenario", "--host", "--runup-sec", "--continuous-recording"],
        )

    def test_only_flags_actually_passed_are_required(self):
        self.supervisor(["--map", "--scenario", "--host", "--port", "--runup-sec"])
        off = self.rl(continuous_recording=False, auto_labeler=False, map_name="--custom")
        self.assertTrue(self.app.rl_preview(off)["backend_ready"])
        res = self.app.rl_launch(dict(off, dry_run=False))
        self.assertTrue(res["launched"])
        self.assertEqual(len(self.launcher.calls), 2)

    def test_unreadable_supervisor_fails_closed(self):
        self.put("python/run_vision.py", "def broken(:\n")
        self.assert_blocked("rl", self.rl())
        (self.backend / "python/run_vision.py").write_bytes(b"\xff\xfe\x00")
        self.assert_blocked("rl", self.rl())

    def test_http_409_preserves_existing_jobs(self):
        self.put("python/train/lora_finetune.py")
        first = self.app.lora_launch(self.lora(dry_run=False))
        jobs = dict(self.app._jobs)
        (self.backend / "python/train/lora_finetune.py").unlink()
        self.launcher.calls.clear()
        server = ta.TrainerServer(
            ta.TrainerApp(self.ws, self.runs, launcher=self.launcher, beamng_detector=lambda: False),
            host="127.0.0.1", port=0,
        )
        with server:
            conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
            try:
                conn.request("POST", "/api/lora/launch", body=json.dumps(self.lora(dry_run=False)),
                             headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 409)
                self.assertIn("application/json", resp.getheader("Content-Type"))
                self.assertEqual(body, {"ok": False, "error": "backend_missing",
                                        "detail": "python/train/lora_finetune.py"})
                conn.request("GET", "/api/rl/status")
                status = json.loads(conn.getresponse().read().decode("utf-8"))
                self.assertEqual(status["lora_jobs"], [])
                self.assertEqual(status["jobs"], [])
            finally:
                conn.close()
        st, _ = self.jreq("POST", "/api/lora/launch", self.lora(dry_run=False))
        self.assertEqual(st, 409)
        self.assertEqual(self.app._jobs, jobs)
        self.assertIn(first["job_id"], self.app._jobs)
        self.assertEqual(self.launcher.calls, [])

    def test_injected_backend_checker(self):
        seen = []
        state = {"missing": True}

        def checker(kind, argv):
            seen.append((kind, list(argv)))
            return "injected backend unavailable" if state["missing"] else None

        app = ta.TrainerApp(self.ws, self.runs, launcher=self.launcher,
                            beamng_detector=lambda: False, backend_checker=checker)
        (self.runs / "r").mkdir()
        self.assertFalse(app.lora_preview(self.lora())["backend_ready"])
        self.assertEqual(app.rl_preview(self.rl())["backend_reason"], "injected backend unavailable")
        with self.assertRaises(ta.TrainerAppError):
            app.lora_launch(self.lora(dry_run=False))
        self.assertFalse(app.monitor_run({"run": "r"})["resume_available"])
        state["missing"] = False
        self.assertTrue(app.lora_launch(self.lora(dry_run=False))["launched"])
        self.assertTrue(app.rl_launch(self.rl(dry_run=False))["launched"])
        self.assertTrue(app.monitor_run({"run": "r"})["resume_available"])
        self.assertEqual({k for k, _ in seen}, {"lora", "rl", "resume"})

    def test_monitor_resume_availability(self):
        (self.runs / "r").mkdir()
        res = self.app.monitor_run({"run": "r"})
        self.assertIs(res["resume_available"], False)
        self.assertEqual(res["resume_unavailable_reason"], "scripts/unattended_train_runner.py")
        self.put("scripts/unattended_train_runner.py")
        for load in (
            lambda: self.app.monitor_run({"run": "r"}),
            lambda: ta.monitor_run_dir(self.runs, "r"),
        ):
            res = load()
            self.assertIs(res["resume_available"], True)
            self.assertIsNone(res["resume_unavailable_reason"])
        (self.backend / "scripts/unattended_train_runner.py").unlink()
        st, js = self.jreq("GET", "/api/monitor/run?run=r")
        self.assertEqual(st, 200)
        self.assertIs(js["resume_available"], False)

    def run_page(self, page: str, payload: dict, actions: list[str]) -> dict:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        script = "\n".join(re.findall(r"<script>(.*?)<\/script>", page, flags=re.S))
        harness = r"""
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
let violations = [];
class El {
  constructor() { this.children = []; this._text = ''; this.listeners = {}; this.value = ''; this.checked = false; this.disabled = false; }
  set innerHTML(v) { violations.push('innerHTML'); }
  set textContent(v) { this._text = String(v); this.children = []; }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  replaceChildren(...c) { this.children = c; this._text = ''; }
  setAttribute(k, v) {}
  addEventListener(ev, fn) { (this.listeners[ev] = this.listeners[ev] || []).push(fn); }
}
const ids = {};
const root = input.html;
global.document = {
  createElement: () => new El(),
  getElementById: id => {
    if (!ids[id]) {
      ids[id] = new El();
      const m = root.match(new RegExp('<button id="' + id + '"([^>]*)>'));
      if (m && /\bdisabled\b/.test(m[1])) ids[id].disabled = true;
      const d = root.match(new RegExp('<div class="live" id="' + id + '">([^<]*)</div>'));
      if (d) ids[id].textContent = d[1];
    }
    return ids[id];
  }
};
let requests = [];
global.fetch = (url, opts) => {
  requests.push(url);
  return Promise.resolve({json: () => Promise.resolve(input.payload)});
};
(async () => {
  eval(input.script);
  for (const id of input.actions) {
    for (const fn of (document.getElementById(id).listeners.click || [])) fn({});
    await new Promise(r => setTimeout(r, 10));
  }
  const out = {};
  for (const id of ['lora_launch','rl_launch','lora_backend','rl_backend','lora_out','rl_out','mon_out']) {
    const e = document.getElementById(id);
    out[id] = {disabled: e.disabled, text: e.textContent};
  }
  console.log(JSON.stringify({out, requests, violations}));
})().catch(e => { console.error(e); process.exit(1); });
"""
        out = subprocess.run([node, "-e", harness],
                             input=json.dumps({"html": page, "script": script, "payload": payload, "actions": actions}),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        res = json.loads(out.stdout)
        self.assertEqual(res["violations"], [])
        return res

    def test_initial_page_disables_missing_backends(self):
        st, _, body = self.req("GET", "/")
        self.assertEqual(st, 200)
        page = body.decode("ascii")
        self.assertIn('<button id="lora_launch" disabled>', page)
        self.assertIn('<button id="rl_launch" disabled>', page)
        self.assertIn("python/train/lora_finetune.py", page)
        evil = '<img src=x onerror=alert(1)>'
        app = ta.TrainerApp(self.ws, self.runs, launcher=self.launcher,
                            beamng_detector=lambda: False, backend_checker=lambda k, a: evil)
        page = ta.build_trainer_html(app)
        self.assertNotIn(evil, page)
        self.assertIn("&lt;img src=x onerror=alert(1)&gt;", page)
        self.put("python/train/lora_finetune.py")
        self.supervisor(self.RL_FLAGS)
        _, _, body = self.req("GET", "/")
        self.assertNotIn('<button id="lora_launch" disabled>', body.decode("ascii"))
        self.assertNotIn('<button id="rl_launch" disabled>', body.decode("ascii"))

    def test_browser_updates_launch_buttons_and_resume(self):
        evil = "<img src=x onerror=alert(1)>"
        missing = dict(self.app.lora_preview(self.lora()), backend_ready=False, backend_reason=evil,
                       resume_available=False, resume_unavailable_reason=evil, resume_command=["python", "runner"])
        page = ta.build_trainer_html()
        res = self.run_page(page, missing, ["lora_preview", "rl_preview", "mon_load", "lora_launch", "rl_launch"])
        for kind in ("lora", "rl"):
            self.assertTrue(res["out"][kind + "_launch"]["disabled"])
            self.assertIn(evil, res["out"][kind + "_backend"]["text"])
        self.assertNotIn("/api/lora/launch", res["requests"])
        self.assertNotIn("/api/rl/launch", res["requests"])
        self.assertIn("resume: unavailable", res["out"]["mon_out"]["text"])
        self.assertIn(evil, res["out"]["mon_out"]["text"])

        self.put("python/train/lora_finetune.py")
        self.put("scripts/unattended_train_runner.py")
        self.supervisor(self.RL_FLAGS)
        # Start from a server-rendered disabled page, then preview a ready backend.
        (self.backend / "python/train/lora_finetune.py").unlink()
        _, _, body = self.req("GET", "/")
        ready = dict(self.app.rl_preview(self.rl()))
        (self.runs / "r").mkdir()
        ready.update(self.app.monitor_run({"run": "r"}))
        self.assertTrue(ready["backend_ready"])
        res = self.run_page(body.decode("ascii"), ready, ["lora_preview", "rl_preview", "mon_load"])
        for kind in ("lora", "rl"):
            self.assertFalse(res["out"][kind + "_launch"]["disabled"])
            self.assertEqual(res["out"][kind + "_backend"]["text"], "")
        self.assertIn("resume: ", res["out"]["mon_out"]["text"])
        self.assertNotIn("unavailable", res["out"]["mon_out"]["text"])

        error = {"ok": False, "error": "backend_missing", "detail": evil}
        res = self.run_page(page, error, ["lora_launch", "rl_launch"])
        for kind in ("lora", "rl"):
            self.assertTrue(res["out"][kind + "_launch"]["disabled"])
            self.assertIn(evil, res["out"][kind + "_backend"]["text"])
            self.assertIn(evil, res["out"][kind + "_out"]["text"])



class TestEntryPointParser(ServerBase):
    RL_FLAGS = TestBackendAvailability.RL_FLAGS

    def setUp(self) -> None:
        super().setUp()
        from unittest import mock
        self.backend = self.tmp / "backend"
        self.backend.mkdir()
        patcher = mock.patch.object(ta, "BACKEND_ROOT", self.backend)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app.backend_checker = ta.default_backend_checker


    def put(self, rel: str, text: str = "") -> Path:
        return TestBackendAvailability.put(self, rel, text)

    def declarations(self, owner="ap", indent=""):
        lines = []
        for flag in self.RL_FLAGS:
            action = ", action='store_true'" if flag in ("--continuous-recording", "--auto-labeler") else ""
            lines.append(indent + f"{owner}.add_argument({flag!r}{action})")
        return "\n".join(lines) + "\n"

    def script(self, body: str) -> str:
        return "import argparse\nap = argparse.ArgumentParser()\n" + body + "ap.parse_args()\n"

    def entry(self, body: str, main_body: str = "    args = build_parser().parse_args()\n") -> str:
        return (
            "import argparse\n"
            "def build_parser():\n"
            "    ap = argparse.ArgumentParser()\n"
            + body
            + "    return ap\n"
            "def main():\n"
            + main_body
            + "if __name__ == '__main__':\n"
            "    main()\n"
        )

    def check_blocked(self, source: str) -> None:
        self.put("python/run_vision.py", source)
        payload = self.rl(continuous_recording=True, auto_labeler=True)
        st, preview = self.jreq("POST", "/api/rl/preview", payload)
        self.assertEqual(st, 200, preview)
        self.assertIs(preview["backend_ready"], False, source)
        self.assertIn("python/run_vision.py", preview["backend_reason"])
        with mock_popen() as popen:
            st, body = self.jreq("POST", "/api/rl/launch", dict(payload, dry_run=False))
        self.assertEqual(st, 409, (source, body))
        self.assertIs(body["ok"], False)
        self.assertEqual(body["error"], "backend_missing")
        self.assertEqual(self.launcher.calls, [])
        popen.assert_not_called()
        self.assertEqual(self.app._jobs, {})

    def check_ready(self, source: str, parse: bool = True) -> None:
        path = self.put("python/run_vision.py", source)
        payload = self.rl(continuous_recording=True, auto_labeler=True)
        st, preview = self.jreq("POST", "/api/rl/preview", payload)
        self.assertEqual(st, 200, preview)
        self.assertIs(preview["backend_ready"], True, (source, preview))
        self.assertIsNone(preview["backend_reason"])
        if parse:
            argv = _supervisor_args(preview)
            cp = subprocess.run([sys.executable, str(path)] + argv, capture_output=True, timeout=30)
            self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertEqual(self.launcher.calls, [])

    def test_subparser_only_flags_block_launch(self):
        self.check_blocked(self.script(
            "subs = ap.add_subparsers(dest='cmd')\n"
            "sub = subs.add_parser('train')\n"
            + self.declarations("sub")
        ))

    def test_subparser_only_flags_in_entry_function_block_launch(self):
        self.check_blocked(self.entry(
            "    subs = ap.add_subparsers(dest='cmd')\n"
            "    sub = subs.add_parser('train')\n"
            + self.declarations("sub", "    ")
        ))

    def test_dead_if_false_flags_block_launch(self):
        self.check_blocked(self.script("if False:\n" + self.declarations(indent="    ")))

    def test_dead_else_flags_block_launch(self):
        self.check_blocked(self.entry(
            "    if True:\n"
            "        pass\n"
            "    else:\n"
            + self.declarations(indent="        ")
        ))

    def test_uncalled_function_flags_block_launch(self):
        self.check_blocked(self.script(
            "def unused():\n" + self.declarations(indent="    ")
        ))

    def test_uncalled_parser_builder_blocks_launch(self):
        self.check_blocked(self.script(
            "def unused():\n"
            "    other = argparse.ArgumentParser()\n"
            + self.declarations("other", "    ")
            + "    return other\n"
        ))

    def test_ambiguous_or_unused_parser_flags_block_launch(self):
        d = self.declarations()
        inner = self.declarations(indent="    ")
        cases = {
            "different parser": self.script("other = argparse.ArgumentParser()\n" + self.declarations("other")),
            "after parsing": "import argparse\nap = argparse.ArgumentParser()\nap.parse_args()\n" + d,
            "unknown condition": self.script("if enabled:\n" + self.declarations(indent="    ")),
            "loop": self.script("for _ in []:\n" + self.declarations(indent="    ")),
            "never parsed": "import argparse\nap = argparse.ArgumentParser()\n" + d,
            "missing entry guard": self.entry(inner).replace("if __name__ == '__main__':\n    main()\n", ""),
            "wrong entry guard": self.entry(inner).replace("if __name__ == '__main__':", "if __name__ != '__main__':"),
            "return before declarations": self.entry("    return ap\n" + inner),
            "built but wrong parser returned": self.entry(inner).replace(
                "    return ap\n", "    return argparse.ArgumentParser()\n"),
            "entry function replaced": self.entry(inner).replace(
                "if __name__ == '__main__':", "main = other\nif __name__ == '__main__':"),
            "builder replaced": self.entry(inner).replace(
                "def main():", "build_parser = other\ndef main():"),
            "decorated builder": self.entry(inner).replace("def build_parser():", "@decorate\ndef build_parser():"),
            "fake argparse": self.script(d).replace("import argparse", "import fake as argparse"),
            "parser rebound conditionally": self.entry("    if enabled:\n        ap = other\n" + inner),
            "unknown mutation": self.script(d + "mutate(ap)\n"),
            "removed actions": self.script(d + "ap._actions.clear()\n"),
            "explicit different arguments": (
                "import argparse\nap = argparse.ArgumentParser()\n" + d + "ap.parse_args(['-other'])\n"),
            "module exits first": "import argparse\nraise SystemExit(0)\nap = argparse.ArgumentParser()\n" + d + "ap.parse_args()\n",
            "module sys exit first": "import sys, argparse\nsys.exit(0)\nap = argparse.ArgumentParser()\n" + d + "ap.parse_args()\n",
            "recursive builder": self.entry(inner, "    args = build_parser().parse_args()\n").replace(
                "    ap = argparse.ArgumentParser()\n",
                "    return build_parser()\n"),
            "argument unpacking": self.script("ap.add_argument(**{'x': 1})\n"),
            "custom prefix": self.script(d).replace("ArgumentParser()", "ArgumentParser(prefix_chars='+')"),
            "dynamic constructor": self.script(d).replace("ArgumentParser()", "ArgumentParser(**options)"),
        }
        for name, source in cases.items():
            with self.subTest(name=name):
                try:
                    self.check_blocked(source)
                finally:
                    self.launcher.calls.clear()
                    self.app._jobs.clear()

    def test_main_parser_flags_are_ready_and_launch(self):
        source = self.entry(self.declarations(indent="    "))
        self.check_ready(source)
        st, body = self.jreq("POST", "/api/rl/launch",
                             self.rl(dry_run=False, continuous_recording=True, auto_labeler=True))
        self.assertEqual(st, 200, body)
        self.assertIs(body["launched"], True)
        self.assertEqual(len(self.launcher.calls), 2)
        self.assertIn("python.run_vision", self.launcher.calls[1])

    def test_supported_parser_layouts_are_ready(self):
        d = self.declarations()
        actual = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8-sig")
        marker = "    return ap\n"
        tree = ast.parse(actual)
        builder = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "build_parser")
        lines = actual.splitlines(keepends=True)
        ret = builder.body[-1]
        self.assertIsInstance(ret, ast.Return)
        lines.insert(ret.lineno - 1, self.declarations(indent="    "))
        actual_with_flags = "".join(lines)
        self.assertIn(marker, actual_with_flags)
        cases = {
            "module level": self.script(d),
            "direct main": (
                "import argparse\ndef main():\n    ap = argparse.ArgumentParser()\n"
                + self.declarations(indent="    ") + "    return ap.parse_args()\n"
                "if __name__ == '__main__':\n    main()\n"),
            "alias imports": self.script(d).replace("import argparse", "import argparse as cli")
                .replace("argparse.ArgumentParser", "cli.ArgumentParser"),
            "from import": self.script(d).replace("import argparse", "from argparse import ArgumentParser")
                .replace("argparse.ArgumentParser", "ArgumentParser"),
            "parser alias": self.entry("    alias = ap\n" + self.declarations("alias", "    ")),
            "argument group": self.entry(
                "    group = ap.add_argument_group('rl')\n" + self.declarations("group", "    ")),
            "passed to helper": (
                "import argparse\n"
                "def add_rl(parser):\n" + self.declarations("parser", "    ")
                + "def main():\n    ap = argparse.ArgumentParser()\n    add_rl(ap)\n    ap.parse_args()\n"
                "if __name__ == '__main__':\n    main()\n"),
            "true branch": self.script("if True:\n" + self.declarations(indent="    ")),
            "false branch else": self.script(
                "if False:\n    pass\nelse:\n" + self.declarations(indent="    ")),
            "exit wrapper": self.entry(self.declarations(indent="    ")).replace(
                "    main()\n", "    raise SystemExit(main())\n"),
            "sys exit wrapper": "import sys\n" + self.entry(self.declarations(indent="    ")).replace(
                "    main()\n", "    sys.exit(main())\n"),
            "subparser plus main flags": self.script(
                d + "subs = ap.add_subparsers(dest='cmd', required=False)\n"
                "sub = subs.add_parser('train')\nsub.add_argument('--training-only')\n"),
        }
        for name, source in cases.items():
            with self.subTest(name=name):
                self.check_ready(source)
        with self.subTest(name="actual supervisor with flags"):
            self.put("python/train/model_size.py",
                     (ROOT / "python/train/model_size.py").read_text(encoding="utf-8-sig"))
            self.check_ready(actual_with_flags, parse=False)

    def test_imported_helper_on_main_parser(self):
        helper = (
            "def add_rl(parser):\n" + self.declarations("parser", "    ")
        )
        source = self.entry(
            "    from python.train.rl_args import add_rl\n    add_rl(ap)\n")
        self.put("python/train/rl_args.py", helper)
        self.check_ready(source, parse=False)
        self.put("python/train/rl_args.py",
                 "def add_rl(parser):\n    if False:\n" + self.declarations("parser", "        "))
        self.assertIs(self.app.rl_preview(self.rl())["backend_ready"], False)


def _supervisor_args(preview):
    argv = next(c["argv"] for c in preview["commands"] if c["name"] == "supervisor")
    return argv[3:]


class TestBackendRootAndCliDefaults(ServerBase):
    def test_unpatched_backend_root_is_repository_root(self):
        from unittest import mock
        self.assertEqual(ta.BACKEND_ROOT, ROOT)
        self.assertTrue((ta.BACKEND_ROOT / "python" / "run_vision.py").is_file())
        argv = [sys.executable, "-m", "python.run_vision", "--viz", "x", "--r2-definitely-missing-flag", "x"]
        seen = []
        original = Path.read_text

        def record(path, *args, **kwargs):
            seen.append(path)
            return original(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", record):
            result = ta.default_backend_checker("rl", argv)
        self.assertEqual(seen, [ROOT / "python" / "run_vision.py",
                                ROOT / "python" / "train" / "model_size.py"])
        self.assertEqual(result, "python/run_vision.py: missing flags: --r2-definitely-missing-flag")

    def test_attach_only_response_includes_backend_status(self):
        from unittest import mock
        self.app.backend_checker = ta.default_backend_checker
        backend = self.tmp / "attach-backend"
        (backend / "python").mkdir(parents=True)
        flags = TestBackendAvailability.RL_FLAGS
        ready_source = "import argparse\nap = argparse.ArgumentParser()\n"
        ready_source += "".join(f"ap.add_argument({flag!r})\n" for flag in flags)
        ready_source += "ap.parse_args()\n"
        self.live = True
        with mock.patch.object(ta, "BACKEND_ROOT", backend):
            for ready in (False, True):
                (backend / "python" / "run_vision.py").write_text(
                    ready_source if ready else "import argparse\nap = argparse.ArgumentParser()\nap.parse_args()\n",
                    encoding="utf-8")
                with self.subTest(ready=ready), mock_popen() as popen:
                    st, body = self.jreq("POST", "/api/rl/launch", self.rl(dry_run=False))
                    self.assertEqual(st, 200, body)
                    self.assertIs(body["attach_only"], True)
                    self.assertIs(body["launched"], False)
                    self.assertIn("backend_ready", body)
                    self.assertIn("backend_reason", body)
                    self.assertIs(body["backend_ready"], ready)
                    if ready:
                        self.assertIsNone(body["backend_reason"])
                    else:
                        self.assertIn("missing flags: --map", body["backend_reason"])
                    self.assertEqual(self.launcher.calls, [])
                    popen.assert_not_called()


class TestCliDefaultHost(unittest.TestCase):
    def test_cli_default_host_is_loopback(self):
        import importlib.util
        from unittest import mock
        spec = importlib.util.spec_from_file_location("gvd_trainer_ui_defaults", CLI_SRC_PATH)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        args = cli.build_parser().parse_args([])
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(ta.validate_bind_host(args.host), "127.0.0.1")
        with tempfile.TemporaryDirectory(prefix="gvd_trainer_cli_") as tmp:
            with mock.patch.object(ta, "TrainerServer") as server, mock.patch("builtins.print"):
                server.return_value.base_url = "http://127.0.0.1:8770"
                rc = cli.main(["--port", "0", "--workspace-root", tmp, "--runs-root", tmp])
        self.assertEqual(rc, 0)
        server.assert_called_once()
        self.assertEqual(server.call_args.kwargs["host"], "127.0.0.1")

def mock_popen():
    from unittest import mock
    return mock.patch.object(ta.subprocess, "Popen")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=1).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
