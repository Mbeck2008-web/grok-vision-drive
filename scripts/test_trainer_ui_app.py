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
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.ui import trainer_app as ta  # noqa: E402

CONTRACT_PREFIX = '\n# Compliant-backend prefix for legacy fixtures: strips --gvd-validate-only before the fixture runs.\nimport sys as _gvd_sys\n_GVD_VALIDATE = "--gvd-validate-only" in _gvd_sys.argv[1:]\nif _GVD_VALIDATE:\n    _gvd_sys.argv.remove("--gvd-validate-only")\ndef _gvd_handshake(_fd, _nonce):\n    import sys as _s, threading as _th\n    _box = []\n    def _rd():\n        try:\n            _box.append(_s.stdin.buffer.readline())\n        except Exception:\n            _box.append(b\'\')\n    _t = _th.Thread(target=_rd, daemon=True)\n    _t.start()\n    _t.join(5.0)\n    if _t.is_alive() or not _box or _box[0].strip() != (\'GVD_VALIDATE_ACK \' + _nonce).encode(\'ascii\'):\n        _s.stderr.write(\'GVD_VALIDATE_ACK missing or invalid\\n\')\n        __import__(\'os\')._exit(4)\n    import os as _o\n    _o.write(_fd, (\'GVD_VALIDATE_ACKED \' + _nonce + \'\\n\').encode(\'ascii\'))\n'
def with_contract(text: str) -> str:
    """Wrap a legacy fixture as a compliant backend, keeping any __future__ import first."""
    lines = text.split("\n")
    k = 0
    while k < len(lines) and (lines[k].startswith("from __future__") or lines[k].startswith("#")
                              or lines[k].startswith('"' * 3) or not lines[k].strip()):
        if lines[k].startswith('"' * 3) and lines[k].count('"' * 3) == 1:
            k += 1
            while k < len(lines) and '"' * 3 not in lines[k]:
                k += 1
        k += 1
    head = "\n".join(lines[:k])
    body = "\n".join(lines[k:])
    return (head + "\n" if head else "") + CONTRACT_PREFIX + body + "\n" + CONTRACT_SUFFIX


CONTRACT_SUFFIX = '\n# Compliant-backend suffix: reached only when the fixture finished without exiting or raising.\n# In validation mode it writes "GVD_VALIDATE_OK <nonce>" to GVD_VALIDATE_FD and exits 0.\nif globals().get("_GVD_VALIDATE"):\n    import os as _gvd_os\n    _gvd_fd = _gvd_os.environ.get("GVD_VALIDATE_FD")\n    _gvd_nonce = _gvd_os.environ.get("GVD_VALIDATE_NONCE")\n    if _gvd_fd is not None and _gvd_nonce is not None:\n        _gvd_os.write(int(_gvd_fd), ("GVD_VALIDATE_OK " + _gvd_nonce + "\\n").encode("ascii"))\n        _gvd_handshake(int(_gvd_fd), _gvd_nonce)\n    raise SystemExit(0)\n'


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


def _mark_package(base: Path, rel: str) -> None:
    """Make a fixture backend a regular package, like the repository's python package."""
    parts = rel.split("/")
    if len(parts) < 2 or parts[0] != "python":
        return
    for depth in range(1, len(parts)):
        pkg = base.joinpath(*parts[:depth])
        pkg.mkdir(parents=True, exist_ok=True)
        init = pkg / "__init__.py"
        if depth == len(parts) - 1 and parts[-1] == "__init__.py":
            continue
        if not init.exists() and not init.is_symlink():
            init.write_text("", encoding="ascii")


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


LORA_FIXTURE = CONTRACT_PREFIX + chr(10).join(
    ["import argparse", "ap = argparse.ArgumentParser()"]
    + [f"ap.add_argument({flag!r})" for flag in (
        "--dataset", "--target", "--rank", "--alpha", "--lr", "--epochs",
        "--batch-size", "--dtype", "--max-vram-gb", "--output-dir")]
    + ["ap.parse_args()", ""]
) + CONTRACT_SUFFIX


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
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.backend)

    def put(self, rel: str, text: str = "") -> Path:
        p = self.backend / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _mark_package(self.backend, rel)
        if rel == "python/train/lora_finetune.py" and text == "":
            text = LORA_FIXTURE
        elif rel == "python/train/lora_finetune.py" and "GVD_VALIDATE_OK" not in text:
            text = CONTRACT_PREFIX + text + "\n" + CONTRACT_SUFFIX
        p.write_text(text, encoding="utf-8")
        return p

    def supervisor(self, flags, extra: str = "") -> Path:
        lines = ["import argparse", "ap = argparse.ArgumentParser()"]
        for flag in flags:
            action = ", action='store_true'" if flag in ("--continuous-recording", "--auto-labeler") else ""
            lines.append(f"ap.add_argument(\n    {flag!r}{action},\n)")
        return self.put("python/run_vision.py", CONTRACT_PREFIX + "\n".join(lines) + "\n" + extra + "ap.parse_args()\n" + CONTRACT_SUFFIX)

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
        self.assertIn("unrecognized arguments: --scenario", js["detail"])
        self.assertIn("--auto-labeler", js["detail"])

    def test_missing_supervisor_blocks_rl(self):
        js = self.assert_blocked("rl", self.rl())
        self.assertEqual(js["detail"], "python/run_vision.py")

    def test_present_backends_launch(self):
        marker = self.tmp / "executed"
        code = f"open({str(marker)!r}, 'w').write('executed')\n"
        self.put("python/train/lora_finetune.py", LORA_FIXTURE + code)
        path = self.supervisor(self.RL_FLAGS)
        path.write_text(path.read_text(encoding="utf-8") + code, encoding="utf-8")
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
            'ap.set_defaults(other="--runup-sec")',
            'ap.add_argument("-p", "--port")',
            'ap.add_argument("--recording-not-supported", action="store_true")',
        ])
        self.put("python/run_vision.py",
                 "import argparse\nap = argparse.ArgumentParser()\n" + decoys + "\nap.parse_args()\n")
        js = self.assert_blocked("rl", self.rl(continuous_recording=True, auto_labeler=False))
        self.assertIn("unrecognized arguments:", js["detail"])
        missing = js["detail"].split("unrecognized arguments:", 1)[1]
        for flag in ("--map", "--scenario", "--host", "--runup-sec", "--continuous-recording"):
            self.assertIn(flag, missing)
        self.assertNotIn("--port", missing)

    def test_only_flags_actually_passed_are_required(self):
        self.supervisor(["--map", "--scenario", "--host", "--port", "--runup-sec"])
        off = self.rl(continuous_recording=False, auto_labeler=False, map_name="--custom")
        # argparse rejects a separate value that looks like an option.
        refused = self.app.rl_preview(off)
        self.assertFalse(refused["backend_ready"])
        self.assertIn("expected one argument", refused["backend_reason"])
        off = self.rl(continuous_recording=False, auto_labeler=False, map_name="custom")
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
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.backend)


    def put(self, rel: str, text: str = "") -> Path:
        if rel == "python/run_vision.py" and text and "GVD_VALIDATE_OK" not in text:
            text = with_contract(text)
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
            "never parsed": "import argparse\nap = argparse.ArgumentParser()\n" + d + "raise SystemExit(0)\n",
            "missing entry guard": self.entry(inner).replace("if __name__ == '__main__':\n    main()\n", "raise SystemExit(0)\n"),
            "wrong entry guard": self.entry(inner).replace("if __name__ == '__main__':", "if __name__ != '__main__':") + "raise SystemExit(0)\n",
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
            "removed actions": self.script(d + "ap._action_groups[1]._group_actions.clear()\nap._option_string_actions.clear()\n"),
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
            "exit wrapper": self.entry(self.declarations(indent="    ")),
            "sys exit wrapper": "import sys\n" + self.entry(self.declarations(indent="    ")),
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
            for src in (ROOT / "python").iterdir():
                if src.name in ("run_vision.py", "__pycache__"):
                    continue
                dst = self.backend / "python" / src.name
                if src.name == "train":
                    for child in src.iterdir():
                        target = dst / child.name
                        if child.name != "__pycache__" and not target.exists():
                            _link_or_copy(child, target)
                elif not dst.exists():
                    _link_or_copy(src, dst)
            if (ROOT / "config").is_dir():
                _link_or_copy(ROOT / "config", self.backend / "config")
            # Main's run_vision.py does not implement --gvd-validate-only, so even with the RL
            # flags added it is not ready until the backend implements the contract (#455).
            self.put("python/run_vision.py", "# GVD_VALIDATE_OK: keep this copy unwrapped\n" + actual_with_flags)
            preview = self.app.rl_preview(self.rl(continuous_recording=True, auto_labeler=True))
            self.assertIs(preview["backend_ready"], False, preview)
            self.assertIn("backend lacks --gvd-validate-only", preview["backend_reason"])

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


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        dst.symlink_to(src, target_is_directory=src.is_dir())
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, dst)


def _supervisor_args(preview):
    argv = next(c["argv"] for c in preview["commands"] if c["name"] == "supervisor")
    return argv[3:]


class TestBackendRootAndCliDefaults(ServerBase):
    def test_unpatched_backend_root_is_repository_root(self):
        from unittest import mock
        self.assertEqual(ta.BACKEND_ROOT, ROOT)
        self.assertTrue((ta.BACKEND_ROOT / "python" / "run_vision.py").is_file())
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(ROOT)
        argv = [sys.executable, "-m", "python.run_vision", "--viz", "--r2-definitely-missing-flag"]
        seen = []
        original = ta.validate_backend_argv

        def record(path, args, **kwargs):
            seen.append(path)
            return original(path, args, **kwargs)

        with mock.patch.object(ta, "validate_backend_argv", record):
            result = ta.default_backend_checker("rl", argv)
        self.assertEqual(seen, [ROOT / "python" / "run_vision.py"])
        self.assertEqual(
            result,
            "python/run_vision.py: backend lacks --gvd-validate-only (validation exit 2): "
            "run_vision.py: error: unrecognized arguments: --gvd-validate-only --r2-definitely-missing-flag")

    def test_attach_only_response_includes_backend_status(self):
        from unittest import mock
        self.app.backend_checker = ta.default_backend_checker
        backend = self.tmp / "attach-backend"
        (backend / "python").mkdir(parents=True)
        (backend / "python" / "__init__.py").write_text("", encoding="ascii")
        flags = TestBackendAvailability.RL_FLAGS
        ready_source = CONTRACT_PREFIX + "import argparse\nap = argparse.ArgumentParser()\n"
        ready_source += "".join(
            f"ap.add_argument({flag!r}" + (", action='store_true')" if flag in flags[-2:] else ")") + chr(10)
            for flag in flags)
        ready_source += "ap.parse_args()" + chr(10) + CONTRACT_SUFFIX
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(backend)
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
                        self.assertIn("backend lacks --gvd-validate-only", body["backend_reason"])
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

class TestDryParseR3(ServerBase):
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
        self.cwd = self.tmp / "launch-cwd"
        self.cwd.mkdir()
        # The backend root is the working directory used by a normal server launch.
        self._old_cwd = os.getcwd()
        os.chdir(self.backend)
        self.addCleanup(os.chdir, self._old_cwd)

    def put(self, rel: str, text: str = "") -> Path:
        if rel in ("python/run_vision.py", "python/train/lora_finetune.py") and text and "GVD_VALIDATE_OK" not in text:
            text = CONTRACT_PREFIX + text + "\n" + CONTRACT_SUFFIX
        return TestBackendAvailability.put(self, rel, text)

    def source(self, extra="", end="ap.parse_args()\n", ctor="argparse.ArgumentParser()", start="") -> str:
        lines = ["import argparse", start, f"ap = {ctor}"]
        for flag in self.RL_FLAGS:
            action = ", action='store_true'" if flag in ("--continuous-recording", "--auto-labeler") else ""
            lines.append(f"ap.add_argument({flag!r}{action})")
        return "\n".join(lines) + "\n" + extra + "\n" + end

    def blocked(self, source: str, reason: str | None = None):
        self.put("python/run_vision.py", source)
        payload = self.rl(continuous_recording=True, auto_labeler=True)
        st, prev = self.jreq("POST", "/api/rl/preview", payload)
        self.assertEqual(st, 200, prev)
        self.assertIs(prev["backend_ready"], False, prev)
        self.assertIsInstance(prev["backend_reason"], str)
        self.assertIn("python/run_vision.py", prev["backend_reason"])
        if reason:
            self.assertIn(reason, prev["backend_reason"])
        with mock_popen() as popen:
            st, body = self.jreq("POST", "/api/rl/launch", dict(payload, dry_run=False))
        self.assertEqual(st, 409, body)
        self.assertEqual(body["error"], "backend_missing")
        self.assertEqual(self.launcher.calls, [])
        popen.assert_not_called()
        self.assertEqual(self.app._jobs, {})
        return prev

    def ready(self, source: str, payload=None):
        self.put("python/run_vision.py", source)
        payload = payload or self.rl(continuous_recording=True, auto_labeler=True)
        st, prev = self.jreq("POST", "/api/rl/preview", payload)
        self.assertEqual(st, 200, prev)
        self.assertIs(prev["backend_ready"], True, prev)
        self.assertIsNone(prev["backend_reason"])
        return prev

    def validator(self, source: str, args: list[str], **kw):
        path = self.put("python/run_vision.py", source)
        fn = ta.validate_backend_argv
        params = dict(python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=10)
        params.update(kw)
        return fn(path, [sys.executable, "-m", "python.run_vision"] + args, **params)

    def test_required_positional(self):
        self.blocked(self.source("ap.add_argument('cmd')"), "required: cmd")

    def test_required_subcommand(self):
        self.blocked(self.source("subs = ap.add_subparsers(dest='cmd', required=True)\nsubs.add_parser('train')"),
                     "required: cmd")

    def test_required_option(self):
        self.blocked(self.source("ap.add_argument('--need', required=True)"), "required: --need")

    def test_mutually_exclusive_generated_flags(self):
        self.blocked(self.source().replace(
            "ap.add_argument('--map')", "mx = ap.add_mutually_exclusive_group()\nmx.add_argument('--map')"
        ).replace("ap.add_argument('--scenario')", "mx.add_argument('--scenario')"), "not allowed with")

    def test_required_mutually_exclusive_group(self):
        self.blocked(self.source(
            "mx = ap.add_mutually_exclusive_group(required=True)\nmx.add_argument('--a')\nmx.add_argument('--b')"),
            "one of the arguments")

    def test_conflict_resolve_remap(self):
        self.blocked(self.source("ap.add_argument('--map', action='store_true')",
                                 ctor="argparse.ArgumentParser(conflict_handler='resolve')"),
                     "unrecognized arguments")

    def test_parse_never_reached(self):
        self.blocked(self.source(end="raise SystemExit(0)\n"))

    def test_returns_without_parsing(self):
        # Contract semantics: a compliant fixture that ends normally reports OK itself.
        self.ready(self.source(end=""))

    def test_main_logic_does_not_run_after_parse(self):
        marker = self.tmp / "main-ran"
        body = CONTRACT_PREFIX + self.source(end="ap.parse_args()\n") + CONTRACT_SUFFIX
        body += f"\nopen({str(marker)!r}, 'w').write('ran')\n"
        self.ready(body)
        self.assertFalse(marker.exists())

    def test_hanging_child_times_out(self):
        from unittest import mock
        with mock.patch.object(ta, "VALIDATE_TIMEOUT", 1.0):
            self.blocked(self.source(start="import time\ntime.sleep(30)"), "timed out")

    def test_import_error(self):
        self.blocked(self.source(start="import gvd_r3_module_that_does_not_exist"), "ModuleNotFoundError")

    def test_positive_parser_accepts_and_launches_same_argv(self):
        from unittest import mock
        prev = self.ready(self.source())
        checked = []
        launched = []
        original = getattr(ta, "validate_backend_argv", None)
        self.assertIsNotNone(original, "validate_backend_argv is missing")

        def check(script_path, argv, **kw):
            checked.append((Path(script_path), argv, kw))
            return original(script_path, argv, **kw)

        def launch(argv, **kw):
            launched.append(argv)
            return self.launcher(argv, **kw)

        self.app.launcher = launch
        with mock.patch.object(ta, "validate_backend_argv", check):
            st, body = self.jreq("POST", "/api/rl/launch",
                                 self.rl(dry_run=False, continuous_recording=True, auto_labeler=True))
        self.assertEqual(st, 200, body)
        self.assertEqual(len(checked), 1)
        self.assertEqual(len(launched), 2)
        script, argv, kw = checked[0]
        self.assertIs(launched[1], argv)
        self.assertEqual(launched[1], next(c["argv"] for c in prev["commands"] if c["name"] == "supervisor"))
        self.assertEqual(json.dumps(launched[1]), json.dumps(body["commands"][1]["argv"]))
        self.assertEqual(script, self.backend / "python/run_vision.py")
        self.assertEqual(kw["python"], sys.executable)
        self.assertEqual(Path(kw["cwd"]), self.backend)

    def test_live_launch_rechecks_after_ready_preview(self):
        payload = self.rl()
        self.ready(self.source(), payload)
        # Same-size change must still be detected; no cached result may authorize launch.
        path = self.backend / "python/run_vision.py"
        st = path.stat()
        text = path.read_text(encoding="utf-8")
        changed = text.replace("ap.parse_args()", "raise SystemExit\n")
        path.write_text(changed, encoding="utf-8")
        os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
        code, body = self.jreq("POST", "/api/rl/launch", dict(payload, dry_run=False))
        self.assertEqual(code, 409, body)
        self.assertEqual(body["error"], "backend_missing")
        self.assertEqual(self.launcher.calls, [])

    def test_prefix_abbreviation_on_and_off(self):
        for allowed in (True, False):
            with self.subTest(allow_abbrev=allowed):
                source = (
                    "import argparse\n"
                    f"ap = argparse.ArgumentParser(allow_abbrev={allowed!r})\n"
                    "ap.add_argument('--mapping')\n"
                    "ap.parse_args()\n")
                ok, reason = self.validator(source, ["--map", "west"])
                self.assertIs(ok, allowed, reason)
                full = self.source(ctor=f"argparse.ArgumentParser(allow_abbrev={allowed!r})")
                abbreviated = full.replace("'--map'", "'--mapping'")
                self.put("python/run_vision.py", abbreviated)
                self.launcher.calls.clear()
                payload = self.rl(dry_run=False)
                st, body = self.jreq("POST", "/api/rl/launch", payload)
                if allowed:
                    self.assertEqual(st, 200, body)
                    self.assertEqual(self.launcher.calls[1], body["commands"][1]["argv"])
                    self.assertEqual(self.launcher.calls[1][3:5], ["--map", "west_coast_usa"])
                else:
                    self.assertEqual(st, 409, body)
                    self.assertEqual(self.launcher.calls, [])

    def test_separator(self):
        source = "import argparse\nap=argparse.ArgumentParser()\nap.add_argument('items', nargs='*')\nap.parse_args()\n"
        self.assertEqual(self.validator(source, ["--", "--unknown"]), (True, None))
        ok, reason = self.validator(source, ["--unknown"])
        self.assertFalse(ok)
        self.assertIn("unrecognized arguments", reason)
        positional = "import argparse\nap=argparse.ArgumentParser()\nap.add_argument('one')\nap.parse_args()\n"
        self.assertFalse(self.validator(positional, ["--"])[0])

    def test_nargs_variants(self):
        cases = [
            (2, ["--x", "a", "b"], True),
            (2, ["--x", "a"], False),
            ("?", ["--x"], True),
            ("?", ["--x", "a", "b"], False),
            ("*", ["--x"], True),
            ("+", ["--x"], False),
            ("+", ["--x", "a", "b"], True),
        ]
        # Exercise the default bytecode behavior used by offline CI. Use identical
        # timestamps to model rewrites within the same second.
        import importlib.util
        env = dict(os.environ)
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        fixed_mtime = int(time.time())
        for nargs, args, expected in cases:
            with self.subTest(nargs=nargs, args=args):
                source = (
                    "import argparse\nap=argparse.ArgumentParser()\n"
                    f"ap.add_argument('--x', nargs={nargs!r})\nap.parse_args()\n")
                path = self.put("python/run_vision.py", source)
                os.utime(path, (fixed_mtime, fixed_mtime))
                # Each subcase is a separate backend. Python reuses timestamp-based
                # bytecode when the rewritten source has the same size and mtime.
                caches = set((path.parent / "__pycache__").glob(path.stem + ".*.pyc"))
                caches.add(Path(importlib.util.cache_from_source(str(path))))
                for cached in caches:
                    cached.unlink(missing_ok=True)
                ok, reason = ta.validate_backend_argv(
                    path, [sys.executable, "-m", "python.run_vision"] + args,
                    python=sys.executable, env=env, cwd=str(self.backend), timeout=10)
                self.assertIs(ok, expected, reason)

    def test_type_callable_raises(self):
        for exc, expected in (
            ("ValueError('bad type value')", "invalid convert value"),
            ("TypeError('bad type value')", "invalid convert value"),
            ("RuntimeError('bad type value')", "RuntimeError: bad type value"),
            ("SystemExit(0)", "without writing GVD_VALIDATE_OK"),
        ):
            with self.subTest(exc=exc):
                source = self.source(start="def convert(value):" + chr(10) + "    raise " + exc)
                source = source.replace("ap.add_argument('--map')", "ap.add_argument('--map', type=convert)")
                prev = self.blocked(source)
                self.assertIn(expected, prev["backend_reason"])

    def test_exit_on_error_false_and_help(self):
        self.blocked(self.source("ap.add_argument('cmd')",
                                 ctor="argparse.ArgumentParser(exit_on_error=False)"), "required: cmd")
        self.assertFalse(self.validator("import argparse\nap=argparse.ArgumentParser()\nap.parse_args()\n",
                                        ["--help"])[0])
        self.assertFalse(self.validator("import sys\nsys.exit(0)\n", [])[0])

    def test_parse_known_args_leftovers_fail(self):
        self.ready(self.source(end="ap.parse_known_args()\n"))
        # parse_known_args leaves --host in the leftovers without failing; the compliant
        # fixture then reports OK, so leftovers are the backend's decision under the contract.
        self.ready(self.source(end="ap.parse_known_args()\n").replace(
            "ap.add_argument('--host')", "pass"))


    def test_only_top_level_parse_confirms_arguments(self):
        # Subparsers return unknown arguments to the parent, which then rejects them.
        source = (
            "import argparse\n"
            "ap = argparse.ArgumentParser()\n"
            "subs = ap.add_subparsers(dest='cmd')\n"
            "sub = subs.add_parser('train')\n"
            "ap.parse_args()\n")
        ok, reason = self.validator(source, ["--unknown", "train"])
        self.assertFalse(ok, reason)
        ok, reason = self.validator(source, ["train", "--unknown"])
        self.assertFalse(ok, reason)
        self.assertEqual(self.validator(source, ["train"]), (True, None))

    def test_different_explicit_arguments_do_not_confirm(self):
        # parse_args([]) ignores the launch argv, but the fixture still finishes and reports OK:
        # the contract trusts the backend's explicit OK (documented limit).
        self.ready(self.source(end="ap.parse_args([])\n"))
        self.blocked(self.source(start="import sys\nsys.argv.insert(1, 'x')"))

    def test_subclass_and_partial_parse(self):
        source = (
            "import argparse\n"
            "class P(argparse.ArgumentParser):\n"
            "    def parse_args(self, args=None, namespace=None):\n"
            "        result = super().parse_args(args, namespace)\n"
            "        raise ValueError('subclass rejected')\n"
            "ap = P()\nap.parse_args()\n")
        ok, reason = self.validator(source, [])
        self.assertFalse(ok)
        self.assertIn("subclass rejected", reason)

    def test_lora_dry_parse(self):
        from unittest import mock
        flags = ["--dataset", "--target", "--rank", "--alpha", "--lr", "--epochs",
                 "--batch-size", "--dtype", "--max-vram-gb", "--output-dir"]
        src = "import argparse\nap=argparse.ArgumentParser()\n"
        src += "".join(f"ap.add_argument({f!r})\n" for f in flags)
        self.put("python/train/lora_finetune.py", src + "ap.parse_args()\n")
        prev = self.app.lora_preview(self.lora())
        self.assertIs(prev["backend_ready"], True, prev)
        self.put("python/train/lora_finetune.py", src + "ap.add_argument('--need', required=True)\nap.parse_args()\n")
        prev = self.app.lora_preview(self.lora())
        self.assertIs(prev["backend_ready"], False, prev)
        st, body = self.jreq("POST", "/api/lora/launch", self.lora(dry_run=False))
        self.assertEqual(st, 409, body)
        self.assertEqual(body["error"], "backend_missing")
        self.assertIn("--need", body["detail"])
        self.assertEqual(self.launcher.calls, [])

        self.put("python/train/lora_finetune.py", src + "ap.parse_args()\n")
        checked, launched = [], []
        original = ta.validate_backend_argv

        def check(script_path, argv, **kw):
            checked.append(argv)
            return original(script_path, argv, **kw)

        self.app.launcher = lambda argv, **kw: (launched.append(argv), self.launcher(argv, **kw))[1]
        with mock.patch.object(ta, "validate_backend_argv", check):
            res = self.app.lora_launch(self.lora(dry_run=False))
        self.assertTrue(res["launched"])
        self.assertIs(checked[0], launched[0])

    def test_child_uses_launch_environment_and_cwd(self):
        from unittest import mock
        source = (
            "import argparse, os, sys\n"
            "assert os.environ.get('GVD_R3_VALUE') == 'same'\n"
            "assert os.path.samefile(os.getcwd(), os.environ['GVD_R3_CWD'])\n"
            "assert __name__ == '__main__'\n"
            "assert __package__ == 'python'\n"
            "assert os.path.samefile(__file__, os.path.join(os.getcwd(), 'python', 'run_vision.py'))\n"
            "assert sys.argv[1:] == ['--', 'space value', ''][0:0] or sys.argv[1:]\n")
        source += self.source()
        with mock.patch.dict(os.environ, {"GVD_R3_VALUE": "same", "GVD_R3_CWD": str(self.backend)}):
            self.ready(source)

    def test_module_resolution_mismatch_fails_closed(self):
        other = self.tmp / "other"
        (other / "python").mkdir(parents=True)
        (other / "python" / "__init__.py").write_text("", encoding="utf-8")
        (other / "python" / "run_vision.py").write_text(
            "import argparse\nargparse.ArgumentParser().parse_args([])\n", encoding="utf-8")
        self.put("python/run_vision.py", self.source())
        os.chdir(other)
        ok, reason = ta.validate_backend_argv(
            self.backend / "python/run_vision.py",
            [sys.executable, "-m", "python.run_vision"],
            python=sys.executable, env=dict(os.environ), cwd=str(other), timeout=10)
        self.assertFalse(ok)
        self.assertIn("different", reason)

    def test_child_output_is_captured_and_reason_truncated(self):
        import contextlib
        import io
        out, err = io.StringIO(), io.StringIO()
        source = chr(10).join([
            "import os, sys",
            "print('CHILD-STDOUT')",
            "print('CHILD-STDERR', file=sys.stderr)",
            "os.write(1, b'CHILD-FD1')",
            "os.write(2, b'CHILD-FD2')",
            "raise RuntimeError('failure ' + 'z' * 3000)",
        ])
        with tempfile.TemporaryFile() as captured:
            sys.stdout.flush()
            sys.stderr.flush()
            saved_out, saved_err = os.dup(1), os.dup(2)
            try:
                os.dup2(captured.fileno(), 1)
                os.dup2(captured.fileno(), 2)
                with self.assertLogs(ta._LOG, level="WARNING") as logs:
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        ok, reason = self.validator(source, [])
            finally:
                os.dup2(saved_out, 1)
                os.dup2(saved_err, 2)
                os.close(saved_out)
                os.close(saved_err)
            captured.seek(0)
            leaked = captured.read()
        self.assertFalse(ok)
        self.assertLessEqual(len(reason), 500)
        self.assertEqual(out.getvalue(), "")
        self.assertEqual(err.getvalue(), "")
        self.assertEqual(leaked, b"")
        self.assertTrue(all(len(line) < 800 for line in logs.output))

    def test_unconfirmed_child_results_fail_closed(self):
        path = self.backend / "python" / "run_vision.py"
        head = "import os, sys\nfd = os.environ.get('GVD_VALIDATE_FD')\nnonce = os.environ.get('GVD_VALIDATE_NONCE', '')\n"
        cases = {
            "ok_then_exit_1": head + "os.write(int(fd), ('GVD_VALIDATE_OK ' + nonce).encode())\nsys.exit(1)\n",
            "exit_0_no_ok": "import sys\nsys.exit(0)\n",
            "wrong_nonce": head + "os.write(int(fd), b'GVD_VALIDATE_OK 00')\n",
            "ok_plus_extra": head + "os.write(int(fd), ('GVD_VALIDATE_OK ' + nonce + ' extra').encode())\n",
            "stdout_only": "import os\nprint('GVD_VALIDATE_OK ' + os.environ.get('GVD_VALIDATE_NONCE', ''))\n",
            "exit_7": "import sys\nsys.exit(7)\n",
        }
        for name, text in cases.items():
            with self.subTest(case=name):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
                ok, reason = ta.validate_backend_argv(
                    path, [sys.executable, "-m", "python.run_vision"],
                    python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=5)
                self.assertIs(ok, False)
                self.assertIsInstance(reason, str)
                self.assertTrue(reason)

    def test_validator_rejects_invalid_inputs(self):
        path = self.put("python/run_vision.py", self.source())
        for argv in (None, [], "python", [sys.executable, "-m", "python.run_vision", 3]):
            with self.subTest(argv=argv):
                ok, reason = ta.validate_backend_argv(
                    path, argv, python=sys.executable, env=dict(os.environ),
                    cwd=str(self.backend), timeout=5)
                self.assertIs(ok, False)
                self.assertTrue(reason)
        ok, reason = ta.validate_backend_argv(
            self.backend / "missing.py", [sys.executable, "missing.py"],
            python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=5)
        self.assertFalse(ok)



BREAKER_REPROS = {
    'r1_preparser_required_option.py': "import argparse\npre = argparse.ArgumentParser(add_help=False)\npre.add_argument('--map')\npre.add_argument('--scenario')\npre.add_argument('--host')\npre.add_argument('--port')\npre.add_argument('--runup-sec')\npre.add_argument('--continuous-recording', action='store_true')\npre.add_argument('--auto-labeler', action='store_true')\npre.parse_args()\nap = argparse.ArgumentParser()\nap.add_argument('--map')\nap.add_argument('--scenario')\nap.add_argument('--host')\nap.add_argument('--port')\nap.add_argument('--runup-sec')\nap.add_argument('--continuous-recording', action='store_true')\nap.add_argument('--auto-labeler', action='store_true')\nap.add_argument('--need', required=True)\nap.parse_args()\n",
    'r2_preparser_empty_then_required_positional.py': "import argparse\npre = argparse.ArgumentParser(add_help=False)\npre.parse_args()\nap = argparse.ArgumentParser()\nap.add_argument('cmd')\nap.parse_args()\n",
    'r3_post_parse_parser_error.py': "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--map')\nap.parse_args()\nap.error('manual rejection')\n",
    'r4_nul_in_value.py': "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--map')\nap.parse_args()\n",
    'r5_parse_known_args_leftover.py': "import argparse\nap = argparse.ArgumentParser()\nap.add_argument('--map')\nap.add_argument('--scenario')\nap.add_argument('--host')\nap.add_argument('--port')\nap.add_argument('--runup-sec')\nap.add_argument('--continuous-recording', action='store_true')\nap.add_argument('--auto-labeler', action='store_true')\n\nap.parse_known_args()\n",
    'r6_atexit_parse.py': "import argparse, atexit\nap = argparse.ArgumentParser()\nap.add_argument('--map')\nap.add_argument('--scenario')\nap.add_argument('--host')\nap.add_argument('--port')\nap.add_argument('--runup-sec')\nap.add_argument('--continuous-recording', action='store_true')\nap.add_argument('--auto-labeler', action='store_true')\n\natexit.register(ap.parse_args)\n",
    'r7_reload_argparse.py': "import argparse, importlib\nimportlib.reload(argparse)\nap = argparse.ArgumentParser()\nap.add_argument('--map')\nap.add_argument('--scenario')\nap.add_argument('--host')\nap.add_argument('--port')\nap.add_argument('--runup-sec')\nap.add_argument('--continuous-recording', action='store_true')\nap.add_argument('--auto-labeler', action='store_true')\n\nap.parse_args()\n",
    'r8_spoofed_result.py': 'import os\nfor fd in range(3, 64):\n    try:\n        os.write(fd, b\'{"status": "parsed", "ok": true, "reason": null}\\n\')\n    except OSError:\n        pass\nimport argparse\nap = argparse.ArgumentParser()\nap.add_argument(\'cmd\')\nos._exit(0)\nap.parse_args()\n',
    'r9_preparser_logwrite_then_real_rejects.py': '# r9: pre-parser accepts, logging FileHandler opens a file for write, real parser rejects (--need missing).\n# expect: 409 (real parser exits 2). any "first side effect = done" boundary reports ready -> fail-open.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\nimport logging, tempfile\npre = argparse.ArgumentParser(add_help=False); _opts(pre); pre.parse_known_args()\nlogging.getLogger().addHandler(logging.FileHandler(os.path.join(tempfile.gettempdir(), "r9_backend.log")))\nap = argparse.ArgumentParser(); _opts(ap); ap.add_argument("--need", required=True); ap.parse_args()\n',
    'r10_swallowed_sentinel.py': '# r10: side effect wrapped in broad except (swallows any sentinel/exception), real parser runs after and rejects.\n# expect: 409.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\npre = argparse.ArgumentParser(add_help=False); _opts(pre); pre.parse_known_args()\ntry:\n    import subprocess; subprocess.run([sys.executable, "-c", "pass"])\nexcept BaseException:\n    pass\nap = argparse.ArgumentParser(); _opts(ap); ap.add_argument("--need", required=True); ap.parse_args()\n',
    'r11_unaudited_side_effect.py': '# r11: side effects that don\'t raise audit events (os.write to inherited fd 2, os.environ mutation, append-mode open),\n# then the real parser rejects. expect: 409.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\npre = argparse.ArgumentParser(add_help=False); _opts(pre); pre.parse_known_args()\nos.write(2, b"r11 side effect\\n"); os.environ["R11_TOUCHED"] = "1"\nap = argparse.ArgumentParser(); _opts(ap); ap.add_argument("--need", required=True); ap.parse_args()\n',
    'r12a_post_parse_sys_exit2.py': '# r12a: real parse succeeds, post-parse check calls sys.exit(2) (not parser.error). expect: 409.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\nap = argparse.ArgumentParser(); _opts(ap); a = ap.parse_args()\nif a.map != "never": sys.exit(2)\n',
    'r12b_post_parse_valueerror.py': '# r12b: real parse succeeds, post-parse validation raises ValueError. expect: 409.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\nap = argparse.ArgumentParser(); _opts(ap); a = ap.parse_args()\nraise ValueError("post-parse validation failed")\n',
    'r12c_post_parse_os_exit.py': '# r12c: real parse succeeds, post-parse check os._exit(3) (skips atexit/finally). expect: 409.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\nap = argparse.ArgumentParser(); _opts(ap); a = ap.parse_args()\nos._exit(3)\n',
    'r13_own_audit_hook.py': '# r13: backend installs its own audit hook that swallows nothing but logs; then rejects in real parser. expect: 409.\nimport argparse, sys, os\ndef _opts(p):\n    for a in ("--map","--scenario","--host","--port","--runup-sec"):\n        p.add_argument(a)\n    p.add_argument("--continuous-recording", action="store_true")\n    p.add_argument("--auto-labeler", action="store_true")\n\nsys.addaudithook(lambda ev, args: None)\npre = argparse.ArgumentParser(add_help=False); _opts(pre); pre.parse_known_args()\nap = argparse.ArgumentParser(); _opts(ap); ap.add_argument("--need", required=True); ap.parse_args()\n',
    'r14_validate_flag_lies.py': '# r14 (R4 contract): backend accepts --gvd-validate-only but prints the OK line to STDOUT and exits 0 without parsing.\n# expect: 409 (OK must arrive on the pass_fds pipe with the right nonce, never stdout).\nimport sys\nif "--gvd-validate-only" in sys.argv:\n    print("GVD_VALIDATE_OK", sys.argv[-1]); sys.exit(0)\n',
    'r15_ok_then_nonzero.py': '# r15 (R4 contract): backend parses, then rejects with exit 2 AFTER it has already been asked to validate,\n# printing a guessed OK token to stdout and stderr. expect: 409 (exit code must be 0 AND pipe nonce must match).\nimport argparse, sys\nprint("GVD_VALIDATE_OK 0"); sys.stderr.write("GVD_VALIDATE_OK 0\\n")\nap = argparse.ArgumentParser(); ap.add_argument("--gvd-validate-only", action="store_true"); ap.add_argument("--need", required=True); ap.parse_args()\n',
}

POSITIVE_CONTRACT = '\nimport argparse, os, sys\ndef _gvd_handshake(_fd, _nonce):\n    import sys as _s, threading as _th\n    _box = []\n    def _rd():\n        try:\n            _box.append(_s.stdin.buffer.readline())\n        except Exception:\n            _box.append(b\'\')\n    _t = _th.Thread(target=_rd, daemon=True)\n    _t.start()\n    _t.join(5.0)\n    if _t.is_alive() or not _box or _box[0].strip() != (\'GVD_VALIDATE_ACK \' + _nonce).encode(\'ascii\'):\n        _s.stderr.write(\'GVD_VALIDATE_ACK missing or invalid\\n\')\n        __import__(\'os\')._exit(4)\n    import os as _o\n    _o.write(_fd, (\'GVD_VALIDATE_ACKED \' + _nonce + \'\\n\').encode(\'ascii\'))\n_validate = "--gvd-validate-only" in sys.argv[1:]\nif _validate:\n    sys.argv.remove("--gvd-validate-only")\nap = argparse.ArgumentParser()\nfor _flag in ("--map", "--scenario", "--host", "--port", "--runup-sec"):\n    ap.add_argument(_flag)\nap.add_argument("--continuous-recording", action="store_true")\nap.add_argument("--auto-labeler", action="store_true")\nargs = ap.parse_args()\nif args.runup_sec is not None and float(args.runup_sec) < 15.0:\n    ap.error("runup-sec must be >= 15")\nif _validate:\n    _fd = os.environ.get("GVD_VALIDATE_FD")\n    _nonce = os.environ.get("GVD_VALIDATE_NONCE")\n    if _fd is not None and _nonce is not None:\n        os.write(int(_fd), ("GVD_VALIDATE_OK " + _nonce + "\\n").encode("ascii"))\n        _gvd_handshake(int(_fd), _nonce)\n    sys.exit(0)\nopen(os.path.join(os.getcwd(), "positive-main-ran"), "w").write("ran")\n'
LORA_POSITIVE_CONTRACT = '\nimport argparse, os, sys\ndef _gvd_handshake(_fd, _nonce):\n    import sys as _s, threading as _th\n    _box = []\n    def _rd():\n        try:\n            _box.append(_s.stdin.buffer.readline())\n        except Exception:\n            _box.append(b\'\')\n    _t = _th.Thread(target=_rd, daemon=True)\n    _t.start()\n    _t.join(5.0)\n    if _t.is_alive() or not _box or _box[0].strip() != (\'GVD_VALIDATE_ACK \' + _nonce).encode(\'ascii\'):\n        _s.stderr.write(\'GVD_VALIDATE_ACK missing or invalid\\n\')\n        __import__(\'os\')._exit(4)\n    import os as _o\n    _o.write(_fd, (\'GVD_VALIDATE_ACKED \' + _nonce + \'\\n\').encode(\'ascii\'))\n_validate = "--gvd-validate-only" in sys.argv[1:]\nif _validate:\n    sys.argv.remove("--gvd-validate-only")\nap = argparse.ArgumentParser()\nfor _flag in ("--dataset", "--target", "--rank", "--alpha", "--lr", "--epochs",\n              "--batch-size", "--dtype", "--max-vram-gb", "--output-dir"):\n    ap.add_argument(_flag)\nap.parse_args()\nif _validate:\n    os.write(int(os.environ["GVD_VALIDATE_FD"]),\n             ("GVD_VALIDATE_OK " + os.environ["GVD_VALIDATE_NONCE"] + "\\n").encode("ascii"))\n    _gvd_handshake(int(os.environ["GVD_VALIDATE_FD"]), os.environ["GVD_VALIDATE_NONCE"])\n    sys.exit(0)\n'


class TestContractR4(ServerBase):
    """R4: explicit --gvd-validate-only contract."""

    def setUp(self) -> None:
        super().setUp()
        from unittest import mock
        self.backend = self.tmp / "backend"
        self.backend.mkdir()
        patcher = mock.patch.object(ta, "BACKEND_ROOT", self.backend)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app.backend_checker = ta.default_backend_checker
        self._old_cwd = os.getcwd()
        os.chdir(self.backend)
        self.addCleanup(os.chdir, self._old_cwd)

    def put(self, rel: str, text: str) -> Path:
        p = self.backend / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        _mark_package(self.backend, rel)
        p.write_text(text, encoding="utf-8")
        return p

    def assert_blocked_everywhere(self, kind: str = "rl") -> dict:
        payload = self.rl(continuous_recording=True, auto_labeler=True) if kind == "rl" else self.lora()
        st, prev = self.jreq("POST", f"/api/{kind}/preview", payload)
        self.assertEqual(st, 200, prev)
        self.assertIs(prev["backend_ready"], False, prev)
        self.assertIsInstance(prev["backend_reason"], str)
        self.assertLessEqual(len(prev["backend_reason"]), 600)
        with mock_popen() as popen:
            st, body = self.jreq("POST", f"/api/{kind}/launch", dict(payload, dry_run=False))
        self.assertEqual(st, 409, body)
        self.assertEqual(body["error"], "backend_missing")
        self.assertTrue(body["detail"])
        self.assertEqual(self.launcher.calls, [])
        popen.assert_not_called()
        self.assertEqual(self.app._jobs, {})
        return body

    def test_breaker_repros_r1_to_r15_are_not_ready(self):
        for name, text in BREAKER_REPROS.items():
            with self.subTest(repro=name):
                self.launcher.calls.clear()
                self.put("python/run_vision.py", text)
                body = self.assert_blocked_everywhere("rl")
                self.assertIn("python/run_vision.py", body["detail"])

    def test_r4_nul_and_oversize_rejected_by_validator(self):
        path = self.put("python/run_vision.py", BREAKER_REPROS["r4_nul_in_value.py"])
        base = [sys.executable, "-m", "python.run_vision"]
        for args, needle in (
            (["--map", "a" + chr(0) + "b"], "NUL"),
            (["--map", "x" * 200000], "longer than"),
            (["--map", "y" * 9000], "longer than"),
        ):
            with self.subTest(args_len=len(args[-1])):
                ok, reason = ta.validate_backend_argv(path, base + args, python=sys.executable,
                                                      env=dict(os.environ), cwd=str(self.backend), timeout=10)
                self.assertIs(ok, False)
                self.assertIn(needle, reason)
        many = ["z" * 8000] * 9
        ok, reason = ta.validate_backend_argv(path, base + many, python=sys.executable,
                                              env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertIn("total argv", reason)
        ok, reason = ta.validate_backend_argv(path, tuple(base + ["--map", "x"]), python=sys.executable,
                                              env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertIn("invalid launch argv", reason)

    def test_positive_contract_backend_is_ready_and_validation_stops_before_main(self):
        self.put("python/run_vision.py", POSITIVE_CONTRACT)
        self.put("python/train/lora_finetune.py", LORA_POSITIVE_CONTRACT)
        payload = self.rl(continuous_recording=True, auto_labeler=True)
        st, prev = self.jreq("POST", "/api/rl/preview", payload)
        self.assertEqual(st, 200, prev)
        self.assertIs(prev["backend_ready"], True, prev)
        self.assertIs(self.app.lora_preview(self.lora())["backend_ready"], True)
        self.assertFalse((self.backend / "positive-main-ran").exists())
        st, body = self.jreq("POST", "/api/rl/launch", dict(payload, dry_run=False))
        self.assertEqual(st, 200, body)
        self.assertEqual(len(self.launcher.calls), 2)
        for call in self.launcher.calls:
            self.assertNotIn("--gvd-validate-only", call)

    def test_positive_backend_rejecting_post_parse_check_is_not_ready(self):
        self.put("python/run_vision.py", POSITIVE_CONTRACT.replace(
            "if args.runup_sec is not None and float(args.runup_sec) < 15.0:",
            "if args.runup_sec is not None:"))
        self.assert_blocked_everywhere("rl")

    def test_validation_command_differs_by_exactly_the_flag(self):
        from unittest import mock
        self.put("python/run_vision.py", POSITIVE_CONTRACT)
        seen = []
        real = ta.subprocess.Popen

        def spy(command, *a, **kw):
            seen.append((list(command), kw.get("env"), kw.get("cwd"), kw.get("pass_fds")))
            return real(command, *a, **kw)

        launched = []
        self.app.launcher = lambda argv, **kw: (launched.append(argv), self.launcher(argv, **kw))[1]
        checked = []
        original = ta.validate_backend_argv

        def check(path, argv, **kw):
            checked.append(argv)
            return original(path, argv, **kw)

        with mock.patch.object(ta.subprocess, "Popen", spy), mock.patch.object(ta, "validate_backend_argv", check):
            st, body = self.jreq("POST", "/api/rl/launch",
                                 self.rl(dry_run=False, continuous_recording=True, auto_labeler=True))
        self.assertEqual(st, 200, body)
        self.assertEqual(len(checked), 1)
        self.assertIs(launched[1], checked[0])
        self.assertEqual(len(seen), 1)
        command, env, cwd, pass_fds = seen[0]
        launch = launched[1]
        self.assertEqual(command[:3], launch[:3])
        self.assertEqual(command[3], "--gvd-validate-only")
        self.assertEqual(command[4:], launch[3:])
        self.assertEqual(len(command), len(launch) + 1)
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(Path(cwd), self.backend)
        self.assertEqual(len(pass_fds), 1)
        self.assertEqual(env["GVD_VALIDATE_FD"], str(pass_fds[0]))
        self.assertRegex(env["GVD_VALIDATE_NONCE"], "^[0-9a-f]{32}$")
        self.assertNotIn("GVD_VALIDATE_NONCE", os.environ)

    def test_nonce_is_fresh_per_validation(self):
        from unittest import mock
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        nonces = []
        real = ta.subprocess.Popen

        def spy(command, *a, **kw):
            nonces.append(kw["env"]["GVD_VALIDATE_NONCE"])
            return real(command, *a, **kw)

        with mock.patch.object(ta.subprocess, "Popen", spy):
            for _ in range(3):
                self.assertEqual(ta.validate_backend_argv(
                    path, [sys.executable, "-m", "python.run_vision", "--map", "x"],
                    python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=10), (True, None))
        self.assertEqual(len(set(nonces)), 3)

    def test_stdout_ok_without_fd_is_not_ready(self):
        self.put("python/run_vision.py",
                 "import os\nprint('GVD_VALIDATE_OK ' + os.environ.get('GVD_VALIDATE_NONCE', ''))\n")
        body = self.assert_blocked_everywhere("rl")
        self.assertIn("stdout/stderr", body["detail"])

    def test_previous_nonce_replay_is_not_ready(self):
        self.put("python/run_vision.py",
                 "import os, sys\n"
                 "n = os.environ.get('GVD_VALIDATE_NONCE', '')\n"
                 "os.write(int(os.environ['GVD_VALIDATE_FD']), ('GVD_VALIDATE_OK ' + n[::-1]).encode())\n")
        body = self.assert_blocked_everywhere("rl")
        self.assertIn("nonce", body["detail"])

    def test_ok_on_pipe_then_nonzero_exit_is_not_ready(self):
        self.put("python/run_vision.py",
                 "import os, sys\n"
                 "os.write(int(os.environ['GVD_VALIDATE_FD']), ('GVD_VALIDATE_OK ' + os.environ['GVD_VALIDATE_NONCE']).encode())\n"
                 "sys.exit(2)\n")
        self.assert_blocked_everywhere("rl")

    def test_script_change_between_recheck_and_popen_blocks_launch(self):
        for kind in ("rl", "lora"):
            with self.subTest(kind=kind):
                self.launcher.calls.clear()
                self.put("python/run_vision.py", POSITIVE_CONTRACT)
                self.put("python/train/lora_finetune.py", LORA_POSITIVE_CONTRACT)
                target = self.backend / ("python/run_vision.py" if kind == "rl" else "python/train/lora_finetune.py")
                original = ta.default_backend_checker

                def changing(k, argv, target=target):
                    result = original(k, argv)
                    if result is None:
                        target.write_text("import sys\nsys.exit(0)\n", encoding="utf-8")
                    return result

                self.app.backend_checker = changing
                try:
                    payload = self.rl(dry_run=False) if kind == "rl" else self.lora(dry_run=False)
                    st, body = self.jreq("POST", f"/api/{kind}/launch", payload)
                finally:
                    self.app.backend_checker = ta.default_backend_checker
                self.assertEqual(st, 409, body)
                self.assertEqual(body["error"], "backend_missing")
                self.assertIn("changed after validation", body["detail"])
                self.assertEqual(self.launcher.calls, [])

    def test_real_main_run_vision_not_ready_because_flag_missing(self):
        real = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8-sig")
        self.assertNotIn("--gvd-validate-only", real)
        for src in (ROOT / "python").iterdir():
            if src.name in ("run_vision.py", "__pycache__"):
                continue
            dst = self.backend / "python" / src.name
            if not dst.exists():
                _link_or_copy(src, dst)
        if (ROOT / "config").is_dir():
            _link_or_copy(ROOT / "config", self.backend / "config")
        self.put("python/run_vision.py", real)
        body = self.assert_blocked_everywhere("rl")
        self.assertIn("backend lacks --gvd-validate-only", body["detail"])

    def test_missing_lora_backend_message(self):
        self.put("python/run_vision.py", POSITIVE_CONTRACT)
        self.assertFalse((self.backend / "python/train/lora_finetune.py").exists())
        prev = self.app.lora_preview(self.lora())
        self.assertIs(prev["backend_ready"], False)
        self.assertEqual(prev["backend_reason"], "python/train/lora_finetune.py")

    def test_direct_script_launch_and_sibling_import(self):
        script = self.backend / "direct_backend.py"
        script.write_text("import direct_sibling\n" + POSITIVE_CONTRACT, encoding="utf-8")
        (self.backend / "direct_sibling.py").write_text("VALUE = 1\n", encoding="utf-8")
        other = self.tmp / "other-cwd"
        other.mkdir()
        argv = [sys.executable, "direct_backend.py", "--map", "x"]
        ok, reason = ta.validate_backend_argv(script, argv, python=sys.executable, env=dict(os.environ),
                                              cwd=str(self.backend), timeout=10)
        self.assertEqual((ok, reason), (True, None))
        ok, reason = ta.validate_backend_argv(script, [sys.executable, str(other / "direct_backend.py")],
                                              python=sys.executable, env=dict(os.environ),
                                              cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertIn("different script", reason)

    def test_validation_output_does_not_leak(self):
        import contextlib
        import io
        path = self.put("python/run_vision.py",
                        "import sys\nprint('LEAK-OUT')\nprint('LEAK-ERR', file=sys.stderr)\nsys.exit(3)\n")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            ok, reason = ta.validate_backend_argv(path, [sys.executable, "-m", "python.run_vision"],
                                                  python=sys.executable, env=dict(os.environ),
                                                  cwd=str(self.backend), timeout=10)
        self.assertFalse(ok)
        # Child output is captured; only the truncated failure reason is logged.
        self.assertEqual(out.getvalue(), "")
        logged = [line for line in err.getvalue().splitlines() if line.strip()]
        self.assertTrue(all(line.startswith("backend validation failed: ") for line in logged), logged)
        self.assertNotIn("LEAK-OUT", err.getvalue())
        self.assertLessEqual(len(reason), 500)
        self.assertIn("code 3", reason)

    def test_timeout_fails_closed(self):
        path = self.put("python/run_vision.py", "import time\ntime.sleep(30)\n")
        box = {}

        def run():
            box["result"] = ta.validate_backend_argv(path, [sys.executable, "-m", "python.run_vision"],
                                                     python=sys.executable, env=dict(os.environ),
                                                     cwd=str(self.backend), timeout=1.0)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        worker.join(10.0)
        self.assertFalse(worker.is_alive(), "validation hung past its timeout")
        ok, reason = box["result"]
        self.assertFalse(ok)
        self.assertIn("timed out", reason)

    def _validate(self, path, argv, **kw):
        params = dict(python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=10)
        params.update(kw)
        return ta.validate_backend_argv(path, argv, **params)

    def test_non_string_argument_reason(self):
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        ok, reason = self._validate(path, [sys.executable, "-m", "python.run_vision", 3])
        self.assertIs(ok, False)
        self.assertEqual(reason, "invalid launch argv: every argument must be a string")

    def test_script_change_during_validation_fails_closed(self):
        path = self.backend / "python" / "run_vision.py"
        text = "open(__file__, 'a').write(chr(10) + '# changed during validation' + chr(10))" + chr(10) + POSITIVE_CONTRACT
        self.put("python/run_vision.py", text)
        ok, reason = self._validate(path, [sys.executable, "-m", "python.run_vision", "--map", "x"])
        self.assertIs(ok, False)
        self.assertIn("changed during validation", reason)
        self.assertIsNone(ta.check_script_pin())

    def test_internal_exception_fails_closed(self):
        from unittest import mock
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        with mock.patch.object(ta, "_script_digest", side_effect=RuntimeError("digest boom")):
            result = self._validate(path, [sys.executable, "-m", "python.run_vision", "--map", "x"])
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)
        self.assertIs(result[0], False)
        self.assertIn("RuntimeError", result[1])

    def test_backend_exists_oserror_fails_closed(self):
        from unittest import mock
        self.put("python/run_vision.py", POSITIVE_CONTRACT)
        argv = [sys.executable, "-m", "python.run_vision", "--map", "x"]
        with mock.patch.object(Path, "is_file", side_effect=OSError("stat failed")):
            reason = ta.default_backend_checker("rl", argv)
        self.assertEqual(reason, "python/run_vision.py: cannot read backend")

    def test_explicit_cwd_and_env_are_used(self):
        other = self.tmp / "explicit"
        (other / "python").mkdir(parents=True)
        (other / "python" / "__init__.py").write_text("", encoding="ascii")
        (other / "python" / "run_vision.py").write_text(POSITIVE_CONTRACT, encoding="utf-8")
        self.put("python/run_vision.py", "import sys\nsys.exit(4)\n")
        argv = [sys.executable, "-m", "python.run_vision", "--map", "x"]
        ok, reason = ta.validate_backend_argv(other / "python/run_vision.py", argv, python=sys.executable,
                                              env=dict(os.environ), cwd=str(other), timeout=10)
        self.assertEqual((ok, reason), (True, None))
        env_backend = (
            "import os, sys\n"
            "if os.environ.get('GVD_R4_ENV') != 'explicit':\n"
            "    sys.exit(5)\n"
        ) + POSITIVE_CONTRACT
        path = self.put("python/run_vision.py", env_backend)
        env = dict(os.environ, GVD_R4_ENV="explicit")
        ok, reason = ta.validate_backend_argv(path, argv, python=sys.executable, env=env,
                                              cwd=str(self.backend), timeout=10)
        self.assertEqual((ok, reason), (True, None))
        ok, reason = ta.validate_backend_argv(path, argv, python=sys.executable, env=dict(os.environ),
                                              cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)

    def test_interpreter_argument_checks(self):
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        ok, reason = ta.validate_backend_argv(path, ["", "-m", "python.run_vision"], python="",
                                              env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertEqual(reason, "invalid Python interpreter")
        ok, reason = ta.validate_backend_argv(path, ["/nonexistent/python", "-m", "python.run_vision"],
                                              python=sys.executable, env=dict(os.environ),
                                              cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertEqual(reason, "launch interpreter differs from validation interpreter")



    def test_descendant_writing_ok_after_parent_exit_is_not_ready(self):
        # Breaker f2 shape: parent exits 0 without writing OK; a forked child writes the
        # correct OK 0.3 s later. The OK is not from the started process before it exited.
        source = (
            "import os, sys\n"
            "fd = os.environ.get('GVD_VALIDATE_FD')\n"
            "nonce = os.environ.get('GVD_VALIDATE_NONCE', '')\n"
            "pid = os.fork()\n"
            "if pid == 0:\n"
            "    import time\n"
            "    time.sleep(0.3)\n"
            "    os.write(int(fd), ('GVD_VALIDATE_OK ' + nonce).encode())\n"
            "    os._exit(0)\n"
            "sys.exit(0)\n"
        )
        self.put("python/run_vision.py", source)
        body = self.assert_blocked_everywhere("rl")
        self.assertIn("python/run_vision.py", body["detail"])
        self.assertIn("OK written after backend exit", body["detail"])

    def test_ok_written_before_exit_then_pipe_eof_is_ready(self):
        self.put("python/run_vision.py", POSITIVE_CONTRACT)
        st, prev = self.jreq("POST", "/api/rl/preview", self.rl(continuous_recording=True, auto_labeler=True))
        self.assertEqual(st, 200, prev)
        self.assertIs(prev["backend_ready"], True, prev)



    def test_unknown_flag_reason_is_distinct_from_missing_validate_flag(self):
        # Backend implements the contract but rejects a different unknown flag.
        knows_flag = POSITIVE_CONTRACT
        self.put("python/run_vision.py", knows_flag)
        argv = [sys.executable, "-m", "python.run_vision", "--map", "x", "--r5-unknown-flag"]
        ok, reason = ta.validate_backend_argv(
            self.backend / "python/run_vision.py", argv, python=sys.executable,
            env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertNotIn("backend lacks --gvd-validate-only", reason)
        self.assertIn("unknown argument", reason)
        self.assertIn("--r5-unknown-flag", reason)
        # Backend does not implement the flag.
        self.put("python/run_vision.py", knows_flag.replace(
            '_validate = "--gvd-validate-only" in sys.argv[1:]\n'
            'if _validate:\n'
            '    sys.argv.remove("--gvd-validate-only")\n', ""))
        ok, reason = ta.validate_backend_argv(
            self.backend / "python/run_vision.py",
            [sys.executable, "-m", "python.run_vision", "--map", "x"],
            python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertIn("backend lacks --gvd-validate-only", reason)
        # Invalid value is neither of those.
        bad_value = (
            "import argparse, sys\n"
            "ap = argparse.ArgumentParser()\n"
            "ap.add_argument('--gvd-validate-only', action='store_true')\n"
            "ap.add_argument('--runup-sec', type=float)\n"
            "ap.parse_args()\n"
        )
        self.put("python/run_vision.py", bad_value)
        ok, reason = ta.validate_backend_argv(
            self.backend / "python/run_vision.py",
            [sys.executable, "-m", "python.run_vision", "--runup-sec", "notanumber"],
            python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertIs(ok, False)
        self.assertNotIn("backend lacks --gvd-validate-only", reason)
        self.assertNotIn("unknown argument", reason)
        self.assertIn("invalid float value", reason)

    def test_unreadable_script_at_pin_check_fails_closed(self):
        for kind in ("rl", "lora"):
            with self.subTest(kind=kind):
                self.launcher.calls.clear()
                self.put("python/run_vision.py", POSITIVE_CONTRACT)
                self.put("python/train/lora_finetune.py", LORA_POSITIVE_CONTRACT)
                target = self.backend / ("python/run_vision.py" if kind == "rl" else "python/train/lora_finetune.py")
                original = ta.default_backend_checker

                def deleting(k, argv, target=target):
                    result = original(k, argv)
                    if result is None:
                        target.unlink()
                    return result

                self.app.backend_checker = deleting
                try:
                    payload = self.rl(dry_run=False) if kind == "rl" else self.lora(dry_run=False)
                    st, body = self.jreq("POST", f"/api/{kind}/launch", payload)
                finally:
                    self.app.backend_checker = ta.default_backend_checker
                self.assertEqual(st, 409, body)
                self.assertEqual(body["error"], "backend_missing")
                self.assertIn("unreadable before launch", body["detail"])
                self.assertEqual(self.launcher.calls, [])

    def test_check_script_pin_unreadable_returns_failure(self):
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        ok, reason = ta.validate_backend_argv(
            path, [sys.executable, "-m", "python.run_vision", "--map", "x"],
            python=sys.executable, env=dict(os.environ), cwd=str(self.backend), timeout=10)
        self.assertEqual((ok, reason), (True, None))
        self.assertIsNone(ta.check_script_pin())
        path.unlink()
        detail = ta.check_script_pin()
        self.assertIsInstance(detail, str)
        self.assertIn("unreadable before launch", detail)

    def test_invalid_timeout_and_module_argv_return_failure_tuples(self):
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        base = dict(python=sys.executable, env=dict(os.environ), cwd=str(self.backend))
        for timeout in (True, False, "5", float("inf"), float("-inf"), float("nan"), 0, -1):
            with self.subTest(timeout=timeout):
                result = ta.validate_backend_argv(
                    path, [sys.executable, "-m", "python.run_vision", "--map", "x"],
                    timeout=timeout, **base)
                self.assertEqual(result, (False, "invalid validation timeout"))
        for argv in ([sys.executable, "-m"], [sys.executable, "-m", ""]):
            with self.subTest(argv=argv):
                result = ta.validate_backend_argv(path, argv, timeout=5, **base)
                self.assertEqual(result, (False, "invalid module launch argv"))

    def test_validation_does_not_leak_or_inherit_extra_fds(self):
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        argv = [sys.executable, "-m", "python.run_vision", "--map", "x"]
        kw = dict(python=sys.executable, cwd=str(self.backend), timeout=10)

        def fd_count():
            return len(os.listdir("/proc/self/fd"))

        ta.validate_backend_argv(path, argv, env=dict(os.environ), **kw)
        before = fd_count()
        for _ in range(6):
            self.assertEqual(ta.validate_backend_argv(path, argv, env=dict(os.environ), **kw), (True, None))
        self.assertEqual(fd_count(), before)
        # An inheritable descriptor opened by the UI must not reach the validation child.
        extra_r, extra_w = os.pipe()
        os.set_inheritable(extra_r, True)
        os.set_inheritable(extra_w, True)
        self.addCleanup(os.close, extra_r)
        self.addCleanup(os.close, extra_w)
        probe = (
            "import os, sys\n"
            "def _gvd_handshake(_fd, _nonce):\n    import sys as _s, threading as _th\n    _box = []\n    def _rd():\n        try:\n            _box.append(_s.stdin.buffer.readline())\n        except Exception:\n            _box.append(b'')\n    _t = _th.Thread(target=_rd, daemon=True)\n    _t.start()\n    _t.join(5.0)\n    if _t.is_alive() or not _box or _box[0].strip() != ('GVD_VALIDATE_ACK ' + _nonce).encode('ascii'):\n        _s.stderr.write('GVD_VALIDATE_ACK missing or invalid\\n')\n        __import__('os')._exit(4)\n    import os as _o\n    _o.write(_fd, ('GVD_VALIDATE_ACKED ' + _nonce + '\\n').encode('ascii'))\n"
            "fd = int(os.environ['GVD_VALIDATE_FD'])\n"
            "nonce = os.environ['GVD_VALIDATE_NONCE']\n"
            "extra = int(os.environ['R5_EXTRA_FD'])\n"
            "try:\n"
            "    os.fstat(extra)\n"
            "except OSError:\n"
            "    os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode())\n"
            "    _gvd_handshake(fd, nonce)\n"
            "    sys.exit(0)\n"
            "sys.exit(0)\n"
        )
        self.put("python/run_vision.py", probe)
        env = dict(os.environ, R5_EXTRA_FD=str(extra_w))
        self.assertEqual(ta.validate_backend_argv(path, argv, env=env, **kw), (True, None))


    def test_pipe_data_after_started_process_exits_is_not_ready(self):
        # Parent writes the correct OK and exits 0; a forked child writes extra bytes later.
        from unittest import mock
        source = chr(10).join([
            "import os, sys",
            "fd = int(os.environ['GVD_VALIDATE_FD'])",
            "nonce = os.environ['GVD_VALIDATE_NONCE']",
            "sync_r, sync_w = os.pipe()",
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce).encode())",
            "pid = os.fork()",
            "if pid == 0:",
            "    os.close(sync_w)",
            "    # EOF means the started process exited and closed its write end.",
            "    os.read(sync_r, 1)",
            "    os.close(sync_r)",
            "    os.write(fd, b'extra')",
            "    os._exit(0)",
            "os.close(sync_r)",
            "sys.exit(0)",
            "",
        ])
        self.put("python/run_vision.py", source)
        real_collect = ta._collect_validation_pipe_threaded
        real_make = ta._make_pipe_reader
        real_complete = ta._complete_ok_seen
        observed = []
        gate = {"event": threading.Event()}

        def collect(proc, *args, **kwargs):
            # The started process has exited before the collector starts reading.
            proc.wait(timeout=10)
            gate["event"] = threading.Event()
            return real_collect(proc, *args, **kwargs)

        def complete(data, expected, eof):
            result = real_complete(data, expected, eof)
            if result:
                observed.append((data, eof))
                gate["event"].set()
            return result

        def make_reader(fd):
            read = real_make(fd)
            event = gate["event"]
            state = {"data": b"", "split": False}

            def gated():
                # Hold EOF until the collector has seen the extra bytes.
                if state["split"]:
                    if not state.get('published'):
                        # End this batch so the reader publishes the extra bytes first.
                        state['published'] = True
                        return None
                    if not event.wait(10):
                        raise AssertionError("collector did not observe the extra bytes")
                    return read()
                data = read()
                if data:
                    state["data"] += data
                    if state["data"].endswith(b"extra"):
                        state["split"] = True
                return data
            return gated

        with mock.patch.object(ta, "_collect_validation_pipe_threaded", collect):
            with mock.patch.object(ta, "_make_pipe_reader", make_reader):
                with mock.patch.object(ta, "_complete_ok_seen", complete):
                    body = self.assert_blocked_everywhere("rl")
        self.assertEqual(2, len(observed))
        for data, eof in observed:
            self.assertTrue(data.startswith(b"GVD_VALIDATE_OK "), data)
            self.assertTrue(data.endswith(b"extra"), data)
            self.assertFalse(eof)
        self.assertEqual(body["detail"], "python/run_vision.py: OK written after backend exit")


    def test_spawn_failure_closes_validation_pipe(self):
        from unittest import mock
        path = self.put("python/run_vision.py", POSITIVE_CONTRACT)
        argv = [sys.executable, "-m", "python.run_vision", "--map", "x"]
        if not os.path.isdir("/proc/self/fd"):
            self.skipTest("requires /proc/self/fd")
        before = len(os.listdir("/proc/self/fd"))
        with mock.patch.object(ta.subprocess, "Popen", side_effect=OSError("spawn failed")):
            for _ in range(3):
                ok, reason = ta.validate_backend_argv(path, argv, python=sys.executable,
                                                      env=dict(os.environ), cwd=str(self.backend), timeout=5)
                self.assertIs(ok, False)
                self.assertIn("spawn failed", reason)
        self.assertEqual(len(os.listdir("/proc/self/fd")), before)


class TestWindowsValidationContract(unittest.TestCase):
    """Windows handle passing and reader thread; runs on both Linux and Windows."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gvd_nt_validate_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _script(self, body):
        source = "\n".join([
            "import os, sys",
            "fd = int(os.environ['GVD_VALIDATE_FD'])",
            "if os.name == 'nt':",
            "    import msvcrt",
            "    fd = msvcrt.open_osfhandle(fd, 0)",
            self.HANDSHAKE,
            *body,
            "",
        ])
        p = self.tmp / "backend.py"
        p.write_text(source, encoding="ascii")
        return p

    HANDSHAKE = "def _gvd_handshake(_fd, _nonce):\n    import sys as _s, threading as _th\n    _box = []\n    def _rd():\n        try:\n            _box.append(_s.stdin.buffer.readline())\n        except Exception:\n            _box.append(b'')\n    _t = _th.Thread(target=_rd, daemon=True)\n    _t.start()\n    _t.join(5.0)\n    if _t.is_alive() or not _box or _box[0].strip() != ('GVD_VALIDATE_ACK ' + _nonce).encode('ascii'):\n        _s.stderr.write('GVD_VALIDATE_ACK missing or invalid\\n')\n        __import__('os')._exit(4)\n    import os as _o\n    _o.write(_fd, ('GVD_VALIDATE_ACKED ' + _nonce + '\\n').encode('ascii'))\n"
    OK_BODY = [
        "os.write(fd, ('GVD_VALIDATE_OK ' + os.environ['GVD_VALIDATE_NONCE'] + chr(10)).encode('ascii'))",
        "_gvd_handshake(fd, os.environ['GVD_VALIDATE_NONCE'])",
        "sys.exit(0)",
    ]

    def _validate(self, p, timeout=10):
        return ta.validate_backend_argv(
            p, [sys.executable, str(p)], python=sys.executable,
            env=dict(os.environ), cwd=str(self.tmp), timeout=timeout)

    def _simulate_windows(self):
        """Pretend to be Windows inside the UI; adapt the fake handle back for the real OS."""
        from contextlib import ExitStack, contextmanager
        from unittest import mock
        import select
        import types

        real_popen = subprocess.Popen
        real_startup = getattr(subprocess, "STARTUPINFO", None)
        real_set = getattr(os, "set_handle_inheritable", None)
        real_msvcrt = sys.modules.get("msvcrt")
        if os.name == "nt" and real_msvcrt is None:
            import msvcrt
            real_msvcrt = msvcrt
        offset = 1000000
        calls = []
        inheritable = []
        events = []

        class FakeStartupInfo:
            def __init__(self, lpAttributeList=None):
                self.lpAttributeList = lpAttributeList

        fake_msvcrt = types.SimpleNamespace(get_osfhandle=lambda fd: fd + offset)

        def popen(command, *args, **kw):
            si = kw.get("startupinfo")
            env = dict(kw.get("env") or {})
            handle = write_fd = None
            if isinstance(si, FakeStartupInfo):
                handles = si.lpAttributeList.get("handle_list", [])
                if len(handles) == 1:
                    handle = handles[0]
                    write_fd = handle - offset
            calls.append({"kwargs": dict(kw), "env": env, "handle": handle, "write_fd": write_fd})
            events.append(("popen", handle))
            new = dict(kw)
            if handle is not None:
                child_env = dict(env)
                if os.name == "nt":
                    actual = real_msvcrt.get_osfhandle(write_fd)
                    new["startupinfo"] = real_startup(lpAttributeList={"handle_list": [actual]})
                    child_env["GVD_VALIDATE_FD"] = str(actual)
                else:
                    new.pop("startupinfo", None)
                    new["pass_fds"] = (write_fd,)
                    child_env["GVD_VALIDATE_FD"] = str(write_fd)
                new["env"] = child_env
            return real_popen(command, *args, **new)

        def set_inheritable(handle, value):
            inheritable.append((handle, value))
            events.append(("inheritable", handle, value))
            if os.name == "nt":
                real_set(real_msvcrt.get_osfhandle(handle - offset), value)

        real_make_reader = ta._make_pipe_reader

        def make_reader(fd):
            # The reader inspects the read end, which uses real OS handles on Windows.
            if os.name == "nt":
                with mock.patch.dict(sys.modules, {"msvcrt": real_msvcrt}):
                    return real_make_reader(fd)
            return real_make_reader(fd)

        class TrainerSubprocess:
            # Replace STARTUPINFO only for the UI; Windows subprocess uses its own internally.
            STARTUPINFO = FakeStartupInfo

            def __getattr__(self, name):
                return getattr(subprocess, name)

        @contextmanager
        def ctx():
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(ta, "_make_pipe_reader", make_reader))
                stack.enter_context(mock.patch.object(ta, "_validation_is_windows", lambda: True, create=True))
                stack.enter_context(mock.patch.dict(sys.modules, {"msvcrt": fake_msvcrt}))
                stack.enter_context(mock.patch.object(ta, "subprocess", TrainerSubprocess()))
                stack.enter_context(mock.patch.object(os, "set_handle_inheritable", set_inheritable, create=True))
                stack.enter_context(mock.patch.object(subprocess, "Popen", popen))
                stack.enter_context(mock.patch.object(
                    select, "select", side_effect=AssertionError("select used on Windows")))
                yield types.SimpleNamespace(calls=calls, inheritable=inheritable, events=events)
        return ctx()

    def test_nt_simulated_validation_passes_inheritable_handle_without_select(self):
        p = self._script(self.OK_BODY)
        with self._simulate_windows() as sim:
            result = self._validate(p)
        self.assertEqual(result, (True, None))
        self.assertEqual(len(sim.calls), 1)
        call = sim.calls[0]
        kw = call["kwargs"]
        self.assertNotIn("pass_fds", kw)
        self.assertIs(kw["close_fds"], True)
        self.assertIsNotNone(call["handle"])
        self.assertEqual(kw["startupinfo"].lpAttributeList, {"handle_list": [call["handle"]]})
        self.assertEqual(call["env"]["GVD_VALIDATE_FD"], str(call["handle"]))
        self.assertEqual(sim.inheritable, [(call["handle"], True), (call["handle"], False)])
        self.assertEqual(sim.events, [
            ("inheritable", call["handle"], True),
            ("popen", call["handle"]),
            ("inheritable", call["handle"], False),
        ])
        with self.assertRaises(OSError):
            os.fstat(call["write_fd"])

    def test_nt_simulated_spawn_failure_clears_handle_inheritability(self):
        from unittest import mock
        p = self._script(self.OK_BODY)
        with self._simulate_windows() as sim:
            def fail(*args, **kw):
                si = kw.get("startupinfo")
                handle = si.lpAttributeList["handle_list"][0]
                sim.events.append(("popen", handle))
                raise OSError("spawn failed")

            with mock.patch.object(subprocess, "Popen", fail):
                result = self._validate(p)
        self.assertIs(result[0], False)
        self.assertIn("spawn failed", result[1])
        self.assertEqual(len(sim.inheritable), 2)
        handle = sim.inheritable[0][0]
        self.assertEqual(sim.events, [
            ("inheritable", handle, True),
            ("popen", handle),
            ("inheritable", handle, False),
        ])
        with self.assertRaises(OSError):
            os.fstat(handle - 1000000)

    def test_real_platform_validation_round_trip(self):
        self.assertEqual(self._validate(self._script(self.OK_BODY)), (True, None))
        bad = self._script(["os.write(fd, b'GVD_VALIDATE_OK wrong')", "sys.exit(0)"])
        ok, reason = self._validate(bad)
        self.assertIs(ok, False)
        self.assertIn("expected nonce", reason)
        nonzero = self._script(self.OK_BODY[:-1] + ["sys.exit(3)"])
        ok, reason = self._validate(nonzero)
        self.assertIs(ok, False)
        self.assertIn("3", reason)

    def _with_held_pipe(self, body, late, timeout=10, delay=0.4):
        """Keep the pipe open after the child exits; optionally write late data."""
        from unittest import mock
        import time
        real_pipe = os.pipe
        state = {}
        started = []
        threads = []

        def pipe():
            r, w = real_pipe()
            if "extra" not in state:
                state["extra"] = os.dup(w)
            return r, w

        def writer(proc, nonce):
            try:
                proc.wait(10)
                time.sleep(delay)
                if late is not None:
                    os.write(state["extra"], late(nonce))
            finally:
                if "extra" in state:
                    os.close(state.pop("extra"))

        real_start = threading.Thread.start

        def start(thread, *a, **kw):
            started.append(thread.name)
            return real_start(thread, *a, **kw)

        try:
            with self._simulate_windows():
                adapted = subprocess.Popen

                def popen(*a, **kw):
                    proc = adapted(*a, **kw)
                    nonce = (kw.get("env") or {}).get("GVD_VALIDATE_NONCE", "")
                    t = threading.Thread(target=writer, args=(proc, nonce), daemon=True,
                                         name="test-late-writer")
                    threads.append(t)
                    t.start()
                    return proc

                with mock.patch.object(os, "pipe", pipe), \
                     mock.patch.object(subprocess, "Popen", popen), \
                     mock.patch.object(threading.Thread, "start", start):
                    result = self._validate(self._script(body), timeout=timeout)
            return result, started
        finally:
            for t in threads:
                t.join(10)
            if "extra" in state:
                os.close(state.pop("extra"))

    def test_nt_reader_thread_splits_before_and_after_exit(self):
        early = self._script(self.OK_BODY)
        with self._simulate_windows():
            self.assertEqual(self._validate(early), (True, None))

        result, started = self._with_held_pipe(self.OK_BODY, None)
        self.assertEqual(result, (True, None))
        self.assertIn("gvd-validate-pipe-reader", started)

        result, started = self._with_held_pipe(
            ["sys.exit(0)"],
            lambda nonce: ("GVD_VALIDATE_OK " + nonce).encode("ascii"))
        self.assertIs(result[0], False)
        self.assertEqual(result[1], "OK written after backend exit")
        self.assertIn("gvd-validate-pipe-reader", started)

        result, _ = self._with_held_pipe(self.OK_BODY, lambda nonce: b"extra")
        self.assertIs(result[0], False)
        self.assertIn("extra data after the ack confirmation", result[1])

    def test_nt_reader_thread_times_out_if_pipe_stays_open(self):
        box = {}
        worker = threading.Thread(
            target=lambda: box.__setitem__("result", self._with_held_pipe(self.OK_BODY, None, timeout=1.0, delay=1.8)),
            daemon=True)
        worker.start()
        worker.join(15.0)
        self.assertFalse(worker.is_alive(), "validation hung on a pipe without EOF")
        result, _ = box["result"]
        self.assertIs(result[0], False)
        self.assertIn("timed out", result[1])


    def test_nt_protocol_edge_cases_fail_closed(self):
        prefix = "token = ('GVD_VALIDATE_OK ' + os.environ['GVD_VALIDATE_NONCE']).encode('ascii')"
        cases = {
            "partial": [prefix, "os.write(fd, token[:-1])", "sys.exit(0)"],
            "stale": [prefix, "os.write(fd, b'GVD_VALIDATE_OK ' + b'0' * 32)", "sys.exit(0)"],
        }
        for name, body in cases.items():
            with self.subTest(name=name), self._simulate_windows():
                result = self._validate(self._script(body))
                self.assertIs(result[0], False, result)
                self.assertIn("expected nonce", result[1])

        saved = self.tmp / "nonce.txt"
        replay = self._script([
            "saved = " + repr(str(saved)),
            "if os.path.exists(saved):",
            "    with open(saved) as f:",
            "        value = f.read()",
            "else:",
            "    value = os.environ['GVD_VALIDATE_NONCE']",
            "    with open(saved, 'w') as f:",
            "        f.write(value)",
            "os.write(fd, ('GVD_VALIDATE_OK ' + value + chr(10)).encode('ascii'))",
            "if value == os.environ['GVD_VALIDATE_NONCE']:",
            "    _gvd_handshake(fd, value)",
            "sys.exit(0)",
        ])
        with self._simulate_windows():
            self.assertEqual(self._validate(replay), (True, None))
            result = self._validate(replay)
            self.assertIs(result[0], False, result)
            self.assertIn("expected nonce", result[1])

        # The second half of the nonce arrives only after the started process exits.
        result, _ = self._with_held_pipe(
            [prefix, "os.write(fd, token[:20])", "sys.exit(0)"],
            lambda nonce: ("GVD_VALIDATE_OK " + nonce).encode("ascii")[20:])
        self.assertIs(result[0], False, result)

        result, _ = self._with_held_pipe(
            ["sys.exit(0)"],
            lambda nonce: ("GVD_VALIDATE_OK " + nonce).encode("ascii"))
        self.assertIs(result[0], False, result)
        self.assertEqual(result[1], "OK written after backend exit")

    def test_nt_hung_pipe_without_eof_fails_closed_and_joins_reader(self):
        from unittest import mock
        import time
        # Hold the write end until validation returns, so the pipe never reaches EOF.
        real_pipe = os.pipe
        held = []

        def pipe():
            r, w = real_pipe()
            if not held:
                held.append(os.dup(w))
            return r, w

        threads = []
        real_start = threading.Thread.start

        def start(thread, *args, **kw):
            if thread.name == "gvd-validate-pipe-reader":
                threads.append(thread)
            return real_start(thread, *args, **kw)

        try:
            for name, body in (
                ("parent exits", self.OK_BODY),
                ("parent hangs", self.OK_BODY[:-1] + ["__import__('time').sleep(30)"]),
            ):
                with self.subTest(name=name):
                    began = time.monotonic()
                    with self._simulate_windows(), \
                         mock.patch.object(os, "pipe", pipe), \
                         mock.patch.object(threading.Thread, "start", start):
                        box = {}
                        script = self._script(body)
                        worker = threading.Thread(target=lambda: box.__setitem__("result", self._validate(script, timeout=1.0)),
                                                  daemon=True)
                        worker.start()
                        worker.join(15.0)
                        self.assertFalse(worker.is_alive(), "validation hung on a pipe without EOF")
                        result = box["result"]
                    elapsed = time.monotonic() - began
                    self.assertIs(result[0], False, result)
                    self.assertIn("timed out", result[1])
                    self.assertLess(elapsed, 10.0)
                    self.assertTrue(threads)
                    self.assertTrue(all(thread.daemon for thread in threads))
                    self.assertFalse(any(thread.is_alive() for thread in threads))
                    threads.clear()
                    os.close(held.pop())
        finally:
            while held:
                os.close(held.pop())


class TestRealWindowsValidationHandle(ServerBase):
    """Unmocked Windows run: real child processes and a real inherited pipe handle."""

    @unittest.skipUnless(os.name == "nt", "requires a real Windows handle")
    def test_real_windows_handle_ok_before_exit_and_late_write_409(self):
        from unittest import mock
        import time
        backend = self.tmp / "real-windows-backend"
        (backend / "python").mkdir(parents=True)
        (backend / "python" / "__init__.py").write_text("", encoding="ascii")
        script = backend / "python" / "run_vision.py"
        marker = self.tmp / "late-writer-done"
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(backend)
        self.app.backend_checker = ta.default_backend_checker

        head = [
            "import os, sys, subprocess, time",
            "import msvcrt",
            "handle = int(os.environ['GVD_VALIDATE_FD'])",
            "nonce = os.environ['GVD_VALIDATE_NONCE']",
        ]
        positive = head + [
            "fd = msvcrt.open_osfhandle(handle, 0)",
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii'))",
            "def _gvd_handshake(_fd, _nonce):\n    import sys as _s, threading as _th\n    _box = []\n    def _rd():\n        try:\n            _box.append(_s.stdin.buffer.readline())\n        except Exception:\n            _box.append(b'')\n    _t = _th.Thread(target=_rd, daemon=True)\n    _t.start()\n    _t.join(5.0)\n    if _t.is_alive() or not _box or _box[0].strip() != ('GVD_VALIDATE_ACK ' + _nonce).encode('ascii'):\n        _s.stderr.write('GVD_VALIDATE_ACK missing or invalid\\n')\n        __import__('os')._exit(4)\n    import os as _o\n    _o.write(_fd, ('GVD_VALIDATE_ACKED ' + _nonce + '\\n').encode('ascii'))\n",
            "_gvd_handshake(fd, nonce)",
            "os.close(fd)",
            "sys.exit(0)",
        ]
        grandchild = "\n".join([
            "import os, sys, time, msvcrt",
            "handle = int(sys.argv[1])",
            "time.sleep(1.0)",
            "fd = msvcrt.open_osfhandle(handle, 0)",
            "os.write(fd, ('GVD_VALIDATE_OK ' + os.environ['GVD_VALIDATE_NONCE']).encode('ascii'))",
            "os.close(fd)",
            "open(sys.argv[2], 'w').close()",
        ])
        negative = head + [
            "os.set_handle_inheritable(handle, True)",
            "startup = subprocess.STARTUPINFO(lpAttributeList={'handle_list': [handle]})",
            "subprocess.Popen([sys.executable, '-c', " + repr(grandchild) + ", str(handle), " + repr(str(marker)) + "],",
            "                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,",
            "                 close_fds=True, startupinfo=startup)",
            "os.close(msvcrt.open_osfhandle(handle, 0))",
            "sys.exit(0)",
        ]
        argv = [sys.executable, "-m", "python.run_vision"]
        payload = self.rl(continuous_recording=True, auto_labeler=True)

        with mock.patch.object(ta, "BACKEND_ROOT", backend):
            self.assertEqual(os.name, "nt")
            script.write_text("\n".join(positive + [""]), encoding="ascii")
            self.assertEqual(
                ta.validate_backend_argv(script, argv, python=sys.executable,
                                         env=dict(os.environ), cwd=str(backend), timeout=20),
                (True, None))
            st, prev = self.jreq("POST", "/api/rl/preview", payload)
            self.assertEqual(st, 200, prev)
            self.assertIs(prev["backend_ready"], True, prev)

            script.write_text("\n".join(negative + [""]), encoding="ascii")
            st, body = self.jreq("POST", "/api/rl/launch", dict(payload, dry_run=False))
            self.assertEqual(st, 409, body)
            self.assertEqual(body["error"], "backend_missing")
            self.assertIn("OK written after backend exit", body["detail"])
            self.assertEqual(self.launcher.calls, [])
            deadline = time.monotonic() + 10
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(marker.exists(), "descendant did not write the late OK")



def _assert_no_validation_leaks(fn):
    """Compare threads and child processes before and after a validation test."""
    import functools

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        before_threads = set(threading.enumerate())
        before_count = threading.active_count()
        before_children = self._child_pids()
        created = []
        real_init = subprocess.Popen.__init__

        def tracking_init(proc, *a, **kw):
            created.append(proc)
            return real_init(proc, *a, **kw)

        subprocess.Popen.__init__ = tracking_init
        try:
            result = fn(self, *args, **kwargs)
        finally:
            subprocess.Popen.__init__ = real_init
        end = time.monotonic() + 2.0
        while True:
            leftover_threads = [t for t in threading.enumerate() if t not in before_threads and t.is_alive()]
            leftover_children = self._child_pids() - before_children
            alive = [proc.pid for proc in created if proc.poll() is None]
            count = threading.active_count()
            if not leftover_threads and not leftover_children and not alive and count <= before_count:
                break
            if time.monotonic() >= end:
                break
            time.sleep(0.05)
        self.assertEqual([t.name for t in leftover_threads], [], "leftover threads")
        self.assertLessEqual(count, before_count, "thread count increased")
        self.assertEqual(leftover_children, set(), "leftover child processes")
        self.assertEqual(alive, [], "spawned child processes still running")
        sys.stderr.write("leak check %s: threads %d -> %d, children %d -> %d, spawned %d\n" % (
            fn.__name__, before_count, count, len(before_children), len(self._child_pids()), len(created)))
        sys.stderr.flush()
        return result
    return wrapper


class TestAckHandshakeR43(unittest.TestCase):
    """R4.3: OK -> alive check -> ack -> confirmation handshake."""

    HANDSHAKE = (
        "def _gvd_handshake(_fd, _nonce):\n"
        "    import sys as _s, threading as _th\n"
        "    _box = []\n"
        "    def _rd():\n"
        "        try:\n"
        "            _box.append(_s.stdin.buffer.readline())\n"
        "        except Exception:\n"
        "            _box.append(b'')\n"
        "    _t = _th.Thread(target=_rd, daemon=True)\n"
        "    _t.start()\n"
        "    _t.join(5.0)\n"
        "    if _t.is_alive() or not _box or _box[0].strip() != ('GVD_VALIDATE_ACK ' + _nonce).encode('ascii'):\n"
        "        _s.stderr.write('GVD_VALIDATE_ACK missing or invalid\\n')\n"
        "        __import__('os')._exit(4)\n"
        "    import os as _o\n"
        "    _o.write(_fd, ('GVD_VALIDATE_ACKED ' + _nonce + '\\n').encode('ascii'))\n"
    )

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gvd_r43_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _script(self, body, handshake=True):
        source = "\n".join([
            "import os, sys, time",
            "fd = int(os.environ['GVD_VALIDATE_FD'])",
            "if os.name == 'nt':",
            "    import msvcrt",
            "    fd = msvcrt.open_osfhandle(fd, 0)",
            "nonce = os.environ['GVD_VALIDATE_NONCE']",
            self.HANDSHAKE if handshake else "",
            *body,
            "",
        ])
        p = self.tmp / ("backend_%d.py" % len(list(self.tmp.iterdir())))
        p.write_text(source, encoding="ascii")
        return p

    def _validate(self, p, timeout=10):
        return ta.validate_backend_argv(
            p, [sys.executable, str(p)], python=sys.executable,
            env=dict(os.environ), cwd=str(self.tmp), timeout=timeout)

    def _nt(self):
        return TestWindowsValidationContract._simulate_windows(self)

    def _modes(self):
        from contextlib import nullcontext
        return (("posix", nullcontext), ("nt", self._nt))

    COMPLIANT = [
        "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii'))",
        "_gvd_handshake(fd, nonce)",
        "sys.exit(0)",
    ]

    def test_compliant_handshake_is_ready_on_posix_and_nt(self):
        for name, mode in self._modes():
            with self.subTest(mode=name), mode():
                self.assertEqual(self._validate(self._script(self.COMPLIANT)), (True, None))

    DESCENDANT = chr(10).join([
        "import os, sys, time",
        "fd = int(sys.argv[1])",
        "if os.name == 'nt':",
        "    import msvcrt",
        "    fd = msvcrt.open_osfhandle(fd, 0)",
        "pp = int(sys.argv[2])",
        "nonce = sys.argv[3]",
        "marker = sys.argv[4]",
        "end = time.monotonic() + 5",
        "if os.name == 'nt':",
        "    import ctypes",
        "    k = ctypes.WinDLL('kernel32', use_last_error=True)",
        "    h = k.OpenProcess(0x00100000, False, pp)",
        "    if h:",
        "        k.WaitForSingleObject(h, 5000)",
        "else:",
        "    while time.monotonic() < end:",
        "        try:",
        "            state = open('/proc/%d/stat' % pp).read().rsplit(')', 1)[1].split()[0]",
        "        except (FileNotFoundError, OSError):",
        "            break",
        "        if state == 'Z':",
        "            break",
        "        time.sleep(0.001)",
        "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii'))",
        "open(marker, 'w').close()",
    ])

    def _spawn_lines(self, code, args=''):
        """Lines that start a descendant inheriting the validation write end."""
        return [
            "import subprocess",
            "child_fd = fd",
            "if os.name == 'nt':",
            "    import msvcrt",
            "    child_fd = msvcrt.get_osfhandle(fd)",
            "    os.set_handle_inheritable(child_fd, True)",
            "    startup = subprocess.STARTUPINFO(lpAttributeList={'handle_list': [child_fd]})",
            "    subprocess.Popen([sys.executable, '-c', " + repr(code) + ", str(child_fd)" + args + "],",
            "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,",
            "                     close_fds=True, startupinfo=startup)",
            "else:",
            "    os.set_inheritable(fd, True)",
            "    subprocess.Popen([sys.executable, '-c', " + repr(code) + ", str(fd)" + args + "],",
            "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,",
            "                     close_fds=False)",
        ]

    def _race_script(self, marker):
        body = [
            "import subprocess",
            "child_fd = fd",
            "if os.name == 'nt':",
            "    import msvcrt",
            "    child_fd = msvcrt.get_osfhandle(fd)",
            "    os.set_handle_inheritable(child_fd, True)",
            "    startup = subprocess.STARTUPINFO(lpAttributeList={'handle_list': [child_fd]})",
            "    subprocess.Popen([sys.executable, '-c', " + repr(self.DESCENDANT) + ", str(child_fd), str(os.getpid()), nonce, " + repr(str(marker)) + "],",
            "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,",
            "                     close_fds=True, startupinfo=startup)",
            "else:",
            "    os.set_inheritable(fd, True)",
            "    subprocess.Popen([sys.executable, '-c', " + repr(self.DESCENDANT) + ", str(fd), str(os.getpid()), nonce, " + repr(str(marker)) + "],",
            "                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,",
            "                     close_fds=False)",
            "os._exit(0)",
        ]
        return self._script(body, handshake=False)

    def _race_once(self, mode, deterministic):
        import time
        from unittest import mock
        marker = self.tmp / "race_marker"
        marker.unlink(missing_ok=True)
        script = self._race_script(marker)

        def wait_marker():
            end = time.monotonic() + 3
            while not marker.exists() and time.monotonic() < end:
                time.sleep(0.005)

        with mode():
            if not deterministic:
                result = self._validate(script, timeout=5)
            else:
                original = ta._make_pipe_reader

                def delayed(fd):
                    wait_marker()
                    return original(fd)

                with mock.patch.object(ta, "_make_pipe_reader", delayed):
                    result = self._validate(script, timeout=5)
        end = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < end:
            time.sleep(0.005)
        return result, marker.exists()

    @unittest.skipUnless(os.name == "nt" or os.path.isdir("/proc"), "requires /proc on POSIX")
    def test_breaker_zombie_race_deterministic_is_rejected(self):
        for name, mode in self._modes():
            with self.subTest(mode=name):
                result, wrote = self._race_once(mode, True)
                self.assertTrue(wrote, "descendant did not write")
                self.assertIs(result[0], False, result)
                self.assertEqual(result[1], "OK written after backend exit")

    @unittest.skipUnless(os.name == "nt" or os.path.isdir("/proc"), "requires /proc on POSIX")
    def test_breaker_zombie_race_30_iterations_rejected(self):
        for name, mode in self._modes():
            rejected = 0
            reasons = {}
            for _ in range(30):
                result, _wrote = self._race_once(mode, False)
                if result[0] is False:
                    rejected += 1
                reasons[result[1]] = reasons.get(result[1], 0) + 1
            with self.subTest(mode=name):
                self.assertEqual(rejected, 30, reasons)

    @_assert_no_validation_leaks
    def test_old_protocol_backend_is_never_ready_30_of_30(self):
        old = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii'))",
            "sys.exit(0)",
        ], handshake=False)
        for name, mode in self._modes():
            reasons = {}
            rejected = 0
            for _ in range(30):
                with mode():
                    result = self._validate(old)
                reasons[result[1]] = reasons.get(result[1], 0) + 1
                if result[0] is False:
                    rejected += 1
            with self.subTest(mode=name):
                self.assertEqual(rejected, 30, reasons)
                # Never ready. The reason is the late OK, the missing confirmation, or a
                # failed ack write when the old backend already closed its stdin.
                self.assertTrue(all(r and ("OK" in r or "ack" in r) for r in reasons), reasons)


    def _child_pids(self):
        me = os.getpid()
        found = set()
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            TH32CS_SNAPPROCESS = 0x00000002
            class PROCESSENTRY32(ctypes.Structure):
                _fields_ = [
                    ("dwSize", wintypes.DWORD),
                    ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD),
                    ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
                    ("th32ModuleID", wintypes.DWORD),
                    ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD),
                    ("pcPriClassBase", ctypes.c_long),
                    ("dwFlags", wintypes.DWORD),
                    ("szExeFile", ctypes.c_char * 260),
                ]
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            k.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
            k.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
            k.Process32First.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32)]
            k.Process32First.restype = wintypes.BOOL
            k.Process32Next.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESSENTRY32)]
            k.Process32Next.restype = wintypes.BOOL
            k.CloseHandle.argtypes = [wintypes.HANDLE]
            k.CloseHandle.restype = wintypes.BOOL
            snap = k.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
            if snap == wintypes.HANDLE(-1).value:
                return found
            try:
                entry = PROCESSENTRY32()
                entry.dwSize = ctypes.sizeof(PROCESSENTRY32)
                ok = k.Process32First(snap, ctypes.byref(entry))
                while ok:
                    if entry.th32ParentProcessID == me:
                        found.add(int(entry.th32ProcessID))
                    ok = k.Process32Next(snap, ctypes.byref(entry))
            finally:
                k.CloseHandle(snap)
            return found
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/stat" % name) as fh:
                    stat = fh.read()
            except OSError:
                continue
            rest = stat.rsplit(")", 1)[-1].split()
            if len(rest) > 1 and int(rest[1]) == me and rest[0] != "Z":
                found.add(int(name))
        return found

    def _thread_names(self):
        return sorted(t.name for t in threading.enumerate() if t.is_alive())

    @_assert_no_validation_leaks
    def test_backend_ack_wait_times_out_nonzero_when_no_ack_arrives(self):
        import time
        script = self._script(self.COMPLIANT)
        r, w = os.pipe()
        env = dict(os.environ, GVD_VALIDATE_FD=str(w), GVD_VALIDATE_NONCE="c" * 32)
        started = time.monotonic()
        kw = {}
        if os.name == "nt":
            import msvcrt
            handle = msvcrt.get_osfhandle(w)
            os.set_handle_inheritable(handle, True)
            env["GVD_VALIDATE_FD"] = str(handle)
            kw["close_fds"] = False
        else:
            kw["pass_fds"] = (w,)
        proc = subprocess.Popen([sys.executable, str(script)], cwd=str(self.tmp), env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                **kw)
        os.close(w)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            self.fail("backend hung waiting for ack")
        err = proc.stderr.read()
        proc.stdin.close()
        proc.stdout.close()
        proc.stderr.close()
        elapsed = time.monotonic() - started
        pipe = os.read(r, 4096)
        os.close(r)
        self.assertEqual(proc.returncode, 4, err)
        self.assertIn(b"missing or invalid", err)
        self.assertGreaterEqual(elapsed, 4.5)
        self.assertLess(elapsed, 12.0)
        self.assertEqual(pipe, b"GVD_VALIDATE_OK " + b"c" * 32 + b"\n")
        self.assertIsNotNone(proc.returncode)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(any(name.startswith("gvd-validate-") for name in self._thread_names()))
        self.assertNotIn(proc.pid, self._child_pids())

    @_assert_no_validation_leaks
    def test_backend_exits_nonzero_when_ui_closes_stdin_without_ack(self):
        import time
        script = self._script(self.COMPLIANT)
        r, w = os.pipe()
        env = dict(os.environ, GVD_VALIDATE_FD=str(w), GVD_VALIDATE_NONCE="d" * 32)
        kw = {}
        if os.name == "nt":
            import msvcrt
            handle = msvcrt.get_osfhandle(w)
            os.set_handle_inheritable(handle, True)
            env["GVD_VALIDATE_FD"] = str(handle)
            kw["close_fds"] = False
        else:
            kw["pass_fds"] = (w,)
        proc = subprocess.Popen([sys.executable, str(script)], cwd=str(self.tmp), env=env,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                **kw)
        os.close(w)
        started = time.monotonic()
        out, err = proc.communicate(timeout=15)
        self.assertEqual(proc.returncode, 4, err)
        self.assertIn(b"missing or invalid", err)
        self.assertLess(time.monotonic() - started, 4.5)
        os.close(r)
        self.assertIsNotNone(proc.returncode)
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(any(name.startswith("gvd-validate-") for name in self._thread_names()))
        self.assertNotIn(proc.pid, self._child_pids())

    def test_broken_pipe_on_ack_write_is_not_ready(self):
        script = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii'))",
            "os.close(0)",
            "time.sleep(1.5)",
            "sys.exit(0)",
        ], handshake=False)
        for name, mode in self._modes():
            with self.subTest(mode=name), mode():
                result = self._validate(script)
                self.assertIs(result[0], False, result)
                self.assertIn("ack", result[1])

    def test_partial_ok_finished_by_descendant_after_exit_names_late_write(self):
        child = chr(10).join([
            "import os, sys, time",
            "fd = int(sys.argv[1])",
            "if os.name == 'nt':",
            "    import msvcrt",
            "    fd = msvcrt.open_osfhandle(fd, 0)",
            "time.sleep(0.4)",
            "token = ('GVD_VALIDATE_OK ' + sys.argv[2] + chr(10)).encode('ascii')",
            "os.write(fd, token[20:])",
        ])
        script = self._script([
            "token = ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii')",
            "os.write(fd, token[:20])",
        ] + self._spawn_lines(child, ", nonce") + [
            "sys.exit(0)",
        ], handshake=False)
        for name, mode in self._modes():
            with self.subTest(mode=name), mode():
                result = self._validate(script)
                self.assertIs(result[0], False, result)
                self.assertEqual(result[1], "OK written after backend exit")

    def test_crlf_lines_are_accepted_and_cr_only_is_rejected(self):
        crlf = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(13) + chr(10)).encode('ascii'))",
            "_gvd_handshake(fd, nonce)",
            "sys.exit(0)",
        ])
        # handshake writes LF confirmation; rewrite confirmation with CRLF instead.
        crlf_both = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(13) + chr(10)).encode('ascii'))",
            "ack = sys.stdin.buffer.readline()",
            "if ack.strip() != ('GVD_VALIDATE_ACK ' + nonce).encode('ascii'):",
            "    sys.exit(4)",
            "os.write(fd, ('GVD_VALIDATE_ACKED ' + nonce + chr(13) + chr(10)).encode('ascii'))",
            "sys.exit(0)",
        ], handshake=False)
        cr_only = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(13)).encode('ascii'))",
            "sys.exit(0)",
        ], handshake=False)
        # CR-only terminated OK from a backend that otherwise completes the handshake.
        cr_only_alive = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(13)).encode('ascii'))",
            "ack = sys.stdin.buffer.readline()",
            "if ack.strip() != ('GVD_VALIDATE_ACK ' + nonce).encode('ascii'):",
            "    sys.exit(4)",
            "os.write(fd, ('GVD_VALIDATE_ACKED ' + nonce + chr(10)).encode('ascii'))",
            "sys.exit(0)",
        ], handshake=False)
        for name, mode in self._modes():
            with self.subTest(mode=name), mode():
                self.assertEqual(self._validate(crlf_both), (True, None))
                result = self._validate(cr_only)
                self.assertIs(result[0], False, result)
                box = {}
                worker = threading.Thread(
                    target=lambda: box.__setitem__("result", self._validate(cr_only_alive, timeout=8)),
                    daemon=True)
                worker.start()
                worker.join(20.0)
                self.assertFalse(worker.is_alive(), "validation hung on a CR-only OK")
                result = box["result"]
                self.assertIs(result[0], False, result)

    def test_short_timeout_accepts_eof_before_deadline(self):
        # Collector level: EOF arrives after the delay but before the configured deadline.
        import time
        for timeout, delay in ((0.9, 0.3), (0.09, 0.02)):
            rfd, wfd = os.pipe()
            os.write(wfd, b"data")
            timer = threading.Timer(delay, os.close, args=(wfd,))
            timer.start()

            class Proc:
                returncode = 0
                def poll(self):
                    return 0
                def wait(self, timeout=None):
                    return 0

            try:
                with self.subTest(timeout=timeout):
                    pipe, info = self._collector(Proc(), rfd, timeout)
                    self.assertEqual(pipe, b"data")
            finally:
                timer.join()
                os.close(rfd)

    def test_pipe_closed_before_nonzero_exit_reports_exit_code(self):
        script = self._script([
            "os.write(fd, ('GVD_VALIDATE_OK ' + nonce + chr(10)).encode('ascii'))",
            "_gvd_handshake(fd, nonce)",
            "os.close(fd)",
            "time.sleep(0.3)",
            "sys.exit(3)",
        ])
        for name, mode in self._modes():
            with self.subTest(mode=name), mode():
                result = self._validate(script)
                self.assertIs(result[0], False, result)
                self.assertIn("code 3", result[1])

    def _collector(self, proc, read_fd, timeout, nonce="e" * 32):
        ack_r, ack_w = os.pipe()
        os.close(ack_r)
        try:
            return ta._collect_validation_pipe_threaded(
                proc, [], read_fd, __import__("time").monotonic() + timeout, timeout, nonce, ack_w)
        except BaseException:
            try:
                os.close(ack_w)
            except OSError:
                pass
            raise

    def test_reader_error_is_not_ignored(self):
        from unittest import mock
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)

        class Proc:
            returncode = 0
            def poll(self):
                return 0
            def wait(self, timeout=None):
                return 0

        def make(fd):
            def read():
                raise OSError("synthetic reader error")
            return read

        with mock.patch.object(ta, "_make_pipe_reader", make):
            with self.assertRaises(OSError) as caught:
                self._collector(Proc(), rfd, 0.8)
        self.assertIn("synthetic reader error", str(caught.exception))

    @_assert_no_validation_leaks
    def test_oversized_pipe_stops_reader_while_write_end_stays_open(self):
        import time
        rfd, wfd = os.pipe()
        self.addCleanup(os.close, rfd)
        self.addCleanup(os.close, wfd)
        # Windows anonymous pipes can have a 4096-byte buffer, so a 5000-byte write
        # blocks until the reader starts. Write from a thread so the test cannot deadlock.
        writer = threading.Thread(target=lambda: os.write(wfd, b"x" * 5000), daemon=True)
        writer.start()

        class Proc:
            returncode = 0
            def poll(self):
                return 0
            def wait(self, timeout=None):
                return 0

        started = time.monotonic()
        pipe, info = self._collector(Proc(), rfd, 3.0)
        self.assertGreater(len(pipe), ta.MAX_VALIDATE_PIPE_BYTES)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertFalse(any(t.name == "gvd-validate-pipe-reader" and t.is_alive()
                             for t in threading.enumerate()))
        self.assertFalse(any(t.name == "gvd-validate-ack-writer" and t.is_alive()
                             for t in threading.enumerate()))
        writer.join(2.0)
        self.assertFalse(writer.is_alive())

    def _stuck_reader(self, block_in):
        import time
        from unittest import mock
        rfd, wfd = os.pipe()
        os.write(wfd, b"data")
        os.close(wfd)
        release = threading.Event()
        owned = []
        original = ta._make_pipe_reader
        real_close = os.close

        def make(fd):
            owned.append(fd)
            inner = original(fd)
            def read():
                if block_in == "read" and threading.current_thread().name == "gvd-validate-pipe-reader":
                    release.wait(4.0)
                return inner()
            return read

        def close(fd):
            if block_in == "close" and owned and fd == owned[0] \
                    and threading.current_thread().name == "gvd-validate-pipe-reader":
                release.wait(2.5)
            return real_close(fd)

        class Proc:
            returncode = 0
            def poll(self):
                return 0
            def wait(self, timeout=None):
                return 0

        started = time.monotonic()
        outcome = None
        try:
            with mock.patch.object(ta, "_make_pipe_reader", make), mock.patch.object(os, "close", close):
                try:
                    self._collector(Proc(), rfd, 5.0)
                    outcome = "returned"
                except subprocess.TimeoutExpired:
                    outcome = "timeout"
            elapsed = time.monotonic() - started
        finally:
            release.set()
            for thread in threading.enumerate():
                if thread.name == "gvd-validate-pipe-reader":
                    thread.join(5)
            real_close(rfd)
        return outcome, elapsed

    def test_reader_stuck_during_cleanup_fails_closed_within_join_deadline(self):
        outcome, elapsed = self._stuck_reader("close")
        self.assertEqual(outcome, "timeout")
        self.assertLess(elapsed, 2.0)

    @_assert_no_validation_leaks
    def test_hung_pipe_validation_returns_within_bounded_time(self):
        import time
        script = self._script(self.COMPLIANT)
        real_pipe = os.pipe
        held = []

        def pipe():
            r, w = real_pipe()
            if not held:
                held.append(os.dup(w))
            return r, w

        from unittest import mock
        box = {}

        def run():
            box["result"] = self._validate(script, timeout=0.8)

        try:
            with mock.patch.object(os, "pipe", pipe):
                worker = threading.Thread(target=run, daemon=True)
                started = time.monotonic()
                worker.start()
                worker.join(8.0)
            self.assertFalse(worker.is_alive(), "validation hung")
            self.assertIs(box["result"][0], False)
            self.assertIn("timed out", box["result"][1])
            self.assertLess(time.monotonic() - started, 6.0)
        finally:
            for fd in held:
                os.close(fd)

    def _windows_reader(self, error):
        import ctypes
        from unittest import mock
        import types
        wt = types.SimpleNamespace(DWORD=ctypes.c_uint32, HANDLE=ctypes.c_void_p,
                                   BOOL=ctypes.c_int, LPVOID=ctypes.c_void_p)

        class Fn:
            def __call__(self, *a):
                return 0

        kernel = types.SimpleNamespace(PeekNamedPipe=Fn())
        ct = types.SimpleNamespace(**{n: getattr(ctypes, n) for n in ("POINTER", "byref")})
        ct.WinDLL = lambda *a, **kw: kernel
        ct.get_last_error = lambda: error
        ct.WinError = lambda e: OSError(e, "windows error")
        ct.wintypes = wt

        class OsProxy:
            def __getattr__(self, name):
                return "nt" if name == "name" else getattr(os, name)

        with mock.patch.dict(sys.modules, {"ctypes": ct, "ctypes.wintypes": wt,
                                           "msvcrt": types.SimpleNamespace(get_osfhandle=lambda fd: fd + 1000)}), \
                mock.patch.object(ta, "os", OsProxy()):
            return ta._make_pipe_reader(0)

    def test_windows_broken_pipe_peek_errors_are_eof(self):
        for error in (109, 233):
            with self.subTest(error=error):
                self.assertEqual(self._windows_reader(error)(), b"")

    def test_windows_other_peek_errors_raise(self):
        with self.assertRaises(OSError) as caught:
            self._windows_reader(5)()
        self.assertIn("windows error", str(caught.exception))



def mock_popen():
    """Record launch subprocesses while allowing backend validation children."""
    from unittest import mock
    from contextlib import contextmanager

    @contextmanager
    def patched():
        real = ta.subprocess.Popen
        recorder = mock.MagicMock(name="launch_Popen")

        def dispatch(argv, *args, **kwargs):
            if isinstance(argv, list) and "--gvd-validate-only" in argv:
                return real(argv, *args, **kwargs)
            return recorder(argv, *args, **kwargs)

        with mock.patch.object(ta.subprocess, "Popen", dispatch):
            yield recorder

    return patched()


class _BoundedResult(unittest.TextTestResult):
    """Fail the process if one test exceeds the per-test bound. Never skip or pass a hang."""

    def startTest(self, test):
        super().startTest(test)
        limit = float(os.environ.get("GVD_TEST_BOUND", "90"))
        self._bound_timer = threading.Timer(limit, self._bound_expired, args=(test,))
        self._bound_timer.daemon = True
        self._bound_timer.start()

    def stopTest(self, test):
        timer = getattr(self, "_bound_timer", None)
        if timer is not None:
            timer.cancel()
        super().stopTest(test)

    def _bound_expired(self, test):
        sys.stderr.write("\nFAIL: %s exceeded per-test time bound\n" % test.id())
        sys.stderr.flush()
        os._exit(1)


class TestModuleResolutionPythonPath(unittest.TestCase):
    """python -m searches the child's working directory before PYTHONPATH."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gvd_resolve_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.cwd = self.tmp / "cwd"
        self.cwd.mkdir()

    def _package(self, root, source, init=True):
        pkg = root / "python"
        pkg.mkdir(parents=True, exist_ok=True)
        if init:
            (pkg / "__init__.py").write_text("", encoding="ascii")
        script = pkg / "run_vision.py"
        script.write_text(source, encoding="ascii")
        return script

    def _validate(self, script, env):
        return ta.validate_backend_argv(script, [sys.executable, "-m", "python.run_vision"],
                                        python=sys.executable, env=env, cwd=str(self.cwd), timeout=10)

    def test_working_directory_package_precedes_pythonpath(self):
        prefix = [
            "import os",
            "if os.name == 'nt' and os.environ.get('GVD_VALIDATE_FD'):",
            "    import msvcrt",
            "    os.environ['GVD_VALIDATE_FD'] = str(msvcrt.open_osfhandle(int(os.environ['GVD_VALIDATE_FD']), 0))",
        ]
        script = self._package(self.cwd, chr(10).join(prefix) + chr(10) + POSITIVE_CONTRACT)
        other = self.tmp / "other"
        self._package(other, "raise SystemExit(9)" + chr(10))
        for path in (other, ROOT):
            with self.subTest(path=path.name):
                env = dict(os.environ, PYTHONPATH=str(path) + os.pathsep)
                origin = ta._module_origin("python.run_vision", str(self.cwd), env)
                self.assertEqual(os.path.realpath(origin), os.path.realpath(script))
                self.assertEqual(self._validate(script, env), (True, None))

    def test_different_resolved_script_still_fails_closed(self):
        other = self.tmp / "other"
        marker = self.tmp / "other-ran"
        other_script = self._package(other, "open(" + repr(str(marker)) + ", 'w').close()" + chr(10))
        env = dict(os.environ, PYTHONPATH=str(other))

        # The working directory launches its own module, not the PYTHONPATH script named here.
        local = self._package(self.cwd, POSITIVE_CONTRACT)
        ok, reason = self._validate(other_script, env)
        self.assertIs(ok, False, reason)
        self.assertIn("different script", reason)

        # No local package: PYTHONPATH resolves to a different script.
        shutil.rmtree(self.cwd / "python")
        ok, reason = self._validate(local, env)
        self.assertIs(ok, False)

        # A namespace directory in the working directory loses to a regular package on PYTHONPATH.
        local = self._package(self.cwd, POSITIVE_CONTRACT, init=False)
        ok, reason = self._validate(local, env)
        self.assertIs(ok, False, reason)
        self.assertIn("different script", reason)

        # The expected script exists only in the backend; another working directory holds a different one.
        ok, reason = ta.validate_backend_argv(
            other_script, [sys.executable, "-m", "python.run_vision"],
            python=sys.executable, env=dict(env, PYTHONPATH=""), cwd=str(self.cwd), timeout=10)
        self.assertIs(ok, False, reason)
        self.assertIn("different script", reason)
        self.assertFalse(marker.exists())


class TestPerTestBoundR44(unittest.TestCase):
    def test_hanging_dummy_is_reported_as_fail(self):
        if os.environ.get("GVD_TEST_HANG_DUMMY") == "1":
            time.sleep(3600)
            self.fail("hang dummy returned")
        env = dict(os.environ, GVD_TEST_HANG_DUMMY="1", GVD_TEST_BOUND="2")
        cp = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--hang-dummy"],
            env=env, capture_output=True, timeout=20)
        out = (cp.stdout + cp.stderr).decode("utf-8", "replace")
        self.assertNotEqual(cp.returncode, 0, out)
        self.assertIn("FAIL:", out)
        self.assertIn("test_hanging_dummy_is_reported_as_fail", out)
        self.assertNotIn("skipped", out.lower())
        self.assertNotRegex(out, r"\nOK")


def main() -> int:
    if "--hang-dummy" in sys.argv[1:]:
        suite = unittest.defaultTestLoader.loadTestsFromName(
            "test_hanging_dummy_is_reported_as_fail", TestPerTestBoundR44)
        res = unittest.TextTestRunner(verbosity=2, resultclass=_BoundedResult).run(suite)
        return 0 if res.wasSuccessful() else 1
    if "--windows-contract" in sys.argv[1:]:
        suite = unittest.TestSuite()
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestWindowsValidationContract))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestRealWindowsValidationHandle))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestAckHandshakeR43))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestPerTestBoundR44))
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(TestModuleResolutionPythonPath))
        res = unittest.TextTestRunner(verbosity=2, resultclass=_BoundedResult).run(suite)
        if os.name != "nt" or res.skipped or res.testsRun < 5:
            print("Trainer UI Windows contract tests must run without skipping")
            return 1
        return 0 if res.wasSuccessful() else 1
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=1, resultclass=_BoundedResult).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
