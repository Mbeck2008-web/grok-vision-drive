#!/usr/bin/env python3
"""Adversarial fail-first + property/fuzz test suite for unattended training autosave."""
from __future__ import annotations

import io
import json
import math
import os
import random
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from python.train.unattended_runner import (
    METRICS_FILENAME,
    MISTAKES_FILENAME,
    SCHEMA_VERSION,
    STATUS_FILENAME,
    SUMMARY_FILENAME,
    VALID_STATES,
    GpuJobLock,
    GpuLockError,
    UnattendedTrainRunner,
    append_jsonl,
    atomic_write_json,
    cleanup_stale_tmp_files,
    is_pid_alive,
    load_run_state,
    main as cli_main,
    read_jsonl_tolerant,
    ResumeConflictError,
    sanitize_json_value,
)

try:
    from hypothesis import given, settings, strategies as st
    _HAS_HYPOTHESIS = True
except Exception:
    _HAS_HYPOTHESIS = False


class _FakeScalar:
    def __init__(self, val):
        self._val = val

    def item(self):
        return self._val


class TestSanitizeAndAtomicIO(unittest.TestCase):
    def test_sanitize_non_finite_and_nested_types(self):
        cyc = []
        cyc.append(cyc)
        raw = {
            "nan": float("nan"),
            "pos_inf": float("inf"),
            "neg_inf": float("-inf"),
            "ok": 1.25,
            "flag": True,
            "int_val": 42,
            "path": Path("/tmp/ckpt.pt"),
            "bytes": b"abc",
            "tuple": (1, float("nan"), _FakeScalar(3.5), _FakeScalar(float("inf"))),
            "set": {2, 1},
            "cycle": cyc,
            123: "int_key",
        }
        clean = sanitize_json_value(raw)
        encoded = json.dumps(clean, allow_nan=False)
        decoded = json.loads(encoded)
        self.assertIsNone(decoded["nan"])
        self.assertIsNone(decoded["pos_inf"])
        self.assertIsNone(decoded["neg_inf"])
        self.assertEqual(decoded["ok"], 1.25)
        self.assertIs(decoded["flag"], True)
        self.assertEqual(decoded["int_val"], 42)
        self.assertEqual(decoded["path"], os.fspath(Path("/tmp/ckpt.pt")))
        self.assertEqual(decoded["bytes"], "abc")
        self.assertEqual(decoded["tuple"], [1, None, 3.5, None])
        self.assertEqual(decoded["set"], [1, 2])
        self.assertEqual(decoded["cycle"], [None])
        self.assertEqual(decoded["123"], "int_key")

    def test_atomic_write_json_preserves_previous_and_cleans_tmp_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "status.json"
            atomic_write_json(target, {"step": 1, "loss": float("nan")})
            before = target.read_text(encoding="utf-8")
            self.assertEqual(json.loads(before), {"loss": None, "step": 1})

            with mock.patch("os.replace", side_effect=OSError("simulated power cut")):
                with self.assertRaises(OSError):
                    atomic_write_json(target, {"step": 2})

            self.assertEqual(target.read_text(encoding="utf-8"), before)
            leftovers = [p.name for p in Path(td).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

            with mock.patch("os.fsync", side_effect=OSError("fsync fail")):
                with self.assertRaises(OSError):
                    atomic_write_json(target, {"step": 3})

            self.assertEqual(target.read_text(encoding="utf-8"), before)
            leftovers = [p.name for p in Path(td).iterdir() if ".tmp." in p.name]
            self.assertEqual(leftovers, [])

    def test_append_jsonl_calls_fsync_and_sanitizes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "metrics.jsonl"
            fsync_calls = []
            real_fsync = os.fsync

            def _spy_fsync(fd):
                fsync_calls.append(fd)
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=_spy_fsync):
                append_jsonl(path, {"step": 1, "loss": float("inf")})
                append_jsonl(path, {"step": 2, "loss": 0.25})

            self.assertEqual(len(fsync_calls), 2)
            lines = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), {"loss": None, "step": 1})
            self.assertEqual(json.loads(lines[1]), {"loss": 0.25, "step": 2})



    def test_sanitize_deep_nesting_capped(self):
        nested = "leaf"
        for _ in range(40):
            nested = [nested]
        clean = sanitize_json_value(nested)
        # Walk down 33 levels -> must terminate in None
        cur = clean
        depth = 0
        while isinstance(cur, list):
            cur = cur[0]
            depth += 1
        self.assertEqual(depth, 33)
        self.assertIsNone(cur)

    def test_atomic_write_json_uses_o_excl(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "excl.json"
            flags_seen = []
            real_open = os.open

            def _spy_open(path, flags, *args, **kwargs):
                flags_seen.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch("os.open", side_effect=_spy_open):
                atomic_write_json(target, {"ok": True})
            self.assertTrue(flags_seen)
            self.assertTrue(flags_seen[0] & os.O_EXCL)


class TestRecoveryAndTolerantJSONL(unittest.TestCase):
    def test_read_jsonl_tolerant_truncated_corrupt_blank_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.jsonl"
            recs, corrupt = read_jsonl_tolerant(missing)
            self.assertEqual(recs, [])
            self.assertEqual(corrupt, 0)

            path = Path(td) / "metrics.jsonl"
            path.write_text(
                '{"step": 1, "epoch": 0}\n'
                '\n'
                '   \n'
                '{bad mid-file json\n'
                '[1, 2, 3]\n'
                '{"step": 2, "epoch": 1, "checkpoint": "ckpt_2.pt"}\n'
                '{"step": 3, "trunc',
                encoding="utf-8",
            )
            recs, corrupt = read_jsonl_tolerant(path)
            self.assertEqual(len(recs), 2)
            self.assertEqual(corrupt, 3)
            self.assertEqual(recs[0]["step"], 1)
            self.assertEqual(recs[1]["step"], 2)

    def test_load_run_state_orphaned_and_tmp_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_orphan"
            run_dir.mkdir()
            atomic_write_json(
                run_dir / STATUS_FILENAME,
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": "r1",
                    "job_name": "lora_v1",
                    "state": "running",
                    "pid": 99999999,
                    "step": 10,
                    "epoch": 1,
                    "latest_checkpoint": "ckpt_10.pt",
                    "metrics_count": 2,
                    "mistakes_count": 1,
                    "resume_count": 0,
                },
            )
            (run_dir / ".status.json.tmp.1234.abcd").write_text("{partial", encoding="utf-8")
            (run_dir / METRICS_FILENAME).write_text(
                '{"step": 10, "epoch": 1}\n'
                '{"step": 12, "epoch": 1, "checkpoint": "ckpt_12.pt"}\n'
                '{"step": 13, "broken',
                encoding="utf-8",
            )
            (run_dir / MISTAKES_FILENAME).write_text(
                '{"step": 11, "epoch": 1, "label": "off_road"}\n',
                encoding="utf-8",
            )

            st_before = load_run_state(run_dir, cleanup_tmp=False, pid_alive_fn=lambda _p: False)
            self.assertTrue(st_before["exists"])
            self.assertTrue(st_before["orphaned"])
            self.assertTrue(st_before["recoverable"])
            self.assertEqual(st_before["state"], "interrupted")
            self.assertEqual(st_before["step"], 12)
            self.assertEqual(st_before["epoch"], 1)
            self.assertEqual(st_before["latest_checkpoint"], "ckpt_12.pt")
            self.assertEqual(st_before["metrics_count"], 2)
            self.assertEqual(st_before["mistakes_count"], 1)
            self.assertEqual(st_before["corrupt_metrics_lines"], 1)
            self.assertEqual(st_before["corrupt_mistakes_lines"], 0)
            self.assertEqual(st_before["stale_tmp_files"], [".status.json.tmp.1234.abcd"])
            self.assertTrue((run_dir / ".status.json.tmp.1234.abcd").exists())

            st_after = load_run_state(run_dir, cleanup_tmp=True, pid_alive_fn=lambda _p: False)
            self.assertFalse((run_dir / ".status.json.tmp.1234.abcd").exists())
            self.assertEqual(st_after["stale_tmp_files"], [".status.json.tmp.1234.abcd"])

    def test_load_run_state_corrupt_status_json_falls_back_to_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_corrupt"
            run_dir.mkdir()
            (run_dir / STATUS_FILENAME).write_text("{not valid json", encoding="utf-8")
            (run_dir / METRICS_FILENAME).write_text(
                '{"step": 5, "epoch": 2, "checkpoint": "ckpt_5.pt"}\n',
                encoding="utf-8",
            )
            info = load_run_state(run_dir)
            self.assertTrue(info["exists"])
            self.assertEqual(info["step"], 5)
            self.assertEqual(info["epoch"], 2)
            self.assertEqual(info["latest_checkpoint"], "ckpt_5.pt")
            self.assertEqual(info["state"], "interrupted")
            self.assertTrue(any("status.json" in w for w in info["warnings"]))


class TestRunnerStateMachineAndCadence(unittest.TestCase):
    def test_invalid_cadence_and_params_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            for bad_steps in (0, -1, True, False, 1.5, "10"):
                with self.assertRaises(ValueError):
                    UnattendedTrainRunner(td, save_every_steps=bad_steps)
            for bad_s in (0, -0.5, True, False, float("nan"), float("inf"), float("-inf"), "5"):
                with self.assertRaises(ValueError):
                    UnattendedTrainRunner(td, save_every_s=bad_s)
            for bad_total in (0, -5, True, 1.5):
                with self.assertRaises(ValueError):
                    UnattendedTrainRunner(td, total_steps=bad_total)
                with self.assertRaises(ValueError):
                    UnattendedTrainRunner(td, total_epochs=bad_total)
            with self.assertRaises(ValueError):
                UnattendedTrainRunner(td, best_metric_mode="invalid")

    def test_cadence_steps_time_force_and_eta_monotonic(self):
        now = [100.0]

        def fake_clock():
            return now[0]

        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_cadence"
            with UnattendedTrainRunner(
                run_dir,
                job_name="rl_closed_loop",
                total_steps=20,
                total_epochs=2,
                save_every_steps=3,
                save_every_s=10.0,
                clock=fake_clock,
                telemetry_fn=lambda: (2048.5, 1024.0),
                best_metric_key="loss",
                best_metric_mode="min",
            ) as runner:
                # Initial autosave_count == 1 from start()
                self.assertEqual(runner.autosave_count, 1)
                now[0] = 102.0
                saved1 = runner.record_step(1, epoch=0, metrics={"loss": 1.0})
                self.assertFalse(saved1)

                now[0] = 104.0
                saved2 = runner.record_step(2, epoch=0, metrics={"loss": float("nan")})
                self.assertFalse(saved2)

                # Step cadence fires at step 3 (3 - 0 >= 3)
                now[0] = 106.0
                saved3 = runner.record_step(
                    3, epoch=0, metrics={"loss": 0.5}, checkpoint="ckpt_3.pt"
                )
                self.assertTrue(saved3)
                self.assertEqual(runner.autosave_count, 2)

                # Time cadence fires when now advances by >= 10.0s
                now[0] = 117.0
                saved4 = runner.record_step(
                    4, epoch=0, metrics={"loss": 0.8}, mistakes=[{"label": "lane_drift"}]
                )
                self.assertTrue(saved4)
                self.assertEqual(runner.autosave_count, 3)

                # Force save fires immediately
                now[0] = 118.0
                saved5 = runner.record_step(5, epoch=1, force_save=True)
                self.assertTrue(saved5)
                self.assertEqual(runner.autosave_count, 4)

                # Clock backward jump must NOT make elapsed_s decrease
                now[0] = 50.0
                runner.record_step(6, epoch=1, force_save=True)
                status = json.loads((run_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
                self.assertGreaterEqual(status["elapsed_s"], 18.0)
                self.assertIsNotNone(status["eta_s"])
                self.assertGreaterEqual(status["eta_s"], 0.0)
                self.assertEqual(status["vram_mb"], 2048.5)
                self.assertEqual(status["rss_mb"], 1024.0)
                self.assertEqual(status["latest_checkpoint"], "ckpt_3.pt")

            summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(summary["schema_version"], SCHEMA_VERSION)
            self.assertEqual(summary["state"], "completed")
            self.assertEqual(summary["final_step"], 6)
            self.assertEqual(summary["final_epoch"], 1)
            self.assertEqual(summary["best_metric"], {"key": "loss", "value": 0.5, "step": 3})
            self.assertEqual(summary["metrics_count"], 4)
            self.assertEqual(summary["mistakes_count"], 1)
            self.assertEqual(summary["peak_vram_mb"], 2048.5)
            self.assertEqual(summary["peak_rss_mb"], 1024.0)

    def test_state_validation_and_resume_preserves_history(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_resume"
            runner1 = UnattendedTrainRunner(run_dir, job_name="lora_resume", save_every_steps=1)
            runner1.start()
            runner1.record_step(5, epoch=1, metrics={"loss": 0.7}, checkpoint="ckpt_5.pt")
            with self.assertRaises(ValueError):
                runner1.set_state("bogus_state")
            runner1.set_state("paused")
            runner1.set_state("running")
            runner1.finish("interrupted", error="user pause")
            with self.assertRaises(ValueError):
                runner1.set_state("running")
            with self.assertRaises(ValueError):
                runner1.record_step(6)

            # Resume from same run_dir
            with UnattendedTrainRunner(
                run_dir, job_name="lora_resume", save_every_steps=1, resume=True
            ) as runner2:
                self.assertEqual(runner2.resume_count, 1)
                self.assertEqual(runner2.step, 5)
                self.assertEqual(runner2.epoch, 1)
                self.assertEqual(runner2.latest_checkpoint, "ckpt_5.pt")
                self.assertEqual(runner2.run_id, runner1.run_id)
                runner2.record_step(6, epoch=1, metrics={"loss": 0.4}, checkpoint="ckpt_6.pt")

            status = json.loads((run_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "completed")
            self.assertEqual(status["resume_count"], 1)
            self.assertEqual(status["metrics_count"], 2)
            self.assertEqual(status["latest_checkpoint"], "ckpt_6.pt")
            recs, corrupt = read_jsonl_tolerant(run_dir / METRICS_FILENAME)
            self.assertEqual(len(recs), 2)
            self.assertEqual(corrupt, 0)

    def test_exception_inside_context_marks_failed(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_fail"
            with self.assertRaises(RuntimeError):
                with UnattendedTrainRunner(run_dir, job_name="boom") as runner:
                    runner.record_step(1, metrics={"loss": 1.0})
                    raise RuntimeError("cuda oom")
            status = json.loads((run_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "failed")
            self.assertEqual(summary["state"], "failed")
            self.assertIn("cuda oom", status["last_error"])


class TestGpuJobLock(unittest.TestCase):
    def test_is_pid_alive_rejects_bad_inputs(self):
        self.assertFalse(is_pid_alive(True))
        self.assertFalse(is_pid_alive(False))
        self.assertFalse(is_pid_alive(0))
        self.assertFalse(is_pid_alive(-1))
        self.assertFalse(is_pid_alive("123"))
        self.assertTrue(is_pid_alive(os.getpid()))
        self.assertFalse(is_pid_alive(99999999))

    def test_concurrent_rejection_stale_takeover_and_owner_release(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            lock1 = GpuJobLock(lock_path, run_id="run1", job_name="job1")
            lock1.acquire()
            self.assertTrue(lock_path.exists())

            # Second lock while live PID holds lock1 must fail
            lock2 = GpuJobLock(lock_path, run_id="run2", job_name="job2")
            with self.assertRaises(GpuLockError):
                lock2.acquire()

            # Non-owner release must NOT delete lock1's file
            lock2._acquired = True
            lock2.release()
            self.assertTrue(lock_path.exists())
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(data["run_id"], "run1")

            lock1.release()
            self.assertFalse(lock_path.exists())

            # Stale dead-PID lock is cleanly taken over
            lock_path.write_text(
                json.dumps({"pid": 99999999, "run_id": "dead", "job_name": "old"}),
                encoding="utf-8",
            )
            lock3 = GpuJobLock(lock_path, run_id="run3", job_name="job3")
            lock3.acquire()
            data3 = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(data3["pid"], os.getpid())
            self.assertEqual(data3["run_id"], "run3")
            lock3.release()
            self.assertFalse(lock_path.exists())

            # Corrupt lock older than grace is cleanly taken over
            lock_path.write_text("{corrupt", encoding="utf-8")
            old_ts = time.time() - 60.0
            os.utime(lock_path, (old_ts, old_ts))
            lock4 = GpuJobLock(lock_path, run_id="run4", job_name="job4", stale_corrupt_grace_s=1.0)
            lock4.acquire()
            data4 = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(data4["run_id"], "run4")
            lock4.release()


class TestSubprocessSigtermAndCLI(unittest.TestCase):
    def test_real_subprocess_sigterm_flushes_interrupted_and_releases_lock(self):
        if os.name == "nt":
            self.skipTest("POSIX-only: Windows cannot send POSIX SIGTERM to a child process")
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "sigterm_run"
            lock_path = Path(td) / "gpu.lock"
            ready_file = Path(td) / "ready.flag"
            child_script = Path(td) / "child.py"
            child_script.write_text(
                "import sys, time\n"
                f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
                "from pathlib import Path\n"
                "from python.train.unattended_runner import UnattendedTrainRunner\n"
                f"with UnattendedTrainRunner({str(run_dir)!r}, job_name='sigtest', "
                f"lock_path={str(lock_path)!r}, save_every_steps=100, install_signals=True) as r:\n"
                "    r.record_step(7, epoch=1, metrics={'loss': 0.33}, checkpoint='ckpt_7.pt')\n"
                f"    Path({str(ready_file)!r}).write_text('ready', encoding='utf-8')\n"
                "    while True:\n"
                "        time.sleep(0.05)\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, str(child_script)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 10.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.02)
                self.assertTrue(ready_file.exists(), f"child exited early: {proc.poll()}")
                self.assertTrue(lock_path.exists())
                proc.send_signal(signal.SIGTERM)
                rc = proc.wait(timeout=10.0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)

            self.assertEqual(rc, 128 + signal.SIGTERM)
            self.assertFalse(lock_path.exists())
            status = json.loads((run_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            summary = json.loads((run_dir / SUMMARY_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "interrupted")
            self.assertEqual(summary["state"], "interrupted")
            self.assertEqual(status["step"], 7)
            self.assertEqual(summary["final_step"], 7)
            self.assertEqual(summary["latest_checkpoint"], "ckpt_7.pt")

    def test_cli_status_recover_and_detached_launch(self):
        with tempfile.TemporaryDirectory() as td:
            missing_dir = Path(td) / "no_such_dir"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main(["status", "--run-dir", str(missing_dir)])
            self.assertNotEqual(rc, 0)

            run_dir = Path(td) / "cli_run"
            lock_path = Path(td) / "cli_gpu.lock"
            marker = Path(td) / "done.txt"
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = cli_main([
                    "launch",
                    "--run-dir", str(run_dir),
                    "--job-name", "detached_job",
                    "--lock-file", str(lock_path),
                    "--",
                    sys.executable, "-c",
                    f"from pathlib import Path; Path({str(marker)!r}).write_text('ok', encoding='utf-8')",
                ])
            self.assertEqual(rc, 0, buf.getvalue())
            launch_info = json.loads(buf.getvalue())
            self.assertIn("run_id", launch_info)
            self.assertGreater(launch_info["pid"], 0)
            self.assertTrue(Path(launch_info["status_path"]).exists())

            deadline = time.monotonic() + 10.0
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(marker.exists())

            # Wait briefly for child PID to exit so recover/status sees clean state
            deadline = time.monotonic() + 5.0
            while is_pid_alive(launch_info["pid"]) and time.monotonic() < deadline:
                time.sleep(0.02)

            buf2 = io.StringIO()
            with mock.patch("sys.stdout", buf2):
                rc2 = cli_main(["status", "--run-dir", str(run_dir)])
            self.assertEqual(rc2, 0)
            status_out = json.loads(buf2.getvalue())
            self.assertEqual(status_out["schema_version"], SCHEMA_VERSION)
            self.assertTrue(status_out["exists"])

            buf3 = io.StringIO()
            with mock.patch("sys.stdout", buf3):
                rc3 = cli_main(["recover", "--run-dir", str(run_dir), "--cleanup-tmp"])
            self.assertEqual(rc3, 0)
            rec_out = json.loads(buf3.getvalue())
            self.assertEqual(rec_out["schema_version"], SCHEMA_VERSION)



    def test_sigterm_non_context_manager_flushes_directly(self):
        if os.name == "nt":
            self.skipTest("POSIX-only: Windows cannot send POSIX SIGTERM to a child process")
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "sigterm_direct"
            ready_file = Path(td) / "ready_direct.flag"
            child_script = Path(td) / "child_direct.py"
            child_script.write_text(
                "import sys, time\n"
                f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
                "from pathlib import Path\n"
                "from python.train.unattended_runner import UnattendedTrainRunner\n"
                f"r = UnattendedTrainRunner({str(run_dir)!r}, job_name='sigdirect', "
                "save_every_steps=100, install_signals=True)\n"
                "r.start()\n"
                "r.record_step(3, epoch=0, metrics={'loss': 0.5})\n"
                f"Path({str(ready_file)!r}).write_text('ready', encoding='utf-8')\n"
                "while True:\n"
                "    time.sleep(0.05)\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, str(child_script)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 10.0
                while not ready_file.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.02)
                self.assertTrue(ready_file.exists())
                proc.send_signal(signal.SIGTERM)
                rc = proc.wait(timeout=10.0)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)
            self.assertEqual(rc, 128 + signal.SIGTERM)
            status = json.loads((run_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(status["state"], "interrupted")
            self.assertIn("received signal", status["last_error"] or "")

    def test_cli_launch_rejects_live_lock_and_wrapper_script(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "locked_run"
            lock_path = Path(td) / "held.lock"
            with GpuJobLock(lock_path, run_id="holder", job_name="live_job"):
                err_buf = io.StringIO()
                with mock.patch("sys.stderr", err_buf):
                    rc = cli_main([
                        "launch",
                        "--run-dir", str(run_dir),
                        "--job-name", "blocked_job",
                        "--lock-file", str(lock_path),
                        "--",
                        sys.executable, "-c", "print('should not run')",
                    ])
                self.assertEqual(rc, 3)
                self.assertIn("GPU lock", err_buf.getvalue())

            # Test thin CLI wrapper script directly
            wrapper = _REPO_ROOT / "scripts" / "unattended_train_runner.py"
            proc = subprocess.run(
                [sys.executable, str(wrapper), "status", "--run-dir", str(Path(td) / "absent")],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 2)
            out = json.loads(proc.stdout)
            self.assertFalse(out["exists"])


class TestR2Fixes(unittest.TestCase):
    def test_dict_self_cycle_sanitized_to_none(self):
        d = {}
        d["self"] = d
        self.assertEqual(sanitize_json_value(d), {"self": None})
        outer = {"a": 1}
        outer["b"] = {"c": outer}
        self.assertEqual(sanitize_json_value(outer), {"a": 1, "b": {"c": None}})

    def test_append_jsonl_repairs_truncated_tail(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "metrics.jsonl"
            path.write_bytes(b'{"step":1}\n{"step": 2, "metr')
            append_jsonl(path, {"step": 3})
            recs, corrupt = read_jsonl_tolerant(path)
            steps = [r.get("step") for r in recs]
            self.assertIn(1, steps)
            self.assertIn(3, steps)
            self.assertEqual(corrupt, 1)
            self.assertTrue(path.read_bytes().endswith(b"\n"))
            # Appending again to a newline-terminated file adds no extra blank/corrupt line
            append_jsonl(path, {"step": 4})
            recs2, corrupt2 = read_jsonl_tolerant(path)
            self.assertEqual([r.get("step") for r in recs2], [1, 3, 4])
            self.assertEqual(corrupt2, 1)

    def test_concurrent_three_thread_stale_takeover_exactly_one_winner(self):
        multi = 0
        zero = 0
        trials = 60
        for _trial in range(trials):
            with tempfile.TemporaryDirectory() as td:
                lock_path = Path(td) / "gpu.lock"
                lock_path.write_text(
                    json.dumps({"pid": 99999999, "token": "dead", "run_id": "dead"}),
                    encoding="utf-8",
                )
                self.assertFalse(is_pid_alive(99999999))
                barrier = threading.Barrier(3)
                winners = []
                held = []
                wlock = threading.Lock()

                def worker(idx):
                    lk = GpuJobLock(lock_path, run_id=f"t{idx}", job_name=f"t{idx}")
                    barrier.wait()
                    try:
                        lk.acquire()
                    except GpuLockError:
                        return
                    with wlock:
                        winners.append(idx)
                        held.append(lk)

                threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=30)
                if len(winners) > 1:
                    multi += 1
                if len(winners) == 0:
                    zero += 1
                for lk in held:
                    lk.release()
        self.assertEqual(multi, 0, f"{multi}/{trials} trials had more than one winner")
        self.assertEqual(zero, 0, f"{zero}/{trials} trials had no winner")

    def test_concurrent_process_stale_takeover_exactly_one_winner(self):
        if os.name == "nt":
            self.skipTest("POSIX-only subprocess harness; Windows runs the spawn-based msvcrt race tests")
        child_code = chr(10).join([
            "import os, sys, json, time",
            f"sys.path.insert(0, {str(_REPO_ROOT)!r})",
            "from python.train.unattended_runner import GpuJobLock, GpuLockError",
            "lock_path, go_path, out_path = sys.argv[1:4]",
            "lk = GpuJobLock(lock_path)",
            "while not os.path.exists(go_path):",
            "    time.sleep(0.001)",
            "try:",
            "    lk.acquire()",
            "    won = True",
            "except GpuLockError:",
            "    won = False",
            "with open(out_path + '.tmp', 'w', encoding='utf-8') as fh:",
            "    json.dump({'won': won}, fh)",
            "os.replace(out_path + '.tmp', out_path)",
            "deadline = time.monotonic() + 20",
            "while not os.path.exists(go_path + '.done') and time.monotonic() < deadline:",
            "    time.sleep(0.005)",
            "",
        ])
        multi = 0
        trials = 25
        for trial in range(trials):
            with tempfile.TemporaryDirectory() as td:
                lock_path = Path(td) / "gpu.lock"
                lock_path.write_text(json.dumps({"pid": 99999999, "token": "dead"}), encoding="utf-8")
                script = Path(td) / "contender.py"
                script.write_text(child_code, encoding="utf-8")
                go = Path(td) / "go"
                procs = []
                outs = []
                try:
                    for i in range(3):
                        out = Path(td) / f"out{i}.json"
                        outs.append(out)
                        procs.append(subprocess.Popen(
                            [sys.executable, str(script), str(lock_path), str(go), str(out)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        ))
                    go.write_text("go", encoding="utf-8")
                    deadline = time.monotonic() + 20
                    while not all(o.exists() for o in outs) and time.monotonic() < deadline:
                        time.sleep(0.01)
                    wins = sum(1 for o in outs if o.exists() and json.loads(o.read_text())["won"])
                    Path(str(go) + ".done").write_text("done", encoding="utf-8")
                    for proc in procs:
                        self.assertEqual(proc.wait(timeout=20), 0)
                finally:
                    for proc in procs:
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait(timeout=10)
                if wins != 1:
                    multi += 1
        self.assertEqual(multi, 0, f"{multi}/{trials} process trials did not have exactly one winner")

    def test_release_does_not_delete_replacement_owner(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            # Case 1: replaced by a new owner with a different token
            lk = GpuJobLock(lock_path, run_id="a")
            lk.acquire()
            replacement = {"pid": os.getpid(), "token": "someone-else", "run_id": "b"}
            lock_path.write_text(json.dumps(replacement), encoding="utf-8")
            self.assertFalse(lk.release())
            self.assertTrue(lock_path.exists())
            self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8")), replacement)
            lock_path.unlink()

            # Case 2 (S20): same token but a different PID
            lk2 = GpuJobLock(lock_path, run_id="c")
            lk2.acquire()
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            self.assertEqual(data["token"], lk2.token)
            data["pid"] = os.getpid() + 1
            lock_path.write_text(json.dumps(data), encoding="utf-8")
            self.assertFalse(lk2.release())
            self.assertTrue(lock_path.exists())
            self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8"))["pid"], os.getpid() + 1)
            lock_path.unlink()

            # Case 3: release between check and unlink cannot hit a replacement planted
            # by another thread, because transitions are serialized by the guard.
            lk3 = GpuJobLock(lock_path, run_id="d")
            lk3.acquire()
            self.assertTrue(lk3.release())
            self.assertFalse(lock_path.exists())

    def test_transfer_pid_rejects_other_instance(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            holder = GpuJobLock(lock_path, run_id="holder")
            holder.acquire()
            before = lock_path.read_text(encoding="utf-8")
            other = GpuJobLock(lock_path, run_id="other")
            with self.assertRaises(GpuLockError):
                other.transfer_pid(4242)
            self.assertEqual(lock_path.read_text(encoding="utf-8"), before)
            # Same token forged onto an unacquired instance is still rejected (pid differs / not acquired)
            forged = GpuJobLock(lock_path, run_id="forged")
            forged.token = holder.token
            forged._token = holder.token
            with self.assertRaises(GpuLockError):
                forged.transfer_pid(4243)
            self.assertEqual(lock_path.read_text(encoding="utf-8"), before)
            # Rightful owner can transfer
            holder.transfer_pid(os.getpid())
            self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8"))["pid"], os.getpid())
            holder._acquired = True
            holder.release()

    def test_is_pid_alive_zombie_child_is_dead(self):
        if not Path("/proc/self/stat").exists():
            self.skipTest("Linux-only: zombie detection reads /proc")
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        try:
            deadline = time.monotonic() + 10
            state = ""
            while time.monotonic() < deadline:
                try:
                    txt = Path(f"/proc/{proc.pid}/stat").read_text(encoding="utf-8")
                except OSError:
                    break
                state = txt[txt.rfind(")") + 1:].strip().split()[0]
                if state == "Z":
                    break
                time.sleep(0.01)
            self.assertEqual(state, "Z")
            self.assertFalse(is_pid_alive(proc.pid))
        finally:
            proc.wait(timeout=10)
        self.assertFalse(is_pid_alive(proc.pid))

    def test_signal_handlers_restored_exactly(self):
        if os.name == "nt":
            self.skipTest("POSIX-only: checks SIGINT and SIGTERM handler restoration together")
        orig_int = signal.getsignal(signal.SIGINT)
        orig_term = signal.getsignal(signal.SIGTERM)
        with tempfile.TemporaryDirectory() as td:
            r = UnattendedTrainRunner(Path(td) / "sig", install_signals=True)
            r.start()
            self.assertIsNot(signal.getsignal(signal.SIGINT), orig_int)
            self.assertIsNot(signal.getsignal(signal.SIGTERM), orig_term)
            r.finish("completed")
            self.assertIs(signal.getsignal(signal.SIGINT), orig_int)
            self.assertIs(signal.getsignal(signal.SIGTERM), orig_term)

            r2 = UnattendedTrainRunner(Path(td) / "sig2", install_signals=True)
            r2.start()
            r2.restore_signal_handlers()
            self.assertIs(signal.getsignal(signal.SIGINT), orig_int)
            self.assertIs(signal.getsignal(signal.SIGTERM), orig_term)
            r2.finish("completed")

    def test_non_context_manager_finish_releases_lock(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            r = UnattendedTrainRunner(Path(td) / "run", lock_path=lock_path)
            r.start()
            self.assertTrue(lock_path.exists())
            r.record_step(1, metrics={"loss": 0.5})
            r.finish("completed")
            self.assertFalse(lock_path.exists())

    def test_resume_refuses_live_run_then_succeeds_after_exit(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "live_run"
            ready = Path(td) / "ready"
            child_script = Path(td) / "live_child.py"
            child_script.write_text(
                "import sys, time\n"
                f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
                "from pathlib import Path\n"
                "from python.train.unattended_runner import UnattendedTrainRunner\n"
                f"r = UnattendedTrainRunner({str(run_dir)!r}, job_name='live', save_every_steps=1)\n"
                "r.start()\n"
                "r.record_step(4, epoch=0, metrics={'loss': 0.9}, checkpoint='ckpt_4.pt')\n"
                f"Path({str(ready)!r}).write_text('ready', encoding='utf-8')\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen(
                [sys.executable, str(child_script)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            try:
                deadline = time.monotonic() + 10
                while not ready.exists() and time.monotonic() < deadline:
                    if proc.poll() is not None:
                        break
                    time.sleep(0.02)
                self.assertTrue(ready.exists())
                before = (run_dir / STATUS_FILENAME).read_text(encoding="utf-8")
                info = load_run_state(run_dir)
                self.assertEqual(info["state"], "running")
                self.assertFalse(info["recoverable"])
                with self.assertRaises(ResumeConflictError):
                    UnattendedTrainRunner(run_dir, job_name="live", resume=True)
                with self.assertRaises(RuntimeError):
                    UnattendedTrainRunner(run_dir, job_name="live", resume=True, lock_path=Path(td) / "gpu.lock").start()
                self.assertFalse((Path(td) / "gpu.lock").exists())
                self.assertEqual((run_dir / STATUS_FILENAME).read_text(encoding="utf-8"), before)
                err = io.StringIO()
                with mock.patch("sys.stderr", err):
                    rc = cli_main([
                        "launch", "--run-dir", str(run_dir), "--job-name", "live", "--resume",
                        "--", sys.executable, "-c", "pass",
                    ])
                self.assertEqual(rc, 4)
            finally:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=10)

            with UnattendedTrainRunner(run_dir, job_name="live", resume=True) as r2:
                self.assertEqual(r2.resume_count, 1)
                self.assertEqual(r2.step, 4)
                self.assertEqual(r2.latest_checkpoint, "ckpt_4.pt")


    def test_guard_file_os_lock_blocks_other_process(self):
        if os.name == "nt":
            self.skipTest("POSIX-only: inspects fcntl flock directly; Windows uses msvcrt locking")
        import fcntl
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            guard = Path(str(lock_path) + ".guard")
            gfd = os.open(str(guard), os.O_CREAT | os.O_RDWR, 0o644)
            fcntl.flock(gfd, fcntl.LOCK_EX)
            marker = Path(td) / "acquired.flag"
            child = Path(td) / "child_acquire.py"
            child.write_text(
                "import sys\n"
                f"sys.path.insert(0, {str(_REPO_ROOT)!r})\n"
                "from pathlib import Path\n"
                "from python.train.unattended_runner import GpuJobLock\n"
                f"GpuJobLock({str(lock_path)!r}).acquire()\n"
                f"Path({str(marker)!r}).write_text('ok', encoding='utf-8')\n",
                encoding="utf-8",
            )
            proc = subprocess.Popen([sys.executable, str(child)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                time.sleep(1.0)
                self.assertIsNone(proc.poll(), "child exited while guard held")
                self.assertFalse(marker.exists(), "acquire proceeded while another process held the guard lock")
                self.assertFalse(lock_path.exists())
                fcntl.flock(gfd, fcntl.LOCK_UN)
                os.close(gfd)
                gfd = None
                self.assertEqual(proc.wait(timeout=15), 0)
                self.assertTrue(marker.exists())
                self.assertTrue(lock_path.exists())
            finally:
                if gfd is not None:
                    os.close(gfd)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)

    def test_resume_allowed_when_prior_terminal_state_pid_still_alive(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "done_run"
            proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                run_dir.mkdir()
                atomic_write_json(run_dir / STATUS_FILENAME, {
                    "schema_version": SCHEMA_VERSION, "run_id": "done1", "job_name": "j",
                    "state": "completed", "pid": proc.pid, "step": 9, "epoch": 1,
                    "resume_count": 0,
                })
                r = UnattendedTrainRunner(run_dir, job_name="j", resume=True)
                r.start()
                self.assertEqual(r.resume_count, 1)
                self.assertEqual(r.step, 9)
                r.finish("completed")
            finally:
                proc.kill()
                proc.wait(timeout=10)


    def test_every_lock_transition_holds_both_guards(self):
        if os.name == "nt":
            self.skipTest("POSIX-only: inspects fcntl flock directly; Windows uses msvcrt locking")
        import fcntl
        from python.train import unattended_runner as ur
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            guard = Path(str(lock_path) + ".guard")
            seen = []

            def check(op, fn):
                def wrapper(*args, **kwargs):
                    target = args[1] if op == "replace" else args[0]
                    if str(target) == str(lock_path):
                        tlock = ur._thread_lock_for(ur._resolved_lock_key(lock_path))
                        self.assertTrue(tlock.locked(), f"{phase}: {op} without thread lock")
                        fd = os.open(str(guard), os.O_RDWR)
                        try:
                            with self.assertRaises(BlockingIOError, msg=f"{phase}: {op} without OS guard"):
                                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        finally:
                            os.close(fd)
                        seen.append((phase, op))
                    return fn(*args, **kwargs)
                return wrapper

            phase = "stale_takeover"
            lock_path.write_text(json.dumps({"pid": 99999999, "token": "dead"}), encoding="utf-8")
            with mock.patch("os.unlink", side_effect=check("unlink", os.unlink)), \
                 mock.patch("os.open", side_effect=check("open", os.open)):
                lk = GpuJobLock(lock_path, run_id="a", stale_corrupt_grace_s=0.0).acquire()
                phase = "release"
                self.assertTrue(lk.release())
                phase = "corrupt_takeover"
                lock_path.write_text("", encoding="utf-8")
                lk2 = GpuJobLock(lock_path, run_id="b", stale_corrupt_grace_s=0.0).acquire()
                phase = "transfer"
                with mock.patch("os.replace", side_effect=check("replace", os.replace)):
                    lk2.transfer_pid(os.getppid())
            for expected in [
                ("stale_takeover", "unlink"), ("stale_takeover", "open"),
                ("release", "unlink"),
                ("corrupt_takeover", "unlink"),
                ("transfer", "replace"),
            ]:
                self.assertIn(expected, seen)

    def test_refused_resume_with_lock_keeps_live_temp_files(self):
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run"
            run_dir.mkdir()
            atomic_write_json(run_dir / STATUS_FILENAME, {
                "schema_version": SCHEMA_VERSION, "run_id": "live", "job_name": "j",
                "state": "starting", "pid": os.getppid(), "step": 0,
            })
            tmp = run_dir / f".status.json.tmp.{os.getppid()}.abc"
            tmp.write_text("partial", encoding="utf-8")
            lock_path = Path(td) / "gpu.lock"
            with self.assertRaises(ResumeConflictError):
                UnattendedTrainRunner(run_dir, job_name="j", resume=True, lock_path=lock_path).start()
            self.assertTrue(tmp.exists())
            self.assertFalse(lock_path.exists())


def _r2b_spawn_worker(idx, lock_name, disable_fcntl, trials, barrier, results, calls):
    """Persistent spawned contender; on Linux, optionally emulate the Windows guard."""
    import ctypes
    import types
    from python.train import unattended_runner as ur

    if disable_fcntl:
        sys.modules["fcntl"] = None
        if os.name != "nt":
            libc = ctypes.CDLL(None, use_errno=True)
            libc.flock.argtypes = [ctypes.c_int, ctypes.c_int]
            libc.flock.restype = ctypes.c_int
            fake = types.ModuleType("msvcrt")
            fake.LK_LOCK = 1
            fake.LK_UNLCK = 0

            def locking(fd, mode, nbytes):
                if nbytes != 1 or os.lseek(fd, 0, os.SEEK_CUR) != 0:
                    raise RuntimeError("unexpected msvcrt locking range")
                op = 2 if mode == fake.LK_LOCK else 8  # Linux LOCK_EX / LOCK_UN
                if mode == fake.LK_LOCK:
                    with calls.get_lock():
                        calls.value += 1
                if libc.flock(fd, op) != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))

            fake.locking = locking
            sys.modules["msvcrt"] = fake

            class WindowsGuardOS:
                def __getattr__(self, name):
                    if name == "name":
                        return "nt" if sys._getframe(1).f_code.co_name == "_lock_critical_section" else os.name
                    return getattr(os, name)

            ur.os = WindowsGuardOS()

        # Fail the test if fcntl is still importable in this child.
        try:
            __import__("fcntl")
        except ImportError:
            pass
        else:
            os._exit(91)

    # Durability is covered elsewhere; avoid fsync cost in the race test.
    os.fsync = lambda fd: None
    real_unlink = ur.GpuJobLock._unlink_lock

    def slow_unlink(self):
        # Widen the window between deciding a lock is stale and removing it.
        time.sleep(0.005)
        real_unlink(self)

    ur.GpuJobLock._unlink_lock = slow_unlink

    for _trial in range(trials):
        lock = ur.GpuJobLock(lock_name, run_id=f"worker-{idx}", stale_corrupt_grace_s=0.0)
        barrier.wait(timeout=20)
        try:
            lock.acquire()
            results[idx] = 1
        except ur.GpuLockError:
            results[idx] = 0
        except BaseException:
            import traceback
            traceback.print_exc()
            results[idx] = -1
        barrier.wait(timeout=20)
        barrier.wait(timeout=20)
        if lock._acquired:
            # Also verify that a non-owner cannot release this lock.
            other = ur.GpuJobLock(lock_name, run_id="nonowner")
            other._acquired = True
            if other.release():
                results[idx] = -1
            lock.release()
        barrier.wait(timeout=20)


class TestR2bCrossProcessTakeover(unittest.TestCase):
    def _run_spawn_race(self, disable_fcntl):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        n = 4
        per_scenario = 20
        trials = per_scenario * 2
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            barrier = ctx.Barrier(n + 1)
            results = ctx.Array("i", n, lock=False)
            calls = ctx.Value("i", 0)
            procs = [
                ctx.Process(
                    target=_r2b_spawn_worker,
                    args=(i, str(lock_path), disable_fcntl, trials, barrier, results, calls),
                )
                for i in range(n)
            ]
            counts = {"dead": [], "corrupt": []}
            try:
                for p in procs:
                    p.start()
                for trial in range(trials):
                    scenario = "dead" if trial < per_scenario else "corrupt"
                    if lock_path.exists():
                        lock_path.unlink()
                    if scenario == "dead":
                        lock_path.write_text(json.dumps({"pid": 99999999, "token": "dead"}), encoding="utf-8")
                    else:
                        lock_path.write_text("{corrupt", encoding="utf-8")
                    for i in range(n):
                        results[i] = -2
                    barrier.wait(timeout=20)
                    barrier.wait(timeout=20)
                    got = list(results)
                    counts[scenario].append(sum(1 for x in got if x == 1))
                    self.assertTrue(all(x in (0, 1) for x in got), f"worker error: {got}; counts={counts}")
                    winners = [i for i, x in enumerate(got) if x == 1]
                    if len(winners) == 1:
                        data = json.loads(lock_path.read_text(encoding="utf-8"))
                        self.assertEqual(data.get("run_id"), f"worker-{winners[0]}")
                        self.assertEqual(data.get("pid"), procs[winners[0]].pid)
                    barrier.wait(timeout=20)
                    barrier.wait(timeout=20)
                for p in procs:
                    p.join(timeout=10)
                    self.assertEqual(p.exitcode, 0)
                summary = "; ".join(
                    f"{scenario}: trials={len(values)} exactly_one={values.count(1)} "
                    f"multi={sum(v > 1 for v in values)} zero={values.count(0)} winners={values}"
                    for scenario, values in counts.items()
                )
                summary = f"R2b fcntl_disabled={disable_fcntl}; {summary}"
                report = os.environ.get("GVD_R2B_REPORT")
                if report:
                    with open(report, "a", encoding="utf-8") as fh:
                        fh.write(summary + chr(10))
                for scenario, values in counts.items():
                    self.assertEqual(values, [1] * per_scenario, summary)
                if disable_fcntl and os.name != "nt":
                    self.assertGreater(calls.value, 0)
            finally:
                for p in procs:
                    if p.pid is not None:
                        if p.is_alive():
                            p.terminate()
                        p.join(timeout=10)
                        if p.is_alive():
                            p.kill()
                            p.join(timeout=10)
                        p.close()

    def test_spawned_processes_stale_takeover_fcntl_enabled(self):
        self._run_spawn_race(disable_fcntl=False)

    def test_spawned_processes_stale_takeover_fcntl_disabled(self):
        self._run_spawn_race(disable_fcntl=True)


def _r3_first_guard_worker(idx, lock_name, barrier, peer_ready, holder_ready, results, unlocked_writes):
    """Contender for a brand-new zero-byte guard; Linux emulates mandatory Windows locks."""
    import ctypes
    import errno
    import types
    from python.train import unattended_runner as ur

    guard_name = lock_name + ".guard"
    lock = ur.GpuJobLock(lock_name, run_id=f"first-{idx}")

    if os.name != "nt":
        sys.modules["fcntl"] = None
        libc = ctypes.CDLL(None, use_errno=True)
        libc.flock.argtypes = [ctypes.c_int, ctypes.c_int]
        libc.flock.restype = ctypes.c_int
        fake = types.ModuleType("msvcrt")
        fake.LK_LOCK = 1
        fake.LK_UNLCK = 0
        state = {"held": False, "first": True}

        def is_guard(fd):
            try:
                a = os.fstat(fd)
                b = os.stat(guard_name)
                return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)
            except OSError:
                return False

        def locking(fd, mode, nbytes):
            if nbytes != 1 or os.lseek(fd, 0, os.SEEK_CUR) != 0:
                raise RuntimeError("unexpected msvcrt locking range")
            first = state["first"]
            if mode == fake.LK_LOCK and first:
                state["first"] = False
                if idx == 1:
                    peer_ready.set()
                    # Give process 0 the guard first in the deterministic scenario.
                    holder_ready.wait(timeout=10)
                else:
                    peer_ready.wait(timeout=10)
            op = 2 if mode == fake.LK_LOCK else 8
            if libc.flock(fd, op) != 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))
            state["held"] = mode == fake.LK_LOCK
            if mode == fake.LK_LOCK and first and idx == 0:
                holder_ready.set()
                time.sleep(0.1)

        class WindowsGuardOS:
            def __getattr__(self, name):
                if name == "name":
                    return "nt" if sys._getframe(1).f_code.co_name == "_lock_critical_section" else os.name
                return getattr(os, name)

            @staticmethod
            def fstat(fd):
                st = os.fstat(fd)
                if is_guard(fd) and state["first"] and not state["held"]:
                    # Old implementation checks the size before locking.
                    state["first"] = False
                    if idx == 1:
                        peer_ready.set()
                        holder_ready.wait(timeout=10)
                    else:
                        peer_ready.wait(timeout=10)
                return st

            @staticmethod
            def write(fd, data):
                if is_guard(fd) and not state["held"]:
                    with unlocked_writes.get_lock():
                        unlocked_writes.value += 1
                    probe = os.open(guard_name, os.O_RDWR)
                    try:
                        if libc.flock(probe, 2 | 4) != 0:
                            raise PermissionError(errno.EACCES, "simulated Windows mandatory lock violation")
                        libc.flock(probe, 8)
                    finally:
                        os.close(probe)
                    if idx == 1:
                        raise PermissionError(errno.EACCES, "simulated Windows mandatory lock violation")
                return os.write(fd, data)

        fake.locking = locking
        sys.modules["msvcrt"] = fake
        ur.os = WindowsGuardOS()

    # Both processes begin on the same zero-byte guard.
    barrier.wait(timeout=20)
    try:
        lock.acquire()
        results[idx] = 1
    except ur.GpuLockError:
        results[idx] = 0
    except BaseException:
        import traceback
        traceback.print_exc()
        results[idx] = -1
    barrier.wait(timeout=20)
    barrier.wait(timeout=20)
    if lock._acquired:
        lock.release()


class TestR3Fixes(unittest.TestCase):
    def test_acquired_transfer_refuses_replaced_owner(self):
        for change in ("token", "pid", "both"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as td:
                lock_path = Path(td) / "gpu.lock"
                lock = GpuJobLock(lock_path, run_id="original").acquire()
                self.assertTrue(lock._acquired)
                data = json.loads(lock_path.read_text(encoding="utf-8"))
                if change in ("token", "both"):
                    data["token"] = "replacement-token"
                if change in ("pid", "both"):
                    data["pid"] = os.getppid()
                data["run_id"] = "replacement"
                atomic_write_json(lock_path, data)
                before = lock_path.read_bytes()
                with self.assertRaises(GpuLockError):
                    lock.transfer_pid(4242)
                self.assertEqual(lock_path.read_bytes(), before)
                self.assertFalse(lock.release())
                self.assertEqual(lock_path.read_bytes(), before)

    def test_resume_allows_status_recorded_by_same_pid(self):
        from python.train.unattended_runner import live_run_owner_pid

        for state in ("starting", "running"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as td:
                run_dir = Path(td) / "run"
                atomic_write_json(run_dir / STATUS_FILENAME, {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": "same-pid",
                    "job_name": "j",
                    "state": state,
                    "pid": os.getpid(),
                    "step": 3,
                    "epoch": 0,
                    "resume_count": 0,
                })
                self.assertIsNone(live_run_owner_pid(run_dir))
                runner = UnattendedTrainRunner(run_dir, job_name="j", resume=True)
                runner.start()
                try:
                    self.assertEqual(runner.resume_count, 1)
                    self.assertEqual(runner.step, 3)
                finally:
                    runner.finish("completed")

    def test_two_processes_first_create_zero_byte_windows_guard(self):
        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            guard = Path(str(lock_path) + ".guard")
            procs = []
            barrier = ctx.Barrier(3)
            for trial in range(3):
                if lock_path.exists():
                    lock_path.unlink()
                guard.write_bytes(b"")
                self.assertEqual(guard.stat().st_size, 0)
                barrier = ctx.Barrier(3)
                peer_ready = ctx.Event()
                holder_ready = ctx.Event()
                results = ctx.Array("i", [-2, -2], lock=False)
                unlocked_writes = ctx.Value("i", 0)
                procs = [
                    ctx.Process(
                        target=_r3_first_guard_worker,
                        args=(i, str(lock_path), barrier, peer_ready, holder_ready, results, unlocked_writes),
                    )
                    for i in range(2)
                ]
                try:
                    for p in procs:
                        p.start()
                    barrier.wait(timeout=20)
                    barrier.wait(timeout=20)
                    got = list(results)
                    self.assertEqual(sorted(got), [0, 1], f"trial {trial}: results={got}")
                    winner = got.index(1)
                    data = json.loads(lock_path.read_text(encoding="utf-8"))
                    self.assertEqual(data["pid"], procs[winner].pid)
                    self.assertEqual(guard.read_bytes(), bytes([0]))
                    self.assertEqual(unlocked_writes.value, 0)
                    barrier.wait(timeout=20)
                    for p in procs:
                        p.join(timeout=10)
                        self.assertEqual(p.exitcode, 0)
                    self.assertFalse(lock_path.exists())
                finally:
                    for p in procs:
                        if p.pid is not None:
                            if p.is_alive():
                                p.terminate()
                            p.join(timeout=10)
                            if p.is_alive():
                                p.kill()
                                p.join(timeout=10)
                            p.close()
                    procs = []


    def test_windows_guard_initialization_failure_fails_closed(self):
        import errno
        import types
        from python.train import unattended_runner as ur

        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            guard = Path(str(lock_path) + ".guard")
            events = []

            class FakeMsvcrt:
                LK_LOCK = 1
                LK_UNLCK = 0

                @staticmethod
                def locking(fd, mode, nbytes):
                    events.append("lock" if mode == 1 else "unlock")

            failure = [True]

            class WindowsGuardOS:
                def __getattr__(self, name):
                    if name == "name":
                        return "nt" if sys._getframe(1).f_code.co_name == "_lock_critical_section" else os.name
                    return getattr(os, name)

                @staticmethod
                def write(fd, data):
                    if data == bytes([0]) and failure[0]:
                        events.append("failed-write")
                        raise OSError(errno.EIO, "injected guard initialization failure")
                    return os.write(fd, data)

            fake = types.ModuleType("msvcrt")
            fake.LK_LOCK = FakeMsvcrt.LK_LOCK
            fake.LK_UNLCK = FakeMsvcrt.LK_UNLCK
            fake.locking = FakeMsvcrt.locking
            lock = GpuJobLock(lock_path)
            with mock.patch.dict(sys.modules, {"msvcrt": fake}), mock.patch.object(ur, "os", WindowsGuardOS()):
                with self.assertRaises(OSError):
                    lock.acquire()
                self.assertFalse(lock._acquired)
                self.assertFalse(lock_path.exists())
                self.assertEqual(events, ["lock", "failed-write", "unlock"])
                failure[0] = False
                lock.acquire()
                self.assertEqual(guard.read_bytes(), bytes([0]))
                self.assertTrue(lock.release())


class TestR4LockLifecycle(unittest.TestCase):
    def _assert_relinquished_transfer_refused(self, lock, lock_path):
        before = lock_path.read_bytes()
        data = json.loads(before)
        self.assertFalse(lock._acquired)
        self.assertEqual(data["pid"], os.getpid())
        self.assertEqual(data["token"], lock.token)
        with mock.patch.object(
            sys.modules[GpuJobLock.__module__], "atomic_write_json", wraps=atomic_write_json
        ) as writer:
            with self.assertRaises(GpuLockError):
                lock.transfer_pid(4343)
            writer.assert_not_called()
        self.assertEqual(lock_path.read_bytes(), before)
        self.assertFalse(lock._acquired)

    def test_transfer_refused_after_previous_transfer_to_same_pid(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            lock = GpuJobLock(lock_path).acquire()
            lock.transfer_pid(os.getpid())
            self._assert_relinquished_transfer_refused(lock, lock_path)

    def test_transfer_refused_after_failed_release(self):
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            lock = GpuJobLock(lock_path).acquire()
            real_unlink = os.unlink

            def fail_unlink(path, *args, **kwargs):
                if os.fspath(path) == os.fspath(lock_path):
                    raise PermissionError("injected unlink failure")
                return real_unlink(path, *args, **kwargs)

            with mock.patch("os.unlink", side_effect=fail_unlink):
                with self.assertRaises(PermissionError):
                    lock.release()
            self.assertTrue(lock_path.exists())
            self._assert_relinquished_transfer_refused(lock, lock_path)

    def test_repeated_lock_cycles_do_not_leak_file_descriptors(self):
        import gc
        from python.train import unattended_runner as ur

        real_open = os.open
        real_close = os.close
        opened = set()
        guard_opens = [0]

        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            guard = str(lock_path) + ".guard"

            def track_open(path, *args, **kwargs):
                fd = real_open(path, *args, **kwargs)
                opened.add(fd)
                if os.fspath(path) == guard:
                    guard_opens[0] += 1
                return fd

            def track_close(fd):
                real_close(fd)
                opened.discard(fd)

            gc.collect()
            linux_fds = Path("/proc/self/fd")
            before = len(os.listdir(linux_fds)) if sys.platform.startswith("linux") and linux_fds.is_dir() else None
            leaked = []
            try:
                with mock.patch("os.open", side_effect=track_open), \
                     mock.patch("os.close", side_effect=track_close), \
                     mock.patch("os.fsync", return_value=None):
                    for _ in range(200):
                        lock = GpuJobLock(lock_path).acquire()
                        self.assertTrue(lock.release())
                    with self.assertRaises(RuntimeError):
                        with ur._lock_critical_section(lock_path):
                            raise RuntimeError("body failed")
                    contender = GpuJobLock(lock_path).acquire()
                    try:
                        with self.assertRaises(GpuLockError):
                            GpuJobLock(lock_path).acquire()
                    finally:
                        contender.release()
                    leaked = sorted(opened)
                self.assertEqual(guard_opens[0], 404)
                self.assertEqual(leaked, [], f"unclosed descriptors after repeated lock cycles: {len(leaked)}")
                if before is not None:
                    gc.collect()
                    after = len(os.listdir(linux_fds))
                    self.assertLessEqual(after, before + 2, f"open fds before={before}, after={after}")
            finally:
                for fd in leaked:
                    try:
                        real_close(fd)
                    except OSError:
                        pass

    def test_windows_guard_retries_when_byte_zero_lock_fails(self):
        import errno
        import types
        from python.train import unattended_runner as ur

        events = []
        guard_fds = []
        failures = [2]

        class WindowsGuardOS:
            def __getattr__(self, name):
                if name == "name":
                    return "nt" if sys._getframe(1).f_code.co_name == "_lock_critical_section" else os.name
                return getattr(os, name)

        def locking(fd, mode, nbytes):
            self.assertEqual(nbytes, 1)
            self.assertEqual(os.lseek(fd, 0, os.SEEK_CUR), 0)
            if mode == fake.LK_LOCK:
                if failures[0] > 0:
                    failures[0] -= 1
                    events.append("failed")
                    self.assertFalse(lock_path.exists())
                    self.assertEqual(Path(str(lock_path) + ".guard").read_bytes(), b"")
                    raise PermissionError(errno.EACCES, "simulated Windows lock contention")
                events.append("lock")
                guard_fds.append(fd)
            else:
                self.assertEqual(mode, fake.LK_UNLCK)
                events.append("unlock")

        fake = types.ModuleType("msvcrt")
        fake.LK_LOCK = 1
        fake.LK_UNLCK = 0
        fake.locking = locking

        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / "gpu.lock"
            lock = GpuJobLock(lock_path)
            sleeps = []
            with mock.patch.dict(sys.modules, {"msvcrt": fake}), \
                 mock.patch.object(ur, "os", WindowsGuardOS()), \
                 mock.patch.object(ur.time, "sleep", side_effect=lambda s: sleeps.append(s)):
                self.assertIs(lock.acquire(), lock)
                self.assertEqual(events, ["failed", "failed", "lock", "unlock"])
                self.assertEqual(sleeps, [0.01, 0.01])
                self.assertTrue(lock._acquired)
                self.assertEqual(json.loads(lock_path.read_text(encoding="utf-8"))["token"], lock.token)
                with self.assertRaises(OSError):
                    os.fstat(guard_fds[0])
                self.assertTrue(lock.release())
            self.assertFalse(lock_path.exists())


class TestPropertyAndFuzzInvariants(unittest.TestCase):
    def _check_sanitize_invariants(self, obj):
        clean = sanitize_json_value(obj)
        s = json.dumps(clean, allow_nan=False)
        self.assertNotIn("NaN", s)
        self.assertNotIn("Infinity", s)
        json.loads(s)

    def test_fuzz_sanitize_and_truncated_jsonl_and_cadence(self):
        rng = random.Random(20261228)
        special_floats = [0.0, -0.0, 1.5, -1e10, float("nan"), float("inf"), float("-inf")]
        for _ in range(80):
            payload = {
                "a": rng.choice(special_floats),
                "b": [rng.choice(special_floats) for _ in range(rng.randint(0, 6))],
                "c": {"k": rng.choice(special_floats), "s": "txt"},
            }
            self._check_sanitize_invariants(payload)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fuzz.jsonl"
            full_lines = [json.dumps({"step": i, "v": i * 0.5}) for i in range(1, 11)]
            full_text = "\n".join(full_lines) + "\n"
            for cut in range(0, len(full_text), 7):
                p.write_text(full_text[:cut], encoding="utf-8")
                recs, corrupt = read_jsonl_tolerant(p)
                self.assertGreaterEqual(corrupt, 0)
                self.assertLessEqual(len(recs), 10)
                for r in recs:
                    self.assertIsInstance(r, dict)
                    self.assertIn("step", r)

        # Random step/cadence sequences
        for trial in range(15):
            save_every_steps = rng.randint(1, 5)
            save_every_s = rng.uniform(0.5, 5.0)
            now = [0.0]
            with tempfile.TemporaryDirectory() as td:
                with UnattendedTrainRunner(
                    td,
                    job_name=f"fuzz_{trial}",
                    total_steps=50,
                    save_every_steps=save_every_steps,
                    save_every_s=save_every_s,
                    clock=lambda: now[0],
                ) as runner:
                    prev_elapsed = 0.0
                    step = 0
                    for _ in range(12):
                        step += rng.randint(0, 4)
                        now[0] += rng.uniform(-1.0, 3.0)
                        runner.record_step(
                            step,
                            epoch=step // 10,
                            metrics={"loss": rng.choice(special_floats)},
                        )
                        self.assertGreaterEqual(runner.elapsed_s, prev_elapsed)
                        prev_elapsed = runner.elapsed_s


if _HAS_HYPOTHESIS:
    _json_leaves = st.one_of(
        st.none(),
        st.booleans(),
        st.integers(-10**6, 10**6),
        st.floats(allow_nan=True, allow_infinity=True),
        st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", max_size=12),
    )
    _json_tree = st.recursive(
        _json_leaves,
        lambda children: st.one_of(
            st.lists(children, max_size=5),
            st.dictionaries(st.text(alphabet="abcde", min_size=1, max_size=5), children, max_size=5),
        ),
        max_leaves=15,
    )

    class TestHypothesisProperties(unittest.TestCase):
        @settings(max_examples=60, deadline=None)
        @given(obj=_json_tree)
        def test_hypothesis_sanitize_always_strict_rfc8259(self, obj):
            clean = sanitize_json_value(obj)
            encoded = json.dumps(clean, allow_nan=False)
            json.loads(encoded)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
