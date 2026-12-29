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
        self.assertEqual(decoded["path"], "/tmp/ckpt.pt")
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
            self.skipTest("POSIX SIGTERM test")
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
            self.skipTest("POSIX SIGTERM test")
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
