#!/usr/bin/env python3
"""Suite per-script timeout must kill the whole process tree, not just the script.

``subprocess.run(..., timeout=...)`` sends the signal only to the direct
child. A grandchild such as ``run_vision.py --backend stub`` can outlive
the timed-out test and keep burning a core. This file drives the suite
runner's timeout helper at a 1.5 s limit, with a child that spawns a
sleeping grandchild, and asserts the grandchild is gone.
"""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_offline_suite as suite  # noqa: E402

TIMEOUT_S = 1.5
SURVIVOR_WAIT_S = 5.0
GRANDCHILD_SLEEP_S = 300


_CHILD_SRC = """\
import os
import subprocess
import sys
import time
from pathlib import Path

pid_path = Path(sys.argv[1])
gc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%d)"])
with pid_path.open("w") as fh:
    fh.write(str(gc.pid))
    fh.flush()
    os.fsync(fh.fileno())
time.sleep(%d)
""" % (GRANDCHILD_SLEEP_S, GRANDCHILD_SLEEP_S)


def _is_live(pid: int) -> bool:
    """True if *pid* is still a live (non-zombie) process."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        state = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return False
    except OSError:
        return True
    for line in state.splitlines():
        if line.startswith("State:"):
            # e.g. "State:\\tZ (zombie)" — a zombie is already gone; init will reap.
            return not line.split()[1].startswith("Z")
    return True


def _force_kill(pid: int) -> None:
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        pass
    # Brief wait so a just-killed pid is not confused with a reuse later.
    deadline = time.time() + 1.0
    while time.time() < deadline and _is_live(pid):
        time.sleep(0.05)


def _wait_until_gone(pid: int, budget_s: float) -> bool:
    deadline = time.time() + budget_s
    while time.time() < deadline:
        if not _is_live(pid):
            return True
        time.sleep(0.05)
    return not _is_live(pid)


def check_timeout_kills_grandchild() -> None:
    scratch = Path(tempfile.mkdtemp(prefix="gvd-killpg-"))
    grandchild_pid: int | None = None
    try:
        pid_path = scratch / "grandchild.pid"
        child_path = scratch / "child.py"
        child_path.write_text(_CHILD_SRC, encoding="utf-8")

        timed_out = False
        try:
            suite.run_with_timeout(
                [sys.executable, str(child_path), str(pid_path)],
                timeout_s=TIMEOUT_S,
                cwd=str(scratch),
            )
        except subprocess.TimeoutExpired:
            timed_out = True

        if not pid_path.is_file():
            raise AssertionError("child never wrote the grandchild pid file")
        grandchild_pid = int(pid_path.read_text(encoding="utf-8").strip())
        assert grandchild_pid > 0, grandchild_pid

        gone = _wait_until_gone(grandchild_pid, SURVIVOR_WAIT_S)
        assert timed_out, "expected the timeout path (TimeoutExpired); command finished instead"
        assert gone, f"grandchild pid {grandchild_pid} survived the suite timeout"
        print(f"timeout killed grandchild pid {grandchild_pid} (no survivor)")
    finally:
        if grandchild_pid is not None:
            _force_kill(grandchild_pid)
        shutil.rmtree(scratch, ignore_errors=True)


def main() -> None:
    check_timeout_kills_grandchild()
    print("test_suite_killpg: OK")


if __name__ == "__main__":
    main()
