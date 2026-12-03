#!/usr/bin/env python3
"""IQU45 repro loop for the test_m6_retail Windows file-lock flake.

The IQU45 failures were:

* check_ffb_override_live — WinError 5 on os.replace of echo_clock.tmp ->
  echo_clock.json in _write_clock, racing the supervisor child's Path.read_text
  (scripts/gvd_echo_clock_child.py:34).
* check_echo_old_mod_version_refused — WinError 32 on gvd_ego.json unlink after
  the supervisor was killed, racing a lingering read handle
  (python/control/actuate.py:156 / python/runtime/paths.py:288).

This script:

* Runs those two live checks ``--live`` times (default 1). Each check spawns
  run_vision, so 30 live iterations would miss the lane's 300 s per-script cap.
* Runs a tight two-process race of the same replace/unlink operations
  ``--times`` times (default 30). The child polls both files with Path.read_text
  the way the supervisor does; the parent writes the clock and unlinks ego.

Prints a pass/fail count and any traceback. Exits 1 on a failure, or if the
wall budget (default 290 s) is hit before the requested work finishes. Import
of the retry helpers falls back to bare os.replace / unlink so a cherry-picked
copy of this file can still expose the flake on main.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import isolated_home  # noqa: E402

try:
    from test_m6_retail import (  # noqa: E402
        _unlink_locked,
        _write_clock,
        check_echo_old_mod_version_refused,
        check_ffb_override_live,
    )
except ImportError:  # main, or a tree from before the retry helpers
    from test_m6_retail import (  # noqa: E402
        check_echo_old_mod_version_refused,
        check_ffb_override_live,
    )

    def _write_clock(clock_file: Path, t: float) -> None:
        tmp = clock_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"t": t}), encoding="utf-8")
        os.replace(tmp, clock_file)

    def _unlink_locked(path: Path, *, missing_ok: bool = False) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            if missing_ok:
                return
            raise


LIVE_CHECKS = (
    check_ffb_override_live,
    check_echo_old_mod_version_refused,
)

_READER = r"""
import sys
from pathlib import Path

clock = Path(sys.argv[1])
ego = Path(sys.argv[2])
while True:
    for path in (clock, ego):
        try:
            path.read_text(encoding="utf-8")
        except (OSError, ValueError, UnicodeError):
            pass
"""


def _race_round(folder: Path, writes: int) -> None:
    clock = folder / "echo_clock.json"
    ego = folder / "gvd_ego.json"
    _write_clock(clock, 0.0)
    ego.write_text(json.dumps({"k": 0}), encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-c", _READER, str(clock), str(ego)],
        cwd=str(ROOT),
    )
    try:
        for i in range(writes):
            _write_clock(clock, float(i + 1))
            ego.write_text(json.dumps({"k": i + 1}), encoding="utf-8")
            _unlink_locked(ego, missing_ok=True)
            ego.write_text(json.dumps({"k": i + 1}), encoding="utf-8")
        got = json.loads(clock.read_text(encoding="utf-8"))
        if got.get("t") != float(writes):
            raise AssertionError(f"clock ended at {got!r}, want t={float(writes)}")
    finally:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        _unlink_locked(ego, missing_ok=True)
        _unlink_locked(clock, missing_ok=True)
        _unlink_locked(clock.with_suffix(".tmp"), missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-n", "--times", type=int, default=30, help="tight race rounds (default 30)")
    parser.add_argument(
        "--live",
        type=int,
        default=1,
        help="how many times to run the two live checks (default 1; 30 would miss the 300 s cap)",
    )
    parser.add_argument("--writes", type=int, default=40, help="replace/unlink ops per race round")
    parser.add_argument("--budget", type=float, default=290.0, help="wall-seconds budget (lane cap is 300)")
    args = parser.parse_args(argv)

    started = time.monotonic()
    deadline = started + args.budget
    passed = 0
    failed = 0
    unfinished = 0

    def remaining() -> float:
        return deadline - time.monotonic()

    def run(name: str, fn) -> None:
        nonlocal passed, failed, unfinished
        if remaining() <= 0:
            unfinished += 1
            print(f"SKIP {name}: budget exhausted", flush=True)
            return
        t0 = time.monotonic()
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {name} ({time.monotonic() - t0:.2f}s)", flush=True)
            traceback.print_exc()
            return
        passed += 1
        print(f"PASS {name} ({time.monotonic() - t0:.2f}s)", flush=True)

    for i in range(1, args.live + 1):
        for fn in LIVE_CHECKS:
            def _live(fn=fn):
                with isolated_home(prefix=f"gvd-m6loop-{fn.__name__}-"):
                    fn()

            run(f"live {fn.__name__} #{i}", _live)

    for i in range(1, args.times + 1):
        def _race(i=i):
            with tempfile.TemporaryDirectory(prefix="gvd-m6loop-race-") as td:
                _race_round(Path(td), args.writes)

        run(f"race #{i}", _race)

    wall = time.monotonic() - started
    print(
        f"m6_retail_loop: passed={passed} failed={failed} unfinished={unfinished} "
        f"wall_s={wall:.1f} budget_s={args.budget:g}",
        flush=True,
    )
    if failed or unfinished:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
