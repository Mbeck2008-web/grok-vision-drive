#!/usr/bin/env python3
"""IQU45 repro loop for the test_m6_retail Windows file-lock flake.

Fix-agnostic: imports only the two checks that failed on IQU45
(check_ffb_override_live, check_echo_old_mod_version_refused) and runs each
``--times`` times (default 5). That is the same count on main and on the
fix ref. 30 live iterations would miss the lane's 300 s per-script cap
(the full test_m6_retail file is already ~55 s on a warm Linux box; each
check_ffb_override_live spawns run_vision more than once).

Wraps os.replace / os.unlink / os.remove to count PermissionError, and
counts ``retried os.replace`` / ``retried unlink`` lines the fix prints.
On main those retry logs stay 0 and a sharing violation fails the check.
Exits 1 on any failed check or if the wall budget is hit early.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import isolated_home  # noqa: E402
from test_m6_retail import (  # noqa: E402
    check_echo_old_mod_version_refused,
    check_ffb_override_live,
)

LIVE_CHECKS = (
    check_ffb_override_live,
    check_echo_old_mod_version_refused,
)

# Shared default for both the fix ref and the main baseline ref.
DEFAULT_TIMES = 5
DEFAULT_BUDGET_S = 290.0


def _install_counters(stats: dict) -> tuple:
    real_replace = os.replace
    real_unlink = os.unlink
    real_remove = os.remove
    real_stdout = sys.stdout

    def _count_pe(fn):
        def wrapped(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except PermissionError:
                stats["permission_errors"] += 1
                raise

        return wrapped

    class _Tee:
        def __init__(self, stream):
            self.stream = stream

        def write(self, data):
            text = data if isinstance(data, str) else str(data)
            if "retried os.replace" in text:
                stats["retry_logs"] += text.count("retried os.replace")
            if "retried unlink" in text:
                stats["retry_logs"] += text.count("retried unlink")
            return self.stream.write(data)

        def flush(self):
            return self.stream.flush()

        def __getattr__(self, name):
            return getattr(self.stream, name)

    os.replace = _count_pe(real_replace)  # type: ignore[method-assign]
    os.unlink = _count_pe(real_unlink)  # type: ignore[method-assign]
    os.remove = _count_pe(real_remove)  # type: ignore[method-assign]
    sys.stdout = _Tee(real_stdout)  # type: ignore[assignment]
    return real_replace, real_unlink, real_remove, real_stdout


def _restore_counters(saved) -> None:
    os.replace, os.unlink, os.remove, sys.stdout = saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-n",
        "--times",
        type=int,
        default=DEFAULT_TIMES,
        help=f"runs of each live check (default {DEFAULT_TIMES}; same on both refs)",
    )
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_S, help="wall-seconds budget (lane cap is 300)")
    args = parser.parse_args(argv)

    stats = {"permission_errors": 0, "retry_logs": 0}
    saved = _install_counters(stats)
    started = time.monotonic()
    deadline = started + args.budget
    passed = 0
    failed = 0
    unfinished = 0
    total = args.times * len(LIVE_CHECKS)
    print(
        f"m6_retail_loop: times={args.times} checks={len(LIVE_CHECKS)} total={total} budget_s={args.budget:g}",
        flush=True,
    )
    try:
        for i in range(1, args.times + 1):
            for fn in LIVE_CHECKS:
                name = f"{fn.__name__} #{i}"
                if time.monotonic() >= deadline:
                    unfinished += 1
                    print(f"SKIP {name}: budget exhausted", flush=True)
                    continue
                t0 = time.monotonic()
                try:
                    with isolated_home(prefix=f"gvd-m6loop-{fn.__name__}-"):
                        fn()
                except Exception:
                    failed += 1
                    print(f"FAIL {name} ({time.monotonic() - t0:.2f}s)", flush=True)
                    traceback.print_exc()
                    continue
                passed += 1
                print(f"PASS {name} ({time.monotonic() - t0:.2f}s)", flush=True)
    finally:
        _restore_counters(saved)

    wall = time.monotonic() - started
    print(
        f"m6_retail_loop: passed={passed} failed={failed} unfinished={unfinished} "
        f"total={total} permission_errors={stats['permission_errors']} "
        f"retry_logs={stats['retry_logs']} wall_s={wall:.1f} budget_s={args.budget:g}",
        flush=True,
    )
    if failed or unfinished:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
