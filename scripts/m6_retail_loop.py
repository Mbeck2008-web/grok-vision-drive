#!/usr/bin/env python3
"""IQU45 repro loop for the test_m6_retail Windows file-lock flake.

Fix-agnostic: imports the four checks that failed on IQU45
with a Windows sharing violation (check_ffb_override_live,
check_echo_old_mod_version_refused, check_echo_outdated_refuses_engage,
check_ffb_stale_engage_heartbeat).

A ``scripts:`` lane job cannot pass argv (run_subset.py runs
``python scripts/m6_retail_loop.py`` with no flags, and
run_offline_suite._run caps each script at 300 s). So the default is
to run as many complete rounds as fit in ``--budget`` (default 280 s,
leaving headroom under that cap) and print how many actually completed.
Every check runs the same number of times: the budget stops before a
partial round.

``--count`` / ``--times`` caps how many times each check is attempted
when the script is run by hand. Hitting the budget is not a failure;
a failed check is.

Wraps os.replace / os.unlink / os.remove to count PermissionError, and
splits the fix's retry logs into retry_replace (clock os.replace) and
retry_unlink (ego / post-exit unlink). Counts k (PermissionError) and
n (runs) per check and in total. On main those stay 0 and a sharing
violation fails the check.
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
    check_echo_outdated_refuses_engage,
    check_ffb_override_live,
    check_ffb_stale_engage_heartbeat,
)

LIVE_CHECKS = (
    check_ffb_override_live,
    check_echo_old_mod_version_refused,
    check_echo_outdated_refuses_engage,
    check_ffb_stale_engage_heartbeat,
)

# Fill the 300 s scripts: cap unless the caller passes --count. 10_000 is "no
# practical cap"; --budget stops the loop. scripts: jobs cannot pass flags.
DEFAULT_COUNT = 10_000
DEFAULT_BUDGET_S = 280.0
# First-run fallback when that check has not been timed yet (IQU45 cold spawn
# of run_vision can be tens of seconds). After one sample, use 1.5× measured.
FIRST_CHECK_RESERVE_S = {
    "check_ffb_override_live": 90.0,
    "check_echo_old_mod_version_refused": 45.0,
    "check_echo_outdated_refuses_engage": 45.0,
    "check_ffb_stale_engage_heartbeat": 90.0,
}
SLACK_S = 2.0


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
                stats["retry_replace"] += text.count("retried os.replace")
            if "retried unlink" in text:
                stats["retry_unlink"] += text.count("retried unlink")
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


def _need_s(name: str, measured: dict[str, float]) -> float:
    if name in measured:
        return measured[name] * 1.5 + SLACK_S
    return FIRST_CHECK_RESERVE_S.get(name, 60.0)


def _round_need_s(measured: dict[str, float]) -> float:
    return sum(_need_s(fn.__name__, measured) for fn in LIVE_CHECKS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-n",
        "--times",
        "--count",
        dest="count",
        type=int,
        default=DEFAULT_COUNT,
        help=(
            "max times to attempt each check (default 10000, i.e. fill --budget; "
            "a scripts: job cannot pass this flag)"
        ),
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=DEFAULT_BUDGET_S,
        help="wall-seconds budget (default 280; lane per-script cap is 300)",
    )
    args = parser.parse_args(argv)

    stats = {"permission_errors": 0, "retry_replace": 0, "retry_unlink": 0}
    per_check = {
        fn.__name__: {
            "runs": 0,
            "permission_errors": 0,
            "retry_replace": 0,
            "retry_unlink": 0,
        }
        for fn in LIVE_CHECKS
    }
    saved = _install_counters(stats)
    started = time.monotonic()
    deadline = started + args.budget
    passed = 0
    failed = 0
    runs = 0
    measured: dict[str, float] = {}
    print(
        f"m6_retail_loop: count={args.count} checks={len(LIVE_CHECKS)} "
        f"budget_s={args.budget:g}",
        flush=True,
    )
    try:
        for i in range(1, args.count + 1):
            left = deadline - time.monotonic()
            need = _round_need_s(measured)
            if left < need:
                print(
                    f"m6_retail_loop: budget stop before run={i} "
                    f"remaining_s={left:.1f} need_s={need:.1f} runs={runs}",
                    flush=True,
                )
                break
            for fn in LIVE_CHECKS:
                name = fn.__name__
                before = (
                    stats["permission_errors"],
                    stats["retry_replace"],
                    stats["retry_unlink"],
                )
                t0 = time.monotonic()
                try:
                    with isolated_home(prefix=f"gvd-m6loop-{name}-"):
                        fn()
                    status = "PASS"
                except Exception:
                    status = "FAIL"
                    traceback.print_exc()
                wall = time.monotonic() - t0
                measured[name] = max(measured.get(name, 0.0), wall)
                pe = stats["permission_errors"] - before[0]
                rr = stats["retry_replace"] - before[1]
                ru = stats["retry_unlink"] - before[2]
                row = per_check[name]
                row["runs"] += 1
                row["permission_errors"] += pe
                row["retry_replace"] += rr
                row["retry_unlink"] += ru
                runs += 1
                if status == "PASS":
                    passed += 1
                else:
                    failed += 1
                print(f"{status} {name} #{i} ({wall:.2f}s)", flush=True)
                print(
                    f"run={i} check={name} pe={pe} retry_replace={rr} "
                    f"retry_unlink={ru} wall_s={wall:.2f}",
                    flush=True,
                )
    finally:
        _restore_counters(saved)

    wall = time.monotonic() - started
    retry_logs = stats["retry_replace"] + stats["retry_unlink"]
    for fn in LIVE_CHECKS:
        name = fn.__name__
        row = per_check[name]
        print(
            f"m6_retail_loop: check={name} k/n={row['permission_errors']}/{row['runs']} "
            f"retry_replace={row['retry_replace']} retry_unlink={row['retry_unlink']}",
            flush=True,
        )
    times_line = " ".join(
        f"{name}={measured[name]:.2f}s"
        for name in (fn.__name__ for fn in LIVE_CHECKS)
        if name in measured
    )
    print(
        f"m6_retail_loop: runs={runs} passed={passed} failed={failed} "
        f"permission_errors={stats['permission_errors']} "
        f"retry_replace={stats['retry_replace']} "
        f"retry_unlink={stats['retry_unlink']} "
        f"retry_logs={retry_logs} wall_s={wall:.1f} budget_s={args.budget:g}"
        + (f" per_check {times_line}" if times_line else ""),
        flush=True,
    )
    if failed:
        return 1
    if runs == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
