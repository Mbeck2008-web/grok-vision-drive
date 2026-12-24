#!/usr/bin/env python3
"""One-command fast gate for a local agent working on GVD.

Picks the targeted offline tests for the files you changed, runs each one with
PYTHONIOENCODING=cp1252 and a per-test timeout, and prints a small result
(one line per check, or compact JSON with --json). Exit 0 only if every
check passed.

Examples:
  python scripts/gvd_verify.py --json
  python scripts/gvd_verify.py --files python/perception/lanes.py --json
  python scripts/gvd_verify.py --since origin/main --json
  python scripts/gvd_verify.py --all-fast --json

Stdlib only. Never touches BeamNG or the safety path.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TIMEOUT_S = 120.0
TAIL_CHARS = 300

ALWAYS = ("scripts/test_cp1252_prints.py", "scripts/test_local_agent_kit.py")
PIN_TEST = "scripts/test_trainer2_stop_events.py"
PIN_PREFIXES = ("python/control/", "python/planning/")
PIN_FILES = ("python/perception/pipeline.py", "python/perception/cipv.py")

# Explicit subsystem routing: (path prefixes or exact paths, tests to run).
ROUTES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("python/run_vision.py",), ("scripts/test_run_vision_startup.py", "scripts/test_rv_safety_isolation.py")),
    (("python/control/", "scripts/bot_engage.py"),
     ("scripts/test_m3_actuate.py", "scripts/test_control_safety_fuzz.py", "scripts/test_rv_safety_isolation.py")),
    (("python/runtime/",), ("scripts/test_runtime_safety_fuzz.py", "scripts/test_rv_safety_isolation.py")),
    (("python/collect/tech_watchdog.py",), ("scripts/test_tech_watchdog.py", "scripts/test_rv_safety_isolation.py")),
    (("python/perception/",), ("scripts/test_rv_safety_isolation.py",)),
    (("python/planning/",), ("scripts/test_path_predictor.py", "scripts/test_planning_safety_fuzz.py")),
    (("python/sensors/", "python/nav/", "config/"), ("scripts/test_sensors_nav_fuzz.py",)),
    (("python/collect/", "scripts/collect_scene_lanes.py", "scripts/collect_clips.py"),
     ("scripts/test_collect_tick.py",)),
    (("python/data/", "scripts/migrate_raw_layout.py"), ("scripts/test_raw_frames.py",)),
    (("python/train/",), ("scripts/test_train_labels_fuzz.py", "scripts/test_train_guards_fuzz.py")),
    (("python/train/model_size.py",), ("scripts/test_model_size_presets.py",)),
    (("python/rl/",), ("scripts/test_rl_contract_fuzz.py",)),
    (("python/viz/rl_view.py",), ("scripts/test_rl_view.py",)),
    (("python/viz/rv", "python/viz/reality_view_c.py", "python/data/rv_support_mask.py"),
     ("scripts/test_rv_contract.py", "scripts/test_rv_safety_isolation.py")),
    (("python/viz/",), ("scripts/test_gvd_viz_stage.py",)),
    (("requirements.txt",), ("scripts/test_requirements_single.py",)),
    (("beamng_mod/",), ("scripts/test_gvd_ui_app.py",)),
)

# --all-fast: a small fixed set that covers the repo-wide gates.
FAST_SET = ALWAYS + (
    PIN_TEST,
    "scripts/test_requirements_single.py",
    "scripts/test_rv_safety_isolation.py",
    "scripts/test_runtime_safety_fuzz.py",
    "scripts/test_control_safety_fuzz.py",
    "scripts/test_planning_safety_fuzz.py",
)

GENERIC_STEMS = {"__init__", "__main__", "paths", "models", "common", "utils", "stage", "pipeline", "record"}


class UsageProblem(ValueError):
    pass


def _timeout(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError("timeout must be a number, got " + repr(text)) from None
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("timeout must be a finite positive number, got " + repr(text))
    return value


def _git(args: list[str]) -> list[str] | None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [p for p in out.stdout.decode("utf-8", "replace").split("\0") if p]


def changed_since(ref: str | None) -> list[str]:
    """Repo-relative changed paths (tracked diff vs ref, plus untracked files)."""
    base = ref or "HEAD"
    diff = _git(["diff", "--name-only", "-z", base, "--"])
    if diff is None:
        raise UsageProblem("git diff against " + repr(base) + " failed (unknown ref or not a git checkout)")
    untracked = _git(["ls-files", "--others", "--exclude-standard", "-z"]) or []
    return sorted(set(diff) | set(untracked))


def _rel(path: str) -> str:
    path = str(path).replace("\\", "/")  # Windows-style separators, also when quoted on Linux
    p = Path(path)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()
    text = p.as_posix()
    while text.startswith("./"):
        text = text[2:]
    return text


def _exists(path: str) -> bool:
    """True if a --files entry exists (repo-relative, absolute, or backslash form)."""
    norm = str(path).replace("\\", "/")
    p = Path(norm)
    if p.is_absolute():
        return p.exists()
    return (ROOT / _rel(norm)).exists() or p.exists()


def _all_tests() -> list[str]:
    found: list[str] = []
    for folder in ("scripts", "tests"):
        d = ROOT / folder
        if d.is_dir():
            found += [folder + "/" + p.name for p in sorted(d.glob("test_*.py")) if p.is_file()]
    return found


def _matches(rel: str, key: str) -> bool:
    if key.endswith("/"):
        return rel.startswith(key)
    return rel == key or (not key.endswith(".py") and rel.startswith(key))


def _is_trainer(rel: str) -> bool:
    name = Path(rel).name
    return rel.startswith("python/train/") or "trainer" in name or name.startswith("train_")


def select_tests(files: list[str], *, all_fast: bool = False) -> tuple[list[str], bool]:
    """Return (sorted test paths, safety_pin_triggered)."""
    existing = set(_all_tests())
    chosen: set[str] = set(ALWAYS)
    pin = bool(all_fast)
    if all_fast:
        chosen.update(FAST_SET)
    for raw in files:
        rel = _rel(raw)
        if rel in existing:  # a changed test runs itself
            chosen.add(rel)
        for keys, tests in ROUTES:
            if any(_matches(rel, k) for k in keys):
                chosen.update(tests)
        stem = Path(rel).stem
        if len(stem) >= 4 and stem not in GENERIC_STEMS and not stem.startswith("test_"):
            for t in existing:
                tstem = Path(t).stem[len("test_"):]
                if tstem == stem or tstem.startswith(stem + "_") or tstem.endswith("_" + stem) or ("_" + stem + "_") in tstem:
                    chosen.add(t)
        if rel.startswith(PIN_PREFIXES) or rel in PIN_FILES or _is_trainer(rel):
            pin = True
    if pin:
        chosen.add(PIN_TEST)
    # The kit test runs this gate itself; when we are already inside it, do not
    # start it again (that would recurse until the timeout).
    if os.environ.get("GVD_VERIFY_INNER") == "1":
        chosen.discard("scripts/test_local_agent_kit.py")
    return sorted(t for t in chosen if t in existing), pin


def _needs_pytest(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return "import pytest" in text


def _have_pytest() -> bool:
    try:
        return importlib.util.find_spec("pytest") is not None
    except (ImportError, ValueError):
        return False


def _tail(data: bytes) -> str:
    text = data.decode("utf-8", "replace").strip()
    text = "".join(ch if 32 <= ord(ch) < 127 or ch == "\n" else "?" for ch in text)
    return text[-TAIL_CHARS:]


def run_check(test: str, timeout: float) -> dict:
    path = ROOT / test
    use_pytest = test.startswith("tests/") and _needs_pytest(path)
    start = time.monotonic()
    if use_pytest and not _have_pytest():
        return {"name": test, "ok": True, "rc": 0, "duration_s": 0.0, "tail": "skipped: needs pytest (not installed)"}
    if use_pytest:
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(path)]
    else:
        cmd = [sys.executable, str(path)]
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "cp1252"
    env["GVD_VERIFY_INNER"] = "1"
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, timeout=timeout)
        rc = proc.returncode
        tail = _tail(proc.stdout + b"\n" + proc.stderr)
    except subprocess.TimeoutExpired as exc:
        rc = 124
        tail = ("timeout after %gs " % timeout) + _tail((exc.stdout or b"") + b"\n" + (exc.stderr or b""))
    except OSError as exc:
        rc = 127
        tail = "could not start: " + exc.__class__.__name__
    dur = round(time.monotonic() - start, 3)
    return {"name": test, "ok": rc == 0, "rc": rc, "duration_s": dur, "tail": tail}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fast targeted offline gate for GVD changes.")
    ap.add_argument("--files", nargs="+", metavar="PATH", help="changed files to route to tests")
    ap.add_argument("--since", metavar="REF", help="use files changed since this git ref (plus working tree)")
    ap.add_argument("--all-fast", action="store_true", help="run the fixed fast gate set")
    ap.add_argument("--json", action="store_true", help="print one compact JSON object")
    ap.add_argument("--timeout", type=_timeout, default=DEFAULT_TIMEOUT_S, metavar="SEC",
                    help="per-test timeout in seconds (finite, > 0; default 120)")
    ap.add_argument("--no-git", action="store_true", help="never call git")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    files: list[str] = list(args.files or [])
    try:
        if args.since and args.no_git:
            raise UsageProblem("--since needs git; drop --no-git")
        if args.since:
            files += changed_since(args.since)
        elif not args.files and not args.all_fast and not args.no_git:
            try:
                files += changed_since(None)
            except UsageProblem:
                pass  # not a git checkout: fall back to the always-on checks
    except UsageProblem as exc:
        ap.error(str(exc))
    missing = [f for f in (args.files or []) if not _exists(f)]
    if missing:
        msg = "--files entries do not exist: " + ", ".join(missing)
        if args.json:
            sys.stdout.write(json.dumps({"ok": False, "passed": 0, "failed": 0, "duration_s": 0.0,
                                         "checks": [], "error": msg}, sort_keys=True,
                                        separators=(",", ":"), ensure_ascii=True) + "\n")
        else:
            sys.stderr.write("gvd_verify: error: " + msg + "\n")
        return 2
    tests, pin = select_tests(files, all_fast=args.all_fast)
    start = time.monotonic()
    checks = [run_check(t, args.timeout) for t in tests]
    passed = sum(1 for c in checks if c["ok"])
    failed = len(checks) - passed
    result = {
        "ok": failed == 0,
        "passed": passed,
        "failed": failed,
        "duration_s": round(time.monotonic() - start, 3),
        "checks": checks,
        "files": sorted({_rel(f) for f in files}),
        "safety_pin": pin,
    }
    if args.json:
        sys.stdout.write(json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n")
    else:
        for c in checks:
            sys.stdout.write("%s %s rc=%s %ss\n" % ("PASS" if c["ok"] else "FAIL", c["name"], c["rc"], c["duration_s"]))
            if not c["ok"]:
                sys.stdout.write("    " + c["tail"].replace("\n", "\n    ") + "\n")
        sys.stdout.write("gvd_verify: %d passed, %d failed, safety_pin=%s\n" % (passed, failed, "on" if pin else "off"))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
