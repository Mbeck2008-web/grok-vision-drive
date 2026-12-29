#!/usr/bin/env python3
"""B7: bounded parallel + changed-dependency runner for the offline suite.

The default (no flags) hands off to scripts/run_offline_suite.py unchanged, so
the serial CI path stays byte-identical. Opt-in modes:

  --parallel            run tests concurrently, bounded by CPU and free RAM
  --changed-since REF   run only tests whose static import graph reaches a file
                        changed since REF, plus the always-run safety/hook set
                        and tests that scan files, read files by a computed path,
                        or load modules dynamically (directly or through a helper).
                        Falls back to the FULL suite for non-.py, deleted, package
                        __init__, startup, runner, conftest and hook changes, for
                        changed files that use dynamic imports or subprocesses,
                        and for changed .py files no test reaches. The selection
                        is best-effort: a test that reaches changed code only
                        through a path or module name built at run time in a way
                        this analysis does not see can be missed. The full serial
                        suite stays the merge gate.
                        Changed-deps mode rarely shrinks real changes on this
                        repo: each of the last 10 first-parent merges on main
                        ran the full suite. This runner's main value is the
                        parallel full run (--parallel).
  --max-workers N       upper bound on workers (RAM cap still applies)
  --ram-budget-mb M     per-test RAM budget for the RAM cap (default 1536)

Parallel output is captured per test (stdout+stderr merged) and printed in
suite order, with the same PASS/FAIL/SKIP lines and summary format as the
serial runner. Heavy tests (training / model loading / long timeouts) run
exclusively. Stdlib only.
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

import run_offline_suite as suite  # noqa: E402
from gvd_test_env import (  # noqa: E402
    SKIP_LOG_ENV,
    TEST_DATA_ENV,
    describe_root,
    isolated_env,
    read_skips,
    suite_data_root,
    torch_hub_files,
)

DEFAULT_RAM_BUDGET_MB = 1536
TAG = "[suite-parallel]"

HEAVY_NAME_RE = re.compile(r"trainer2_recipe_cli|train|lora|finetune|distill|epoch|occ_memory|cam_order|diffuse_model", re.I)
HEAVY_SRC_RE = re.compile(
    r"torch\.load\(|load_state_dict\(|\.backward\(|optim\.\w+\(|\.fit\(|YOLO\(|ultralytics|DiffusionPipeline|from_pretrained\("
)
ALWAYS_RE = re.compile(r"safety|aeb|heartbeat|engage|deadman|watchdog|diffuse_hook|brake|supervisor", re.I)
DYNAMIC_RE_NAMES = {"importlib", "__import__", "exec", "eval"}


# ------------------------------------------------------------------ resources
def mem_available_mb(text: str | None = None) -> float | None:
    """MemAvailable from /proc/meminfo in MiB (None when unknown)."""
    if text is None:
        try:
            text = Path("/proc/meminfo").read_text()
        except OSError:
            return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            try:
                return float(parts[1]) / 1024.0
            except (IndexError, ValueError):
                return None
    return None


def cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def worker_count(cpu: int, avail_mb: float | None, budget_mb: float, max_workers: int | None) -> tuple[int, str]:
    """min(cpu cap, RAM cap, --max-workers), at least 1. Unknown RAM -> 1."""
    cpu_cap = max(1, int(cpu))
    if avail_mb is None:
        ram_cap = 1
    else:
        ram_cap = max(1, int(avail_mb // max(1.0, float(budget_mb))))
    n = min(cpu_cap, ram_cap)
    if max_workers is not None:
        n = min(n, max(1, int(max_workers)))
    why = f"cpu_cap={cpu_cap} ram_cap={ram_cap} (avail_mb={avail_mb if avail_mb is None else int(avail_mb)} budget_mb={int(budget_mb)}) max_workers={max_workers}"
    return max(1, n), why


def is_heavy(path: Path, timeouts: dict[str, int] | None = None) -> bool:
    timeouts = suite.SCRIPT_TIMEOUT_S if timeouts is None else timeouts
    if timeouts.get(path.name, suite.TIMEOUT_S) > suite.TIMEOUT_S:
        return True
    if HEAVY_NAME_RE.search(path.name):
        return True
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return True
    return HEAVY_SRC_RE.search(src) is not None


ALWAYS_RUN = {
    "test_rv_diffuse_hook.py",
    "test_rv_safety_isolation.py",
    "test_planning_safety_fuzz.py",
    "test_cp1252_prints.py",
    "test_rv_contract.py",
    "test_offline_suite.py",
}
SCAN_NAMES = {"walk", "fwalk", "glob", "rglob", "iglob", "listdir", "scandir", "iterdir",
              "walk_packages", "iter_modules"}

# ------------------------------------------------------------------ execution
_PROC_LOCK = threading.RLock()
_ACTIVE: set = set()
_CANCELLED = False


class _Cancelled(Exception):
    pass


def _spawn_options() -> dict:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def _posix_descendants(pid: int) -> list[tuple[int, int]]:
    """(pid, process group) of descendants, including those in their own sessions (Linux /proc)."""
    children: dict[int, list[tuple[int, int]]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return []
    for e in entries:
        if not e.isdigit():
            continue
        try:
            with open("/proc/" + e + "/stat", "rb") as fh:
                text = fh.read().decode("ascii", "replace")
            rest = text[text.rfind(")") + 2:].split()
            children.setdefault(int(rest[1]), []).append((int(e), int(rest[2])))
        except (OSError, ValueError, IndexError):
            continue
    out: list[tuple[int, int]] = []
    stack = [pid]
    seen = {pid}
    while stack:
        for child, group in children.get(stack.pop(), ()):
            if child not in seen:
                seen.add(child)
                out.append((child, group))
                stack.append(child)
    return out


def _kill_tree(proc) -> None:
    """Kill a test process and every process it started."""
    if os.name == "nt":
        try:
            killed = subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if killed.returncode == 0:
                return
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            proc.kill()
        except OSError:
            pass
        return
    descendants = _posix_descendants(proc.pid)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass
    own = os.getpgrp()
    for child, group in descendants:
        try:
            if group not in (own, proc.pid) and group > 1:
                os.killpg(group, signal.SIGKILL)
            else:
                os.kill(child, signal.SIGKILL)
        except OSError:
            pass


def _cancel_all() -> None:
    global _CANCELLED
    with _PROC_LOCK:
        _CANCELLED = True
        active = list(_ACTIVE)
        for proc in active:
            _kill_tree(proc)

@dataclass
class Result:
    label: str
    status: str  # pass / fail / skip
    out: bytes = b""
    line: str = ""
    skips: list[str] = field(default_factory=list)


def run_captured(cmd: list[str], label: str, data_root: Path | None) -> Result:
    """Same isolation, timeouts and verdicts as run_offline_suite._run, output captured."""
    scratch = Path(tempfile.mkdtemp(prefix="gvd-suite-"))
    data_dir = Path(tempfile.mkdtemp(prefix="gvd-suite-", dir=str(data_root))) if data_root is not None else None
    skips: list[str] = []
    timeout_s = suite.SCRIPT_TIMEOUT_S.get(label, suite.TIMEOUT_S)
    out = b""
    timed_out = False
    rc = 1
    downloaded: list[str] = []
    try:
        env = isolated_env(os.environ, scratch)
        skip_log = scratch / "skipped_checks.txt"
        env[SKIP_LOG_ENV] = str(skip_log)
        if data_dir is not None:
            env[TEST_DATA_ENV] = str(data_dir)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
        env.setdefault("PYTHONUNBUFFERED", "1")
        with _PROC_LOCK:
            if _CANCELLED:
                raise _Cancelled()
            proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    **_spawn_options())
            _ACTIVE.add(proc)
        try:
            out, _ = proc.communicate(timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
            out, _ = proc.communicate()
        except BaseException:
            _kill_tree(proc)
            raise
        finally:
            with _PROC_LOCK:
                _ACTIVE.discard(proc)
        downloaded = torch_hub_files(env)
        skips = read_skips(skip_log)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if data_dir is not None:
            shutil.rmtree(data_dir, ignore_errors=True)
    if timed_out:
        return Result(label, "fail", out, f"FAIL {label}: timed out after {timeout_s}s", skips)
    if downloaded:
        return Result(label, "fail", out, f"FAIL {label}: downloaded weights into the torch hub: {', '.join(downloaded[:5])}", skips)
    if rc == 0:
        note = f" ({len(skips)} check(s) skipped)" if skips else ""
        return Result(label, "pass", out, f"PASS {label}{note}", skips)
    return Result(label, "fail", out, f"FAIL {label}: exit {rc}", skips)


class Gate:
    """Worker slots with exclusive (heavy) jobs: an exclusive job runs only when nothing else runs."""

    def __init__(self, workers: int) -> None:
        self.workers = max(1, workers)
        self.cv = threading.Condition()
        self.active = 0
        self.exclusive = False

    def acquire(self, exclusive: bool) -> None:
        with self.cv:
            while self.exclusive or self.active >= self.workers or (exclusive and self.active > 0):
                self.cv.wait()
            self.active += 1
            if exclusive:
                self.exclusive = True

    def release(self, exclusive: bool) -> None:
        with self.cv:
            self.active -= 1
            if exclusive:
                self.exclusive = False
            self.cv.notify_all()


def _shutdown_workers() -> None:
    """After cancelling: give workers a short time to remove their temp folders."""
    deadline = time.time() + 5
    for t in threading.enumerate():
        if t.name.startswith("gvd-suite"):
            t.join(max(0.0, deadline - time.time()))


def execute(jobs: list[tuple[Path, list[str]]], data_root: Path | None, workers: int, parallel: bool) -> dict[str, Result]:
    global _CANCELLED
    results: dict[str, Result] = {}
    try:
        if not parallel or workers <= 1:
            for path, cmd in jobs:
                results[path.name] = run_captured(cmd, path.name, data_root)
            return results
        gate = Gate(workers)
        heavy = {p.name: is_heavy(p) for p, _ in jobs}
        # longest first: heavy (long timeouts / training) ahead, then larger sources first
        order = sorted(jobs, key=lambda j: (not heavy[j[0].name], -suite.SCRIPT_TIMEOUT_S.get(j[0].name, 0), -_size(j[0])))

        def work(path: Path, cmd: list[str]) -> None:
            ex = heavy[path.name]
            gate.acquire(ex)
            try:
                if _CANCELLED:
                    return
                results[path.name] = run_captured(cmd, path.name, data_root)
            except _Cancelled:
                return
            finally:
                gate.release(ex)

        pool = ThreadPoolExecutor(max_workers=workers + 1, thread_name_prefix="gvd-suite")
        try:
            futs = [pool.submit(work, p, c) for p, c in order]
            pending = set(futs)
            while pending:
                done, pending = wait(pending, timeout=0.2, return_when=FIRST_EXCEPTION)
                for f in done:
                    f.result()
        except BaseException:
            _cancel_all()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        return results
    except BaseException as exc:
        _cancel_all()
        _shutdown_workers()
        if isinstance(exc, KeyboardInterrupt):
            print(f"{TAG} interrupted; stopped all test process groups", flush=True)
            raise SystemExit(130)
        raise


def _size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


# ------------------------------------------------------------------ changed deps
@dataclass
class Selection:
    tests: list[str]
    fallback: bool
    reason: str = ""


def always_run(names: list[str]) -> list[str]:
    return [n for n in names if n in ALWAYS_RUN or ALWAYS_RE.search(n)]


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=120)


def changed_files(repo: Path, ref: str) -> tuple[list[tuple[str, str]] | None, str]:
    """[(status, path)] changed between ref and the working tree, plus untracked. None on error."""
    if _git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").returncode != 0:
        return None, f"ref {ref} not found"
    base = _git(repo, "merge-base", ref, "HEAD")
    if base.returncode != 0:
        return None, f"no merge-base with {ref}"
    diff = _git(repo, "diff", "--name-status", "--no-renames", base.stdout.strip())
    if diff.returncode != 0:
        return None, "git diff failed"
    out: list[tuple[str, str]] = []
    for line in diff.stdout.splitlines():
        if "\t" in line:
            st, path = line.split("\t", 1)
            out.append((st[:1], path))
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard")
    for path in untracked.stdout.splitlines():
        if path:
            out.append(("A", path))
    return out, ""


def _module_index(repo: Path) -> dict[str, str]:
    """module name -> repo-relative file, for python/ packages and bare scripts/ modules."""
    idx: dict[str, str] = {}
    for p in repo.rglob("*.py"):
        rel = p.relative_to(repo).as_posix()
        if rel.startswith(".git/") or "/.git/" in rel:
            continue
        parts = rel[:-3].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        idx.setdefault(".".join(parts), rel)
        if parts[0] == "scripts" and len(parts) > 1:
            idx.setdefault(".".join(parts[1:]), rel)
        if parts[0] == "python" and len(parts) > 1:
            idx.setdefault(".".join(parts[1:]), rel)
    return idx


@dataclass
class FileInfo:
    deps: set[str]
    unsure: bool
    scans: bool = False
    reads: bool = False


READ_ATTRS = {"read_text", "read_bytes", "open"}


def _reads_computed_path(tree: ast.AST) -> bool:
    """True when the file reads a file whose path is not a plain literal."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id == "open":
            arg = node.args[0] if node.args else None
        elif isinstance(f, ast.Attribute) and f.attr in READ_ATTRS:
            arg = f.value if f.attr != "open" or not node.args else node.args[0]
            if f.attr == "open" and isinstance(f.value, ast.Name) and f.value.id in ("os", "io", "gzip", "codecs"):
                arg = node.args[0] if node.args else None
        else:
            continue
        if arg is None or not (isinstance(arg, ast.Constant) and isinstance(arg.value, (str, bytes))):
            return True
    return False


def _scans_repo(tree: ast.AST) -> bool:
    """True when the file lists or walks directories or asks git for the file list."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            if node.attr == "walk" and isinstance(node.value, ast.Name) and node.value.id == "ast":
                continue
            if node.attr in SCAN_NAMES:
                return True
        elif isinstance(node, ast.Name):
            if node.id in SCAN_NAMES:
                return True
        elif isinstance(node, ast.Import):
            if any(a.name.split(".")[0] in ("glob", "pkgutil") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in ("glob", "pkgutil"):
                return True
            if any(a.name in SCAN_NAMES for a in node.names):
                return True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if any(k in node.value for k in ("ls-files", "ls-tree", "git grep", "git diff", "git status")):
                return True
    return False


def _analyze(repo: Path, rel: str, idx: dict[str, str]) -> FileInfo:
    try:
        tree = ast.parse((repo / rel).read_text(encoding="utf-8", errors="replace"))
    except (SyntaxError, ValueError, OSError):
        return FileInfo(set(), True)
    deps: set[str] = set()
    unsure = False
    pkg = rel[:-3].split("/")[:-1]

    seen_parent: dict[str, list[str]] = {}

    def add(mod: str | None) -> None:
        if not mod:
            return
        bits = mod.split(".")
        for i in range(1, len(bits) + 1):
            prefix = ".".join(bits[:i])
            hit = idx.get(prefix)
            if hit:
                deps.add(hit)
                if hit not in seen_parent:
                    parts = hit.split("/")
                    seen_parent[hit] = [
                        "/".join(parts[:j]) + "/__init__.py"
                        for j in range(1, len(parts))
                        if (repo / ("/".join(parts[:j]) + "/__init__.py")).is_file()
                    ]
                deps.update(seen_parent[hit])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                add(a.name)
                # import a.b.c : parents are packages
                bits = a.name.split(".")
                for i in range(1, len(bits)):
                    add(".".join(bits[:i]))
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level:
                base = pkg[: len(pkg) - (node.level - 1)] if node.level - 1 <= len(pkg) else []
                mod = ".".join(base + ([mod] if mod else []))
            add(mod)
            for a in node.names:
                add(f"{mod}.{a.name}" if mod else a.name)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if name in ("__import__", "exec", "eval"):
                unsure = True
            if isinstance(f, ast.Attribute) and f.attr in ("import_module", "spec_from_file_location", "run_path", "run_module"):
                unsure = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            if s.endswith(".py") and len(s) < 300:
                # literal script path: dependency edge when it resolves, else unsure
                cand = [s, "scripts/" + s, "python/" + s]
                hit = None
                for c in cand:
                    c2 = c.replace("\\", "/").lstrip("./")
                    if (repo / c2).is_file():
                        hit = c2
                        break
                if hit:
                    deps.add(hit)
                elif "/" in s or s.startswith("test_"):
                    unsure = True
    # importlib usage (other than metadata) is dynamic
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name == "importlib" or a.name.startswith("importlib.") and a.name != "importlib.metadata" for a in node.names):
            unsure = True
        if isinstance(node, ast.ImportFrom) and node.module == "importlib":
            unsure = True
        if isinstance(node, ast.Name) and node.id == "__import__":
            unsure = True
    # subprocess: resolved only through literal .py strings handled above; any subprocess use is unsure
    src_has_sub = any(
        (isinstance(n, ast.Import) and any(a.name == "subprocess" for a in n.names))
        or (isinstance(n, ast.ImportFrom) and n.module == "subprocess")
        or (isinstance(n, ast.Attribute) and n.attr in ("system", "popen") and isinstance(n.value, ast.Name) and n.value.id == "os")
        for n in ast.walk(tree)
    )
    if src_has_sub:
        unsure = True
    return FileInfo(deps, unsure, _scans_repo(tree), _reads_computed_path(tree))


def _closure_unsure(rel: str, info) -> bool:
    """Keep a test when it or anything it imports scans files, reads a computed path, or loads code dynamically."""
    seen: set[str] = set()
    stack = [rel]
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        fi = info(cur)
        if fi.scans or fi.reads:
            # gvd_test_env only walks each test's isolated torch hub; any change to it runs the full suite.
            if cur == rel or cur != "scripts/gvd_test_env.py":
                return True
        if cur != rel and fi.unsure:
            return True
        stack.extend(fi.deps)
    return False


RUNNER_FILES = {"scripts/run_offline_suite.py", "scripts/run_offline_parallel.py", "scripts/gvd_test_env.py"}


def select_changed(repo: Path, ref: str) -> Selection:
    repo = Path(repo)
    scripts = repo / "scripts"
    py_tests = sorted(p.name for p in scripts.glob("test_*.py") if p.is_file())
    lua_tests = sorted(p.name for p in scripts.glob("test_*.lua") if p.is_file())
    all_tests = py_tests + lua_tests

    def full(reason: str) -> Selection:
        return Selection(list(all_tests), True, reason)

    changes, err = changed_files(repo, ref)
    if changes is None:
        return full(err)
    idx = _module_index(repo)
    imported_by_any: dict[str, FileInfo] = {}

    def info(rel: str) -> FileInfo:
        if rel not in imported_by_any:
            imported_by_any[rel] = _analyze(repo, rel, idx)
        return imported_by_any[rel]

    changed_py: list[str] = []
    for st, path in changes:
        name = Path(path).name
        if "__pycache__/" in path or path.endswith((".pyc", ".pyo")):
            continue  # bytecode caches are not inputs
        if path in RUNNER_FILES:
            return full(f"runner file changed: {path}")
        if name == "conftest.py":
            return full(f"conftest changed: {path}")
        if name == "__init__.py":
            return full(f"package init changed: {path}")
        if name in ("sitecustomize.py", "usercustomize.py"):
            return full(f"python startup file changed: {path}")
        if name == "test_rv_diffuse_hook.py":
            return full(f"hook test changed: {path}")
        if not path.endswith(".py"):
            return full(f"non-.py change: {path}")
        if st == "D":
            return full(f"python file deleted: {path}")
        if not (repo / path).is_file():
            return full(f"changed file missing: {path}")
        changed_py.append(path)

    # reverse dependency graph over all repo .py files
    files = [p.relative_to(repo).as_posix() for p in repo.rglob("*.py") if ".git/" not in p.relative_to(repo).as_posix()]
    rev: dict[str, set[str]] = {}
    for rel in files:
        for d in info(rel).deps:
            rev.setdefault(d, set()).add(rel)

    affected: set[str] = set()
    test_files = {"scripts/" + t for t in py_tests}
    for path in changed_py:
        fi = info(path)
        if fi.unsure:
            return full(f"changed file has dynamic import / subprocess / unparsed code: {path}")
        if path.startswith("scripts/") and not Path(path).name.startswith("test_") and path not in rev:
            return full(f"scripts/ file not imported by anything resolvable: {path}")
        reached: set[str] = set()
        stack = [path]
        while stack:
            cur = stack.pop()
            if cur in reached:
                continue
            reached.add(cur)
            stack.extend(rev.get(cur, ()))
        if not (reached & test_files):
            return full(f"no test reaches changed file in the import graph: {path}")
        affected.update(reached)

    always = set(always_run(py_tests)) | set(lua_tests)
    selected: list[str] = []
    for t in py_tests:
        rel = "scripts/" + t
        if t in always or rel in affected or info(rel).unsure or _closure_unsure(rel, info):
            selected.append(t)
    selected.extend(lua_tests)
    return Selection(selected, False, f"{len(changed_py)} .py file(s) changed")


# ------------------------------------------------------------------ main
def _emit(data: bytes) -> None:
    if data:
        sys.stdout.flush()
        sys.stdout.buffer.write(data)
        if not data.endswith(b"\n"):
            sys.stdout.buffer.write(b"\n")
        sys.stdout.flush()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parallel", action="store_true")
    ap.add_argument("--changed-since", metavar="REF",
                    help="best-effort subset; rarely shrinks real changes on this repo. "
                         "Main value is the parallel full run (--parallel)")
    ap.add_argument("--max-workers", type=int)
    ap.add_argument("--ram-budget-mb", type=float, default=DEFAULT_RAM_BUDGET_MB)
    ap.add_argument("--list-selected", action="store_true", help="with --changed-since: print the selection and exit")
    args = ap.parse_args(argv)

    if not args.parallel and not args.changed_since:
        suite.main()
        return

    if threading.current_thread() is not threading.main_thread():
        _main_optin(args)
        return

    def on_term(signum, frame):
        _cancel_all()
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, on_term)
    try:
        _main_optin(args)
    except KeyboardInterrupt:
        _cancel_all()
        print(f"{TAG} interrupted; stopped all test process groups", flush=True)
        raise SystemExit(130)
    finally:
        signal.signal(signal.SIGTERM, previous)


def _main_optin(args: argparse.Namespace) -> None:

    py_tests = sorted(p for p in SCRIPTS.glob("test_*.py") if p.is_file())
    lua_tests = sorted(p for p in SCRIPTS.glob("test_*.lua") if p.is_file())
    if not py_tests and not lua_tests:
        raise SystemExit("run_offline_suite: no scripts/test_* found")

    if args.changed_since:
        sel = select_changed(ROOT, args.changed_since)
        if sel.fallback:
            print(f"{TAG} changed-since {args.changed_since}: fallback to full suite: {sel.reason}", flush=True)
        else:
            print(f"{TAG} changed-since {args.changed_since}: selected {len(sel.tests)} of {len(py_tests) + len(lua_tests)} tests ({sel.reason}); best-effort selection, full serial suite is the merge gate", flush=True)
        keep = set(sel.tests)
        py_tests = [p for p in py_tests if p.name in keep]
        lua_tests = [p for p in lua_tests if p.name in keep]
        if args.list_selected:
            for p in py_tests + lua_tests:
                print(p.name)
            return

    versions = suite._torch_versions()
    print(suite.torch_version_line(versions), flush=True)
    if suite.torch_pins_fatal(versions, sys.platform):
        problems = "; ".join(suite.torch_pin_problems(versions))
        print(f"FAIL torch pins: {problems} (Windows dev PC target)", flush=True)
        raise SystemExit(f"run_offline_suite: torch pins not met on Windows: {problems}")
    data_root = suite_data_root()
    print(f"[suite] temp {describe_root(tempfile.gettempdir())}", flush=True)

    workers = 1
    if args.parallel:
        workers, why = worker_count(cpu_count(), mem_available_mb(), args.ram_budget_mb, args.max_workers)
        n_heavy = sum(1 for p in py_tests if is_heavy(p))
        print(f"{TAG} workers {workers} ({why}); heavy exclusive: {n_heavy}", flush=True)

    passed = failed = skipped = 0
    check_skips: list[str] = []
    lua = suite._lua_exe()

    jobs: list[tuple[Path, list[str]]] = []
    pre: dict[str, Result] = {}
    for path in py_tests:
        reason = suite._skip_reason(path)
        if reason:
            pre[path.name] = Result(path.name, "skip", b"", f"SKIP {path.name}: {reason}")
        else:
            jobs.append((path, [sys.executable, str(path)]))
    lua_jobs: list[tuple[Path, list[str]]] = []
    if lua is not None:
        for path in lua_tests:
            reason = suite._skip_reason(path)
            if reason:
                pre[path.name] = Result(path.name, "skip", b"", f"SKIP {path.name}: {reason}")
            else:
                lua_jobs.append((path, [lua, str(path)]))

    results = execute(jobs + lua_jobs, data_root, workers, args.parallel)
    results.update(pre)

    ordered = py_tests + (lua_tests if lua is not None else [])
    for path in ordered:
        r = results[path.name]
        _emit(r.out)
        print(r.line, flush=True)
        check_skips.extend(r.skips)
        if r.status == "pass":
            passed += 1
        elif r.status == "skip":
            skipped += 1
        else:
            failed += 1
    if lua is None:
        print("FAIL lua: lua5.1 is not on PATH (install lua5.1; do not skip the Lua harness)", flush=True)
        failed += len(lua_tests) or 1

    for line in check_skips:
        print(line, flush=True)
    print(
        f"run_offline_suite: {passed} passed, {failed} failed, {skipped} skipped"
        f" (+{len(check_skips)} checks skipped inside scripts)",
        flush=True,
    )
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
