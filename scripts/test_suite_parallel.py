#!/usr/bin/env python3
"""B7: bounded parallel runner + changed-dependency selection (scripts/run_offline_parallel.py).

Spec-derived checks:
* worker cap = min(cpu cap, RAM cap from MemAvailable / per-test budget, --max-workers); never < 1.
* the existing serial runner scripts/run_offline_suite.py is untouched, and the new entry point
  without --parallel delegates to it (byte-identical output, same exit code).
* parallel output is buffered per test and printed in suite order; same PASS/FAIL/SKIP and summary format.
* heavy tests (train / model loading / long timeouts) run exclusively.
* --changed-since selects by a static AST import graph, always keeps the safety/hook tests, and falls
  back to the FULL suite (one log line with the reason) whenever the graph is unsure.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

RESULTS: list[bool] = []


def norm(cp):
    """Blank free-space, MemAvailable and RAM-derived worker-count figures the runners log (change between runs); nothing else."""
    import re
    cp.stdout = re.sub(rb"free=[0-9.]+ GB", b"free=<N> GB", cp.stdout)
    cp.stdout = re.sub(rb"avail_mb=[0-9]+", b"avail_mb=<N>", cp.stdout)
    cp.stdout = re.sub(rb"workers [0-9]+ \(cpu_cap=[0-9]+ ram_cap=[0-9]+", b"workers <N> (cpu_cap=<N> ram_cap=<N>", cp.stdout)
    return cp


def check(name: str, cond: bool, info: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f" [{info}]" if info and not cond else ""), flush=True)
    RESULTS.append(bool(cond))


try:
    import run_offline_parallel as par  # noqa: E402
except Exception as exc:  # fail-first: module absent
    par = None
    print(f"FAIL import run_offline_parallel: {exc!r}", flush=True)
    RESULTS.append(False)

PY = sys.executable
RUNNER = HERE / "run_offline_parallel.py"
SERIAL = HERE / "run_offline_suite.py"

FAKE_TEST = '''import sys
print("hello from {name}")
sys.exit({code})
'''


def make_repo(tmp: Path, tests: dict[str, str], extra: dict[str, str] | None = None) -> Path:
    """A throwaway repo: real runner + gvd_test_env + parallel runner, fake tests."""
    repo = tmp / "repo"
    (repo / "scripts").mkdir(parents=True)
    (repo / "python").mkdir()
    (repo / "python" / "__init__.py").write_text("")
    for f in ("run_offline_suite.py", "gvd_test_env.py", "run_offline_parallel.py"):
        if (HERE / f).exists():
            shutil.copy(HERE / f, repo / "scripts" / f)
    for name, body in tests.items():
        (repo / "scripts" / name).write_text(body)
    for rel, body in (extra or {}).items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)
    return repo


def git(repo: Path, *args: str) -> str:
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, env=env, check=True).stdout


def commit_all(repo: Path, msg: str = "c") -> None:
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", msg)


def run(repo: Path, script: str, *args: str, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.update(env_extra or {})
    return subprocess.run([PY, str(repo / "scripts" / script), *args], cwd=str(repo), env=env,
                          capture_output=True, timeout=300)


def base_tests() -> dict[str, str]:
    return {
        "test_a_ok.py": FAKE_TEST.format(name="a", code=0),
        "test_b_bad.py": FAKE_TEST.format(name="b", code=3),
        "test_c_ok.py": "import sys, time\nsys.stderr.write('c err\\n')\nprint('c out')\n",
        "test_d_win.py": "# gvd-ci: requires windows\nimport sys\nsys.exit(1)\n",
    }


# ---------------------------------------------------------------- worker cap
def test_worker_cap_ram() -> None:
    if par is None:
        return check("worker cap from RAM", False, "module missing")
    mi = "MemTotal:       16000000 kB\nMemFree:  100 kB\nMemAvailable:    {mb} kB\n"
    check("meminfo parse MemAvailable", par.mem_available_mb(mi.format(mb=4 * 1024 * 1024)) == 4096.0)
    # 4 GiB available, 1 GiB budget -> 4 by RAM; cpu 8 -> 4
    n, why = par.worker_count(cpu=8, avail_mb=4096, budget_mb=1024, max_workers=None)
    check("RAM cap binds (4096/1024=4 < cpu 8)", n == 4, f"{n} {why}")
    n, why = par.worker_count(cpu=2, avail_mb=16384, budget_mb=1024, max_workers=None)
    check("CPU cap binds", n == 2, f"{n} {why}")
    n, why = par.worker_count(cpu=8, avail_mb=512, budget_mb=1024, max_workers=None)
    check("low RAM -> 1 worker", n == 1, f"{n} {why}")
    n, why = par.worker_count(cpu=8, avail_mb=16384, budget_mb=1024, max_workers=3)
    check("--max-workers lowers", n == 3, f"{n} {why}")
    n, why = par.worker_count(cpu=8, avail_mb=2048, budget_mb=1024, max_workers=16)
    check("--max-workers cannot exceed RAM cap", n == 2, f"{n} {why}")
    n, why = par.worker_count(cpu=8, avail_mb=16384, budget_mb=256, max_workers=None)
    check("smaller budget raises RAM cap (cpu binds)", n == 8, f"{n} {why}")
    check("unknown MemAvailable -> 1 worker", par.worker_count(cpu=8, avail_mb=None, budget_mb=1024, max_workers=None)[0] == 1)


def test_heavy_detection() -> None:
    if par is None:
        return check("heavy detection", False, "module missing")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "test_trainer2_recipe_cli.py").write_text("print(1)\n")
        (d / "test_plain.py").write_text("print(1)\n")
        (d / "test_loads.py").write_text("import torch\nm = torch.load('x')\n")
        (d / "test_trains.py").write_text("loss.backward()\nopt.step()\n")
        (d / "test_long.py").write_text("print(1)\n")
        check("trainer2_recipe_cli is heavy", par.is_heavy(d / "test_trainer2_recipe_cli.py"))
        check("torch.load is heavy", par.is_heavy(d / "test_loads.py"))
        check("training loop is heavy", par.is_heavy(d / "test_trains.py"))
        check("long-timeout script is heavy", par.is_heavy(d / "test_long.py", timeouts={"test_long.py": 600}))
        check("plain test is not heavy", not par.is_heavy(d / "test_plain.py"))


# ---------------------------------------------------------------- serial default
def test_serial_default_identical() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = make_repo(Path(td), base_tests())
        a = run(repo, "run_offline_suite.py")
        b = run(repo, "run_offline_parallel.py")
        a = norm(a)
        b = norm(b)
        check("serial default: new entry == run_offline_suite stdout", a.stdout == b.stdout,
              f"{a.stdout!r} vs {b.stdout!r}")
        check("serial default: same stderr", a.stderr == b.stderr)
        check("serial default: same exit code", a.returncode == b.returncode == 1, f"{a.returncode} {b.returncode}")
        check("serial default: summary present", b"run_offline_suite: 2 passed, 1 failed" in a.stdout, a.stdout.decode(errors="replace")[-300:])


def test_serial_runner_untouched() -> None:
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", "origin/main", "--", "scripts/run_offline_suite.py"])
        check("scripts/run_offline_suite.py unchanged vs origin/main", out.returncode == 0)
    except OSError as exc:
        check("scripts/run_offline_suite.py unchanged vs origin/main", False, str(exc))


# ---------------------------------------------------------------- parallel
def test_parallel_same_results_and_order() -> None:
    if par is None:
        return check("parallel results", False, "module missing")
    with tempfile.TemporaryDirectory() as td:
        repo = make_repo(Path(td), base_tests())
        a = run(repo, "run_offline_suite.py")
        outs = []
        for _ in range(3):
            b = run(repo, "run_offline_parallel.py", "--parallel", "--max-workers", "3")
            outs.append(b)
        b = outs[0]
        check("parallel: exit code same as serial", a.returncode == b.returncode, f"{a.returncode} {b.returncode}")
        sa = [l for l in a.stdout.decode().splitlines() if l.startswith(("PASS ", "FAIL ", "SKIP "))]
        sb = [l for l in b.stdout.decode().splitlines() if l.startswith(("PASS ", "FAIL ", "SKIP "))]
        check("parallel: same PASS/FAIL/SKIP lines in suite order", sa == sb, f"{sa} vs {sb}")
        la = a.stdout.decode().splitlines()[-1]
        lb = b.stdout.decode().splitlines()[-1]
        check("parallel: same summary line", la == lb, f"{la!r} vs {lb!r}")
        txt = b.stdout.decode()
        check("parallel: per-test output kept before its result line",
              txt.find("hello from a") < txt.find("PASS test_a_ok.py") < txt.find("hello from b") < txt.find("FAIL test_b_bad.py"), txt)
        check("parallel: stderr merged with stdout", "c err" in txt and "c out" in txt)
        check("parallel: deterministic across runs", all(norm(o).stdout == norm(b).stdout for o in outs), repr([norm(o).stdout for o in outs]))
        check("parallel: logs worker count", "[suite-parallel] workers" in txt, txt[:600])
        try:
            txt.encode("ascii")
            check("parallel: ASCII output", True)
        except UnicodeEncodeError:
            check("parallel: ASCII output", False)


def test_parallel_heavy_exclusive() -> None:
    if par is None:
        return check("heavy exclusive", False, "module missing")
    # each test records start/end; heavy must not overlap any other
    body = ("import time, os, sys\n"
            "d = os.environ['MARK_DIR']\n"
            "open(os.path.join(d, '{name}.start'), 'w').write(str(time.time()))\n"
            "time.sleep({sleep})\n"
            "open(os.path.join(d, '{name}.end'), 'w').write(str(time.time()))\n")
    tests = {
        "test_trainer2_recipe_cli.py": body.format(name="heavy", sleep=1.0),
        "test_p1.py": body.format(name="p1", sleep=0.6),
        "test_p2.py": body.format(name="p2", sleep=0.6),
        "test_p3.py": body.format(name="p3", sleep=0.6),
    }
    with tempfile.TemporaryDirectory() as td:
        repo = make_repo(Path(td), tests)
        marks = Path(td) / "marks"
        marks.mkdir()
        b = run(repo, "run_offline_parallel.py", "--parallel", "--max-workers", "3", env_extra={"MARK_DIR": str(marks)})
        check("heavy exclusive: run ok", b.returncode == 0, b.stdout.decode()[-400:] + b.stderr.decode()[-400:])
        try:
            iv = {}
            for f in marks.glob("*.start"):
                n = f.stem
                iv[n] = (float(f.read_text()), float((marks / (n + ".end")).read_text()))
            hs, he = iv["heavy"]
            overlap = [n for n, (s, e) in iv.items() if n != "heavy" and s < he and hs < e]
            check("heavy test ran exclusively", not overlap and len(iv) == 4, f"overlap={overlap} iv={iv}")
            light = [n for n in iv if n != "heavy"]
            par_overlap = any(iv[x][0] < iv[y][1] and iv[y][0] < iv[x][1] for i, x in enumerate(light) for y in light[i + 1:])
            check("light tests did run in parallel", par_overlap, str(iv))
        except (OSError, KeyError, ValueError) as exc:
            check("heavy test ran exclusively", False, repr(exc))


# ---------------------------------------------------------------- changed deps
LEAF = "VALUE = 1\n"
MID = "from python.pkg.leaf import VALUE\n"


def deps_repo(td: Path) -> Path:
    tests = {
        "test_leaf_user.py": "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nfrom python.pkg.mid import VALUE\n",
        "test_other.py": "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\nimport python.other\n",
        "test_dyn.py": "import importlib\n",
        "test_sub.py": "import subprocess, sys\n",
        "test_rv_diffuse_hook.py": "print('hook')\n",
        "test_rv_safety_isolation.py": "print('s')\n",
        "test_planning_safety_fuzz.py": "print('s')\n",
        "test_aeb_thing.py": "print('s')\n",
        "test_heartbeat_x.py": "print('s')\n",
        "test_engage_y.py": "print('s')\n",
    }
    extra = {
        "python/pkg/__init__.py": "",
        "python/pkg/leaf.py": LEAF,
        "python/pkg/mid.py": MID,
        "python/other.py": "X = 2\n",
        "python/lonely.py": "Y = 3\n",
    }
    repo = make_repo(td, tests, extra)
    git(repo, "init", "-q")
    commit_all(repo, "base")
    return repo


ALWAYS = {"test_rv_diffuse_hook.py", "test_rv_safety_isolation.py", "test_planning_safety_fuzz.py",
          "test_aeb_thing.py", "test_heartbeat_x.py", "test_engage_y.py"}


def selection(repo: Path, ref: str = "HEAD"):
    sel = par.select_changed(repo, ref)
    return sel


def test_changed_selection_shrinks() -> None:
    if par is None:
        return check("changed selection", False, "module missing")
    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        (repo / "python/pkg/leaf.py").write_text("VALUE = 2\n")
        sel = selection(repo)
        names = set(sel.tests)
        check("leaf change: not fallback", not sel.fallback, sel.reason)
        check("leaf change: transitive user selected", "test_leaf_user.py" in names, str(sorted(names)))
        check("leaf change: unrelated test deselected", "test_other.py" not in names, str(sorted(names)))
        check("leaf change: dynamic-import test always kept", "test_dyn.py" in names, str(sorted(names)))
        check("leaf change: subprocess test always kept", "test_sub.py" in names, str(sorted(names)))
        check("leaf change: always-run safety/hook set kept", ALWAYS <= names, str(sorted(names)))
        check("leaf change: selection shrinks", len(names) < 10, str(sorted(names)))
        # changed test file selects itself
        git(repo, "checkout", "-q", "--", ".")
        (repo / "scripts/test_other.py").write_text("import python.other\nprint(1)\n")
        sel = selection(repo)
        check("changed test file selects itself", "test_other.py" in sel.tests and not sel.fallback, f"{sel.reason} {sorted(sel.tests)}")
        # no changes -> only always-run + unsure
        git(repo, "checkout", "-q", "--", ".")
        sel = selection(repo)
        check("no changes: unrelated static tests deselected", "test_other.py" not in sel.tests and not sel.fallback, str(sorted(sel.tests)))


def _fallback_case(label: str, mutate) -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        mutate(repo)
        sel = selection(repo)
        allt = sorted(p.name for p in (repo / "scripts").glob("test_*.py"))
        check(f"fallback: {label}", sel.fallback and sorted(sel.tests) == allt and bool(sel.reason),
              f"fallback={sel.fallback} reason={sel.reason} tests={sorted(sel.tests)}")


def test_changed_fallbacks() -> None:
    if par is None:
        return check("changed fallbacks", False, "module missing")

    def w(rel, body):
        def m(repo):
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body)
        return m

    _fallback_case("non-.py data/config change", w("config/x.yaml", "a: 1\n"))
    _fallback_case("runner changed", w("scripts/run_offline_suite.py", "# changed\n"))
    _fallback_case("parallel runner changed", w("scripts/run_offline_parallel.py", "# changed\n"))
    _fallback_case("gvd_test_env changed", w("scripts/gvd_test_env.py", "# changed\n"))
    _fallback_case("conftest changed", w("conftest.py", "\n"))
    _fallback_case("hook test changed", w("scripts/test_rv_diffuse_hook.py", "print('hook2')\n"))
    _fallback_case("unresolvable scripts/ helper changed", w("scripts/orphan_helper.py", "Z = 1\n"))
    _fallback_case("changed file uses dynamic import", w("python/other.py", "import importlib\nX = 3\n"))
    _fallback_case("changed file uses exec", w("python/other.py", "exec('X = 3')\n"))
    _fallback_case("changed file spawns python subprocess", w("python/other.py", "import subprocess\nsubprocess.run(['python', 'a.py'])\n"))
    _fallback_case("changed file fails to parse", w("python/other.py", "def (:\n"))

    def delete_py(repo):
        (repo / "python/other.py").unlink()
    _fallback_case("python file deleted", delete_py)

    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        sel = par.select_changed(repo, "no-such-ref")
        check("fallback: unknown ref", sel.fallback and bool(sel.reason), sel.reason)


def test_changed_cli_logs_and_runs() -> None:
    if par is None:
        return check("changed cli", False, "module missing")
    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        (repo / "python/pkg/leaf.py").write_text("VALUE = 2\n")
        b = run(repo, "run_offline_parallel.py", "--changed-since", "HEAD")
        txt = b.stdout.decode()
        check("cli shrink: logs selection", "[suite-parallel] changed-since" in txt and "selected" in txt, txt)
        check("cli shrink: deselected test not run", "PASS test_other.py" not in txt, txt)
        check("cli shrink: hook ran", "PASS test_rv_diffuse_hook.py" in txt, txt)
        (repo / "data.json").write_text("{}")
        b = run(repo, "run_offline_parallel.py", "--changed-since", "HEAD")
        lines = [l for l in b.stdout.decode().splitlines() if "fallback" in l]
        check("cli fallback: one log line with reason", len(lines) == 1 and "data.json" in lines[0], b.stdout.decode())
        check("cli fallback: full suite ran", "PASS test_other.py" in b.stdout.decode(), b.stdout.decode())


def test_always_run_real_repo() -> None:
    if par is None:
        return check("always-run real repo", False, "module missing")
    names = [p.name for p in (ROOT / "scripts").glob("test_*.py")]
    always = set(par.always_run(names))
    need = {"test_rv_diffuse_hook.py", "test_rv_safety_isolation.py", "test_planning_safety_fuzz.py"}
    check("always-run includes hook + safety isolation + planning fuzz", need <= always, str(sorted(need - always)))
    safety = {n for n in names if any(k in n for k in ("safety", "aeb", "heartbeat", "engage", "deadman"))}
    check("always-run includes every safety/aeb/heartbeat/engage/deadman test", safety <= always, str(sorted(safety - always)))


def main() -> int:
    for fn in (test_worker_cap_ram, test_heavy_detection, test_serial_default_identical, test_serial_runner_untouched,
               test_parallel_same_results_and_order, test_parallel_heavy_exclusive, test_changed_selection_shrinks,
               test_changed_fallbacks, test_changed_cli_logs_and_runs, test_always_run_real_repo):
        try:
            fn()
        except Exception as exc:
            check(fn.__name__ + " raised", False, repr(exc))
    bad = RESULTS.count(False)
    print(f"test_suite_parallel: {len(RESULTS) - bad} passed, {bad} failed", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
