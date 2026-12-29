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
        # Small per-test budget for these tiny sleepers, so low free RAM on a shared box
        # does not reduce this run to one worker. The real RAM cap is still applied.
        b = run(repo, "run_offline_parallel.py", "--parallel", "--max-workers", "3", "--ram-budget-mb", "64",
                env_extra={"MARK_DIR": str(marks)})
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
            check("light tests did run in parallel", par_overlap, str(iv) + " " + " ".join(l for l in b.stdout.decode(errors="replace").splitlines() if "workers" in l))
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



# ---------------------------------------------------------------- R2 regressions
def _cli_select(repo: Path):
    b = run(repo, "run_offline_parallel.py", "--changed-since", "HEAD", "--list-selected")
    lines = b.stdout.decode(errors="replace").splitlines()
    return (lines[0] if lines else ""), set(lines[1:])


def _r2_repo(td: Path) -> Path:
    tests = {
        "test_cipv_signed.py": "from python.perception.cipv import select_cipv\n",
        "test_cp1252_prints.py": "from pathlib import Path\nfor p in Path('python').rglob('*.py'):\n    print(p.read_text())\n",
        "test_unrelated.py": "print('unrelated')\n",
    }
    extra = {
        "python/tools/__init__.py": "",
        "python/perception/__init__.py": "",
        "python/perception/cipv.py": "select_cipv = 1\n",
    }
    repo = make_repo(td, tests, extra)
    (repo / ".gitignore").write_text("__pycache__/\n")
    git(repo, "init", "-q")
    commit_all(repo, "base")
    return repo


def _r2_case(label: str, rel: str, body: str, required: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = _r2_repo(Path(td))
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        old = p.read_text() if p.exists() else ""
        p.write_text(old + body)
        line, names = _cli_select(repo)
        all_tests = {q.name for q in (repo / "scripts").glob("test_*.py")}
        check(f"R2 repro {label}: fallback to full suite",
              "fallback to full suite" in line and names == all_tests and required in names,
              f"{line!r} selected={sorted(names)}")


def test_r2_repro_a_orphan_module() -> None:
    _r2_case("A orphan module", "python/" + "skeptic_probe_orphan" + ".py", "print('bad')\n", "test_cp1252_prints.py")


def test_r2_repro_b_orphan_package() -> None:
    _r2_case("B orphan package init", "python/tools/__init__.py", "print('bad')\n", "test_cp1252_prints.py")


def test_r2_repro_c_root_package() -> None:
    _r2_case("C root package init", "python/__init__.py", "raise RuntimeError('skeptic probe')\n", "test_cipv_signed.py")


def test_r2_repro_d_nested_package() -> None:
    _r2_case("D nested package init", "python/perception/__init__.py", "raise RuntimeError('skeptic probe')\n", "test_cipv_signed.py")


def test_r2_parent_edges_and_unreached() -> None:
    with tempfile.TemporaryDirectory() as td:
        extra = {
            "python/pkg/__init__.py": "",
            "python/pkg/sub/__init__.py": "",
            "python/pkg/sub/leaf.py": "X = 1\n",
            "python/pkg/sub/rel.py": "from .leaf import X\n",
            "python/pkg/up.py": "from .sub.leaf import X\n",
            "python/pkg/deep.py": "",
        }
        tests = {
            "test_from.py": "from python.pkg.sub.leaf import X\n",
            "test_from_bare.py": "from pkg.sub import leaf\n",
            "test_island.py": "print(1)\n",
        }
        repo = make_repo(Path(td), tests, extra)
        (repo / ".gitignore").write_text("__pycache__/\n")
        git(repo, "init", "-q")
        commit_all(repo)
        idx = par._module_index(repo)
        want = {"python/__init__.py", "python/pkg/__init__.py", "python/pkg/sub/__init__.py"}
        for f in ("scripts/test_from.py", "python/pkg/sub/rel.py", "python/pkg/up.py"):
            got = par._analyze(repo, f, idx).deps
            need = want if f != "python/pkg/sub/rel.py" else {"python/pkg/sub/__init__.py"}
            check(f"R2 parent package edges: {f}", need <= got, f"missing={sorted(need - got)} got={sorted(got)}")
        got = par._analyze(repo, "scripts/test_from_bare.py", idx).deps
        check("R2 parent package edges: bare package import", want <= got, str(sorted(got)))
        for rel in ("python/pkg/deep.py", "tools/outside.py", "root_module.py"):
            p = repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("Y = 2\n")
        # a module imported only by another unreachable module is still reached by no test
        (repo / "python/pkg/deep.py").write_text("from python.pkg import unused_child\n")
        sel = par.select_changed(repo, "HEAD")
        check("R2 unreached python/other files fall back", sel.fallback, sel.reason)
    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        (repo / "python/lonely.py").write_text("Y = 4\n")
        sel = par.select_changed(repo, "HEAD")
        check("R2 modified unreached module falls back", sel.fallback and "python/lonely.py" in sel.reason, sel.reason)
        git(repo, "checkout", "-q", "--", ".")
        (repo / "python/island_helper.py").write_text("Z = 1\n")
        (repo / "python/lonely.py").write_text("import python.island_helper\n")
        sel = par.select_changed(repo, "HEAD")
        check("R2 module reached only by untested module falls back", sel.fallback, sel.reason)


def test_r2_repo_scanners_always_run() -> None:
    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        scans = {
            "test_scan_walk.py": "import os\nfor x in os.walk('.'):\n    pass\n",
            "test_scan_rglob.py": "from pathlib import Path\nlist(Path('.').rglob('*.py'))\n",
            "test_scan_glob.py": "from glob import glob as g\ng('**/*.py', recursive=True)\n",
            "test_scan_listdir.py": "from os import listdir as ls\nls('.')\n",
            "test_scan_scandir.py": "import os\nlist(os.scandir('.'))\n",
            "test_scan_iterdir.py": "from pathlib import Path\nlist(Path('.').iterdir())\n",
            "test_scan_git.py": "ARGS = ['git', 'ls-files']\n",
            "test_scan_indirect.py": "import helper_scan\n",
            "test_scan_read.py": "from pathlib import Path\nPath('python/pkg/leaf.py').read_text()\n",
        }
        for n, b in scans.items():
            (repo / "scripts" / n).write_text(b)
        (repo / "scripts/helper_scan.py").write_text("import os\nFILES = os.listdir('.')\n")
        (repo / "scripts/test_rv_contract.py").write_text("print('explicit')\n")
        commit_all(repo, "scanners")
        (repo / "python/pkg/leaf.py").write_text("VALUE = 9\n")
        sel = par.select_changed(repo, "HEAD")
        need = set(scans) | {"test_rv_contract.py"}
        check("R2 repo scanners always selected", not sel.fallback and need <= set(sel.tests),
              f"fallback={sel.fallback} {sel.reason} missing={sorted(need - set(sel.tests))}")
        check("R2 unrelated test still deselected with scanners", "test_other.py" not in sel.tests, str(sorted(sel.tests)))
    names = [p.name for p in (ROOT / "scripts").glob("test_*.py")]
    need = {"test_rv_diffuse_hook.py", "test_cp1252_prints.py", "test_rv_contract.py"} & set(names)
    got = set(par.always_run(names))
    check("R2 explicit always-run list includes hook, cp1252, contract", need <= got, str(sorted(need - got)))


TREE_TEST = r'''import os, sys, time, subprocess
d = os.environ["MARK_DIR"]
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
name = os.path.basename(__file__)
with open(os.path.join(d, name + ".tmp"), "w") as fh:
    fh.write(str(os.getpid()) + " " + str(child.pid) + " " + str(os.getpgid(0)))
os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name + ".pid"))
time.sleep(60)
'''


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat[stat.rfind(")") + 2:].split()[0] not in ("Z", "X")
    except FileNotFoundError:
        if sys.platform.startswith("linux"):
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _wait_dead(pids, seconds=5.0) -> bool:
    import time
    end = time.time() + seconds
    while time.time() < end:
        if not any(_alive(p) for p in pids):
            return True
        time.sleep(0.1)
    return not any(_alive(p) for p in pids)


def _read_pids(marks: Path):
    out = []
    for p in sorted(marks.glob("*.pid")):
        out.append([int(x) for x in p.read_text().split()])
    return out


def _cleanup(marks: Path, runner=None) -> None:
    import signal
    if runner is not None and runner.poll() is None:
        runner.kill()
        runner.wait()
    for row in _read_pids(marks):
        for pid in row[:2]:
            if _alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass


def test_r2_ctrl_c_kills_process_groups() -> None:
    import signal, time
    if os.name != "posix":
        print("SKIP R2 POSIX Ctrl-C test on this platform", flush=True)
        return
    for label, args, count in (("parallel", ("--parallel", "--max-workers", "2"), 2),):
        with tempfile.TemporaryDirectory() as td:
            tests = {f"test_sleep{i}.py": TREE_TEST for i in range(count)}
            tests["test_sleep_later.py"] = TREE_TEST
            repo = make_repo(Path(td), tests)
            marks = Path(td) / "marks"
            marks.mkdir()
            # force two workers even when the shared box is low on memory (test-only patch)
            driver = (
                "import sys, signal\n"
                "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
                f"sys.path.insert(0, {str(repo / 'scripts')!r})\n"
                "import run_offline_parallel as p\n"
                "p.worker_count = lambda *a, **k: (2, 'test')\n"
                f"p.main({list(args)!r})\n"
            )
            env = dict(os.environ, MARK_DIR=str(marks))
            env.pop("PYTHONPATH", None)
            runner = subprocess.Popen([PY, "-c", driver], cwd=str(repo), env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, start_new_session=True)
            try:
                end = time.time() + 30
                while time.time() < end and len(_read_pids(marks)) < count and runner.poll() is None:
                    time.sleep(0.1)
                rows = _read_pids(marks)
                check("R2 Ctrl-C: children started", len(rows) == count, str(rows))
                check("R2 Ctrl-C: each child leads its own process group",
                      bool(rows) and all(r[0] == r[2] and r[2] != os.getpgid(0) for r in rows), str(rows))
                runner.send_signal(signal.SIGINT)
                try:
                    rc = runner.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    rc = None
                check("R2 Ctrl-C: runner exits 130", rc == 130, f"rc={rc}")
                rows = _read_pids(marks)
                pids = [p for r in rows for p in r[:2]]
                check("R2 Ctrl-C: all children and grandchildren killed", bool(pids) and _wait_dead(pids),
                      str([p for p in pids if _alive(p)]))
                check("R2 Ctrl-C: queued tests not started", len(rows) == count, str(rows))
            finally:
                _cleanup(marks, runner)
                if runner.stdout:
                    runner.stdout.close()


def test_r2_posix_timeout_kills_tree() -> None:
    import time
    if os.name != "posix":
        print("SKIP R2 POSIX timeout test on this platform", flush=True)
        return
    with tempfile.TemporaryDirectory() as td:
        marks = Path(td)
        script = marks / "hang.py"
        # the timeout must outlast interpreter startup; enough time under load
        script.write_text(TREE_TEST)
        old_timeout = par.suite.TIMEOUT_S
        old_env = os.environ.get("MARK_DIR")
        try:
            os.environ["MARK_DIR"] = str(marks)
            par.suite.TIMEOUT_S = 4
            res = par.run_captured([PY, str(script)], "test_r2_hang.py", None)
            rows = _read_pids(marks)
            check("R2 POSIX timeout reported", res.status == "fail" and "timed out after 4s" in res.line,
                  f"{res.status} {res.line}")
            pids = [p for r in rows for p in r[:2]]
            check("R2 POSIX timeout kills child and grandchild", len(pids) == 2 and _wait_dead(pids),
                  f"pids={pids} alive={[p for p in pids if _alive(p)]}")
        finally:
            par.suite.TIMEOUT_S = old_timeout
            if old_env is None:
                os.environ.pop("MARK_DIR", None)
            else:
                os.environ["MARK_DIR"] = old_env
            _cleanup(marks)


def test_r2_windows_process_tree_mocked() -> None:
    from unittest import mock
    calls = []
    spawn = {}

    class FakeProc:
        pid = 4321
        returncode = None

        def __init__(self, cmd, **kw):
            spawn.update(kw)

        def communicate(self, timeout=None):
            if timeout is not None:
                raise subprocess.TimeoutExpired("fake", timeout)
            return b"", None

        def poll(self):
            return self.returncode

        def kill(self):
            calls.append(["direct-kill"])

        def wait(self, timeout=None):
            return 1

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0)

    class FakeOS:
        def __getattr__(self, name):
            if name == "name":
                return "nt"
            return getattr(os, name)

    with mock.patch.object(par, "os", FakeOS()), \
         mock.patch.object(par.subprocess, "Popen", FakeProc), \
         mock.patch.object(par.subprocess, "run", fake_run), \
         mock.patch.object(par, "torch_hub_files", lambda env: []):
        res = par.run_captured(["fake"], "test_r2_win.py", None)
    check("R2 Windows: child starts in a new process group",
          int(spawn.get("creationflags", 0)) & 0x00000200 != 0 and not spawn.get("start_new_session", False), str({k: v for k, v in spawn.items() if k != "env"}))
    check("R2 Windows timeout: taskkill kills whole tree",
          ["taskkill", "/T", "/F", "/PID", "4321"] in calls, str(calls))
    check("R2 Windows timeout reported", res.status == "fail" and "timed out" in res.line, res.line)


R2_TESTS = (test_r2_repro_a_orphan_module, test_r2_repro_b_orphan_package, test_r2_repro_c_root_package,
            test_r2_repro_d_nested_package, test_r2_parent_edges_and_unreached, test_r2_repo_scanners_always_run,
            test_r2_ctrl_c_kills_process_groups, test_r2_posix_timeout_kills_tree, test_r2_windows_process_tree_mocked)



# ---------------------------------------------------------------- R3
SK_PRE = "import sys\nfrom pathlib import Path\nROOT = Path(__file__).resolve().parents[1]\nsys.path.insert(0, str(ROOT))\nsys.path.insert(0, str(ROOT/'scripts'))\n"


def _r3_probe(label, probe_test, extra, required="test_sk_probe.py"):
    with tempfile.TemporaryDirectory() as td:
        tests = {
            "test_sk_probe.py": SK_PRE + probe_test,
            "test_sk_anchor.py": SK_PRE + "from python.leaf import VALUE\nassert VALUE == 1\n",
            "test_sk_other.py": "print('other')\n",
        }
        files = {"python/leaf.py": "VALUE = 1\n", "python/other.py": "VALUE = 2\n"}
        files.update(extra)
        repo = make_repo(Path(td), tests, files)
        (repo / ".gitignore").write_text("__pycache__/\n")
        git(repo, "init", "-q")
        commit_all(repo)
        (repo / "python/leaf.py").write_text("VALUE = 9\n")
        line, names = _cli_select(repo)
        ok = "fallback to full suite" in line or required in names
        check(f"R3 {label}: affected test selected or full fallback", ok, f"{line!r} selected={sorted(names)}")


def test_r3_p2_constructed_source_path():
    _r3_probe("P2 constructed source path",
              "p = ROOT/'python'/('le'+'af'+'.py')\nassert p.read_text().strip() == 'VALUE = 1'\n", {})


def test_r3_p3_python_helper_scanner():
    _r3_probe("P3 scanner in python helper",
              "from python import scanner\nassert all('VALUE = 1' in s for s in scanner.contents())\n",
              {"python/scanner.py": "from pathlib import Path\ndef contents():\n    return [p.read_text() for p in (Path(__file__).parent).glob('l*.py')]\n"})


def test_r3_p4_python_helper_dynamic_import():
    _r3_probe("P4 dynamic import in python helper",
              "from python import loader\nassert loader.load().VALUE == 1\n",
              {"python/loader.py": "import importlib\ndef load():\n    return importlib.import_module('python.'+'le'+'af')\n"})


def test_r3_p16_scripts_helper_dynamic_import():
    _r3_probe("P16 dynamic import in scripts helper",
              "import sk_shared\nassert sk_shared.load().VALUE == 1\n",
              {"scripts/sk_shared.py": "import importlib\ndef load():\n    return importlib.import_module('python.'+'le'+'af')\n"})


def test_r3_m02_only_importer_untested():
    with tempfile.TemporaryDirectory() as td:
        repo = make_repo(Path(td), {"test_anchor.py": "pass\n"},
                         {"python/island.py": "X = 1\n", "python/dead.py": "import python.island\n"})
        git(repo, "init", "-q")
        commit_all(repo)
        (repo / "python/island.py").write_text("X = 2\n")
        sel = par.select_changed(repo, "HEAD")
        check("R3 M02 module whose only importer is untested falls back", sel.fallback, sel.reason)


def test_r3_m31_startup_file_imported_by_test():
    for name in ("sitecustomize.py", "usercustomize.py"):
        with tempfile.TemporaryDirectory() as td:
            mod = name[:-3]
            repo = make_repo(Path(td), {"test_a.py": f"import {mod}\n", "test_b.py": "pass\n"},
                             {"python/anchor.py": "X = 1\n"})
            git(repo, "init", "-q")
            commit_all(repo)
            (repo / name).write_text("X = 1\n")
            line, names = _cli_select(repo)
            check(f"R3 M31 {name} imported by one test falls back",
                  "fallback to full suite" in line and "test_b.py" in names, f"{line!r} {sorted(names)}")


def _r3_tree_case(label, spawn):
    import time, signal
    if os.name != "posix":
        print(f"SKIP {label} on this platform", flush=True)
        return
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        mark = d / "pid"
        script = d / "tree.py"
        script.write_text("import subprocess, sys, time\n" + spawn + f"\nopen({str(mark)!r}, 'w').write(str(pid))\ntime.sleep(30)\n")
        proc = subprocess.Popen([PY, str(script)], **par._spawn_options())
        pid = None
        try:
            end = time.time() + 20
            while not mark.exists() and time.time() < end and proc.poll() is None:
                time.sleep(0.05)
            pid = int(mark.read_text()) if mark.exists() else None
            par._kill_tree(proc)
            proc.wait(timeout=10)
            check(label, pid is not None and _wait_dead([pid]), f"pid={pid}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if pid and _alive(pid):
                os.kill(pid, signal.SIGKILL)


def test_r3_m22_orphaned_grandchild_same_group():
    _r3_tree_case("R3 M22 orphaned grandchild in original process group killed",
                  "p = subprocess.Popen([sys.executable, '-c', 'import subprocess,sys; p=subprocess.Popen([sys.executable,\"-c\",\"import time;time.sleep(30)\"]); print(p.pid,flush=True)'], stdout=subprocess.PIPE, text=True)\npid = int(p.stdout.readline())\np.wait()")


def test_r3_m23_descendant_own_session():
    _r3_tree_case("R3 M23 descendant in its own session killed",
                  "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], start_new_session=True)\npid = p.pid")


def test_r3_m28_sigterm():
    import signal, time
    if os.name != "posix":
        print("SKIP R3 SIGTERM test on this platform", flush=True)
        return
    with tempfile.TemporaryDirectory() as td:
        tests = {f"test_sleep{i}.py": TREE_TEST for i in range(2)}
        repo = make_repo(Path(td), tests)
        marks = Path(td) / "marks"
        marks.mkdir()
        driver = (
            "import sys\n"
            f"sys.path.insert(0, {str(repo / 'scripts')!r})\n"
            "import run_offline_parallel as p\n"
            "p.worker_count = lambda *a, **k: (2, 'test')\n"
            "p.main(['--parallel', '--max-workers', '2'])\n"
        )
        env = dict(os.environ, MARK_DIR=str(marks))
        env.pop("PYTHONPATH", None)
        runner = subprocess.Popen([PY, "-c", driver], cwd=str(repo), env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, start_new_session=True)
        try:
            end = time.time() + 30
            while time.time() < end and len(_read_pids(marks)) < 2 and runner.poll() is None:
                time.sleep(0.1)
            rows = _read_pids(marks)
            check("R3 M28 SIGTERM: children started", len(rows) == 2, str(rows))
            runner.send_signal(signal.SIGTERM)
            try:
                rc = runner.wait(timeout=10)
            except subprocess.TimeoutExpired:
                rc = None
            check("R3 M28 SIGTERM: runner exits 143", rc == 143, f"rc={rc}")
            pids = [p for r in _read_pids(marks) for p in r[:2]]
            check("R3 M28 SIGTERM: children and grandchildren killed", bool(pids) and _wait_dead(pids),
                  str([p for p in pids if _alive(p)]))
        finally:
            _cleanup(marks, runner)
            if runner.stdout:
                runner.stdout.close()


def test_r3_m33_windows_taskkill_fallback():
    from unittest import mock

    class FakeOS:
        def __getattr__(self, name):
            return "nt" if name == "name" else getattr(os, name)

    for label, behavior in (("fails", "fail"), ("raises", "raise")):
        calls = []

        class P:
            pid = 123

            def kill(self):
                calls.append("direct-kill")

        def fake_run(*a, **k):
            if behavior == "raise":
                raise OSError("taskkill missing")
            return subprocess.CompletedProcess(a, 1)

        with mock.patch.object(par, "os", FakeOS()), mock.patch.object(par.subprocess, "run", fake_run):
            par._kill_tree(P())
        check(f"R3 M33 Windows taskkill {label}: direct-kill fallback", calls == ["direct-kill"], str(calls))


def test_r3_help_text_accurate():
    b = subprocess.run([PY, str(RUNNER), "--help"], capture_output=True, timeout=60)
    text = " ".join(b.stdout.decode(errors="replace").split())
    check("R3 help does not claim fallback whenever unsure", "whenever unsure" not in text, text)
    check("R3 help names best-effort limits", "best-effort" in text, text)


R3_TESTS = (test_r3_p2_constructed_source_path, test_r3_p3_python_helper_scanner,
            test_r3_p4_python_helper_dynamic_import, test_r3_p16_scripts_helper_dynamic_import,
            test_r3_m02_only_importer_untested, test_r3_m31_startup_file_imported_by_test,
            test_r3_m22_orphaned_grandchild_same_group, test_r3_m23_descendant_own_session,
            test_r3_m28_sigterm, test_r3_m33_windows_taskkill_fallback, test_r3_help_text_accurate)


# ---------------------------------------------------------------- R4
def _r4_select(probe_test, extra):
    with tempfile.TemporaryDirectory() as td:
        tests = {
            "test_sk_probe.py": SK_PRE + probe_test,
            "test_sk_anchor.py": SK_PRE + "import python.leaf\n",
            "test_sk_other.py": "print('other')\n",
        }
        files = {"python/leaf.py": "VALUE = 1\n"}
        files.update(extra)
        repo = make_repo(Path(td), tests, files)
        (repo / ".gitignore").write_text("__pycache__/\n")
        git(repo, "init", "-q")
        commit_all(repo)
        (repo / "python/leaf.py").write_text("VALUE = 9\n")
        return run(repo, "run_offline_parallel.py", "--changed-since", "HEAD", "--list-selected")


def _r4_selected(label, probe_test, extra):
    b = _r4_select(probe_test, extra)
    lines = b.stdout.decode(errors="replace").splitlines()
    first = lines[0] if lines else ""
    names = set(lines[1:])
    ok = (b.returncode == 0 and "selected " in first and "fallback" not in first
          and "test_sk_probe.py" in names and "test_sk_other.py" not in names)
    check(label, ok, f"rc={b.returncode} {first!r} selected={sorted(names)}")


def test_r4_m42_builtin_open_computed_path():
    _r4_selected("R4 M42 builtin open() with computed path selected",
                 "p = ROOT/'python'/('le'+'af'+'.py')\nwith open(p) as fh:\n    assert fh.read().strip() == 'VALUE = 1'\n", {})


def test_r4_m45_python_helper_two_levels():
    _r4_selected("R4 M45 computed read in python helper two levels deep selected",
                 "from python import a\nassert a.get().strip() == 'VALUE = 1'\n",
                 {"python/a.py": "from python import b\ndef get():\n    return b.rd()\n",
                  "python/b.py": "from pathlib import Path\ndef rd():\n    p = Path(__file__).resolve().parent / ('le' + 'af' + '.py')\n    return p.read_text()\n"})


def test_r4_m38_partial_selection_suffix():
    suffix = "; best-effort selection, full serial suite is the merge gate"
    with tempfile.TemporaryDirectory() as td:
        repo = deps_repo(Path(td))
        cases = [
            ("leaf change", "python/pkg/leaf.py", ("--changed-since", "HEAD", "--list-selected")),
            ("test change", "scripts/test_other.py", ("--changed-since", "HEAD", "--list-selected")),
            ("executed selection", "python/other.py", ("--changed-since", "HEAD")),
            ("parallel selection", "python/pkg/leaf.py", ("--parallel", "--changed-since", "HEAD")),
        ]
        for label, rel, args in cases:
            git(repo, "reset", "-q", "--hard", "HEAD")
            git(repo, "clean", "-q", "-fd")
            with open(repo / rel, "a") as fh:
                fh.write("\n# r4 change\n")
            b = run(repo, "run_offline_parallel.py", *args)
            lines = [l for l in b.stdout.decode(errors="replace").splitlines()
                     if l.startswith("[suite-parallel] changed-since") and " selected " in l]
            ok = b.returncode == 0 and len(lines) == 1 and all(l.endswith(suffix) for l in lines)
            check(f"R4 M38 partial selection line ends with best-effort suffix ({label})", ok,
                  f"rc={b.returncode} lines={lines!r} err={b.stderr.decode(errors='replace')[-300:]!r}")


def test_r4_help_explains_usefulness():
    b = subprocess.run([PY, str(RUNNER), "--help"], capture_output=True, timeout=60)
    text = " ".join(b.stdout.decode(errors="replace").split())
    check("R4 help says changed-deps rarely shrinks and parallel full run is main value",
          b.returncode == 0 and "rarely shrinks real changes" in text and "parallel full run" in text, text)


R4_TESTS = (test_r4_m42_builtin_open_computed_path, test_r4_m45_python_helper_two_levels,
            test_r4_m38_partial_selection_suffix, test_r4_help_explains_usefulness)


def main() -> int:
    for fn in (test_worker_cap_ram, test_heavy_detection, test_serial_default_identical, test_serial_runner_untouched,
               test_parallel_same_results_and_order, test_parallel_heavy_exclusive, test_changed_selection_shrinks,
               test_changed_fallbacks, test_changed_cli_logs_and_runs, test_always_run_real_repo) + R2_TESTS + R3_TESTS + R4_TESTS:
        try:
            fn()
        except Exception as exc:
            check(fn.__name__ + " raised", False, repr(exc))
    bad = RESULTS.count(False)
    print(f"test_suite_parallel: {len(RESULTS) - bad} passed, {bad} failed", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
