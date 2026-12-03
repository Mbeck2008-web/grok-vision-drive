#!/usr/bin/env python3
"""Scripted AST mutation run for #311 (cam-fetch-threads), adapted from vehpoll_mutate.py.

    camfetch_mutate.py <scratch-parent> <out-dir> [-j 4] [--control-only]

Mutates only the lines the non-test source files gained between BASE (main 6bbddf0) and SHA (292b14e):
python/data/capture_stamp.py, python/sensors/cameras.py, scripts/collect_scene_lanes.py.
(scripts/bench_cam_fetch_ab.py is a bench tool, not product code: excluded, stated in the report.)
Each worker owns one detached worktree of this branch under <scratch-parent>; a mutant is written over
the file (ast.unparse), both test files are run, the file is restored. Killed = either file fails
(nonzero rc or timeout). Round-trip control: ast.unparse of each unmutated file must pass both.
"""
from __future__ import annotations

import ast
import concurrent.futures as cf
import copy
import os
import re
import subprocess
import sys
from pathlib import Path

BASE, SHA = "6bbddf0", "292b14e"
FILES = ("python/data/capture_stamp.py", "python/sensors/cameras.py", "scripts/collect_scene_lanes.py")
PY = "/workspace/skeptic/venv312/bin/python"
HERE = Path(__file__).resolve().parents[1]
TIMEOUT = 420
ENV = {**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "CAMFETCH_EXAMPLES": "0.3",
       "CAMFETCH_MAIN_TREE": "/workspace/swarm/swarm-4/wt-main-6bbddf0",
       "CAMFETCH_MAIN_CACHE": "/workspace/swarm/swarm-4/cam-fetch/main_cache"}

SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
        ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}


def changed_lines(path: str) -> set[int]:
    out = subprocess.run(["git", "-C", str(HERE), "diff", "-U0", BASE, SHA, "--", path],
                         capture_output=True, text=True, check=True).stdout
    lines: set[int] = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, n = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + n))
    return lines


def sites(tree: ast.AST, lines: set[int]):
    found = []
    doc = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.Module, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            doc.add(id(node.body[0]))
    for idx, node in enumerate(ast.walk(tree)):
        ln = getattr(node, "lineno", None)
        if ln is None or ln not in lines or id(node) in doc:
            continue
        if isinstance(node, ast.Compare):
            for i, op in enumerate(node.ops):
                if type(op) in SWAP:
                    found.append((idx, "cmp", i, ln, f"{type(op).__name__}->{SWAP[type(op)].__name__}"))
        elif isinstance(node, ast.BoolOp):
            found.append((idx, "boolop", 0, ln, "and<->or"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            found.append((idx, "not", 0, ln, "drop not"))
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                found.append((idx, "bool", 0, ln, f"{node.value}->{not node.value}"))
            elif isinstance(node.value, int):
                found.append((idx, "int+", 0, ln, f"{node.value}->{node.value + 1}"))
                if node.value > 0:
                    found.append((idx, "int-", 0, ln, f"{node.value}->{node.value - 1}"))
        elif isinstance(node, ast.Slice) and node.step is not None:
            found.append((idx, "slice_step", 0, ln, "drop slice step"))
        elif isinstance(node, ast.If):
            found.append((idx, "if_true", 0, ln, "if cond -> True"))
            found.append((idx, "if_false", 0, ln, "if cond -> False"))
        elif isinstance(node, ast.Return):
            found.append((idx, "ret_none", 0, ln, "return -> return None"))
        elif isinstance(node, (ast.Expr, ast.Assign, ast.AugAssign)):
            found.append((idx, "del", 0, ln, "statement -> pass"))
    return found


def apply(tree: ast.AST, site) -> ast.AST:
    idx, kind, sub, _ln, _d = site
    new = copy.deepcopy(tree)
    nodes = list(ast.walk(new))
    node = nodes[idx]
    parent_of = {}
    for p in nodes:
        for field, value in ast.iter_fields(p):
            if isinstance(value, list):
                for i, ch in enumerate(value):
                    if isinstance(ch, ast.AST):
                        parent_of[id(ch)] = (p, field, i)
            elif isinstance(value, ast.AST):
                parent_of[id(value)] = (p, field, None)

    def replace(old, newnode):
        p, field, i = parent_of[id(old)]
        if i is None:
            setattr(p, field, newnode)
        else:
            getattr(p, field)[i] = newnode

    if kind == "cmp":
        node.ops[sub] = SWAP[type(node.ops[sub])]()
    elif kind == "boolop":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif kind == "not":
        replace(node, node.operand)
    elif kind == "bool":
        node.value = not node.value
    elif kind == "int+":
        node.value += 1
    elif kind == "int-":
        node.value -= 1
    elif kind == "slice_step":
        node.step = None
    elif kind == "if_true":
        node.test = ast.Constant(True)
    elif kind == "if_false":
        node.test = ast.Constant(False)
    elif kind == "ret_none":
        node.value = None
    elif kind == "del":
        replace(node, ast.Pass())
    ast.fix_missing_locations(new)
    return new


def run_tests(tree_dir: Path) -> dict:
    res = {}
    for name, script, args in (("props", "scripts/test_cam_fetch_props.py", []),
                               ("hist", "scripts/test_cam_fetch_threads.py", [])):
        try:
            p = subprocess.run([PY, script, *args], cwd=tree_dir, capture_output=True, text=True, timeout=TIMEOUT,
                               env={**ENV, "CAMFETCH_SRC_ROOT": str(tree_dir)})
            txt = p.stdout + p.stderr
            why = ""
            fails = [ln for ln in txt.splitlines() if ln.startswith("FAIL ")]
            if fails:
                why = fails[0][:160]
            elif p.returncode != 0:
                why = (txt.strip().splitlines() or ["?"])[-1][:160]
            res[name] = ("killed" if p.returncode != 0 else "survived", why)
        except subprocess.TimeoutExpired:
            res[name] = ("killed", f"timeout {TIMEOUT}s")
    return res


def main() -> int:
    scratch, out = Path(sys.argv[1]), Path(sys.argv[2])
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 4
    out.mkdir(parents=True, exist_ok=True)
    head = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    workers = []
    for i in range(j):
        wt = scratch / f"mut-w{i}"
        if not wt.exists():
            subprocess.run(["git", "-C", str(HERE), "worktree", "add", "--detach", str(wt), head], check=True,
                           capture_output=True)
        else:
            subprocess.run(["git", "-C", str(wt), "checkout", "-q", "--detach", head], check=True)
            subprocess.run(["git", "-C", str(wt), "checkout", "-q", "--", "."], check=True)
        workers.append(wt)
    originals = {f: (HERE / f).read_text(encoding="utf-8") for f in FILES}
    trees = {f: ast.parse(originals[f]) for f in FILES}
    jobs = [("control", f, None) for f in FILES]
    if "--control-only" not in sys.argv:
        n = 0
        for f in FILES:
            for s in sites(trees[f], changed_lines(f)):
                n += 1
                jobs.append((f"m{n:03d}", f, s))
    import queue
    free: queue.Queue = queue.Queue()
    for w in workers:
        free.put(w)

    def one(job):
        mid, f, s = job
        src = ast.unparse(trees[f] if s is None else apply(trees[f], s))
        w = free.get()
        try:
            (w / f).write_text(src, encoding="utf-8")
            r = run_tests(w)
        finally:
            (w / f).write_text(originals[f], encoding="utf-8")
            free.put(w)
        (out / "mutants").mkdir(exist_ok=True)
        (out / "mutants" / f"{mid}.txt").write_text(f"{mid} {f} {s}\n{r}\n", encoding="utf-8")
        return mid, f, s, r

    rows = []
    with cf.ThreadPoolExecutor(max_workers=j) as ex:
        for mid, f, s, r in ex.map(one, jobs):
            union = "killed" if any(v[0] == "killed" for v in r.values()) else "survived"
            ln = "" if s is None else s[3]
            desc = "round-trip control" if s is None else f"{s[1]} {s[4]}"
            src_line = "" if s is None else originals[f].splitlines()[s[3] - 1].strip()[:100]
            rows.append((mid, union, f, ln, desc, src_line, r["props"][0], r["props"][1], r["hist"][0], r["hist"][1]))
            print("\t".join(map(str, rows[-1][:9])), flush=True)
    with open(out / "results.tsv", "w", encoding="utf-8") as fh:
        fh.write("mid\tunion\tfile\tL\tmutation\tsource\tprops\tprops_why\thist\thist_why\n")
        for r in rows:
            fh.write("\t".join(str(x).replace("\t", " ") for x in r) + "\n")
    with open(out / "survivors.txt", "w", encoding="utf-8") as fh:
        for r in rows:
            if r[0] != "control" and r[1] == "survived":
                fh.write(f"{r[0]}\t{r[2]}:L{r[3]}\t{r[4]}\t{r[5]}\n")
    ctl = [r for r in rows if r[0] == "control"]
    print("controls:", [(r[2], r[1]) for r in ctl])
    m = [r for r in rows if r[0] != "control"]
    print(f"mutants={len(m)} killed_union={sum(r[1] == 'killed' for r in m)} "
          f"killed_props={sum(r[6] == 'killed' for r in m)} killed_hist={sum(r[8] == 'killed' for r in m)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
