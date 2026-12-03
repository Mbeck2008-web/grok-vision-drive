#!/usr/bin/env python3
"""Scripted mutation run for the veh-poll change (manual-mutant substitute for mutmut).

    vehpoll_mutate.py <repo-root> <sha> <out-dir> [-j 3]

Mutates only the lines recorder_v4.py gained between main 6bbddf0 and <sha> (ast operators: compare / and-or /
not / int +1 / bool flip / return value / if-condition / statement deletion / the 1.36 regex), runs
scripts/test_vehpoll_props.py against every mutant (VEHPOLL_REC_FILE, VEHPOLL_SRC_ROOT=<repo-root>), writes
<out-dir>/results.tsv and survivors.txt.  Survivors need a human look (equivalent mutants exist).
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

BASE = "6bbddf0"
REC = "python/collect/recorder_v4.py"
HERE = Path(__file__).resolve().parent
TEST = HERE / "test_vehpoll_props.py"
PY = os.environ.get("VEHPOLL_PY", "/workspace/skeptic/venv312/bin/python")


def changed_lines(root: Path, sha: str) -> set[int]:
    out = subprocess.run(["git", "-C", str(root), "diff", "-U0", BASE, sha, "--", REC], capture_output=True, text=True, check=True).stdout
    lines: set[int] = set()
    for m in re.finditer(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", out, re.M):
        start, n = int(m.group(1)), int(m.group(2) or 1)
        lines.update(range(start, start + n))
    return lines


SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq,
        ast.Is: ast.IsNot, ast.IsNot: ast.Is, ast.In: ast.NotIn, ast.NotIn: ast.In}


def sites(tree: ast.AST, lines: set[int]):
    """Yield (id, lineno, description). id is the visit index of the node to mutate."""
    found = []
    doc_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.Module)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant) and isinstance(node.body[0].value.value, str):
            doc_nodes.add(id(node.body[0]))
    for idx, node in enumerate(ast.walk(tree)):
        ln = getattr(node, "lineno", None)
        if ln is None or ln not in lines or id(node) in doc_nodes:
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
            elif isinstance(node.value, str) and "1\\." in node.value:
                found.append((idx, "regex", 0, ln, "gate regex 1.36->1.37"))
        elif isinstance(node, ast.If):
            found.append((idx, "if_true", 0, ln, "if cond -> True"))
            found.append((idx, "if_false", 0, ln, "if cond -> False"))
        elif isinstance(node, ast.Return):
            found.append((idx, "ret_none", 0, ln, "return -> return None"))
            if node.value is not None and isinstance(node.value, (ast.List, ast.Dict)):
                found.append((idx, "ret_junk", 0, ln, "return [] -> return [{}]"))
        elif isinstance(node, (ast.Expr, ast.Assign, ast.AugAssign)):
            found.append((idx, "del", 0, ln, "statement -> pass"))
        elif isinstance(node, ast.Continue):
            found.append((idx, "del", 0, ln, "continue -> pass"))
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
    elif kind == "regex":
        node.value = node.value.replace("1\\.36", "1\\.37")
    elif kind == "if_true":
        node.test = ast.Constant(True)
    elif kind == "if_false":
        node.test = ast.Constant(False)
    elif kind == "ret_none":
        node.value = None
    elif kind == "ret_junk":
        node.value = ast.List(elts=[ast.Dict(keys=[], values=[])], ctx=ast.Load())
    elif kind == "del":
        replace(node, ast.Pass())
    ast.fix_missing_locations(new)
    return new


def run_one(args):
    n, site, path, root, timeout = args
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", VEHPOLL_REC_FILE=str(path),
               VEHPOLL_SRC_ROOT=str(root), VEHPOLL_FAILFAST="1")
    try:
        proc = subprocess.run([PY, str(TEST)], capture_output=True, text=True, timeout=timeout, env=env, cwd=str(root))
        txt = proc.stdout + proc.stderr
        failed = [ln for ln in txt.splitlines() if ln.startswith("FAIL ")]
        if proc.returncode == 0 and "failed=0" in txt:
            return n, site, "SURVIVED", ""
        return n, site, "killed", (failed[0][:110] if failed else f"rc={proc.returncode} {txt[-100:]!r}")
    except subprocess.TimeoutExpired:
        return n, site, "killed", "TIMEOUT (hang)"


def main() -> None:
    root, sha, out = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
    jobs = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 3
    out.mkdir(parents=True, exist_ok=True)
    src = subprocess.run(["git", "-C", str(root), "show", f"{sha}:{REC}"], capture_output=True, text=True, check=True).stdout
    # the file the line numbers belong to must be the real file, so mutate from its text
    tree = ast.parse(src)
    lines = changed_lines(root, sha)
    all_sites = sites(tree, lines)
    orig = src.splitlines()
    work = []
    for n, site in enumerate(all_sites):
        path = out / f"m{n:03d}.py"
        path.write_text(ast.unparse(apply(tree, site)) + "\n", encoding="utf-8")
        work.append((n, site, path, root, 120))
    # sanity: the unparsed original passes
    (out / "orig_unparsed.py").write_text(ast.unparse(tree) + "\n", encoding="utf-8")
    ref = run_one((-1, (0, "orig", 0, 0, "unmutated, ast.unparse round trip"), out / "orig_unparsed.py", root, 120))
    print("round-trip control:", ref[2], ref[3], flush=True)
    results = []
    with cf.ThreadPoolExecutor(jobs) as ex:
        for res in ex.map(run_one, work):
            results.append(res)
    kill = sum(1 for r in results if r[2] == "killed")
    surv = [r for r in results if r[2] == "SURVIVED"]
    with open(out / "results.tsv", "w") as fh:
        for n, site, status, why in results:
            _, kind, _, ln, desc = site
            fh.write(f"m{n:03d}\t{status}\tL{ln}\t{kind}\t{desc}\t{orig[ln - 1].strip()[:90]}\t{why}\n")
    with open(out / "survivors.txt", "w") as fh:
        for n, site, status, why in surv:
            _, kind, _, ln, desc = site
            fh.write(f"m{n:03d} L{ln} [{kind}] {desc} :: {orig[ln - 1].strip()}\n")
    print(f"{sha}: {len(results)} mutants, {kill} killed, {len(surv)} survived -> {out}/results.tsv", flush=True)


if __name__ == "__main__":
    main()
