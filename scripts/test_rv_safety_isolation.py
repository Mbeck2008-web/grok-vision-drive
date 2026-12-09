"""Skeptic condition 1: no safety-path module (heartbeat / AEB / engage / actuate / supervisor) imports the RV compression
code (rvcomp / pixlean) or rv_far_view (whose depth the quantized codec mirrors).
Static AST import graph over the repo (python/ + scripts/, incl. lazy imports inside functions), transitive closure from the
safety roots. Usage: test_safety_isolation.py [REPO_ROOT]   (default: this file's repo, else wt-rvcomp-far)"""
import ast, os, sys
from pathlib import Path

here = Path(__file__).resolve().parent
def _repo_root(p):
    for q in [p] + list(p.parents):
        if (q / "python").is_dir() and (q / "scripts").is_dir():
            return q
    return p
cands = [Path(sys.argv[1])] if len(sys.argv) > 1 else [_repo_root(here)]
res = []
def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info, flush=True); res.append(bool(cond))

SAFETY_NAME_KEYS = ("heartbeat", "aeb", "engage", "actuat", "supervis", "deadman", "watchdog")
SAFETY_ROOTS_FIXED = ["python/control/actuate.py", "python/control/engage_io.py", "python/runtime/frame_gate.py",
                      "python/runtime/conf_gate.py", "python/runtime/shadow.py", "python/collect/tech_watchdog.py",
                      "python/control/launch_guard.py", "python/control/override.py", "scripts/bot_engage.py", "python/run_vision.py"]
FORBIDDEN_MODS = ("rvcomp", "pixlean", "rv_far_view")

def modname(root, p):
    rel = p.relative_to(root).with_suffix("")
    return ".".join(rel.parts)

for root in cands:
    if not (root / "python").is_dir():
        continue
    files = [p for sub in ("python", "scripts") for p in (root / sub).rglob("*.py")]
    mods = {modname(root, p): p for p in files}
    # scripts imported by bare name too
    for p in files:
        if p.parent.name == "scripts":
            mods.setdefault(p.stem, p)
    graph = {}
    for m, p in mods.items():
        try:
            tree = ast.parse(p.read_text(errors="ignore"))
        except SyntaxError:
            graph[m] = set(); continue
        deps = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names: deps.add(a.name)
            elif isinstance(n, ast.ImportFrom) and n.module:
                deps.add(n.module)
                for a in n.names: deps.add(n.module + "." + a.name)
        graph[m] = deps
    def resolve(d):
        out = set()
        if d in mods: out.add(d)
        return out
    roots = []
    for r in SAFETY_ROOTS_FIXED:
        if (root / r).exists(): roots.append(modname(root, root / r))
    for p in files:
        nm = p.name.lower()
        if any(k in nm for k in SAFETY_NAME_KEYS) and not nm.startswith("test_"):
            mn = modname(root, p)
            if mn not in roots: roots.append(mn)
    print(f"\n=== repo {root}")
    print("safety roots:", ", ".join(sorted(roots)))
    # closure
    seen = set(); stack = list(roots); hits = []
    while stack:
        m = stack.pop()
        if m in seen: continue
        seen.add(m)
        for d in graph.get(m, ()):
            if any(f in d for f in FORBIDDEN_MODS):
                hits.append((m, d))
            for r in resolve(d):
                if r not in seen: stack.append(r)
    closure_files = sorted({str(mods[m].relative_to(root)) for m in seen if m in mods})
    print(f"transitive import closure: {len(closure_files)} repo modules")
    print("   " + ", ".join(closure_files))
    check(f"[{root.name}] no safety-path module (transitively) imports rvcomp / pixlean / rv_far_view", not hits, f"hits={hits}")
    # direct textual grep too, over safety roots
    txt_hits = []
    for r in roots:
        t = mods[r].read_text(errors="ignore")
        for f in FORBIDDEN_MODS + ("quantized",):
            if f in t and f != "quantized":
                txt_hits.append((r, f))
    check(f"[{root.name}] textual grep of safety roots: no rvcomp/pixlean/rv_far_view", not txt_hits, f"{txt_hits}")
    # who in the whole repo imports rv_far_view / rvcomp
    importers = sorted({str(mods[m].relative_to(root)) for m, ds in graph.items() if m in mods and any(any(f in d for f in FORBIDDEN_MODS) for d in ds)})
    print("   repo-wide importers of rv_far_view/rvcomp/pixlean:", importers)

print(f"\nchecks {len(res)}, fails {sum(not r for r in res)}")
