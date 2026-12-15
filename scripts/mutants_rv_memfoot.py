#!/usr/bin/env python3
"""Hand-rolled mutation pass on the rv-memfoot changed lines (Breaker). m13-m15 added after the a791169 merge (forwarding + registration). Each mutant = one exact-once textual change in the worktree file, then
scripts/test_rv_memory_foot.py in a subprocess (killed = rc != 0), file restored. Survivors are reported as survivors."""
import subprocess, sys, os
W = "/workspace/swarm/swarm-4/wt-rv-memfoot"
V, P, D = "python/viz/rv_far_view.py", "scripts/rv_far_preview.py", "python/viz/rv_far_depth.py"
M = [
 (V, "    if limit_foot:\n        # the limits", "    if not limit_foot:\n        # the limits"),
 (V, "limit_foot: bool = False) -> SplatRender:", "limit_foot: bool = True) -> SplatRender:"),
 (V, "limit_elevated_foot(limit_far_foot(foot_sel, p[sel], chase), p[sel], chase)", "limit_far_foot(foot_sel, p[sel], chase)"),
 (V, "limit_elevated_foot(limit_far_foot(foot_sel, p[sel], chase), p[sel], chase)", "limit_elevated_foot(foot_sel, p[sel], chase)"),
 (V, "limit_elevated_foot(limit_far_foot(foot_sel, p[sel], chase), p[sel], chase)", "limit_far_foot(limit_elevated_foot(foot_sel, p[sel], chase), p[sel], chase)"),
 (V, "limit_far_foot(foot_sel, p[sel], chase), p[sel], chase)", "limit_far_foot(foot_sel, p[sel], chase), p[sel] + 0.4, chase)"),
 (V, "    foot_sel = memory_render_footprint(foot, voxel_m)[sel]\n", "    foot_sel = np.asarray(foot, np.float64).reshape(-1)[sel]\n"),
 (V, "reshape(-1, 3)[sel], foot_sel, chase,", "reshape(-1, 3)[sel], memory_render_footprint(foot, voxel_m)[sel], chase,"),
 (V, "foot_sel = limit_elevated_foot(", "foot_sel = foot_sel + 0 * limit_elevated_foot("),
 (V, "limit_far_foot(foot_sel, p[sel], chase)", "limit_far_foot(foot_sel, p[sel], chase, beyond_m=1e9)"),
 (V, "limit_elevated_foot(limit_far_foot(foot_sel, p[sel], chase), p[sel], chase)", "limit_elevated_foot(limit_far_foot(foot_sel, p[sel], chase), p[sel], chase, max_radius_px=6)"),
 (P, "limit_foot=clip.far_at_cap)", "limit_foot=True)"),
 (P, "limit_foot=clip.far_at_cap)", "limit_foot=False)"),
 # merge a791169: the far path draws memory through render_memory_far, which must forward limit_foot to both render_memory calls
 (D, "renderer=renderer,\n                                    limit_foot=limit_foot)\n    if solid.all():", "renderer=renderer,\n                                    limit_foot=False)\n    if solid.all():"),
 (D, "renderer=renderer,\n                                    limit_foot=limit_foot)\n        show", "renderer=renderer,\n                                    limit_foot=False)\n        show"),
 (D, "_F.MEMORY_FOOT_LIMITS = (limit_far_foot, limit_elevated_foot)", "_F.MEMORY_FOOT_LIMITS = None"),
]
env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="/workspace/swarm/swarm-4/devdeps312")
killed = 0; surv = []
for k, (f, a, b) in enumerate(M):
    path = os.path.join(W, f); orig = open(path).read()
    assert orig.count(a) == 1, (k, a)
    open(path, "w").write(orig.replace(a, b))
    try:
        r = subprocess.run(["/workspace/skeptic/venv312/bin/python", "scripts/test_rv_memory_foot.py"], cwd=W, env=env, capture_output=True, text=True, timeout=900)
    finally:
        open(path, "w").write(orig)
    tail = (r.stderr.strip().splitlines() or [""])[-1][:110]
    if r.returncode != 0:
        killed += 1; print(f"KILLED   m{k:02d} {f.split('/')[-1]}: {a[:50]!r} -> {b[:60]!r} | {tail}", flush=True)
    else:
        surv.append(k); print(f"SURVIVED m{k:02d} {f.split('/')[-1]}: {a[:50]!r} -> {b[:60]!r}", flush=True)
print(f"mutants: killed {killed}/{len(M)}, survived {len(surv)} {surv}")
