# rv-render-speed preregistration (Historian, gvd/rv-render-speed)

Committed before any AC measurement. Every run is recorded in notes (/workspace/swarm/swarm-1/notes/rv-render-speed/runs.md),
including misses. A miss is written **UNMET AC** / **MISS**, never "borderline". No rerun-to-pass: a rerun is allowed only
when declared here as a quiet-box rerun, and then both runs are reported.

## Disclosure: what was looked at before this file
- One EXPLORATORY profile (not AC, 2 calls each on main_0160 and pillarL_0160, base algorithm with the stage timers,
  notes/explore_profile_base.log) to find the hotspot: main_0160 total 3.0-4.3 s = project 0.3-0.5, expand 0.5-0.9,
  clip 0.4-0.8, sort 0.7-1.0, write 0.75-1.06 s; 7.86M splat entries from 372k on-screen points.
- A byte-identity check of the new painter vs the old one on two real ticks (no timing read).
No timing of the new code was taken before this commit.

## What is measured
The #369 render stage: rv_far_view.render_splats on the exact inputs rv_bev_densify_eval (c0f7f8b) gives it for render_on
(the densified cloud, held-out camera pose), dumped once from real clip015 ticks by notes/dump_inputs.py (warm-up 3 ticks,
as the eval). The dump is input data, not a timing.

- **Ticks:** main held out @ 140, 160, 180, 200 (primary); pillarL held out @ 160, 180 (secondary).
- **Arms:** base = this branch's timers-only commit (origin/main algorithm + the gated stage timers); new = the fix commit.
  Both loaded from their rv_far_view.py files in the same process (scripts/bench_rv_render_stage.py).
- **Warm-up:** 1 untimed call per arm per tick.
- **Repetitions:** 7 per arm per tick.
- **Interleaving:** ABBA by repetition (even rep: base then new; odd rep: new then base).
- **Timers:** RENDER_STAGE_TIMERS = {} for both arms on every timed call; total = outer perf_counter around the call.
- **Statistic:** p50 and p95 (numpy.percentile, linear) of total and of each stage, per tick (7 samples) and pooled over
  the main ticks (28 samples) and the pillarL ticks (14 samples); paired ratio new/base per (tick, rep), median reported.
- **Box load:** os.getloadavg() before and after every repetition, nproc, start/end time; reported next to every number.
  The box is shared and loaded (1-min load 11-31 today); the run is not gated on load, the load is reported.
- **Locking:** each held-out group runs under flock /workspace/shared-cache/offline_suite.lock, xvfb-run,
  /workspace/skeptic/venv312/bin/python; one hold per tick (well under 20 min), the lock released between holds.

## Stages
base: alloc, project, expand, clip, sort, write. new: alloc, project, rank, splat, resolve, write.
raster = everything after project (base expand+clip+sort+write; new rank+splat+resolve+write).

## Acceptance criteria (numeric, fixed now)
| id | what | target |
|---|---|---|
| AC1 | main ticks, total render_splats p50 (pooled 28, new) | <= 0.75 s |
| AC2 | main ticks, total p95 (pooled 28, new) | <= 1.00 s |
| AC3 | main ticks, median paired ratio new/base total | <= 0.35 |
| AC4 | main ticks, raster p50 new / raster p50 base | <= 0.25 |
| AC5 | main ticks, project p50 new / base (code unchanged: no-regression guard) | <= 1.15 |
| AC6 | pillarL ticks, median paired ratio new/base total | <= 0.80 |
| AC7 | byte identity: every timed call, every field (rgb, depth_m, observed, label, height_m, point_count) new == base, and base == origin/main untouched file on every tick | 100 % |
| AC8 | full preview (rv_far_preview.render_tick, main's code, clip015 ticks 140-200 step 20): image, metrics (minus wall-time fields) and every layer mask, render_splats = origin/main vs new, interleaved | 100 % identical |

End-to-end render target: the main held-out render stage p50 <= 0.75 s (AC1), i.e. at most half of #369's 1.5 s
end-to-end per-tick bar. #369's end-to-end bar itself (gather + ingest + densify + render) is NOT JUDGED here: this branch
does not touch gather, ingest or densify.
alloc is report-only (< 10 ms).
