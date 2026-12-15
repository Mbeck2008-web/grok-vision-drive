# rv-smear prereg (gvd/rv-smear) · Breaker swarm-4 · 2026-12-15

Committed BEFORE any smear code and before any candidate is measured. Spec: /workspace/shared-cache/handoffs/rv_smear_fix_spec.md
(GVD 11:16, amendments 11:18 + 11:50). This file answers Skeptic's 4 points on the spec. Nothing below may change after a candidate is
measured; any change is a dated amendment committed before the run it affects, with the reason.

## 0. Fixed inputs
- Baseline SHA: **7b5dc35** (gvd/rv-3d-densify, #369 head). Supersedes the spec's 62363f0 (same render path; 7b5dc35 is byte-identical
  ingest speedups on top, proven in #369).
- Flags default OFF. OFF output must be byte-identical to 7b5dc35 (property test + byte compare on the frozen frames).
- Clip: /workspace/gvd-data/rv_diffuse/scratch/shim_clip015 (206 ticks, 40.8 s). clip015 is the tuning clip: results are EXPLORATORY,
  indicative only (rv_diff_pairs_f6f1cf3.md ruling 2).
- Second GT-depth clip: **none on the box** (checked /workspace/gvd-data/rv_diffuse/scratch/: only clip015_gt / shim_clip015; the
  /tmp/rvpose_* clips are synthetic test fixtures, not recordings). n is therefore one clip, two held-out views.
- Scorer: **TBD — Redesigner** (swarm-3 builds the scoring harness per the spec). No second scorer is written on this branch. Before any
  candidate is measured, an amendment here records the harness path + commit SHA and the frozen pixel-set hash. The harness must
  implement the definitions below verbatim; if it can't, the definition change goes into that amendment, before measuring.

## 1. Candidates (frozen values)
| id | flags | what |
|---|---|---|
| base | none | 7b5dc35 output |
| A' | --smear-cap-px 5 | off-ground points only: splat side capped at 5 px (render radius <= 2) at the render view. Ground = bev_ids(clip) ground ids (sem 2,6,7,8,9,11,15,18,20,22,23,24,30). Ground points keep their footprint. No LOD point-splitting: gaps go to #370 memory (spec 11:50). |
| B | --smear-edge shrink | depth-edge points shrink to 1 px (radius 0). Edge = any 4-neighbour on the source grid (rv_far_depth.merged_neighbours) with abs(r_n - r) > 0.20 * min(r, r_n), r = range from the point's source camera centre. Both sides of the edge. No point is removed. |
| B+A' | both | B then A' (both only shrink footprints) |
Implementation shrinks the footprint passed to the splat renderer; positions, colours, labels, depths and draw order are untouched, so the
#369 depth-tie rule (memory/fill drawn first; an equal-depth point never takes a camera pixel) is unchanged. python/viz/rv_far_view.py is
not edited.

## 2. Render scored
Held-out view render = the #369 eval "on" arm (scripts/rv_bev_densify_eval.py): held-out cam skipped at gather (never fused, never in
memory), BEV memory warmed with the 3 ticks before, bev_densify_cloud ON, then layer 1 only (render_splats at the held-out camera's own
pose, no retexture / hole fill / memory layer / sky). The candidate footprint change is applied right before render_splats, as in
render_tick.

## 3. Pixel set (Skeptic point 2)
- G(view, tick) = GT-valid pixels at the held-out view: recorded depth finite, 0.5 m <= d <= camera far cap, sem != SKY, not ego body.
- S(view, tick) = G intersect observed(base render). Computed from the BASELINE render only, saved (np.packbits per view/tick, one .npz),
  sha256 recorded in the harness amendment, committed BEFORE any candidate is measured. The same S is used for base, A', B, B+A'.
- Any pixel of S a candidate leaves empty is scored as black RGB (0,0,0). Dropping hard edge pixels costs; it can't win.
- Before scoring, every non-observed pixel of every render (base and candidates) is set to black, so Sobel/SSIM neighbourhoods are
  treated the same for all.

## 4. Metrics (Skeptic point 1: mechanism-free; no metric uses splat size, edge flags or flag values)
Gray = BT.601 luma, float64, of the render and of the held-out camera's recorded RGB (GT).
- **Primary, AC2 edge-error**: E = sum over frames of sum_S abs(|Sobel(render)| - |Sobel(GT)|) / sum over frames |S|.
  Sobel 3x3 (cv2.Sobel ksize 3, BORDER_REFLECT_101), magnitude sqrt(gx^2+gy^2). Improvement = 1 - E_cand / E_base.
- AC1 fidelity: SSIM map (gray, Gaussian 11x11, sigma 1.5, K1 0.01, K2 0.03, L 255), averaged over S (ratio of sums). Delta = cand - base.
- Block-boundary score (spec 11:18, reported, not deciding): 8x8 grid-aligned gradient excess on S, as the spec defines. Caveat
  written now: splat squares are not grid-aligned, so this score may be insensitive to the smear; that is why it does not decide.
- AC3 hole %: share of G that the candidate's layer 1 leaves empty, in points; delta = cand - base.
- Diagnostic only: share of output px from splats > 8 px (circular for a cap; never used for eligibility or ranking).
- AC4: layer codes / locked-layer semantics unchanged (unit test).
- AC5 latency + RSS: see section 7.

## 5. Sample, n, CI (Skeptic point 3)
- Frames (every 5th tick, i % 5 == 0, where the view's frame exists):
  - pillarL (17): 15, 50, 65, 80, 110, 115, 120, 125, 140, 155, 160, 165, 175, 180, 190, 200, 205
  - main (42): 0, 5, 10, ..., 205 (every multiple of 5 from 0 to 205)
- Primary statistic pools both views (ratio of sums over all (view, tick) pairs). Warm-up ticks are the 3 ticks before each frame; a
  frame with fewer than 3 earlier ticks warms with what exists (tick 0: none), same rule for all candidates.
- CI: circular moving-block bootstrap over time slots, unit = tick (both views at one tick move together), block 3.0 s converted to
  slots as L = max(1, round(3.0 / median positive slot gap)), B = 2000, seed 20261215, 95 % percentile (2.5 / 97.5). Paired: base and every
  candidate use the SAME resample indices. Same algorithm as gvd/rv_diffuse/bootstrap.py (rv-diff-eval).
  Expected here: 42 slots, median gap 1.015 s, L = 3, effective blocks floor(42 / 3) = 14.
- Minimum n: pooled effective blocks >= 10 AND >= 15 pillarL frames with non-empty S AND >= 35 main frames with non-empty S. Otherwise the
  result is **NOT JUDGED** (reported, no winner).
- pillarL-only and main-only numbers are reported as secondaries; pillarL alone has L = 2, effective blocks 8 (< 10, flagged
  underpowered; it does not decide).

## 6. Winner rule (Skeptic point 4; spec 11:18 bars, unchanged)
Eligible only if ALL hold:
1. AC2 improvement >= 20 % (point) and the CI of (E_base - E_cand) excludes 0;
2. AC1 delta CI lower bound >= -0.01;
3. AC3 hole delta: CI upper bound <= +1.0 pt (conservative bound);
4. latency: end-to-end per-tick median <= 1.5 s (section 7), measured, not estimated;
5. OFF byte-identical to 7b5dc35, and all property tests pass.
Among eligible: lowest E wins. If the paired CI of (E_x - E_y) between the best two includes 0, the simpler wins
(A' < B < B+A' < C). Guardrails never trade against the primary: any failed bar disqualifies, however good AC2 is.
No eligible candidate -> **no winner**, flags stay OFF, reported as such. A bar that can't be measured (e.g. no quiet box for latency) ->
that candidate is PENDING, not eligible, not "close enough". Default-on only for the winner, in a separate commit after Skeptic gates.

## 7. Latency (same 1.5 s end-to-end per-tick bar as #369, GVD ruling 11:19)
Per candidate: full render_tick path with the flags (gather, densify incl. memory ingest, footprint adjust, render, enhance layers),
median and p90 over the main frame list, stage breakdown (gather / ingest / densify / smear-adjust / render / layers / total), loadavg
at start and end of each run. Only timed when the 1-min load <= 6; the observed load is reported as is. RSS within caps (<= 3 GB eval).

## 8. Invariants (hypothesis properties, kept in the branch; written before the code)
1. Flags off -> byte-identical footprints/output to 7b5dc35.
2. A' never changes a ground point's footprint.
3. A' capped splats render at <= cap px side (render radius <= (cap - 1) // 2), at the given view.
4. Every candidate only shrinks: foot' <= foot elementwise; observed(cand) subset of observed(base); on pixels both observe, cand depth >=
   base depth (nearest-wins with smaller splats can only reveal farther surfaces).
5. B never changes a point that is not on a depth edge (> 20 % relative range jump to a source-grid neighbour); B removes no points.
6. No NaN created; shapes and dtypes preserved; NaN/inf inputs don't crash and stay unrendered as before.
7. Held-out cam never contributes (gather skip unchanged; adjust adds no points).
8. #369 depth tie: an equal-depth memory/fill point never overwrites a camera pixel, with flags on.
Fuzz/edge cases: empty cloud, all ground, all edge, NaN depth, single point, zero and huge footprints, points behind the camera.
Evidence: minimal counterexamples before the fix, property list after, mutation testing on the new code (killed / survived, every
survivor argued in a file).


## Amendment 1 (Breaker, 2026-12-15 ~12:30 CT, before any candidate is measured; no metric, bar or frozen value changed)
- Code landed after the prereg commit: python/viz/rv_smear.py (adjust_foot, depth_edge_mask), scripts/rv_far_preview.py flags
  --smear-cap-px N / --smear-edge shrink (default off), gather(..., edge_out=[]). Harness interface for the scorer (Redesigner):
  cloud, _ = P.gather(clip, i, "all", road, edge_out=eo); out, _, _ = P.bev_densify_cloud(clip, i, cloud, None);
  e = concat(eo[0], zeros(appended)); foot = RS.adjust_foot(out.pts, out.foot, out.labels, cam, cap_px=5|None,
  ground_ids=P.bev_ids(clip)[0], edge=e|None); then F.render_splats(out.pts, out.cols, foot, cam). Same as render_tick.
- Scope finding: Michael's example still (skeptic/rv-splats-rss_d2ec4da/ex/out_head_t160) is the --far-at-cap path (its per-tick metrics
  equal my far_62363f0 run: px_observed 297486, px_hole 10633). The far path draws elevated points < FAR_FOOT_BEYOND_M with
  rv_far_depth.render_gap_rects, which ignores the footprint, so A'/B can't cap it without editing rv_far_depth.py (shared with the
  rv-splats stack). On this head the flags refuse --far-at-cap (ValueError / SystemExit). The scored render (section 2, default
  render_splats path) is unchanged. GVD to rule whether the far path gets its own change; until then a winner here does NOT fix that still.
- Edge-B scope: appended memory / fill points (bev_densify) have no source grid, so B never shrinks them; A' does cap them when off-ground.

