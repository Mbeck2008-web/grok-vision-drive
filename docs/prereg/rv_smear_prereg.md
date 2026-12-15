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



## Amendment 2 (amend2, before measurement; Breaker swarm-4, 2026-12-15 ~13:25 CT)
No candidate has been measured. Where this amendment and sections 0-8 or amendment 1 disagree, THIS amendment wins.
Sources: spec 11:18 + 11:50 amendments; GVD room rulings 12:31 (relayed by the parent); Skeptic static findings on 222bf87 (F2, F3, F4, F5, F6).
Note: /workspace/shared-cache/handoffs/rv_smear_fix_spec.md on the box ends at the 11:50 amendment (mtime 11:48:36 CT); no later text is in that
file, so the 12:31 rulings are taken from the relay.

### A2.1 Baseline (F4)
- Scored baseline SHA = **62363f0** (spec 11:18). The branch base stays 7b5dc35 (spec: "62363f0 or newer").
- Fact: 62363f0..7b5dc35 includes the #369 L5 depth-tie draw-order fix (30334c5), which can change rendered pixels where appended memory/fill
  points tie a camera point in depth. On the scored layer1 path, Redesigner's renders (read-only,
  /workspace/swarm/swarm-3/smearscore-evidence/base_{62363f0,7b5dc35}_layer1/) are identical so far: pillarL 17/17 frames rgb_px_diff 0 and
  obs_px_diff 0; main 31/42 frames done at 13:23 CT, all 0. The remaining 11 main frames are checked before scoring and reported in the handoff.
- 7b5dc35 flags-off is NOT a scored row (the spec does not define one). Dropped.

### A2.2 Pixel sets (F2; GVD 12:31)
- **PRIMARY, gated: S = G = GT-valid only** at the held-out view: recorded depth finite, 0.5 m <= d <= camera far cap, sem != SKY, not ego body.
  Any pixel of S the render leaves empty is scored as black.
- **Secondary, reported, NOT gated: G intersect baseline-observed**, baseline = 62363f0 render of the same path.
- Frozen files: the harness's G masks, gvd/rv-smear-score @ f5b852b, docs/specs/rv_smear_score/frozen/G_<cam>_t<tick>.png (59 files,
  pillarL 17 + main 42), listed with per-file sha256 in frozen_manifest.json (sha256 of the manifest
  7c7b73c75e590cfa27795fa460e35a934ce0e73df87bad45baa71174a5f7bacc). sha256 over the sorted "sha256sum G_*.png" listing:
  **2cfcbd703805c952ac9ac06523b99716467de51bb63ce7945a18ab19c3c7cb75**. G comes from GT depth/sem only, so it does not depend on any render.
  The harness checks this manifest and exits 2 on tamper. The files are not copied into this branch (disk ~100% full).
- Secondary BO masks: the harness froze BO_layer1 from the 7b5dc35 render. If 62363f0 and 7b5dc35 observed masks are identical on every frame
  (pillarL already 17/17), BO_layer1 is also the 62363f0 set; otherwise the secondary row is reported as "BO from 7b5dc35" and labelled so.

### A2.3 Metric (F3)
Spec 11:18 verbatim: "AC2 (smear, mechanism-free): edge-error = mean |Sobel(render) - Sobel(GT)| on the frozen set, plus a block-boundary
artifact score (8x8 grid-aligned gradient excess). Both are scored identically for A, B and C."
Winner rule verbatim: "a candidate is eligible only if AC2 edge-error improves >=20% vs baseline (CI excludes 0), ..." and "Among eligible
candidates, the best AC2 wins."
- Narrowest literal reading adopted: the spec gives no weights and no block-score formula, and its eligibility and ranking sentences name
  edge-error. So **AC2 for eligibility and ranking = Sobel edge-error** (definition in section 4), and the **block-boundary score is reported for
  every candidate, not deciding**. Block score formula (frozen here): gray BT.601 float64; boundary pairs = horizontally/vertically adjacent pixel
  pairs crossing a column/row that is a multiple of 8, both in S; interior pairs = adjacent pairs not crossing such a line, both in S;
  block8 = mean |dI| over boundary pairs - mean |dI| over interior pairs, render minus GT. Lower = less block artifact.
- AMBIGUITY (flagged): if GVD meant a weighted sum, the weights are not written anywhere; none is invented here.
- AC1 SSIM, AC3 hole: as in section 4, on the primary S. Hole = share of G left empty by layer 1.

### A2.4 Frames, CI, minimum n
Unchanged from section 5: every 5th tick, pillarL 17 + main 42; paired circular moving-block bootstrap, 3.0 s blocks, B=2000, seed 20261215;
NOT JUDGED unless pooled effective blocks >= 10 and >= 15 pillarL and >= 35 main frames with non-empty S.

### A2.5 Winner and tie rule (F6)
Spec 11:18 verbatim: "Winner rule: a candidate is eligible only if AC2 edge-error improves >=20% vs baseline (CI excludes 0), AC1 is not worse
(CI lower bound >= -0.01), hole % rises by at most 1 pt, and latency is <=1.5 s. Among eligible candidates, the best AC2 wins. If CIs overlap,
the simpler one wins (A < B < C). No eligible candidate means no winner, and we report that."
Spec 11:50 verbatim: "Simplicity order is A' < B < B+A' < C."
- Operational reading of the tie (F6 chain case): among eligible candidates, take the one with the lowest E; the winner is the simplest eligible
  candidate whose paired CI of (E_cand - E_best) includes 0. Decided on the primary row only.

### A2.6 Paths (GVD 12:31)
Both paths are scored, each against its own 62363f0 baseline:
- **layer1** (scored render): held-out cam skipped at gather, bev_densify on, BEV memory warmed with the 3 earlier ticks, layer 1 only.
- **far** (Michael's t160 still): --far-at-cap, full layer stack, 12-tick warm-up, bev_densify off (harness preset).
Far-at-cap scoring waits for Redesigner's far baseline: **PENDING**.

### A2.7 Harness (F5)
Scorer = Redesigner's branch **gvd/rv-smear-score @ f5b852b** (read-only; handoff /workspace/shared-cache/handoffs/rv_smear_score_a6802eb.md).
Scripts: scripts/rv_smear_render.py (render), scripts/rv_smear_score.py (score / compare), scripts/rv_smear_report.py. No scorer is written on
this branch. The NOT JUDGED rule is enforced by that harness (exit 3).

## Amendment 3 (amend3, before any candidate is scored; Breaker swarm-4, 2026-12-15 ~14:30 CT)
No candidate score has been computed. Candidate layer1 renders (A', B) were already produced by the harness renderer from the e6e1664 code,
but none has been scored or compared. Where this amendment and anything above disagree, THIS amendment wins.
Source: GVD update 14:22 CT (relayed by the parent); Redesigner's final harness handoff /workspace/shared-cache/handoffs/rv_smear_score_32ecca9.md.

### A3.1 Harness repointed
- Scorer = **gvd/rv-smear-score @ 32ecca9** (FINAL; read-only). Replaces f5b852b in A2.2 and A2.7.
- f5b852b..32ecca9 = dda385f (frozen BO_far masks) + 32ecca9 (baseline score JSONs). Scorer and renderer code are unchanged
  ("git diff --stat f5b852b 32ecca9": only docs/specs/rv_smear_score/frozen/BO_far_* and results/*).
- G masks unchanged: 0 G_*.png files differ. From the repo root, "sha256sum docs/specs/rv_smear_score/frozen/G_*.png | sha256sum" =
  **2cfcbd703805c952ac9ac06523b99716467de51bb63ce7945a18ab19c3c7cb75** (same value as A2.2; this is the exact command, run from the repo root).
- frozen_manifest.json at 32ecca9 (BO_far entries added): sha256 **bba6dce0576bcc9a81851696fde097ee44fc6d5f452e0216c58296906c637dc6**.

### A3.2 Far path judged on the drawn image (GVD ruling 14:22)
- The far path (--far-at-cap, full layer stack, 12-tick warm-up, bev_densify off) is judged on the **drawn image**: S = G (GT-valid), and a
  pixel of S the render leaves empty (drawn mask 0) scores black. In the harness this is the *_all definition (edge_all, ssim_all) and
  hole = hole_any (share of G not drawn). The far layer-1 "gt_valid" row is reported, not deciding.
- Same bars and winner rule as A2.5 (edge >= 20% better with CI excluding 0, SSIM CI lower >= -0.01, hole CI upper <= +1 pt, latency rule).
- The 32ecca9 harness reports edge_all / ssim_all / hole_any only as per-frame diagnostic means (no pooled paired-bootstrap CI). Breaker does
  not write a scorer. Until the harness gives a CI for the drawn-image row, far results are reported as indicative and the far verdict is
  **PENDING** (no far winner is declared).
- Canonical far frame for Michael's still: Redesigner's held-out **main t160** far render (harness renderer, 640x480). Michael's-still counts
  and flags-off byte-identity checks use that frame; the older out_head_t160 counts (px_observed 297486, px_hole 10633, a different view)
  are superseded.

### A3.3 Unchanged
Layer1 path, baseline 62363f0, primary S, secondary row (not gated), metric, frames, CI, NOT JUDGED rule, winner/tie rule, latency rule.

## Amendment 4 (amend4, docs-only, before any far verdict; Breaker swarm-4, 2026-12-15 ~14:50 CT)
No far verdict exists. Where this amendment and anything above disagree, THIS amendment wins.
Sources: Redesigner's harness handoff /workspace/shared-cache/handoffs/rv_smear_score_3e2d88f.md; GVD ruling 14:42 CT (relayed by the parent).

### A4.1 Harness repointed (far)
- Scorer = **gvd/rv-smear-score @ 3e2d88f** (read-only). Replaces 32ecca9 in A3.1.
- 32ecca9..3e2d88f = 72f42c9 (harness prereg amend2) -> b59e54d, 71bf354 (tests) -> 3e2d88f (implementation + far baselines).
  Changed code: python/viz/rv_smear_score.py, scripts/rv_smear_score.py, scripts/rv_smear_report.py, tests.
  scripts/rv_smear_render.py and docs/specs/rv_smear_score/frozen/ are unchanged. G hash unchanged (2cfcbd70…); manifest bba6dce0… unchanged.

### A4.2 Far gated row
- **Far gated row = `gt_valid_drawn`**: drawn image, S = G (GT-valid), pixels no layer drew scored black; hole = share of G no
  layer drew. This is GVD's 14:22 drawn-image ruling (A3.2). Same pooled ratio-of-sums, paired circular 3.0 s block bootstrap,
  B=2000, seed 20261215, same NOT JUDGED rules, same bars and winner/tie rule (A2.5).
- Scopes: pooled decides; **main is judged** (14 blocks); **pillarL alone is NOT JUDGED** (8 effective blocks < 10) and is secondary.
- Old far row gt_valid (layer-1 image) is report-only on far; G∩BO stays reported, NOT gated.
- Far scoring is done by Redesigner at 3e2d88f (handoffs/rv_smear_far_af7ce16.md), per GVD 14:42. A3.2's "far verdict PENDING" is
  superseded only in that the harness now provides the drawn-image CI.

### A4.3 Layer1 results stand
- The layer1 results scored at 32ecca9 stand: no eligible candidate, no winner (A' and B+A' dead on layer1; no retune).
- Why: on the layer1 path, rows_for("layer1") returns the old rows and gated_row("layer1") returns gt_valid; the new drawn-row code is
  reached only for path == "far".
- Checked empirically (layer1_recheck_3e2d88f.log): base 62363f0, A', B, B+A' layer1 score JSONs re-scored at 3e2d88f are identical to
  the 32ecca9 ones (no top-level key differs). compare is identical in every row and candidate assessment; only the decision "note"
  text changed ("gt_valid_x_baseline_observed is reported" -> "the other rows are reported"). Winner null, all three ineligible.

## Erratum (Breaker swarm-4, after Skeptic review of a57344f, F3/F4). Earlier text is left as written; this note corrects it.
Commit times from: git log --format='%H %ad' --date=iso-local
- 8499684 2026-12-15 13:22:50 -0600 · 0ce71b7 14:12:40 · e6e1664 14:14:28 · af7ce16 14:23:54 · a57344f 14:44:14.
- F3: the amend3 header says "~14:30 CT"; amend3 was committed in af7ce16 at 14:23:54 CT. The amend4 header says "~14:50 CT"; amend4 was
  committed in a57344f at 14:44:14 CT. Both headers name a time later than their own commit.
- F4: amend3 says the A'/B layer1 candidate renders "were already produced by the harness renderer from the e6e1664 code". The render_meta
  heads recorded by the harness differ per candidate and camera: A' pillarL 8499684 (far edits uncommitted), A' main e6e1664, B pillarL
  e6e1664, B main af7ce16, B+A' pillarL and main af7ce16. Layer1 never reaches the far code, and A' pillarL t110 re-rendered at af7ce16 is
  byte-identical, so no score changes. The sentence was still inaccurate.
- Push times cannot be checked independently from this box; commit times are the reference.
