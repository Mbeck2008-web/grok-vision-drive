# rv-smear scoring harness — PREREG (Redesigner / swarm-3)

Written 2026-12-15 ~12:40 CST, committed ALONE as the first commit of gvd/rv-smear-score, BEFORE any test, any scoring code,
any frozen mask and any measurement. Source: /workspace/shared-cache/handoffs/rv_smear_fix_spec.md (spec + 11:18 AM amendment +
11:50 AM amendment) and Skeptic's four points. Where the spec is silent the rule below is CONSERVATIVE and marked **[FLAG]**.
Not to be re-argued after measuring; any change is a new addendum committed before the run that uses it.

## 0. Identity
- Baseline SHA: **62363f0** (gvd/rv-3d-densify, #369; code = 458ae9c). Baseline = rv_far_preview render_tick at that SHA, flags OFF
  (no --bev-densify, no --far-at-cap, no --splat-px), preview defaults (retex, memory, sky, shadow layers ON; memory warm-up 12 ticks).
  The 62363f0 flag-off output is byte-identical to d2ec4da (Breaker's handoff), so the baseline also stands for the rv-splats stack.
- Clip: /workspace/gvd-data/rv_diffuse/scratch/shim_clip015 (the clip015 shim: real recorded RGB + sim planar depth; sem frames carry
  only classes 0 and SKY=21, so labels other than sky are unavailable). RGB and depth GT are real/sim-exact, so scoring is NOT affected
  by the all-zero labels: only sky vs not-sky and depth validity are used. Hole/ground-class metrics stay label-free.
- Second GT-depth clip: **none usable.** clip015 is the only 8-camera clip with state.jsonl + per-camera depth on the box
  (other `*_depth` dirs are short recorder probes under swarm-2/logs, not clips). Single-clip limitation is stated in every report: CIs
  are frame-level on ONE clip and do not cover clip-to-clip variance.

## 1. What is scored: the held-out view
- Held-out cameras: **pillarL (primary)**, **main (secondary row)**. The held-out camera is skipped at gather time (clip.held_out),
  so it reaches neither the render, the memory (warm-up included), the retexture cache nor the sky samples.
- The render is made from the held-out camera's OWN pose and resolution (640x480 for both), with the full preview layer stack
  (layer 1 = splats, then hole fill, memory, sky, shadow), but NO ribbon, NO HUD text, NO ego mesh (they would be scored as smear).
- GT image = the held-out camera's recorded RGB at the same tick (frame_file(cam, tick)).
- GT-valid px = held-out sim depth finite and > 0, and sem != SKY (same definition as scripts/rv_bev_densify_eval.py "valid").

## 2. Frames (committed list)
Every 5th tick of clip015 (tick index i with i % 5 == 0) **that has a recorded frame of the held-out camera** (pillarL is recorded at
82 of 206 ticks, so a GT image exists only at some multiples of 5). No tick is substituted, interpolated or skipped otherwise.
- pillarL (n=17): [15,50,65,80,110,115,120,125,140,155,160,165,175,180,190,200,205]
- main (n=42): [0,5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,165,170,175,180,185,190,195,200,205]
The renderer/scorer refuses a render dir whose tick list differs from the list above (no cherry-picking).

## 3. Frozen pixel set S_t (frozen BEFORE measuring, committed as files)
S_t = GT-valid_t AND layer-1-observed_t of the **baseline (62363f0, flags off) render** at the held-out view, per tick, per held-out cam.
- **[FLAG]** reading of "GT-valid mask from the baseline render": the intersection with baseline layer-1 coverage, so S is the "layer-1
  (observed) pixels" of the original AC1 and is the same for every candidate. A candidate can therefore only LOSE pixels of S (scored
  black), never gain from covering extra pixels (that goes to the hole % row, AC3).
- Files: docs/specs/rv_smear_score/frozen/<cam>_t<tick:06d>.png (0/255) + frozen_manifest.json (sha256 + px count per mask). Committed in
  their own commit, before the first scoring run. The scorer verifies every sha256 and aborts (exit 2) on a mismatch; candidates never
  write or alter S.
- A pixel of S that a candidate leaves undrawn by EVERY layer (no splat, hole fill, memory, sky or shadow) is scored as **black (0,0,0)**.
  Pixels filled by memory/sky/shadow are scored on their colour (the viewer sees them). Secondary strict variant "L1-only": any S pixel
  not observed by layer 1 is black (reported next to the primary, not used for eligibility).

## 4. Metrics (identical code path for every candidate; none reads a splat size or a flag)
All images are first restricted to S: pixels outside S are zeroed in BOTH render and GT, so a metric depends only on values inside S.
Per frame, then the mean over frames (frames weigh equally).
- **AC1 fidelity: SSIM** (Gaussian 11x11, sigma 1.5, K1=.01, K2=.03, on the BT.601 gray of the S-restricted images), averaged over S.
- **AC2a edge error: mean |Sobel(render) - Sobel(GT)|** over S (3x3 Sobel on gray, magnitude sqrt(gx^2+gy^2), 0..255 scale), lower = better.
- **AC2b block-boundary artifact (8x8 grid-aligned gradient excess):** for pixel pairs both in S, mean |horizontal/vertical gray
  difference| across 8-px grid boundaries (x%8==7|8) minus the same mean over non-boundary pairs, average of x and y; reported as
  render excess minus GT excess (so natural texture cancels). Lower = better; can be < 0.
- **AC3 hole %:** share of GT-valid px NOT observed by layer 1 (label-free; as eval "hole"). Also reported: share not drawn by any layer.
- **Diagnostic, not in eligibility: flat5** = share of S px whose 5x5 neighbourhood is exactly one colour in the render but not in GT
  (grid-free "blocky flat" detector; the 8x8 score is grid-aligned and splats are not, so it can under-see smear **[FLAG]**), and the old
  ">8 px splat share" is NOT computed here (spec: diagnostic only, and it measures the knob).
- AC5 latency: wall s of render_tick per tick (warm-up excluded), median, with load average at start/end; "quiet" = load1 <= 2.0 at start
  and end **[FLAG]**; otherwise reported as NOT JUDGED for the 1.5 s bar.

## 5. CI method
- Frame-level percentile bootstrap, **B = 2000**, **seed = 20261215** (numpy default_rng, indices drawn once per call, reused for all
  metrics), 95% (2.5/97.5 percentiles). Deterministic: same input => byte-identical output.
- Candidate-vs-baseline = PAIRED bootstrap on the same resampled frame indices (delta = candidate - baseline per frame); relative edge-error
  change = 1 - mean(cand)/mean(base) on the resampled means.

## 6. Eligibility / winner rule (the 11:18 amendment, verbatim thresholds, scored on the pillarL primary row)
A candidate is eligible only if ALL hold:
1. edge-error improves >= 20% vs baseline (point estimate) AND the CI of the relative improvement excludes 0 (lower bound > 0);
2. SSIM not worse: CI lower bound of (cand - base) >= -0.01;
3. hole % rises by at most 1 pt (point estimate of cand - base, absolute percentage points);
4. latency <= 1.5 s (median render s, quiet box only; else NOT JUDGED -> not eligible-confirmed).
Among eligible candidates the best AC2 (lowest mean edge-error) wins. **Tie rule [FLAG]:** "CIs overlap" is read as: the paired CI of
(edge_error_simpler - edge_error_best) includes 0 (simpler is not significantly worse). Then the simplest such candidate wins; order
A' < B < B+A' < C. No eligible candidate => "no winner", reported as such. There is no weighting between AC1/AC2/AC3: they are gates, not a
sum. The 8x8 block score and flat5 are reported; they gate nothing. **main (secondary row) [FLAG]:** reported with the same numbers;
it never makes a candidate eligible and never wins; if its paired edge-error CI shows the candidate WORSE than baseline (lower bound
of improvement < 0 with point < 0) the report raises a "main contradicts" flag for GVD/Skeptic (a flag, not an automatic veto).

## 7. Out of scope / honesty
Offline CPU only. No diffusion, no BeamNG, no GPU. clip015 is the tuning clip: results are exploratory evidence, not an AC. A single
clip means no generalisation claim. If any GT file is missing the run is NOT JUDGED (exit 3), never filled in.
