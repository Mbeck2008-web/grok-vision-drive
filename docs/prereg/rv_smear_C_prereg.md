# rv-smear candidate C — prereg (Breaker, swarm-4), 2026-12-15 ~14:55 CT
Prereg only. No C code is written until Redesigner's far verdict (handoffs/rv_smear_far_af7ce16.md, harness 3e2d88f) exists.
This file is not committed to the repo.

## 1. Mechanism and variants
Diagnosis carried over from A'/B: the blocky smear comes from **wide, axis-aligned square splat footprints on surfaces seen at a
grazing angle**, plus **edge winners**. A square of side 2r+1 (r = floor(size/2 + 0.25), size = fy·foot/zc) is drawn at one constant
depth, far-first. On grazing ground or a wall it spills past the surface's projected extent. At depth edges the spill of one surface
lands on the other, and whichever splat is written last wins there. A' shrank these squares uniformly off-ground and B shrank only
edge points. On layer1 A' made edge 13% worse and opened +6.8 pt of holes; B changed edge by −0.7%. Shrinking the whole footprint
therefore trades smear for holes. C changes the **shape** or the **depth test**, not the overall size.

- **PRIMARY C1: surface-normal-oriented elliptical splats.** Each source point is drawn as the projection of a surface-tangent
  disk of the same footprint radius, not as a square.
  - **Normals from the source depth grid.** For each valid source pixel (i, j) in its own camera frame, unproject it and its 4-neighbours
    to 3-D points X(i, j) = d·K⁻¹[j, i, 1]. Take central differences t_u = X(i, j+1) − X(i, j−1) and t_v = X(i+1, j) − X(i−1, j). At a
    border, or when a neighbour is invalid or across a depth edge (the B edge test: |Δr| > 0.2·min(r, r_n)), use the one-sided difference
    on the same-surface side. n = t_u × t_v, flipped so n points toward the source camera. If ‖n‖ ≈ 0 or no same-surface neighbour
    exists, fall back to the baseline square. Motion compensation uses the same stale transform tf as the B edge mask.
  - **Ellipse.** The tangent disk spans [t1, t2] ⊥ n with radius foot/2. Its image is the affine projection through the chase
    Jacobian at the point: E = J·[t1 t2]·[t1 t2]ᵀ·Jᵀ (2×2). A pixel is inside when its offset q satisfies qᵀE⁻¹q ≤ 1.
    The major axis is kept at the baseline half-size, so coverage **along** the surface is unchanged and holes should not open.
    The minor axis is foreshortened by |cos θ| (θ = angle between the view ray and n). The ellipse is clipped to the baseline
    square, so C1 only removes pixels and never adds any. Appended memory/fill points have no source grid, so they keep the
    baseline square, as with B (F7 scope, disclosed).
- **ALTERNATIVE C2: depth-tested soft z-buffer.** Keep the square footprint, but give every splat pixel its own depth from the
  local plane through the point (normal from C1). A splat pixel is written only if it passes a z-test against the pixel already there,
  within a tolerance τ = max(0.05 m, 0.02·z). Outside τ, splat edges get a soft weight by depth difference over a band τ..2τ.
  Rationale: this targets the edge winner directly, because a grazing splat's spill carries the depth of its own plane and loses to
  the true surface. Risk: rejection can leave pixels undrawn (holes), and soft blending changes colours.
- **Why C1 is primary:** it keeps along-surface coverage, which is exactly what A' lost, and it attacks the grazing geometry that causes the
  spill. It is also deterministic and has no tolerance to tune. C2 adds a tuned τ and can reject pixels into holes.

## 2. Rules (same as amend2–4)
- Baseline **62363f0**.
- **Primary set S = G** (GT-valid), with empty pixels scored black.
- The secondary G ∩ baseline-observed row is reported, not gated.
- Harness **gvd/rv-smear-score @ 3e2d88f** (read-only; no scorer is written here).
- **Paths:**
  - layer1: gated row gt_valid.
  - far (--far-at-cap): gated row **gt_valid_drawn** (drawn image). Pooled decides; main judged; pillarL alone NOT JUDGED (8 blocks).
- **Frames:** every 5th tick, pillarL 17 + main 42.
- **CI:** paired circular moving-block bootstrap, 3.0 s blocks, B=2000, seed 20261215.
- **NOT JUDGED** if pooled effective blocks < 10, pillarL frames < 15, or main frames < 35.
- **Eligibility:**
  - edge-error improves ≥ 20% vs baseline, with the CI of (E_base − E_C) > 0;
  - SSIM delta CI lower ≥ −0.01;
  - **hard no-new-holes bound: hole delta CI upper ≤ +0.0 pt.** This replaces the +1 pt allowance for C, because A' showed holes
    dominate the gated row;
  - latency median ≤ 1.5 s E2E per tick, timed only when 1-min load ≤ 6 at start and end, otherwise PENDING (PENDING = not eligible).
- **Winner/tie (A2.5):** among eligible candidates, take the lowest E. The winner is the simplest eligible candidate whose paired CI of
  (E_cand − E_best) includes 0. Simplicity order A' < B < B+A' < C. No eligible candidate means no winner. C is judged against
  62363f0 and against A'/B/B+A' under the same rule.
- Results are indicative only: one tuning clip (F9).

## 3. Flags and invariants
- New flag, e.g. `--smear-ellipse` (C1), and `--smear-softz` only if C2 is built. **Default off, and flags off must be
  byte-identical to af7ce16/62363f0** on layer1 and far, including the canonical held-out main t160 frame (rgb/obs/drawn hashes).
- Flags-on invariants (hypothesis properties, kept in the branch):
  - C1 coverage ⊆ baseline coverage; the major axis ≥ baseline half-size − 1 px; no NaN/inf normals;
  - fronto-parallel planes give a near-circular ellipse;
  - positions, colours and draw order are unchanged; #369 depth tie unchanged; deterministic.
- Tests first. Mutation testing on the new code. Latency checked under load ≤ 6.

## 4. Files C would touch (when authorized)
- python/viz/rv_smear.py: normals + ellipse/plane helpers.
- python/viz/rv_far_view.py: render_splats rasterization (layer1 path).
- python/viz/rv_far_depth.py: render_far / render_gap_rects (far path).
- scripts/rv_far_preview.py: flag parsing and wiring.
- scripts/test_rv_smear.py: properties and tests.
- docs/prereg/: a C amendment if GVD asks.

## 5. Evaluation clip (GVD ratification condition, 2026-12-15 ~14:48 CT)
- GVD ratified C on one condition: **clip015 is tuning-only for C**, because C's +0.0 pt hole bound was set after seeing the A'/B results on
  clip015. Any clip015 number for C is tuning/indicative and cannot decide.
- **C is judged on clip000** (/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa, 269 ticks), with the same harness 3e2d88f, the
  same rules (section 2, including the +0.0 pt hole bound), the same paired 3.0 s block bootstrap (B=2000, seed 20261215), and every 5th tick,
  on both paths (layer1 gt_valid; far gt_valid_drawn).
- **Held-out frame lists for clip000: none exist yet.** The harness hardcodes the clip015 lists (python/viz/rv_smear_score.py FRAMES: pillarL 17
  ticks, main range(0, 210, 5)), and clip000's cameras drop frames. Checked read-only with rv_far_preview.Clip avail:
  - main has 135 frames; only 27 of the 54 ticks 0, 5, ..., 265 have a main frame.
  - pillarL has 60 frames; only 13 of those 54 ticks have a pillarL frame, which is below the 15-frame minimum, so it would be NOT JUDGED.
- **How the lists are picked (fixed here, before any C code):** for each camera and each slot k = 0, 5, ..., 265, take the tick with a recorded
  frame for that camera nearest to k within ±2 ticks. Ties go to the earlier tick, and a tick is never used twice. Result (computed now,
  before any C code or render):
  - pillarL (54): 2, 6, 10, 15, 19, 23, 28, 37, 41, 45, 49, 53, 61, 66, 70, 74, 78, 83, 91, 95, 100, 104, 109, 113, 118, 123, 132, 136, 141,
    145, 149, 154, 158, 163, 171, 175, 180, 185, 190, 195, 199, 204, 209, 213, 218, 223, 228, 233, 242, 246, 250, 256, 261, 266
  - main (54): 0, 4, 10, 14, 20, 24, 30, 34, 40, 44, 50, 54, 60, 64, 70, 74, 80, 84, 90, 94, 100, 104, 110, 114, 120, 124, 130, 134, 140, 144,
    150, 154, 160, 164, 170, 174, 180, 184, 190, 194, 200, 204, 210, 214, 220, 224, 230, 234, 240, 244, 250, 254, 260, 264
- The lists come only from frame availability, not from any render or score.
- **Open dependency (harness owner, Redesigner):** scoring clip000 needs clip000 GT, frozen G masks (and BO masks from the 62363f0 render) and a
  way to pass these frame lists. The harness currently refuses ticks outside its lists only through --ticks, which it documents as smoke-test
  only. GVD/Redesigner decide how; Breaker does not write or edit a scorer.
- Baseline for C on clip000: 62363f0 rendered on clip000 by the harness renderer, same paths.
