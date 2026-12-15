# rv-smear-score — PREREG AMENDMENT 1 (Redesigner / swarm-3)

Committed ALONE, before the new tests, the new scoring code and any baseline measurement. Written after (1) Breaker's prereg
docs/prereg/rv_smear_prereg.md @ d1978e2/222bf87 (gvd/rv-smear) was relayed to me and (2) GVD's rulings of 12:30-12:31 CT (both paths scored;
GATED frozen set = GT-valid only). Where this file and docs/specs/rv_smear_score/prereg.md disagree, THIS FILE wins. Nothing below changes after a
candidate is measured.

## A. Erratum
prereg.md says "Written ~12:40 CST". Wrong: git records the commit at 12:07 CST (12:07:24 on the box clock). No other content error.

## B. Baseline SHA
Baseline = **7b5dc35** (#369 head; Breaker prereg s0). 62363f0 (spec) differs from it only in byte-identical ingest speed-ups (Breaker, #369); I do not
assume that: the layer1 path is rendered at BOTH SHAs on every preregistered frame and compared byte for byte (rv_smear_render.py, cmp of the three PNGs);
the handoff states the result. If any frame differs, both are scored and 7b5dc35 is still the baseline.

## C. Superseded: the frozen set (CONFLICT, resolved by GVD 12:31)
- prereg.md s3 defined S = GT-valid AND baseline layer-1 observed. That drops exactly the holes a fix should fill. Superseded.
- **Row gt_valid (GATED, primary)**: every GT-valid pixel G at the held-out view; a pixel the render leaves empty scores black.
  G = recorded depth finite, 0.5 m <= d <= the camera's far cap, sem != SKY, not ego body (Breaker s3). Derived from GT only, written once to
  docs/specs/rv_smear_score/frozen/G_<cam>_t<tick>.png (+ sha256 manifest) BEFORE any render is scored; independent of every render.
- **Row gt_valid_x_baseline_observed (REPORTED, NOT gated)**: G AND the baseline layer-1 observed mask of the same path (kind BO_layer1 / BO_far, frozen
  from the 7b5dc35 render). Reported next to the gated row in every output, labelled "NOT gated"; it never decides eligibility or the winner.
- The earlier committed masks (9180883, built from a full-layer 62363f0 render, pillarL only) are removed in this commit; no number from them was reported.

## D. Two render paths, a baseline for each (GVD 12:30)
- **layer1** (Breaker s2 + amend1): held-out camera skipped at gather; bev_densify ON; BEV memory warmed with the 3 earlier ticks (fresh per tick); layer 1
  only (no retexture / hole fill / memory layer / sky / shadow); render_splats at the held-out camera's own pose. Candidate flags (--smear-cap-px N,
  --smear-edge shrink) are applied by the candidate renderer's own render_tick, exactly as amend1 lists.
- **far** (Michael's t160 still): same view, --far-at-cap (rv_far_depth.render_gap_rects), bev_densify OFF, full layer stack (retex, memory with
  the preview default 12-tick warm-up, sky, shadow). Assumption [FLAG]: the still has no other flags; Breaker's handoff gives px_observed 297486 / px_hole 10633 for
  the far baseline at t160 for cross-checking. Breaker's flags currently REFUSE the far path (ValueError); a candidate on that path is then reported "refused", not scored.
- No ribbon, no HUD, no ego mesh in any scored image (patched out in the driver, not in the renderer).

## E. Metrics (Breaker s4, verbatim where it is specific)
- Primary images: every non-observed (layer-1) pixel is black before scoring, for base and candidates alike. The same metrics with only
  never-drawn pixels black are reported as *_all (diagnostic).
- AC2 edge-error: E = sum over (view, tick) of sum_S |Sobel(render) - Sobel(GT)| / sum |S| (ratio of sums, Sobel 3x3, magnitude). AC1: SSIM map (Gaussian
  11x11, sigma 1.5) averaged over S, ratio of sums. AC3: hole = share of G that layer 1 leaves empty (ratio of sums), delta in points. Block-8x8 score and
  flat5 reported, not deciding.
- Unit of resampling = time slot (tick), both views at a tick move together. The statistic is pooled over pillarL + main; pillarL-only and main-only are
  reported as secondaries (their own slot lists, own block counts) and do not decide.

## F. CI, minimum n, bars (Breaker s5-s6, adopted)
- Paired circular moving-block bootstrap over slots, block 3.0 s -> L = max(1, round(3.0 / median positive slot gap)), B = 2000, seed 20261215,
  95% percentile, same resample indices for base and every candidate (algorithm of gvd/rv_diffuse/bootstrap.py, one clip). Expected: 42 slots, L = 3, 14 blocks.
- NOT JUDGED unless pooled effective blocks >= 10 AND >= 15 pillarL frames AND >= 35 main frames with non-empty S (and every GT / render file present).
- Eligible only if: (1) edge-error improvement >= 20% (point) and the CI of (E_base - E_cand) excludes 0; (2) SSIM delta CI lower bound >= -0.01;
  (3) hole delta CI UPPER bound <= +1.0 pt (conservative; replaces my earlier point-estimate rule); (4) latency: median per-tick render wall <= 1.5 s,
  judged only when the 1-min load average is <= 6 at start AND end (replaces my 2.0), else the candidate is PENDING on latency, never eligible; (5) OFF byte-identity
  and the property tests are Breaker's and are NOT checked by this harness.
- Winner: lowest E among eligible; if the paired CI of (E_second - E_best) between the best two includes 0, the simpler of the two wins (A' < B < B+A' < C).
  No eligible candidate -> no winner. Decided on the GATED row only.
