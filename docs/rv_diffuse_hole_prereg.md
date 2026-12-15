# rv_diffuse — amendment + hole-only bars (Historian, gvd/rv-diff-weights), written BEFORE any hole-only measurement

Written 2026-12-15 after Skeptic's static findings on b8136d5 (8:54 AM CT). Committed and pushed before any hole-only metric is computed.
Earlier preregs (docs/rv_diffuse_weights_prereg.md, docs/rv_diffuse_lock_prereg.md) are NOT edited; this file amends them in writing.

## Amendments (paperwork)
- A1 split: weights prereg lines 8-9 name split v1 (sha 651ef2b7..., data/rv_diffuse_split.json). Steering 4 (Tracer #360 fix) moved the default to split v2
  (sha b6771fd8..., rv_diffuse_split_v2.json; scripts/rv_diffuse_zeroshot.py PINNED_SPLIT_SHA). All headline numbers are v2. v1 is history only.
- A2 lock mode "low": lock prereg lists an opt-in "low" mode. It was measured, failed V1 (real frames lowpass max 4.1-6.1 > 2.0) and V3 (MAD 2.0 > 0.5), and was removed.
  Only "hard" (default) and "off" (pre-fix comparison) exist.
- A3 drawn-pixel bars V1/V2/V4 are VACUOUS in hard mode (drawn px are restored to rv by construction: MAD 0, SSIM 1, exact). They stay as regression guards only.
  Quality is judged on HOLES only (below). With the hard lock the model only fills holes.
- A4 latency: 512 p50 ratio 1.26x (2.483 / 1.976 s) is an UNMET AC under lock prereg V6 (> 1.25x). 512 p95 107.2 s is a MISS of W3 (<= 40 s).
  Both stay misses unless a quiet-box re-measure (every run recorded) passes or GVD amends the bar in writing.

## Hole-only definitions
Hole px H = pair valid == 0 (never drawn). Judged per frame that has >= 1 hole px; frames without holes are skipped and counted.
- hole_psnr = 10 log10(255^2 / mse) over H and the 3 channels, out vs target (real held-out-camera frame).
- hole_mad = mean |out - target| over H and channels.
- hole_changed = fraction of H where out != rv.
- Reference A: the OpenCV baseline (scripts/rv_diffuse_baselines.py, smooth-valid) on the same pairs. Reference B: the raw rv (hole px as rendered).
- Reference C: the pre-fix SDXS output (zeroshot/sdxs/{256,512}), holes only.

## Hole-only bars (fixed now, not tuned afterwards; results reported pass/fail including fails)
| id | bar |
|---|---|
| HQ1 | hole_changed >= 0.5 on >= 95 % of frames that have holes (the model still fills holes) |
| HQ2 | mean hole_psnr(SDXS locked) >= mean hole_psnr(baseline) - 1.0 dB, at 256 and at 512 (zero-shot is not required to beat the baseline; it must not be clearly worse) |
| HQ3 | mean hole_psnr(SDXS locked) >= mean hole_psnr(raw rv) (filling holes beats leaving them) |
| HQ4 | holes of the locked output are byte-identical to the pre-fix SDXS holes (the lock does not touch holes) |
| HQ5 | report-only: hole_mad, per-frame table, count of frames with holes |
Verdict: PASS only if HQ1-HQ4 pass; a missing reference (baseline or pre-fix dir) is NOT JUDGED, never a pass. clip015 val is indicative only.
