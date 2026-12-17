# rv_diffuse — prereg: hole-crop SDXS (run the model only on padded crops around the layer {0,2} holes), written BEFORE any measurement

Committed and pushed before any latency or quality number is computed with the crop path. Earlier preregs are not edited.
Base head: afbccad (gvd/rv-diff-weights). Old reference for latency: aaa1a13 (as in every earlier latency bar).

## Why it is allowed
GVD ruling (9:24 AM CT): locked layers {1,3,4} are restored bit-exact; the hole ACs live on layers {0,2}. So the model only has to see the {0,2}
holes plus some context; everything outside the crops is already rv after the lock.

## Crop rule (fixed now; constants live in gvd/rv_diffuse/lock.py)
1. hole = lock.hole_mask(layer) = layer in {0,2} at the run resolution (512 here). Layer 5 (shadow) does NOT seed a crop.
2. boxes = 8-connected components of hole; one bbox each.
3. **padding = 32 px** on every side (at the run resolution; = 4 latent cells of the 8x VAE). Geometry basis: median component side is 14 px at 512.
4. **snap = 64 px**: start floored, end ceiled to a multiple of 64, then clipped to the frame. 64 = SDXS pad_multiple, so the model never
   replicate-pads inside a crop; 64 is a multiple of 8, so every crop edge is **/8-aligned** and inside the frame. If frame H or W is not a multiple
   of 8, no aligned crop exists: full-frame path.
5. **merge rule**: two boxes merge into their union bbox when they overlap or touch (gap 0 px, edge or corner) after pad+snap; repeat until no pair
   overlaps or touches. The union of 64-aligned boxes stays 64-aligned.
6. **full-frame fallback X = 50 %**: if the summed area of the final boxes is > 50 % of the frame, run the model on the full frame (old path).
   Basis (geometry + cost model, not results): UNet/VAE cost is ~linear in px; above 50 % the saving is < 2x and each extra crop adds a fixed
   per-call cost, so the full frame is the simpler, no-seam choice. Mask geometry on the 80 val frames at 512 (layer codes only, computed before any
   timing or quality run): crop area p50 18.8 %, p90 31.2 %, max 87.5 %; 2 / 80 frames are above 50 % and take the full-frame path; max 2 boxes.
7. **no hole px** (no layer 0/2 px): the model is NOT called; the output is the input rv (copy). Shadow px stay rv on such frames.
8. per crop: out[box] = smoother.smooth(rv[box], tri[box]); then the usual hard lock (drawn_mask, layers {1,3,4}) on the full frame.
   Consequence (disclosed): layer 5 (shadow) px outside every crop stay rv (full-frame SDXS could repaint them). Reported, not a bar.

## Bars (fixed now)
| id | bar | verdict words |
|---|---|---|
| C1 | locked px {1,3,4} of the crop output are byte-identical to the full-frame lock output (both = rv) on all 80 frames at 512 | PASS / FAIL |
| C2 | hole PSNR delta = mean over frames with hole px of [hole_psnr(crop out) - hole_psnr(full-frame out)], hole = layers {0,2} only, full-frame = same head with --crop-holes off, same seed, same frames: **>= -0.2 dB** | PASS / MISS |
| LAT1 | 512 p50 ratio: pooled p50 of the new crop runs / pooled p50 of the old aaa1a13 runs **<= 1.25x** | PASS / UNMET AC |
| W3 | 512 p95 of EACH new crop run **<= 40 s** | PASS / MISS |
-0.2 dB kept as given: a hole crop with >= 32 px context changes the model's input only far from the hole, so a larger loss means the crop is wrong.
Judge bars (K1, HQ1'-HQ4') are also run on the crop output and reported as before.

## Measurement protocol
- One hold of /workspace/shared-cache/offline_suite.lock. Order: A1 (aaa1a13) B1 (new, crop) A2 B2, then F (new, --crop-holes off) for C2.
- 512 px (resized from 256, as before), sdxs-512-dreamshaper, steps 1, threads 6, nice 10, warmup 1, CPU only.
- Load (1-min loadavg) recorded before and after every run; every run kept; no run is dropped or re-run for load. Box load is 20-50 from other
  agents: latency is indicative of that context only.
- Frame set: the 80 val NPZs = clip015, split v2 (pinned sha), contaminated: indicative only.
- Per-pair ratios B1/A1, B2/A2 are reported next to the pooled ratio; the verdict is the pooled ratio.

---

## Amendment 1 — 2026-12-15 11:34 AM CST (committed BEFORE any crop measurement; no crop number exists yet)
Sources: Skeptic round-4 static findings on e01d919 (/workspace/shared-cache/handoffs/skeptic_findings_e01d919.md) and the GVD written ruling
/workspace/shared-cache/handoffs/rv_crop_ruling_1128.md (11:28 AM CT). The original lines above are NOT edited; where this section differs, this section wins.
Every bar or measurement change is listed. NO numeric bar changes: pad 32, snap 64, X = 50 %, C2 >= -0.2 dB, LAT1 <= 1.25x, W3 <= 40 s are as written.

1. **Per-call status recording (finding 4).** The runner calls smoother.smooth(..., return_status=True) (fallback: last_smooth_status, then last_status after a plain call;
   #361 1856e78, rv_diff_model_1856e78.md) and writes the status of every call, per frame and per crop (with the crop box), to report.json: per_frame_status, fallback_calls,
   fallback_frames, fallback_by_reason, status_unavailable_calls, timeout_s. A smoother that offers no status is counted status_unavailable (never "healthy").
2. **NOT JUDGED rule (finding 4).** A bar whose input run had >= 1 fallback (exception / timeout / rss), has status_unavailable calls, or has no recorded status is
   **NOT JUDGED**, never PASS / MISS / UNMET AC. Judge: hole bars HQ1'-HQ3' and latency bars W_p95 / W1_p50 / V6 (RSS and K1 are not model-output bars and stay judged).
   Crop verdict: LAT1 and W3 need b1 and b2 clean; C2 needs b1 and f (the full-frame reference) clean. The old aaa1a13 runs (a1, a2) predate the fallback wrapper and are exempt.
   The measured numbers are still printed, labelled with the rule.
3. **Timeout setting (finding 4).** New runner flag --timeout-s default|none|<seconds> (default = unchanged: the smoother keeps its own 10 s). The measurement runs
   B1, B2 and F use --timeout-s none, so a slow CPU frame is measured instead of silently replaced by rv; the verdict output prints the setting ("timeout_s: none").
   Exceptions and RSS fallbacks can still occur and still make the bar NOT JUDGED. The A runs (old code) have no timeout. Consequence, disclosed: with no timeout, a frame that would
   have hit the 10 s limit counts its real time in p50 / p95.
4. **V5 on the shipped default config (finding 2, ruling (a)).** V5 (docs/rv_diffuse_lock_prereg.md) is judged with crop ON, the default. The L2 switch to crop_holes=False is reverted.
   Frames with no layer {0,2} px are counted and named in report.json (frames_no_hole: count, names, v5_frames), never silently skipped; V5 is computed over the remaining frames.
   The 3 real L2 frames have no {0,2} px, so V5 there is over 0 frames; V5 on the default config is pinned on a real frame that has {0,2} px (stand-in smoother) in scripts/test_rv_diffuse_crop_r4.py; the real-model equivalent is judge HQ1'.
5. **Layer 5 (finding 2 / 8, ruling (a)).** Item 8's consequence is now an intended scope cut (Michael's rule: diffusion changes only true holes): layer-5 px outside every crop stay rv. report.json
   gives layer5.{px, outside_crops_px, outside_crops_frac, equal_rv_px, equal_rv_frac}, and a test pins that layer-5 px outside every crop equal rv. The 11:15 layer-5 loss stays training-side, report-only.
6. **C1 is VACUOUS (finding 5).** Both runs apply the same hard lock, so locked px equal rv in both by construction; C1 cannot fail. It is printed as "C1 VACUOUS" (like K1), not PASS.
   It is not evidence of quality; C2, LAT1, W3 are the bars.
7. **Item 4 wording (finding 6).** "the model never replicate-pads inside a crop" is only true when the frame size is a multiple of 64. Edge crops are clipped to the frame, so at the right / bottom edge of a frame whose
   H or W is not a multiple of 64 a crop is only /8-aligned (SDXS then pads). Real 512 x 512 frames are unaffected. Crop edges stay /8-aligned; frames not /8 take the full-frame path (item 4, unchanged).
8. **LAT1 / W3 are RUNNER-PATH numbers (finding 3, ruling (b)).** smooth_crops is called only by the zero-shot runner; the RV hook (gvd/rv-diffuse-hook) calls sm.smooth full-frame. The latency AC is judged on
   the hook path, so it stays **UNMET AC** for the hook until the hook calls smooth_crops (#366 adopts it only after #362 is GREEN, or a follow-up does). A LAT1 / W3 PASS here does not close the in-game latency AC.
9. **Tooling.** The crop verdict moved from a notes-dir script into the repo (scripts/rv_diffuse_crop_verdict.py, tested); crop_plan raises RuntimeError when OpenCV is missing (finding 7).
10. **Unchanged / not re-measured:** the geometry numbers in item 6 (p50 18.8 %, p90 31.2 %, max 87.5 %, 2 / 80 > 50 %) still have no stored artifact (Skeptic check 2); they are not used by any bar.

