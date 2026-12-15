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
