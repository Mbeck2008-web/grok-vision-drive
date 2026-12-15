# RV smoother (gvd/rv_diffuse) — pre-registered acceptance criteria

Pre-registered by Redesigner (Swarm 3) on 2026-12-15 5:48 AM CST, committed BEFORE the first fine-tune run.
Branch gvd/rv-diff-model. Thresholds are fixed here; results are reported against them as pass/fail,
including fails. Synthetic only: no real-clip training/eval until Tracer's split manifest (frozen by
clip, sha256-pinned) is committed; then real pairs use its val split only.

Backbone: sdxs-512-dreamshaper (default, gvd/rv_diffuse/checkpoints.json), fp32 on CPU, LoRA r=4 on
UNet attention q/k/v/out + zero-init rv+valid condition conv. Z = pretrained zero-shot (condition
conv at zero), F = fine-tuned (LoRA), B = cv2.inpaint TELEA r=3 on UNKNOWN px (rv elsewhere).

## Held-out synthetic protocol
- Eval set: synth_pair(seed) for seeds 10000..10015 (16 images), 128x128, never used in training
  (training draws seeds from rng(seed=0) over [0, 2^31), overlap probability ~1e-8; checked).
- steps=1 (native SDXS), default strength from checkpoints.json, smooth() default (non-strict).
- Hole = valid==0. Band = synthetic seam/hatch px (all VALID).

## AC (pass/fail)
| id | metric | threshold |
|---|---|---|
| AC1 | hole-region PSNR, F vs B (mean over the 16) | F >= B + 1.0 dB |
| AC2 | hole-region PSNR, F vs Z | F >= Z + 0.5 dB |
| AC3 | seam/hatch band HF residual E = mean over band px of (HP(out) - HP(target))^2, HP = x - Gauss(sigma=1.5) | E(F) <= 0.70 x E(rv) |
| AC4 | valid low band: max 8x8 masked block-mean deviation vs rv on VALID px, every output (Z, F, strict) | <= 1.0 (uint8 levels); also report the sigma=4 masked Gaussian deviation |
| AC5 | flicker: static synthetic sequence (synth_sequence seed 777, 8 frames, 128 px), mean abs frame-to-frame diff of the output | F <= same metric of rv |
| AC6 | strict=True | VALID px bit-exact equal to rv |
| AC7 | CPU latency per frame at steps=1, 256x256 and 640x480 (median of 3 after 1 warm-up; box load average recorded) | report; Historian C1 target <= 5 s at 256 px |
| AC8 | peak RSS, ru_maxrss, real | smoke fine-tune <= 6 GB; inference process <= 3 GB |
| AC9 | LoRA smoke: 128 px crop, 1 step, 3 optimizer steps | loss finite, LoRA params changed, base weights frozen (sha256 of all non-LoRA params unchanged) |
| AC10 | fp16 parameter count (counted from the safetensors) and fp16 VRAM at 640 px / 1 step | computed estimate, labelled EST, not measured |

Fine-tune budget: <= 20 min wall clock on the box CPU (shared with other suites), batch 1-2, 128 px crops,
synthetic pairs, seed 0. Whatever loss it reaches is what gets evaluated.

## 3D conditioning AC — RATIFIED (GVD 11:15 AM CT, Dec 15; addendum 11:17 AM CT)
Copied from /workspace/shared-cache/handoffs/rv_diffuse_ac_ruling_1115.md (Michael 7:50: fuse all cams in 3D via the BEV, not 2D).
1. The depth and BEV-height channels come from the FUSED multi-camera 3D cloud (all non-held-out cams plus static memory), rendered into the target view. They are not the target cam's own depth. **Status (#368, GVD 12:03): cache-only, PENDING #370 import.** The conditioning in use is the cache Tracer's #370 exported to /workspace/rv_cond_cache; #368 does not stack on #370 and will import rv_diff_cond from main once #370 lands.
2. Cross-camera test: changing only a non-target cam's points changes the conditioning channels in the overlapping region, and changing only the held-out cam changes nothing. **Status (#368, GVD 12:03): UNMET (blocked on #370).**
3. Zero-init conv_in: at step 0, output with conditioning is bit-identical to the 3-channel base on the same seed.
4. Ablation on val (80 pairs), preregistered before running: real conditioning vs zeroed conditioning, metric on {0,2} pixels only. Report it honestly. If it's no better, the result is "conditioning not shown to help", never green-washed. **Status (#368, GVD 12:03): DEFERRED, not met.** Deferred to IQU45 until a geo LoRA has trained; not run on the box.
5. Constants (depth 0.5–200 m planar z, BEV ±4 m, 0.2 m cell) live in config, with one test that pins them.

Item 1 conditioning is produced by Tracer's #370 code (origin/gvd/rv-diff-cond, python/viz/rv_diff_cond.py), imported, with no second fusion path.

## Loss mask (GVD 11:15 / 11:17 AM CT, Dec 15)
- Loss px = real layers {0, 2, 5} with the target defined (GT > 0), plus seeded synthetic holes punched inside layer-1 regions, shaped like real layer-0/2 masks.
- Synthetic and real loss logged separately, plus per-layer 0/2/5. {0,2} coverage < 0.5% of a batch is logged, never skipped silently.
- Val gate = real layers {0, 2} only; synthetic-hole metrics are report-only.
