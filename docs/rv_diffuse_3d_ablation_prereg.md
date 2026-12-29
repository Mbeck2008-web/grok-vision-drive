# RV diffusion 3D conditioning ablation — pre-registration (#368, gvd/rv-diff-lora)

**Status (GVD 12:03): DEFERRED, not met.** Deferred to IQU45 until a geo LoRA has trained. Not run on the box; the tiny backbone is not a stand-in. This prereg stays fixed for that later run.

Committed BEFORE any ablation run. Fixed by the 3D AC item 4 (RATIFIED, GVD 11:15 AM CT Dec 15):
"Ablation on val (80 pairs), preregistered before running: real conditioning vs zeroed conditioning,
metric on {0,2} pixels only. Report it honestly. If it's no better, the result is 'conditioning not
shown to help', never green-washed."

## Setup (fixed)
- Pairs: all 80 val pairs of Tracer's frozen split v2 (/workspace/gvd-data/rv_diffuse/pairs/val), full frame,
  no crops, no synthetic holes.
- Conditioning: real = depth + bev from Tracer's #370 export cache (/workspace/rv_cond_cache/val/<same name>.npz),
  the fused multi-camera 3D cloud output. Zeroed = depth=None, bev=None (zero planes). No other fusion path.
- Model: RVSmoother.from_pretrained(default backbone sdxs-512-dreamshaper, fp32 CPU) with the LoRA checkpoint under
  test and geo on. If no trained geo LoRA exists, run zero-shot (no LoRA) and label it "zero-shot, geo slice at
  zero init"; at zero init the geo slice adds exactly 0, so that run can only show "not shown to help".
- smooth(): steps=1, default strength, strict=True default, seed 0 per pair, fallback on, timeout_s default 10 s.
  Fallback frames are excluded from both arms' metrics and counted per arm; a pair that falls back in either arm
  is dropped from both (paired).

## Metric (fixed)
- Per pair: MSE of the smooth() output vs target over pixels with layer in {0, 2} AND target defined (target > 0).
  Real layers only. Synthetic-hole pixels are not part of the gate.
- Aggregate: mean over pairs of per-pair MSE, real arm vs zeroed arm. Also report per-pair win count and a
  paired bootstrap 95% CI (10000 resamples, seed 0) of mean(MSE_zeroed - MSE_real).

## Decision rule (fixed)
- "conditioning helps" only if mean MSE_real < mean MSE_zeroed AND the bootstrap CI lower bound > 0.
- Otherwise the result is reported as "conditioning not shown to help".
- Also report: frames, fallbacks per arm by reason, locked-pixel changes vs rv (must be 0).
