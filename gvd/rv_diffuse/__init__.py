"""Reality View smoother: a pretrained few-step diffusion model (img2img) conditioned on the RV render
plus its valid mask, LoRA fine-tuned on (rv, valid, target) pairs.

Torch-free on import: the constants and the consistency / data helpers need only numpy + OpenCV.
model / train need torch; the pretrained backbone also needs the optional extra
gvd/rv_diffuse/optional_extra.txt (diffusers, transformers, safetensors) and weights fetched by
scripts/rv_diffuse_fetch.py into a cache outside the repo.

Valid-mask convention (same as the RV state overlay): 0 UNKNOWN (hole / never drawn / sky fill),
1 MEMORY (filled from world memory), 2 VALID (observed this tick). A binary 0/1 mask is accepted
only when the caller says so (binary_mask=True: 1 = valid, 0 = not valid); there is no
auto-detection because a tri-state mask with no VALID pixels looks binary.

Pixel rules of RVSmoother.smooth. DEFAULT strict=True (guard fix 2026-12-15, Michael CHANGE 7:52): only true
holes change. UNKNOWN px are the model's; VALID, MEMORY and sky (layer 4) px are copied from rv bit-exact.
Legacy opt-in strict=False (the old default; smeared mostly-MEMORY frames, see the 2026-12-15 zero-shot):
  VALID   -> low-band locked: the output's masked mean over every 8x8 block equals rv's (exact up to
             uint8 rounding, <= LOWBAND_BOUND) and the sigma=LOWBAND_SIGMA masked Gaussian low band
             is pulled to rv's. High frequency (seams, hatch, flicker sparkle) is the model's to fix;
             geometry / colour (low band) is not.
  MEMORY  -> model output, free.
  UNKNOWN -> model output, free (init is an OpenCV inpaint of the hole, then the model refines).
consistency.hard_blend (VALID-only copy + feather into MEMORY) is kept as a helper; smooth no longer uses it.
"""
UNKNOWN = 0
MEMORY = 1
VALID = 2
LOWBAND_SIGMA = 4.0   # Gaussian sigma (px) that splits low band / high band; Breaker's eval uses the same
LOWBAND_BLOCK = 8     # block size (px) of the exact masked-mean guarantee
LOWBAND_BOUND = 1.0   # max |block mean(out) - block mean(rv)| over VALID px after uint8 rounding

__all__ = ["UNKNOWN", "MEMORY", "VALID", "LOWBAND_SIGMA", "LOWBAND_BLOCK", "LOWBAND_BOUND"]
