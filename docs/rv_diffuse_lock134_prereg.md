# rv_diffuse — prereg amendment 2: locked set {1,3,4} (GVD ruling 9:24 AM CT), written BEFORE any measurement under the new mask

Committed and pushed before any MAD / hole metric is computed with the {1,3,4} locked set. Earlier preregs are not edited.

## Ruling applied
Locked bit-exact: layer 1 (observed), 3 (memory), 4 (sky). Free (model may change): 0 (unfilled), 2 (renderer hole fill), and 5 (shadow:
the ruling does not list it; it is not in {1,3,4}, so it is free and reported separately). Pair path uses the pair's `layer` codes.
Render path (hook) uses the layer masks: locked = observed | memory | sky; free = hole fill | shadow | unfilled.
Pairs without a `layer` array: fall back to valid > 0 (old behaviour) and the report says so.

## Metrics
- locked-pixel low-pass MAD / max / SSIM / grad ratio / exact: same definitions as docs/rv_diffuse_lock_prereg.md, evaluated on layers {1,3,4} only.
- Hole metrics HQ1-HQ4 (docs/rv_diffuse_hole_prereg.md) re-scoped: hole = layers {0,2}. HQ definitions unchanged, only the mask changes.
- fill fraction = fraction of hole px (layers 0+2) where out != rv.
- shadow (layer 5) reported separately: changed fraction and PSNR vs target.

## Bars (fixed now)
| id | bar |
|---|---|
| K1 | locked set {1,3,4}: lowpass MAD <= 1.0 and max <= 2.0, exact == True, on all 80 val NPZs at 256 and 512 |
| K2 | layer 2 px are NOT forced to rv: with a smoother that repaints everything, layer 2 output != rv (fail-first test) |
| HQ1' | fill fraction >= 0.5 on >= 95 % of frames that have layer 0+2 px |
| HQ2' | mean hole PSNR (layers 0+2) of the locked output >= baseline - 1.0 dB |
| HQ3' | mean hole PSNR (layers 0+2) >= raw rv |
| HQ4' | holes (0+2) of the new output vs the pre-fix output: reported (they differ where layer 2 was locked before; not a pass/fail) |
Latency misses stay misses: 512 p50 ratio 1.26x is an UNMET AC (> 1.25x); 512 p95 107.2 s MISSES W3 (<= 40 s).
