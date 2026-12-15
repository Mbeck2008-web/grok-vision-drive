# rv-smear-score — PREREG AMENDMENT 2 (GVD ruling 14:22 CT, 15 Dec 2026)

Committed ALONE, before the failing test, the implementation and any rescoring. Wins over prereg.md and prereg_amend1.md where they disagree.

## 1. FAR path: the gated row is judged on the DRAWN image
- New row **gt_valid_drawn — GATED on the far path only**: scored set = every GT-valid pixel G (same G as before). The image scored is the DRAWN output: pixels
  that no layer drew are black; pixels any layer drew keep their rendered colour. Same metrics: Sobel edge error, SSIM, 8x8 block (diagnostic), flat5
  (diagnostic), hole = share of G that NO layer drew (hole_any). Same pooled ratio-of-sums, same paired circular moving-block bootstrap (B = 2000,
  3.0 s blocks, seed 20261215), same NOT JUDGED rules (>= 10 effective blocks, >= 15 pillarL, >= 35 main frames), same eligibility bars and winner rule.
- The former far gated row **gt_valid** (layer-1 image, layer-1 hole) becomes **REPORT-ONLY** on the far path. **gt_valid_x_baseline_observed** stays reported, NOT gated.
- compare decides on the far gated row gt_valid_drawn.
- The reported row gt_valid_x_baseline_observed keeps its layer-1 image (it is defined by the baseline layer-1 observed mask).

## 2. layer1 path: unchanged
Rows, gating and numbers stay exactly as at 32ecca9.

## 3. No new renders
The drawn PNGs (_drawn.png) of the far baselines already exist in the evidence dir; the far baselines are re-scored from them.
