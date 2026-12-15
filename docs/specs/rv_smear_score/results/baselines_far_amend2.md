# far baselines re-scored under prereg amend2 (GVD 14:22): gated row = gt_valid_drawn

## path=far renderer=7b5dc35
path=far slots=42 L=3 eff_blocks=14 verdict=judged
| row | scope | n slots | blocks | edge err (Sobel, per px) | SSIM | hole (share of G) | judged |
|---|---|---|---|---|---|---|---|
| gt_valid_drawn (GATED) | pooled | 42 | 14 (L=3) | 28.90 [20.62, 36.96] | 0.739 [0.676, 0.805] | 0.0062 [0.0014, 0.0119] | yes |
| gt_valid_drawn (GATED) | pillarL (secondary) | 17 | 8 (L=2) | 45.23 [33.16, 55.34] | 0.551 [0.487, 0.631] | 0.0230 [0.0047, 0.0450] | NOT JUDGED: only 8 effective blocks (< 10) |
| gt_valid_drawn (GATED) | main (secondary) | 42 | 14 (L=3) | 22.93 [16.35, 30.28] | 0.808 [0.748, 0.862] | 0.0000 [0.0000, 0.0000] | yes |
| gt_valid (REPORT-ONLY (layer-1 image)) | pooled | 42 | 14 (L=3) | 32.37 [22.62, 41.53] | 0.617 [0.540, 0.700] | 0.2315 [0.1689, 0.2867] | yes |
| gt_valid (REPORT-ONLY (layer-1 image)) | pillarL (secondary) | 17 | 8 (L=2) | 45.64 [31.82, 57.25] | 0.120 [0.106, 0.136] | 0.8407 [0.8360, 0.8455] | NOT JUDGED: only 8 effective blocks (< 10) |
| gt_valid (REPORT-ONLY (layer-1 image)) | main (secondary) | 42 | 14 (L=3) | 27.52 [19.23, 36.64] | 0.799 [0.736, 0.855] | 0.0087 [0.0057, 0.0119] | yes |
| gt_valid_x_baseline_observed (REPORTED, NOT gated) | pooled | 42 | 14 (L=3) | 22.53 [16.08, 29.57] | 0.813 [0.757, 0.865] | 0.2315 [0.1689, 0.2867] | yes |
| gt_valid_x_baseline_observed (REPORTED, NOT gated) | pillarL (secondary) | 17 | 8 (L=2) | 29.50 [21.02, 37.03] | 0.790 [0.727, 0.851] | 0.8407 [0.8360, 0.8455] | NOT JUDGED: only 8 effective blocks (< 10) |
| gt_valid_x_baseline_observed (REPORTED, NOT gated) | main (secondary) | 42 | 14 (L=3) | 22.12 [15.78, 29.26] | 0.814 [0.757, 0.866] | 0.0087 [0.0057, 0.0119] | yes |
diagnostic means over frames [gt_valid_drawn]: block8=0.1035, edge_all=30.8501, flat5=0.0827, hole_any=0.0069, ssim_all=0.7226
diagnostic means over frames [gt_valid]: block8=0.0749, edge_all=30.8501, flat5=0.2652, hole_any=0.0069, ssim_all=0.7226
diagnostic means over frames [gt_valid_x_baseline_observed]: block8=0.0879, edge_all=25.5209, flat5=0.0268, hole_any=0.0069, ssim_all=0.7984
latency (main, per-tick render wall): median 25.29 s, p90 36.05 s, load1 start/end 16.58/28.46, quiet(<=6)=False


## path=far renderer=62363f0
path=far slots=42 L=3 eff_blocks=14 verdict=judged
| row | scope | n slots | blocks | edge err (Sobel, per px) | SSIM | hole (share of G) | judged |
|---|---|---|---|---|---|---|---|
| gt_valid_drawn (GATED) | pooled | 42 | 14 (L=3) | 28.90 [20.62, 36.96] | 0.739 [0.676, 0.805] | 0.0062 [0.0014, 0.0119] | yes |
| gt_valid_drawn (GATED) | pillarL (secondary) | 17 | 8 (L=2) | 45.23 [33.16, 55.34] | 0.551 [0.487, 0.631] | 0.0230 [0.0047, 0.0450] | NOT JUDGED: only 8 effective blocks (< 10) |
| gt_valid_drawn (GATED) | main (secondary) | 42 | 14 (L=3) | 22.93 [16.35, 30.28] | 0.808 [0.748, 0.862] | 0.0000 [0.0000, 0.0000] | yes |
| gt_valid (REPORT-ONLY (layer-1 image)) | pooled | 42 | 14 (L=3) | 32.37 [22.62, 41.53] | 0.617 [0.540, 0.700] | 0.2315 [0.1689, 0.2867] | yes |
| gt_valid (REPORT-ONLY (layer-1 image)) | pillarL (secondary) | 17 | 8 (L=2) | 45.64 [31.82, 57.25] | 0.120 [0.106, 0.136] | 0.8407 [0.8360, 0.8455] | NOT JUDGED: only 8 effective blocks (< 10) |
| gt_valid (REPORT-ONLY (layer-1 image)) | main (secondary) | 42 | 14 (L=3) | 27.52 [19.23, 36.64] | 0.799 [0.736, 0.855] | 0.0087 [0.0057, 0.0119] | yes |
| gt_valid_x_baseline_observed (REPORTED, NOT gated) | pooled | 42 | 14 (L=3) | 22.53 [16.08, 29.57] | 0.813 [0.757, 0.865] | 0.2315 [0.1689, 0.2867] | yes |
| gt_valid_x_baseline_observed (REPORTED, NOT gated) | pillarL (secondary) | 17 | 8 (L=2) | 29.50 [21.02, 37.03] | 0.790 [0.727, 0.851] | 0.8407 [0.8360, 0.8455] | NOT JUDGED: only 8 effective blocks (< 10) |
| gt_valid_x_baseline_observed (REPORTED, NOT gated) | main (secondary) | 42 | 14 (L=3) | 22.12 [15.78, 29.26] | 0.814 [0.757, 0.866] | 0.0087 [0.0057, 0.0119] | yes |
diagnostic means over frames [gt_valid_drawn]: block8=0.1035, edge_all=30.8501, flat5=0.0827, hole_any=0.0069, ssim_all=0.7226
diagnostic means over frames [gt_valid]: block8=0.0749, edge_all=30.8501, flat5=0.2652, hole_any=0.0069, ssim_all=0.7226
diagnostic means over frames [gt_valid_x_baseline_observed]: block8=0.0879, edge_all=25.5209, flat5=0.0268, hole_any=0.0069, ssim_all=0.7984
latency (main, per-tick render wall): median 12.66 s, p90 17.80 s, load1 start/end 16.96/12.18, quiet(<=6)=False

