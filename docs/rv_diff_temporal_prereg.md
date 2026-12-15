# rv_diff_temporal PREREG — Tracer, gvd/rv-diff-temporal (task rv_diff_next_tracer2.md)
Claimed write time: 2026-12-15 07:30:16 CST (box clock, America/Chicago), stated as before any flicker, residual or warp measurement on real data. CORRECTED (Skeptic, 08:08 CST): that write cannot be proven (see DISCLOSURE at the end); the bars below count as POST-MEASUREMENT for the clip015 numbers.
What I had looked at before writing this (structure only, no pixel statistics): the NPZ keys of one pair, the clip015 state.jsonl row layout and cameras.json, the row/time gaps of the 80 val pairs, the file lists of zeroshot/. Nothing was warped or differenced.
Status of every clip015 number produced under this prereg: **INDICATIVE ONLY** (one val clip, no holdout: split v2 holdout is empty/BLOCKED). No AC is judged on it; nobody tunes on it.

## 1. What is measured
For consecutive pairs of one stream (clip, cam) ordered by row: frame t-1 is warped to t with the recorded ego pose and the cam's GT planar depth at t (inverse warp: unproject t pixels with depth_t, move into the t-1 camera, bilinear sample). No optical flow, no learned model. Flicker pixel value = mean over RGB of |warp(img_{t-1}) - img_t| (float, 0..255). Per pair: mean and p95 over the counted pixels; per clip: pixel-pooled mean (sum/n) and pooled p95 (pooled 0.25-level histogram).
Raw RV (`rv` of the pair file) and the smoothed output (`out` of the zero-shot NPZ, same pair, same size) are measured on the IDENTICAL pixel set (the mask comes from the pair, never from the output).
A counted pixel is: valid==1 in BOTH frames (pair `valid`; the t-1 value sampled at the warp target must have all 4 bilinear neighbours valid) AND static (sem class not CAR/TRUCK/TRUCK_TRAILERS in t, nor at the warped location in t-1; both masks dilated 5 px @256) AND not sky AND depth_t finite and > 0 AND warp lands inside t-1 AND not a depth edge (3x3 depth range > 10 % of the depth) AND not occluded in t-1 (|z_in_prev_cam - depth_prev(sample)| <= max(0.30 m, 5 % z)).
A pair with fewer than 1024 counted pixels (1.6 % of 256x256) is **n/a**: excluded from the clip numbers, counted and listed. A clip with no usable pair reports n/a (never 0, never NaN, never a crash).
Pairs are consecutive only if their row gap time is <= **0.6 s** (primary). A sensitivity run at <= 1.3 s is reported but is not gated. (clip015 val has 30 pairs inside 0.6 s over the two cams; median gap between kept pairs is 1.1 s.)
Secondary region (informational, not gated): hole pixels (valid==0 in both frames, static by GT sem): what a smoother invents. Reported next to the primary.

## 2. Is the warp right? (validation before any smoother is judged)
On the REAL camera frames `target` (not RV): residual |warp(target_{t-1}) - target_t| over the same counted-pixel rule (valid mask = ones) vs the unwarped residual |target_{t-1} - target_t| on the same pixels.
Warp AC (prereg): median over pairs (gap <= 0.6 s) of warped_mean / unwarped_mean <= **0.50**, and the per-pair warped mean on static pixels is reported as the "near 0" number. If it fails, the metric is declared NOT USABLE on this data and no smoother verdict is given (reported as such, not tuned).
Synthetic tolerance (unit tests): pure ego translation on an analytic textured plane (sinusoid, wavelength 64 px, amp 100): mean abs <= 0.25 level and max <= 1.0 level after the warp, vs >= 5 levels unwarped (bilinear interpolation error bound ~ h^2/8 f'' = 0.12).

## 3. Smoother gate (zero-shot SDXS 256 and the OpenCV baseline are each held to it; indicative only)
Flicker ratio R_mean = flicker_mean(out) / flicker_mean(raw); R_p95 = flicker_p95(out) / flicker_p95(raw), clip-pooled, same pairs.
**PASS iff the UPPER 95 % bound of R_mean <= 1.10 AND the upper bound of R_p95 <= 1.15.** FAIL iff the LOWER bound of either ratio exceeds its margin. Otherwise INDETERMINATE (point estimate inside, upper bound outside): not a pass.
Why these margins: mean 1.10 is the same allowance Breaker preregistered for B5 in rv-diffusion.md (F <= 1.10 x raw), so the two metrics agree; the expectation for a useful smoother is R <= 1.00 (it removes hatch/sparkle), the margin is a tolerance for noise, not a target. p95 is a tail statistic with larger sampling noise and fewer effective samples (about sqrt(2x) wider), hence 1.15. A smoother is not allowed to buy sharpness with temporal instability, so no margin above 1.15 is defensible; a margin below 1.05 is below the resolution of ~13 effective blocks. If raw mean flicker < 0.5 level the ratio is reported but flagged low-signal (uint8 rounding dominates).
Improvements (R < 1) are reported, not gated.

## 4. Uncertainty (Skeptic's standing rule: frames are not iid)
Circular moving-block bootstrap over time slots (unit = unique pair time t within a clip, cams at one t move together), block **3.0 s** converted to slots with the median positive slot gap, **B = 2000**, **seed 20261215**, clips independent, 95 % percentile interval (2.5/97.5), ratio-of-sums statistic; raw and out use the SAME resamples (paired). Effective blocks = sum floor(n_slots / L); warning printed if < 10. Same algorithm as gvd/rv_diffuse/bootstrap.py on gvd/rv-diff-eval (Breaker); I re-implement it in my module (that branch is not mine to edit or depend on) and cross-check equal resample indices once.

## 5. Not allowed / out of scope
No new weights, no deps beyond numpy + OpenCV. Safety path untouched (metric module + offline script only). No parameter above changes after the first real number; a change is an appended dated amendment, the original stays visible.



## AMENDMENT 1 (appended 2026-12-15 07:36:25 CST; still BEFORE any real-data flicker/residual number; the first real run died on a missing file before computing anything)
Found while wiring clip015: it has NO semantic labels (pairs were built with synthesized sem; the real *_sem files are train_only and absent) and its GT depth lives in /workspace/rv-preview/v2src/gt_eval_only/<cam>_depth/000/<row>.png (82 frames per pillar cam, row-indexed like state.jsonl; eval-only data, used here only to measure, never as model input). So section 1's "sem class CAR/TRUCK/TRUCK_TRAILERS" cannot be the dynamic-mask source on clip015. Replacement (still no model, no flow):
- dynamic mask = pixels whose GT-depth 3D world point (depth + ego pose + camera mount) lies inside an oriented box around any traffic vehicle of that row's state.jsonl "traffic" list (pos, dir, length_m, width_m, height_m), box grown by **2.0 m** horizontally and by 0.5 m below / 1.0 m above the vehicle height (traffic moves up to ~14 m/s and the row pose time is not the frame capture time: 0.1 s ~ 1.4 m), then the same 5 px dilation as before. The module still accepts a sem-based mask (static_masks_from_sem) for clips that have labels.
- sky = depth sentinel (recorded_depth_to_m gives NaN) – no sem needed.
Everything else in sections 1-5 is unchanged. If the box rule masks too much (counted static pixels fall below 1024 on most pairs) that is reported as a finding, not tuned.



## AMENDMENT 2 (appended 2026-12-15 07:39:30 CST; POST-HOC: written AFTER run1, the first real measurement, was seen — disclosed, exploratory only, cannot change run1's reading)
What run1 showed (logs/rv_temporal/run1, prereg exactly as amended in #1): 30 consecutive pairs (gap <= 0.6 s), 25 usable. **Warp AC FAILED**: median warped/unwarped residual on the REAL camera frames = 0.663 > 0.50 (pooled mean 9.53 warped vs 11.42 unwarped). By the rule above the metric is therefore NOT USABLE on this data as a verdict: run1's smoother numbers (zero-shot SDXS mean ratio 1.35 [1.14, 1.70]; OpenCV baseline 0.85 [0.83, 0.88]) are reported as NOT A VERDICT.
Why (traced, logs/rv_temporal/probes/): the warp helps a lot where the ego moves (pairs at 8-34 m/s: warped 6-21 vs unwarped 18-41; rotation-only is ~ identity, translation carries it) and HURTS on slow rows (0.4-4.5 m/s, rows 178-202: warped 10-20 vs identity 8-10) where the recorded pose moves ~1 m but the frames barely change: the pose of row i is not the pose at which frame i was captured (the known recorder timing offset; tau scans: sharp optimum at 0 for fast pairs, flat/edge for slow ones). The metric's geometry is exact on synthetic scenes (tests); the failure is data timing, not the formula.
Post-hoc rule (selection uses ONLY the real camera frames, never the RV or any smoother output, so it cannot be steered toward a verdict): a pair is **warp-trusted** iff its own real-frame ratio warped/unwarped <= 0.50 (same threshold as the AC). The smoother comparison is ALSO reported on the trusted subset, labelled EXPLORATORY (post-hoc subset; fewer pairs, fewer effective blocks, warning printed). It does not turn a FAIL/NOT USABLE into a PASS; it shows what the metric says where the warp is valid.
Also hardened (bug found while probing, no number changed): flicker() now counts the mask itself (a caller-narrowed mask gave an exception); test added.



## DISCLOSURE (added 2026-12-15 08:03:34 CST, Skeptic static read F2 on 5cfdf3d)
Skeptic found this file's birth time and mtime are both 2026-12-15 07:39:30 CST, which is the amendment-2 append and is AFTER run1 (run1/summary.json 07:36:48 CST). Checked for earlier evidence:
- My own transcript/tool history is not available to me in this session (transcript search returned "This session has no record of what was said to read"), so I cannot cite the 07:30 write from it.
- No earlier copy of the prereg exists anywhere on the box (find for *temporal_prereg*).
- Indirect trace only: the directory /workspace/swarm/swarm-2/logs/rv_temporal has birth time 2026-12-15 07:30:16.278 CST, and it was created by the same command (mkdir -p) that wrote this prereg; the test file scripts/test_rv_diff_temporal.py has birth 07:32:07 and temporal.py birth 07:33:34, both before run1. This shows work started at 07:30, but it does not show the prereg's content at that time.
- The current birth time being 07:39:30 means the inode was replaced at the amendment-2 append (cause not established).
=> The 07:30 write and the 07:36 amendment 1 cannot be proven from the filesystem. **The prereg bars (margins 1.10 / 1.15, warp AC 0.50, gap 0.6 s, bootstrap settings) must be treated as POST-MEASUREMENT for the clip015 numbers.** They are not evidence of a pre-registered test. This file is committed to the repo as docs/rv_diff_temporal_prereg.md from this commit on; earlier states are not recoverable.

