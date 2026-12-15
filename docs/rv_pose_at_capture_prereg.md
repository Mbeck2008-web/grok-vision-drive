# rv-pose-at-capture preregistration (Tracer, gvd/rv-pose-at-capture)

Spec: shared-cache/handoffs/rv_diff_next_tracer3.md. Data: clip015 (indicative only; the holdout is empty until IQU45 is back; final proof needs c017).

## DISCLOSURE (read first)
Detective probes ran on clip015 BEFORE this file was committed (logs/rv_pose/probes/p1..p5, file mtimes 08:20-08:27 CST 2026-12-15; the first prereg commit e268e1a is 08:28 CST. The earlier text here said 08:3x-09:1x, which was wrong). So two things below are
post-hoc observations, not predictions: (a) the pose axis of the recording is ego.sim_t, not the wall clock; (b) narrow vs main shows lag 0.000 s.
What this commit time proves: the table builder (scripts/rv_pose_table.py), the loader option and the warp-ratio rerun did NOT exist and were not run
on real data before this commit. The bars in sections 2-4 are fixed here, before that run.

## 1. Clocks (observed, probe A)
Pose spacing correlates 1.000 with ego.sim_t spacing and -0.435 with the wall spacing (row.t / cams.t). Rule: poses are interpolated on the sim_t axis
(lerp translation, SLERP rotation). Wall / mono clocks (row.t, cams.*.t, dt_s) are never a pose axis.

## 2. Per-camera lag (capture time = row sim_t - lag)
Estimator: per frame, scan lag on a 0.05 s grid, photometric residual of the camera's frame against the reference camera's frame at the SAME row
(source GT depth unprojected with the pose at sim_t - lag, projected into the reference at sim_t), parabolic refinement; per camera the median over frames.
Reference = main, lag(main) = 0 by definition (the gauge: a constant shift of ALL cameras is not observable). CI = 95 % percentile of 2000 block-bootstrap
resamples of the per-frame fits (blocks of 10 consecutive frames, seed 20261215).
- Identified iff n_frames >= 30 AND CI width <= 0.04 s. Otherwise the table says identified=false, lag 0.0, reason; no number is claimed for that camera.
- Expectation: narrow identified, |lag| <= 0.01 s. pillarL, pillarR, repeatL, repeatR, rear: NOT identified on clip015 (little or no overlap with main/wide).
  chase: no raw frames in clip015 (train_only), n/a.
- A same-camera pair cannot identify a constant lag (both poses shift together): stated here, shown in a test.

## 3. Warp ratio after the correction (clip015, indicative)
Median real-frame warped/unwarped ratio with temporal.py from gvd/rv-diff-temporal @ 1350934, poses from the table. AC from the spec: <= 0.50.
Prereg expectation: UNCHANGED (about 0.66) because every table lag on clip015 is 0 or n/a. If the ratio moves by more than 0.02 that is a surprise and reported as one.
The AC is expected to FAIL on clip015; it is not judged here. No bar is loosened.

## 4. Chase
dt after re-interpolation: n/a on clip015 (no chase raw frames). Reported instead for chase rows: |wall gap - sim gap| between consecutive chase rows
(the size of the error made by treating the wall clock as the pose clock).

## 5. Tests (synthetic, no real data)
T1 a known per-camera lag (e.g. 0.037 s) is recovered within 1 ms. T2 lag 0 is the identity (pose bit-equal to the row pose). T3 lags are applied per
camera, not globally. T4 no table = the loader returns the row pose (default output unchanged). T5 SLERP/lerp exact on a constant-rate track.

## 6. Addendum (committed with the code, BEFORE the first run of the builder on real data)
Per-frame fit gates and parameters, fixed now: lag grid -0.4..1.0 s step 0.05 then two refinement passes (0.005, 0.0005); a frame is fitted only if >= 60 % of the
coarse grid has >= 100 counted pixels, the minimum is not on the grid edge, and (median - min) of the residual curve >= 0.5 levels; residual = trimmed mean
(drop top 25 %) of the channel-mean abs difference at 1/4 resolution; pixels with GT depth in [0.5, 80] m, not on a depth edge (3x3 range > 10 %), not occluded
in the target camera (planar depth agrees within max(0.5 m, 6 %)). Chains: narrow<-main, wide<-main, pillarL<-wide, pillarR<-wide (lag of the chain sums;
its CI bounds add). repeatL, repeatR, rear, chase have no overlap path to main: n/a, identified=false. Table lag applies only if identified.
Warp-ratio rerun: temporal.py and the eval pair set from gvd/rv-diff-temporal @ 1350934 unchanged; the only change is the pose source (CapturePoses with the table).
