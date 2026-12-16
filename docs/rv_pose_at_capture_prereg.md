# rv-pose-at-capture preregistration (Tracer, gvd/rv-pose-at-capture)

Spec: shared-cache/handoffs/rv_diff_next_tracer3.md. Data: clip015 (indicative only; the holdout is empty until IQU45 is back; final proof needs c017).

## DISCLOSURE (read first)
Detective probes ran on clip015 BEFORE this file was first committed (logs/rv_pose/probes/p1..p5, file mtimes 08:20:03-08:27:21 CST 2026-12-15; the first prereg commit e268e1a is 08:28:48 CST).
Correction of the earlier wording (which said 08:3x-09:1x, then 08:20-08:27): two probe outputs are later, from re-runs of p2 on 2026-12-15: p2_gap_fit_main_pillarL.json 08:36:48 and
p2_gap_fit.json 08:37:25 CST, i.e. AFTER the addendum commit bbb5da5 (08:35:08 CST). The true probe window by file mtime is 08:20:03 - 08:37:25 CST. The first real-data run of the table builder
(logs/rv_pose/table_clip015.log, 08:36:22 CST) and of the warp rerun (warp_rerun.log, 08:38:02 CST) is also after bbb5da5. So two things below are
post-hoc observations, not predictions: (a) the pose axis of the recording is ego.sim_t, not the wall clock; (b) narrow vs main shows lag 0.000 s.
What the commit times prove: the bars in sections 2-4 were committed (e268e1a, bbb5da5) before the first builder and warp-rerun output on real data. They do NOT prove the probes came after the bars.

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

## 7. Amendment (committed BEFORE the synthetic measurement and before the code that fixes Skeptic's static findings on 94e5004; the commit time of this amendment is the proof of order)
### 7.1 GVD ruling that replaces the clip015 warp AC for #365
GVD ruling (8:53 AM CT, Dec 15), section "GVD ruling (8:53 AM CT, Dec 15) - #365 warp AC" at the end of /workspace/shared-cache/handoffs/rv_pose_at_capture_94e5004.md (quoted):
"The clip015 warp ratio (<=0.50) is REPORT-ONLY / n/a for #365. [...] The <=0.50 clip015 warp AC moves unchanged to c017 (gvd/c017-sim-stamp), and it is proved on IQU45 data recorded after the fix.
Replacement pass/fail AC for #365: a synthetic clip with a known injected per-camera lag (preregister the lag values and seed before measuring). The estimator has to recover each lag within
+-1 frame period, and the warp ratio after the pose table has to be <=0.50 there, while staying at identity (no change) on the zero-lag control."
So section 3 is superseded: clip015 is REPORT-ONLY; the numbers are reported exactly as measured and are expected to be identical (0.6629 before and after) BY CONSTRUCTION, because every
clip015 table lag is 0 / unidentified. That is not a pass and not a fail.

### 7.2 The synthetic injected-lag check (pass/fail for #365), fixed now
Script scripts/rv_pose_synth_check.py (clip generator scripts/rv_pose_synth.py), test scripts/test_rv_pose_synth_check.py. Synthetic data only, no clip015.
Clip: analytic textured ground plane (same renderer family as the section 5 tests), 46 rows, row period = frame period = 0.1 s on ego.sim_t, wall clock jittered 0.12-0.34 s per row
(wall seed 20261216), ego ~15 m/s on a curve. Cameras: main (reference), narrow, wide (both vs main), narrowB (chained narrowB <- narrow). Images 96x72, scale 1.
Injected lag of a camera = its frame in row j is rendered at the pose of sim_t - lag (lag > 0: frame older than the row pose). Injected lags (s): narrow +0.043, wide -0.031, narrowB +0.030
(narrowB's lag relative to narrow is -0.013; the table must report it against main).
Control clip: identical scene and seed, all injected lags 0.
Pass/fail (all three must hold; a missing camera or an unidentified camera is a FAIL, never skipped):
 (a) recovery: every injected camera is identified and |table lag - injected lag| <= 1 frame period = 0.1 s. Also required of the same clip: the 95 % CI of each camera
     contains its table lag, and the combined CI of the chained camera has width <= 0.04 s and contains the injected lag. (Reported, not a bar: the actual errors, expected ~1 ms.)
 (b) warp: pairs (row j, row j+2) of each injected camera (frame j+2 is warped to the view of frame j with the GT depth of frame j and the poses given by the pose source;
     residual = trimmed mean (drop the top 25 %) of the channel-mean |warped - target| on pixels with finite depth that project inside; unwarped residual = same statistic of the
     raw frames with no warp). ratio = warped residual / unwarped residual per pair; the check value is the median over all pairs of all injected cameras, with the poses of the table
     (CapturePoses(rows, table)). Bar: <= 0.50.
 (c) identity on the control clip: the table is built the same way from the control clip; every identified lag has |lag| <= 0.001 s (so the poses move by <= 0.015 m at 15 m/s),
     and the warp ratio with the table differs from the warp ratio with the row poses by <= 0.02 (the same "surprise" threshold as section 3).
 Reported with it (not a bar): the same warp ratio with the ROW poses on the lagged clip. Non-vacuity: if that ratio is already <= 0.50 the check is printed as NON_DISCRIMINATING.
 The runner exits 0 only if (a), (b) and (c) hold, 3 otherwise; it prints each number.
Seeds: wall-jitter seed 20261216; bootstrap seed 20261215 (unchanged); no other randomness.

### 7.3 Fixes to the estimator, fixed now (answers to Skeptic's static findings F1-F4 on 94e5004)
- F1 chain CI: lag(C vs main) = lag(C vs B) + lag(B vs main); the CI is the interval sum [lo_CB + lo_Bmain, hi_CB + hi_Bmain] (valid for any correlation between the two fits, since the
  fits share frames of B). The reference's lag is NOT added a second time to the bounds. Identified iff both links are identified AND the combined width <= 0.04 s (absolute bar, same as a single camera).
- F3 constant-lag fit gate: a camera is identified only if, besides n >= 30 and CI width <= 0.04 s, at least 80 % of its per-frame lags are within +-0.02 s of the median.
  X = 0.02 s: half the CI bar, and about 7x the per-frame error of the estimator on clean synthetic frames (T1: max 3 ms), so a true constant lag passes with margin; F = 0.80 so up to 20 %
  gross per-frame outliers (moving vehicles, exposure) are tolerated, while a two-mode distribution whose modes are > 0.04 s apart cannot put 80 % of its frames near one mode.
  Disclosure: X and F were chosen after I had seen clip015's per-frame lag histogram (narrow: 115 of 201 frames at 0.00 s, 47 at -0.05 s; wide: 55 at -0.05 s), and Skeptic's note that it is bimodal. They are not tuned
  to a number: with them narrow and wide stay unidentified on clip015, as before.
- F4 table re-validation on load: an identified camera needs a CI that contains its lag, CI width <= 0.04 s, n >= 30 (the reference camera, lag 0 / n 0, is exempt), finite numbers; an unidentified camera must have lag 0.0;
  clock must be "sim_state" (the only pose clock the loader supports). Anything else raises ValueError at load.
- Stamped lags get the same gate: per camera, the per-row stamped lags go through the same identification test (n >= 30, CI width <= 0.04 s, 80 % within +-0.02 s of the median);
  a camera that fails it falls back to table / row pose, per row, as if it were unstamped.
- Builder exit code: scripts/rv_pose_table.py writes the table and exits 3 when no camera other than the reference is identified.

### 7.4 Clarifications of 7.2, committed before any synthetic measurement (nothing measured yet)
- Warp pairs: for each injected camera, rows j = 3, 6, 9, ... <= n_rows - 6 (46 rows: j = 3..39, 13 pairs per camera, 39 in all), source row j+2 warped into target row j. Working images are the
  uint8 PNG / uint16 centimetre depth PNG the clip stores (what the real loader sees), at full 96x72. Pose source "table" = CapturePoses(rows, table), "row" = CapturePoses(rows, None).
- Pixel set: target pixels with finite GT depth in [0.5, 80] m whose warped position lies inside the source image (bilinear sample); the unwarped residual uses exactly the same pixels, sampled at the same pixel position.
- Control (c) compares the table-pose ratio and row-pose ratio on the same 39 pairs.
- The builder runs with the default chains narrow:main, wide:main, narrowB:narrow, scale 1.

## 8. Amendment 2 - AFTER the first synthetic measurement (run1, logs/rv_pose/synth/run1.json, 08:5x CST). Post-hoc by definition; read as such.
What run1 showed (preregistered check of 7.2, code as first written, nothing tuned): table lags recovered for narrow (0.0430 vs 0.043) and wide (-0.0310 vs -0.031) exactly; control clean (lags 0.0, ratio delta 0.0);
warp ratio with table poses 0.0510 (bar <= 0.50, met); BUT
 1. chained camera narrowB: table lag 0.073 vs injected 0.030 -> (a) NOT MET. Cause (trace, not a guess): the per-frame fit of narrowB scans narrowB's lag against the reference frame placed at the reference's
    ALREADY-CORRECTED pose (c2w(ref, j, lag_ref)), so the fitted value is already the lag against main; both 94e5004 and the first draft of 7.3-F1 then added lag_ref a second time (0.043 + 0.030 = 0.073).
    The sampled error also shows the way the reference's own error enters: a reference error d shifts the fitted lag by d (fitted = true lag + d).
    CORRECTED RULE (replaces the F1 bullet of 7.3): chained lag = the fitted lag as is (no addition); CI = [fit_lo - (ref_hi - ref_lag), fit_hi + (ref_lag - ref_lo)] (own bootstrap CI widened by the reference's
    CI on each side: width = own width + reference width, valid for any correlation); identified iff both links are and the combined width <= 0.04 s. Bars of 7.2 unchanged.
 2. Non-discriminating (b): the warp ratio with the ROW poses is 0.0509, also <= 0.50 (printed discriminating=False, as 7.2 said it would be). Reason: a constant lag shifts BOTH frames of a same-camera pair, the
    relative pose of the pair barely changes (the same fact as T8, which I had noted in 7.2's test list and did not apply to the metric). So (b) as preregistered is met but cannot tell a right table from none.
    It is kept, unmodified, as preregistered, and reported as non-discriminating.
 3. Added, POST-HOC, bar fixed now before it has been run: (d) cross-camera warp: for each injected camera X and rows j = 3, 6, ... <= n_rows - 6 (39 pairs), X's frame of row j is warped into MAIN's view of row j with main's GT depth;
    same pixel rule and trimmed residual as 7.4; unwarped = X sampled at the same pixel. Median ratio with the table poses must be <= 0.50; (c) is extended: the control's cross-camera ratio with table poses differs from the
    one with row poses by <= 0.02. Reported with it: the cross-camera ratio with the row poses on the lagged clip (non-discriminating if <= 0.50). (d) is added to the exit condition; I label it post-hoc because I added it after seeing run1.

## 9. Amendment 3 - 2026-12-15 09:37:25 CST, written in answer to Skeptic's round-2 findings on 732f5d7 (/workspace/shared-cache/handoffs/skeptic_findings_732f5d7_7741473.md, #365 items 1-6). POST-MEASUREMENT relative to run1, run2 and the 732f5d7 module runs; no measurement has been run since this text was written.
What the earlier measurements already showed (so nothing below is a prediction): lags recovered with error 0.000 s; same-camera warp ratio 0.0510 with the table and 0.0509 with row poses; cross-camera warp ratio 0.0146 with the table and 0.4495 with row poses; control identity exact.
Skeptic's point (accepted): the checks of 7.2 / section 8 can be passed by a do-nothing table: the recovery bar (+-0.1 s) is wider than every injected lag (<= 0.043 s) and the warp ratios of row poses already sit under 0.50. Nothing here loosens a bar; every change tightens one.
### 9.1 Tightened bars, now INSIDE scripts/rv_pose_synth_check.py (before it is re-run)
- (a) recovery: |table lag - injected lag| <= 0.005 s for every injected camera (was 1 frame period = 0.1 s). 0.005 s is < 1/4 of the smallest injected lag (0.030 s -> 0.0075 s) and is Skeptic's suggested value; it is not fitted to the 0.000 s errors seen. Still required: identified; chained camera's combined CI <= 0.04 s and contains the truth. The GVD ruling's "+-1 frame period" is met a fortiori (0.005 s << 0.1 s).
- (d) cross-camera warp: ratio with the table <= 0.50 AND <= 0.10 x the ratio with the row poses (the "table must beat row poses by a margin" rule, moved from test S3 (>= 5x) into the check itself, and tightened to 10x; 0.10 is Skeptic's suggested value). Labelled post-hoc (as in section 8).
- (b) same-camera warp stays as preregistered (<= 0.50) and stays REPORTED as non-discriminating (0.0510 vs 0.0509); it is not a gate that can separate a table from none. The real gate is (a) + (d).
- Null tables must exit 3 from the runner: --table-kind zero (every injected camera "identified" at lag 0.0, CI (0, 0)) and --table-kind none (the empty table = row poses). A test runs both through main().
### 9.2 Other changes decided here (answers to items 2-4)
- Item 2: compose_chain had the reference's two CI offsets swapped. With fit l = true lag + (ref_est - ref_true) and ref_true in [ref_lo, ref_hi]: lo = fit_lo - (ref_lag - ref_lo), hi = fit_hi + (ref_hi - ref_lag). Tests: asymmetric reference CI (exact bounds) and a real-pipeline test with a perturbed reference estimate.
- Item 3: the stamped lag is a per-row difference of two stamps, not an estimate of a constant. The +-0.02 s / 80 % constancy gate and the CI-width bar are DROPPED for stamped lags (section 7.3's stamped bullet is superseded). Kept: finite values and a count (>= 30 finite stamped lags for that camera); a camera below that falls back to table / row pose. The constancy gate stays for fitted (table) lags.
- Item 4: N26 test: when the reference of a chained camera is not identified the builder must not fit the chained camera at all (no entry in the per-frame fits, reason "reference <ref> not identified", n = 0).
### 9.3 What section 8 is
Section 8 and check (d) are POST-HOC and are NOT independent evidence: row poses already pass its 0.50 bar (0.4495). The order of events rests on file/commit timestamps (run1 08:56:59, section 8 08:57:49, synthetic code committed 09:05:00). The in-check 10x margin of 9.1 is the real gate, and it was added after those runs, which is disclosed here.

## 10. Amendment 4 - 2026-12-15 10:20:22 CST: GVD ruling amendment (10:20 AM CT) supersedes 9.1's bars for the synthetic check
Source (quoted, section "GVD ruling amendment (10:20 AM CT, Dec 15) - non-vacuous synthetic check" at the end of /workspace/shared-cache/handoffs/rv_pose_at_capture_94e5004.md):
"Precondition row (must hold, or the check is INVALID and exits 3): on the synthetic clip, the UNCORRECTED row-pose warp ratio is > 0.50 for every lagged cam. If uncorrected poses already pass, raise the injected lags or the ego speed (preregistered) until they fail.
Injected lags are preregistered and must include at least one >= 3 frame periods and at least one that isn't a whole number of frames.
Recovery bar: |est - true| <= min(0.25 x the smallest nonzero injected lag, 0.5 x the frame period). It has to be tighter than the lags themselves.
Pass: corrected warp <= 0.50 for every lagged cam AND a >= 30% relative drop vs uncorrected; the zero-lag control stays at identity."
### 10.1 DISCLOSURE of what was measured before this text (all of it SUPERSEDED, none of it is evidence for the bars below)
Between 09:37 CST (section 9 commit bba765f) and this commit I ran, under MY bars of 9.1 (recovery 0.005 s, table <= 0.10 x row, injected lags narrow +0.043 / wide -0.031 / narrowB +0.030 at 15 m/s): the module tests (S1-S5 pass), the null-table probe on 732f5d7 (logs/rv_pose/failfirst_round2_null_table_on_732f5d7.log: an all-zero table with a CI that covers the lags passed the check, all_ok=True) and on the working tree (null_table_probe_on_new.log), and mutants3.log. Those runs showed the same numbers as run2 (errors 0.000 s; cross-camera ratio 0.0146 table vs 0.4495 row poses). They are labelled superseded; the mutant run is repeated on the code of this amendment.
### 10.2 The check as of this amendment (all inside scripts/rv_pose_synth_check.py; fixed BEFORE any measurement under it)
- Scene: as 7.2 (analytic textured ground plane, 46 rows, frame period 0.1 s on ego.sim_t, wall jitter seed 20261216) but ego speed 30 m/s (was 15; the amendment's "raise the ego speed"; chosen a priori, not calibrated). Command-line --speed exists only to prove that a too slow scene is NOT JUDGED.
- Injected lags (s): narrow +0.043 (0.43 frame periods: not a whole number), narrowB +0.030 (0.30; chained narrowB <- narrow), wide -0.350 (3.5 frame periods: >= 3 AND not a whole number; negative sign = the frame is NEWER than the row pose). Smallest nonzero |lag| = 0.030 s.
- THE warp used for the precondition and the pass is the CROSS-CAMERA warp (camera X at row j warped into main's view at row j, as in section 8): the same-camera warp of 7.2 cannot satisfy the precondition by construction (a constant lag shifts both frames of a pair; measured 0.0510 vs 0.0509), so it is only REPORTED. This is my reading of the amendment's "warp"; it is stated so GVD can overrule it.
- Precondition: the median cross-camera ratio with the ROW poses (no table) is > 0.50 for EVERY lagged camera, separately. If not: the check is NOT JUDGED, prints "NOT JUDGED" (and none of the words of a verdict), exits 3.
- (a) Recovery bar = min(0.25 x 0.030, 0.5 x 0.1) = 0.0075 s: |table lag - injected lag| <= 0.0075 s for every injected camera, identified; the chained camera's combined CI <= 0.04 s and contains the truth.
- (b) For every lagged camera: cross-camera ratio with the table <= 0.50 AND relative drop vs the row-pose ratio (row - table) / row >= 0.30. (Replaces 9.1's 10x margin with GVD's 30 % drop.)
- (c) Zero-lag control, same scene and speed: every identified lag |lag| <= 0.001 s, and the cross- and same-camera ratio with the table differ from the row-pose ratio by <= 0.02.
- Exit 0 only if precondition, (a), (b), (c) all hold; exit 3 otherwise (NOT JUDGED or NOT MET). The post-hoc (d) of section 8 is folded into (b) and no longer a separate post-hoc condition.
- Tests: an all-zero table (CI covering each injected lag) and a row-pose table both exit 3 with the precondition holding and (a), (b) failing; a too slow scene exits 3 NOT JUDGED; each bar is falsifiable at judge level.
### 10.3 Things that stay as in 9
9.2 (chain CI offsets, stamped validity gate only, N26 test) and 9.3 (section 8 is post-hoc, not independent evidence) stand.

## 11. Amendment 5 - 2026-12-15 10:25:06 CST: the section-10 scene did not satisfy its own precondition; lags changed (allowed by the amendment: "raise the injected lags or the ego speed"); written before the next official run
### 11.1 What happened (official run3, logs/rv_pose/synth/run3.log / run3.json, config of section 10.2: speed 30, narrow +0.043, wide -0.350, narrowB +0.030)
Verdict: NOT JUDGED, exit 3. Precondition failed for narrowB (row-pose cross-camera ratio 0.4527 <= 0.50; narrow 0.645, wide 1.154). Independently, the estimator did NOT recover wide at -0.350 s: it fitted per-frame lags around +0.5 s, CI [0.4785, 0.549] (width 0.071 > 0.04): not identified, lag 0.0 (so the table leaves wide on row poses: it fails safe, it does not apply a wrong lag). narrow +0.043 and narrowB +0.030 were recovered with error 0.000 s. Control: identity.
### 11.2 EXPLORATORY runs after run3 (NOT measurements of the check; logs/rv_pose/synth/explore_e1.log, explore_e2.log; lagged clip + builder only, no control, no judge)
E1 (10 configs, wide lag in {+-0.20, +-0.30, +-0.35} at 15 / 20 / 30 m/s; narrow +0.043, narrowB +0.080): every POSITIVE wide lag (+0.20 ... +0.35, frame older than the row pose) was recovered with identified=True and error <= 1.5 ms at all speeds; every NEGATIVE wide lag (-0.20, -0.30, -0.35: frame newer than the row pose) was NOT identified at any speed. So the estimator, on this rig, recovers a frame that is older by >= 3 frame periods but not one that is newer by >= 2 frame periods. That is a limitation of the estimator (the reference camera's pixels have to project into the shifted camera; with a newer frame the shifted camera is ahead and has little overlap). Small negative lags are recovered (E2: narrow -0.043, narrowB -0.080).
E2 (30 m/s; narrow -0.043, wide +0.350): narrowB +0.080 / -0.080 / +0.060 all recovered; row-pose cross ratios 0.78-0.98 > 0.50 for every camera.
### 11.3 New preregistered scene for the official run (everything else exactly as 10.2)
Speed 30 m/s. Injected lags (s): narrow -0.043 (0.43 frame periods, non-integer, negative), wide +0.350 (3.5 frame periods: >= 3 and non-integer; older frame), narrowB -0.080 (0.8 frame periods; chained via narrow; negative). Smallest nonzero |lag| = 0.043 s, so the recovery bar is min(0.25 x 0.043, 0.5 x 0.1) = 0.01075 s. Precondition, (a), (b), (c) unchanged from 10.2.
Disclosed limitation (goes to the PR body): a large NEWER frame (lag <= -0.2 s) is not recovered; it stays unidentified (row pose) and is not covered by this check. Choosing wide = +0.350 over -0.350 is the consequence of E1, i.e. the scene was adapted after seeing the estimator's behaviour.

## 12. Amendment 6 - confirmation run (run5), written 2026-12-15 BEFORE run5 and before any code for it; GVD ruling (11:02 AM CT, Dec 15), appended at the end of /workspace/shared-cache/handoffs/rv_pose_at_capture_3e2771f.md
GVD ruling (11:02 AM CT, Dec 15), items quoted:
1. "CONFIRMED: the 10:20 bars gate the CROSS-camera warp (cam->main). Same-camera warp is report-only, because a constant lag can't move it."
2. "§11 (new lags, speed 30) is RATIFIED as allowed by the 10:20 amendment (raising lags or speed). But it was chosen after seeing E1/E2, so run4 alone isn't enough. Before you look at any result, prereg a confirmation run (run5) with a fresh seed set and a fresh lag set from the same §11 rules, and commit it. Run5 must pass the same bars. If run5 fails, the row FAILS: no re-tuning."
3. "Large newer-frame lags (<= -0.2 s) not being identified is a documented known limit. Keep a test that pins the fail-safe fallback to row poses, and list it under Risks."
### 12.1 Fresh lag set (not used in run1-4, E1, E2; all earlier values: narrow +-0.043, wide +-0.031 / +-0.20 / +-0.30 / +-0.35, narrowB +-0.030 / +-0.060 / +-0.080)
Speed 30 m/s, 46 rows, chains unchanged (narrow<-main, wide<-main, narrowB<-narrow). Injected lags (s): narrow +0.057 (0.57 frame periods, non-integer), wide +0.325 (3.25 frame periods: >= 3 and non-integer; an older frame), narrowB +0.067 (0.67 frame periods, chained via narrow). Smallest nonzero |lag| = 0.057 s, so the recovery bar is min(0.25 x 0.057, 0.5 x 0.1) = 0.01425 s.
### 12.2 Fresh seed set (earlier seeds: clip wall-clock seed 20261216, bootstrap seed 20261215)
Clip seed 7711025 and bootstrap seed 7711026. Disclosure, read from the code before writing this: the clip seed drives ONLY the wall-clock spacing of the rows (rv_pose_synth.make_rows), and the estimator reads sim_t, so a new clip seed alone would not change the measured images or poses. To make "fresh seed" change the data, the seed also sets ONE per-channel texture phase: p_c = p_c0 + U(0, 2*pi), drawn from default_rng(clip seed) in channel order, for the three sinusoidal texture channels (rv_pose_synth.render). With the default seed the phases stay exactly as before (no change to run1-4 behaviour). The bootstrap seed is the seed of the block bootstrap CI (rv_pose_time).
### 12.3 Bars (unchanged from 10.2 / the 10:20 amendment; judged inside scripts/rv_pose_synth_check.py)
Precondition: uncorrected row-pose cross-camera warp > 0.50 for every lagged camera, else NOT JUDGED, exit 3. (a) recovery within the bar above, chained CI <= 0.04 s and containing the truth. (b) cross-camera warp <= 0.50 AND >= 30 % relative drop vs row poses, every lagged camera. (c) zero-lag control identity. Exit 0 iff all hold.
### 12.4 Procedure and failure rule
Order: this commit is pushed first; then the code to pass seed / lags / bootstrap seed is added (defaults unchanged); then run5 is run ONCE. The result is reported exactly as it comes out. If run5 fails or is NOT JUDGED, the row FAILS: no re-tuning, no re-run, no new amendment.
### 12.5 Result of run5 (recorded after the run; logs/rv_pose/synth/run5.log, run5.json)
Order: prereg 12 committed eff8047 at 11:02:01 CST and pushed; plumbing 9da0f42 at 11:02:42 CST; run5 started 11:02:43 CST, ended 11:02:59 CST, exit 0. One run, no re-run.
Recovery: narrow +0.057 -> 0.057 (err 0.000); wide +0.325 -> 0.32375 (err 0.00125); narrowB +0.067 -> 0.067 (err 0.000); bar 0.01425. All identified.
Cross-camera warp row poses -> table: narrow 0.7705 -> 0.0122 (drop 98.4 %), wide 1.0579 -> 0.1109 (drop 89.5 %), narrowB 0.8780 -> 0.0123 (drop 98.6 %). Precondition holds for all three.
Same-camera warp (report only) 0.1057 -> 0.1044. Control: max |lag| 0, ratio difference 0.
Verdict: ALL CONDITIONS HOLD, exit 0.

## 12a. Disclosure after run5 - written 2026-12-15 AFTER run5 (run5 ended 11:02:59 CST), in answer to Skeptic findings on 3e2771f (/workspace/shared-cache/handoffs/skeptic_findings_3e2771f.md). Post-hoc by definition; nothing here changes run5.
1. run5 was ALREADY RUN before this section and before the steering that asked for a sign-spanning §12a. It is reported as-is and is NOT re-run. Its lag set (narrow +0.057, wide +0.325, narrowB +0.067) is all positive (older frames), the same shape as run4. It therefore CANNOT confirm the ratified row for the sign coverage: the original lag grid (section 6, -0.4..1.0 s; scripts/rv_pose_table.py LAG_LO = -0.4) and the section 10.2 scene (wide -0.350) included newer-frame (negative) lags, and run5 contains no lag in (-0.2, 0) s and no lag <= -0.2 s.
2. run5 status for the row: exit 0, all conditions hold (12.5), but it is evidence for older frames only. Whether a new confirmation run with both signs is needed is GVD's call; I do not start one here.
3. Fail-safe rows: lags <= -0.2 s (newer frame) are listed as fail-safe rows, not as warp-AC rows: pass there means the camera is NOT identified and the row pose is kept (pinned by test S6, wide -0.20 and -0.35 s). They are EXCLUDED FROM THE WARP AC PENDING GVD RULING.
4. Lags in (-0.2, 0) s: recovered in run4 (narrow -0.043, narrowB -0.080) but never in a confirmation run with a fresh seed. Not covered by run5.
5. Synthetic CIs are zero-width (the scene is noise-free; e.g. run5 wide CI [0.3235, 0.324], others [x, x]): the 0.04 s CI-width gate and the CI-contains-truth clause are vacuous on this synthetic check and are REPORT-ONLY there. The CI machinery is exercised by the unit/pipeline tests (f1b-f1d) and by real data (clip015, where the builder exits 3), not by the synthetic check.
6. Fresh seed: the clip seed alone only changes wall-clock spacing, which the estimator ignores; the texture-phase shift (12.2) changes the same three sinusoids, so "fresh" is a phase change of the same texture, not a different texture. Disclosed.
7. The recovery bar depends on the scene's smallest lag (0.01075 s in section 11, 0.01425 s in run5); it is fixed by the GVD formula, not chosen per run, but it is not independent of the lag set.

## 13. Amendment 7 - run5b (newer-frame fail-safe), written 2026-12-15 BEFORE run5b and before any code for it; GVD AC amendment (11:08 AM CT, Dec 15), appended at the end of /workspace/shared-cache/handoffs/rv_pose_at_capture_3e2771f.md
GVD AC amendment (11:08 AM CT, Dec 15), quoted:
- "Graded lag range is now -0.2 s < lag <= 1.0 s. Lags <= -0.2 s are OUT of the graded estimator AC as a documented known limit (Risks section)."
- "Run5 (prereg 12) covers the positive graded range only. That's accepted."
- "Newer-frame lags still need evidence that the fail-safe works. Add a separate prereg (run5b) and commit it before running: fresh seeds, at least 3 lags drawn from [-0.4, -0.2]. Bar: every case falls back to row poses (fallback flag set), and the cross-cam warp is no worse than the row-pose baseline. Any case that applies a wrong estimated lag is a FAIL."
- "Run5 and run5b must both pass. No re-tuning after results."
Section 12a (f2295c5) was written before this amendment and says run5 "cannot confirm the ratified row for the sign coverage". That sentence is SUPERSEDED by the 11:08 amendment: run5 is accepted as covering the positive graded range. The rest of 12a (zero-width synthetic CIs report-only, texture disclosure) stands.
### 13.1 Cases (3 cases, each a separate synthetic clip, 46 rows, speed 30 m/s, chains as before)
Each case injects the newer-frame lag on wide; narrow +0.057 and narrowB +0.067 (the run5 values, graded range) stay on the other cameras.
- case A: wide -0.380 s
- case B: wide -0.270 s
- case C: wide -0.220 s
All three are in [-0.4, -0.2]. None of them was used in run1-5, E1, E2 or S6 (those used -0.20, -0.30, -0.35 and values above -0.2).
### 13.2 Fresh seeds (not 20261216, 20261215, 7711025, 7711026)
Clip seed 8811081 (shifts the texture phases as in 12.2), bootstrap seed 8811082.
### 13.3 Bar (all must hold for every case, else FAIL; exit 0 only if all hold, else exit 3)
For the wide camera of every case:
1. fail-safe flag set: the table says wide identified = false and lag 0.0;
2. fallback to row poses: for every row, CapturePoses.how(wide, j) == "row" and pose(wide, j) is bit-equal to the row pose;
3. cross-camera warp (wide -> main) with the table <= the row-pose baseline for wide (tolerance 1e-9);
4. no wrong applied lag: no row of wide uses a table lag (how == "table"), and the table lag applied to wide is 0.0.
Reported, not graded: the narrow / narrowB results of the same clips, and the CIs (zero-width on this noise-free synthetic scene, report-only).
### 13.4 Procedure
This commit is pushed first; then the runner scripts/rv_pose_failsafe_check.py is added; then run5b is run ONCE. The result is reported exactly as it comes out. No re-tuning, no re-run.
### 13.5 Result of run5b (recorded after the run; logs/rv_pose/synth/run5b.log, run5b.json)
Order: prereg 13 committed edbdd38 at 11:08:40 CST and pushed; runner e241a55 at 11:08:52 CST; run5b started 11:08:58 CST, ended 11:09:25 CST, exit 0. One run, no re-run.
- case A (wide -0.380): wide not identified, lag 0.0 (CI width 0.281 s > 0.04); how row 46/46; pose == row pose 46/46; cross warp table 1.1024 == row poses 1.1024.
- case B (wide -0.270): wide not identified, lag 0.0 (CI width 0.209 s > 0.04); how row 46/46; pose == row pose 46/46; cross warp table 1.1710 == row poses 1.1710.
- case C (wide -0.220): wide not identified, lag 0.0 (CI width 0.327 s > 0.04); how row 46/46; pose == row pose 46/46; cross warp table 1.3956 == row poses 1.3956.
- narrow +0.057 and narrowB +0.067 (report only) identified in all three cases.
Verdict: ALL CONDITIONS HOLD, exit 0. Note: the fail-safe triggered because the CI was wide (0.21-0.33 s), not because the fit was refused for another reason; the fitted per-frame lags were scattered around +0.3..+0.7 s, i.e. wrong, and the CI-width gate kept them out of the table.

## 14. Amendment 8 - N1 coverage gate, written 2026-12-15 BEFORE any code and BEFORE any rerun; GVD ruling (2:05 PM CT, Dec 15): /workspace/shared-cache/handoffs/rv_pose_N1_ruling_1405.md
Ruling items, quoted: (1) "The graded range for newer-than-main lags is defined by TRAVEL, not time: |lag| x speed <= 2.0 m. Older lags keep the 11:08 range. Disclose it in Risks as a post-hoc narrowing, caused by a physical coverage limit." (2) "a NaN residual must never enter the argmin (NaN aliasing to +0.5 s is a bug, coverage limit or not). Add an explicit coverage gate: when the in-image reference pixel count falls below a pinned minimum, fall back to row poses with the flag set. Don't rely on the CI-width and near-fit gates to catch it by accident." (3) "Tests: fail-first on 30 m/s at -0.10 s, which must fall back with the flag set and never apply a lag; 10 m/s at -0.19 s must still recover. Prereg the gate constant before any rerun. Rerun run5 and run5b on the new head with no re-tuning; both must still pass." (4) "Option 2 (a bidirectional or adaptive-window estimator) becomes a follow-up task after #365 lands."
### 14.1 Graded range (post-hoc narrowing, disclosed)
Newer lags (lag < 0) are graded iff |lag| x ego speed <= 2.0 m AND lag > -0.2 s (the 11:08 fail-safe rule at -0.2 s is unchanged). Older lags (lag >= 0) keep the 11:08 range (<= 1.0 s). At 30 m/s the graded newer range is lag >= -0.0667 s; at 10 m/s it is lag > -0.2 s. A newer lag outside it is ungraded: pass = the camera is not identified, lag 0.0, row poses kept, flag set. The narrowing is post-hoc: it follows the N1 trace (logs/rv_pose/trace_N1_*.log), in which the reference pixels leave the target image once the ego has travelled about 2 m between the two capture instants.
### 14.2 Pinned constants (chosen after the N1 trace; disclosed as such)
- MIN_COVER_PX = 100: the in-image, depth-consistent reference pixel count a candidate lag needs to be scored (the existing min_px, now a pinned module constant used by the builder). Justification from logs/rv_pose/trace_N1_counts.log (row 20, 30 m/s): 1832 px at candidate 0.00, 335 px at -0.05 (a covered, graded candidate that recovers the true lag exactly), 0 px at -0.10 and below; 100 is 3x under the lowest covered count in the trace and leaves a 0 -> 335 gap, so it never rejects a candidate the graded range needs. Candidates below it are EXCLUDED (never scored): the argmin runs on an explicit coverage mask, not on NaN.
- DECISIVE_FRAC = 0.25. A pixel count alone says which candidates are scored, not whether the true lag lies among them. When the newer side of the search window is truncated (any candidate with lag < 0 is below MIN_COVER_PX), the true lag may sit in the uncovered part, so the covered-curve minimum is accepted only if it is a decisive match: residual at the minimum <= DECISIVE_FRAC x the median residual of the covered candidates. Else the frame falls back (not fitted, flag: coverage gate). Justification from logs/rv_pose/trace_N1_curves.log (row 20): fits at a covered true lag have minimum / median = 0.23/40.97 = 0.006 (-0.05) and 0.38/29.53 = 0.013 (+0.10); the aliased minimum for a true lag of -0.10 is 28.99/42.61 = 0.68. 0.25 lies between the two clusters by a factor of 19 on the good side and 2.7 on the bad side. This constant was chosen after seeing the trace.
- A camera whose frames are rejected by the coverage gate is not identified: reason starts with "coverage gate" (the flag), lag 0.0, row poses. The existing CI-width (0.04 s), near-fit (80 % within +-0.02 s), n >= 30 and chain gates are NOT changed or weakened.
### 14.3 Procedure
This commit is pushed first; then fail-first tests (30 m/s -0.10 s falls back with the flag set and applies no lag; 10 m/s -0.19 s recovers within 0.01425 s) are written and run on 971b8d1; then the code fix; then run5 and run5b are rerun ONCE each with unchanged seeds, lags and bars (run5: seeds 7711025/7711026, narrow +0.057, wide +0.325, narrowB +0.067; run5b: seeds 8811081/8811082, wide -0.380 / -0.270 / -0.220; wide at 30 m/s is ungraded by 14.1 so each case's pass bar is the fail-safe one of 13.3). No re-tuning: if a rerun fails, the row fails.
### 14.4 F5(c) adjustment allowed by the ruling
F5(c) ("narrow at -0.19 s is graded") is true only below 2 m of travel: at 30 m/s -0.19 s is 5.7 m, so it is ungraded. F5(c) is changed to the travel definition (narrow -0.06 s = 1.8 m graded and recovered at 30 m/s; narrow -0.19 s ungraded at 30 m/s and graded at 10 m/s). No bar is changed.

## 15. Amendment 9 - N1: DECISIVE_FRAC (14.2) WITHDRAWN before any gated rerun; replaced by a coverage-neighbourhood gate. Written 2026-12-15 BEFORE the code that implements it and BEFORE the run5/run5b reruns.
What happened (disclosure): after prereg 14 I wrote the fail-first tests (logs/rv_pose/N1_failfirst_971b8d1.log: F6 and F8 fail on 971b8d1, F7 passes), then implemented 14.2 as written (DECISIVE_FRAC = 0.25). Running the test file on that code: F1-F3 passed (F1 executes the run5b runner on its three cases, a development run under DECISIVE_FRAC = 0.25, NOT the official rerun), then F4 failed: narrowB at +0.067 (chained on narrow at -0.057) lost 18 of 46 frames to the gate (n_frames 28 < 30), because a TRUE minimum of a chained camera has min/median up to 0.39 (0.53 in run5/run5b scenes), not the 0.006-0.013 seen in the single-row trace. Measured per-frame, logs/rv_pose/N1_ratio_probe2.log and N1_ratio_probe3.log: true minima 0.05-0.53, aliased minima (30 m/s, narrow -0.10) 0.31-0.78, so no residual-ratio threshold separates them. DECISIVE_FRAC is therefore withdrawn (it is not in the shipped code); it is not tuned to a new value. Its justification in 14.2 (two rows of one camera) was too thin; the ratio evidence above is the reason.
### 15.1 Replacement rule (pinned now; the constants are fixed here and are not touched after the reruns)
- MIN_COVER_PX = 100 (unchanged from 14.2): candidates below it are excluded from the argmin (explicit coverage mask).
- COVER_RADIUS_S = 0.005 s (= the first refine step, LAG_STEP/10): a fitted lag is accepted only if the candidates at fit - COVER_RADIUS_S and fit + COVER_RADIUS_S are both covered ("the true-lag neighbourhood can be covered"). A minimum that sits on the coverage edge, with the uncovered side next to it, is a coverage-edge artefact and is rejected: the frame falls back, per-frame reason "coverage gate". Justification, from logs/rv_pose/trace_N1_sweep.log and trace_N1_counts.log (30 m/s): the covered newer edge is at about -0.0725 s (2.2 m); the aliased fits of true lags -0.08 .. -0.20 cluster at -0.0685 .. -0.0725, i.e. on that edge; true -0.0667 s (2.0 m, the limit of 14.1) still has its +-0.005 neighbourhood covered, true -0.07 s (2.1 m) does not. So the rule reproduces the 2.0 m travel limit of 14.1 from the pixel-count mask instead of adding a second parameter.
- Camera-level flag: a camera that is not identified, with more than half of its frames either rejected by the coverage gate or having an uncovered newer side (any candidate with lag < 0 below MIN_COVER_PX), carries reason "coverage gate: ..." (lag 0.0, row poses kept). Reason: with an uncovered newer side the estimator cannot exclude a newer-than-2 m lag; the existing CI-width (0.04 s), near-fit (80 % within +-0.02 s), n >= 30 and chain gates still decide identification and are unchanged. The flag does not make an identified camera fall back.
- Known gap, stated in advance: an alias that is interior (e.g. 0.5 s) is not rejected per frame by this rule; the CI-width and near-fit gates reject the camera, and the camera-level flag names the cause. A bidirectional estimator is the follow-up (ruling item 4).
### 15.2 Reruns
Procedure of 14.3 unchanged: after this amendment is pushed and the code is in, run5 and run5b are run once each with the unchanged seeds, lags and bars; a failure is a failure.

### 15.3 Results of the N1 reruns (recorded after the runs; nothing was re-run or re-tuned)
Code head for both runs: 77c5cb6 (committed 14:22:35 CST, prereg 14 at 14:06:48 and prereg 15 at 14:14:08 are both earlier). Each run once, unchanged seeds, lags and bars of 12.x / 13.x.
- run5 (started 14:22:37 CST; logs/rv_pose/synth/run5_n1rerun.log, .json): exit 0, "SYNTH CHECK: ALL CONDITIONS HOLD". Recovery narrow +0.057 -> 0.057 (err 0.0), wide +0.325 -> 0.32375 (err 0.00125), narrowB +0.067 -> 0.067 (err 0.0), bar 0.01425. Cross-camera warp row poses -> table: narrow 0.7705 -> 0.0122, wide 1.0579 -> 0.1109, narrowB 0.8780 -> 0.0123. Control identity holds. Same numbers as the original run5.
- run5b (started 14:22:53 CST; logs/rv_pose/synth/run5b_n1rerun.log, .json): exit 0, "RUN5B: ALL CONDITIONS HOLD". Cases A/B/C (wide -0.380 / -0.270 / -0.220): wide not identified, lag 0.0, all 46 rows on row poses, cross warp table == row poses, narrow +0.057 and narrowB +0.067 recovered exactly. Wide's reason now carries the coverage flag ("coverage gate: ... was: CI width ...").

## 16. Amendment 10 - interior alias on a periodic texture (Skeptic finding 5, pending Major). Written 2026-12-16 BEFORE the fix code and BEFORE any gated rerun.
Disclosure: BEFORE this amendment I ran targeted probes (not gated runs) on a stripes scene (period 12 m, 30 m/s) built from the existing synth helpers, logs/rv_pose/trace_stripes_probe1.log, probe2, probe3, stats, secondmin, swapped, reverse, reverse_resid, flag_counts. They show a WRONG APPLIED LAG: stripes, narrow injected -0.10 s -> identified, applied +0.2967 s; -0.15 s -> +0.2470 s; -0.19 s -> +0.2070 s; -0.20 s -> +0.1970 s; wide and narrowB the same (+0.2967 / +0.2470 at -0.10 / -0.15). The per-frame fits are the alias at true lag + 0.4 s (12 m / 30 m/s), consistent across frames (CI width about 0.006 s), interior, so the coverage-neighbourhood gate does not reject them and the CI-width / near-fit gates accept them. On the repo texture the same lags are not identified. So Skeptic finding 5 is CONFIRMED. The rule below was chosen after seeing these probes; it is not blind. The probes are the evidence for the defect, not for the fix.
### 16.1 Rule (fixed now; no constant is tuned)
Reverse-direction check. The coverage limit is one-sided: with the reference frame of the pair as the image whose pixels are reprojected, a target frame that is NEWER than the reference leaves the reference image, but the opposite direction does not. So the same pair is also fitted with the roles swapped: the target camera's frame is the reference and the lag of the reference camera is searched (its pose varied, the target camera at its row pose). The lag of the target camera is minus that fit. The reverse fit uses the SAME fit_lag with the same coverage mask, coverage-neighbourhood gate, 60 % coverage, edge and contrast checks, and the same camera-level gates (n >= 30, CI width <= 0.04 s, near-fit 80 % within +-0.02 s). No new constant.
Trigger: only when the forward fit identified the camera AND the newer side of the forward search was uncovered (a candidate with lag < 0 below MIN_COVER_PX) in more than half of its frames. Otherwise nothing changes (older lags whose newer side is covered, slow scenes).
Decision, when triggered:
- reverse identified AND |forward lag - reverse-implied lag| <= 0.04 s (the existing CI-width bar): keep the forward result.
- reverse identified AND they disagree by more than 0.04 s: the forward lag is not confirmed; the camera is NOT identified, lag 0.0, row poses kept, reason "coverage gate: reverse-direction check: ..." (fallback with the flag).
- reverse NOT identified: the reverse direction gives no confirmation; the camera is NOT identified, lag 0.0, row poses kept, reason "coverage gate: reverse-direction check: not confirmed: ..." (fallback with the flag). Fail-safe direction: an unconfirmed lag is not applied.
Known consequences, stated in advance: a true OLDER lag whose newer side is uncovered is kept only if the reverse fit confirms it. On the repo texture the reverse fit of an older lag is often not identified (probe: repo narrow +0.10 reverse n 18 < 30; +0.325 reverse CI width 0.193 s), so such a camera falls back instead of being corrected. That is a loss of correction, not a wrong lag; run5 (narrow +0.057, wide +0.325, narrowB +0.067) and run5b are rerun to see whether the preregistered scenes keep their result. Chained cameras: the reverse fit is relative to the reference camera; it is compared with the forward fit before the chain composition (both relative to the reference camera).
### 16.2 Reruns
After the code is committed, run5 and run5b are rerun ONCE each with unchanged seeds, lags and bars. If a rerun fails, the row fails: no re-tuning, no rerun.

## 16a. Amendment 11 - prereg 16.1 revised after DEVELOPMENT runs, BEFORE the official reruns. Written 2026-12-16.
Disclosure: after prereg 16 (a5e32f5) I implemented 16.1 and ran development checks (not gated reruns). Two findings:
1. Chained camera: with the target camera placed at lag 0 the reverse fit returned the lag vs main (+0.067), not the lag relative to its reference (+0.010). Placement corrected: the target camera is placed at its reference camera's corrected lag, so the reverse fit is relative to the reference, like the forward fit. (Development check, repo run5 scene: narrowB then agrees, +0.0670.)
2. The clause "reverse NOT identified -> fallback" breaks the preregistered scenes: repo run5 wide +0.325 (reverse CI width 0.219 s) and the run5b-style scene narrowB +0.067 chained on narrow -0.057 (reverse CI width 0.119 s) fell back although their forward fits were correct. Revised clause: if the reverse fit is NOT identified, the reverse direction gives no evidence either way and the forward result is KEPT unchanged. The check only vetoes when the reverse fit IS identified and disagrees with the forward fit by more than 0.04 s. Consequence, stated in advance: an interior alias whose reverse fit is not identified is still applied; the check is evidence against a wrong lag only when the reverse direction is itself identifiable. No constant changes. COVER_RADIUS_S and MIN_COVER_PX unchanged.
The official run5 and run5b reruns happen after this amendment and the code commit, once each, unchanged seeds, lags and bars.

## 16b. Amendment 12 - POST-HOC fail-safe: reverse fit not identified -> fallback. Written 2026-12-16 BEFORE any code change and BEFORE any scored run.
POST-HOC: written after the stripes probes and after the development runs of prereg 16/16a, on GVD's ruling of 2026-12-16 6:30 AM CST: /workspace/shared-cache/handoffs/rv_pose_prereg16_ruling.md.
Ruling, quoted: section 1 "Ratify 16/16a? YES, but only as a POST-HOC fail-safe veto" with conditions (a) "The veto may only remove an applied lag. It never adds, changes, or re-picks one. Add a test that asserts this for every camera in every run: final lag in {forward lag, 0/row}." (b) "Label it POST-HOC (written after the stripes probes) in the code comment, the prereg file, and the PR body." (c) "It adds no new tunable. 0.04 s is the existing prereg-15 tolerance; if it isn't, say where it comes from." (d) "Its dev-run recoveries count as dev evidence only and are not a judged improvement." Section 2: "when the newer side is mostly uncovered AND the reverse fit is unidentified, fall back to row poses." "Accepted cost: run5 wide (+0.325) and narrowB (+0.067) lose their recoveries. The AC changes from "recover X" to "never apply a lag that the reverse check can't confirm in the low-cover regime; recoveries elsewhere as measured"."
### 16b.1 Rule
Trigger unchanged: the forward fit identified the camera AND the newer side of the forward search was uncovered in more than half of its frames (low-cover regime).
- reverse fit identified AND |forward - reverse| <= 0.04 s: keep the forward result (unchanged).
- reverse fit identified AND they disagree by more than 0.04 s: fallback to row poses, flag set (unchanged).
- reverse fit NOT identified: fallback to row poses, lag 0.0, not identified, flag set; the reason names it: "coverage gate: reverse-direction check: not confirmed (reverse fit not identified: ...)". This restores the prereg 16 clause that 16a relaxed. POST-HOC fail-safe veto: its only output is the fallback.
The veto only removes an applied lag. It never adds, changes or re-picks one.
### 16b.2 Where 0.04 s comes from
It is the existing CI-width identification tolerance MAX_CI_WIDTH_S = 0.04 s, python/viz/rv_pose_time.py line 32 ("MIN_FRAMES, MAX_CI_WIDTH_S, BOOT_BLOCK, BOOT_B, BOOT_SEED = 30, 0.04, ..."), used by fit_camera_lag and by the table validation (line 174). It predates prereg 15 (prereg section 2: "Identified iff n_frames >= 30 AND CI width <= 0.04 s"). Prereg 15 did not introduce it; the ruling calls it "the existing prereg-15 tolerance". Honest statement: it is the existing CI-width tolerance, not a prereg-15 invention, and it is not a new tunable.
### 16b.3 AC change and accepted loss
AC (quoted from the ruling): "never apply a lag that the reverse check can't confirm in the low-cover regime; recoveries elsewhere as measured".
Accepted loss: run5 wide (+0.325) and narrowB (+0.067) lose their recoveries (they fall back to row poses). Expected honest recovery count for run5: narrow +0.057 recovered; wide and narrowB not recovered (fallback, no wrong lag). run5b: the wide fail-safe cases unchanged; narrow +0.057 and narrowB +0.067 are reported as measured (narrowB may also be lost if its reverse fit is not identified; report as it comes out). No other bar is loosened: recovery bar 0.01425 s, cross-warp 0.50 / 30 %, CI width 0.04 s, near-fit 80 % within 0.02 s, COVER_RADIUS_S 0.005, MIN_COVER_PX 100 unchanged.
### 16b.4 Procedure
This commit is pushed first; then tests (veto-only property test; 16b fail-safe test on stripes) are written and run on 8d6223d; then the code change; then run5 and run5b are rerun ONCE each with unchanged seeds, lags and bars, and the stripes trace is rerun. If a rerun fails a bar other than the accepted loss, the row fails: no re-tuning.

## Next prereg (note only, docs-only; GVD margin ruling 2026-12-16 9:05 AM CST, condition c)
Appended 2026-12-16. This note changes no scored rule, constant, bar or AC of this PR, and triggers no rerun.
- Future item: decouple coverage enforcement from travel range. Today the graded range of newer lags is DEFINED by travel (|lag| x speed <= 2.0 m, prereg 14.4) but ENFORCED by coverage (the coverage-neighbourhood gate, prereg 15.1). The two coincide only on the scored scene: at true lag -0.0667 s the coverage-neighbourhood margin is 0.0008 s (neighbourhood edge -0.0717 s vs deepest coverage edge -0.0725 s). A future prereg should make the enforced boundary follow the travel definition itself, or state the range in coverage terms, and score it on scenes other than this one.
- The carried margin disclosure is accepted for #365 by the ruling above (Risk 2 stays disclosed; no generalization beyond the scored scenes). No COVER_* rerun and no tuning in this PR.
