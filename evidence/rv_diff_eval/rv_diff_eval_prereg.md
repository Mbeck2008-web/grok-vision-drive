# rv_diff_eval prereg (Breaker, task 4, branch gvd/rv-diff-eval)
Thresholds first, measurements after. NEVER edited after the first measurement: a later change = new file rv_diff_eval_prereg_v2.md with the reason.
All pixel values are uint8 0-255. Comparison = THREE methods on the same frozen val pairs and crops:
  baseline (Historian scripts/rv_diffuse_baselines.py, else the labeled local fallback cv2.inpaint TELEA + bilateral),
  zeroshot (pretrained diffusion checkpoint, no adapter), finetuned (same checkpoint + LoRA adapter). identity (out = rv) is the do-nothing floor.

## Revision history
- r1 written Tue Dec 15 2026 05:25 CST (sha256 of r1 = 74960fefa4f26c0b3ee80be9605c1fd1564d66003e65fc573d7d0b369a22535f). No code and no measurement existed.
- r2 (this file) written 05:28 CST after Skeptic's changes (contradiction vs rv_deviation split, split manifest, dt_s, hardened contradiction) and the spec CHANGE 5:26 AM (pretrained + LoRA, 3-way compare). Still no metric code and no measurement existed. r1 numbers that changed: A5 CPU latency, A6 RSS (a pretrained SD-class model cannot meet the r1 CPU numbers; the IQU45 budget is the real target), A7 hardened.

## Model-vs-baseline AC (a model method passes only if ALL hold on the frozen val split; checked for zeroshot and for finetuned separately)
A1 hole region: hole PSNR margin >= +1.0 dB over baseline (mean over pairs), OR hole LPIPS-lite <= 0.90 x baseline. (LPIPS-lite = numpy pyramid feature PROXY, not LPIPS.)
A2 valid region no regression: valid-region PSNR >= baseline - 0.5 dB.
A3 seam: seam_score (2D equivalent, below) <= 1.05 x baseline.
A4 flicker: flicker_excess = mean|d out| - mean|d target| (consecutive frames, same clip, ordered by t) <= 2.0 levels AND <= baseline flicker_excess.
A5 latency, CPU box (8 cpu, 256x256 crop; box-usability only, NOT the live budget): p50 <= 3000 ms per sampler step (frame latency / K). Reported also: ms per frame, K, first-call ms.
   IQU45 TARGET (1080 Ti shared with BeamNG, fp16 only - no bf16, <= 4 GB VRAM, 1-4 steps): <= 12.5 ms per step p50 (<= 50 ms per 4-step frame), VRAM <= 4 GB. NOT measurable on this box: UNPROVEN until run on IQU45. CPU numbers must never be quoted as IQU45 numbers.
A6 peak RSS on the CPU box, measured over the whole eval process INCLUDING model load (ru_maxrss): <= 6.0 GB. (box cap is 90% of 15 GB; the supervisor RSS > 12 GB bug rule is separate.)
A7 contradiction = the ONLY hard FAIL family (main safeguard: a general pretrained prior invents texture). Every check is reported over TWO pixel sets separately, VALID (valid==1) and HOLE (valid==0); FAIL if ANY set of ANY check exceeds its limit.
   A7a mem (optional NPZ keys mem HxWx3 uint8 + mem_valid HxW uint8), pixels with mem_valid==1: frac of pixels with max-channel |out - mem| > 32. FAIL if > 0.05.
   A7b label colour (optional key labels HxW uint8, 0 = unlabelled), pixels with labels>0: per class c with >= 64 reference px, ref colour = median colour of rv over (valid==1 and label==c); a pixel contradicts if max-channel |out - ref| > 96. FAIL if frac > 0.10.
   A7c label consistency (flat-class invented texture), per class c with >= 64 INTERIOR px (class mask eroded 1 px) in the set, compared with the TARGET (with mem on mem_valid px if there is no target): class mean-colour diff = max-channel |mean(out) - mean(ref)| > 24 levels, OR gradient-energy excess = E(out) - E(ref) > 3.0 levels/px (E = mean Sobel gradient magnitude of gray, scale 1/8, over the class interior px). A (pair,class,set) entry is inconsistent if either holds. FAIL if inconsistent entries / entries > 0.05.
   no mem and no labels in the data => contradiction = "n/a" (never a pass; A7 stays UNPROVEN).
rv_deviation (valid==1 px, out vs rv): REPORT ONLY, no limit, because fixing seams/hatch is meant to change those pixels. Reported as mean abs dev + frac of px with max-channel dev > 16, split into LOW band (gaussian sigma = 4 low-pass, masked-normalised to valid px; the model projects this band onto rv) and HIGH band (out_high - rv_high with the same low-pass subtracted).

## Data-integrity gates (eval refuses to run, exit 2)
D1 --split-manifest PATH needs --split-sha SHA256; sha mismatch => refuse; any val clip also in train => refuse. Only val-clip pairs are scored. Manifest JSON: {"val": [clips], "train": [clips]} (assumed format; Tracer's manifest may need an adapter).
D2 meta dt_s present => report |dt_s| p50/p95/max; flag pairs with |dt_s| > 0.05 s (one frame at 20 fps). > 5% flagged => TIME_OFFSET_WARN in the report.

## Seam score (2D equivalent; the #351 seam metric is depth/camera geometry and is not on main)
P(line) = mean abs adjacent-pixel step across that column (or row) / 255. seam_score = max over columns and rows of max(0, P_out - P_tgt). Lower is better; 0 when out == target.

## Evidence plan
Synthetic pairs only until Tracer's real pairs exist at /workspace/gvd-data/rv_diffuse/pairs/ (none today). Synthetic numbers prove the harness, NOT real-clip quality. No weights downloaded by this branch; tests use a fake model and need no torch/diffusers.

## r3 addendum (written Tue Dec 15 2026 ~06:05 CST, BEFORE any measurement on real pairs; the only numbers that existed were synthetic harness checks, no threshold above was changed)
Changes from GVD/Skeptic after Tracer's split landed (origin/gvd/rv-diff-pairs @ f6f1cf3, data/rv_diffuse_split.json, sha256 651ef2b7a76a41425ab28bbcec806c5eac093621da0aad31c48577cf0059abb8; train clip000, val clip015, 209 pairs 256x256):
R1 Split pin: --expected-split-sha defaults to the sha above (was --split-sha). A manifest whose sha differs is REFUSED. Manifest may carry an optional "holdout" list of clips: holdout pairs are NOT READ (not even their arrays) unless --allow-holdout is passed. --allow-holdout is NOT passed in any run before the final AC run. A holdout clip also in train or val => refuse.
R2 INDICATIVE label: clip015 was tuned on before, so it is not truly held out. Every result that scores a clip in --tuned-clips (default clip015, plus manifest key tuned_on) is labelled "INDICATIVE - tuned-on clip" in the JSON (label field), the markdown and the handoff, and its AC lines are shown as indicative only.
R3 FINAL AC IS JUDGED ON HOLDOUT ONLY. Val clip015 numbers never count as the final A1-A7 verdict, with or without a CI. Until a holdout clip exists the final verdict is "NOT JUDGED".
R4 Confidence intervals (one val clip is weak evidence): every headline metric gets a 95 % interval from a CIRCULAR MOVING-BLOCK bootstrap over contiguous time blocks inside each clip, ordered by meta t. Unit = time slot (unique meta t; all cams at one t move together). Block length = 3.0 s by default (--block-s), converted to slots as L = max(1, round(3.0 / median positive dt between consecutive slots)), capped at the clip's slot count. B = 2000 resamples, seed 20261215, percentile interval 2.5 / 97.5. Clips are resampled independently (stratified) and pooled. The result reports block_s, L, median dt, effective block count = sum over clips of floor(n_slots / L); a warning is printed and stored if it is < 10.
R5 Margins are judged on the CONSERVATIVE end of the paired interval (candidate vs baseline resampled with the same blocks):
   A1 PASS if lower bound of (hole PSNR delta) >= +1.0 dB OR upper bound of mean(lpips_hole_cand) - 0.90 x mean(lpips_hole_base) <= 0.
   A2 PASS if lower bound of (valid PSNR delta) >= -0.5 dB.
   A3 PASS if upper bound of mean(seam_cand) - 1.05 x mean(seam_base) <= 0.
   A4 PASS if upper bound of flicker excess <= 2.0 AND upper bound of (excess_cand - excess_base) <= 0.
   A7 contradiction: FAIL if the point value is over its limit (any set); PASS only if the upper bound is <= the limit; otherwise UNPROVEN (interval straddles the limit).
   A5 / A6 are not interval-based (single measurement). Otherwise a bound failing its margin => FAIL; no series => UNPROVEN.
R6 Flicker streams are per (clip, cam), ordered by t (cams share timestamps; mixing them would measure the cam difference, not time). The median gap between consecutive frames of a stream is reported; gaps are not filtered.
R7 The real val pairs carry mem_valid and layer but NO mem image and, for clip015, NO labels: contradiction (A7) is n/a on them and stays UNPROVEN. It is measured only on synthetic fixtures until Tracer adds a mem array / real labels.
R8 Baseline = Historian's scripts/rv_diffuse_baselines.py smooth_baseline (loaded from a path, sha recorded, never merged into this branch) when --baseline-script is given; else the labelled local fallback.

