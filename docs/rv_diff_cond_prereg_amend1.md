# rv-diff-cond prereg amendment 1: opt-in memory fill (Tracer)

Written BEFORE merging 62363f0 (#369) and BEFORE any memory-path code, test or measurement. Base: gvd/rv-diff-cond @ d82cd04.
GVD ruling: reuse Breaker's #369 BevMemory (rv_bev_densify.BevMemory / densify(memory=, t_now=)); no second memory path.
Decisions below are frozen; anything decided after a number is seen is labelled "post-measurement" in the handoff.

## Decisions
- M-D1 opt-in. The memory path is behind a flag: export_pair(..., memory_ticks=0) / CLI --memory-fill (+ --memory-warmup N, default 12).
  Default OFF = current behaviour. Flag-off output must be byte-identical to the d82cd04 (pre-merge) output for the same pair.
- M-D2 memory = rv_bev_densify.BevMemory (62363f0, defaults: 0.2 m cell, 0.2 m height bin, 10 s max age, 4 M voxel cap). Per pair
  (clip, cam, row i) a FRESH memory is ingested with ticks max(0, i-W) .. i-1 in ascending order (W = 12 = rv_far_preview.MEMORY_WARMUP_TICKS,
  the preview default; never tick i itself), each tick gathered with the pair's target camera held out (held_out ctx + clip.held_out),
  then densify(memory=mem, t_now=clip.t[i], held_out_source=RIG index of the target). W is NOT tuned.
- M-D3 depth stays planar camera z (DEPTH_KIND = planar_z): memory points enter the same z-buffer as camera points and fills, nearest wins.
  Memory splat footprint = #369's mem_foot. Depth range / fp16 packing unchanged ({0} U [0.5, 200]).
- M-D4 dynamic cells never come from memory (inherited from #369: dynamic-labelled points never ingested, voxels in the 3x3 of a dynamic cell
  erased / not stored, not drawn in a cell a camera sees now or within the 3x3 of a dynamic cell). Re-checked here on the export output:
  every memory-drawn point has a non-dynamic label and no cell within the 3x3 of a dynamic cell. NOTE clip015 sem is all zeros
  ('unknown'), so on clip015 every point counts as static and this rule cannot be exercised on real data (synthetic test + clip000 only).
- M-D5 BEV with memory: memory-drawn cells are added to the BEV lookup table (cell top = max z of its drawn memory points, rgb = their mean);
  BEV is NOT part of the coverage bar.
- M-D6 the target camera never enters memory (gather skips it at every warm-up tick; BevMemory.held_out_source second wall).

## ACs (judged; bars fixed now)
- M1 coverage (the bar). Frames = the 80 clip015 pairs of the existing export = every pair in /workspace/rv_cond_cache/val
  (split v2 val, cams pillarL + pillarR, rows 2 .. 202, one pair per (cam,row) listed in the split sha b6771fd8). Per pair:
  cov = count(exported depth > 0) / (256*256) on the flag-ON export. Statistic = median over the 80 pairs (np.median; mean of the two
  middle values). Bar: median cov >= 0.40. Indicative only (clip015 is the tuned-on val clip; the v2 holdout split is empty).
  Reported next to it: the same median on the flag-OFF export of the same 80 pairs re-run in the same run (before), min / p10 / p25 / p75 /
  p90 / max, per-cam medians, and per pair: depth px from camera / memory / fill / none (source trace). The 92 clip000 train pairs are
  exported flag-on too and reported the same way, no bar. If the bar looks unreachable I still measure once and report the miss as a miss.
- M2 flag-off identity: flag off, the packed arrays (depth, bev, geo) of every pair of a >= 8-pair real sample (mixed clips / cams) have the
  same sha256 as the d82cd04 cache arrays, and a synthetic fixture matches a golden hash taken from the d82cd04 code. Any difference = FAIL.
- M3 planar z: for memory-drawn points in the synthetic fixture the stored depth == the point's camera-frame z (fp16 rel 1e-3); real run: all
  depth in {0} U [0.5, 200], and memory depth px count > 0.
- M4 no dynamic from memory: synthetic (a car-labelled voxel, and voxels in its 3x3, are never drawn into depth / BEV) + real clip000
  (every mem_label of the drawn points is non-dynamic; none in the 3x3 of a dynamic cell of that tick).
- M5 held-out with memory: synthetic clip, flag on: perturbing / deleting every file of the target camera (all warm-up rows included) leaves the
  arrays byte-identical (non-vacuous: a source change differs); real: 0/80 + 0/92 guard trips, source_cams == pair source_cams.
- M6 peak RSS of the export process <= 3 GB (ru_maxrss). Wall time per pair reported (box load recorded), no bar.
- M7 A1 / A2 / A3 (shape, range, geo == consumer formula) re-pass on every flag-on file.

## Not judged
Whether the LoRA improves; memory age sensitivity (any W other than 12 is exploratory and labelled "post-measurement"); BEV coverage.
