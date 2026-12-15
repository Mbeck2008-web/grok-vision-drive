# rv-diff-cond prereg (Tracer, gvd/rv-diff-cond, written before any code, test run or measurement)

Task: GVD 2026-12-15 9:29 AM CST. Export the 3-D conditioning the #368 LoRA reads (7-ch geo conv_in) for every split-v2 pair
(172 pairs, data/rv_diffuse_split_v2.json sha256 b6771fd898cd4ef74f5b3f33a9aed8a0e5e70592def09d4e2b24df658a13368a).
Base: gvd/rv-3d-densify @ 28eefc5 (#369). Review / Reality-View only: nothing here is a driving-model input; no safety-path import.

## Contract read from the consumer (read-only, origin/gvd/rv-diff-lora @ 5e10cb6, gvd/rv_diffuse/geometry.py + data.py)
- pair keys the loader reads: depth (HxW float, metres; <= 0 or non-finite = no point) and bev (HxWx4 float: [height m rel. ego
  ground (NaN = unknown), r, g, b 0..255]). geo_planes(depth, bev) -> HxWx7: 0 log-depth log(d/0.5)/log(200/0.5) clip [0,1] (0 where
  invalid); 1 depth valid; 2 height/4 clip [-1,1] (0 where unknown); 3-5 rgb/127.5-1 (0 where unknown); 6 bev valid.
- The cache writes depth + bev under exactly those key names (so a join onto a pair is a key merge) and ALSO geo (the 7 planes,
  same formula, vendored with the 5e10cb6 sha in a comment) so the conv_in input can be read without the LoRA branch.

## Decisions (made now, before any number)
- D1 Depth = planar camera-z of the nearest fused source-camera point (same quantity as SplatRender.depth_m, the fused render the
  pair rv came from). geometry.py's docstring says "metres along the ray"; its own synthetic generator is planar (1/(row-horizon)).
  Chosen: planar z, recorded as meta depth_kind = "planar_z". Flagged to GVD as an open contract question.
- D2 Footprint: depth is z-buffered with the same square-splat radius rule as rv_far_view.render_splats
  (r = clip(floor(fy*foot/z/2 + 0.25), 0, RV_FAR_MAX_SPLAT_RADIUS_PX)), computed directly on the OUTPUT grid: the target camera's
  intrinsics are cropped by the pair's meta crop and scaled to the pair size (no resize of a depth map, so no interpolation across
  depth edges). Written in my own chunked z-buffer (bounded memory), not by calling render_splats.
- D3 Valid depth: 0.5 <= d <= 200 m is kept as is; d > 200 is clipped to 200; d < 0.5 is clipped to 0.5 (geometry clips the plane
  the same way); no point -> 0. fp16 storage.
- D4 Pose: the target camera's static extrinsic at the pair row's recorded ego pose, i.e. the pose the pair's rv and target used.
  #365 (pose-at-capture table, 732f5d7) is NOT in this base; on clip015 its table is the identity for the front cams and n/a for
  the pillars (handoff rv_pose_at_capture_94e5004.md), so the row pose is what the table would give. Documented; not imported.
- D5 Fused points = rv_far_preview.gather() at the pair row with the target camera removed from RIG (same held-out mechanism as the
  pair builder) and any read of a target-camera file raising. Stateless per pair: no world memory (memory would need a replay
  warm-up and only feeds the BEV in densify, never new depth). Disclosed as a limitation.
- D6 BEV = rv_bev_densify.densify() on those points in the world frame (ground/dynamic ids exactly as rv_far_preview's
  --bev-densify), cells = camera cells + fill cells. Per output pixel the BEV is looked up at the world (x, y) of: the pixel's fused
  point (back-projected at its depth) when it has one, else the ray's hit on the ego ground plane (origin-frame z = 0) when the
  hit is in front and its planar z <= 200 m; else unknown. Height = the cell's top (camera cells: z_max; fill cells: fill z),
  converted to the ego origin frame (height above ego ground), clipped to +-4 m ("BEV height crop +-4 m" = the 4 m range in
  geometry.GEO_CONFIG). RGB = the cell's mean colour (fill: fill colour).
- D7 No existing CLI is touched (new module python/viz/rv_diff_cond.py + new script scripts/rv_diff_cond_export.py), so flag-off
  byte identity holds by construction; checked by git diff --stat against 28eefc5 (only new files).

## ACs (judged; bars fixed now)
- A1 shape/dtype: 172/172 cache files, one per split-v2 pair (same basename), keys depth (256x256 fp16), bev (256x256x4 fp16),
  geo (256x256x7 fp16), meta (JSON str). Count mismatch or any wrong shape/dtype = FAIL.
- A2 range: depth in {0} U [0.5, 200]; bev height in [-4, 4] or NaN, NaN exactly where rgb == 0 and geo[...,6] == 0; bev rgb in
  [0, 255]; geo all finite, ch0 [0,1], ch1/ch6 in {0,1}, ch2-5 [-1,1], every plane 0 where its valid plane is 0.
- A3 planes = consumer formula: geo == geo_planes(depth, bev) (vendored formula, run on the stored fp16 depth/bev) within 1e-3 abs
  on every pixel of every file.
- A4 synthetic depth alignment: isolated synthetic points in front of a cropped/scaled camera: every point lands in the pixel the
  pinhole model predicts (max error <= 1 px, expected 0), its stored depth equals its planar z within fp16 rel 1e-3, and the pixel
  back-projected at the stored depth reprojects within 1 px of the point. Nearest point wins on overlap.
- A5 synthetic BEV alignment: a synthetic ground of distinct per-cell colours seen by a source camera: for target pixels with and
  without a fused point the looked-up BEV colour is the colour of the cell under the pixel's ground hit (allowing 1 cell at cell
  borders); height == cell top in the ego frame.
- A6 held-out: (property, synthetic clip) changing or deleting every file of the held-out camera leaves the exported arrays
  byte-identical, while changing a source camera changes them (non-vacuous). (real) 0/172 exports read a target-camera file
  (the guard raises) and the export's source cams == the pair's meta source_cams on 172/172.
- A7 real alignment cross-check: in a separate verify pass (after the export, outside the guard), the target-camera frame at the
  pair row, cropped and resized exactly as the pair builder did, equals the pair's target byte-for-byte on 172/172 (proves the
  export used the pair's clip/row/cam/crop).
- A8 flag-off: no existing file modified (git diff --name-status 28eefc5..HEAD lists only A entries).
- A9 peak RSS of the export process (ru_maxrss) <= 3 GB.
- A10 cache size: projected from the first 8 files before the rest are written; stop if projected > 1.5 GB. Manifest has a
  sha256 per file + the pair file's sha256; manifest sha = sha256 of manifest.json. Re-exporting 3 pairs gives byte-identical
  arrays.

## Indicative only (reported, NOT pass/fail)
- Coverage: depth-valid and bev-valid fractions overall and inside the pair's UNKNOWN pixels (layer not in {1,2,3,4}).
- Depth vs the held-out camera's own GT depth (read only in the verify pass): median |d - d_gt| / d_gt on pixels where both are
  valid. clip015 is the tuned-on val clip and clip000 is train: indicative, never a held-out result. Stale slow cameras (pillarR
  0.45 s, rear 1 s lag on clip015) are expected to inflate it.
- Wall time per pair.

## Not judged here
- Whether the LoRA gets better with these planes (that is #368 / Breaker's eval). Holdout split is empty until IQU45 is back.
- Ground fill: the clip015 shim sem is all zeros, so densify makes 0 fills there (no ground cells); fills only exist on clip000.

Anything decided after a number is seen gets a "post-measurement" label in the handoff.
