# overlay origin fixtures

`clip000_origin_cases.json`: pose, camera mount, decal nodes and 140 sampled yellow-paint pixels (u, v, planar depth cm)
for seven (frame, camera) cases of `clip_000_cut_in_west_coast_usa` (west_coast_usa, ego `sbr`, part config
`vehicles/sbr/electric_800.pc`). Extracted from the recorded `raw/<cam>` + `raw/<cam>_depth` frames by HSV-yellow
(h 15-35, s >= 90, v >= 110, below 30 % of the image height). Decals are the `line_yellowblack` / `line_yellow`
DecalRoad nodes from the level (`decals.json`).

* `f12_v0_near`: frame 12, wide, car stopped (v = 0.017 m/s), paint at Z 2.7-4.9 m.
* `f10_v0_far`: frame 10, chase, car stopped (v = 0.03 m/s; chase has no depth at f12), paint at Z 8.1-10.7 m. Same pose
  as f12 to 0.01 m (pos differs by < 0.01 m).
* `f10_v0_wide`: frame 10, wide, same stopped pose, paint at Z 2.7-4.7 m (the f12 decal), so wide and chase are compared on one frame. Same
  HSV-yellow extraction, capped at 140 random pixels (seed 0).
* `straight_*`: frames 108-262 on straight road (decal line within 1.5 deg of the car's +y). The car moves, so camera
  time lag moves the paint along y only; the perpendicular offset of a line parallel to y is the lateral origin offset alone.

`../vehicles/sbr_refnodes.jbeam`: refNodes + the node rows it names, copied from `vehicles/sbr/sbr_body.jbeam` in
`vehicles/sbr.zip` (sha256 a4ca4d8a2878e30ddaa64f14f81fdff1b9790ff7bb6c0fec9ddb01711e8d3bd5).
