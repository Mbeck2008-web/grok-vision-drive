# rv-bev-objmem prereg (Historian, swarm-1) — committed before any implementation or measurement

Spec: /workspace/shared-cache/handoffs/rv_bev_objmem_spec.md (GVD, 2026-12-15 2:46 PM CST). Base: gvd/rv-diff-cond @ 938903c (#370).
Branch: gvd/rv-bev-objmem. Miss wording: UNMET AC / MISS / NOT JUDGED (never "borderline"). Every run is recorded.

## Git archaeology (what this builds on, not duplicated)
- cfe1a0d (#369) added rv_bev_densify.BevMemory: static-only world memory, age cap MEMORY_FILL_MAX_AGE_S = 10.0, pinned equal to
  rv_far_view.MEMORY_MAX_AGE_S by test (test_rv_bev_densify.py "same age contract as the world memory"). Dynamic (vehicle) points are
  deliberately NEVER stored there and the 3x3 around a car cell is erased, so a moved car leaves no ghost. Hidden cars therefore
  need a separate, object-level memory: they must not go into BevMemory (that would break #369's no-ghost rule and the M4 counters).
- d4f8c72 / f305106 / 8b7bd23 (#370) added the opt-in memory fill to the conditioning, camera-first, and made fuse_conditioning() the
  ONE fusion path (export_pair = pack(fuse_conditioning)). The object memory is added inside that path, behind its own flag.
- The RV pipeline has no instance ids (labels per point only) and python/perception/track.py is the driving stack's tracker
  (image detections, not world points). Not imported here (keeps viz out of the perception path and vice versa).

## Decisions (fixed now)
D1 (AC1) one constant: rv_far_view.MEMORY_MAX_AGE_S = 15.0 is the only literal. rv_bev_densify.MEMORY_FILL_MAX_AGE_S is bound to it
   (no second literal), the object memory's cap is bound to that. So the render WorldMemory, BevMemory and ObjectMemory all last 15 s.
   Consequence (disclosed, asked of GVD): the default splat render keeps 10-15 s old static memory voxels it used to drop; frames whose
   memory never holds content older than 10 s render byte-identically (AC4 hash pin below). If GVD wants the render cap kept at 10 s
   that is a one-line split (two constants) — not done because the spec asks for a single constant.
   scripts/rv_far_depth_eval.py B_WINDOW_S (an eval window of another PR, comment "F.MEMORY_MAX_AGE_S") is NOT changed; reported.
D2 (AC2) ObjectMemory (new module python/viz/rv_obj_memory.py, numpy only, no new deps), world frame (z up):
   - input per tick: camera points (source >= 0) with labels; objects = points whose label is CAR / TRUCK / TRUCK_TRAILERS (repo names);
   - detection: vehicle points binned on an OBJ_CELL_M = 0.4 m grid, 8-connected components; a component with >= OBJ_MIN_PTS = 15 points
     is one object: centre = mean xy, yaw = principal axis of the xy points (PCA), extents = min/max along / across that axis (each
     >= OBJ_MIN_EXTENT_M = 0.5 m), z range = min/max z, class = label mode;
   - association: greedy by distance between each object's propagated centre and each detection centre, gate ASSOC_GATE_M = 3.0 m,
     ties broken by (distance, object id, detection index): deterministic and point-order independent;
   - matched: velocity = (centre - previous centre) / dt (dt > 0), speed clipped to OBJ_MAX_SPEED_MPS = 60; box, yaw, t_seen refreshed.
     unmatched detection -> new object, velocity 0;
   - propagation: centre(t) = centre + v * (t - t_seen), yaw / extents / z constant;
   - confidence = 1 - age / OBJ_MAX_AGE_S (age = t - t_seen); age >= OBJ_MAX_AGE_S (15.0 s) -> dropped (conf 0 = gone);
   - contradicted -> dropped: an object not matched this tick whose propagated footprint (OBJ_CELL_M cells whose centres are inside
     the oriented box) has >= CONTRA_FRAC = 0.5 of its cells (and >= 2 cells) "seen empty" this tick = the cell holds >= 1 non-vehicle
     camera point with z <= box z_max and no vehicle point;
   - held_out_source (if given) points never enter; the conditioning path passes clouds already gathered with the target camera held out.
D3 (AC3) conditioning channels: fuse_conditioning(..., object_memory=False). OFF = the code path is not entered (byte-identical).
   ON: an ObjectMemory ingests the same warm-up ticks as BevMemory (target cam held out, memory_ticks W) plus the live tick, is queried
   at the tick time, and 3 planes are appended to bev: [4] occupancy x confidence in [0, 1] = max confidence over the boxes the pixel's
   ray crosses (oriented 3-D box, ray up to DEPTH_MAX, behind occluders included: that is the point), [5] vx, [6] vy (m/s, ego origin
   frame) of that box, 0 elsewhere. depth and bev[..., :4] are NOT changed by the flag (objects never enter depth, BEV height/rgb or
   memory). pack(): "bev" / "geo" stay the 4-channel / 7-plane contract; an extra key "bev_obj" (fp16 HxWx3) only when ON.
   export_pair passes the flag; exporter CLI --object-memory (off by default).
D4 (AC4) the splat/dot render never sees the object memory: no render module imports rv_obj_memory (AST scan over the repo: only
   python/viz/rv_diff_cond.py, the eval script and tests may import it). Render hash pin on the synthetic preview clip (clip span 5.5 s
   < 10 s) = sha256 of render_tick images recorded at base 938903c. Locked layers {1,3,4} untouched (no file of theirs changes).

## AC1 measurement (indicative: clip015 is the tuning clip; labels on clip015 are all 0, so ObjectMemory is NOT exercised there)
- Why not the export default: memory_ticks = 12 spans 12 x 0.146 s = 1.76 s on clip015, so a 10 s vs 15 s cap cannot differ there
  (by construction; stated, not measured).
- Run: scripts/rv_bev_objmem_age_eval.py, clip015 (/workspace/gvd-data/rv_diffuse/scratch/shim_clip015), the 80 val pairs of
  /workspace/gvd-data/rv_diffuse/pairs. Per target cam one ascending pass over ticks 0..max row with that cam held out, two BevMemory
  (max_age 10.0 and 15.0) fed the same ticks incrementally; at each pair row (before ingesting it) conditioning_from_cloud is called
  with each memory. Equivalence of the incremental pass to fuse_conditioning(memory_ticks=row) is a unit test (O11).
- Per pair: px_mem (memory-fill px), P10 = share of the pair's depth px with GT valid (0.5 < gt <= 200) that have |d - gt| / gt <= 0.10,
  C10 = share of GT-valid px that have depth within 10 % (coverage). GT = held-out cam's own recorded depth, read after the export.
- Sets: PRIMARY = pairs whose row time is >= 15.0 s after the clip start (full 15 s history); ALL = all 80 (reported).
- Bar (spec: "accuracy does not drop more than 2 pt"): median P10(15 s) >= median P10(10 s) - 0.020 on PRIMARY -> MET; else UNMET AC.
  PRIMARY with < 10 GT-readable pairs -> NOT JUDGED. C10 and px_mem are reported, not gated.
- Runtime / RSS reported (bar: peak RSS <= 3072 MB, same as #370's exporter). CPU only, no GPU.

## AC -> test map (scripts/test_rv_bev_objmem.py; fail-first on 938903c, log saved)
O1 AC1 constant 15.0, single literal, all three memories default to it.  O2 AC2/AC5 occluded car persists at the predicted position
(constant velocity) with conf = 1 - age/15.  O3 contradicted -> dropped.  O4 age > 15 s gone (14.9 s present).  O5 held-out cam never
ingested (unit + through fuse_conditioning: noise / delete the target cam -> channels byte-identical; car seen only by the target -> 0).
O6 deterministic (point order shuffled, rerun byte-identical).  O7 AC3 OFF byte-identical (default == False) and ON leaves depth /
bev[..., :4] / geo byte-identical, channel non-zero on the car.  O8 channel geometry: ray behind an occluder wall gets the box conf,
vx/vy in the ego frame with a shifted world frame.  O9 AC4 render hash pin (non-regression: passes on base by design).
O10 isolation AST scan.  O11 eval incremental memory == fresh warm_memory.  Existing pins 10.0 -> 15.0 updated in
test_rv_far_view.py N06 and test_rv_bev_densify.py (the preregistered value changes; noted, not weakened).

## Non-goals (spec)
No objects drawn in splats; no diffusion retraining (the "bev_obj" planes need the follow-up); world-anchored guess cache = separate follow-up.


---
## ADDENDUM 2 (fix round 1, Skeptic REWORK 6.7 on fd2646d; committed BEFORE the tests, code and re-run of this round; history above is not rewritten)
Findings: /workspace/shared-cache/handoffs/skeptic_findings_fd2646d_objmem.md. Ruling on the single constant: /workspace/shared-cache/handoffs/rv_bev_objmem_ruling.md
(GVD 4:10 PM CT, Michael 2:31 PM CT: RV memory lasts 15 s, ONE constant rv_far_view.MEMORY_MAX_AGE_S = 15.0; hidden objects never enter the splat render).

A2-1 (Skeptic 1, velocity from a partial view). D2 "matched: velocity = (centre - previous centre) / dt" is amended. Real occlusion gives partial
  views: the visible-part centroid jumps when the visible share changes, which the one-step difference reads as a velocity (a parked car half
  hidden -> metres per tick -> up to 60 m/s x 15 s). New rule, constant OBJ_VEL_EXTENT_TOL_M = 0.3 m (a bit under one 0.4 m cell):
  a matched detection is "consistent" when each sorted half extent (long, short) is within 0.3 m of the stored box's;
  consistent -> as before (velocity = centre diff / dt, box refreshed);
  SHRUNK (a half extent smaller by > 0.3 m: the car is now only partly visible) -> velocity kept (a new object has 0), the stored box
  (centre propagated at the kept velocity, yaw / extents / z of the fuller box) is kept, only t_seen is refreshed;
  GREW (larger by > 0.3 m, none shrunk: we now see more of the car) -> the detection's box replaces the stored one, velocity kept.
  Not done (stated, not hidden): no smoothing over several observations and no lower speed cap (OBJ_MAX_SPEED_MPS stays 60); a whole-car
  one-step velocity still carries centroid noise; no real-data run exists (clip015 has no vehicle labels) -> ObjectMemory on real clouds stays NOT JUDGED.
  New fail-first test O12: stationary car, whole then half-hidden then hidden: must stay within 1.5 m of its true position for the whole
  14.9 s; a moving car (5 m/s) that is partly hidden keeps its 5 m/s track within 1.5 m at +3 s; both fail on fd2646d.
A2-2 (Skeptic 2, O5b dropped a preregistered property). Restored as O5c: points of the held-out target camera (cam_index == the target) injected
  through the fuse_conditioning stand-in gather give 0 tracked objects, and the same car from a source cam gives 1. (fd2646d wrapped its OWN held_out
  around P.gather, so the guard inside fuse_conditioning was untested; O5c uses a stand-in that does NOT wrap held_out.)
A2-3 (Skeptic 3, AC1 tail). The AC1 bar is unchanged (median P10(15 s) >= median P10(10 s) - 0.020 on PRIMARY). Added REPORT-ONLY tail on the
  same per-pair deltas d = P10(15 s) - P10(10 s) (PRIMARY and ALL): n_worse (d < 0) / n, n_worse_by_gt_1pt, worst 5 pairs with d and px_mem
  delta, p10 / p50 / p90 of d, mean d. No tail bar, no verdict change; the tail is stated next to the median in every report. Eval re-run on the
  new head with the same script (scripts/rv_bev_objmem_age_eval.py, same pairs, same clip) -> ac1_age_<newsha>.json; the tail function is also
  run on the old fd2646d json (29/56 worse, worst -11.1 pt, per Skeptic) as a cross-check. Tail test O14 (synthetic per-pair list).
A2-4 (Skeptic 4, erratum). (a) D2 says "numpy only": rv_obj_memory also imports python.viz.rv_bev_densify (MEMORY_FILL_MAX_AGE_S, the age
  constant); O10's own-import allow-list is exactly {numpy, stdlib, that constant}. (b) O5 "car seen only by the target cam -> no object":
  fd2646d's O5b used a stand-in car from a source cam (the real clip has no instance cars), so the property moved to O5c above. (c) O7 was
  strengthened (tracked == 1, px > 0), O11 query-at-yield fix (a test bug, not a loosening). Docstrings of rv_obj_memory.py and the test updated.
A2-5 (Skeptic 5, nit). scripts/rv_far_depth_eval.py B_WINDOW_S stays 10.0 (value untouched, other PR's eval window); only the false comment
  "# F.MEMORY_MAX_AGE_S" is corrected.
A2-6 (Skeptic 7 / ruling). O9's synthetic preview clip spans 5.5 s, so it cannot see the 10-15 s regime (stated). O13 (non-regression pin of the
  NEW behaviour, passes on fd2646d by design): same clip with its clock x3 (16.5 s): default render sha256 == the recorded 15 s-cap hash, the
  render with WorldMemory(max_age_s=10.0) == a second recorded hash, the two differ (non-vacuous), and the 10 s hash is also what base 938903c
  renders by default (one-off check recorded in the round-1 notes, not a test). N06 in test_rv_far_view.py already pins 14 s kept / 16 s dropped.


---
## ADDENDUM 3 / ERRATUM (fix round 2, Skeptic provisional 6.9 REWORK on 3b7b832; committed BEFORE the round-2 test change)
Finding: /workspace/shared-cache/handoffs/skeptic_findings_3b7b832_objmem.md Fix 1 [Major]: the 3b7b832 O9 / O13 were loosened. The relative check
(default 15 s render == 10 s render) is true by construction on the 5.5 s clip, and the absolute sha256 pin was asserted only when the render under
test hashed to the base value, so a regression switched its own guard off. GVD ruling (rv_bev_objmem_ruling.md): "O9 byte-identity for frames with
nothing older than 10 s stays pinned".

A3-1 Why the absolute sha256 failed on CI: the GitHub runner installs numpy 2.5.5 / opencv 5.1.0, this box has numpy 2.5.4 / opencv 5.0.0. Measured with a
  local venv of the runner's versions: the runner's O9 hash f6b0a5c8... and O13 hashes are reproduced exactly, and the synthetic clip's PNG inputs are
  byte-identical. Pixel colours differ on 14 % of pixels (max 242 levels) because the clip's colours are random noise and small float differences pick
  different source pixels; the five per-pixel layer masks that render_tick reports (enh.last: observed, hole, memory, sky, shadow) are IDENTICAL on both
  hosts, for the head and for base 938903c, on the 5.5 s clip and on the x3 clock.
A3-2 New O9 pin (host-stable, cannot skip, no switch): on the 5.5 s synthetic preview clip, the same frames as before (render_tick k = 3..last with memory,
  plus tick 4 without memory):
  (a) sha256 of the packed layer masks of the memory-on frames == the value recorded from base 938903c (exact, host-independent);
  (b) per frame, the 6 x 8 block means of the decoded RGB uint8 render buffer (all frames, memory on and off) compared with the reference recorded from
      base 938903c: max abs difference <= RENDER_PIN_TILE_TOL = 8 levels (host difference measured <= 6.4 levels on both envs);
  (c) kept: default render == 10 s-memory render (byte-identical, same host).
  Reference: scripts/rv_render_pin_ref.npz (a few KB, compressed; generated from base 938903c on this box). Any mismatch FAILS; nothing is skipped.
A3-3 New O13 pin (same idea, x3 clock, 16.5 s): default render layer-mask sha256 == recorded 15 s value, WorldMemory(10 s) layer-mask sha256 == recorded
  10 s value (== base 938903c default), the two differ; block means of the default render vs the recorded 15 s reference and of the 10 s render vs the
  recorded base reference, tolerance 8. Kept: default == 15 s render, 15 s != 10 s render.
A3-4 Limits stated: the block-mean pin is a tolerance pin, so a colour-only change that moves every 6 x 8 block mean by <= 8 levels and leaves the layer
  masks unchanged is not caught; layer-mask changes (coverage, memory fill, sky, shadow) are caught exactly. Mutants that change the render are run and logged.

## ADDENDUM 3b (fix round 2, before the round-2 test commit): the pin gets a third part
The 6 x 8 block-mean pin (tolerance 8) alone let three render mutants survive: brightness +6, a 1 px shift, shadow darkening 0.55 -> 0.40
(notes/rv-bev-objmem/ff_round2/render_mutants_newpin.log, first run). Added: per-layer mean colour (mean RGB of the decoded buffer over the pixels of
each of the 5 layer masks, per memory-on frame) within RENDER_PIN_LAYER_TOL = 3.0 levels of the reference recorded from base 938903c (host
difference measured <= 2.2; those mutants move it by 3.2-4.1). Still no skip. Limit: a colour change smaller than the host spread (e.g. +3
brightness) can pass; the pin is a tolerance pin, not byte-identity.

---
## ADDENDUM 4 (fix round 3, Skeptic provisional 7.7 REWORK on cd57b7e; committed BEFORE the round-3 test change)
Finding: /workspace/shared-cache/handoffs/skeptic_findings_cd57b7e_objmem.md Fix 1 [Minor]: the colour part of the O9 / O13 pin cannot see changes
below the host spread (+3 brightness passes). Fix 2 [Nit]: no committed generator for scripts/rv_render_pin_ref.npz; test header lacks the
per-layer-mean tolerance.

A4-1 Measurement (before choosing the threshold; box numpy 2.5.4 / cv2 5.0.0 vs a local venv with the runner's numpy 2.5.5 / cv2 5.1.0):
  fraction of pixels whose RGB is exactly equal between the two hosts, over all frames of the pin: 0.8579 overall; per frame 0.8568 .. 0.8587
  (O9 5.5 s clip, O13 x3 default, O13 x3 with 10 s memory). A uniform +3 brightness leaves only ~0.20 of pixels equal; +6 ~0.19; a 1 px shift ~0.45;
  shadow darkening 0.55 -> 0.40 leaves 0.89 or more equal (caught by the per-layer-mean part, not by this term).
A4-2 New pin part (d), O9 and O13: for every frame, the fraction of pixels whose RGB equals the stored reference frame exactly must be
  >= RENDER_PIN_EXACT_FRAC = 0.80. Chosen as 0.80: 5.7 points below the lowest measured per-frame host match (0.8568) and far above what a
  uniform +-1 brightness leaves. Reference frames = the decoded RGB uint8 frames recorded from base 938903c (O9: 10 frames; O13 10 s side: 9 frames)
  and, for the O13 15 s side, from the head (golden of the new behaviour), stored LZMA-compressed inside the npz. Existing parts (a) layer-mask
  sha256, (b) 6 x 8 block means tol 8, (c) per-layer mean colour tol 3.0 stay. No skip, no host switch.
A4-3 Limit stated: a change that alters fewer than 20 % of pixels in every frame and moves no block / layer mean past its tolerance is not caught
  (e.g. a change confined to a small region).
A4-4 Nit: scripts/rv_render_pin_ref_gen.py regenerates the reference deterministically (documented in its header); the test header lists parts
  (c) and (d) and their thresholds.
