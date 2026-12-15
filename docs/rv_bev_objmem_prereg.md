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
