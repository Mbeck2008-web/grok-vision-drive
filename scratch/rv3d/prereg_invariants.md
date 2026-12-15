# rv-3d-densify — invariants + prereg (Breaker, swarm-4)

Written 2026-12-15 ~08:40 CST, BEFORE any implementation or measurement. Committed first so git order proves it.
Spec: /workspace/shared-cache/handoffs/rv_diff_next_breaker_3d.md · direction: gvd_rv_diffusion_2026-12-15.md "CHANGE 7:52".

## Decisions (ambiguities settled from the spec)
- D1 base = gvd/rv-splats #351 head d2ec4da. Spec: "+ chunking 295b3d9 if Skeptic confirms byte-equal; otherwise #351 head". No Skeptic byte-equal confirmation exists (rv_diff_pairs_f6f1cf3.md ruling 3: "stays a claim"), so #351 head.
- D2 new module python/viz/rv_bev_densify.py (NumPy only). rv_far_view.py is NOT edited. The only shared-file edit is an opt-in flag (--bev-densify, default off) in scripts/rv_far_preview.py.
- D3 BEV frame = WORLD (z up), so a pitched/rolled ego does not tilt the ground plane. Original points are never round-tripped: they are output exactly as given; only the fill points are mapped back to the render frame.
- D4 cell tags: seen = >= 1 current camera point; hidden = world-memory points only (seen earlier, not by any camera now); dynamic = any point with a dynamic label (CAR, TRUCK, TRUCK_TRAILERS); ground = seen, every camera point has a ground label (road classes + GRASS, MUD, SAND, SIDEWALK), not dynamic, and z spread <= 0.15 m. Per-cell source-camera count = distinct rig cameras (bitmask popcount); memory and fill are not cameras.
- D5 world memory joins the BEV (hidden tag, cell occupancy: a memory cell is never filled) but is not re-drawn as fused points and is never a fill donor (memory points carry no labels). The existing memory layer still fills unobserved pixels after the splats.
- D6 "small hole" = an EMPTY cell (no camera, memory or dynamic point) with >= 5 of its 8 neighbours ground (or filled) cells, donor height spread <= 0.25 m, and no dynamic cell in its 3x3. 2 passes. A straight edge (3 donors) never grows; holes up to ~4 cells (0.8 m) close.
- D7 fill point = one per filled cell, at the cell centre xy, z = mean donor height, colour = mean donor colour, label = donor label mode (ties -> smallest id), source = -2. Never a non-ground label, never above the donors.
- D8 splat size: fill footprint = 1.5 x cell (covers the diagonal); a camera point in a ground cell whose 4 neighbours are all ground/filled gets foot = min(foot, 1.5 x cell). render_splats then sizes it by fy * foot / depth (depth-aware). Non-ground / dynamic points keep their footprint.
- D9 held-out camera: densify(held_out_source=k) removes camera k's points before anything; the output never depends on them. Agreement uses cameras only.
- D10 no distance limit holds: no original point is dropped for range. Points with |x| or |y| > 1e6 m or non-finite coords pass through untouched and stay out of the BEV.
- D11 the far_at_cap neighbour table is padded with -1 rows for fill points (= "no neighbour").

## Invariants (what the property / fuzz tests attack)
- I1 shapes/dtypes/units: fill pts (M,3) float64 finite metres; cols (M,3) uint8; labels int32 in ground ids; source int8 == -2; foot finite > 0.
- I2 originals preserved: pts / cols / labels / source byte-identical to the non-held-out input; foot_out <= foot_in, equal for non-ground / dynamic points.
- I3 held-out never fused: fills, grid and agreement are invariant to the held-out camera's points (any values, any count).
- I4 fill only into empty cells: no fill key in the seen / hidden / dynamic set; <= 1 fill per cell; at the cell centre.
- I5 no vertical structure: fill z in [min donor z, max donor z]; label in ground ids; a wall's cells and points are unchanged.
- I6 dynamic untouched: no fill cell in the 3x3 of a dynamic cell; dynamic points unchanged (foot too).
- I7 small holes only: every fill has >= 5 donors; a 1-cell-wide strip / straight edge does not grow.
- I8 no NaN: non-finite input never reaches the BEV and never makes a NaN output.
- I9 determinism: identical output under input permutation (fills bitwise) and across calls; no state between calls (dt jumps / clock jumps cannot matter).
- I10 camera geometry: unproject -> project lands inside the source pixel (floor == pixel); stale_transform and to_world/to_origin round-trip <= 1e-9 m.
- I11 flag off: render byte-identical and densify never called.
- I12 agreement: >= 0, 0 when cameras agree, symmetric in camera order, only cells with >= 2 cameras, colour <= 255.
- I13 fuzz: empty input, a missing camera, all-invalid depth, NaN, extreme depth (1e5..1e9 m), dt jumps.

## Prereg (numbers fixed before measuring; clip015 = indicative only, held-out rules as rv_diff_pairs_f6f1cf3.md ruling 2)
Harness scripts/rv_bev_densify_eval.py: held-out cam = main (never fused); the other 7 cams at the same tick are fused and rendered from main's pose with render_splats; flag off vs on.
- P1 hole fraction (unobserved / held-out pixels with valid non-sky depth): median over ticks, ON <= 0.90 x OFF; on ground-class pixels ON <= 0.75 x OFF.
- P2 seam % (observed px with a 4-neighbour from another source and max-channel |drgb| > 32): ON <= OFF + 0.5 pp.
- P3 agreement on ground cells seen by >= 2 cams: colour p95 <= 40 (8-bit, max channel), height p95 <= 0.15 m. (Reported both all-cells and ground.)
- P4 peak RSS of the harness process <= 3 GB.
- P5 densify time per tick (box CPU, load reported) median <= 1.5 s.
A miss is reported as a miss; no threshold moves after measuring.
