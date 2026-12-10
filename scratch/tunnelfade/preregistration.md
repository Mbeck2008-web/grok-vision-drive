# Tunnel-fade check: pre-registration (Redesigner, gvd/rv-tunnel-fade, base #344 9444f4a)

Written and committed BEFORE any render of the synthetic tunnel. The numbers below are constants in
`scripts/rv_tunnel_fade.py` (same commit). Do not tune them toward results; report a bad check as bad.

Michael's ask: anything blocking the forward chase view (a tunnel ceiling) FADES (becomes see-through), it is not removed.
This is measurement only. No fix to #344 code is part of this branch.

## Scene (deterministic, no RNG; ego frame at the current tick: +X right, +Y forward, +Z up, ego body at the origin)
- Tunnel in a world frame (= ego frame at tick 0 shifted by the ego position): y in [-40, 60], inner half width 4.5 m,
  ceiling slab underside z = 5.0 m, side walls x = +-4.5 (z 0..5), open portal at y = 60, road z = 0 everywhere, open ground and
  sky beyond the portal. The ego path is a straight line along +Y: ticks at y = -30, -20, -10, 0 (1 s apart, 10 m/s); the
  current tick is y = 0. One front cam per tick: `wide` (pos 0,1.2,1.24, pitch -8, fov_v 88.7, 320x180), analytic ray cast
  of the scene, planar depth, sky pixels at the dome depth `SKY_DOME_M`, exactly the inputs `#344` unprojects.
- Render path = the review sheet's: fresh cloud of the current tick -> `rv_far_depth.render_far(neighbours=source_neighbours)` on the
  `far` chase preset 960x540; earlier ticks go to `WorldMemory` (dome points excluded, as the sheet does) and fill unobserved
  pixels via `render_memory` + `fill_unobserved` (nothing else: no retex / sky fill / shadow).
- Renders (same inputs, only these differ):
  N = no-fade control (`render_far(fade=False)`, ceiling opaque), B = N without the ceiling points (background for the blend),
  F = #344 as shipped (`render_far(fade=True)` default). N-without-walls and N-without-sky give the wall / sky pixel sets.

## Cone (camera-to-target)
Chase camera position c. Targets: ego body E = (0,0,0.8) and the road ahead (0,25,1), (0,50,1), (0,100,1).
A chase pixel is in the cone of target T when the angle between its ray and (T - c) is <= CONE_HALF_ANGLE_DEG = 3.5 deg
(the ego body's silhouette half angle is atan(1 m / 15.3 m) = 3.7 deg) AND the surface N draws there is nearer than T
(planar chase depth of N < planar chase depth of T). The cone is the union over targets; per target numbers are reported.
Guard band: angle > 2 x 3.5 = 7 deg from every target axis ("outside the cone").

## Checks (pass rate over pixels, fixed in advance)
Ceiling pixels = pixels where max-channel |N - B| >= MIN_CONTRAST = 32 (the ceiling is the nearest layer in N).
(a) FADE: over ceiling pixels in the cone, the effective alpha a = sum_c (F-B)(N-B) / sum_c (N-B)^2 (per-pixel blend solve of
    F = a N + (1-a) B) is <= 0.10. PASS when the pass rate >= 0.90 for EACH target (a target with < 150 ceiling pixels in its cone
    is UNTESTABLE and fails the check: the scene must exercise it).
(b) WALLS UNCHANGED: wall pixels (max-channel |N - N_no_walls| >= 32), not ceiling pixels, outside the guard band: max-channel
    |F - N| <= 8. PASS when the pass rate >= 0.99 (needs >= 500 pixels).
(c) SKY STILL DRAWN: sky pixels (max-channel |N - N_no_sky| >= 32) outside the cone: max-channel |F - N| <= 12. PASS when the pass
    rate >= 0.95 (needs >= 200 pixels).
Informational, NOT gated: (d) ceiling outside the guard band: share with alpha >= 0.9 (a "delete the whole ceiling" cheat passes
(a)-(c), (d) shows it); render layer (fresh / memory) of the ceiling pixels in the cone; ceiling alpha statistics.

## Controls (the check must be able to fail, and to pass)
no-fade N: (a) must FAIL; ideal fade (0.05 N + 0.95 B in the cone): all pass; delete-all-ceiling B: (a)-(c) pass, (d) ~0;
walls darkened: (b) fails; sky removed: (c) fails. Fail-first log: `failfirst.log`, rc = 1 on N.

## Not claimed
The synthetic tunnel is not a real clip. Pass here is not proof for real tunnels (clip015 t060 etc.). Nothing is tuned on #344's output.

## Amendment 1 (before ANY #344 / fade=True render was measured or looked at)
The first run was the no-fade control only (rc=1 as intended). It showed that the road-ahead target (0,25,1) is not exercised by this
scene: its cone shows road, not ceiling (98 ceiling px < the 150 px floor), because the front cam cannot see a 5 m ceiling at the y where
the camera->(0,25,1) ray crosses it (y ~ -1) and the memory layer only fills pixels nothing observed. Under the rule "an unexercised
target fails" the check would be unpassable by any render, including the ideal one. The target is dropped; TARGETS = ego body,
(0,50,1), (0,100,1). Nothing else changes: CONE_HALF_ANGLE_DEG, ALPHA_MAX, rates, tolerances, MIN_CONTRAST, the scene geometry.
The (a) rule, the pixel floors and the untestable-fails rule stay. The #344 render (render_variant(fade=True)) had not been inspected.
