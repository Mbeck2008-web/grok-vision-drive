# Scenario generator (GVDP-30)

Status: offline only. **Unproven live** (BeamNG.tech on the dev PC has not run it).
Code: `python/collect/scenario_gen.py`. Tests: `scripts/test_scenario_gen.py`. Mutants: `scripts/mutants_scenario_gen.py`.

## What it is
Scenarios as code. Four families (`cut_in`, `red_light_runner`, `stalled_car`, `normal_traffic`). A scenario is a
JSON dict: map, spawn seed and kind, time of day, weather, traffic count, clip length, the ego speed profile and
route kind, and one actor motion (start position, lateral offset, speeds, trigger time, maneuver time).
`ScenarioGenerator(seed, maps).draw(index, attempt)` is pure: the same arguments give the same dict on every host.
Bounds are in `BOUNDS`; floats sit on the `STEPS` grid so the hash input has no float noise.

## Dedupe and coverage
`scenario_hash` = first 16 hex of sha256 over the canonical JSON of the whole scenario (provenance excluded).
`Registry` keeps every accepted hash and counts scenarios per family and bucket
(`map|time-of-day|weather|traffic|ego speed`: 3 x 3 x (reachable densities) x 3 x maps buckets per family). `generator.next(index, registry)`
returns the first attempt whose hash is not registered. Attempts are per clip (the walk starts where earlier
sessions left off); it raises `ScenarioSpaceExhausted` only after `len(registry.hashes) + 64` attempts (a degenerate
space). Numbers are normalised before hashing (3 == 3.0). Coverage totals count reachable buckets only
(`bucket_universe(maps, family, max_traffic)`), so a family can reach fraction 1.0.
The registry saves atomically and a corrupt file raises (`RegistryError`) rather than starting empty.

## Recorder (opt-in)
    py -3 scripts/collect_clips.py --out <dir> --scenario-gen [--scenario-families cut_in,stalled_car] --seed 7
Per clip `scenario.json` (+ `scenario` block in `clip_tags.json`); `<out>/scenario_registry.json` (dedupe across
sessions); `<session>/scenario_coverage.json`. Without `--scenario-gen` nothing changes (pinned by a golden test).
Not combined with `--long-clips` or `--edge-cases`.

## What reaches the collector, and what does not
Acted on (existing flags): map, spawn seed and kind, traffic count, weather, time of day, clip length, ego speed
clamp (`--speed-min/--speed-max` from the ego profile), cut-in `--traffic-ahead-m`.
Recorded only, **not executed**: actor maneuvers (lane change, junction crossing, hold, follow), ego route kind and
route/speed-change times. `actor_track` is the offline kinematic reference for them. A cut-in clip is read by the
existing cut-in observer, so until the maneuver is executed live those clips are expected to be marked `pretrain_only`.

## Geometry rulings (GVD) and constants
Enforced inside `draw()` (redraw, `INNER_TRIES`) and by `validate(..., geometry=True)`; `run_clips` uses the latter.
- Cut-in, `CUT_IN_END_GAP_M = (8, 40)`: starts alongside or ahead of the ego, never behind it during the clip, and
  ends its lane change 8-40 m ahead of the ego's front bumper (ego at its fastest / slowest clamped speed).
- Lead car, `LEAD_MIN_GAP_M = 1`: the gap to the ego stays above 0 over the whole clip, ego at its fastest speed.
- Red-light runner, `RUNNER_ARRIVAL_TOL_S = 1.0`: on the ego path within +-1.0 s of the ego's planned arrival;
  the ego profile is speed0, a `EGO_RAMP_S = 2` s ramp at `speed_change_t_s`, then speed1. The runner has no
  `speed1_mps` (it crosses at constant speed0; the param had no effect).
- Cut-in needs >= 2 traffic cars: with `--max-traffic` below that the family is skipped (`skipped_families`);
  with no family left the generator / CLI refuses to start.
- The clip length is a 0.5 s grid point inside [min_s, max_s]; a range with no grid point is an error.
- `validate()` returns a list of problems and never raises.
Tests: `scripts/test_scenario_gen.py` (plain python), `scripts/test_scenario_gen_props.py` (Breaker's hypothesis gate,
dev-only, SKIPs without hypothesis; `SCENGEN_PROPS_STRICT=1` makes every property count).

## Addendum: round 3, scenario adapter (next slice toward live-ready)

Gap check against the spec and the original brief at 8b1ba35:
- AC1-14 (determinism, dedupe, bounds, coverage incl. registry round-trip, default path golden, opt-in files,
  R1-R5, geometry rulings): implemented and tested in `scripts/test_scenario_gen.py`.
- Spec "Files" lists `--scenario-registry` on `collect_clips.py`; it was never implemented (the registry is always
  `<out>/scenario_registry.json`, or a `Registry` passed to `run_clips`). Left out of this slice; noted.
- Brief: "Use beamngpy and our mod/Lua only" and "actor maneuvers ... instance motion". Nothing yet turns a
  generated scenario into spawn / AI calls, so a live run has nothing to execute. **This is the slice.**

Scope: NEW `python/collect/scenario_adapter.py` (stdlib only, imports no beamngpy) plus
`scripts/test_scenario_adapter.py` (plain python3, fake client) and `scripts/mutants_scenario_adapter.py` (dev-only).
Not wired into `run_clips`, `collect_clips.py` or the collector, so the default and opt-in recorder output is unchanged.

Contract:
1. `scenario_plan(scenario, ego_pose)` is pure. `scenario` is a scenario dict or a `scenario.json` doc.
   `ego_pose` = `(x, y, z, heading_rad)` of the ego at clip start; heading is the travel direction, 0 = +x,
   counter-clockwise. Road frame -> world: `forward = (cos h, sin h)`, `right = (sin h, -cos h)` (d is right-positive).
   It refuses (ValueError) a scenario that `validate(..., geometry=True)` rejects, a bad pose, or a bad step.
2. The plan (`kind` `gvd_scenario_plan`) holds `spawns` (t=0: the ego at the pose, one `scenario_actor_0` at
   its `actor_track` start) and time-ordered `events`:
   - ego: `lua` `ai.setSpeedMode("limit")` + `ai.setSpeed(v)` at t=0 (speed0), at `speed_change_t_s` and at the
     ramp end `speed_change_t_s + EGO_RAMP_S` when the speed changes (speed1). The live AI follows the road, so the
     ego route kind stays recorded (`ego_route`), not executed.
   - actor `lane_change` / `follow` / `cross`: ONE `set_line` at t=0 (the `("set_line", line, cling)` shape of
     `excursion.set_line_command`; node speeds govern) through the `actor_track` points every `PLAN_STEP_S = 0.5` s
     plus the maneuver start/end, up to `duration_s`; `cross` is not clung (it leaves the road lanes). Never
     re-issued (a mid-drive `set_line` teleports, see long_route.py).
   - actor `hold` (stalled): `lua` `ai.setMode("stop")` at t=0.
3. `execute_plan(plan, client, vehicles)` applies the plan to a duck-typed client: `spawn(name, pos, rot_quat)`,
   `set_line(name, line, cling)`, `queue_lua_command(name, chunk)`, `advance(dt)`. Events at the same t keep plan order.
   `vehicles` maps plan names to client vehicle names.
4. `FakeBeamNG` records every call; its kinematic model drives each vehicle along its last `set_line` (node
   speeds) or at its last `ai.setSpeed`, and `ai.setMode("stop")` holds it.

Acceptance:
- A1 plan is deterministic and JSON round-trips; invalid scenario / pose / step refused.
- A2 frame: ego spawn = pose; an actor at (s, d) lands at pose + s*forward + d*right; headings as above.
- A3 independent check: a `FakeBeamNG` running the plan, sampled every 0.1 s, matches `actor_track` /
  `ego_position` of the same scenario within 0.5 m (s and d), for every family, over generated scenarios.
- A4 each scripted actor gets exactly one `set_line`; the stalled car gets `ai.setMode("stop")` and never moves.
- A5 client errors propagate; unknown plan vehicle names are a KeyError before anything is sent.
- A6 mutants of the adapter (frame, side, timing, node speeds, single set_line, validation) are killed by the test.
- Live execution in BeamNG stays UNPROVEN until IQU45 is back.

Round 3 implementation notes (where the code is more specific than the contract above):
- set_line node `speed` is the segment speed that reaches the next node on time (segment length / time to the next
  node), not the actor's road speed: a runner's `speed0_mps` is not its crossing speed over `maneuver_s`, and a lane
  change path is longer than its along-road distance. Each node also carries `t` (plan metadata; the fake uses it to
  wait at repeated points before the trigger / after the maneuver).
- ego ramp: `ai.setSpeed` holds a speed, so the 2 s ramp is sent as steps of `step_s`, each commanding the mean
  profile speed over that step (same distance as the ramp), then speed1 at the ramp end.
- `execute_plan` advances the client from t=0 to `duration_s`; `FakeBeamNG.advance` moves line followers node to node
  at the speed stored on the node a segment leaves.

## Addendum: round 4, real beamngpy shim (Skeptic findings on 4144e3d)

Source: /workspace/shared-cache/handoffs/skeptic_findings_4144e3d_scengen.md. GVD ruling: build a real shim; the
invented facade (`client.spawn(name, …)`, `client.set_line(name, …)`, `client.advance(dt)`) is not acceptable.

beamngpy signatures, read from the installed beamngpy 1.36 at
`/home/box/.local/lib/python3.13/site-packages/beamngpy` (system python3; not in venv312):
- `VehiclesApi.spawn(self, vehicle: Vehicle, pos: Float3, rot_quat: Quat = (0, 0, 0, 1), safe_spawn: bool = True, cling: bool | None = None, connect: bool = True) -> bool`
  — api/beamng/vehicles.py:31-39 (called as `bng.vehicles.spawn(...)`, `self.vehicles = VehiclesApi(self)` beamng/beamng.py:371).
- `AIApi.set_line(self, line: List[Dict[str, Float3 | float]], cling: bool = True) -> None` — api/vehicle/ai.py:155-156.
  Nodes are `pos` (x, y, z) and `speed` only (docstring lines 160-163).
- `AIApi.set_script(self, script: List[Dict[str, float]], cling: bool = True) -> None` — api/vehicle/ai.py:173.
  Nodes are `x`, `y`, `z` and `t` (seconds relative to the start of playback); fewer than 3 nodes raises (lines 190-191).
- `AIApi.set_speed(self, speed: float, mode: str = "limit") -> None` — api/vehicle/ai.py:45.
- `AIApi.set_mode(self, mode: str) -> None` — api/vehicle/ai.py:20 (`stopping`: come to a halt).
- `ControlApi.step(self, count: int, wait: bool = True) -> None` — api/beamng/control.py:19 (`bng.control`, beamng/beamng.py:302).
- `Vehicle.queue_lua_command(self, chunk: str, response: bool = False)` — vehicle/vehicle.py:449 (no longer used by the adapter).

Contract:
1. The adapter drives beamngpy objects directly: `bng.vehicles.spawn(vehicle, pos, rot_quat, safe_spawn=False)`
   (safe_spawn off so the planned position is not moved), `vehicle.ai.set_script(script, cling)`,
   `vehicle.ai.set_speed(speed, mode="set")`, `vehicle.ai.set_mode("stopping")`, and `bng.control.step(count, wait=True)`.
   `vehicles` maps plan names to `Vehicle` objects. Time -> steps: `count = round(dt * steps_per_second)`,
   default `steps_per_second = 60` (the collector's `--step-fps` default).
2. Actor timing uses `ai.set_script` with `x, y, z, t` nodes. `set_line` is not used by the plan, and no `t`
   field is put on `set_line` nodes. Scripts with fewer than 3 nodes are padded with repeated end nodes.
3. `FakeBeamNG` mirrors the real object graph and signatures: `fake.vehicles.spawn(vehicle, pos, rot_quat=..., safe_spawn=..., cling=..., connect=...)`,
   `fake.control.step(count, wait=True)`, `vehicle.ai.set_line(line, cling=True)`, `vehicle.ai.set_script(script, cling=True)`,
   `vehicle.ai.set_speed(speed, mode="limit")`, `vehicle.ai.set_mode(mode)`. A script follower is interpolated by the
   node `t` values; a `set_line` follower uses `pos`/`speed` only.
4. Signature drift test: a committed snapshot `scripts/beamngpy_signatures_1_36.json`, generated from the installed
   source with `inspect.signature`, pins each signature above. The test compares the fake's bound methods with the
   snapshot always, and the snapshot with the live beamngpy classes when `beamngpy` is importable. beamngpy is not
   added to CI or requirements.
5. The determinism test builds two independent plans from two independent generators with the same seed and compares
   them, and checks the JSON round-trip against the original plan.
Live execution in BeamNG stays UNPROVEN (IQU45 offline).
