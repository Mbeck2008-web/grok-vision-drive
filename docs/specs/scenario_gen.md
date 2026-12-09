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
