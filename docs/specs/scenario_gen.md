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
(`map|time-of-day|weather|traffic|ego speed`: 3 x 3 x 4 x 3 x maps buckets per family). `generator.next(index, registry)`
returns the first attempt whose hash is not registered, or raises `ScenarioSpaceExhausted` after 64 attempts.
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
