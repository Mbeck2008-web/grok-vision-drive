# Shadow gate

Status: **Unproven.** No shadow log exists under `GVD_DATA_DIR` yet. The bar below stays unproven until one does.

## Where things stand

- No trained model has driven the car.
- The only live proof is recording: `scripts/collect_scene_lanes.py` recording while BeamNG's AI drives (rec2, rec3; see the README).
- The ctl head (`--heads lane_gt,ctl`, `--ctl-cond`, `--ctl-loss`) is offline only. Open-loop error on the AI's own controls is not a driver. A Rev 5 or other ctl PASS is not engage evidence.

## The next proof

A **shadow** run of the **main-camera** scene net on **west_coast_usa**, scored against **GT paint labels** (the painted-lane labels, `gt_source` `painted_decals`). The model predicts. It never actuates.

That is the whole gate. It is not a driving test.

## Excluded

- Engage or any actuation from the model, including shadow-applying it.
- Eight cameras. Main camera only.
- Retail BeamNG.drive.
- Junctions. They stay masked, not solved.
- Force feedback.
- Any new loss or ctl head work. ctl stays offline, and a `gvd_ctl_cond` model stays refused live (the scene runtime already refuses it).
- Screenshots. A screenshot is not a log.

## What exists today

Real names on main:

- Supervisor: `python/run_vision.py --lane-source scene --scene-onnx <model>` reads the scene net's lane center every tick.
- Hard engage disable: `--no-engage` (or `GVD_NO_ENGAGE=1`). No key, UI or file can engage.
- Live GT log: `--gt-log` (or `GVD_GT_LOG=1`) writes `logs/gt_<stamp>.jsonl` under the data root (`GVD_data`, or `GVD_DATA_DIR`). Each row has `model_lane_x`, `model_conf`, `lane_src`, `engaged` and pose.
- Painted-lane labels: `python/debug/lane_targets.py` (`tech_from_painted`), used by the collector for `gt.jsonl` and by `scripts/relabel_painted.py` offline for `gt_painted.jsonl` beside `state.jsonl`.

`--policy shadow` is not this gate. It computes the modular and e2e commands and, when engaged, actuates the modular one. The gate runs with engage hard-disabled.

## Not built yet

- The full shadow-gate row (masks, commit, model hash). `--drive-log` / `--drive-log-gt` (`docs/DRIVE_LOG.md`) writes the model 8 m `lane_x` and, when the GT flag is on, the painted-lane center at 8 m for that same tick. The older `--gt-log` `gt_center_x` is still the road network, not paint. The drive-log GT value is not a control or viz input.
- A junction mask in the live log.
- A respawn / reset flag in the GT log rows (the grader derives one offline).
- A near-black mask in the live log.
- Offline paint relabeling of a shadow log (`relabel_shadow.py`, spec B2b).

## Grader (built, report-only)

`scripts/shadow_report.py <drive log>` grades one `run_vision --lane-source scene --scene-onnx <model> --no-engage --drive-log PATH --drive-log-gt --declared-driver <who>` log. It scores `model_lane_x` against the painted 8 m center with `score_centers` over unmasked ticks and prints `UNPROVEN (report-only)` (exit 0). It refuses, with exit 2 and no score, when the header is missing; the map is not west_coast_usa; the model is not main-camera only or carries `gvd_ctl_cond`; the model has no single `gvd_gt_origin`; the header is not `--no-engage`; `GVD_LIVE_TONE` was set; the commit is not a descendant of the A2 merge, or that cannot be checked; any tick is engaged, applied, has a nonzero command, or has a `cmd_reason` that is not a not-engaged release; a GT value has no frame or another frame; a line before the last cannot be read (a torn last line, a crash tail, is reported and skipped); or no tick is scored. The report is labelled `first look (live GT), not spec baseline`, prints the caveats below, and prints `frame_age_s` median / p90 / max over scored ticks so the tick-pose lag can be sized.

Masks: the row's own `mask`, the scene guard state (stop / hold / refused), and respawn, settle and impact derived offline from the logged pose and speed (`RespawnWatch`, `SETTLE_FLAG_S`, `ImpactWatch`).

Known deviations from the shadow-run spec:

- GT is the live `--drive-log-gt` paint label (same labeler code), not an offline relabel. There is no hop mask, so the baseline is not comparable to hop-masked training metrics.
- Junction and near-black frames are not masked. The report lists them as not masked.
- Rows carry the tick's pose, not a pose interpolated at the frame capture time (`frame_t`).

## What the log must contain

Per frame:

- time, pose and map (west_coast_usa);
- the scene-net prediction and its confidence;
- the GT paint label for the same frame, in the same lateral frame as the model, with its valid mask (a slot with no paint is invalid, never scored as a centered lane);
- `engaged` false on every tick, with engage hard-disabled;
- mask flags, with the reason, for junction, respawn / reset, settle, impact and near-black frames, and for ticks where the scene input is held or refused (`scene/stop`).

Per run:

- the model file, its hash and its metadata (main camera only, no `gvd_ctl_cond`);
- the code commit;
- whether `GVD_LIVE_TONE` was set (it must not be);
- what drove the car during the run;
- counts of scored and masked frames, by mask reason.

No pass number is set here. A threshold has to come from a measured run, not from this doc.

## Preconditions: train and live must agree first

A shadow log does not count while these are open:

- #140 (done, A1, #166 merged): the scene runtime's `/255` rule (`max <= 1.5`) no longer differs from the trainer for near-black uint8 strips.
- Live tone opt-in (done, A2, #169): the `GVD_LIVE_TONE=1` opt-in is removed, so live frames are always the raw frames the scene net trained on.
- #150: the detector has no NMS after the 0.35 cutoff on the YOLOv8 ONNX path (overlapping boxes, blink near the threshold).
- #151: the tracker copies the detection position each tick, so box-height range wobble becomes metres and fake speed.

## After the gate, not before

The file bus is the real engage risk:

- #123: the mod writes `gvd_ego.json` non-atomically (torn reads).
- #143: the supervisor tick's `atomic_write_json` `open()` can stall 13-81 ms, which can exceed the heartbeat period.
- #130: the live supervisor tick rate vs the mod echo rate is not measured (gap-run disengage risk).
- #126: the Lua command-stream dead-man brakes at speed (brake 1 between 0.35 and 1.0 s).

That work is the PR after a boring shadow log, not before it, and not in a docs diff.
