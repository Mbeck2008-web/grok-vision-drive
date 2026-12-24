# LOCAL_AGENT.md - GVD cheat sheet for a local model

For any small local model (for example a 4-bit model) that runs on a second PC and has
remote shell access to the Windows PC that runs BeamNG and Grok Vision Drive (GVD).
Read this file first. It routes you to every GVD subsystem. Keep outputs small.
Longer setup detail lives in `AGENTS.md`; product detail lives in `README.md`.

## 0. Hard rules

- Never kill, restart, or close a live BeamNG session to swap files. Attach to it.
- Never call `BeamNGpy.close()`. `q` in the supervisor quits GVD only, not BeamNG.
- Safety path is sacred: heartbeat, AEB, engage, deadman. Do not weaken it.
- sha256-pinned files (checked by `scripts/test_trainer2_stop_events.py`):
  `python/control/actuate.py`, `python/planning/path_predictor.py`,
  `python/perception/pipeline.py`, `python/perception/cipv.py`.
  Do not edit them unless the task explicitly says so; then update the pins on purpose.
- Never push to main, force-push, or merge. Work on a branch `gvd/<topic>` off latest main.
- Never claim a live result you did not see. Offline green is not a live prove.
- ASCII only in prints and docs (Windows console is cp1252).

## 1. Default reference hardware budget

From `config/hardware.yaml` (profile `gtx_1080_ti`):

| Item | Limit |
| --- | --- |
| dGPU | GTX 1080 Ti 11 GB, shared with BeamNG, Pascal = FP32 only |
| Vision / RV inference | <= 4 GB VRAM (`max_inference_vram_gb`) |
| Live input long side | ~640 px (`live_input_long_side`) |
| Supervisor | CPU process, RSS > 12 GB is a bug |
| Models | YOLO-class small only (for example YOLOv8n); no heavy s+ models live |
| Clip encode | Intel UHD / QSV (`h264_qsv`), not NVENC by default |
| Data disk | `GVD_DATA_DIR`; stop under 20 GB free |

## 2. Routing table - every subsystem

| Subsystem | Code | Entrypoints / tests |
| --- | --- | --- |
| Live supervisor | `python/run_vision.py` | `play_gvd_tech.bat`, `play_gvd.bat`; `python -m python.run_vision --backend beamngpy` |
| Actuation (BeamNGpy or cmd-json) | `python/control/actuate.py`, `python/control/echo_link.py` | `scripts/test_m3_actuate.py` |
| Safety: heartbeat / AEB / engage | `python/control/engage_io.py`, `python/control/override.py`, `python/control/launch_guard.py`, `python/runtime/frame_gate.py`, `python/runtime/shadow.py`, `python/collect/tech_watchdog.py`, `scripts/bot_engage.py` | `scripts/test_control_safety_fuzz.py`, `scripts/test_runtime_safety_fuzz.py`, `scripts/test_rv_safety_isolation.py` |
| Cameras / sensors / nav | `python/sensors/cameras.py`, `python/sensors/tech.py`, `python/sensors/rig_overrides.py`, `python/nav/pin_router.py`, `config/cameras.yaml`, `config/tech.yaml` | `scripts/test_sensors_nav_fuzz.py`, `scripts/test_cam_rig_validator.py` |
| Perception: lanes, detectors, tracks | `python/perception/lanes.py`, `python/perception/detect.py`, `python/perception/pipeline.py`, `python/perception/cipv.py`, `python/perception/track.py`, `python/perception/road_model.py` | `scripts/test_painted_lanes.py`, `scripts/test_yolo_nms.py`, `scripts/download_yolov8n.py` |
| Occupancy | `python/perception/occ_ego.py`, `python/perception/occ_sparse.py`, `python/train/occ_train.py`, `python/data/occ_shards.py` | `scripts/test_occ_ego.py`, `scripts/test_occ_net.py` |
| Planning / path predictor | `python/planning/path_predictor.py`, `python/planning/corridor.py`, `python/planning/speed.py` | `scripts/test_path_predictor.py`, `scripts/test_planning_safety_fuzz.py` |
| 8-camera recorder / collect | `scripts/collect_scene_lanes.py`, `python/collect/recorder_v4.py`, `python/collect/auto_mode.py`, `python/collect/stepped.py` | `scripts/validate_scene_lanes.py`, `scripts/test_collect_tick.py` |
| Data layouts / IO | `python/data/raw_frames.py`, `python/data/data_root.py`, `scripts/migrate_raw_layout.py`, `python/tools/clip_curator.py` | `scripts/test_raw_frames.py`, `scripts/test_migrate_raw_layout.py` |
| Supervised training | `python/train/train_scene.py`, `python/train/train_e2e.py`, `python/train/fit.py`, `python/train/checkpoint.py` | `scripts/test_train_labels_fuzz.py`, `scripts/test_train_guards_fuzz.py` |
| Trainer 2.0 recipe | `python/train/trainer2_recipe.py`, `python/train/trainer2_split.py`, `python/train/stop_events.py` | `scripts/test_trainer2_recipe.py`, `scripts/test_trainer2_stop_events.py` |
| Model size tiers | `python/train/model_size.py` | `scripts/test_model_size_presets.py`, `scripts/test_gpu_model_size.py` |
| Closed-loop RL | `python/rl/continuous_session.py`, `python/rl/continuous_logger.py`, `python/rl/checkpoint_selector.py`, `python/rl/prioritized_replay.py`, `python/rl/safety_weighted_loss.py` | `scripts/test_rl_contract_fuzz.py`, `scripts/test_rl_continuous_session.py` |
| Mistake taxonomy (directional, 39 labels) | `python/rl/mistake_flagger.py`, `python/rl/curriculum_scheduler.py`, `python/rl/contract_adapters.py` | `scripts/test_rl_curriculum_scheduler.py` |
| Hindsight relabeling | `python/collect/route_hindsight.py`, `scripts/label_route_intent.py` | `scripts/test_route_hindsight.py` |
| RL View (mistake vs hindsight ideal) | `python/viz/rl_view.py` | `scripts/test_rl_view.py` |
| Eval scorecard | `python/eval/drive_metrics.py` | `scripts/test_drive_metrics.py` |
| Reality View 3D splats | `python/viz/reality_view_c.py`, `python/viz/rv_splat_sort.py`, `python/viz/rv_distance_density.py`, `python/viz/rv_far_view.py`, `python/viz/rv_ceiling_fade.py`, `python/viz/rvcomp/` | `scripts/test_rv_contract.py`, `scripts/test_rv_splat_sort.py`, `scripts/test_rv_distance_density.py` |
| RV 15 s BEV memory / bundles / tiers / diffusion | `python/viz/rv_clip_bundle.py`, `python/viz/rv_bundle_saver.py`, `python/viz/rv_model_tiers.py`, `python/viz/rv_offline_rerender.py`, `python/data/rv_support_mask.py` | `scripts/test_rv_bundle_saver.py`, `scripts/test_rv_offline_rerender.py` |
| Viz stage / ribbon / road-plane overlay | `python/viz/stage.py`, `python/viz/scene_ribbon.py`, `python/viz/road_plane_projector.py`, `cpp/` | `scripts/test_gvd_viz_stage.py`, `scripts/test_viz_fsd_ribbon.py` |
| Desktop / training UIs | `python/train/status_window.py`, `python/viz/nerd.py`, `beamng_mod/ui/`, `beamng_mod/scripts/gvd/modScript.lua` | `scripts/test_train_panel.py`, `scripts/test_gvd_ui_app.py` |
| Remote status files | `python/debug/remote_status.py`, `scripts/gvd_status.py` | `scripts/test_remote_debug.py` |
| Run handoff for unattended runs | `python/common/run_handoff.py` | `scripts/test_local_agent_kit.py` |
| BeamNG mod | `beamng_mod/` | `scripts/test_gvd_docs_dir.py` |

## 3. Common commands (Windows: `py -3`, Linux: `python3`)

Collect (BeamNG.tech must already be running; attach, never launch a second one):

    py -3 scripts\collect_scene_lanes.py --check-maps --maps west_coast_usa,italy
    py -3 scripts\validate_scene_lanes.py --strips <data dir>\scene_lanes

Train with BeamNG closed (dry-run, then sanity, then full):

    py -3 -m python.train.train_scene --strips <data dir>\scene_lanes --cams main --heads lane_gt --cache <cache dir> --dry-run

Live drive:

    py -3 -m python.run_vision --backend beamngpy --lane-source scene --scene-onnx <data dir>\models\e2e_scene.onnx --hz 10

Status files written under the data dir: `python/debug/remote_status.py` documents them
(collect, train heartbeat, live supervisor status).

## 4. Verify new code

Fast targeted gate (routes changed files to matching tests, prints compact JSON):

    python scripts/gvd_verify.py --json
    python scripts/gvd_verify.py --files python/perception/lanes.py --json
    python scripts/gvd_verify.py --since origin/main --json
    python scripts/gvd_verify.py --all-fast --json

Options: `--timeout SEC` (per test, default 120), `--no-git`. Exit 0 only if all pass.
JSON keys: `ok`, `passed`, `failed`, `duration_s`, `checks` (each `name`, `ok`, `rc`,
`duration_s`, `tail`), `files`, `safety_pin`.

Full offline suite (slow): `python scripts/run_offline_suite.py`.

CI rules (`.github/workflows/tests.yml`):

- The Linux `offline` job runs `scripts/run_offline_suite.py`; every scripts/test_*.py runs.
- GitHub Actions does not install `pytest`. Tests must run standalone with a stdlib
  fallback and a `main()`.
- The Windows `rv-contract-windows` job runs `python scripts/test_rv_contract.py` under cp1252.
- Run tests yourself with `PYTHONIOENCODING=cp1252` to catch non-cp1252 prints.
- `requirements.txt` is the only requirements file (`scripts/test_requirements_single.py`).

Always-on checks for any change:

    python scripts/test_cp1252_prints.py
    python scripts/test_trainer2_stop_events.py
    python scripts/test_local_agent_kit.py

## 5. Unattended run workflow

A small local model should not sit in memory while a long run uses the GPU.

1. Pick a run directory, for example `<data dir>/runs/<run_id>`.
2. Launch training / RL / eval in the background on the GVD PC. The run (or a wrapper)
   writes crash-safe handoff files with `python/common/run_handoff.py`:
   - `write_status(run_dir, run_id=..., kind=..., state="running", step=..., metrics=...)`
     rewrites `status.json` while the run goes.
   - `write_run_summary(run_dir, run_id=..., kind=..., state="done", metrics=...,
     top_mistakes=..., clip_paths=..., next_hints=...)` writes `run_summary.json`
     at the end, kept at or under 2048 bytes.
   - `kind` is one of `train`, `rl`, `rl_eval`, `eval`, `collect`, `rv`, `other`.
   - `state` is one of `starting`, `running`, `paused`, `done`, `failed`, `stopped`.
   - Writes are atomic; NaN and +-inf become `null`; bad kinds, states, or types raise
     `HandoffError`.
3. Unload the local model to free VRAM / RAM on its own PC.
4. Later, reload the model and read one small JSON object:

       python python/common/run_handoff.py --read <run_dir>

   Output: `{"status": ..., "summary": ..., "warnings": [...]}`. Exit 0 if either file
   was read, 1 if neither exists. Corrupt or missing files give `null` plus a warning,
   never a crash.
5. Decide the next step from the summary (metrics, top mistake labels, clip paths,
   next hints). If the summary says `"truncated": true`, some list items were dropped
   to fit the byte cap; open the run directory for details only if needed.

## 6. Working loop for new code

1. `git fetch origin && git switch -c gvd/<topic> origin/main`.
2. Reproduce the problem; write a failing test first.
3. Make the smallest fix. Do not rewrite working code.
4. `python scripts/gvd_verify.py --json`. Fix until `ok` is true.
5. Commit, push the branch, report the head SHA and the real test output.

## 7. Where to look when stuck

| Question | File |
| --- | --- |
| Install and first run on a new PC | `AGENTS.md` |
| Product behavior, CLI flags, proven vs unproven | `README.md` |
| Debugging a failed run | `DEBUGGING.md` |
| Planned work | `docs/ROADMAP.md` |
| State bus schema between mod and supervisor | `docs/gvd_state_schema.md` |
| Trainer 2.0 design | `docs/specs/trainer_2.md` |
| Reality View 3D splats design | `docs/specs/reality_view_3dgs.md` |
| Labels v4 | `docs/specs/labels_v4.md` |
| GPU tiers | `docs/research/gpu_tiers.md` |
| Shadow gate | `docs/SHADOW_GATE.md` |
| Drive log format | `docs/DRIVE_LOG.md` |

Rules of thumb:

- Prefer reading a small JSON or the tail of a log over dumping whole files.
- Report exact commands and real output. Never invent test results.
- One GPU job at a time on the GVD PC.
- If a change touches safety files, say so explicitly in the report.
