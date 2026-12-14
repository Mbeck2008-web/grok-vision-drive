# Grok Vision Drive (GVD)

Grok Vision Drive is a camera-only drive-assist toy for BeamNG.drive and BeamNG.tech. It reads camera pictures, finds the lane, plans a short path, and is built to steer the car in the game (unproven). It is for entertainment. It is not a controller for a real car, it is not a driver aid, and it is not Tesla FSD. The license is PolyForm Noncommercial 1.0.0.

This is an **alpha** (`VERSION` 1.7.14). It may break.

## What is proven

Every feature in this README carries exactly one status label:

- **Proven live on the dev PC**: a log or clip from the dev PC, under `GVD_data` on its data drive or in this repo, shows it working.
- **Proven live: recording only**: a live run on the dev PC recorded data with it. Nothing about GVD driving the car is proven by that run.
- **Offline smoke only**: an offline test in `scripts/` exercises it without BeamNG and without a GPU. GitHub Actions runs those tests (`.github/workflows/tests.yml`). It has not been confirmed in a live game.
- **Unproven**: nothing on file shows it working yet.

One feature is proven live, and only for recording: the command-line collector, `scripts/collect_scene_lanes.py`. The rec2 and rec3 runs recorded on the dev PC on 2026-10-19 while BeamNG's AI drove. Evidence: `GVD_data\logs\rec3_20261019.txt` and `GVD_data\scene_lanes_rec3\collect.json` on the dev PC's data drive. rec3 ran an earlier build of the collector, from branch `collector-spawn-crash-fix` (6a07d65). Newer versions of that build's paint-coverage spawn filter and weave guard merged to main in PR #94; on main they are `python/collect/spawn_mix.py` (`SpawnDeck`, `min_paint_cov`) and `scripts/collect_scene_lanes.py` (`weave_paint_min`). Everything about GVD driving, including Alt+G, the in-game ribbon, the eight-camera drive and force feedback, is **Unproven**. Live BeamNG.tech driving by a trained model is not proven yet. Force feedback and the steering-takeover fix are not live-tested.

GVD enters **beta** when a trained model drives the car in BeamNG. The next proof before that, and what it leaves out, is written down in [docs/SHADOW_GATE.md](docs/SHADOW_GATE.md).

Trainer collapse fixes and event masking (`--mask-events`, `python/train/event_mask.py`) merged to main in PR #87 on 2026-10-20. That is trainer code; it is not evidence that a model drives.

## What's on main, and what isn't

This list matches `main` as of the commit that last updated this README. Features below are in the tree (code and/or specs). Live BeamNG gates stay largely unproven; see [What is proven](#what-is-proven).

**On main**

- Eight-camera BeamNG.tech capture and the 2272×192 stitch, including the wide-camera near-range lane-point gate (9 m ahead, 5 m to the side).
- Recorder v2 (`scripts/collect_clips.py`): many 30–60 s lossless clips, all eight cameras with training-only depth and semantics, optional chase camera, a stop file, and a Tech watchdog. Clip QC is `scripts/qc_clips.py`.
- Labels v4 pieces: the recorder (`python/collect/recorder_v4.py`) writes signals and traffic brake lights; offline `scripts/label_route_intent.py` writes `intent.jsonl` (route-hindsight) and `scripts/label_stoplines.py` writes the stop-line sidecar; `road_edge` is an opt-in trainer head, not a recorder output. Spec: [docs/specs/labels_v4.md](docs/specs/labels_v4.md).
- Scene net with optional aux depth/semantics, an opt-in `depth_hires` head (48×64), and opt-in `--route-cond`. SSL stem pretraining is default-on for real scratch-backbone `train_scene` runs (`--no-ssl-pretrain` skips it; it is off for `--init-stem`, `--dry-run`, `--sanity`, a non-scratch `--backbone`, and resume). `--holdout-cells` exits 2 unless `--no-ssl-pretrain` (or an `--init-stem` built without the held-out cells) is also passed.
- Trainer 2.0 spec ([docs/specs/trainer_2.md](docs/specs/trainer_2.md)) plus library modules and offline tests for split manifests, GradNorm, warmup+cosine LR, stop-event metrics, and merge/naming bars. The `--recipe trainer2` curriculum runner is not on main yet.
- Reality View contract, a default-off `--reality-view` child-process boundary, an offline CPU option C prototype, an A-generator for SH0 Gaussians, and a bench-only radix splat sort. The live GVD VISION pane is still the placeholder from PR #242 until a live predicted-depth source and a renderer graduate. Spec: [docs/specs/reality_view_3dgs.md](docs/specs/reality_view_3dgs.md).
- Display-only GPS route intent on the LIVE tab ([docs/SPEC_route_conditioning.md](docs/SPEC_route_conditioning.md)), and an opt-in drive log (`--drive-log`, [docs/DRIVE_LOG.md](docs/DRIVE_LOG.md)).
- Learned lanes behind `--learned-lanes` (default off; no held-out win versus Hough yet).
- Sparse occupancy net (camera-only, [docs/specs/occ_sparse.md](docs/specs/occ_sparse.md)): on main as a module and tests, not the live occupancy display (that tab still uses tracks).
- C++ visualizer `gvd_viz` as a disabled option (`--enable-viz-cpp`).

**Not on main / still in progress** — do not treat these as shipped:

- Reality View side and rear geometry (road-snap can lay walls, curbs, and cars on the ground and throw them outward).
- Multi-camera Reality View fusion, and wiring the Model 3 ego mesh into that chase render.
- A mean-flow (or other) fill model that paints over holes in the Reality View image.
- Turn-by-turn directions and a map-pin destination.
- Trainer 2.0 `--recipe trainer2` curriculum runner (PR #269).
- A BEV LSS head (PR #241).
- Optional long highway clips in the recorder (PR #276).

## Quick start

Windows. You do not need an administrator account. The full agent procedure (Tech launch flags, data disk, collect, validate, train) is [AGENTS.md](AGENTS.md). Shell debugging is [DEBUGGING.md](DEBUGGING.md).

1. Run `install.bat`, then enable **Grok Vision Drive** in the BeamNG Mod Manager.
2. BeamNG.tech (eight cameras): start one game with `BeamNG.tech.exe -tcom -console -gfx vk` (Vulkan, port 25252; see [Renderer](#renderer-vulkan--gfx-vk)), then run `play_gvd_tech.bat`.
   The Tech path requires beamngpy 1.36+ (BeamNG.tech 0.39); install `requirements-beamng.txt`.
   BeamNG.drive (one window capture): run `play_gvd.bat`.
3. The **GVD VISION** window opens. Add the **GVD** app in BeamNG's UI Apps.
4. Press **Alt+G** in the game (or **Ctrl+Alt+G**, or the app's ENGAGE button) to engage. Press Alt+G again, steer, or press a pedal to take over.
5. Press `q` or Esc in GVD VISION to quit the supervisor. BeamNG stays open.

**Unplug any steering wheel before you engage**, including force feedback wheels. Turning force feedback off is not enough. A connected wheel can overwrite GVD's steering.

## UI guide

### GVD VISION window (supervisor)

`python/run_vision.py --viz` opens one OpenCV window named **GVD VISION**. The left part is Reality View, the default main view. Today that live pane is still a placeholder (PR #242) until a live predicted-depth source and a renderer graduate; see [Reality View](#reality-view). The old classic stage view (ice-blue ribbon) is a disabled option, unlocked with `--view classic --enable-classic-view` (or `viz.classic_view_enabled: true`). The right part is the nerd panel with tabs.

![Classic stage view (disabled option)](docs/img/viz-ribbon.png)

*Classic stage view (disabled option). Offline render of the old GVD VISION stage (chase 3/4). The blue ribbon is as wide as the ego box and has no dashed center line. It shows camera and model detections only, not BeamNG ground truth. This frame is shadow mode: the model is watching. Low confidence dims the ribbon instead of printing overlay text such as `LOW conf=0.12`; gating, engage, and AEB are unchanged. Live driving is unproven. Not a live capture.*

![GVD VISION at an intersection, offline render](docs/media/gvd_viz_intersection_stage.png)

*Offline render of the GVD VISION stage from the GVD UI code. Not live gameplay.*

#### Stage elements

| Element | What it shows | Default | Status |
| --- | --- | --- | --- |
| Glance word | `OFF` / `ON` / `HOLD` / `DRIVE` / `MISMATCH`. HOLD covers preview, veto, AEB and a stale heartbeat. DRIVE needs a live apply. The in-game app and strip use the same word. | shown | Offline smoke only |
| Perceived-lane ribbon | A solid blue band as wide as the ego vehicle. It starts at the bumper at full ego width and follows the lane the cameras or model see. No dashed line down the middle. Confidence below 0.40 dims the ribbon to about 40% opacity instead of drawing confidence text on the camera, clip, or stage. Shadow mode shows a SHADOW tag (BeamNG AI driving, model watching). Live driving is unproven. | on (VIZ `corridor ribbon`) | Offline smoke only |
| Lane overlays | Seen and predicted lane lines, yellow and white. A line stops where the lane cannot be seen or predicted. Merges, exits and through lanes are drawn by role. | on (VIZ `lane paint`) | Offline smoke only |
| Curbs | Warm grey-red line 0.4 m outside the outermost real line. Predicted, not detected. | on with lanes | Offline smoke only |
| Agent boxes | Empty solid boxes for tracked cars. `LEAD` on the closest in-path vehicle, `BRAKE` when it is a hazard. | on (VIZ `track boxes`) | Offline smoke only |
| Stop bar, sign and light glyphs | Stop line and sign/light marks from perception. | on (VIZ `signs / lights`) | Offline smoke only |
| Forecast lines | Thin predicted paths for other agents. | on (VIZ `forecast fans`) | Offline smoke only |
| `cam_main` PIP | Small main-camera picture, top left, with a center cross. | on (VIZ `cam_main PIP`) | Offline smoke only |
| View mode | Chase 3/4 bird view just behind the car, or a top-down BEV. Key `T` switches. | chase | Offline smoke only |

GVD has no map widget in the supervisor. The "map" is the stage view above. The LIVE tab can print a `nav` GPS route-intent line on Tech (`python/sensors/route_intent.py`); it is display only and is not a steering, stopping, or lane-choice command. A map-pin destination and turn-by-turn routing are not on main.

#### Nerd panel tabs

Tabs run in this order: **LIVE, DRIVE, VIZ, MODEL, CAMS, AUTO, KEYS**. Click a tab, or use the keys below. `[` and `]` (or Tab) cycle.

| Tab | Key | What it holds | Status |
| --- | --- | --- | --- |
| LIVE | (default) | Text readout: policy, engage, disengage reason, loop/camera Hz, infer/grab/viz ms, heartbeat ms, VRAM, camera health, lane confidence, ego speed and pedals, planner, TTC and AEB, path confidence, actuator, clip trigger. Recording buttons at the bottom. | Offline smoke only |
| DRIVE | `D` | Live gates, actuator channels, planner and AEB knobs, plus a pedal graph. | Offline smoke only |
| VIZ | `G` | Overlay layer toggles. | Offline smoke only |
| MODEL | `M` | Detector and E2E model pickers from `models/`. | Offline smoke only |
| CAMS | `A` | 3x3 camera wall with an empty center. A missing camera stays a labelled empty slot. The grid blit drops under 8 Hz. | Offline smoke only |
| AUTO | `U` | Automatic Mode (see below). | Offline smoke only |
| KEYS | `?` | Key help. | Offline smoke only |

In DRIVE, VIZ and MODEL: `j`/`k` (or Up/Down) select a row, `h`/`l` (or Left/Right) nudge it, Enter or Space toggles. Each row also has clickable `-` and `+` buttons.

**DRIVE tab rows** (all reset each supervisor start):

| Row | Does | Default | Range | Status |
| --- | --- | --- | --- | --- |
| drive on preview path | Allow actuation on a preview path | off | | Offline smoke only |
| force engage | Debug: treat as engaged without Alt+G | off | | Offline smoke only |
| ignore player override | Wheel and pedals do not disengage | off | | Offline smoke only |
| veto holds, no disengage | A veto brakes but engage stays | off | | Offline smoke only |
| policy | `session` / `modular` / `e2e` / `shadow` | session | | Offline smoke only |
| steer / throttle / brake channel | Zero that channel | on | | Offline smoke only |
| steer gain | Multiply steer | 1.0 | 0 to 2.5 | Offline smoke only |
| max \|steer\| | Clamp steer | 1.0 | 0.1 to 1.0 | Offline smoke only |
| invert steer | Flip steer sign | off | | Offline smoke only |
| hold brake | Throttle 0, brake 1 | off | | Offline smoke only |
| freeze last cmd | Repeat the last command | off | | Offline smoke only |
| AEB | Automatic emergency brake | on | | Offline smoke only |
| AEB TTC s | Brake below this time to collision | 1.2 | 0.4 to 3.0 | Offline smoke only |
| CIPV / lead | Use the lead car | on | | Offline smoke only |
| speed cap m/s | Cap target speed | 18 | 2 to 30 | Offline smoke only |
| cruise override | Fixed target speed | off (8 when turned on) | 0 to 25 | Offline smoke only |
| corridor width m | Planner corridor width | 2.0 | 1.2 to 4.0 | Offline smoke only |
| veto lane_conf min | Veto below this lane confidence | 0.25 | 0 to 0.95 | Offline smoke only |
| use lane paint | Off falls back to the preview path | on | | Offline smoke only |
| use detector tracks | Off removes CIPV and AEB from YOLO | on | | Offline smoke only |

The DRIVE tab also draws a **pedal graph**: throttle against path length, and brake against planner brake. Newest sample is on the right. Status: Offline smoke only.

**VIZ tab rows:**

| Row | Default | Key | Status |
| --- | --- | --- | --- |
| dense overlay (turns the annotation rows on together) | off | | Offline smoke only |
| corridor ribbon | on | | Offline smoke only |
| lane paint | on | | Offline smoke only |
| track boxes | on | | Offline smoke only |
| signs / lights | on | | Offline smoke only |
| forecast fans | on | | Offline smoke only |
| cam_main PIP | on | | Offline smoke only |
| dense HUD | on | | Offline smoke only |
| occupancy (from tracks, not a learned grid) | off | `1` | Offline smoke only |
| detector boxes in PIP | off | `2` | Offline smoke only |
| lane polynomials | off | `3` | Offline smoke only |
| camera FOV | off | `4` | Offline smoke only |
| planner samples | off | `5` | Offline smoke only |
| track ids | off | | Offline smoke only |
| velocity ticks | off | | Offline smoke only |
| camera strip (tiny bottom row) | off | | Offline smoke only |
| review capture | off | `R` | Offline smoke only |

Key `0` hides every layer and shows the clean stage only.

**MODEL tab rows:** `detector` (default `auto`; the shipped YOLOX-Nano ONNX, or another YOLOX/YOLOv8 file in `models/`, or synthetic/empty) and `e2e` (default `auto`; an `e2e*.onnx` in `models/`, or the numpy stub). Status: Offline smoke only.

#### LIVE tab recording buttons

| Button | Does | Default | Status |
| --- | --- | --- | --- |
| Status mark | Green when recording, red when off. Text says `recording on` or `recording off`. | off | Offline smoke only |
| Start recording | Writes one 2272x192 strip JPEG plus one `state.jsonl` line per tick. Engage does not start or stop it. | | Offline smoke only |
| Stop recording | Stops writing. Files stay. | | Offline smoke only |
| Folder line | Click to pick a folder. The choice is remembered in `Documents/GVD/gvd_strip_record.json`. | `Documents/GVD/scene_strips` | Offline smoke only |
| Free up space | Arms a delete. Nothing is deleted yet. | | Offline smoke only |
| Confirm | Deletes the training files in that folder only. | | Offline smoke only |

#### AUTO tab: Automatic Mode

Automatic Mode records while BeamNG's own AI drives. BeamNG's AI steers. Every saved tick is labelled `driver=beamng_ai`. The tab and the command line start the same collector, `scripts/collect_scene_lanes.py`. The live runs so far (rec2, rec3) were started from the command line, not from this tab, so the Automatic Mode buttons have only passed offline tests (Offline smoke only). What has run live is the command-line collector, `scripts/collect_scene_lanes.py` (Proven live: recording only, see the CLI table).

| Control | Click does | Default | Status |
| --- | --- | --- | --- |
| Start | Starts the collector process | | Offline smoke only |
| Stop | Writes a `STOP` file and ends the collector. BeamNG stays open. | | Offline smoke only |
| map | Cycles current / west_coast_usa / italy / east_coast_usa / utah / jungle_rock_island | current | Offline smoke only |
| maps | Toggles a rotation over the three default maps (west_coast_usa, italy, east_coast_usa). utah and jungle_rock_island stay on the `map` cycle but have no bundled road dump and will `spawn_failed` until one exists. | current | Offline smoke only |
| route | Cycles span / waypoints / random | span | Offline smoke only |
| excursion | Toggles weaves and lane changes | on | Offline smoke only |
| speed | Raises the top of the speed range by 1 m/s, up to 30 | 8-17 m/s | Offline smoke only |
| time | Toggles a 45-minute run and run until disk floor | 45 min | Offline smoke only |
| cameras | Cycles all / main,narrow,wide | all | Offline smoke only |
| traffic | Toggles AI traffic | off | Offline smoke only |
| weather | Cycles sky / clear / rain / fog | sky (unchanged) | Offline smoke only |
| time of day | Cycles sky / 0.25 / 0.5 / 0.75 day fraction | sky (unchanged) | Offline smoke only |

Readouts under the buttons: `Automatic Mode recording|stopped`, `minutes`, `frames`, `disk` (GB written), `free` (GB free on the data disk), `AI` mode and speed, `driver=beamng_ai`, and `error`. They come from `GVD_data\status\collect.json` on the data drive. The collector stops when the data disk drops under 20 GB free.

Do not run Automatic Mode while the supervisor is also attaching cameras.

#### Keys

| Key | Does | Status |
| --- | --- | --- |
| `q`, Esc | Quit the supervisor. Disconnects only; BeamNG keeps running. | Unproven |
| `V` | Show or hide the nerd panel | Unproven |
| `?` | KEYS tab on/off | Unproven |
| `D` `G` `M` `A` `U` | DRIVE, VIZ, MODEL, CAMS, AUTO tab | Offline smoke only |
| `[` `]`, Tab | Previous / next tab | Offline smoke only |
| `j` `k` `h` `l`, arrows, Enter, Space | Select, nudge, toggle a row | Offline smoke only |
| `0`-`5` | Clean stage, or toggle debug layers 1-5 | Unproven |
| `T` | Chase view / BEV | Unproven |
| `C` | Request a manual clip | Unproven |
| `R` | Review capture on/off | Offline smoke only |

Review capture (`R`) writes `Documents/GVD/review/<UTC stamp>/tick_NNNNNN.json` and one `tick_NNNNNN_<camera>.jpg` per camera. Clips go to `Documents/GVD/clips`.

**C++ visualizer (M1, disabled option).** `--viz-cpp` alone does not open it. With `--enable-viz-cpp` (or `viz.cpp_viz_enabled: true`, literal true only) it sends a perception-only scene message per tick over localhost UDP to `gvd_viz`, a separate C++/OpenGL app with the early-FSD-beta look, and starts it if it has been built under `cpp/viz/build`. Sending never blocks the loop: frames are dropped when the app is slow or missing. Build: `cmake --preset windows-msvc && cmake --build --preset windows-msvc` in `cpp/viz`. Live lanes draw white until perception reports paint colour. Spec: [docs/specs/viz_cpp.md](docs/specs/viz_cpp.md).

### In-game GVD app

A BeamNG UI app named **GVD** (330x440, bottom left by default).

![GVD app, standby, synthetic render](docs/media/gvd_ingame_ui_synthetic.png)
![GVD app, DRIVE, synthetic render](docs/media/gvd_ingame_ui_drive_synthetic.png)

*Synthetic renders of the app's CSS, not live captures.*

| Element | Does | Default | Status |
| --- | --- | --- | --- |
| Link badge | `link live` / `link stale` / `link mismatch`. Mismatch means Python and Lua use different `Documents/GVD` folders, and actuation is refused. | | Unproven |
| State bar | Glance word and the reason (for example a dead-man note) | | Unproven |
| ENGAGE / DISENGAGE (ALT+G) | Toggles engage, same as Alt+G | disengaged | Unproven |
| WHEEL / PEDALS | Wheel, gas and brake bars, plus the applied values | | Unproven |
| VIEW: Path | World ribbon on/off | on | Unproven |
| VIEW: Ghosts | Track hulls on/off | off | Unproven |
| POLICY: modular / e2e / shadow | Session request to the supervisor | none (the supervisor's `--policy`) | Unproven |
| SENSING: 1 / 2 | Ask GVD VISION to move to monitor 1 or 2 | none (`--viz-screen auto`) | Unproven |
| + nerd | Rate, GPU, detector, actuator, clips, heartbeat, bus lines | closed | Unproven |

The world drawing in the game ("dual-viz") is an ice-blue ribbon on the pavement along the path, track hulls, and a small ice underglow under the car while engaged. Status: Unproven.

A second app, **gvd_strip**, is a one-line strip: `GVD <mode> <Hz>Hz TTC <s> N=<tracks>`, coloured by the glance word. Status: Unproven.

Engage keys come from `beamng_mod/settings/inputmaps/keyboardGvd.json`: **Alt+G**, with **Ctrl+Alt+G** as a fallback. GVD does not bind Alt+A; that is a stock BeamNG key. Status: Unproven.

### GVD TRAIN window

`python -m python.train.train_scene` opens a window named **GVD TRAIN** in the supervisor's colours. `--no-panel` skips it. `--autostart` starts without the button.

| Element | Does | Status |
| --- | --- | --- |
| recorded | Hours and minutes of recorded driving, summed from `dt_s` in `state.jsonl` | Offline smoke only |
| step | Step / total steps | Offline smoke only |
| time left | Estimated time left | Offline smoke only |
| loss | Latest loss | Offline smoke only |
| lr | Learning rate | Offline smoke only |
| steps/s | Training speed | Offline smoke only |
| VRAM or RAM | Memory in use; the CPU path is marked `not recommended` | Offline smoke only |
| device, batch | Device and batch size | Offline smoke only |
| params | Scene-net parameter count (says `approximate` before the weights are built) | Offline smoke only |
| Start | Begins a run | Offline smoke only |
| Pause | Writes a pause checkpoint beside the strip folder; the panel says `paused` | Offline smoke only |
| Loss graph | Loss for the steps of this run. Shows `loss idle` before a run. This is the only graph in the window. | Offline smoke only |

### Status files and the status command

One command prints everything that is running or ran last:

```
py -3 scripts\gvd_status.py
```

It reads `GVD_data\status` and `GVD_data\eval` on the data drive and prints collect, train, metrics, crash, live, validate, eval and free disk. Status: Offline smoke only.

| File (under `GVD_data\status\` on the data drive) | Written by |
| --- | --- |
| `collect.json` | Collector heartbeat: frames, disk, free space, AI state, driver |
| `train_heartbeat.json` | Trainer heartbeat, about every 30 s |
| `metrics.jsonl` | Trainer metrics every N steps (`--metrics-every`, default 10) |
| `train_crash.txt` | Trainer exception and the last batch |
| `live.json` | Live supervisor status |
| `validate/` | `scripts/validate_scene_lanes.py` report |
| `holdout_cells.json` | Saved spatial holdout cells |

The game bus lives in the running product's `Documents/GVD` folder (`%LOCALAPPDATA%\BeamNG\BeamNG.tech\current\Documents\GVD` for Tech): `gvd_state.json` (Python, every tick, carries the heartbeat), `gvd_engage.json` (Lua), `gvd_cmd.json` (Python command), `gvd_ego.json` (Lua echo), `gvd_ui_prefs.json` (app), `gvd_bot_engage.json` (`scripts/bot_engage.py`). The schema is [docs/gvd_state_schema.md](docs/gvd_state_schema.md).

### Command-line entry points

| Command | Key flags (default) | Status |
| --- | --- | --- |
| `py -3 python\run_vision.py` (supervisor; the `.bat` launchers add `--viz`) | `--viz` (off), `--view` (reality|classic, default from config else reality), `--enable-classic-view` (off), `--reality-view` (off), `--viz-cpp` (off), `--enable-viz-cpp` (off), `--backend auto\|beamngpy\|window\|stub` (auto), `--hz` (15), `--policy modular\|e2e\|shadow` (modular, from `config/control.yaml`), `--lane-source hough\|scene\|gt` (hough), `--learned-lanes` (off), `--scene-onnx` (`models/e2e_scene.onnx`), `--detector` (auto), `--e2e-model` (auto), `--viz-screen auto\|1\|2` (auto), `--viz-fullscreen`, `--encode auto\|qsv\|cpu\|nvenc` (auto), `--gt-log` (off), `--drive-log` (off), `--drive-log-gt` (off), `--foxglove` (off), `--tech-probe`, `--tech-hold`, `--smoke`, `--vision-only`, `--allow-preview-drive` (off), `--allow-synthetic-detect` (off), `--force-engage` (dev only, off), `--no-engage` / `GVD_NO_ENGAGE=1` (hard engage disable, off), `--cam-age-baseline` (cam-age capture baseline: cam-age model / hold off), `--run-seconds` (0 = until stopped) | Unproven |
| `py -3 scripts\collect_scene_lanes.py` (collector) | `--minutes` (45), `--until-disk`, `--map`, `--maps`, `--map-weights`, `--segment-min` (12), `--route span\|waypoints\|random` (span), `--waypoints`, `--speed-min` (unset), `--speed-max` (unset; when set, each clamps every spawn type's range: city 8-14, highway 20-30, ramp 10-18 m/s; off the deck 8-17), `--cameras` (all), `--rates`, `--traffic [N]`, `--respawn-min` (0), `--no-impact-respawn` (impact respawn is on by default), `--time-of-day`, `--weather`, `--no-excursions`, `--weave-guard` (on; `--no-weave-guard` turns it off), `--ego-model` (sbr, the Hirochi eSBR electric), `--ego-config` (`vehicles/sbr/electric_800.pc`, the stock eSBR 800), `--no-vary-env`, `--smoke-s` (60), `--out`, `--data-dir`, `--reload-level`, `--check-maps`, `--list-levels`, `--dump-roads`, `--host`, `--port` | Proven live: recording only (`GVD_data\logs\rec3_20261019.txt`, `GVD_data\scene_lanes_rec3\collect.json`) |
| `py -3 scripts\collect_clips.py` (recorder v2) | `--out` (required), `--clips` (20), `--seed` (0), `--maps` (west_coast_usa,italy,east_coast_usa), `--max-traffic` (6), `--min-s` / `--max-s` (30–60), `--edge-cases`, `--chase-cam` (off), `--gfx` (vk), `--stop-file` (`<out>/STOP`; empty string disables), `--tech-fail-relaunch`, `--tech-relaunch-cap`, `--session-id`, `--long-clips` (0, off until the supervisor passes it), `--long-clip-s` (600,900: 10-15 min regular driving), `--long-clip-highway-frac` (0.7). Extra collector args go after `--`. Each clip is one `collect_scene_lanes.py` process: lossless PNG, all eight cameras with training-only depth/sem, Hirochi eSBR, Vulkan. A highway-loop long clip is planned from the road dump: spawn at a highway end facing along it, drive to the far end, then loop back over non-highway roads (dirt by the dump's road material) on a different route each time, direction alternating, route length 0.4-1.25x the clip's driving budget; the collector takes it as `--route-plan` (a stop the recover does not fix ends the segment; the respawn is then on the route, 40 m past the farthest point reached, up to 3 times, never a deck road; with none left the clip stops), and the recorded ego pose is scored against it (`route_measure` / `route_verdict` in `clip_tags.json`; `long_clips_delivered`, `long_clip_verdicts`, `long_route_totals` in `session.json`, counted after the run). Maps with no highway roam freely (span) and are not skipped. About 5-10 long clips is a recommendation, not a cap. | Offline smoke only in this repo. Offline Reality View stills below were rendered from a rec_v2 clip on the dev PC (`GVD_data\rec_v2_8h_20261124\clips_20261124_223309\clip_015_heavy_traffic_west_coast_usa`); that is recording evidence, not a driving proof. Long-clip route driving is Unproven: not run against a live BeamNG. |
| `py -3 scripts\qc_clips.py <clip-or-session>` | `--write` (off, read-only), `--roads-dir`, `--road-dump`, `--skip-images` | Offline smoke only |
| `powershell -File scripts\rec_loop.ps1` (long-run clip supervisor) | `-LongClips` (8), `-LongClipRange` (600,900), `-Clips` (60), `-Out`. `collect_clips.py` defaults `--long-clips` to 0; this loop passes `--long-clips` / `--long-clip-s` (from `-LongClipRange`) so each batch gets 10-15 min regular-driving clips, and a fresh `--session-id` per launch so the check reads that launch's own session.json. Start-Process uses `-PassThru`, `WaitForExit`, and `Handle` so `ExitCode` is read after exit; a null code is unknown and is checked against the session clip count / stop line, not counted as a halt by itself. | Unproven |
| `py -3 -m python.train.train_scene` (trainer) | see Technical details | Offline smoke only |
| `py -3 scripts\gvd_status.py` | none | Offline smoke only |
| `py -3 scripts\bot_engage.py on\|off` | none | Offline smoke only |
| `py -3 scripts\validate_scene_lanes.py` | `--strips` (required), `--out`, `--montage` (4) | Offline smoke only |
| `py -3 scripts\eval_scene_lanes.py` | `--strips` (required), `--checkpoint`, `--check-targets`, `--out`, `--worst` (8) | Unproven |
| `py -3 scripts\eval_detect.py` | `--images`, `--labels` (required for a real run), `--yolox-nano` (`models/yolox_nano.onnx`), `--yolox-tiny` / `--yolov8n` (optional local weights, not shipped), `--iou` (0.5), `--conf` (0.35) | UNPROVEN (needs labeled images; no GVD holdout score is on file) |
| `py -3 -m python.debug.drive_log_report <log.jsonl>` | none (see [docs/DRIVE_LOG.md](docs/DRIVE_LOG.md)) | Offline smoke only |
| `py -3 scripts\eval_learned_lanes.py` | `--npz-dir` (required), `--onnx`, `--json`. Held-out learned-vs-Hough eval; no winning checkpoint is claimed | Unproven |
| `py -3 scripts\migrate_ckpt_classes.py OLD.npz [NEW.npz]` | `--min-free-gb` (8; low-disk floor, same as the trainer's; 0 disables the floor; non-finite or negative values are an error). Output is create-only: any existing path is refused (exit 2), there is no overwrite flag. Opt-in: maps a 96-output (pre-v2, six classes) epoch checkpoint onto the 80-output head, dropping the removed people class; main's refusal stays the default. See `docs/CKPT_MIGRATE_CLASSES.md` | Offline smoke only |
| `py -3 scripts\relabel_painted.py <root>` | `--zip MAP=PATH`, `--out` (`gt_painted.jsonl`) | Offline smoke only |
| `py -3 scripts\live_lane_test.py` | `--seconds` (30), `--min-in-lane` (80), `--host`, `--port` | Unproven |
| `py -3 scripts\gt_report.py <log>` | `--png` | Offline smoke only |
| `py -3 scripts\run_offline_suite.py` | none | Offline smoke only |
| `install.bat`, `uninstall.bat`, `play_gvd.bat`, `play_gvd_tech.bat` | extra args pass through to the supervisor | Unproven |

## Cameras

The strip is one picture made from all eight cameras. Left to right: repeatL, pillarL, wide, main, narrow, pillarR, repeatR, rear.

![One picture from all eight cameras](docs/stitch-360.png)

The settled game view. Soft Esc parked.

![Settled game view](docs/settled-game.jpg)

### repeatL

![repeatL](docs/cams/repeatL.jpg)

### pillarL

![pillarL](docs/cams/pillarL.jpg)

### wide

![wide](docs/cams/wide.jpg)

The wide camera's lane points feed the planner only in the near field: at most `WIDE_NEAR_MAX_Y_M` = 9 m ahead and 5 m to the side (`python/perception/lanes.py`). Main and narrow own the far road. Wide covers the 22–37.5° side gap between main and the pillars, where the near lane edge and curb sit. Past ~8.4 m one 96 px row of wide jumps to 9.415, 10.7, 12.522, 15.1, 19.283, 26.9 m, so far wide points are dropped. The camera, its mount, and the recorder are unchanged.

### main

![main](docs/cams/main.jpg)

### narrow

![narrow](docs/cams/narrow.jpg)

### pillarR

![pillarR](docs/cams/pillarR.jpg)

### repeatR

![repeatR](docs/cams/repeatR.jpg)

### rear

![rear](docs/cams/rear.jpg)

## Reality View

The left pane of **GVD VISION** is named Reality View and is the default main view (`config/cameras.yaml` `viz.main_view: reality`). Today that live pane is still a placeholder (PR #242). The old ice-blue ribbon stage is a disabled option (`--view classic --enable-classic-view`).

On main, behind a default-off flag (`--reality-view` or `viz.reality_view_enabled: true`), there is a separate-process contract and stub (`python/viz/rv_contract.py`), an offline CPU option C prototype (`python/viz/reality_view_c.py`), an A-generator that builds SH0 Gaussians from predicted depth, RGB and camera `K` (`python/viz/rv_a_gen.py`; hard cap 300,000 points; unknown never surfaces as free space), and a bench-only radix depth sort (`python/viz/rv_splat_sort.py`). None of that is a live, proven renderer in the supervisor, and there is still no live predicted-depth tensor on the exported net (aux depth is training-only; a BEV depth head is not on main). Reality View must not feed AEB, engage, the heartbeat, or the planner.

The stills below are offline CPU previews from a recorded rec_v2 clip (`clip_015_heavy_traffic_west_coast_usa`, 2026-11-24, on the dev PC). They are not live gameplay. No simulator ground truth is drawn. Sources: [docs/img/SOURCE.md](docs/img/SOURCE.md).

![Offline Reality View C prototype, frame 110](docs/img/rv_offline_c_prototype_frame110.jpg)

*Offline preview, not live. Option C prototype already on main (`python/viz/reality_view_c.py`), flag default off. Left: recorded main camera and the scene-net `aux_depth` head (12×16, upsampled). Right: chase-camera reconstruction. The still itself is labelled "OFFLINE PREVIEW, not live".*

![Offline 8-camera Reality View preview, frame 180](docs/img/rv_offline_preview_frame180.jpg)

*Offline preview, not live, same clip, frame 180. An experimental 8-camera fusion with a Model 3 ego overlay (mesh already in `cpp/viz/assets`, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) by David_Holiday; hood badge removed). Multi-camera fusion and this ego overlay are not the live GVD VISION path on main. The right-hand inset is a main-camera-only comparison, not simulator ground truth. Side and rear geometry is still being fixed; a fill model for the holes has not been built.*

![Offline 8-camera Reality View preview, tunnel, frame 40](docs/img/rv_offline_preview_frame040.jpg)

*Offline preview, not live, same clip, frame 40 (tunnel). Same caveats as the frame above.*

## Training-only depth and semantic ground truth

Recorder v2 records training-only depth and semantics on **all eight** cameras (`train_gt: true` in `config/cameras.yaml`). The live attach forces `train_gt` off (`python/sensors/cameras.py`). Driving and inference stay vision-only (colour cameras); nothing here feeds the planner or the live net.

- **Per camera:** `train_gt: true` renders depth and annotation for that camera. A camera without the key stays colour.
- **Outputs** (one file per tick, beside the colour folder), for each of the eight cameras:
  - `raw/<cam>_depth/NNNNNN.png`: uint16 depth in **centimetres**, saturating at 65535 (655.35 m).
  - `raw/<cam>_sem/NNNNNN.png`: uint8 semantic class id (0 = unknown); `sem_classes.json` maps id to the simulator's annotation class name and colour.
- **Optional chase camera:** `scripts/collect_clips.py --chase-cam` also records a recording-only chase (drone) camera, RGB + depth + sem. It is not in `CAM_IDS`, the strip, the live attach, or the model.
- **Tagging and isolation:** these entries carry `"train_only": true` in `state.jsonl`. Raw-image listings, per-row camera lists and the frame cache's camera list exclude `*_depth` / `*_sem`, so the driving cameras and training strips are unchanged.
- **Depth scale is an assumption:** distance is taken as raw depth (0..1) x the camera far plane. This is unverified until a short live smoke run spot-checks a known distance; treat depth values as provisional until then.
- **Training aux (opt-in):** `--aux-depth` / `--aux-sem` add masked losses from those PNGs onto the main-camera stem features (default `12×16` grid). They are never ONNX inputs or default export outputs. Weights (`--aux-depth-weight`, `--aux-sem-weight`) are experimental.
- **Higher-res depth (opt-in):** `--heads ...,depth_hires` with `--aux-depth` replaces the 12×16 aux depth grid with a 48×64 Reality View depth head plus a far/sky class. It is not a live export default.
- **Road-edge (opt-in, separate from paint):** `--heads lane_gt,road_edge` trains a separately named `road_edge` vector (mapped-road left/right at the paint lookaheads). It does **not** fill painted `lane_gt` slots. Absent paint stays masked. Default ONNX stays RGB-only without `road_edge` outputs. Dirt-road generalization is UNPROVEN.

## Renderer: Vulkan (`-gfx vk`)

Start BeamNG.tech with Vulkan: `BeamNG.tech.exe -tcom -console -gfx vk`. GVD's BeamNGpy launch path and `play_gvd_tech.bat` use the same flag. **Proven live: recording only** for a 60 s collector smoke on the dev PC on 2026-10-30. Nothing about GVD driving the car is proven by it.

DX11 vs Vulkan A/B on the dev PC: each run was a 60 s collector smoke on west_coast_usa, 2 traffic cars, `--no-vary-env`, the same spawn (road 897170), eight cameras. A CPU screen recorder (libx264) ran during every run, so these Hz figures are lower than an unrecorded run.

| Metric | DX11 | Vulkan (warm shader cache) |
| --- | --- | --- |
| Collector ticks (Hz) | 8.93 | 9.20 |
| State rows (Hz) | 8.97 | 9.28 |
| `veh_s` p50 / p95 / mean (ms) | 16 / 47 / 20.5 | 15 / 31 / 11.6 |
| `poll_s` mean / p95 (ms), camera poll | 11.1 / 16 | 11.1 / 16 |
| 10 Hz camera rate (unique frames/s) | 8.96 | 9.23 |
| 2 Hz camera rate | 2.00 | 1.95 |
| 1 Hz camera rate | 1.00 | 0.98–1.00 |
| VRAM mean / max (MiB) | 4976 / 5559 | 4265 / 4389 (about 14% lower) |
| GPU utilization mean | 54% | 86% |
| Render FPS instantaneous / average | 29.4 / 30.3 | 55.4 / 62.8 |
| Window clip fps | 31.4 | 39 |
| Dark / missing / unreadable frames | 0 / 0 / 0 | 0 / 0 / 0 |
| New `beamng.log` errors vs DX11 | — | none |
| Crash or device lost | none | none |

Cold start: the first Vulkan launch with an empty shader cache took about 3.5 min (212 s) from collector start to live cameras (DX11 about 46 s, warm Vulkan about 45 s). The level load was slow enough that the collector retried the scenario, and repeatR had 1 dark frame at startup.

How each number was measured:

- Collector ticks Hz: tick count over the time span in `ticks.jsonl`.
- State rows Hz: row count over the time span in `state.jsonl`.
- `veh_s`: per-tick vehicle-sensor time from `ticks.jsonl`.
- `poll_s`: per-tick camera shared-memory poll time from `ticks.jsonl`; the timer granularity is about 15.6 ms.
- Camera rates: unique frames over the time span, per camera rate group.
- Dark / missing / unreadable: a saved PNG is dark when its mean luma is below 10; identical repeats were checked with md5 on every saved PNG.
- VRAM and GPU utilization: `nvidia-smi` sampled at 1 Hz over the driving window.
- Render FPS: BeamNG's `$fps::instantaneous` / `$fps::avg` registry values sampled at 1 Hz.
- Window clip fps: `ffprobe` average frame rate of the 15 s screen recording of the game window.
- Cold start: cameras-live time minus collector start time (1 s resolution).
- Scenario retry: `beamng.log` of the cold run loads the `gvd_collect_west_coast_usa_retry` scenario.
- Renderer: confirmed by the window title, `Engine.Render.getAdapterType()` and `beamng.log`.
- New errors: diff of normalized error and warning signatures in `beamng.log` against the DX11 run.

Caveats:

- A 2 h run on Vulkan is untested. Only the 60 s smokes above are on file.
- BeamNG's documentation warns that Vulkan in BeamNG.tech may crash with annotated cameras or multi-sensor setups. GVD runs eight cameras. The renderer is the constant `TECH_GFX` in `python/sensors/tech.py`; there is no config or env override. To fall back to DX11, either start Tech by hand with `BeamNG.tech.exe -tcom -console -gfx dx11` and attach (`play_gvd_tech.bat`, `GVD_TECH_LAUNCH=0`), or edit `TECH_GFX` to `"dx11"`.
- GPU utilization was higher on Vulkan: 54% mean on DX11 vs 86% on Vulkan. The cause was not measured.
- The first launch after a BeamNG update or a shader cache clear is slow while shaders compile. Wait for the cameras before judging Hz.

## Version

Canonical pin **1.7.14** (`VERSION`, `python/__init__.py`, BeamNG `app.json`). Untagged retail zips use `1.7.14-alpha-<sha>`. Point bumps (`1.7.x`) are fixes and small UI. A main alpha bump (`1.x.0`) is features, core, or a UI overhaul. The change history is the git log.

## Technical details

Every number in this section is a code default or a code constant on this branch. None of them is a measured result. No training score or driving score is quoted, because none has a source run, label version and holdout that holds up. The v5 training runs collapsed; do not read any v5 number as model quality.

### Architecture

| Part | What it is | Status |
| --- | --- | --- |
| Cameras | Eight BeamNG.tech cameras (`config/cameras.yaml`): main, narrow and wide on the windshield, pillarL/R aimed 78 degrees off the lane, repeatL/R on the fenders at yaw ±150, rear. `vehicle_overrides` holds per-model mounts (the eSBR's repeaters sit mirror-like, behind the front tyre and outboard of the body). Retail BeamNG.drive captures one window only. | Unproven |
| Capture | One supervisor tick reads all eight cameras from shared memory. A camera not read this tick is missing; an older frame is not reused. Companions update offscreen; a bright-blue flash frame is not stored. | Offline smoke only |
| Stitch | 2272x192 canvas: six 256x192 sectors (repeatL, pillarL, main, narrow, pillarR, repeatR), two 340x192 sectors (wide, rear), seven 8 px gaps. No pose warp. A missing camera is an empty sector. Repeater ego-body columns are cleared. | Offline smoke only |
| Supervisor | `python/run_vision.py`: capture, perception (Hough lanes by default, YOLOX-Nano detector), path planner, safety vetoes, actuator, viz, clips. The detector feeds tracks, CIPV and AEB; its quality and GPU VRAM are UNPROVEN (see Detector). | Unproven |
| Detector | Shipped default: YOLOX-Nano (`models/yolox_nano.onnx`, Apache-2.0, 416 px; licence text in `models/LICENSE-YOLOX.txt`). Published COCO val mAP 0.5:0.95 is 25.8 at 416, versus 37.3 at 640 for YOLOv8n (the previous AGPL default, not shipped) and 32.8 at 416 for YOLOX-Tiny (Apache-2.0, optional, not shipped). Those figures are not GVD measurements; input sizes also differ. Detections feed tracks, CIPV and AEB. Detection quality on GVD data and GPU VRAM use are UNPROVEN. Once labeled images exist, compare vehicle precision/recall with `py -3 scripts\eval_detect.py --images DIR --labels labels.jsonl` (optional `--yolox-tiny` / `--yolov8n` local weights). | UNPROVEN |
| Scene net | `python/train/scene_net.py`, trained from scratch: a per-sector conv stem (GroupNorm), a 512-wide token, a one-layer GRU (hidden 512) stepped with the real seconds since the previous strip, 15 s of memory, and a short residual skip. | Offline smoke only |
| Backbones | `--backbone scratch\|imagenet-resnet18\|mobilenetv3` (default `scratch`, merged in PR #87). `scratch` is the GRU scene net above. The two ImageNet choices are a single-frame baseline (`python/train/pretrained_net.py`): a torchvision backbone per frame, no GRU. | Unproven |
| Heads | Linear heads on the GRU output: lanes (6 x 16 points), lane valid, curbs (2 x 16), curb valid, objects (16 x 8 with class and valid), signs (8 x 4 with class, lamp state and valid), and `lane_gt` (14 values). Optional ctl head (offline only): `--heads lane_gt,ctl` adds steer, throttle and brake targets at 0-5 s horizons for offline evaluation; nothing drives from it. `--ctl-cond` (off by default) also feeds that head the previous row's speed, controls and yaw rate; the live runtime refuses such a model. `--ctl-loss l1` (default `huber`) trains its steer and throttle on L1 instead of smooth-L1. The path planner turns the scene into the path. | Offline smoke only |
| Export | `--export` writes an FP32 ONNX graph, `models/e2e_scene.onnx`. | Offline smoke only |
| Aux / route / depth_hires | Opt-in training-only heads and `--route-cond` (above). They are not default ONNX outputs. | Offline smoke only |
| Learned lanes | `--learned-lanes` can feed the planner the SceneNet lane head, with Hough as a reported fallback and a paint gate. Default off; no held-out win versus Hough is claimed. | Offline smoke only |
| Sparse occupancy | `python/perception/occ_sparse.py` is a camera-only sparse occupancy net (no depth/sem/box input, no dense volume). On main as a module and tests, not wired as the live occupancy display. | Offline smoke only |

**Label vector (`lane_gt`, 14 values)**, from `python/debug/lane_targets.py`:

- values 0-11: lane center, left boundary and right boundary at 5, 10, 20 and 30 m ahead, in meters, vehicle frame (x right, y forward), positive is to the right;
- value 12: heading error, radians;
- value 13: confidence, 0 to 1.

A slot with no valid geometry is NaN with mask 0. It is never scored as a centered lane.

### Painted-lane labels

Labels come from the painted line decals the camera actually sees: every `DecalRoad` whose material starts with `line` or `m_line` (`line_white`, `line_yellow`, `line_dashed_*` ...), read from the level zip. At each lookahead the nearest paint left and right of the car brackets the lane. Paint more than 3 m above or below the car (a bridge, an underpass) and paint running more than 45 degrees off the car's heading (stop lines, crosswalks) is ignored. No paint on one side means that slot is invalid, never a guessed 3.5 m lane. Status: Offline smoke only.

- `BNG_HOME` (or `BEAMNG_HOME`) must point at the BeamNG install so `content/levels/<map>.zip` can be read.
- The first read writes a paint cache, `<roads dir>/<map>_lines.json.gz`. Later reads use the cache first.
- `scripts/relabel_painted.py` relabels an existing recording offline and writes `gt_painted.jsonl` beside `state.jsonl`.

### Data pipeline

| Step | What happens | Status |
| --- | --- | --- |
| Collector | `scripts/collect_scene_lanes.py` attaches to a running BeamNG.tech on port 25252, never launches or closes it, and lets BeamNG's AI drive (`span` mode, lane keeping, speed limit changing every 3 minutes). Each tick writes one lossless file per camera (PNG for uint8), `state.jsonl` (timestamps, `dt_s`, camera pose and intrinsics) and `gt.jsonl` (lane targets). The first 60 s is a PNG decode smoke check. | Proven live: recording only (`GVD_data\logs\rec3_20261019.txt`, `GVD_data\scene_lanes_rec3\collect.json`) |
| Recorder v2 | `scripts/collect_clips.py` runs many short clips, each as one collector process in a new folder (`clips_<stamp>/clip_*`). All eight cameras write training-only depth and semantics. Optional `--chase-cam`. A stop file (default `<out>/STOP`) finishes the current clip and pauses the batch. After consecutive attach/load failures a Tech watchdog can kill a hung Tech and relaunch (capped). | Offline smoke only in this repo; see the CLI table for the rec_v2 clip used in the Reality View stills |
| Clip QC | `scripts/qc_clips.py` writes a report; `--write` also writes `clip_qc.json` / `clip_qc_mask.jsonl`. The trainer flag is `--mask-clip-qc` (optional `--clip-qc-drop` drops masked rows before holdout). Masks include post-teleport, map warmup, and the event reasons listed in the flag help. | Offline smoke only |
| Raw vs lossy | Training data comes only from the collector's lossless PNG files under `raw/`. The supervisor's Start recording JPEG strips and the review captures are for viewing, not training. The trainer and `eval_scene_lanes.py` can still read `strips/*.jpg` from a folder that has no `raw/`, so never point `--strips` at a Start recording folder. The frame cache reads `raw/` only. | Offline smoke only |
| Steering nudges | Weaves and lane changes are planned at the higher of the measured and the target speed, capped by lateral acceleration, and aborted on overspeed. Their first live recording started on 2026-10-20 and has not been reviewed yet. | Offline smoke only |
| Impact respawn | After a logged impact the car respawns from the spawn deck (`--no-impact-respawn` keeps driving). | Offline smoke only |
| Spawn deck | The Automatic Mode / `collect_clips` default map pool is west_coast_usa, italy, and east_coast_usa. The stratified spawn deck (`SpawnDeck` in `python/collect/spawn_mix.py`, about 40% city, 35% highway, 25% ramps when those pools are non-empty, each road once per run) is used at every new level or segment on any map that has a road dump (`scripts/collect_scene_lanes.py` `_apply_spawn(True)`; that is how `collect_clips` places each clip). Mid-run teleports are west_coast_usa only: impact respawn and `--respawn-min`. The default traffic count is 2 on west_coast_usa and 0 on other maps. east_coast_usa's bundled dump has an empty highway/ramp pool, so its deck is city-only. utah and jungle_rock_island have no bundled dump and fail spawn until one exists. | Offline smoke only |
| Data disk | Data lives in `GVD_data` on a data drive (`GVD_DATA_DIR` overrides it). The C and D drives are refused as the data root. Runs stop under 20 GB free. The dev PC's data drive is FAT32, so no file may exceed 4 GB. The 3.5 GiB per-file cap (`--max-file-gib`) stays in place. A 900 s long clip can use about 43 GiB; eight of them about 344 GiB. Those stops were not loosened. | Offline smoke only |
| Frame cache | `--build-cache <dir>` decodes the chosen cameras into `.npy` chunks under 3.5 GB each (FAT32-safe), then exits. Single-root writes format `gvd-frame-cache-2`; multi-root writes `gvd-frame-cache-3` with namespaced source keys. `--cache <dir>` memory-maps them. Aggregate size may be many GiB; each file stays under 4 GB. | Offline smoke only |
| Combined recordings | Pass multiple `--strips` roots (same basename OK). Frame/`session` ids are namespaced by source. Holdout stays on `--holdout-source` (default: first root); other roots are train-only. No physical merge folder. | Offline smoke only |
| Validate | `scripts/validate_scene_lanes.py` checks a recording and writes a report and montage PNGs. | Offline smoke only |
| Time holdout | By default the last 20% of each long segment is held out, with a 4 s gap on both sides. `--holdout-blocks K` (or `GVD_HOLDOUT_BLOCKS`) spreads that over K equal time blocks. Default 1. | Offline smoke only |
| Spatial holdout | `--holdout-cells` scores a seeded set of 250 m map cells holding about 20% of rows, and drops training rows within 50 m of them. `--holdout-cells-file` (default `<status dir>/holdout_cells.json`) saves and reuses the list. `--holdout-seed` (default 0). Incompatible with default SSL: the SSL split is time-based, not cell-aware, so `--holdout-cells` needs `--no-ssl-pretrain` (or an `--init-stem` built without the held-out cells) or the trainer exits 2. | Offline smoke only |

Close BeamNG before training. The trainer does not start or stop it. SSL stem pretraining is **default-on for real scratch-backbone runs**. It is off for `--init-stem`, `--dry-run`, `--sanity`, a non-scratch `--backbone`, and resume. `--holdout-cells` exits 2 unless you also pass `--no-ssl-pretrain` (or an `--init-stem` built without the held-out cells). A typical sequence (build the cache, dry-run, sanity, then the real run — only the last of these turns SSL on):

```
py -3 -m python.train.train_scene --strips <data drive>\GVD_data\scene_lanes --cams main --build-cache <cache dir>
py -3 -m python.train.train_scene --strips <data drive>\GVD_data\scene_lanes --cams main --heads lane_gt --cache <cache dir> --dry-run
py -3 -m python.train.train_scene --strips <data drive>\GVD_data\scene_lanes --cams main --heads lane_gt --cache <cache dir> --sanity
py -3 -m python.train.train_scene --strips <data drive>\GVD_data\scene_lanes --cams main --heads lane_gt --balance --cache <cache dir> --epochs 30 --export <data drive>\GVD_data\models\e2e_scene.onnx
```

Combined prior+new (prior = fixed holdout, new = train-only; cache on E:; lane_gt only — do not add aux/road_edge on this baseline):

```
py -3 -m python.train.train_scene --strips E:\GVD_data\sgt_2h_20261105\scene_lanes\ctl_20261105_p01 --strips E:\GVD_data\sgt_2h_20261105_r2\scene_lanes\ctl_20261105_p01 --holdout-source E:\GVD_data\sgt_2h_20261105\scene_lanes\ctl_20261105_p01 --cams main --build-cache E:\GVD_cache\sgt_combined_main_20261105

py -3 -m python.train.train_scene --strips E:\GVD_data\sgt_2h_20261105\scene_lanes\ctl_20261105_p01 --strips E:\GVD_data\sgt_2h_20261105_r2\scene_lanes\ctl_20261105_p01 --holdout-source E:\GVD_data\sgt_2h_20261105\scene_lanes\ctl_20261105_p01 --cams main --heads lane_gt --epochs 12 --exact-epochs 12 --lr 1e-3 --backbone-lr-mult 1 --seed 73 --no-augment --holdout-blocks 5 --cache E:\GVD_cache\sgt_combined_main_20261105 --ckpt-dir E:\GVD_runs\sgt_combined_lane_20261105
```

Combined main-only cache estimate ≈ 19.15 GiB aggregate on E: (many ≤ 3.5 GB shards). C: cache is not required. Do not delete existing recordings.

### Recommended maps

The default collect pool is still `west_coast_usa`, `italy`, and `east_coast_usa`. These extra maps are unofficial community mods from the [official BeamNG Repository](https://www.beamng.com/resources/). They are not shipped with this repo. Install them yourself in BeamNG (in-game Repository, or the zip in the BeamNG mods folder). Install them locally, follow each author's terms, and do not add map files or assets to this repository.

GVD is pinned to BeamNG.tech 0.39. Confirm a map loads on that version, and that DecalRoads, the AI navgraph (`map.nodes`), and any signals you care about are present, before a long collect.

- **[Autobahn 57k](https://www.beamng.com/resources/autobahn-57k.33295/)** by Grille. About 57 km of looping German Autobahn with fast AI traffic, ramps, and rest stops. Best first install for long-highway data; version 1.6 targets 0.39.
- **[MBWR City](https://www.beamng.com/resources/mbwr-city.34330/)** by Grille, a port from Mercedes-Benz World Racing (2003, Unique Games). Dense New York–style downtown with wide roads, highway bridges, tunnels, and traffic support. Last updated 2025-06-23, so confirm it loads on Tech 0.39 before a long collect. Traffic lights are not advertised on the resource page.
- **[Polish Roads](https://www.beamng.com/resources/polish-roads.5846/)** by mcct. Semi-realistic map based on Poland, with the atmosphere of Silesian estates and countryside, and traffic that follows the speed limits. Current 3.4 requires BeamNG 0.40 (ahead of GVD's 0.39 pin) and is a large, RAM-heavy download. Install only after a 0.39-era zip is confirmed, or after GVD moves Tech to 0.40. The author does not allow using or selling their assets or modifying the map; never redistribute it.

### Training flags

`py -3 -m python.train.train_scene --strips <dir> ...`

| Flag | Default | Does |
| --- | --- | --- |
| `--strips` | (required in practice) | Recording folder (repeatable). One path = single-root (unchanged). Two or more = multi-root; first is the default holdout source. A comma-joined single token also works. |
| `--holdout-source` | first `--strips` | Which listed root provides the validation holdout; other roots are train-only |
| `--epochs` | 1 | Passes over the data |
| `--lr` | 1e-3 | Learning rate. It is pinned for the whole run; keep it at 1e-3. |
| `--batch` | 0 | 0 fits the largest batch in free VRAM |
| `--capability` | probed | Compute capability override. 6.1 (Pascal) stays FP32; 7.0 and newer use mixed precision |
| `--cams` | all eight | Cameras to train and export |
| `--heads` | all | Heads that get loss. `lane_gt` alone zeros the others |
| `--lane-loss` | huber | `huber`, `l1` or `mse` for `lane_gt` |
| `--augment` / `--no-augment` | on | Photometric jitter on training steps, off for validation |
| `--balance` | off | Repeat windows with curves, weaves, ramps or large steer |
| `--min-valid` | 0.3 | Drop a window when fewer rows than this have a lane center |
| `--keep-wrong-way` | drop on | Opt out of the default drop of wrong-way recorded frames (see `docs/SPEC_frame_quality_filter.md`). `--drop-wrong-way` is still accepted; it fails if the road dump is missing. A missing dump otherwise logs one warning and keeps wrong-way frames (clip still runs at the default T). |
| `--road-dump` | `<data>/roads/<map>.json.gz` | Road network for the wrong-way filter |
| `--max-road-clip` | 0.20 | Drop when the max per-cam lower-half clip (RGB>=250) of the selected `--cams` exceeds this fraction. `--cams main` uses the 256×192 main sector. `-1` disables. With `--cache`, fractions are read from cache sectors and persisted in `road_clip_v1.jsonl`. |
| `--clip` | 1.0 | Max gradient norm |
| `--scale` | 1.0 | Downscale the canvas before the cache and the net |
| `--workers` | 4 on Windows, 0 elsewhere | DataLoader workers |
| `--cache`, `--build-cache` | none | Frame cache (above) |
| `--ensure-cache <dir>` | none | Train from the cache in `<dir>`: missing or empty means decode into a temp folder and rename it to `<dir>` in one step; a valid one is reused without decoding; a stale, partial, or mismatched one is refused (exit 2) and never rewritten. Not combined with `--cache` / `--build-cache`. |

| `--holdout-blocks`, `--holdout-cells`, `--holdout-cells-file`, `--holdout-seed` | 1, off, status dir, 0 | Holdouts (above). `--holdout-cells` requires `--no-ssl-pretrain` (or a safe `--init-stem`) or the trainer exits 2. |
| `--resume` / `--no-resume` | resume | Load the pause checkpoint when it exists. A missing or unreadable pause file falls back to the newest `ckpt_ep*_step*.npz` in `--ckpt-dir` whose arch matches (weights and step only; optimizer starts fresh); none means a fresh start (logged) |
| `--sanity` | off | Overfit 8 strips; exit 1 unless the lane loss falls below 0.05 |
| `--dry-run` | off | Two steps, print tensor shapes |
| `--export [path]` | off | Write the ONNX graph |
| `--metrics-every` | 10 | Steps between metrics lines |
| `--no-panel`, `--autostart` | off | Training window control |
| `--no-ssl-pretrain` | default-on for real scratch-backbone runs | Skip the default SSL stem pretraining (A/B baselines, and required with `--holdout-cells`). Off already for `--init-stem`, `--dry-run`, `--sanity`, a non-scratch `--backbone`, and resume. When it runs: train frames only, EMA target, collapse guard; the stem is cached and reused. `--ssl-epochs` (1), `--ssl-max-rows` (4000; 0 = all). |
| `--route-cond` | off | Feed the scene net a 5-float navigation command (one-hot follow/left/right/straight plus `next_jct_m/150`) from `intent.jsonl`. This is not `--ctl-cond`. Old checkpoints load unchanged. |
| `--aux-depth`, `--aux-sem` | off | Training-only aux losses from `raw/<cam>_depth` and `raw/<cam>_sem`. Not inference inputs. |
| `--heads ...,depth_hires` | off | Replaces the 12×16 aux depth grid with a 48×64 Reality View depth head plus a far/sky class. Requires `--aux-depth`. |
| `--mask-clip-qc` | off | Apply automatic clip-QC driving-target masks (post-teleport, map warmup, and the event reasons in the flag help). `--clip-qc-drop` drops those rows before holdout instead of target-level masking. |

### Trainer 2.0

The Trainer 2.0 spec is [docs/specs/trainer_2.md](docs/specs/trainer_2.md). On main today: SSL default-on for real scratch-backbone runs (above), the opt-in `depth_hires` head, and library modules with offline tests for split manifests (`python/train/trainer2_split.py`), GradNorm and head ramps (`trainer2_balance.py`), warmup+cosine LR (`lr_schedule.py`), stop-sign / traffic-light event metrics (`stop_events.py`), wide-gate parity (`trainer2_wide.py`), and merge/naming bars (`trainer2_bar.py`). Those modules are not yet composed by a `train_scene --recipe trainer2` flag; that runner is still in progress (PR #269). Do not read the presence of the modules as a finished 2.0 training recipe, and do not quote a training score.

Before the first step the trainer measures free VRAM and shrinks the batch until a step fits. It falls back to the CPU only when the card cannot hold one step, and marks that path not recommended.

### Safety

| Mechanism | What it does | Status |
| --- | --- | --- |
| Engage | Engage always starts in the game (Alt+G, Ctrl+Alt+G, the app button) or from `scripts/bot_engage.py`. Lua is the only writer of `engaged:true` in `gvd_engage.json`. Python honours it only while its timestamp is 2.5 s fresh, so a leftover `true` from a crash does not start the car. | Offline smoke only |
| Driver override | Steering against the command (on the residual, not the absolute angle), or a pedal press beyond what GVD asked for, disengages. Thresholds are in `config/control.yaml`. | Offline smoke only |
| Fresh echo (mod 1.7.13) | The mod stamps each wheel echo with `echo_seq`. The takeover check judges each fresh echo once, so repeated force-feedback kicks do not read as the driver steering. A stale echo fails safe, and a mod older than the minimum is refused. Not live-tested. | Offline smoke only |
| Heartbeat | Python stamps `gvd_state.json` every tick. Lua treats it as stale after 1.5 s: the ribbon fades and actuators stop. | Offline smoke only |
| Command dead-man | No new command for 0.35 s: Lua holds the brake. No command for 1.0 s: Lua releases the car and disengages. | Offline smoke only |
| Brake hold (Tech) | Tech drive is arcade. A hold, a stop, or AEB sets the parking brake and releases the service brake, so gear 0 plus a held brake is not reverse. | Offline smoke only |
| AEB | When a tracked lead's time to collision drops under the AEB TTC (default 1.2 s) the target speed goes to 0 and the glance word is HOLD. A warning band sits 1.3 s above that. | Offline smoke only |
| Vetoes | Low lane confidence (0.25) or path confidence (0.15) vetoes the drive. A preview path is blocked unless `--allow-preview-drive`. `--policy e2e` with no model holds the brake (`veto:e2e_stub`). | Offline smoke only |
| Launch and crash guard | Caps throttle while launching and stops on a damage jump or a stuck car (`python/control/launch_guard.py`). | Offline smoke only |
| Bus check | If Python and Lua use different `Documents/GVD` folders, the link is `MISMATCH` and actuation is refused. | Offline smoke only |
| cmd-json fallback | With a BeamNGpy vehicle (Tech) the supervisor calls `vehicle.control`. Otherwise it writes `gvd_cmd.json` and the mod's Lua applies it on the player car. `cmd_applied` is true only when the Lua ack is within 5 sequence numbers. | Offline smoke only |

### Hardware target

- CPU i9-9900K, 32 GB RAM, GPU GTX 1080 Ti (11 GB, Pascal, no tensor cores) shared with BeamNG (`config/hardware.yaml`).
- Vision inference VRAM cap: 4 GB (`max_inference_vram_gb`). Live input long side 640 px. The shipped detector's actual GPU VRAM use is UNPROVEN.
- Small models only: the shipped detector is YOLOX-Nano (`models/yolox_nano.onnx`, Apache-2.0). Published COCO val mAP 0.5:0.95 is 25.8 at 416, versus 37.3 at 640 for YOLOv8n. This detector feeds tracks, CIPV and AEB. Detection quality and GPU VRAM are UNPROVEN. No transformers, ViT or BEV nets. Offline compare (once labels exist): `py -3 scripts\eval_detect.py --images DIR --labels labels.jsonl`.
- Clip encoding prefers Intel Quick Sync on the UHD 630, then CPU x264. NVENC is used only with `--encode nvenc`.

### Debug tooling

- `scripts/gvd_status.py`: one-screen status (above).
- `scripts/validate_scene_lanes.py`, `python/debug/dataset_check.py`: check a recording.
- `scripts/eval_scene_lanes.py`: score lane centers on the time holdout.
- `scripts/eval_detect.py`: vehicle precision/recall for YOLOX-Nano vs optional YOLOX-Tiny and YOLOv8n, once labeled images exist. Detection quality and GPU VRAM stay UNPROVEN until that run.
- `--gt-log` or `GVD_GT_LOG=1`: per-tick ground truth under `logs/gt_<stamp>.jsonl`; `scripts/gt_report.py` summarizes it.
- `--drive-log PATH` (and optional `--drive-log-gt`): per-tick scene-ckpt drive log; `python -m python.debug.drive_log_report` scores it. Does not change the command. See [docs/DRIVE_LOG.md](docs/DRIVE_LOG.md).
- `--lane-source gt`: drive on road-network lanes to test the controller alone.
- Live camera frames are the raw buffers the recorder saves (no tone curve).
- `scripts/live_lane_test.py`: headless lane-keep check against a running BeamNG.tech.
- Review capture (`R`), clips (`C`), `--foxglove` live view, `--tech-probe` and `--tech-hold` preflights.
- `scripts/run_offline_suite.py`: the offline tests CI runs. Each script gets its own temp home, AppData and torch cache, so no GVD bus file leaks between tests.

### Known limitations

- **Detector quality and GPU VRAM are UNPROVEN.** The shipped default, YOLOX-Nano, feeds tracks, CIPV and AEB. Published COCO val mAP 0.5:0.95 is 25.8 at 416, versus 37.3 at 640 for the previous YOLOv8n default. That is not a GVD measurement. Run `scripts/eval_detect.py` on a labeled holdout before treating detection quality as known.
- **Live BeamNG.tech gates are largely unproven.** Alt+G, the in-game ribbon, the eight-camera drive, force feedback and Quick Sync have no live proof on file.
- **The car does not yet drive from a trained model.** No scene-net checkpoint has been shown to keep a lane live.
- **Unpainted roads are not handled.** Labels need DecalRoad paint. Paint baked into the terrain texture gets no labels, so those roads are invalid slots.
- **Lane keeping only, for the live driver.** Intersection labels and route-hindsight sidecars exist for training. Route intent on the LIVE tab is display only. `--route-cond` is an opt-in training input. There is no live turn-at-junction controller, and no map-pin or turn-by-turn router on main.
- **Do not treat a model as proven off west_coast_usa.** Collection can use a map pool (default west_coast_usa, italy, east_coast_usa). The spawn deck runs on every map with a road dump at each new level or segment; only impact respawn, `--respawn-min`, and the default traffic count are west_coast_usa only. east_coast_usa has no highway/ramp pool. No holdout on file shows a model working off west_coast_usa.
- **Reality View is not a finished live view.** The live pane is still a placeholder. Offline previews have holes, and side/rear geometry is still being fixed. A fill model has not been built. Reality View is viz only; it is not on the control path (AEB, engage, heartbeat, or the planner).
- **Vision-only toy, not a driver aid.** LiDAR, radar and IMU extras are for display and are ignored by the planner.
- **Not every collision is caught.** The collector writes `impacts.jsonl` and respawns after a logged impact, but it does not catch every collision. The supervisor infers crashes from vehicle damage jumps and stuck detection, which miss light contacts.
- Retail BeamNG.drive is one window capture, not eight cameras.
- **Live side-camera stamps are per pass, not per read.** The recorder reads all 8 cameras in about 1 ms each, so a companion's stamp lands a few ms after main's (the hold's `now`). Live reads take about 8 ms each, so a raw stamp would land 31–88 ms after `now` and trip `cam_hold`'s never-look-ahead rule. Live therefore stamps a camera read in this tick's pass at `min(read stamp, now)`. Which frame is held or black matches the recorder's for any per-camera read time. Held ages can still differ by one 1/15 s tick near a rounding boundary, because the recorder's own stamps carry its few-ms read offsets.
- **The live narrow 800→400 m hitch is off.** The recorder attaches narrow once at the attach yaml's 800 m and never reattaches. Live keeps narrow at 800 m too (`RECORDER_NARROW_HITCH = False` in `python/sensors/cameras.py`).
- **In-place reset detection is a heuristic.** beamngpy 1.36 exposes no vehicle reset event or counter, so the cam-age hold treats a reset as a change the car cannot make: body speed changing by more than 1.5 g · dt + 1 m/s, or a move further than speed · dt + 2 m, on top of the vehicle id, reconnect and 10 m jump checks. A reset that leaves speed and position nearly unchanged (a reset while stopped) is not seen; the 1.5 s hold cap bounds what carries over. A hard crash can also read as a reset (the hold is cleared, nothing else).

## Credits

GVD uses these outside projects. Each one is its authors' work.

- [BeamNG.drive](https://www.beamng.com/). Retail play captures the BeamNG.drive window.
- [BeamNG.tech](https://beamng.tech/). The eight-camera session runs in BeamNG.tech.
- [BeamNGpy](https://github.com/BeamNG/BeamNGpy). Tech sessions, cameras, and electrics use BeamNGpy.
- [NumPy](https://numpy.org/). Frames and the planner math are NumPy arrays.
- [OpenCV](https://opencv.org/). The vision window, strip JPEGs, lane fit, and training panel use OpenCV.
- [PyYAML](https://pyyaml.org/). Config files are loaded with PyYAML.
- [PyTorch](https://pytorch.org/). Scene-net training and ONNX export use PyTorch.
- [ONNX](https://onnx.ai/). The exported scene graph and the detector files are ONNX.
- [ONNX Runtime](https://onnxruntime.ai/). Play time runs those graphs with ONNX Runtime.
- [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX). The shipped detector is Megvii YOLOX-Nano (Apache-2.0); the licence text is `models/LICENSE-YOLOX.txt`.
- [Ultralytics](https://github.com/ultralytics/ultralytics). Optional. The YOLOv8 ONNX/pt path, `UltraYoloDetector`, and the `ultralytics` package are AGPL-3.0 and are not shipped.
- [Foxglove SDK](https://github.com/foxglove/foxglove-sdk). An optional live view publishes with the Foxglove SDK.
- [BetterCam](https://github.com/RootKit-Org/BetterCam). Windows window capture uses BetterCam.
- [mss](https://github.com/BoboTiG/python-mss). Window capture uses mss when BetterCam is unavailable.
- [pywin32](https://github.com/mhammond/pywin32). Windows matches the BeamNG window title with pywin32.
- [FFmpeg](https://ffmpeg.org/). Review clips are encoded with FFmpeg when it is on PATH.
- "Tesla Model 3" by David_Holiday, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), https://sketchfab.com/3d-models/tesla-model-3-123c10f376ec4f18b93c73afc382808b — ego mesh in the C++ visualizer (`cpp/viz/assets/`, hood T badge removed; the rear T is still in the mesh on main until PR #273 lands).

## License

GVD-authored code and models are licensed under [PolyForm Noncommercial 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0) (`LICENSE`; SPDX `PolyForm-Noncommercial-1.0.0`). Third-party files and assets keep their own licenses; see `models/NOTICE.txt`. Assets in `cpp/viz/assets/` are CC BY 4.0 (see `ATTRIBUTION.txt` in that folder). This README does not narrow `LICENSE`.

### Commercial use

Commercial use of GVD-authored code and models needs a separate license from Michael Beck. Open a GitHub issue on this repository, or contact him through his [GitHub profile](https://github.com/Mbeck2008-web).

**Paid and ad-supported services (a statement from Michael Beck, not a change to `LICENSE`).** This applies only to GVD-authored code and models, not to third-party files or assets (see `models/NOTICE.txt`), including `cpp/viz/assets/` (CC BY 4.0). CC BY 4.0 does not allow extra restrictions, so this note does not apply to those third-party assets. A service that is free, with no advertisements, no sponsorship, and no paid product behind it, may use GVD-authored code and models without asking first, even if it requires a free account. A service that charges money (including a subscription, a paywall, paid tiers, or a paid API), runs ads or sponsorships, or is a free front door to a paid product needs Michael Beck's written permission first. This does not narrow `LICENSE`. Organizations that `LICENSE` already permits (for example educational institutions or charities, even when they charge a fee) stay permitted. If this note and `LICENSE` ever disagree, `LICENSE` controls.

Every commit before the commit that adds this license (the PR #192 merge) is MIT; those grants are not revoked. Versions from `VERSION` 1.7.14 on are PolyForm Noncommercial 1.0.0.

The optional `ultralytics` package and `UltraYoloDetector` path are AGPL-3.0 and are not shipped. If you add them yourself, their license applies to that combination.
