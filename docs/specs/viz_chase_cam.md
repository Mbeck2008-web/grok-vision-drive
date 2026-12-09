# Far chase-cam viz mode (`--chase-far`)

Branch `gvd/viz-chase-cam`, base main `4661094`. Status: spec for one opt-in mode of the OpenCV stage (`python/viz/stage.py`).

## Reference look (what I could and could not see)

Source: Michael's pointer, post 2130013760261947516 by @ANSR42 (2026-12-07), "THIS is the target look ... but with the camera pulled much farther back". The post has one 31 s, 1920x1080 video and no images. I read the post text through the X API, downloaded the 1280x720 rendition, and looked at eight frames (one per 4 s) with ffmpeg. The post page itself returned a 403 to WebFetch.

Seen, left half of the video (the part this spec copies):
- a near-black void above the horizon, no sky;
- a ground surface rebuilt from a depth model, drawn as blocky tan-grey points, with lane paint showing as bright white streaks on it;
- the ego car seen from behind and above, almost black, with two red tail lights, centered, in the lower third of the frame, about 1/5 of the frame width;
- one translucent path ribbon starting at the car and running ahead, a single colour per moment (green, blue, orange and grey across the clip);
- other cars as plain grey boxes;
- a large speed number top-left (a P R N D row above it, a speed-limit badge beside it).

Seen, right half (not copied): a dark navigation map with a red arrow, a search bar, a camera inset and a bottom icon bar. A "Camera / 3D" toggle sits under the left half.

Not seen / cannot know: the camera height, pitch and field of view (I only estimated that it looks down 30 to 40 degrees from roughly 8 m back); the depth-model point cloud, which GVD does not have; what picks the ribbon colour. The video is a still-image-quality compression of a night drive, so lane paint and curbs are only visible as streaks.

Brand note: the reference is a car-maker UI. GVD stays "Not Tesla" (`AGENTS.md`): no logos, no brand words, no gear row, no badges. Only the framing is copied.

## Goal

An opt-in mode of the existing stage in which the virtual camera sits far behind and high above the ego, so the ego is small and the road ahead, neighbouring lanes and traffic read as one scene. Everything is drawn from data the stage already has (`road_edges`, `lanes_ext`, `path_ego` or the scene ribbon, `tracks`, `signs`, `ego.speed_mps`). Default output stays byte-for-byte what it is on main.

## Non-goals

- No reconstructed ground, no depth model, no point cloud. No new perception, no ground truth (`path_world` stays off).
- No map pane, camera inset or toggle UI. No new nerd tab. No C++ viz change (`cpp/viz` has its own `--lens chase`: eye 0,-32,10, look 0,40,0).
- No change to `pipeline.py`, `actuate.py`, `cipv.py`, `path_predictor.py`, safety, thresholds or `KNOWN_FAILING`. No BeamNG game-file edit.
- No new dependency. OpenCV and numpy only.

## Camera model

One pinhole camera, same convention as `Cam` (ego frame: +x right, +y ahead, +z up; ground z = 0).

| | default `Cam` (unchanged) | `Cam(chase_far=True)` |
|---|---|---|
| eye | (0, -16.5, 5.4) | (0, -B, 0.43 B), B = `pull_back_m`, default 46 m, so (0, -46, 19.8) |
| look-at | (0, 16, -0.8) | (0, 20, 0) |
| vfov | 42° | 42° |
| pitch down | about 11° | about 17° at B = 46 |

The look-at has the eye's x, so the basis has no yaw and a straight path stays on the vertical center line. Height scales with B so the pitch stays near 17° as the camera is pulled back, and the ego footprint shrinks monotonically in B. At B = 46 the ego box is about 41 x 65 px in a 1280x800 frame (3% of the width) and sits in the lower half. The horizon at the draw range is at about v = 150, so the top fifth of the frame is void.

`top_down` (BEV, key T) wins over `chase_far`. The chase mode never changes the BEV view.

## How the scene is drawn

The existing `render_stage` pipeline runs unchanged with the new `Cam`. Four look changes apply only when the camera is in chase-far mode:

1. Road surface: when `road_edges` has a left and a right polyline, the area between them is filled with a dark asphalt tone (`ASPHALT`) under the lane paint. No edges, no fill. Nothing is invented.
2. Ego: a near-black body with a light edge, and two red tail lights on the rear face, radius from the local pixels-per-metre.
3. Ribbon, lanes, edges, agents, signs, fog: as on main. The ribbon colour stays the perceived-lane blue.
4. Speed number: `ego.speed_mps` in mph, large, top-left, white, with a small `mph` label. `--` when the value is missing or not finite.

The header label reads `chase far` instead of `chase 3/4`.

## Data inputs

The `state` dict that `render_stage` already takes: `road_edges`/`edges`, `lanes_ext`/`lanes`, `path_ego` or `scene_ckpt`, `tracks`, `signs`, `ego`. No new key.

## Opt-in

- `VizUI.chase_far: bool = False`.
- CLI `--chase-far` (default off) sets it. It also selects the stage view (it means `--view classic --enable-classic-view` unless `--view` is given), because the stage is the only renderer that has a camera to pull back.
- No key binding.

## File touch list

- `python/viz/stage.py`: `Cam.chase_far`, `Cam.pull_back_m`, constants, `_draw_road_surface`, tail lights, `chase_speed_text`, label.
- `python/run_vision.py`: `--chase-far`, `ui.chase_far`, `resolve_main_view`.
- `scripts/test_viz_chase_cam.py`, `tests/fixtures/viz_chase_cam/default_stage_main_4661094.png`.
- `scripts/render_chase_cam_sample.py` (writes the sample PNGs).
- `docs/specs/viz_chase_cam.md` (this file).

## Acceptance criteria

1. With the flag off, `Cam()` has eye (0, -16.5, 5.4), and six pinned `project` results equal what main gives. A stub-state render matches a frame drawn by main (`4661094`) outside its text boxes: mean |d| <= 0.05, at most 120 px more than 24 levels off, worst 16x16 block mean <= 2.5. The `cv2.putText` calls (text, origin, scale) are pinned as literals and their boxes masked, because glyph pixels differ between cv2 builds (5.0.0 vs 5.1.0: ~1100 px) while lines and fills do not. The compare is numpy only, and a self-test shows it rejects a missing lane dash, a 2 px shift, a tone change, a missing ego and a wiped box.
2. With `chase_far` on, the stub render is 1280x800 uint8, identical on two runs, and differs from default on more than 5% of pixels. Rows 30 to 90 stay void.
3. Ribbon points at y = 6 to 40 m (state with no car in the ribbon) project inside the frame, below the horizon row, with v falling as y grows, between the projected road edges, and at least 70% of them land on blue ribbon fill in the render.
4. Ego bbox center column is the frame center within 1.5 px, the bbox is at least 8 px and at most 8% of the frame width wide, in the lower part of the frame, and red tail-light pixels sit on it.
5. Ego footprint is strictly decreasing for B = 18, 26, 36, 46, 64, 90 m, and under 15% of the default camera's footprint at B = 46.
6. Speed text: 14 m/s gives `31`, missing or NaN gives `--`, and bright pixels appear top-left only in chase mode.
7. `--chase-far` defaults off; with it on, the stage view is selected.
8. The road fill appears only when `road_edges` has both a left and a right polyline, and stays between them.
9. Lane lines are drawn only on the road surface. With a left and a right road edge, every lane polyline is cut where it crosses an edge and only the part between the edges is stroked (same y span as the road fill). Lanes that never touch the road draw nothing. With no edge pair there is no road to clip against, so lanes draw as before.
10. The ribbon (planner `path_ego` and `--scene-ckpt`) never runs under or through another car. It is a flat ground strip, so the path is cut at the rear of the nearest track box that overlaps the ribbon band (0.15 m short of it). Cars behind the ego or beside the band do not cut it. Drawing only: `path`, the stop bar, the planner cost and the in-path coloring still read the whole path.
11. No line is drawn where there is no road surface. That covers the agent forecast lines too (the gray dashed fan and the thin most-likely line each track draws, and `state.agents[].path_ego`): they are predicted car paths, not lanes or side roads, and the state carries no data for a side road, so they are clipped to the road surface like the lanes. With no edge pair nothing is clipped.
12. Colors: agent forecasts are orange (`AGENT_FORECAST`), not the ice blue of the ego ribbon. Only the lead (CIPV) and the car the ribbon ends at get the ice box highlight; cars farther along the same lane stay grey.
13. Rules 9 to 12 apply only to the far chase camera. The default frame is unchanged.
14. Related offline tests still pass: `test_viz_fsd_ribbon`, `test_gvd_viz_stage`, `test_rv_contract`, `test_debug_opts`.

## Verify

```
python3 scripts/test_viz_chase_cam.py
python3 scripts/render_chase_cam_sample.py --out <dir>      # chase_cam_sample.png + default_sample.png
python3 scripts/test_viz_fsd_ribbon.py && python3 scripts/test_gvd_viz_stage.py
```

Live look on Desktop-IQU45 (`python -m python.run_vision --viz --chase-far`) is UNPROVEN: nothing here ran against BeamNG.
