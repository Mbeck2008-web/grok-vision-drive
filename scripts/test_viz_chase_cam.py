#!/usr/bin/env python3
"""Offline, headless checks for the opt-in far chase-cam viz mode.

Spec: docs/specs/viz_chase_cam.md. Every render here starts from the
``smoke`` stub state (no BeamNG, no camera, no GPU).

* default viz is unchanged: Cam math pinned to literals read off main
  4661094, and a tolerant pixel compare against a frame main drew;
* the chase mode is deterministic and fixed size;
* projection sanity: the ribbon lands on the road and below the horizon,
  the ego is centered, and pulling the camera back shrinks the ego.
"""
from __future__ import annotations

import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GOLDEN = ROOT / "tests" / "fixtures" / "viz_chase_cam" / "default_stage_main_4661094.png"

# Read off main 4661094: Cam().project over (x, y, z). Pure float64 math, no cv2.
MAIN_EYE = (0.0, -16.5, 5.4)
MAIN_PROJECTIONS = {
    (0.0, 0.0, 0.0): (640, 533),
    (0.0, 10.0, 0.0): (640, 413),
    (0.0, 30.0, 0.0): (640, 323),
    (1.85, 0.0, 1.5): (753, 445),
    (-5.35, 60.0, 0.0): (566, 276),
    (3.5, -5.0, 0.0): (936, 666),
}

# Every cv2.putText the default smoke frame makes on main 4661094: (text, origin, font scale).
# Glyph pixels differ between cv2 builds (5.0.0 vs 5.1.0 move ~1100 px by more than 24 levels,
# nothing else moves), so the golden compare masks the text boxes and pins this list instead.
MAIN_TEXT_CALLS = [
    ("LEAD", (627, 319), 0.45),
    ("GVD", (12, 16), 0.45),
    ("VISION", (52, 16), 0.4),
    ("ON", (118, 16), 0.4),
    ("chase 3/4", (1160, 16), 0.4),
    ("lanes 6 stub \u00b7 edges pred \u00b7 2 signs", (12, 790), 0.38),
]
# Outside the text boxes the frame may only move by anti-aliasing noise.
GOLDEN_MEAN_MAX = 0.05  # mean |d| over the frame, 0..255
GOLDEN_BIG_PX_MAX = 120  # pixels more than 24 levels off (~0.01% of 1.02 Mpx)
GOLDEN_BLOCK_MEAN_MAX = 2.5  # worst 16x16 block mean |d|: a dropped lane dash or a 2 px shift is above this


def _render(chase: bool) -> np.ndarray:
    import cv2

    from python.viz.stage import VizUI, smoke

    ui = VizUI()
    if chase:
        ui.chase_far = True
    with tempfile.TemporaryDirectory() as td:
        out = smoke(ui=ui, out=Path(td) / "frame.png", write_bus=False)
        img = cv2.imread(str(out), cv2.IMREAD_COLOR)
    assert img is not None
    return img


def _smoke_state() -> dict:
    """The state ``smoke`` renders (stub lanes, edges, traffic, path), captured offline."""
    import python.viz.stage as stage

    got: dict = {}
    real = stage.render_stage

    def grab(st, *a, **k):
        got["st"] = copy.deepcopy(st)
        return real(st, *a, **k)

    stage.render_stage = grab
    try:
        with tempfile.TemporaryDirectory() as td:
            stage.smoke(ui=stage.VizUI(), out=Path(td) / "f.png", write_bus=False)
    finally:
        stage.render_stage = real
    return got["st"]


def _render_state(st: dict, chase: bool = True) -> np.ndarray:
    from python.viz.stage import VizUI, render_stage

    ui = VizUI()
    ui.chase_far = chase
    ui.layers = {0}
    ui.show_nerd = False
    return render_stage(copy.deepcopy(st), ui=ui)


def _render_with_text_calls(chase: bool = False) -> tuple[np.ndarray, list]:
    """Default or chase smoke frame plus every putText (text, origin, scale) it made."""
    import cv2

    calls: list = []
    real = cv2.putText

    def rec(img, text, org, font, scale, *a, **k):
        calls.append((text, (int(org[0]), int(org[1])), float(scale)))
        return real(img, text, org, font, scale, *a, **k)

    cv2.putText = rec
    try:
        img = _render(chase=chase)
    finally:
        cv2.putText = real
    return img, calls


def _text_mask(shape, calls) -> np.ndarray:
    """True where a putText glyph may sit (box from getTextSize, padded). Heights follow the call."""
    import cv2

    m = np.zeros(shape[:2], dtype=bool)
    for text, (x, y), scale in calls:
        (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        m[max(0, y - h - 6) : y + base + 6, max(0, x - 6) : x + w + 6] = True
    return m


def frames_close(img: np.ndarray, ref: np.ndarray, ignore: np.ndarray | None = None) -> tuple[bool, str]:
    """Version-tolerant frame compare: numpy only. ``ignore`` marks pixels to leave out (text boxes)."""
    if img.shape != ref.shape:
        return False, f"shape {img.shape} != {ref.shape}"
    d = np.abs(img.astype(np.int16) - ref.astype(np.int16)).max(axis=2).astype(np.float64)
    if ignore is not None:
        d = np.where(ignore, 0.0, d)
    h, w = d.shape
    bh, bw = h // 16, w // 16
    blocks = d[: bh * 16, : bw * 16].reshape(bh, 16, bw, 16).mean(axis=(1, 3))
    mean, big, worst = float(d.mean()), int((d > 24).sum()), float(blocks.max())
    ok = mean <= GOLDEN_MEAN_MAX and big <= GOLDEN_BIG_PX_MAX and worst <= GOLDEN_BLOCK_MEAN_MAX
    return ok, f"mean={mean:.4f} (<= {GOLDEN_MEAN_MAX}), px>24={big} (<= {GOLDEN_BIG_PX_MAX}), worst 16px block={worst:.2f} (<= {GOLDEN_BLOCK_MEAN_MAX})"


def _ego_bbox(cam) -> tuple[float, float, float, float]:
    """Projected bbox (u0, v0, u1, v1) of the 4.4 x 1.85 x 1.5 m ego box."""
    from python.viz.stage import EGO_LENGTH_M, EGO_WIDTH_M

    pts = [
        cam.project(sx * EGO_WIDTH_M * 0.5, sy * EGO_LENGTH_M * 0.5, z)
        for sx in (-1, 1)
        for sy in (-1, 1)
        for z in (0.0, 1.5)
    ]
    us, vs = [p[0] for p in pts], [p[1] for p in pts]
    return float(min(us)), float(min(vs)), float(max(us)), float(max(vs))


def check_default_cam_unchanged() -> None:
    from python.viz.stage import Cam, VizUI

    cam = Cam()
    assert tuple(cam.eye) == MAIN_EYE, cam.eye
    for pt, want in MAIN_PROJECTIONS.items():
        got = cam.project(*pt)
        assert got == want, f"default Cam.project{pt} = {got}, main drew {want}"
    assert VizUI().chase_far is False, "chase_far must default off"
    assert Cam().chase_far is False
    print("default Cam: eye + 6 projections equal main, chase_far defaults off OK")


def check_default_render_matches_main() -> None:
    import cv2

    golden = cv2.imread(str(GOLDEN), cv2.IMREAD_COLOR)
    assert golden is not None, GOLDEN
    img, calls = _render_with_text_calls(chase=False)
    assert calls == MAIN_TEXT_CALLS, f"default frame text changed: {calls}"
    ok, stats = frames_close(img, golden, _text_mask(img.shape, calls))
    assert ok, f"default frame drifted from main outside the text boxes: {stats}"
    print(f"default render vs main frame (text boxes masked, text calls pinned): {stats} OK")


def check_golden_compare_is_not_meaningless() -> None:
    """The tolerant compare takes version noise and still rejects a broken render."""
    import cv2

    golden = cv2.imread(str(GOLDEN), cv2.IMREAD_COLOR)
    assert golden is not None, GOLDEN
    mask = _text_mask(golden.shape, MAIN_TEXT_CALLS)
    ok, _ = frames_close(golden, golden, mask)
    assert ok, "a frame must match itself"
    # Version noise: glyph pixels inside the text boxes move a lot; line AA moves a little.
    noisy = golden.copy()
    noisy[mask] = 255 - noisy[mask]
    edge = cv2.Canny(cv2.cvtColor(golden, cv2.COLOR_BGR2GRAY), 40, 120) > 0
    ys, xs = np.nonzero(edge & ~mask)
    pick = np.arange(0, ys.size, 8)
    noisy[ys[pick], xs[pick]] = np.clip(noisy[ys[pick], xs[pick]].astype(int) + 12, 0, 255).astype(np.uint8)
    ok, stats = frames_close(noisy, golden, mask)
    assert ok, f"text-glyph and edge anti-aliasing noise must pass: {stats}"
    # Broken renders: each must fail.
    bad: dict[str, np.ndarray] = {}
    shifted = np.roll(golden, 2, axis=1)
    bad["whole scene 2 px right"] = shifted
    ground = golden[700, 20].copy()
    cut = golden.copy()
    cut[430:560, 700:712] = ground  # a lane line segment goes missing
    bad["lane stroke missing"] = cut
    tint = golden.copy().astype(int)
    tint[300:800, :, 2] += 14  # road tone drifts
    bad["tone +14 on the road"] = np.clip(tint, 0, 255).astype(np.uint8)
    dim = golden.copy()
    dim[445:535, 610:670] = ground  # the ego car goes missing
    bad["ego car replaced"] = dim
    wipe = golden.copy()
    wipe[100:140, 20:330] = ground
    bad["a box wiped"] = wipe
    # One lane dash missing: tiny for the mean and the pixel count, so the block check has to see it.
    gray = golden.astype(int).sum(axis=2)
    ys, xs = np.nonzero(gray[450:760, 300:1000] > 330)
    y0, x0 = int(ys[0]) + 450, int(xs[0]) + 300
    dash = golden.copy()
    dash[y0 - 6 : y0 + 7, x0 - 6 : x0 + 7] = ground
    bad["one lane dash missing"] = dash
    for name, frame in bad.items():
        ok, stats = frames_close(frame, golden, mask)
        assert not ok, f"compare is too loose: '{name}' passed ({stats})"
    assert not frames_close(golden[:, :-1], golden, mask)[0]
    print(f"golden compare: passes glyph + AA noise, rejects {len(bad)} broken frames OK")


def check_chase_render_deterministic() -> None:
    a = _render(chase=True)
    b = _render(chase=True)
    assert a.shape == (800, 1280, 3) and a.dtype == np.uint8, (a.shape, a.dtype)
    assert np.array_equal(a, b), "chase render is not deterministic"
    default = _render(chase=False)
    changed = float((np.abs(a.astype(np.int16) - default.astype(np.int16)).max(axis=2) > 12).mean())
    assert changed > 0.05, f"chase frame barely differs from default ({changed:.3f})"
    # Sky above the horizon stays void; the road and agents are not.
    sky = a[30:90]
    assert float(sky.mean()) < 14.0, f"sky not void: {float(sky.mean()):.2f}"
    body = a[400:780]
    assert float((body.max(axis=2) > 60).mean()) > 0.01, "no scene content under the horizon"
    print(f"chase render: 1280x800 uint8, deterministic, {changed:.1%} of pixels differ from default OK")


def check_ribbon_on_road_below_horizon() -> None:
    import math

    from python.viz.stage import Cam, resolve_draw_range

    draw = resolve_draw_range({})
    cam = Cam(chase_far=True, ahead_m=draw.ahead_m, behind_m=draw.behind_m, fade_frac=draw.fade_frac)
    horizon_v = cam.project(0.0, cam.ahead_m, 0.0)[1]
    # No car in the ribbon here (the traffic pack has cars on the center line, and the ribbon
    # ends at the first of them; check_ribbon_stops_at_lead_vehicle covers that).
    img = _render_state(_lead_state([]))
    h, w = img.shape[:2]
    # smoke path_ego: x = 0.12 sin(i/14); stub road edges: x = +-9.25 + 0.9 sin(y/17).
    prev_v = None
    blue = 0
    ys = [float(y) for y in range(6, 41, 2)]
    for y in ys:
        px = 0.12 * math.sin(y / 14.0)
        u, v = cam.project(px, y, 0.0)
        assert 0 <= u < w and 0 <= v < h, (y, u, v)
        assert v > horizon_v, f"ribbon y={y} at v={v} is not below the horizon v={horizon_v}"
        if prev_v is not None:
            assert v < prev_v, f"farther ribbon point must sit higher: y={y} v={v} prev={prev_v}"
        prev_v = v
        ul = cam.project(-9.25 + 0.9 * math.sin(y / 17.0), y, 0.0)[0]
        ur = cam.project(9.25 + 0.9 * math.sin(y / 17.0), y, 0.0)[0]
        assert ul < u < ur, f"ribbon u={u} outside road edges [{ul}, {ur}] at y={y}"
        if _blue_at(img, cam, px, y):
            blue += 1
    assert blue >= int(0.7 * len(ys)), f"ribbon pixels are not blue at {len(ys) - blue} of {len(ys)} samples"
    print(f"ribbon: {len(ys)} samples below horizon v={horizon_v}, inside road edges, {blue} blue on the render OK")


def check_ego_centered_and_small() -> None:
    from python.viz.stage import Cam

    cam = Cam(chase_far=True)
    u0, v0, u1, v1 = _ego_bbox(cam)
    assert abs((u0 + u1) * 0.5 - cam.width * 0.5) <= 1.5, (u0, u1, cam.width)
    assert abs(cam.project(0.0, 0.0, 0.0)[0] - cam.width * 0.5) <= 1, cam.project(0.0, 0.0, 0.0)
    assert u1 - u0 >= 8.0, f"ego must stay visible, got {u1 - u0:.1f}px wide"
    assert u1 - u0 <= 0.08 * cam.width and v1 - v0 <= 0.12 * cam.height, (u1 - u0, v1 - v0)
    assert 0.35 * cam.height <= (v0 + v1) * 0.5 <= 0.90 * cam.height, "ego should sit in the lower part of the frame"
    img = _render(chase=True)
    # Tail lights: red pixels around the projected rear of the ego, centered on the car.
    red = (img[:, :, 2].astype(int) > 150) & (img[:, :, 1].astype(int) < 80) & (img[:, :, 0].astype(int) < 80)
    ys, xs = np.nonzero(red[int(v0) - 6 : int(v1) + 7, int(u0) - 6 : int(u1) + 7])
    assert xs.size >= 4, "no tail lights on the ego"
    assert abs(float(xs.mean()) + int(u0) - 6 - cam.width * 0.5) <= 3.0, "tail lights not centered on the ego"
    print(f"ego: bbox {u1 - u0:.0f}x{v1 - v0:.0f}px centered at u={(u0 + u1) * 0.5:.1f}, {xs.size} tail-light px OK")


def check_pull_back_shrinks_ego() -> None:
    from python.viz.stage import Cam

    areas = []
    for back in (18.0, 26.0, 36.0, 46.0, 64.0, 90.0):
        cam = Cam(chase_far=True, pull_back_m=back)
        u0, v0, u1, v1 = _ego_bbox(cam)
        assert abs((u0 + u1) * 0.5 - cam.width * 0.5) <= 1.5, (back, u0, u1)
        areas.append((u1 - u0) * (v1 - v0))
    assert all(a > b for a, b in zip(areas, areas[1:])), f"ego footprint not monotonic in pull-back: {areas}"
    far = Cam(chase_far=True)
    near = Cam()
    near_area = (lambda b: (b[2] - b[0]) * (b[3] - b[1]))(_ego_bbox(near))
    far_area = (lambda b: (b[2] - b[0]) * (b[3] - b[1]))(_ego_bbox(far))
    assert far_area < 0.15 * near_area, f"far chase ego {far_area:.0f}px^2 vs default {near_area:.0f}px^2"
    print("ego footprint px^2 by pull-back 18/26/36/46/64/90 m: " + ", ".join(f"{a:.0f}" for a in areas) + " OK")


def check_road_surface_needs_both_edges() -> None:
    import math

    from python.viz.stage import ASPHALT, VOID, Cam, VizUI, render_stage

    assert sum(abs(a - b) for a, b in zip(ASPHALT, VOID)) >= 30, "road surface must read against the void"

    def edge(side: str, x0: float) -> dict:
        return {"side": side, "kind": "stub", "points": [{"x": x0, "y": float(y)} for y in range(-20, 121, 5)]}

    def frame(edges: list) -> np.ndarray:
        ui = VizUI()
        ui.chase_far = True
        ui.layers = {0}
        ui.show_nerd = False
        return render_stage({"road_edges": edges, "ego": {"speed_mps": 5.0}}, ui=ui)

    cam = Cam(chase_far=True)
    u, v = cam.project(3.6, 25.0, 0.0)
    both = frame([edge("left", -9.0), edge("right", 9.0)])
    assert tuple(int(c) for c in both[v, u]) == ASPHALT, both[v, u]
    for label, edges in (("none", []), ("left only", [edge("left", -9.0)]), ("right only", [edge("right", 9.0)])):
        got = tuple(int(c) for c in frame(edges)[v, u])
        assert got != ASPHALT, f"{label}: road filled without a pair of edges, pixel {got}"
    outside = cam.project(14.0, 25.0, 0.0)
    assert tuple(int(c) for c in both[outside[1], outside[0]]) != ASPHALT, "fill leaked past the road edge"
    assert math.isfinite(float(both.mean()))
    print("road surface: filled between a left and right edge, not with none/one, not past the edge OK")


def _far_cam(st: dict):
    from python.viz.stage import Cam, resolve_draw_range

    draw = resolve_draw_range(st)
    return Cam(chase_far=True, ahead_m=draw.ahead_m, behind_m=draw.behind_m, fade_frac=draw.fade_frac)


def _lane_line(x0: float, x1: float, y0: float = -10.0, y1: float = 120.0) -> list[dict]:
    """A straight stub lane from (x0, y0) to (x1, y1), a point every 3 m."""
    n = int((y1 - y0) // 3)
    return [{"x": x0 + (x1 - x0) * i / n, "y": y0 + (y1 - y0) * i / n} for i in range(n + 1)]


def check_lanes_stay_on_road() -> None:
    import cv2

    st = _smoke_state()
    cam = _far_cam(st)
    assert len(st["road_edges"]) == 2 and len(st["lanes_ext"]) == 6
    extra = [
        {"points": _lane_line(-13.0, -13.0), "kind": "stub", "side": "left", "style": "unknown", "index": -4},
        {"points": _lane_line(13.0, 13.0), "kind": "stub", "side": "right", "style": "unknown", "index": 4},
        # Starts on the road and runs off it: only the part inside the edges may be drawn.
        {"points": _lane_line(5.35, 24.0, 0.0, 100.0), "kind": "stub", "side": "right", "style": "unknown", "index": 5},
    ]
    more = dict(st)
    more["lanes_ext"] = list(st["lanes_ext"]) + extra
    base, with_extra = _render_state(st), _render_state(more)
    # Road region = polygon between the projected road edges, grown by 3 px for stroke width.
    left = max(st["road_edges"], key=lambda e: -1 if e["side"] != "left" else len(e["points"]))
    right = max(st["road_edges"], key=lambda e: -1 if e["side"] != "right" else len(e["points"]))
    ring = [cam.project(p["x"], p["y"], 0.0) for p in left["points"] if p["y"] >= -2.0]
    ring += [cam.project(p["x"], p["y"], 0.0) for p in reversed(right["points"]) if p["y"] >= -2.0]
    road = np.zeros(base.shape[:2], np.uint8)
    cv2.fillPoly(road, [np.array(ring, dtype=np.int32)], 255)
    road = cv2.dilate(road, np.ones((7, 7), np.uint8)) > 0
    changed = np.abs(base.astype(np.int16) - with_extra.astype(np.int16)).max(axis=2) > 0
    changed[:24] = False  # header and bottom note are text; the bottom note counts lanes
    changed[-30:] = False
    off_road = int((changed & ~road).sum())
    on_road = int((changed & road).sum())
    assert off_road == 0, f"{off_road} lane pixels drawn off the road surface"
    assert on_road >= 30, f"the lane that starts on the road lost its on-road part ({on_road} px)"
    print(f"lanes: off-road lane pixels = {off_road}, on-road part of the diverging lane = {on_road} px OK")


def check_lanes_not_invented_without_road_pair() -> None:
    """No pair of road edges means no road to clip against: lanes draw as before."""
    st = _smoke_state()
    st["road_edges"] = []
    st["edges"] = []
    one = {"points": _lane_line(-13.0, -13.0), "kind": "stub", "side": "left", "style": "unknown", "index": -4}
    more = dict(st)
    more["lanes_ext"] = list(st["lanes_ext"]) + [one]
    changed = np.abs(_render_state(st).astype(np.int16) - _render_state(more).astype(np.int16)).max(axis=2) > 0
    changed[:24] = False  # header and bottom note are text; the bottom note counts lanes
    changed[-30:] = False
    assert int(changed.sum()) >= 30, "a lane must still draw when the state has no road edges"
    print(f"lanes: with no road edges the lane still draws ({int(changed.sum())} px) OK")


def check_lane_clip_cuts_at_the_edge() -> None:
    """``_clip_to_road`` ends a lane on the edge itself, not at the next sample."""
    from python.viz.stage import _clip_to_road

    def edge(x: float) -> list[dict]:
        return [{"x": x, "y": float(y)} for y in range(0, 101, 10)]

    sides = {"left": edge(-10.0), "right": edge(10.0)}
    # (0, 5) -> (30, 95): crosses x = 10 at y = 35. Samples are 30 m apart, so a cut at the
    # next sample would run 20 m of lane off the road.
    out = _clip_to_road([{"x": 0.0, "y": 5.0}, {"x": 30.0, "y": 95.0}], sides)
    assert len(out) == 1 and len(out[0]) == 2, out
    end = out[0][-1]
    assert abs(end["x"] - 10.0) < 0.05 and abs(end["y"] - 35.0) < 0.2, end
    # (-30, 5) -> (0, 95): off the road, enters at x = -10 (y = 65), then stays on it.
    out = _clip_to_road([{"x": -30.0, "y": 5.0}, {"x": 0.0, "y": 95.0}], sides)
    assert len(out) == 1, out
    start = out[0][0]
    assert abs(start["x"] + 10.0) < 0.05 and abs(start["y"] - 65.0) < 0.2, start
    # Leaves through the right edge and the far end of the span in the same segment: the nearer cut wins.
    out = _clip_to_road([{"x": 0.0, "y": 95.0}, {"x": 30.0, "y": 105.0}], sides)
    assert len(out) == 1 and abs(out[0][-1]["x"] - 10.0) < 0.05 and abs(out[0][-1]["y"] - 98.33) < 0.1, out
    # Straight past the ends of the road span: cut at y = 100, and an approach from y < 0 starts at y = 0.
    out = _clip_to_road([{"x": 0.0, "y": 95.0}, {"x": 0.0, "y": 105.0}], sides)
    assert len(out) == 1 and abs(out[0][-1]["y"] - 100.0) < 0.05, out
    out = _clip_to_road([{"x": 0.0, "y": -5.0}, {"x": 0.0, "y": 5.0}], sides)
    assert len(out) == 1 and abs(out[0][0]["y"] - 0.0) < 0.05, out
    # A lane that never touches the road gives nothing; one fully inside comes back whole.
    assert _clip_to_road([{"x": 14.0, "y": 5.0}, {"x": 14.0, "y": 95.0}], sides) == []
    inner = [{"x": 1.0, "y": 5.0}, {"x": 2.0, "y": 50.0}, {"x": 3.0, "y": 95.0}]
    assert _clip_to_road(inner, sides) == [inner]
    # No road pair, no clip result: the caller then keeps drawing the lane as before.
    assert _clip_to_road(inner, {}) == []
    print("lane clip: cut lands on the edge (10.0, 35.0) and (-10.0, 65.0), outside lane dropped, inside lane whole OK")


def check_ribbon_clip_ends_at_rear_bumper() -> None:
    """``_clip_ribbon_at_vehicles`` ends the path at the car's rear, and only for cars in the band."""
    from python.viz.stage import _clip_ribbon_at_vehicles

    path = [{"x": 0.0, "y": float(y), "z": 0.0} for y in range(0, 61, 5)]
    car = {"class": "vehicle", "yaw": 1.5708}
    lead = dict(car, x=0.2, y=20.0)  # 4.2 m long: rear at 17.9
    out = _clip_ribbon_at_vehicles(path, 0.9, [lead])
    assert abs(out[-1]["y"] - 17.9) < 0.3 and out[-1]["y"] < 17.9, out[-1]
    assert [p["y"] for p in out[:-1]] == [0.0, 5.0, 10.0, 15.0], [p["y"] for p in out]
    nearest = _clip_ribbon_at_vehicles(path, 0.9, [dict(car, x=0.0, y=40.0), lead, dict(car, x=0.0, y=30.0)])
    assert abs(nearest[-1]["y"] - out[-1]["y"]) < 1e-6, "the nearest car in the band sets the cut"
    assert _clip_ribbon_at_vehicles(path, 0.9, [dict(car, x=3.6, y=20.0)]) == path, "next-lane car must not cut"
    assert _clip_ribbon_at_vehicles(path, 0.9, [dict(car, x=0.0, y=-5.0)]) == path, "car behind must not cut"
    assert _clip_ribbon_at_vehicles(path, 0.9, []) == path
    close = _clip_ribbon_at_vehicles(path, 0.9, [dict(car, x=0.0, y=4.0)])  # rear at 1.9
    assert len(close) == 2 and abs(close[-1]["y"] - 1.75) < 0.01, close
    print(f"ribbon clip: ends at y={out[-1]['y']:.2f} for a lead rear at 17.9; side/behind/none leave it whole OK")


def _lead_state(tracks: list[dict]) -> dict:
    st = _smoke_state()
    st["tracks"] = tracks
    st["tracks_n"] = st["objects_n"] = len(tracks)
    st["signs"] = []
    return st


def _blue_at(img: np.ndarray, cam, x: float, y: float) -> bool:
    """Ribbon fill beside the centerline (the thin forecast line a lead draws sits on it)."""
    for dx in (-0.6, 0.6):
        u, v = cam.project(x + dx, y, 0.0)
        patch = img[max(0, v - 1) : v + 2, max(0, u - 1) : u + 2].reshape(-1, 3).astype(int)
        if bool(((patch[:, 0] - patch[:, 2]) > 40).all()):
            return True
    return False


def check_ribbon_stops_at_lead_vehicle() -> None:
    import math

    car = {"class": "vehicle", "speed_mps": 10.0, "yaw": 1.5708, "yaw_rate": 0.0}
    lead = dict(car, id=1, x=0.0, y=20.0)  # in the ribbon, rear bumper at y = 17.9
    st = _lead_state([lead])
    cam = _far_cam(st)
    img = _render_state(st)
    px = lambda y: 0.12 * math.sin(y / 14.0)  # smoke path_ego
    near = [float(y) for y in range(6, 17, 2)]
    far = [float(y) for y in range(30, 39, 2)]  # past the lead and past what its roof hides
    n_near = sum(_blue_at(img, cam, px(y), y) for y in near)
    n_far = sum(_blue_at(img, cam, px(y), y) for y in far)
    assert n_near >= int(0.7 * len(near)), f"ribbon missing before the lead: {n_near}/{len(near)} blue"
    assert n_far == 0, f"ribbon runs on past the lead vehicle: {n_far}/{len(far)} samples beyond it are blue"
    # A car in the next lane and a car behind the ego do not cut the ribbon.
    side = dict(car, id=2, x=3.6, y=12.0)
    behind = dict(car, id=3, x=0.0, y=-5.0)
    st2 = _lead_state([dict(side), dict(behind)])
    img2 = _render_state(st2)
    n_open = sum(_blue_at(img2, cam, px(y), y) for y in far)
    assert n_open >= int(0.7 * len(far)), f"ribbon cut short by a car that is not in it: {n_open}/{len(far)} blue"
    print(f"ribbon: {n_near}/{len(near)} blue before the lead, {n_far}/{len(far)} past it; {n_open}/{len(far)} with only side/behind cars OK")


def check_scene_ribbon_stops_at_lead_vehicle() -> None:
    """The perceived-lane (--scene-ckpt) ribbon is cut the same way as the planner ribbon."""
    from python.viz.scene_ribbon import LOOKAHEADS_M

    car = {"class": "vehicle", "speed_mps": 10.0, "yaw": 1.5708, "yaw_rate": 0.0}
    ys = [float(y) for y in range(23, 29, 1)]

    def frame(tracks: list[dict]) -> tuple[np.ndarray, object]:
        st = _lead_state(tracks)
        st["scene_ckpt"] = {"confidence": 0.9, "centers": [{"x": 0.0, "y": float(y)} for y in LOOKAHEADS_M]}
        return _render_state(st), _far_cam(st)

    img, cam = frame([dict(car, id=1, x=0.0, y=14.0)])  # rear bumper at y = 11.9
    img0, _ = frame([])
    n_open = sum(_blue_at(img0, cam, 0.0, y) for y in ys)
    n_cut = sum(_blue_at(img, cam, 0.0, y) for y in ys)
    assert n_open >= int(0.7 * len(ys)), f"scene ribbon not drawn with no car: {n_open}/{len(ys)} blue"
    assert n_cut == 0, f"scene ribbon runs on past the lead vehicle: {n_cut}/{len(ys)} blue"
    # No CIPV tagged: the car the scene ribbon ends at wears the highlight; a next-lane car does not.
    st = _lead_state([dict(car, id=1, x=0.0, y=14.0), dict(car, id=2, x=3.6, y=12.0)])
    st["planner"] = dict(st.get("planner") or {}, cipv_id=None)
    st["scene_ckpt"] = {"confidence": 0.9, "centers": [{"x": 0.0, "y": float(y)} for y in LOOKAHEADS_M]}
    himg = _render_state(st).astype(int)
    u, v = cam.project(0.0, 14.0, 1.55)
    assert (himg[v, u][0] - himg[v, u][2]) > 40, f"scene ribbon blocker not highlighted: {himg[v, u]}"
    u, v = cam.project(3.6, 12.0, 1.55)
    assert abs(int(himg[v, u][0]) - int(himg[v, u][2])) < 30, himg[v, u]
    print(f"scene ribbon: {n_open}/{len(ys)} blue with no car, {n_cut}/{len(ys)} past a lead at 14 m; its blocker is highlighted OK")


def _review_frames() -> dict[str, dict]:
    """The exact states ``scripts/render_chase_cam_stills.py`` renders for review."""
    import python.viz.stage as stage
    import render_chase_cam_stills as stills

    return stills.build_frames(stage)


def _road_mask(st: dict) -> np.ndarray:
    """The road surface on screen: the polygon between the projected left and right road edge."""
    import cv2

    from python.viz.stage import _draw_y_lo

    cam = _far_cam(st)
    lo, hi = _draw_y_lo(cam), cam.ahead_m
    left = [e for e in st["road_edges"] if e["side"] == "left"][0]["points"]
    right = [e for e in st["road_edges"] if e["side"] == "right"][0]["points"]
    ring = [cam.project(p["x"], p["y"], 0.0) for p in left if lo <= p["y"] <= hi]
    ring += [cam.project(p["x"], p["y"], 0.0) for p in reversed(right) if lo <= p["y"] <= hi]
    road = np.zeros((cam.height, cam.width), np.uint8)
    cv2.fillPoly(road, [np.array(ring, dtype=np.int32)], 255)
    assert int((road > 0).sum()) > 50_000, "road surface mask is empty"
    return road > 0


def _render_without(st: dict, *, lanes: bool = False, forecast: bool = False) -> np.ndarray:
    from python.viz.stage import VizUI, render_stage

    st = copy.deepcopy(st)
    ui = VizUI()
    ui.chase_far = True
    ui.layers = {0}
    ui.show_nerd = False
    if lanes:
        st["lanes_ext"] = []
        st["lanes"] = []
    if forecast:
        ui.debug.viz_forecast = False
    return render_stage(st, ui=ui)


def _changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    d[:24] = 0  # header and bottom note are text
    d[-30:] = 0
    return d


def check_review_frames_no_line_off_road() -> None:
    """Lane lines and forecast lines: no pixel outside the drawn road surface, on the reviewed frames."""
    import cv2

    for name, st in _review_frames().items():
        road = cv2.dilate(_road_mask(st).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        full = _render_state(st)
        lines_off = _render_without(st, lanes=True, forecast=True)
        diff = _changed(full, lines_off) > 0
        off, on = int((diff & ~road).sum()), int((diff & road).sum())
        assert off == 0, f"{name}: {off} lane/forecast line pixels outside the road surface"
        assert on >= 300, f"{name}: lines vanished from the road too ({on} px)"
        lanes_only = _changed(full, _render_without(st, lanes=True)) > 0
        fc_only = _changed(full, _render_without(st, forecast=True)) > 0
        assert int((lanes_only & ~road).sum()) == 0 and int((fc_only & ~road).sum()) == 0
        print(f"review frame '{name}': line pixels off the road = {off}, on the road = {on} OK")


def check_agent_forecast_is_not_ribbon_blue() -> None:
    """Agent predicted paths get their own hue in far chase; ice blue is the ego ribbon's."""
    st = _review_frames()["ribbon"]
    diff = _changed(_render_state(st), _render_without(st, forecast=True))
    full = _render_state(st).astype(int)
    strong = diff > 40
    blue = strong & ((full[:, :, 0] - full[:, :, 2]) > 20)
    orange = strong & ((full[:, :, 2] - full[:, :, 0]) > 40)
    assert int(orange.sum()) >= 40, f"no forecast-hued pixels: {int(orange.sum())}"
    assert int(blue.sum()) == 0, f"{int(blue.sum())} forecast pixels are ice blue like the ego ribbon"
    print(f"agent forecast: {int(orange.sum())} px in the forecast hue, {int(blue.sum())} px ice blue OK")


def check_cars_past_lead_not_highlighted() -> None:
    """Only the lead (and the car the ribbon ends at) wears the ice highlight; cars farther along the lane stay grey."""
    st = _review_frames()["lanes"]
    cam = _far_cam(st)
    img = _render_state(st).astype(int)

    def top(x: float, y: float) -> np.ndarray:
        u, v = cam.project(x, y, 1.55)
        return img[v, u]

    lead = top(0.15, 14.0)  # id 1, the CIPV
    assert (lead[0] - lead[2]) > 40, f"lead lost its highlight: {lead}"
    for tid, (x, y) in {8: (0.1, 32.0), 13: (0.05, 50.0)}.items():
        c = top(x, y)
        assert abs(int(c[0]) - int(c[2])) < 30, f"car {tid} past the lead shares the ego highlight colour: {c}"
    # The next-lane car in the ribbon frame was never highlighted and still is not.
    rb = _review_frames()["ribbon"]
    rcam = _far_cam(rb)
    rimg = _render_state(rb).astype(int)
    u, v = rcam.project(3.6, 12.0, 1.55)
    side = rimg[v, u]
    assert abs(int(side[0]) - int(side[2])) < 30, side
    # No CIPV tagged: the car the ribbon ends at still wears the highlight, the side car does not.
    nolead = copy.deepcopy(rb)
    nolead["planner"] = dict(nolead.get("planner") or {}, cipv_id=None)
    nimg = _render_state(nolead).astype(int)
    u, v = rcam.project(0.0, 20.0, 1.55)
    blocker = nimg[v, u]
    assert (blocker[0] - blocker[2]) > 40, f"the car the ribbon ends at is not highlighted: {blocker}"
    u, v = rcam.project(3.6, 12.0, 1.55)
    assert abs(int(nimg[v, u][0]) - int(nimg[v, u][2])) < 30
    print("highlight: lead blue, cars 8 and 13 past it grey, side car grey; ribbon blocker blue without a CIPV OK")


def check_track_forecast_clipped_where_it_leaves_the_road() -> None:
    """A car heading off the right edge: its most-likely forecast stops at the edge, it is not drawn on the void."""
    import cv2

    st = copy.deepcopy(_review_frames()["ribbon"])
    st["tracks"] = list(st["tracks"]) + [
        {"id": 9, "class": "vehicle", "x": 7.0, "y": 10.0, "speed_mps": 20.0, "yaw": 0.55, "yaw_rate": 0.0},
    ]
    road = cv2.dilate(_road_mask(st).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    diff = _changed(_render_state(st), _render_without(st, forecast=True)) > 0
    assert int((diff & road).sum()) >= 100
    assert int((diff & ~road).sum()) == 0, f"{int((diff & ~road).sum())} forecast pixels off the road"
    print(f"track forecast leaving the road: {int((diff & road).sum())} px on it, 0 off it OK")


def check_state_fans_on_road_and_not_ribbon_blue() -> None:
    """``state['agents'][i]['path_ego']`` fans follow the same two rules as the track forecasts."""
    import cv2

    st = copy.deepcopy(_review_frames()["lanes"])
    st["agents"] = [
        {"x": 3.0, "y": 10.0, "yaw": 1.5708, "path_ego": [{"x": 3.0 + 1.0 * i, "y": 10.0 + 2.5 * i} for i in range(0, 25)]},
        {"x": -3.0, "y": 10.0, "yaw": 1.5708, "path_ego": [{"x": -3.0 - 0.6 * i, "y": 10.0 + 2.0 * i} for i in range(0, 25)]},
    ]
    road = cv2.dilate(_road_mask(st).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    full = _render_state(st)
    stripped = copy.deepcopy(st)
    stripped["agents"] = []
    diff = _changed(full, _render_state(stripped))
    changed = diff > 0
    assert int((changed & ~road).sum()) == 0, f"{int((changed & ~road).sum())} agent fan pixels off the road"
    assert int((changed & road).sum()) >= 40, "agent fans vanished"
    f = full.astype(int)
    assert int(((diff > 6) & ((f[:, :, 0] - f[:, :, 2]) > 10)).sum()) == 0, "agent fan drawn in ego-ribbon blue"
    assert int(((diff > 6) & ((f[:, :, 2] - f[:, :, 0]) > 10)).sum()) >= 20, "agent fan not in the forecast hue"
    print(f"agent state fans: {int((changed & road).sum())} px on the road, 0 off it, none ice blue OK")


def check_speed_readout() -> None:
    from python.viz.stage import chase_speed_text

    assert chase_speed_text({"ego": {"speed_mps": 14.0}}) == "31"
    assert chase_speed_text({"ego": {"speed_mps": 0.0}}) == "0"
    assert chase_speed_text({}) == "--"
    assert chase_speed_text({"ego": {"speed_mps": float("nan")}}) == "--"
    chase = _render(chase=True)
    default = _render(chase=False)
    region = (slice(36, 120), slice(14, 260))
    bright_c = int((chase[region].min(axis=2) > 200).sum())
    bright_d = int((default[region].min(axis=2) > 200).sum())
    assert bright_c >= 150 and bright_d == 0, (bright_c, bright_d)
    print(f"speed readout: 14 m/s -> 31 mph, {bright_c} bright px top-left vs {bright_d} on default OK")


def check_bev_wins_over_chase_far() -> None:
    from python.viz.stage import Cam, VizUI, render_stage

    assert Cam(top_down=True, chase_far=True).eye == Cam(top_down=True).eye
    assert Cam(top_down=True, chase_far=True).far is False
    bev = VizUI()
    bev.top_down = True
    bev.layers = {0}
    bev.show_nerd = False
    both = VizUI()
    both.top_down = True
    both.chase_far = True
    both.layers = {0}
    both.show_nerd = False
    st = {"ego": {"speed_mps": 9.0}}
    a, b = render_stage(dict(st), ui=bev), render_stage(dict(st), ui=both)
    assert np.array_equal(a, b), "chase_far must not change the BEV view"
    print("BEV (T) wins: chase_far leaves the top-down frame byte-identical OK")


def check_cli_flag_opt_in() -> None:
    from python.run_vision import build_parser, resolve_main_view

    ap = build_parser()
    bare = ap.parse_args([])
    assert getattr(bare, "chase_far", None) is False
    on = ap.parse_args(["--chase-far"])
    assert on.chase_far is True
    choice = resolve_main_view(on)
    assert choice.view == "classic" and choice.classic_enabled is True, choice
    assert resolve_main_view(bare).view != "classic" or bare.enable_classic_view
    src = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8")
    assert src.index("ui = VizUI()") < src.index('ui.chase_far = bool(getattr(args, "chase_far", False))') < src.index(
        "ui.record_browser = _ask_strip_folder"
    ), "the supervisor must hand --chase-far to the VizUI it draws with"
    print("CLI: --chase-far defaults off; on, it selects the stage view without touching the default OK")


CHECKS = [
    check_default_cam_unchanged,
    check_default_render_matches_main,
    check_golden_compare_is_not_meaningless,
    check_chase_render_deterministic,
    check_ribbon_on_road_below_horizon,
    check_ego_centered_and_small,
    check_pull_back_shrinks_ego,
    check_road_surface_needs_both_edges,
    check_lanes_stay_on_road,
    check_lanes_not_invented_without_road_pair,
    check_lane_clip_cuts_at_the_edge,
    check_ribbon_clip_ends_at_rear_bumper,
    check_ribbon_stops_at_lead_vehicle,
    check_scene_ribbon_stops_at_lead_vehicle,
    check_review_frames_no_line_off_road,
    check_agent_forecast_is_not_ribbon_blue,
    check_cars_past_lead_not_highlighted,
    check_state_fans_on_road_and_not_ribbon_blue,
    check_track_forecast_clipped_where_it_leaves_the_road,
    check_speed_readout,
    check_bev_wins_over_chase_far,
    check_cli_flag_opt_in,
]


def main() -> None:
    failed = 0
    for fn in CHECKS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - report every check, then fail once
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    if failed:
        print(f"test_viz_chase_cam: {failed} of {len(CHECKS)} FAILED")
        raise SystemExit(1)
    print("test_viz_chase_cam: all OK")


if __name__ == "__main__":
    main()
