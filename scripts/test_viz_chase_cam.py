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
    img = _render(chase=False)
    assert img.shape == golden.shape, (img.shape, golden.shape)
    diff = cv2.absdiff(img, golden).max(axis=2)
    bad = int((diff > 24).sum())
    mean = float(diff.mean())
    # Same cv2 draws the same bytes. A different cv2 build moves AA pixels by a few
    # levels, never by 24. Any pixel that far off is a drawing change.
    assert bad == 0 and mean <= 0.02, f"default frame drifted from main: {bad} px > 24 levels, mean={mean:.4f}"
    print(f"default render vs main frame: mean |d|={mean:.4f}, px over 24 levels: {bad} OK")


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
    img = _render(chase=True)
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
        patch = img[max(0, v - 2) : v + 3, max(0, u - 2) : u + 3].reshape(-1, 3).astype(int)
        if int(((patch[:, 0] - patch[:, 2]) > 40).any()):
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
    check_chase_render_deterministic,
    check_ribbon_on_road_below_horizon,
    check_ego_centered_and_small,
    check_pull_back_shrinks_ego,
    check_road_surface_needs_both_edges,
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
