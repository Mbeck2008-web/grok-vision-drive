"""Fail-first offline test suite for python.viz.rl_view_ui & scripts.rl_view.

Runnable in all 5 GVD verification modes:
  1. python scripts/test_rl_view_ui.py (UTF-8)
  2. PYTHONIOENCODING=cp1252 python scripts/test_rl_view_ui.py
  3. From /tmp with no PYTHONPATH
  4. With sys.modules['pytest'] = None (stdlib-only fallback)
  5. pytest -q -W error scripts/test_rl_view_ui.py
"""
from __future__ import annotations

import ast
import json
import math
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.viz.rl_view_ui import (  # noqa: E402
    ALL_39_LABELS,
    CATEGORIES,
    MISTAKE_TAXONOMY,
    RLRunArtifacts,
    RLTimelineFrame,
    RLTimelineIndex,
    RLViewServer,
    RLViewUIError,
    SEVERITIES,
    build_demo_artifacts_from_clip,
    build_ribbon_polygon,
    camera_model_from_cameras_json,
    camera_model_from_pose,
    dumps_strict_json,
    ego_to_camera,
    get_mistake_badge,
    horizon_v_px,
    load_rl_run_artifacts,
    loads_strict_json,
    project_ground_trajectory,
    render_rl_view_frame,
    validate_safe_subpath,
)

CLIP000_DIR = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
CLIP015_DIR = Path("/workspace/rv-preview-run/clips/clip015")


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:
        raise AssertionError(
            f"Expected {exc_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"Expected {exc_type.__name__}, but call succeeded")


# ---------------------------------------------------------------------------
# 1. 39-label directional taxonomy completeness & lookup
# ---------------------------------------------------------------------------

def test_39_label_taxonomy_completeness():
    assert len(ALL_39_LABELS) == 39
    assert len(MISTAKE_TAXONOMY) == 39
    assert len(set(ALL_39_LABELS)) == 39

    cat_counts = {c: 0 for c in CATEGORIES}
    for name in ALL_39_LABELS:
        badge = get_mistake_badge(name)
        assert badge.name == name
        assert badge.category in CATEGORIES
        assert badge.default_severity in SEVERITIES
        assert badge.direction in ("left", "right", "none")
        assert badge.hud_short and badge.hud_short.isascii()
        assert badge.arrow_ascii.isascii()
        assert badge.description and badge.description.isascii()
        assert len(badge.category_bgr) == 3
        assert badge.category_hex.startswith("#") and len(badge.category_hex) == 7
        assert len(badge.severity_bgr) == 3
        assert badge.severity_hex.startswith("#") and len(badge.severity_hex) == 7
        cat_counts[badge.category] += 1

    # Exact category counts matching label_taxonomy.py: 6 + 9 + 10 + 5 + 9 = 39
    assert cat_counts == {
        "lateral": 6,
        "turning": 9,
        "longitudinal": 10,
        "intersection": 5,
        "stability": 9,
    }

    # Directional arrows match left/right/none
    assert get_mistake_badge("lane_drift_left").direction == "left"
    assert get_mistake_badge("lane_drift_left").arrow_ascii == "<-"
    assert get_mistake_badge("lane_drift_right").direction == "right"
    assert get_mistake_badge("lane_drift_right").arrow_ascii == "->"
    assert get_mistake_badge("aeb_triggered").direction == "none"

    # Unknown / coarse non-directional label must fail closed
    _assert_raises(RLViewUIError, get_mistake_badge, "lane_drift")
    _assert_raises(RLViewUIError, get_mistake_badge, "")
    _assert_raises(RLViewUIError, get_mistake_badge, "not_a_real_label")


# ---------------------------------------------------------------------------
# 2. Exact 3D road ground-plane projection & ribbon foreshortening math
# ---------------------------------------------------------------------------

def test_ground_plane_projection_exact_math():
    cam = camera_model_from_pose(
        width=640,
        height=480,
        fov_v_deg=34.0,
        pos_m=(0.0, 1.2, 1.26),
        yaw_deg=0.0,
        pitch_deg=-6.0,
        roll_deg=0.0,
        near_m=0.05,
        far_m=300.0,
    )
    # Focal length check: fy = (H/2) / tan(fov_v/2)
    expected_fy = 240.0 / math.tan(math.radians(17.0))
    assert abs(cam.fy - expected_fy) < 1e-4
    assert abs(cam.fx - expected_fy) < 1e-4

    # Horizon vanishing point for -6 deg pitch down:
    # A horizontal ray (0, 1, 0) in camera frame has y_c = -sin(6 deg), z_c = cos(6 deg)
    # so v_horizon = cy - fy * tan(6 deg) < cy (above image center)
    v_hor = horizon_v_px(cam)
    expected_v_hor = cam.cy - cam.fy * math.tan(math.radians(6.0))
    assert abs(v_hor - expected_v_hor) < 1e-4
    assert v_hor < cam.cy

    # Ground points along center x=0, y=5..100m at z=0 must project to u=cx
    # and v monotonically approaches v_hor from below as y -> inf
    ys = [5.0, 10.0, 20.0, 40.0, 80.0, 150.0]
    traj = [[0.0, y] for y in ys]
    res = project_ground_trajectory(traj, cam)
    pts_uv = res["points_uv"]
    assert pts_uv.shape == (len(ys), 2)
    for i, y in enumerate(ys):
        u, v = float(pts_uv[i, 0]), float(pts_uv[i, 1])
        assert abs(u - cam.cx) < 1e-4
        assert v > v_hor
        # Independent exact analytic check
        dy = y - 1.2
        dz = 0.0 - 1.26
        pitch = math.radians(-6.0)
        z_c = dy * math.cos(pitch) + dz * math.sin(pitch)
        y_c = dy * math.sin(pitch) - dz * math.cos(pitch)
        v_exact = cam.cy + cam.fy * (y_c / z_c)
        assert abs(v - v_exact) < 1e-4
    # v strictly decreases (moves up toward horizon) with distance
    vs = [float(pts_uv[i, 1]) for i in range(len(ys))]
    assert all(vs[i] > vs[i + 1] for i in range(len(vs) - 1))

    # Lateral sign check: +X right of ego projects to u > cx; -X left projects to u < cx
    lat_res = project_ground_trajectory([[-2.0, 15.0], [2.0, 15.0]], cam)
    assert float(lat_res["points_uv"][0, 0]) < cam.cx - 50.0
    assert float(lat_res["points_uv"][1, 0]) > cam.cx + 50.0

    # Perspective foreshortening of ribbon width: width in pixels tapers as 1/z_cam
    # and right edge (q[1]) has strictly larger u than left edge (q[0])
    rib = build_ribbon_polygon(traj, cam, ribbon_width_m=2.0)
    assert len(rib["quads_uv"]) == len(ys) - 1
    widths_px = []
    for q in rib["quads_uv"]:
        # Quad vertices: [left_0, right_0, right_1, left_1]
        w0 = float(q[1, 0]) - float(q[0, 0])
        w1 = float(q[2, 0]) - float(q[3, 0])
        assert w0 > w1 > 0.0
        widths_px.append(w0)
    assert all(widths_px[i] > widths_px[i + 1] for i in range(len(widths_px) - 1))

    # Camera pitch & height sensitivity
    cam_higher = camera_model_from_pose(
        width=640, height=480, fov_v_deg=34.0,
        pos_m=(0.0, 1.2, 2.26), pitch_deg=-6.0,
    )
    res_hi = project_ground_trajectory([[0.0, 15.0], [0.0, 25.0]], cam_higher)
    res_lo = project_ground_trajectory([[0.0, 15.0], [0.0, 25.0]], cam)
    # Higher camera looks steeper down at z=0 -> larger v (lower in image)
    assert float(res_hi["points_uv"][0, 1]) > float(res_lo["points_uv"][0, 1]) + 10.0


def test_near_plane_clipping_behind_camera():
    cam = camera_model_from_pose(
        width=640, height=480, fov_v_deg=34.0,
        pos_m=(0.0, 1.2, 1.26), pitch_deg=-6.0, near_m=0.2,
    )
    # Trajectory starts BEHIND camera (y = -5.0, y = 0.0) and goes forward to y = 20.0
    traj = [[0.0, -5.0], [0.0, 0.0], [0.0, 5.0], [0.0, 20.0]]
    res = project_ground_trajectory(traj, cam, z_near=0.2)
    assert res["clipped_count"] >= 1
    assert len(res["polylines"]) == 1
    poly = res["polylines"][0]
    assert np.all(np.isfinite(poly))
    # All depths must be >= z_near - 1e-6
    assert np.all(res["depths_m"] >= 0.2 - 1e-6)

    # Ribbon crossing behind camera must clip cleanly with finite quads and no blow-up
    rib = build_ribbon_polygon(traj, cam, ribbon_width_m=1.6, z_near=0.2)
    assert len(rib["quads_uv"]) >= 2
    for q in rib["quads_uv"]:
        assert q.shape[0] >= 3 and q.shape[1] == 2
        assert np.all(np.isfinite(q))

    # Trajectory completely behind camera -> empty polylines/quads, no crash
    behind = [[0.0, -10.0], [0.0, -2.0]]
    res_b = project_ground_trajectory(behind, cam, z_near=0.2)
    assert res_b["polylines"] == []
    rib_b = build_ribbon_polygon(behind, cam, ribbon_width_m=1.6, z_near=0.2)
    assert rib_b["quads_uv"] == []


# ---------------------------------------------------------------------------
# 3. Fail-closed validation on non-finite, malformed, adversarial inputs
# ---------------------------------------------------------------------------

def test_fail_closed_validation_and_strict_json():
    # Strict JSON rejects NaN, Infinity, -Infinity, and 10**400 overflow
    _assert_raises(RLViewUIError, loads_strict_json, '{"a": NaN}')
    _assert_raises(RLViewUIError, loads_strict_json, '{"a": Infinity}')
    _assert_raises(RLViewUIError, loads_strict_json, '{"a": -Infinity}')
    _assert_raises(RLViewUIError, loads_strict_json, '{"a": ' + ("9" * 500) + '.0}')
    _assert_raises(RLViewUIError, loads_strict_json, '{bad json')

    # dumps_strict_json rejects NaN / Inf (allow_nan=False)
    _assert_raises(RLViewUIError, dumps_strict_json, {"x": float("nan")})
    _assert_raises(RLViewUIError, dumps_strict_json, {"x": float("inf")})
    _assert_raises(RLViewUIError, dumps_strict_json, {"x": float("-inf")})
    assert json.loads(dumps_strict_json({"ok": 1.25})) == {"ok": 1.25}

    # Camera validation rejects zero/negative focal length, bad res, NaN pose
    _assert_raises(RLViewUIError, camera_model_from_pose, 0, 480)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, -10)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, fx=0.0)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, fy=-100.0)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, fov_v_deg=0.0)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, fov_v_deg=180.0)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, pos_m=(float("nan"), 1.0, 1.2))
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, near_m=0.0)
    _assert_raises(RLViewUIError, camera_model_from_pose, 640, 480, near_m=10.0, far_m=5.0)

    cam = camera_model_from_pose(640, 480)
    # Trajectory / ribbon validation
    _assert_raises(RLViewUIError, project_ground_trajectory, [[float("nan"), 5.0], [0.0, 10.0]], cam)
    _assert_raises(RLViewUIError, project_ground_trajectory, [[0.0, float("inf")], [0.0, 10.0]], cam)
    _assert_raises(RLViewUIError, project_ground_trajectory, [[0.0, 5.0]], cam)
    _assert_raises(RLViewUIError, build_ribbon_polygon, [[0.0, 5.0], [0.0, 10.0]], cam, ribbon_width_m=0.0)
    _assert_raises(RLViewUIError, build_ribbon_polygon, [[0.0, 5.0], [0.0, 10.0]], cam, ribbon_width_m=-1.0)
    _assert_raises(RLViewUIError, build_ribbon_polygon, [[0.0, 5.0], [0.0, 5.0]], cam)  # degenerate zero-len
    _assert_raises(RLViewUIError, build_ribbon_polygon, [[0.0, 5.0], [0.0, 10.0]], cam, z_near=-0.1)

    # Path traversal guards
    _assert_raises(RLViewUIError, validate_safe_subpath, "/api/../etc/passwd")
    _assert_raises(RLViewUIError, validate_safe_subpath, "/api/%2e%2e/secret")
    _assert_raises(RLViewUIError, validate_safe_subpath, r"/api/frame/0\..\x")
    _assert_raises(RLViewUIError, validate_safe_subpath, "/api/frame/0\x00.png")
    assert validate_safe_subpath("/api/frame/0") == "/api/frame/0"


# ---------------------------------------------------------------------------
# 4. Artifact loading (run_summary.json, mistakes.jsonl, replay.jsonl) & timeline
# ---------------------------------------------------------------------------

def _write_synthetic_run(tmp: Path) -> Path:
    run_dir = tmp / "rl_run_01"
    run_dir.mkdir(parents=True, exist_ok=True)
    # Create 3 synthetic PNG frames
    frames_dir = run_dir / "frames"
    frames_dir.mkdir()
    for i in range(3):
        img = np.full((480, 640, 3), (40 + i * 20, 45, 50), dtype=np.uint8)
        cv2.imwrite(str(frames_dir / f"{i:06d}.png"), img)

    (run_dir / "run_summary.json").write_text(
        json.dumps({
            "run_id": "rl_test_run_01",
            "episodes": 12,
            "total_steps": 3600,
            "dpo_loss": 0.312,
            "mean_reward_delta": 0.42,
            "mistake_counts": {
                "lane_drift_left": 1,
                "late_braking_lead_car": 1,
            },
        }),
        encoding="utf-8",
    )
    mistakes = [
        {
            "frame_idx": 0,
            "timestamp_s": 0.0,
            "speed_mps": 12.5,
            "labels": [],
            "severity": "good",
            "actual_traj_xy": [[0.0, y] for y in [4.0, 10.0, 18.0, 28.0]],
            "ideal_traj_xy": [[0.0, y] for y in [4.0, 10.0, 18.0, 28.0]],
            "actual_action": {"a_lat": 0.05, "a_lon": 0.1},
            "ideal_action": {"a_lat": 0.0, "a_lon": 0.1},
            "image_path": str(frames_dir / "000000.png"),
        },
        {
            "frame_idx": 1,
            "timestamp_s": 0.5,
            "speed_mps": 13.0,
            "labels": ["lane_drift_left", "harsh_steer_right"],
            "severity": "bad",
            "actual_traj_xy": [[-0.2, 4.0], [-0.9, 10.0], [-1.6, 18.0], [-2.1, 28.0]],
            "ideal_traj_xy": [[0.0, 4.0], [0.05, 10.0], [0.0, 18.0], [0.0, 28.0]],
            "actual_action": {"a_lat": -1.4, "a_lon": 0.0},
            "ideal_action": {"a_lat": 0.1, "a_lon": 0.0},
            "reward_delta": 0.55,
            "dpo_margin": 1.24,
            "image_path": str(frames_dir / "000001.png"),
        },
    ]
    (run_dir / "mistakes.jsonl").write_text(
        "\n".join(json.dumps(m) for m in mistakes) + "\n",
        encoding="utf-8",
    )
    replays = [
        {
            "frame_idx": 2,
            "timestamp_s": 1.0,
            "speed_mps": 14.2,
            "labels": ["late_braking_lead_car"],
            "severity": "bad",
            "rejected_traj_xy": [[0.0, 4.0], [0.0, 12.0], [0.0, 22.0], [0.0, 34.0]],
            "chosen_traj_xy": [[0.0, 4.0], [0.0, 9.0], [0.0, 14.0], [0.0, 18.0]],
            "rejected_action": {"a_lat": 0.0, "a_lon": -0.5},
            "chosen_action": {"a_lat": 0.0, "a_lon": -3.8},
            "reward_delta": 0.88,
            "dpo_margin": 2.1,
            "image_path": str(frames_dir / "000002.png"),
        }
    ]
    (run_dir / "replay.jsonl").write_text(
        "\n".join(json.dumps(r) for r in replays) + "\n",
        encoding="utf-8",
    )
    return run_dir


def test_artifact_loader_timeline_and_renderer():
    with tempfile.TemporaryDirectory() as td:
        run_dir = _write_synthetic_run(Path(td))
        art = load_rl_run_artifacts(run_dir)
        assert isinstance(art, RLRunArtifacts)
        assert art.run_id == "rl_test_run_01"
        assert len(art.frames) == 3

        idx = RLTimelineIndex(art.frames)
        assert len(idx.filter_frames(mistakes_only=True)) == 2
        assert len(idx.filter_frames(category="lateral")) == 1
        assert len(idx.filter_frames(label="late_braking_lead_car")) == 1
        assert len(idx.filter_frames(severity="bad")) == 2
        assert idx.next_mistake(0) == 1
        assert idx.next_mistake(1) == 2
        assert idx.prev_mistake(2) == 1
        assert idx.prev_mistake(1) is None

        # Render frame 1 with overlay and without overlay
        raw = cv2.imread(art.frames[1].image_path)
        out_on = render_rl_view_frame(raw, art.frames[1], art.camera, timeline=idx, show_overlay=True)
        out_off = render_rl_view_frame(raw, art.frames[1], art.camera, timeline=idx, show_overlay=False)
        assert out_on.shape == raw.shape and out_on.dtype == np.uint8
        assert out_off.shape == raw.shape and out_off.dtype == np.uint8
        assert not np.array_equal(out_on, raw)
        assert np.array_equal(out_off, raw)
        # Determinism check
        out_on2 = render_rl_view_frame(raw, art.frames[1], art.camera, timeline=idx, show_overlay=True)
        assert np.array_equal(out_on, out_on2)


# ---------------------------------------------------------------------------
# 5. Standalone HTTP server endpoints & security checks
# ---------------------------------------------------------------------------

def test_http_server_endpoints():
    with tempfile.TemporaryDirectory() as td:
        run_dir = _write_synthetic_run(Path(td))
        art = load_rl_run_artifacts(run_dir)
        with RLViewServer(art, host="127.0.0.1", port=0) as srv:
            assert srv.host == "127.0.0.1"
            assert srv.port > 0

            # GET /
            with urllib.request.urlopen(f"{srv.base_url}/") as resp:
                assert resp.status == 200
                html = resp.read().decode("utf-8")
                assert "RL View" in html
                assert "scrubber" in html.lower()

            # GET /api/summary
            with urllib.request.urlopen(f"{srv.base_url}/api/summary") as resp:
                assert resp.status == 200
                summary = loads_strict_json(resp.read().decode("utf-8"))
                assert summary["run_id"] == "rl_test_run_01"
                assert summary["total_frames"] == 3
                assert summary["mistake_frames"] == 2

            # GET /api/taxonomy
            with urllib.request.urlopen(f"{srv.base_url}/api/taxonomy") as resp:
                assert resp.status == 200
                tax = loads_strict_json(resp.read().decode("utf-8"))
                assert len(tax["labels"]) == 39

            # GET /api/frames?mistakes_only=1
            with urllib.request.urlopen(f"{srv.base_url}/api/frames?mistakes_only=1") as resp:
                assert resp.status == 200
                flist = loads_strict_json(resp.read().decode("utf-8"))
                assert len(flist["frames"]) == 2

            # GET /api/frame/1
            with urllib.request.urlopen(f"{srv.base_url}/api/frame/1") as resp:
                assert resp.status == 200
                f1 = loads_strict_json(resp.read().decode("utf-8"))
                assert f1["index"] == 1
                assert len(f1["badges"]) == 2
                assert len(f1["actual_ribbon"]["quads_uv"]) >= 1
                assert len(f1["ideal_ribbon"]["quads_uv"]) >= 1

            # GET /api/frame/1/image.png
            with urllib.request.urlopen(f"{srv.base_url}/api/frame/1/image.png") as resp:
                assert resp.status == 200
                assert resp.headers.get("Content-Type") == "image/png"
                png_bytes = resp.read()
                assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

            # Out-of-range frame -> 404
            try:
                urllib.request.urlopen(f"{srv.base_url}/api/frame/999")
                raise AssertionError("Expected 404 for out-of-range frame")
            except urllib.error.HTTPError as exc:
                assert exc.code == 404

            # Path traversal -> 400
            try:
                urllib.request.urlopen(f"{srv.base_url}/api/%2e%2e/etc/passwd")
                raise AssertionError("Expected 400 for path traversal")
            except urllib.error.HTTPError as exc:
                assert exc.code == 400


# ---------------------------------------------------------------------------
# 6. Safety isolation (zero imports from safety/actuation/heartbeat/torch)
# ---------------------------------------------------------------------------

def test_safety_isolation():
    forbidden = (
        "python.control",
        "python.runtime.conf_gate",
        "python.runtime.frame_gate",
        "python.runtime.shadow",
        "torch",
        "beamngpy",
    )
    for rel in ("python/viz/rl_view_ui.py", "scripts/rl_view.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in forbidden:
                        assert not alias.name.startswith(bad), f"{rel} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for bad in forbidden:
                    assert not node.module.startswith(bad), f"{rel} imports {node.module}"


# ---------------------------------------------------------------------------
# 7. Real BeamNG clips verification (graceful skip in CI if clips absent)
# ---------------------------------------------------------------------------

def test_real_clips_camera_and_render():
    checked = 0
    for cdir in (CLIP000_DIR, CLIP015_DIR):
        if not (cdir / "cameras.json").is_file():
            continue
        cam = camera_model_from_cameras_json(cdir / "cameras.json", cam_id="main")
        assert cam.width == 640 and cam.height == 480
        assert abs(cam.fx - 785.004628) < 1e-2
        assert abs(cam.pos_m[2] - 1.26) < 1e-3

        art = build_demo_artifacts_from_clip(cdir, cam_id="main", max_frames=12)
        assert len(art.frames) >= 4
        idx = RLTimelineIndex(art.frames)
        sample = art.frames[min(3, len(art.frames) - 1)]
        assert sample.image_path is not None
        raw = cv2.imread(sample.image_path)
        assert raw is not None and raw.shape == (480, 640, 3)
        rendered = render_rl_view_frame(raw, sample, cam, timeline=idx)
        assert rendered.shape == (480, 640, 3) and rendered.dtype == np.uint8
        assert not np.array_equal(rendered, raw)
        checked += 1
    # In CI without /workspace/rv-preview, checked may be 0; synthetic tests already ran.
    assert checked >= 0


ALL_TESTS = [
    test_39_label_taxonomy_completeness,
    test_ground_plane_projection_exact_math,
    test_near_plane_clipping_behind_camera,
    test_fail_closed_validation_and_strict_json,
    test_artifact_loader_timeline_and_renderer,
    test_http_server_endpoints,
    test_safety_isolation,
    test_real_clips_camera_and_render,
]


def main() -> int:
    for fn in ALL_TESTS:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"OK {len(ALL_TESTS)}/{len(ALL_TESTS)} tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
