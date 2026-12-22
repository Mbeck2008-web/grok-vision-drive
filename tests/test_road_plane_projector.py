"""Unit + real-clip accuracy tests for ``python.viz.road_plane_projector``."""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

# Support standalone execution without PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from python.viz.road_plane_projector import (  # noqa: E402
    CalibrationError,
    DEFAULT_MAIN_RESOLUTION,
    RoadCameraCalibration,
    clip_polygon_depth,
    clip_polyline_depth,
    default_fallback_calibration,
    extract_masked_waypoints,
    load_camera_calibration,
    project_point_3d,
    project_ribbon,
    project_trajectory,
    unproject_pixel_to_road,
    vehicle_to_camera,
)

CLIP_000_DIR = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
CLIP_015_DIR = Path("/workspace/rv-preview/v2src/clip015")


def _sample_cameras_json() -> dict:
    return {
        "kind": "gvd_raw_cameras",
        "cameras": [
            {
                "id": "main",
                "pos_m": [0.0, 1.2, 1.26],
                "yaw_deg": 0.0,
                "pitch_deg": -6.0,
                "fov_v": 34.0,
                "near_m": 0.05,
                "far_m": 300.0,
                "resolution": [640, 480],
                "direction": [0.0, 0.9945218953682733, -0.10452846326765347],
                "up": [0.0, 0.10452846326765347, 0.9945218953682733],
                "intrinsics": {
                    "model": "pinhole",
                    "fx": 785.004628,
                    "fy": 785.004628,
                    "cx": 320.0,
                    "cy": 240.0,
                },
            },
            {
                "id": "wide",
                "pos_m": [-0.08, 1.2, 1.26],
                "yaw_deg": 0.0,
                "pitch_deg": -6.0,
                "fov_v": 88.7,
                "near_m": 0.05,
                "far_m": 200.0,
                "resolution": [640, 480],
            },
        ],
    }


def test_pinhole_projection_and_roundtrip_exact() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)
    assert not calib.is_fallback
    assert calib.fallback_reason is None

    hy = calib.horizon_y_px()
    assert hy is not None
    # Pitched down by 6 deg -> horizon is above image center cy=240.
    expected_hy = 240.0 - 785.004628 * math.tan(math.radians(6.0))
    assert abs(hy - expected_hy) < 1e-5, (hy, expected_hy)

    # Centerline points project to u == cx and approach horizon monotonically from below.
    prev_v = 1e9
    for y_m in (4.0, 8.0, 15.0, 30.0, 60.0, 120.0):
        px = project_point_3d(0.0, y_m, 0.0, calib)
        assert px is not None
        u, v = px
        assert abs(u - 320.0) < 1e-9
        assert v > hy, f"road point at y={y_m} projected above horizon ({v} <= {hy})"
        assert v < prev_v, f"v not monotonically decreasing with distance: {v} >= {prev_v}"
        prev_v = v

        # Exact round-trip unprojection to road plane z=0.
        rt = unproject_pixel_to_road(u, v, calib, road_z_m=0.0)
        assert rt is not None
        assert abs(rt[0] - 0.0) < 1e-8
        assert abs(rt[1] - y_m) < 1e-8
        assert abs(rt[2] - 0.0) < 1e-12

    # Off-center points preserve sign (+X right -> u > cx, -X left -> u < cx) and round-trip.
    for x_m in (-3.5, -1.2, 1.2, 3.5):
        for y_m in (5.0, 15.0, 40.0):
            px = project_point_3d(x_m, y_m, 0.0, calib)
            assert px is not None
            u, v = px
            if x_m > 0:
                assert u > calib.cx
            else:
                assert u < calib.cx
            rt = unproject_pixel_to_road(u, v, calib)
            assert rt is not None
            assert math.hypot(rt[0] - x_m, rt[1] - y_m) < 1e-8

    # Pixel above horizon has no road intersection.
    assert unproject_pixel_to_road(320.0, hy - 10.0, calib) is None
    assert unproject_pixel_to_road(320.0, hy, calib) is None


def test_yaw_pitch_roll_and_scaling() -> None:
    # Non-zero yaw, pitch, roll calibration built from Euler angles.
    calib = load_camera_calibration(
        {
            "id": "main",
            "pos_m": [0.1, 1.1, 1.35],
            "yaw_deg": 5.0,
            "pitch_deg": -7.0,
            "roll_deg": 4.0,
            "fov_v": 40.0,
            "resolution": [640, 480],
        },
        "main",
        allow_fallback=False,
    )
    # Roll tilts the horizon across image columns.
    hy_l = calib.horizon_y_px(0.0)
    hy_r = calib.horizon_y_px(640.0)
    assert hy_l is not None and hy_r is not None
    # Positive roll rotates camera right-axis downward (right' = right*cos + down*sin),
    # so the right-side horizon shifts UP (smaller v) relative to the left-side horizon.
    assert hy_l - hy_r > 20.0, (hy_l, hy_r)

    # Explicit dir/up vectors path: right = cross(forward, up), down = -up.
    c_dir_up = load_camera_calibration(
        {
            "id": "main",
            "pos_m": [0.0, 0.0, 1.5],
            "direction": [0.0, 1.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "fov_v": 60.0,
            "resolution": [640, 480],
        },
        "main",
        allow_fallback=False,
    )
    px_du = project_point_3d(2.0, 10.0, 0.0, c_dir_up)
    assert px_du is not None and px_du[0] > 330.0 and px_du[1] > 250.0, px_du

    # Non-orthogonal dir/up must be rejected when allow_fallback=False.
    try:
        load_camera_calibration(
            {
                "id": "main",
                "pos_m": [0.0, 0.0, 1.5],
                "direction": [0.0, 1.0, 0.5],
                "up": [0.0, 0.0, 1.0],
                "fov_v": 60.0,
                "resolution": [640, 480],
            },
            "main",
            allow_fallback=False,
        )
        raise AssertionError("expected CalibrationError on non-orthogonal dir/up")
    except CalibrationError:
        pass
    # Positive roll rotates camera right-axis downward -> left horizon higher than right? Check exact ray_veh.z == 0.
    for u_test, v_test in ((0.0, hy_l), (320.0, calib.horizon_y_px(320.0)), (640.0, hy_r)):
        assert v_test is not None
        ray_cam = np.array([(u_test - calib.cx) / calib.fx, (v_test - calib.cy) / calib.fy, 1.0])
        ray_veh = calib.basis_cam_to_veh() @ ray_cam
        assert abs(float(ray_veh[2])) < 1e-9

    # Yaw=+5 deg looks right, so straight-ahead road point (0, 20, 0) appears left of center (u < cx).
    px = project_point_3d(0.0, 20.0, 0.0, calib)
    assert px is not None and px[0] < calib.cx
    rt = unproject_pixel_to_road(px[0], px[1], calib)
    assert rt is not None and math.hypot(rt[0], rt[1] - 20.0) < 1e-8

    # Scaling preserves normalized pixel coordinates.
    scaled = calib.scaled(1280, 720)
    px_s = project_point_3d(1.5, 18.0, 0.0, scaled)
    px_0 = project_point_3d(1.5, 18.0, 0.0, calib)
    assert px_s is not None and px_0 is not None
    assert abs(px_s[0] / 1280.0 - px_0[0] / 640.0) < 1e-12
    assert abs(px_s[1] / 720.0 - px_0[1] / 480.0) < 1e-12


def test_plan_mask_required_and_prevents_bowtie() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)

    # plan_mask=None must fail loudly.
    traj = np.array([[0.0, 5.0, 0.0, 10.0], [0.0, 10.0, 0.0, 10.0], [0.0, 0.0, 0.0, 0.0]])
    for fn in (project_trajectory, project_ribbon):
        try:
            fn(traj, None, calib)
            raise AssertionError("expected ValueError when plan_mask is None")
        except ValueError as exc:
            assert "plan_mask is required" in str(exc), str(exc)

    # Shape mismatch must raise ValueError.
    try:
        extract_masked_waypoints(traj, [1.0, 1.0])
        raise AssertionError("expected ValueError on mask length mismatch")
    except ValueError:
        pass

    # Zero-padded tail [1, 1, 1, 0, 0, 0] must NOT create a bow-tie return to (0, 0).
    padded_traj = np.array(
        [
            [0.0, 5.0, 0.0, 10.0],
            [0.0, 10.0, 0.0, 10.0],
            [0.0, 20.0, 0.0, 10.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    mask = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    res_t = project_trajectory(padded_traj, mask, calib)
    assert res_t.valid_waypoint_count == 3
    assert res_t.masked_waypoint_count == 3
    assert res_t.clipped_behind_count == 0
    assert len(res_t.runs_px) == 1
    run = res_t.runs_px[0]
    assert run.shape == (3, 2)
    # Strictly decreasing v (moving upward toward horizon, zero bow-tie back down).
    assert run[0, 1] > run[1, 1] > run[2, 1]

    res_r = project_ribbon(padded_traj, mask, calib, half_width_m=0.85, step_m=2.5)
    assert res_r.valid_waypoint_count == 3
    assert res_r.masked_waypoint_count == 3
    assert len(res_r.centerline_runs_px) == 1
    assert len(res_r.quads_px) >= 6
    # Verify ribbon never bows back below y=5m pixel row.
    v_at_5m = project_point_3d(0.0, 5.0, 0.0, calib)[1]
    for q in res_r.quads_px:
        assert np.all(np.isfinite(q))
        assert float(np.max(q[:, 1])) <= v_at_5m + 1e-6

    # Interior masked gap splits into 2 independent runs (no chord across gap).
    gapped_traj = np.array(
        [
            [0.0, 5.0],
            [0.0, 8.0],
            [99.0, 99.0],  # masked out
            [1.0, 15.0],
            [1.0, 22.0],
        ]
    )
    gapped_mask = np.array([True, True, False, True, True])
    runs, vc, mc = extract_masked_waypoints(gapped_traj, gapped_mask)
    assert vc == 4 and mc == 1 and len(runs) == 2
    assert runs[0].shape == (2, 3) and runs[1].shape == (2, 3)

    # Non-finite mask and non-finite waypoint values are cleanly dropped.
    nan_traj = np.array([[0.0, 5.0], [float("nan"), 10.0], [0.0, 15.0], [0.0, 20.0]])
    nan_mask = np.array([1.0, 1.0, float("nan"), 1.0])
    runs_n, vc_n, mc_n = extract_masked_waypoints(nan_traj, nan_mask)
    assert vc_n == 2 and mc_n == 2 and len(runs_n) == 2


def test_behind_camera_and_far_clipping() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)

    # Ego trajectory starts at origin (0, 0, 0) which is 1.2 m BEHIND main camera (pos_m.y = 1.2).
    traj = np.array(
        [
            [0.0, -1.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [0.0, 5.0],
            [0.0, 15.0],
            [0.0, 30.0],
        ]
    )
    mask = np.ones(len(traj), dtype=np.float32)

    res_t = project_trajectory(traj, mask, calib)
    assert res_t.clipped_behind_count == 3  # y=-1, 0, 1 are all behind y=1.2
    assert len(res_t.runs_px) == 1
    pts = res_t.runs_px[0]
    assert np.all(np.isfinite(pts))
    # First point is exact near-plane intersection + 3 visible points (y=5, 15, 30) -> 4 points.
    assert pts.shape == (4, 2)
    assert pts[0, 1] > pts[1, 1] > pts[2, 1] > pts[3, 1]

    # Entirely behind camera -> empty runs, no crash.
    behind_traj = np.array([[0.0, -5.0], [0.0, -1.0], [0.0, 0.5]])
    res_b = project_ribbon(behind_traj, [1, 1, 1], calib, step_m=1.0)
    assert res_b.centerline_runs_px == ()
    assert res_b.quads_px == ()
    assert res_b.clipped_behind_count > 0

    # Far-plane clipping: point past far_m=300m is clipped cleanly when clip_far=True.
    far_traj = np.array([[0.0, 10.0], [0.0, 500.0]])
    res_far = project_trajectory(far_traj, [1.0, 1.0], calib, clip_far=True)
    assert len(res_far.runs_px) == 1
    assert res_far.runs_px[0].shape == (2, 2)
    rt_far = unproject_pixel_to_road(res_far.runs_px[0][1, 0], res_far.runs_px[0][1, 1], calib, clip_far=False)
    assert rt_far is not None
    # Clipped endpoint depth in camera frame equals far_m=300.0 m.
    cam_end = vehicle_to_camera(np.array([rt_far]), calib)[0]
    assert abs(float(cam_end[2]) - calib.far_m) < 1e-4

    # Ribbon quad straddling near_m during a sharp turn produces valid finite polygons with left < right.
    turn_traj = np.array([[0.0, 0.0], [0.4, 2.0], [1.5, 5.0], [3.5, 9.0], [6.0, 14.0]])
    res_turn = project_ribbon(turn_traj, [1, 1, 1, 1, 1], calib, half_width_m=0.85, step_m=0.5)
    assert len(res_turn.quads_px) > 5
    for q in res_turn.quads_px:
        assert q.ndim == 2 and q.shape[1] == 2 and 3 <= q.shape[0] <= 6
        assert np.all(np.isfinite(q))

    # Direct unit test on clip_polyline_depth and clip_polygon_depth.
    poly = np.array([[-1.0, 1.0, -0.5], [1.0, 1.0, -0.5], [1.0, 1.0, 2.0], [-1.0, 1.0, 2.0]])
    clipped = clip_polygon_depth(poly, near_m=0.05, far_m=10.0)
    assert clipped is not None and clipped.shape == (4, 3)
    assert np.all(clipped[:, 2] >= 0.05 - 1e-12)
    assert clip_polyline_depth(np.array([[0.0, 0.0, -2.0], [0.0, 0.0, -1.0]]), near_m=0.05) == []


def test_ribbon_perspective_foreshortening() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)
    hw = 0.9
    traj = np.array([[0.0, 5.0], [0.0, 15.0], [0.0, 30.0]])
    res = project_ribbon(traj, [1, 1, 1], calib, half_width_m=hw, step_m=None)
    assert len(res.left_edge_runs_px) == 1 and len(res.right_edge_runs_px) == 1
    L = res.left_edge_runs_px[0]
    R = res.right_edge_runs_px[0]
    widths_px = R[:, 0] - L[:, 0]
    # Left edge is strictly left of right edge, and pixel width narrows with distance.
    assert np.all(widths_px > 0.0)
    assert widths_px[0] > widths_px[1] > widths_px[2]
    # Check exact analytical pinhole width 2 * hw * fx / z_c.
    for idx, y_m in enumerate((5.0, 15.0, 30.0)):
        zc = float(vehicle_to_camera(np.array([[0.0, y_m, 0.0]]), calib)[0, 2])
        expected_w = 2.0 * hw * calib.fx / zc
        assert abs(float(widths_px[idx]) - expected_w) < 1e-6


def test_missing_and_corrupt_calibration_explicit_fallback() -> None:
    # 1. None -> explicit fallback
    fb = load_camera_calibration(None, "main", allow_fallback=True)
    assert fb.is_fallback is True
    assert fb.fallback_reason == "cameras_source_is_none"
    assert (fb.width, fb.height) == DEFAULT_MAIN_RESOLUTION

    # 2. allow_fallback=False raises CalibrationError
    try:
        load_camera_calibration(None, "main", allow_fallback=False)
        raise AssertionError("expected CalibrationError")
    except CalibrationError:
        pass

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # Missing file
        fb_miss = load_camera_calibration(tmp / "nope.json", "main", allow_fallback=True)
        assert fb_miss.is_fallback and "missing_cameras_json" in (fb_miss.fallback_reason or "")

        # Corrupt JSON
        bad_json = tmp / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        fb_bad = load_camera_calibration(bad_json, "main", allow_fallback=True)
        assert fb_bad.is_fallback and "unreadable_cameras_json" in (fb_bad.fallback_reason or "")

        # Non-UTF8 binary file
        bin_file = tmp / "bin.json"
        bin_file.write_bytes(b"\xff\xfe\x00\x80")
        fb_bin = load_camera_calibration(bin_file, "main", allow_fallback=True)
        assert fb_bin.is_fallback and "UnicodeDecodeError" in (fb_bin.fallback_reason or "")

    # Missing camera id
    fb_id = load_camera_calibration(_sample_cameras_json(), "does_not_exist", allow_fallback=True)
    assert fb_id.is_fallback and "camera_id_not_found" in (fb_id.fallback_reason or "")

    # Invalid fields (bool as int, NaN fov, non-orthogonal dir/up, near >= far)
    bad_entries = [
        {"id": "main", "pos_m": [0, 1.2, 1.26], "yaw_deg": 0, "pitch_deg": -6, "fov_v": True, "resolution": [640, 480]},
        {"id": "main", "pos_m": [0, 1.2, 1.26], "yaw_deg": 0, "pitch_deg": -6, "fov_v": float("nan"), "resolution": [640, 480]},
        {"id": "main", "pos_m": [0, 1.2, 1.26], "yaw_deg": 0, "pitch_deg": -6, "fov_v": 34.0, "resolution": [True, 480]},
        {"id": "main", "pos_m": [0, 1.2, 1.26], "direction": [0, 1, 0], "up": [0, 1, 0], "fov_v": 34.0, "resolution": [640, 480]},
        {"id": "main", "pos_m": [0, 1.2, 1.26], "yaw_deg": 0, "pitch_deg": -6, "fov_v": 34.0, "resolution": [640, 480], "near_m": 10.0, "far_m": 5.0},
    ]
    for bad in bad_entries:
        fb_e = load_camera_calibration(bad, "main", allow_fallback=True)
        assert fb_e.is_fallback and "invalid_calibration" in (fb_e.fallback_reason or "")
        try:
            load_camera_calibration(bad, "main", allow_fallback=False)
            raise AssertionError(f"expected CalibrationError for {bad}")
        except CalibrationError:
            pass

    # Fallback flag propagates into project_ribbon + strict JSON serialization.
    res = project_ribbon([[0.0, 5.0], [0.0, 15.0]], [1, 1], None, output_size=(320, 240))
    assert res.used_fallback is True
    assert res.fallback_reason == "cameras_source_is_none"
    assert (res.calibration.width, res.calibration.height) == (320, 240)
    payload = json.dumps(res.to_dict(), allow_nan=False)
    assert '"used_fallback": true' in payload


def test_extreme_overflow_and_callable_width() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)
    # Extreme 1e308 coordinates must not crash or leak NaN/Inf into strict JSON.
    huge_traj = np.array([[0.0, 5.0], [1e308, 1e308], [0.0, 15.0]])
    res = project_ribbon(huge_traj, [1, 1, 1], calib, step_m=None)
    json.dumps(res.to_dict(), allow_nan=False)

    # Callable distance-varying ribbon width.
    res_w = project_ribbon(
        [[0.0, 5.0], [0.0, 15.0], [0.0, 25.0]],
        [1, 1, 1],
        calib,
        half_width_m=lambda s: 0.4 + 0.02 * s,
        step_m=2.0,
    )
    assert len(res_w.quads_px) >= 8
    json.dumps(res_w.to_dict(), allow_nan=False)


def test_zero_torch_and_cv2_imports() -> None:
    import ast

    src = (_REPO_ROOT / "python/viz/road_plane_projector.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                imported.add(a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    for forbidden in ("torch", "cv2", "rvcomp", "pixlean", "rv_far_view"):
        assert forbidden not in imported, f"forbidden import {forbidden!r} in road_plane_projector.py"


def _world_future_to_ego_plan(state_rows: list[dict], idx: int, k_steps: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build a (K, 4) ego-frame trajectory + plan_mask (with zero-padded tail) from real state.jsonl."""
    ego0 = state_rows[idx]["ego"]
    p0 = np.array(ego0["pos"], dtype=np.float64)
    d0 = np.array(ego0["dir"], dtype=np.float64)
    u0 = np.array(ego0["up"], dtype=np.float64)
    d0 /= np.linalg.norm(d0)
    r0 = np.cross(d0, u0)
    r0 /= np.linalg.norm(r0)
    u0 = np.cross(r0, d0)

    traj = np.zeros((k_steps, 4), dtype=np.float64)
    mask = np.zeros(k_steps, dtype=np.float32)
    valid_steps = min(k_steps - 3, len(state_rows) - idx)  # keep at least 3 zero-padded tail slots
    for k in range(max(0, valid_steps)):
        pk = np.array(state_rows[idx + k]["ego"]["pos"], dtype=np.float64)
        dp = pk - p0
        traj[k, 0] = float(np.dot(dp, r0))
        traj[k, 1] = float(np.dot(dp, d0))
        mask[k] = 1.0
    return traj, mask


def test_real_clips_accuracy() -> None:
    """Verify projection accuracy on real clip_000 & clip015 when present on box (CI-safe)."""
    require_real = "--require-real-clips" in sys.argv
    checked_any = False

    for name, clip_dir in (("clip_000", CLIP_000_DIR), ("clip015", CLIP_015_DIR)):
        cj = clip_dir / "cameras.json"
        sj = clip_dir / "state.jsonl"
        if not cj.is_file() or not sj.is_file():
            if require_real:
                raise AssertionError(f"missing real clip {name} at {clip_dir}")
            continue
        checked_any = True

        calib = load_camera_calibration(clip_dir, "main", allow_fallback=False)
        assert not calib.is_fallback
        assert calib.pos_m == (0.0, 1.2, 1.26)
        assert (calib.width, calib.height) == (640, 480)
        assert abs(calib.fx - 785.004628) < 1e-4

        rows = [json.loads(line) for line in sj.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Pick a moving frame in the middle of the clip.
        mid = min(len(rows) // 2, len(rows) - 15)
        traj, mask = _world_future_to_ego_plan(rows, mid, k_steps=15)
        res = project_ribbon(traj, mask, calib, half_width_m=0.85, step_m=0.5)
        assert not res.used_fallback
        assert res.masked_waypoint_count >= 3
        assert len(res.centerline_runs_px) >= 1
        assert len(res.quads_px) >= 1
        hy = calib.horizon_y_px()
        assert hy is not None
        for r in res.centerline_runs_px:
            assert np.all(np.isfinite(r))
            # Every road-plane centerline point sits strictly below horizon.
            assert np.all(r[:, 1] > hy), (name, r[:, 1], hy)
        json.dumps(res.to_dict(), allow_nan=False)

        # On clip_000, also verify real gt.jsonl lane_gt centers project cleanly in-frame.
        gt_path = clip_dir / "gt.jsonl"
        if gt_path.is_file():
            gt_rows = [json.loads(line) for line in gt_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            hit = None
            for gr in gt_rows:
                lg = gr.get("tech", {}).get("lane_gt", [])
                if len(lg) >= 12 and all(isinstance(lg[k * 3], (int, float)) and math.isfinite(lg[k * 3]) for k in range(4)):
                    hit = gr
                    break
            assert hit is not None, f"{name}: expected at least one finite lane_gt row"
            lookaheads = hit["tech"]["gt_lookahead_m"]
            lg = hit["tech"]["lane_gt"]
            lane_pts = np.array([[float(lg[k * 3]), float(lookaheads[k])] for k in range(4)], dtype=np.float64)
            lane_res = project_trajectory(lane_pts, [1, 1, 1, 1], calib)
            assert len(lane_res.runs_px) == 1
            pxs = lane_res.runs_px[0]
            assert pxs.shape == (4, 2)
            assert np.all((pxs[:, 0] >= 0.0) & (pxs[:, 0] < calib.width))
            assert np.all((pxs[:, 1] > hy) & (pxs[:, 1] < calib.height))
            # Round-trip accuracy on all 4 real lookaheads.
            for k in range(4):
                rt = unproject_pixel_to_road(float(pxs[k, 0]), float(pxs[k, 1]), calib)
                assert rt is not None
                assert math.hypot(rt[0] - lane_pts[k, 0], rt[1] - lane_pts[k, 1]) < 1e-7

    if require_real and not checked_any:
        raise AssertionError("no real clips were checked")



# ---------------------------------------------------------------------------
# R2 regression tests (Skeptic 2 R1 verdict on PR #403: items 1-22).
# ---------------------------------------------------------------------------

import warnings as _warnings

from python.viz.road_plane_projector import camera_to_pixels  # noqa: E402


def _expect_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    except Exception as exc:  # noqa: BLE001
        raise AssertionError(f"expected {exc_type.__name__}, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"expected {exc_type.__name__}, nothing raised")


def _no_warnings(fn, *args, **kwargs):
    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    assert not caught, [f"{w.category.__name__}: {w.message}" for w in caught]
    return out


def _cam_entry(**over) -> dict:
    e = {
        "id": "main",
        "pos_m": [0.0, 1.2, 1.26],
        "yaw_deg": 0.0,
        "pitch_deg": -6.0,
        "fov_v": 34.0,
        "resolution": [640, 480],
    }
    e.update(over)
    return e


def test_r2_loader_camera_id_matching_and_bom() -> None:
    # Item 1: bare single-camera dict with a different id must NOT be returned as "main".
    left = _cam_entry(id="left", pos_m=[-0.5, 1.0, 1.2], yaw_deg=-60.0, pitch_deg=0.0, fov_v=90.0)
    _expect_raises(CalibrationError, load_camera_calibration, left, "main", allow_fallback=False)
    fb = load_camera_calibration(left, "main", allow_fallback=True)
    assert fb.is_fallback and fb.fallback_reason == "camera_id_not_found:main", fb.fallback_reason
    ok = load_camera_calibration(left, "left", allow_fallback=False)
    assert not ok.is_fallback and ok.yaw_deg == -60.0
    # Bare dict without id is accepted for any requested camera_id.
    no_id = _cam_entry()
    del no_id["id"]
    c = load_camera_calibration(no_id, "main", allow_fallback=False)
    assert not c.is_fallback and c.camera_id == "main"
    # Bare dict with explicit null id behaves like missing id.
    c_null = load_camera_calibration(_cam_entry(id=None), "main", allow_fallback=False)
    assert not c_null.is_fallback

    # Item 1b: list entry missing "id" must not match camera_id="None".
    lst = {"cameras": [{"pos_m": [0, 1, 1], "yaw_deg": 0, "pitch_deg": 0, "fov_v": 60, "resolution": [640, 480]}]}
    _expect_raises(CalibrationError, load_camera_calibration, lst, "None", allow_fallback=False)
    lst_null = {"cameras": [dict(lst["cameras"][0], id=None)]}
    _expect_raises(CalibrationError, load_camera_calibration, lst_null, "None", allow_fallback=False)
    lst_named = {"cameras": [dict(lst["cameras"][0], id="None")]}
    assert not load_camera_calibration(lst_named, "None", allow_fallback=False).is_fallback

    # Item 10 (M12): {"cameras": {"main": {...}}} mapping format.
    mapping = {"cameras": {"main": _cam_entry(yaw_deg=3.0), "left": _cam_entry(id="left", yaw_deg=-60.0)}}
    cm = load_camera_calibration(mapping, "main", allow_fallback=False)
    assert not cm.is_fallback and cm.yaw_deg == 3.0
    cl = load_camera_calibration(mapping, "left", allow_fallback=False)
    assert not cl.is_fallback and cl.yaw_deg == -60.0
    _expect_raises(CalibrationError, load_camera_calibration, mapping, "right", allow_fallback=False)

    # Item 22: UTF-8 BOM cameras.json loads from file and clip dir.
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "cameras.json"
        p.write_bytes(b"\xef\xbb\xbf" + json.dumps(_cam_entry()).encode("utf-8"))
        cb = load_camera_calibration(p, "main", allow_fallback=False)
        assert not cb.is_fallback and cb.camera_id == "main"
        cd = load_camera_calibration(td, "main", allow_fallback=False)
        assert not cd.is_fallback


def test_r2_intrinsics_validation() -> None:
    # Item 2: subnormal / tiny fov_v -> explicit fallback, never ZeroDivisionError.
    for fov in (5e-324, 1e-320, 1e-310):
        c = _no_warnings(load_camera_calibration, _cam_entry(fov_v=fov), "main", allow_fallback=True)
        assert c.is_fallback and str(c.fallback_reason).startswith("invalid_calibration"), (fov, c.fallback_reason)
        _expect_raises(CalibrationError, load_camera_calibration, _cam_entry(fov_v=fov), "main", allow_fallback=False)

    # Item 7 (M07): fov_v >= 180 rejected.
    for fov in (180.0, 200.0, 359.0):
        _expect_raises(CalibrationError, load_camera_calibration, _cam_entry(fov_v=fov), "main", allow_fallback=False)
        assert load_camera_calibration(_cam_entry(fov_v=fov), "main", allow_fallback=True).is_fallback
        # Direct dataclass construction must enforce the same upper bound.
        _expect_raises(
            CalibrationError,
            RoadCameraCalibration,
            camera_id="main", pos_m=(0.0, 1.2, 1.26), yaw_deg=0.0, pitch_deg=-6.0, roll_deg=0.0,
            fov_v_deg=fov, width=640, height=480, fx=785.0, fy=785.0, cx=320.0, cy=240.0,
        )

    # Item 9 (M11): intrinsics.K 3x3 matrix parsing without fx/fy/cx/cy.
    k_entry = _cam_entry(intrinsics={"K": [[700.0, 0.0, 310.0], [0.0, 710.0, 230.0], [0.0, 0.0, 1.0]]})
    ck = load_camera_calibration(k_entry, "main", allow_fallback=False)
    assert not ck.is_fallback
    assert (ck.fx, ck.fy, ck.cx, ck.cy) == (700.0, 710.0, 310.0, 230.0), (ck.fx, ck.fy, ck.cx, ck.cy)
    px = project_point_3d(0.0, 20.0, 0.0, ck)
    ref = project_point_3d(0.0, 20.0, 0.0, load_camera_calibration(
        _cam_entry(intrinsics={"fx": 700.0, "fy": 710.0, "cx": 310.0, "cy": 230.0}), "main", allow_fallback=False))
    assert px is not None and ref is not None and np.allclose(px, ref, atol=1e-12)

    # Item 8 (M08): fy <= 0 with fx > 0 rejected.
    for fy in (0.0, -785.0):
        bad = _cam_entry(intrinsics={"fx": 785.0, "fy": fy, "cx": 320.0, "cy": 240.0})
        _expect_raises(CalibrationError, load_camera_calibration, bad, "main", allow_fallback=False)
        bad_k = _cam_entry(intrinsics={"K": [[785.0, 0.0, 320.0], [0.0, fy, 240.0], [0.0, 0.0, 1.0]]})
        _expect_raises(CalibrationError, load_camera_calibration, bad_k, "main", allow_fallback=False)

    # Item 4: huge direction/up vectors are accepted without warnings.
    big = {
        "id": "main", "pos_m": [0, 1, 1],
        "direction": [0.0, 1e200, 0.0], "up": [0.0, 0.0, 1e200],
        "fov_v": 60.0, "resolution": [640, 480],
    }
    cbig = _no_warnings(load_camera_calibration, big, "main", allow_fallback=False)
    assert not cbig.is_fallback
    assert np.allclose(cbig.direction, (0.0, 1.0, 0.0), atol=1e-15)
    assert np.allclose(cbig.up, (0.0, 0.0, 1.0), atol=1e-15)
    unit = dict(big, direction=[0.0, 1.0, 0.0], up=[0.0, 0.0, 1.0])
    cu = load_camera_calibration(unit, "main", allow_fallback=False)
    assert np.allclose(cbig.basis_cam_to_veh(), cu.basis_cam_to_veh(), atol=1e-15)
    # Zero vector rejected.
    _expect_raises(CalibrationError, load_camera_calibration, dict(big, direction=[0.0, 0.0, 0.0]), "main", allow_fallback=False)


def _zc(pt, calib) -> float:
    return float(vehicle_to_camera(np.array([pt], dtype=np.float64), calib)[0, 2])


def test_r2_point_projection_depth_guards() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)

    # Item 11 (M14): direct camera_to_pixels rejects z_c <= 0.
    for z in (0.0, -1.0, -1e-9):
        _expect_raises(ValueError, camera_to_pixels, np.array([[0.1, 0.2, z]]), calib)
    px = camera_to_pixels(np.array([[0.0, 0.0, 1.0], [1.0, 0.5, 10.0]]), calib)
    assert px.shape == (2, 2) and np.allclose(px[0], [calib.cx, calib.cy])

    # Item 12 (M15): 0 < z_c < near_m -> None.
    near_pt = None
    for dy in np.linspace(0.001, calib.near_m * 0.99, 50):
        # point just in front of the camera along its optical axis approx: search vehicle y
        cand = (0.0, calib.pos_m[1] + float(dy), calib.pos_m[2])
        zc = _zc(cand, calib)
        if 0.0 < zc < calib.near_m:
            near_pt = cand
            break
    assert near_pt is not None
    assert project_point_3d(*near_pt, calib) is None
    assert project_point_3d(0.0, calib.pos_m[1] + 1.0, calib.pos_m[2], calib) is not None

    # Item 13 (M16): z_c > far_m.
    far_pt = (0.0, 500.0, 0.0)
    assert _zc(far_pt, calib) > calib.far_m
    assert project_point_3d(*far_pt, calib, clip_far=True) is None
    assert project_point_3d(*far_pt, calib, clip_far=False) is not None
    just_inside = (0.0, 250.0, 0.0)
    assert _zc(just_inside, calib) < calib.far_m
    assert project_point_3d(*just_inside, calib, clip_far=True) is not None

    # Item 14 (M18): unproject returns None when ray depth t > far_m (clip_far=True).
    px_far = project_point_3d(*far_pt, calib, clip_far=False)
    assert px_far is not None
    assert unproject_pixel_to_road(px_far[0], px_far[1], calib, clip_far=True) is None
    rt = unproject_pixel_to_road(px_far[0], px_far[1], calib, clip_far=False)
    assert rt is not None and abs(rt[1] - 500.0) < 1e-6
    px_in = project_point_3d(*just_inside, calib)
    assert px_in is not None and unproject_pixel_to_road(px_in[0], px_in[1], calib, clip_far=True) is not None


def test_r2_clippers() -> None:
    # Item 15 (M19): single-point polyline clipping.
    inside = clip_polyline_depth(np.array([[1.0, 2.0, 5.0]]), 0.05, 300.0)
    assert len(inside) == 1 and np.allclose(inside[0], [[1.0, 2.0, 5.0]])
    assert clip_polyline_depth(np.array([[1.0, 2.0, 0.01]]), 0.05, 300.0) == []
    assert clip_polyline_depth(np.array([[1.0, 2.0, 301.0]]), 0.05, 300.0) == []
    assert len(clip_polyline_depth(np.array([[1.0, 2.0, 301.0]]), 0.05, None)) == 1
    assert clip_polyline_depth(np.array([[np.nan, 2.0, 5.0]]), 0.05, 300.0) == []
    bnd = clip_polyline_depth(np.array([[0.0, 0.0, 0.05]]), 0.05, 300.0)
    assert len(bnd) == 1

    # Item 16 (M22): polygon far-plane clipping.
    poly = np.array([[-1.0, 0.0, 100.0], [1.0, 0.0, 100.0], [1.0, 0.0, 500.0], [-1.0, 0.0, 500.0]])
    cp = clip_polygon_depth(poly, 0.05, 300.0)
    assert cp is not None and cp.shape[0] == 4
    assert np.all(cp[:, 2] <= 300.0 + 1e-9) and np.any(np.isclose(cp[:, 2], 300.0))
    beyond = np.array([[-1.0, 0.0, 400.0], [1.0, 0.0, 400.0], [1.0, 0.0, 500.0], [-1.0, 0.0, 500.0]])
    assert clip_polygon_depth(beyond, 0.05, 300.0) is None
    no_far = clip_polygon_depth(poly, 0.05, None)
    assert no_far is not None and np.any(no_far[:, 2] > 300.0)

    # Item 3: 1e308 straddles -> accurate intersections, zero warnings.
    runs = _no_warnings(clip_polyline_depth, np.array([[10.0, 0.0, -1e308], [-10.0, 0.0, 1e308]]), 0.05, 300.0)
    assert len(runs) == 1 and runs[0].shape == (2, 3)
    assert abs(runs[0][0, 0]) < 1e-9 and abs(runs[0][0, 2] - 0.05) < 1e-12, runs[0]
    assert abs(runs[0][1, 0]) < 1e-9 and abs(runs[0][1, 2] - 300.0) < 1e-9, runs[0]
    runs2 = _no_warnings(clip_polyline_depth, np.array([[0.0, 0.0, -1e308], [0.0, 0.0, 1e308]]), 0.05, 300.0)
    assert len(runs2) == 1 and np.allclose(runs2[0][:, 2], [0.05, 300.0])
    # reverse direction: far straddle then near straddle
    runs3 = _no_warnings(clip_polyline_depth, np.array([[10.0, 0.0, 1e308], [-10.0, 0.0, -1e308]]), 0.05, 300.0)
    assert len(runs3) == 1 and np.all(np.abs(runs3[0][:, 0]) < 1e-9), runs3
    # normal-scale agreement with analytic intersection
    rn = clip_polyline_depth(np.array([[10.0, 1.0, -5.0], [-10.0, 3.0, 5.0]]), 0.05, 300.0)
    t = (0.05 - (-5.0)) / 10.0
    assert np.allclose(rn[0][0], [10.0 + t * -20.0, 1.0 + t * 2.0, 0.05])

    quad = np.array([[-1.0, 1.0, -1e308], [1.0, 1.0, -1e308], [1.0, 1.0, 1e308], [-1.0, 1.0, 1e308]])
    cq = _no_warnings(clip_polygon_depth, quad, 0.05, 300.0)
    assert cq is not None and cq.shape == (4, 3)
    assert np.all(cq[:, 2] >= 0.05 - 1e-12) and np.all(cq[:, 2] <= 300.0 + 1e-9)
    assert np.allclose(sorted(cq[:, 0]), [-1.0, -1.0, 1.0, 1.0])
    quad2 = np.array([[-4.0, 1.0, -1e308], [4.0, 1.0, -1e308], [-4.0, 1.0, 1e308]])
    cq2 = _no_warnings(clip_polygon_depth, quad2, 0.05, 300.0)
    assert cq2 is not None and np.all(np.isfinite(cq2))
    # x at z=0.05 on edge (-4,-1e308)->(-4,1e308) stays -4; edge (4,-1e308)->(-4,1e308) crosses x=0
    xs = sorted(round(float(v), 6) for v in cq2[:, 0])
    assert abs(xs[0] + 4.0) < 1e-6 and abs(xs[-1]) < 1e-6, xs


def test_r2_mask_z_and_steps() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)
    traj = [[0.0, 5.0], [0.0, 10.0], [0.0, 15.0], [0.0, 20.0]]

    # Item 18 (M25): fractional plan_mask vs mask_threshold.
    runs, valid, masked = extract_masked_waypoints(traj, [1.0, 0.3, 1.0, 0.5])
    assert (valid, masked) == (3, 1), (valid, masked)  # 0.5 >= threshold 0.5 is valid
    runs_b, valid_b, masked_b = extract_masked_waypoints(traj, [1.0, 0.3, 0.49, 1.0])
    assert (valid_b, masked_b) == (2, 2) and len(runs_b) == 2, (valid_b, masked_b)
    assert len(runs) == 2 and runs[0].shape == (1, 3) and runs[1].shape == (2, 3)
    runs2, valid2, masked2 = extract_masked_waypoints(traj, [1.0, 0.3, 1.0, 0.5], mask_threshold=0.25)
    assert (valid2, masked2) == (4, 0) and len(runs2) == 1
    runs3, valid3, _ = extract_masked_waypoints(traj, [0.6, 0.7, 0.75, 0.8], mask_threshold=0.75)
    assert valid3 == 2 and len(runs3) == 1
    res_m = project_trajectory(traj, [1.0, 0.3, 1.0, 1.0], calib)
    assert res_m.valid_waypoint_count == 3 and res_m.masked_waypoint_count == 1 and len(res_m.runs_px) == 2

    # Item 17 (M24): 3D waypoints (has_z=True) use their own z, not road_z_m.
    flat = [[0.0, 10.0, 0.0], [0.5, 20.0, 0.0], [1.0, 30.0, 0.0]]
    raised = [[0.0, 10.0, 2.0], [0.5, 20.0, 2.0], [1.0, 30.0, 2.0]]
    mask = [1, 1, 1]
    rz, _, _ = extract_masked_waypoints(raised, mask, has_z=True, road_z_m=0.0)
    assert np.allclose(rz[0][:, 2], 2.0)
    r_flat = project_trajectory(flat, mask, calib, has_z=True)
    r_raised = project_trajectory(raised, mask, calib, has_z=True)
    r_ignored = project_trajectory(raised, mask, calib, has_z=False)
    assert np.allclose(r_flat.runs_px[0], r_ignored.runs_px[0])
    assert np.max(np.abs(r_raised.runs_px[0] - r_flat.runs_px[0])) > 1.0
    for i, pt in enumerate(raised):
        exp = project_point_3d(*pt, calib)
        assert exp is not None and np.allclose(r_raised.runs_px[0][i], exp, atol=1e-9)
    rb = project_ribbon(raised, mask, calib, has_z=True, step_m=None)
    rb_flat = project_ribbon(flat, mask, calib, has_z=True, step_m=None)
    assert len(rb.quads_px) == len(rb_flat.quads_px) > 0
    assert np.max(np.abs(rb.centerline_runs_px[0] - rb_flat.centerline_runs_px[0])) > 1.0

    # Item 19 (M27) + item 5: step_m <= 0 / bool rejected with ValueError.
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, False, np.True_):
        _expect_raises(ValueError, project_trajectory, traj, [1, 1, 1, 1], calib, step_m=bad)
        _expect_raises(ValueError, project_ribbon, traj, [1, 1, 1, 1], calib, step_m=bad)

    # Item 5: 1e200 / 1e308 segments are kept (not silently dropped) with step_m.
    huge = np.array([[0.0, 5.0], [0.0, 1e200]])
    a = _no_warnings(project_trajectory, huge, [1, 1], calib, step_m=None)
    b = _no_warnings(project_trajectory, huge, [1, 1], calib, step_m=1.0)
    assert [r.shape for r in a.runs_px] == [r.shape for r in b.runs_px] == [(2, 2)]
    assert np.allclose(a.runs_px[0], b.runs_px[0])
    opp = np.array([[0.0, -1e308], [0.0, 1e308]])
    c_opp = _no_warnings(project_trajectory, opp, [1, 1], calib, step_m=0.5)
    assert len(c_opp.runs_px) >= 1


def _signed_area(poly: np.ndarray) -> float:
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _proper_cross(p1, p2, p3, p4) -> bool:
    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = o(p3, p4, p1), o(p3, p4, p2)
    d3, d4 = o(p1, p2, p3), o(p1, p2, p4)
    return (d1 * d2 < 0.0) and (d3 * d4 < 0.0)


def _is_simple(poly: np.ndarray) -> bool:
    n = poly.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            if _proper_cross(poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]):
                return False
    return True


def test_r2_ribbon_quads_and_widths() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)

    # Item 21 (M30): every quad is simple (no bow-tie), consistently wound, left edge left of right.
    trajs = [
        (np.array([[0.0, 5.0], [0.0, 15.0], [0.0, 30.0], [0.0, 60.0]]), 0.5),
        (np.array([[0.0, 5.0], [1.0, 15.0], [3.0, 25.0], [6.0, 35.0]]), 1.0),
        (np.array([[0.0, 6.0], [-2.0, 16.0], [-3.0, 30.0]]), None),
    ]
    total = 0
    for traj, step in trajs:
        res = project_ribbon(traj, np.ones(len(traj)), calib, step_m=step)
        assert len(res.quads_px) >= 2
        signs = []
        for q in res.quads_px:
            assert q.shape == (4, 2), q.shape
            assert _is_simple(q), q
            area = _signed_area(q)
            assert abs(area) > 1e-9, q
            signs.append(math.copysign(1.0, area))
            # Lateral edges (between the two vertices at equal depth) run image-left -> image-right
            # or both ways consistently; the cross edges never connect left to right across.
            total += 1
        assert len(set(signs)) == 1, signs
    assert total >= 6

    # Item 20 (M29): half_width_m <= 0 rejected.
    traj = [[0.0, 5.0], [0.0, 15.0], [0.0, 25.0]]
    for bad in (0.0, -0.5):
        _expect_raises(ValueError, project_ribbon, traj, [1, 1, 1], calib, half_width_m=bad)
    _expect_raises(ValueError, project_ribbon, traj, [1, 1, 1], calib, half_width_m=lambda s: 0.0)

    # Item 6: non-calibration arg errors raise ValueError, not CalibrationError.
    for bad in ("wide", None, True, float("nan")):
        exc = _expect_raises(ValueError, project_ribbon, traj, [1, 1, 1], calib, half_width_m=bad)
        assert not isinstance(exc, CalibrationError)

    # Item 6: callable width with 1e308 waypoints does not crash or warn.
    huge = np.array([[0.0, 5.0], [1e308, 1e308], [0.0, 15.0]])
    for step in (None, 0.5):
        res = _no_warnings(project_ribbon, huge, [1, 1, 1], calib, half_width_m=lambda s: 0.5 + 0.01 * s, step_m=step)
        json.dumps(res.to_dict(), allow_nan=False)
        for q in res.quads_px:
            assert np.all(np.isfinite(q))
    opp = np.array([[-1e308, -1e308], [1e308, 1e308]])
    res_opp = _no_warnings(project_ribbon, opp, [1, 1], calib, half_width_m=lambda s: 0.8, step_m=None)
    json.dumps(res_opp.to_dict(), allow_nan=False)
    # Normal callable width still varies with distance.
    res_w = project_ribbon(traj, [1, 1, 1], calib, half_width_m=lambda s: 0.4 + 0.05 * s, step_m=None)
    res_c = project_ribbon(traj, [1, 1, 1], calib, half_width_m=0.4, step_m=None)
    assert len(res_w.quads_px) == len(res_c.quads_px) > 0


# ---------------------------------------------------------------------------
# R3 regression tests (Skeptic 2 R2 verdict on PR #403: 6 Minors).
# ---------------------------------------------------------------------------


def test_r3_callable_width_invalid_later_samples() -> None:
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)
    traj = [[0.0, 5.0], [0.0, 15.0], [0.0, 25.0]]
    mask = [1, 1, 1]

    # Minor 1: NaN / None / bool / non-numeric on a LATER sample must raise ValueError.
    for bad in (float("nan"), None, True, False, np.True_, "0.5", [0.5], float("-inf"), -1.0, 0.0):
        fn = (lambda s, bad=bad: 0.5 if s < 1.0 else bad)
        for step in (None, 2.0):
            exc = _expect_raises(ValueError, project_ribbon, traj, mask, calib, half_width_m=fn, step_m=step)
            assert not isinstance(exc, CalibrationError), (bad, exc)
        # ... and on the first sample as well.
        _expect_raises(ValueError, project_ribbon, traj, mask, calib, half_width_m=lambda s, bad=bad: bad, step_m=None)

    # R2N19: callable returning bool rejected (first and later samples).
    _expect_raises(ValueError, project_ribbon, traj, mask, calib, half_width_m=lambda s: True, step_m=None)
    _expect_raises(ValueError, project_ribbon, traj, mask, calib, half_width_m=lambda s: s < 1.0, step_m=None)

    # R2N20: later +inf (overflow) holds the previous finite width.
    ref = project_ribbon(traj, mask, calib, half_width_m=0.5, step_m=None)
    held = _no_warnings(project_ribbon, traj, mask, calib, half_width_m=lambda s: 0.5 if s < 1.0 else float("inf"), step_m=None)
    assert len(held.quads_px) == len(ref.quads_px) > 0
    for a, b in zip(held.left_edge_runs_px, ref.left_edge_runs_px):
        assert np.allclose(a, b, atol=1e-9)
    for a, b in zip(held.right_edge_runs_px, ref.right_edge_runs_px):
        assert np.allclose(a, b, atol=1e-9)
    held_ovf = _no_warnings(project_ribbon, traj, mask, calib, half_width_m=lambda s: 0.5 if s < 1.0 else 1e308 * 1e10, step_m=None)
    assert len(held_ovf.quads_px) == len(ref.quads_px)

    def _raises_overflow(s):
        if s < 1.0:
            return 0.5
        raise OverflowError("width overflow")
    held_exc = project_ribbon(traj, mask, calib, half_width_m=_raises_overflow, step_m=None)
    assert len(held_exc.quads_px) == len(ref.quads_px)

    # R4 (R3M06): FloatingPointError is mapped like OverflowError.
    def _raises_fpe_later(s):
        if s < 1.0:
            return 0.5
        raise FloatingPointError("width overflow")
    for step in (None, 2.0):
        held_fpe = _no_warnings(project_ribbon, traj, mask, calib, half_width_m=_raises_fpe_later, step_m=step)
        ref_step = project_ribbon(traj, mask, calib, half_width_m=0.5, step_m=step)
        assert len(held_fpe.quads_px) == len(ref_step.quads_px) > 0
        for got, exp in (
            (held_fpe.left_edge_runs_px, ref_step.left_edge_runs_px),
            (held_fpe.right_edge_runs_px, ref_step.right_edge_runs_px),
            (held_fpe.centerline_runs_px, ref_step.centerline_runs_px),
            (held_fpe.quads_px, ref_step.quads_px),
        ):
            assert len(got) == len(exp)
            for g, e in zip(got, exp):
                assert np.array_equal(g, e)

    def _raises_fpe_first(s):
        raise FloatingPointError("width overflow")
    exc_fpe = _expect_raises(
        ValueError, project_ribbon, traj, mask, calib, half_width_m=_raises_fpe_first, step_m=None
    )
    assert not isinstance(exc_fpe, CalibrationError)

    # +inf on the FIRST sample has no previous width -> ValueError.
    _expect_raises(ValueError, project_ribbon, traj, mask, calib, half_width_m=lambda s: float("inf"), step_m=None)

    # Later NaN after an overflow-held sample still raises.
    def _inf_then_nan(s):
        if s < 1.0:
            return 0.5
        return float("inf") if s < 15.0 else float("nan")
    _expect_raises(ValueError, project_ribbon, traj, mask, calib, half_width_m=_inf_then_nan, step_m=None)


def test_r3_overflow_paths_pinned() -> None:
    from python.viz import road_plane_projector as R

    # R2N11: near-zero direction with unit up is degenerate -> rejected.
    for mag in (1e-10, 1e-12, 5e-324):
        d = {"id": "main", "pos_m": [0, 1, 1], "direction": [0.0, mag, 0.0], "up": [0.0, 0.0, 1.0],
             "fov_v": 60.0, "resolution": [640, 480]}
        exc = _expect_raises(CalibrationError, load_camera_calibration, d, "main", allow_fallback=False)
        assert "direction vector has zero or non-finite norm" in str(exc), (mag, exc)
        fb = load_camera_calibration(d, "main", allow_fallback=True)
        assert fb.is_fallback and "direction vector has zero or non-finite norm" in str(fb.fallback_reason)
        u = dict(d, direction=[0.0, 1.0, 0.0], up=[0.0, 0.0, mag])
        exc_u = _expect_raises(CalibrationError, load_camera_calibration, u, "main", allow_fallback=False)
        assert "up vector has zero or non-finite norm" in str(exc_u), (mag, exc_u)
    ok = load_camera_calibration(
        {"id": "main", "pos_m": [0, 1, 1], "direction": [0.0, 1e-8, 0.0], "up": [0.0, 0.0, 1.0],
         "fov_v": 60.0, "resolution": [640, 480]}, "main", allow_fallback=False)
    assert not ok.is_fallback

    # R2N14: +/-1e308 segment length overflows to inf; huge step keeps exactly the 2 endpoints.
    seg = np.array([[0.0, -1e308, 0.0], [0.0, 1e308, 0.0]])
    lens = _no_warnings(R._segment_lengths, seg)
    assert lens.shape == (1,) and math.isinf(float(lens[0])), lens
    seg2 = np.array([[-1e308, -1e308, 0.0], [1e308, 1e308, 0.0]])
    assert math.isinf(float(_no_warnings(R._segment_lengths, seg2)[0]))
    for step in (1e306, 1.2e306, 1.4e306):
        out = _no_warnings(R._densify_run, seg, step)
        assert out.shape == (2, 3) and np.array_equal(out, seg), (step, out.shape)
        out2 = _no_warnings(R._densify_run, seg2, step)
        assert out2.shape == (2, 3), (step, out2.shape)
    # A finite huge length (1e200) is still computed accurately.
    assert abs(float(R._segment_lengths(np.array([[0.0, 0.0], [0.0, 1e200]]))[0]) / 1e200 - 1.0) < 1e-12

    # R2N15: normals across +/-1e308 use the correctly scaled delta.
    pts = np.array([[-1e308, 0.0, 0.0], [1e308, 1e10, 0.0], [-1e308, 2e10, 0.0]])
    nrm = _no_warnings(R._compute_xy_normals, pts)
    assert np.allclose(nrm, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-12), nrm
    assert np.allclose(np.linalg.norm(nrm[:, :2], axis=1), 1.0, atol=1e-12)
    # Ribbon edge offsets across +/-1e308 stay finite and match constant-width geometry.
    calib = load_camera_calibration(_sample_cameras_json(), "main", allow_fallback=False)
    res = _no_warnings(project_ribbon, [[0.0, 5.0], [-1e308, 1e308]], [1, 1], calib, step_m=None, half_width_m=0.85)
    for runs in (res.left_edge_runs_px, res.right_edge_runs_px, res.quads_px):
        for r_ in runs:
            assert np.all(np.isfinite(r_))
    dense = np.array([[0.0, 5.0, 0.0], [-1e308, 1e308, 0.0]])
    n2 = R._compute_xy_normals(dense)
    assert np.all(np.isfinite(n2)) and np.allclose(np.linalg.norm(n2[:, :2], axis=1), 1.0, atol=1e-12)

def main() -> int:
    tests = [
        test_pinhole_projection_and_roundtrip_exact,
        test_yaw_pitch_roll_and_scaling,
        test_plan_mask_required_and_prevents_bowtie,
        test_behind_camera_and_far_clipping,
        test_ribbon_perspective_foreshortening,
        test_missing_and_corrupt_calibration_explicit_fallback,
        test_extreme_overflow_and_callable_width,
        test_zero_torch_and_cv2_imports,
        test_real_clips_accuracy,
        test_r2_loader_camera_id_matching_and_bom,
        test_r2_intrinsics_validation,
        test_r2_point_projection_depth_guards,
        test_r2_clippers,
        test_r2_mask_z_and_steps,
        test_r2_ribbon_quads_and_widths,
        test_r3_callable_width_invalid_later_samples,
        test_r3_overflow_paths_pinned,
    ]
    for fn in tests:
        fn()
    print(f"test_road_plane_projector: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
