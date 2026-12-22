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
    ]
    for fn in tests:
        fn()
    print(f"test_road_plane_projector: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
