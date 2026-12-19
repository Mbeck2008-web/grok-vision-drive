"""Fail-first regression & Hypothesis property tests for occupancy + label bug-hunt.

Covers verified bugs from the BeamNG clip015 + SPECTRA 2024-10-24-08-15-20 audit:
1. OccGrid.keys_of IEEE-754 upper-boundary overflow (OOB key / silent voxel alias).
2. PinholeCam optional principal point (cx, cy) + scaled() preservation (SPECTRA offset).
3. occ_labels.build_occ_labels uint16 far-plane clamp (narrow far_m=800 vs 65535 cm).
4. occ_labels.vehicles_in_ego BeamNG length_m/width_m/height_m support + inf/bool/NaN rejection.
5. occ_labels.build_occ_labels sized-box ego_clear filtering + sem shape validation + drivable paint classes.
6. occ_shards.recording_to_shards top-level row["traffic"] support.
7. occ_map_labels.visible_keys resolution scaling + finite ray clamping + build_map_labels <2-pt road guard.
8. depth_check.fit_ground_plane collinear mask + non-finite depth safety.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
from hypothesis import given, settings, strategies as st

from python.data.depth_check import fit_ground_plane
from python.data.occ_shards import OccShardDataset, recording_to_shards
from python.perception.occ_geometry import (
    DEFAULT_GRID,
    OccGrid,
    PinholeCam,
    backproject,
    cam_from_sidecar,
    project,
)
from python.train.occ_labels import (
    OCC_DRIVABLE,
    OCC_VEHICLE,
    _ego_clear,
    build_occ_labels,
    class_lut,
    vehicles_in_ego,
)
from python.train.occ_map_labels import MapRoad, build_map_labels, visible_keys


def _make_cam(
    cam_id: str = "main",
    *,
    w: int = 64,
    h: int = 48,
    fov_v: float = 34.0,
    far_m: float = 300.0,
    cx: float | None = None,
    cy: float | None = None,
) -> PinholeCam:
    kwargs = {}
    if cx is not None:
        kwargs["cx"] = cx
    if cy is not None:
        kwargs["cy"] = cy
    return PinholeCam(
        cam_id, (0.0, 1.2, 1.26), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0),
        w, h, fov_v, 0.05, far_m, **kwargs,
    )


def test_occ_grid_upper_boundary_no_oob_or_alias() -> None:
    """Minimal counterexamples: nextafter(25.6) and nextafter(51.2) must never OOB or alias."""
    g = DEFAULT_GRID
    nx, ny, nz = g.shape
    for ax in range(3):
        val = float(np.nextafter(g.hi[ax], -np.inf))
        pt = np.zeros((1, 3), dtype=np.float64)
        pt[0, ax] = val
        assert bool(g.inside(pt)[0])
        k = int(g.keys_of(pt)[0])
        assert 0 <= k < g.dense_cells, f"axis {ax} produced OOB key {k} >= {g.dense_cells}"
        c = g.cell_of_key(np.array([k]))[0]
        assert int(c[ax]) == g.shape[ax] - 1, f"axis {ax} aliased to cell {c.tolist()} (expected {g.shape[ax]-1})"
        for other in range(3):
            if other != ax:
                expected_other = int(math.floor((0.0 - g.lo[other]) / g.voxel_m))
                assert int(c[other]) == expected_other, f"axis {ax} leaked into axis {other}: {c.tolist()}"


@settings(max_examples=120, deadline=None)
@given(
    x=st.floats(min_value=-25.6, max_value=25.6, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-12.8, max_value=51.2, allow_nan=False, allow_infinity=False),
    z=st.floats(min_value=-2.0, max_value=4.4, allow_nan=False, allow_infinity=False),
)
def test_prop_occ_grid_keys_always_in_bounds(x: float, y: float, z: float) -> None:
    g = DEFAULT_GRID
    pt = np.array([[x, y, z]], dtype=np.float64)
    ins = bool(g.inside(pt)[0])
    k = int(g.keys_of(pt)[0])
    if ins:
        assert 0 <= k < g.dense_cells
        c = g.cell_of_key(np.array([k]))[0]
        assert 0 <= c[0] < g.shape[0] and 0 <= c[1] < g.shape[1] and 0 <= c[2] < g.shape[2]
        ctr = g.centers_of_keys(np.array([k]))[0]
        assert bool(g.inside(ctr[None, :])[0])
    else:
        assert k == -1


def test_pinhole_cam_asymmetric_principal_point_roundtrip_and_scale() -> None:
    """SPECTRA rectified camera has cx=625.445, cy=409.990 (not 640, 360)."""
    cam = _make_cam("spectra_left", w=1280, h=720, fov_v=23.314, far_m=60.0, cx=625.444885, cy=409.989956)
    us = np.array([0.0, 625.0, 1279.0])
    vs = np.array([0.0, 409.0, 719.0])
    ds = np.array([10.0, 20.0, 30.0])
    pts = backproject(cam, ds, us, vs)
    uv, z, ok = project(cam, pts)
    assert np.all(ok)
    assert np.allclose(z, ds, atol=1e-9)
    assert np.allclose(uv[:, 0], us + 0.5, atol=1e-9)
    assert np.allclose(uv[:, 1], vs + 0.5, atol=1e-9)
    # Scaling by 0.5 must scale cx, cy proportionally
    cam_half = cam.scaled(640)
    assert cam_half.width == 640 and cam_half.height == 360
    assert math.isclose(cam_half.cx_px, 625.444885 * 0.5, rel_tol=1e-6)
    assert math.isclose(cam_half.cy_px, 409.989956 * 0.5, rel_tol=1e-6)
    # Sidecar with intrinsics preserves cx, cy
    rec = {
        "id": "spectra_left",
        "pos_m": [0.0, 0.0, 1.5],
        "direction": [0.0, 1.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "resolution": [1280, 720],
        "fov_v": 23.314,
        "near_m": 0.1,
        "far_m": 60.0,
        "intrinsics": {"cx": 625.444885, "cy": 409.989956},
    }
    cam_sc = cam_from_sidecar(rec)
    assert math.isclose(cam_sc.cx_px, 625.444885, rel_tol=1e-6)
    assert math.isclose(cam_sc.cy_px, 409.989956, rel_tol=1e-6)


@settings(max_examples=80, deadline=None)
@given(
    cx=st.floats(min_value=10.0, max_value=1270.0, allow_nan=False, allow_infinity=False),
    cy=st.floats(min_value=10.0, max_value=710.0, allow_nan=False, allow_infinity=False),
    u=st.integers(min_value=0, max_value=1279),
    v=st.integers(min_value=0, max_value=719),
    d=st.floats(min_value=0.5, max_value=50.0, allow_nan=False, allow_infinity=False),
)
def test_prop_pinhole_cam_principal_point_roundtrip(cx: float, cy: float, u: int, v: int, d: float) -> None:
    cam = _make_cam("prop", w=1280, h=720, fov_v=30.0, far_m=100.0, cx=cx, cy=cy)
    pts = backproject(cam, np.array([d]), np.array([float(u)]), np.array([float(v)]))
    uv, z, ok = project(cam, pts)
    assert bool(ok[0])
    assert math.isclose(float(z[0]), d, rel_tol=1e-7, abs_tol=1e-7)
    assert math.isclose(float(uv[0, 0]), u + 0.5, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(float(uv[0, 1]), v + 0.5, rel_tol=1e-6, abs_tol=1e-6)


def test_narrow_uint16_sky_clamp_not_misclassified_as_hit() -> None:
    """narrow camera far_m=800.0 with uint16 max 65535 (655.35 m) must treat 65535 as sky/free, not hit."""
    # Use a grid that extends past 655 m so a misclassified 655.35 m hit would land INSIDE the grid!
    big_grid = OccGrid(-50.0, 50.0, 0.0, 700.0, -5.0, 15.0, 2.0)
    cam = _make_cam("narrow", w=64, h=48, fov_v=21.4, far_m=800.0)
    d_sky = np.full((48, 64), 65535, dtype=np.uint16)
    lab = build_occ_labels({"narrow": (d_sky, None)}, {"narrow": cam}, grid=big_grid, stride=2, free_per_cam=64)
    assert lab.keys.size == 0, f"uint16 65535 sky misclassified as {lab.keys.size} occupied cells!"
    assert lab.free.shape[0] > 0, "sky rays should still generate free-space samples"


def test_vehicles_in_ego_supports_beamng_m_suffix_and_rejects_bad_values() -> None:
    ego = {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}
    traffic = [
        {"name": "car_m", "pos": [2.0, 15.0, 0.0], "dir": [0.0, 1.0, 0.0],
         "length_m": 4.67, "width_m": 2.02, "height_m": 1.39},
        {"name": "car_inf", "pos": [2.0, 20.0, 0.0], "dir": [0.0, 1.0, 0.0],
         "length": float("inf"), "width": 2.0, "height": 1.5},
        {"name": "car_bool", "pos": [2.0, 25.0, 0.0], "dir": [0.0, 1.0, 0.0],
         "length": True, "width": 2.0, "height": 1.5},
        {"name": "car_nan_pos", "pos": [float("nan"), 10.0, 0.0], "dir": [0.0, 1.0, 0.0]},
    ]
    rows = vehicles_in_ego(traffic, ego)
    by_name = {r["name"]: r for r in rows}
    assert "car_m" in by_name and by_name["car_m"].get("size") == (4.67, 2.02, 1.39), by_name.get("car_m")
    assert "car_inf" in by_name and "size" not in by_name["car_inf"], by_name.get("car_inf")
    assert "car_bool" in by_name and "size" not in by_name["car_bool"], by_name.get("car_bool")
    assert "car_nan_pos" not in by_name, "non-finite vehicle center must be dropped"


def test_occ_labels_sized_box_respects_ego_clear_and_sem_shape_checked() -> None:
    cam = _make_cam("main", w=64, h=48)
    d_empty = np.zeros((48, 64), dtype=np.uint16)
    lab = build_occ_labels(
        {"main": (d_empty, None)},
        {"main": cam},
        vehicles=[{"center": np.array([0.0, 0.0, 0.0]), "yaw": 0.0, "size": (4.0, 2.0, 1.5)}],
    )
    if lab.keys.size:
        in_ego = int(_ego_clear(DEFAULT_GRID.centers_of_keys(lab.keys)).sum())
        assert in_ego == 0, f"{in_ego} sized vehicle cells leaked into ego clear box"
    # sem shape mismatch must raise ValueError, not IndexError or silent wrong indexing
    d_ok = np.full((48, 64), 1000, dtype=np.uint16)
    for bad_shape in ((24, 32), (96, 128)):
        try:
            build_occ_labels({"main": (d_ok, np.zeros(bad_shape, dtype=np.uint8))}, {"main": cam})
        except ValueError:
            pass
        else:
            raise AssertionError(f"sem shape {bad_shape} vs depth {d_ok.shape} did not raise ValueError")


def test_occ_drivable_allowlist_includes_road_paint_and_surfaces() -> None:
    lut = class_lut({
        "classes": {
            "2": "ASPHALT",
            "6": "COBBLESTONE",
            "7": "DASHED_LINE",
            "8": "DRIVING_INSTRUCTIONS",
            "22": "SOLID_LINE",
            "23": "SPEED_BUMP",
            "24": "STREET",
            "30": "ZEBRA_CROSSING",
            "20": "SIDEWALK",
        }
    })
    for sid in (2, 6, 7, 8, 22, 23, 24, 30):
        assert lut[sid] == OCC_DRIVABLE, f"class id {sid} should be OCC_DRIVABLE"
    assert lut[20] != OCC_DRIVABLE


def test_occ_shards_reads_top_level_traffic_with_m_suffix() -> None:
    import cv2

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "rec"
        (root / "raw" / "main").mkdir(parents=True)
        (root / "raw" / "main_depth").mkdir(parents=True)
        cv2.imwrite(str(root / "raw" / "main" / "0.png"), np.zeros((48, 64, 3), dtype=np.uint8))
        cv2.imwrite(str(root / "raw" / "main_depth" / "0.png"), np.zeros((48, 64), dtype=np.uint16))
        row = {
            "i": 0,
            "t": 1.0,
            "ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]},
            "cams": {
                "main": {"file": "raw/main/0.png"},
                "main_depth": {"file": "raw/main_depth/0.png"},
            },
            "traffic": [{
                "name": "gvd_traffic_0",
                "pos": [0.0, 15.0, 0.0],
                "dir": [0.0, 1.0, 0.0],
                "length_m": 4.6,
                "width_m": 2.0,
                "height_m": 1.4,
            }],
        }
        (root / "state.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        cams_cfg = {
            "cameras": [{
                "id": "main",
                "pos_m": [0.0, 1.2, 1.26],
                "yaw_deg": 0.0,
                "pitch_deg": 0.0,
                "fov_v": 34.0,
                "near_m": 0.05,
                "far_m": 300.0,
                "resolution": [64, 48],
                "train_gt": True,
            }]
        }
        out_dir = Path(td) / "shards"
        paths = recording_to_shards(root, out_dir, cams_cfg, rgb_cams=["main"])
        assert len(paths) == 1
        ds = OccShardDataset(paths)
        sample = ds[0]
        cls = sample["cls"]
        ds.close()
        assert int((cls == OCC_VEHICLE).sum()) >= 40, f"top-level traffic dropped! vehicle cells={int((cls == OCC_VEHICLE).sum())}"


def test_occ_map_labels_visible_keys_scaling_and_degenerate_road() -> None:
    cam_full = _make_cam("main", w=640, h=480, far_m=800.0)
    cam_half = cam_full.scaled(320)
    d_half = np.full((240, 320), 1500, dtype=np.uint16)
    vk_scaled = visible_keys({"main": (d_half, None)}, {"main": cam_full}, stride=8)
    vk_native = visible_keys({"main": (d_half, None)}, {"main": cam_half}, stride=8)
    assert np.array_equal(vk_scaled, vk_native), "visible_keys did not scale camera to match depth resolution"
    # Inf depth must not raise OverflowError
    d_inf = np.full((48, 64), np.inf, dtype=np.float64)
    vk_inf = visible_keys({"main": (d_inf, None)}, {"main": _make_cam("main", w=64, h=48)}, stride=8)
    assert vk_inf.ndim == 1 and vk_inf.size == 0
    # 1-point road and NaN road must not crash build_map_labels
    ml = build_map_labels([MapRoad(np.array([[0.0, 5.0]]), 4.0), MapRoad(np.array([[np.nan, 0.0], [1.0, 5.0]]), 4.0)])
    assert ml.keys.size == DEFAULT_GRID.shape[0] * DEFAULT_GRID.shape[1]


def test_depth_check_fit_ground_plane_collinear_and_nan() -> None:
    intr = {"fx": 500.0, "fy": 500.0, "cx": 32.0, "cy": 24.0}
    d_col = np.full((48, 64), 1000, dtype=np.uint16)
    m_col = np.zeros((48, 64), dtype=bool)
    m_col[24, :] = True
    out = fit_ground_plane(d_col, m_col, intr, "planar_z", seed=0, iters=40)
    assert out["rms_m"] is None and out["height_m"] is None
    d_nan = np.full((48, 64), np.nan, dtype=np.float64)
    out_nan = fit_ground_plane(d_nan, np.ones((48, 64), dtype=bool), intr, "planar_z", seed=0, iters=20)
    assert out_nan["rms_m"] is None and out_nan["n"] == 0


def main() -> int:
    tests = [
        test_occ_grid_upper_boundary_no_oob_or_alias,
        test_prop_occ_grid_keys_always_in_bounds,
        test_pinhole_cam_asymmetric_principal_point_roundtrip_and_scale,
        test_prop_pinhole_cam_principal_point_roundtrip,
        test_narrow_uint16_sky_clamp_not_misclassified_as_hit,
        test_vehicles_in_ego_supports_beamng_m_suffix_and_rejects_bad_values,
        test_occ_labels_sized_box_respects_ego_clear_and_sem_shape_checked,
        test_occ_drivable_allowlist_includes_road_paint_and_surfaces,
        test_occ_shards_reads_top_level_traffic_with_m_suffix,
        test_occ_map_labels_visible_keys_scaling_and_degenerate_road,
        test_depth_check_fit_ground_plane_collinear_and_nan,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"test_spectra_bughunt: {len(tests) - failed}/{len(tests)} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
