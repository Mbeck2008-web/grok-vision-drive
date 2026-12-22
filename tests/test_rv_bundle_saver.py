"""Spec-derived offline tests for python.viz.rv_bundle_saver.

Covers:
1. Lossless bit-exact round-trip of full Reality View conditioning bundle
   (raw 3D points, 15 s BEV memory, depth/support/pose conditioning, 8-cam
   intrinsics/extrinsics, metadata) in both compressed and uncompressed modes.
2. 15 s BEV memory window enforcement + trim_bev_memory_to_window helper.
3. Size-cap enforcement on save (both compressed on-disk cap and uncompressed
   memory cap, with zero partial/leftover files on failure) and zip-bomb
   rejection on load before .npz decompression.
4. Integrity verification (SHA-256 tamper detection on payload.npz, manifest
   shape/dtype/hash mismatch, missing array, path-traversal rejection).
5. Schema / numeric validation (NaN/Inf rejection, non-monotonic timestamps,
   negative depth, invalid intrinsics/extrinsics/ground_plane, unknown camera
   keys in depth/support maps, forbidden sim-GT metadata keys).
6. Atomic overwrite safety & manifest-only inspection + CLI smoke.
7. Static AST isolation check (pure stdlib + numpy; no torch/cv2/beamngpy/safety).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.viz.rv_bundle_saver import (  # noqa: E402
    BUNDLE_SCHEMA_VERSION,
    CANONICAL_8_CAMS,
    DEFAULT_BEV_WINDOW_S,
    BevMemory15s,
    BundleIntegrityError,
    BundleSchemaError,
    BundleSizeCapError,
    CameraCalibration,
    ConditioningMaps,
    PointCloud3D,
    RvBundle,
    estimate_bundle_bytes,
    inspect_rv_bundle_manifest,
    load_rv_bundle,
    save_rv_bundle,
    trim_bev_memory_to_window,
    verify_rv_bundle,
)


def _make_sample_bundle(
    *,
    n_points: int = 256,
    bev_steps: int = 16,
    bev_dt_s: float = 1.0,
    bev_hw: tuple[int, int] = (32, 32),
    depth_hw: tuple[int, int] = (24, 32),
    n_cams: int = 8,
    seed: int = 42,
) -> RvBundle:
    rng = np.random.default_rng(seed)
    cam_names = CANONICAL_8_CAMS[:n_cams]
    cameras = []
    depth_maps = {}
    support_masks = {}
    h, w = depth_hw
    for idx, name in enumerate(cam_names):
        k = np.array(
            [
                [320.0 + idx * 5.0, 0.0, w / 2.0],
                [0.0, 320.0 + idx * 5.0, h / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        ext = np.eye(4, dtype=np.float32)
        ext[0, 3] = 0.2 * idx
        ext[1, 3] = 1.5 - 0.3 * idx
        ext[2, 3] = 1.4
        cameras.append(
            CameraCalibration(
                name=name,
                width=w,
                height=h,
                intrinsics=k,
                extrinsics=ext,
                distortion=(0.01, -0.002, 0.0, 0.0, 0.0),
                fov_deg=70.0 + idx * 2.0,
            )
        )
        if idx < 3:
            depth_maps[name] = rng.uniform(1.0, 60.0, size=(h, w)).astype(np.float32)
            support_masks[name] = (rng.random((h, w)) > 0.35).astype(np.bool_)

    xyz = rng.uniform(-30.0, 50.0, size=(n_points, 3)).astype(np.float32)
    rgb = rng.integers(0, 256, size=(n_points, 3), dtype=np.uint8)
    conf = rng.uniform(0.0, 1.0, size=(n_points,)).astype(np.float32)
    sem = rng.integers(0, 16, size=(n_points,), dtype=np.uint8)
    pt_ts = np.linspace(100.0, 115.0, n_points, dtype=np.float64)

    points = PointCloud3D(
        xyz=xyz,
        rgb=rgb,
        confidence=conf,
        semantics=sem,
        timestamps_s=pt_ts,
    )

    bev_ts = np.arange(bev_steps, dtype=np.float64) * bev_dt_s + 100.0
    bev_grid = rng.normal(0.0, 1.0, size=(bev_steps, 4, bev_hw[0], bev_hw[1])).astype(np.float16)
    bev_poses = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], bev_steps, axis=0)
    bev_poses[:, 1, 3] = np.linspace(0.0, 15.0, bev_steps, dtype=np.float32)

    bev_memory = BevMemory15s(
        grid=bev_grid,
        timestamps_s=bev_ts,
        ego_poses_4x4=bev_poses,
        bounds_m=(-25.0, 25.0, -10.0, 70.0),
        resolution_m=0.5,
        window_s=DEFAULT_BEV_WINDOW_S,
        channel_names=("occ", "height", "vel_x", "vel_y"),
    )

    ego_pose = np.eye(4, dtype=np.float32)
    ego_pose[:3, 3] = np.array([1.25, 42.5, 0.35], dtype=np.float32)
    traj = np.repeat(ego_pose[None, :, :], 5, axis=0)
    traj[:, 1, 3] += np.arange(5, dtype=np.float32) * 1.5
    traj_ts = np.array([113.0, 113.5, 114.0, 114.5, 115.0], dtype=np.float64)
    ground_plane = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    conditioning = ConditioningMaps(
        depth_maps=depth_maps,
        support_masks=support_masks,
        ego_pose_4x4=ego_pose,
        pose_trajectory_4x4=traj,
        pose_timestamps_s=traj_ts,
        ground_plane=ground_plane,
    )

    return RvBundle(
        bundle_id="spot_west_coast_001",
        clip_id="clip_000_cut_in_west_coast_usa",
        spot_timestamp_s=115.0,
        points=points,
        bev_memory=bev_memory,
        conditioning=conditioning,
        cameras=tuple(cameras),
        extra_meta={"map": "west_coast_usa", "reason": "cut_in_peak", "spot_index": 7},
    )


def _assert_bundles_bit_exact(a: RvBundle, b: RvBundle) -> None:
    assert a.bundle_id == b.bundle_id
    assert a.clip_id == b.clip_id
    assert a.spot_timestamp_s == b.spot_timestamp_s
    assert a.coordinate_frame == b.coordinate_frame
    assert a.extra_meta == b.extra_meta

    # Points
    assert a.points.xyz.dtype == b.points.xyz.dtype
    assert np.array_equal(a.points.xyz, b.points.xyz)
    for field in ("rgb", "confidence", "semantics", "timestamps_s"):
        va = getattr(a.points, field)
        vb = getattr(b.points, field)
        if va is None:
            assert vb is None
        else:
            assert vb is not None and va.dtype == vb.dtype and np.array_equal(va, vb)

    # BEV memory
    assert a.bev_memory.grid.dtype == b.bev_memory.grid.dtype
    assert np.array_equal(a.bev_memory.grid, b.bev_memory.grid)
    assert np.array_equal(a.bev_memory.timestamps_s, b.bev_memory.timestamps_s)
    assert np.array_equal(a.bev_memory.ego_poses_4x4, b.bev_memory.ego_poses_4x4)
    assert a.bev_memory.bounds_m == b.bev_memory.bounds_m
    assert a.bev_memory.resolution_m == b.bev_memory.resolution_m
    assert a.bev_memory.window_s == b.bev_memory.window_s
    assert a.bev_memory.channel_names == b.bev_memory.channel_names

    # Conditioning
    assert a.conditioning.depth_maps.keys() == b.conditioning.depth_maps.keys()
    for k in a.conditioning.depth_maps:
        da, db = a.conditioning.depth_maps[k], b.conditioning.depth_maps[k]
        assert da.dtype == db.dtype and np.array_equal(da, db)
    assert a.conditioning.support_masks.keys() == b.conditioning.support_masks.keys()
    for k in a.conditioning.support_masks:
        sa, sb = a.conditioning.support_masks[k], b.conditioning.support_masks[k]
        assert sa.dtype == sb.dtype and np.array_equal(sa, sb)
    assert a.conditioning.ego_pose_4x4.dtype == b.conditioning.ego_pose_4x4.dtype
    assert np.array_equal(a.conditioning.ego_pose_4x4, b.conditioning.ego_pose_4x4)
    for field in ("pose_trajectory_4x4", "pose_timestamps_s", "ground_plane"):
        va = getattr(a.conditioning, field)
        vb = getattr(b.conditioning, field)
        if va is None:
            assert vb is None
        else:
            assert vb is not None and va.dtype == vb.dtype and np.array_equal(va, vb)

    # Cameras
    assert len(a.cameras) == len(b.cameras)
    for ca, cb in zip(a.cameras, b.cameras):
        assert ca.name == cb.name
        assert ca.width == cb.width and ca.height == cb.height
        assert ca.distortion == cb.distortion
        assert ca.fov_deg == cb.fov_deg
        assert ca.extrinsic_convention == cb.extrinsic_convention
        assert ca.intrinsics.dtype == cb.intrinsics.dtype and np.array_equal(ca.intrinsics, cb.intrinsics)
        assert ca.extrinsics.dtype == cb.extrinsics.dtype and np.array_equal(ca.extrinsics, cb.extrinsics)


def test_lossless_round_trip_compressed_and_uncompressed() -> None:
    bundle = _make_sample_bundle()
    est = estimate_bundle_bytes(bundle)
    assert est["total_uncompressed_bytes"] > 0
    assert est["points_bytes"] > 0
    assert est["bev_memory_bytes"] > 0
    assert est["conditioning_bytes"] > 0
    assert est["cameras_bytes"] > 0

    with tempfile.TemporaryDirectory() as td:
        for compressed in (True, False):
            out_dir = Path(td) / f"bundle_comp_{compressed}"
            manifest = save_rv_bundle(bundle, out_dir, compressed=compressed)
            assert manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
            assert manifest["compressed"] is compressed
            assert (out_dir / "manifest.json").is_file()
            assert (out_dir / manifest["npz_filename"]).is_file()
            assert manifest["total_bytes"] == (
                (out_dir / "manifest.json").stat().st_size
                + (out_dir / manifest["npz_filename"]).stat().st_size
            )

            loaded = load_rv_bundle(out_dir, verify_checksums=True)
            _assert_bundles_bit_exact(bundle, loaded)

            report = verify_rv_bundle(out_dir)
            assert report["ok"] is True, report
            assert report["errors"] == []

        # Also test minimal optional fields (zero points, no optional arrays)
        minimal = RvBundle(
            bundle_id="spot_empty_pts",
            clip_id="clip_empty",
            spot_timestamp_s=0.0,
            points=PointCloud3D(xyz=np.zeros((0, 3), dtype=np.float32)),
            bev_memory=BevMemory15s(
                grid=np.zeros((1, 2, 8, 8), dtype=np.float32),
                timestamps_s=np.array([0.0], dtype=np.float64),
                ego_poses_4x4=np.eye(4, dtype=np.float32)[None, :, :],
                bounds_m=(-10.0, 10.0, -10.0, 10.0),
                resolution_m=1.0,
            ),
            conditioning=ConditioningMaps(
                depth_maps={},
                support_masks={},
                ego_pose_4x4=np.eye(4, dtype=np.float32),
            ),
            cameras=bundle.cameras[:1],
        )
        min_dir = Path(td) / "minimal"
        save_rv_bundle(minimal, min_dir)
        _assert_bundles_bit_exact(minimal, load_rv_bundle(min_dir))


def test_bev_15s_window_and_trim_helper() -> None:
    # 20 steps at 1.0 s => 19 s span > 15 s window -> rejected on save
    long_bundle = _make_sample_bundle(bev_steps=20, bev_dt_s=1.0)
    with tempfile.TemporaryDirectory() as td:
        try:
            save_rv_bundle(long_bundle, Path(td) / "too_long")
            raise AssertionError("expected BundleSchemaError for >15s BEV span")
        except BundleSchemaError as exc:
            assert "window" in str(exc).lower()

        # Trim to trailing 15.0 s without mutating input
        orig_len = len(long_bundle.bev_memory.timestamps_s)
        trimmed = trim_bev_memory_to_window(long_bundle.bev_memory, window_s=15.0)
        assert len(long_bundle.bev_memory.timestamps_s) == orig_len
        assert trimmed.timestamps_s[-1] == long_bundle.bev_memory.timestamps_s[-1]
        assert (trimmed.timestamps_s[-1] - trimmed.timestamps_s[0]) <= 15.0 + 1e-6
        assert len(trimmed.timestamps_s) == 16  # [104..119] inclusive => 15.0s span

        fixed_bundle = RvBundle(
            bundle_id=long_bundle.bundle_id,
            clip_id=long_bundle.clip_id,
            spot_timestamp_s=long_bundle.spot_timestamp_s,
            points=long_bundle.points,
            bev_memory=trimmed,
            conditioning=long_bundle.conditioning,
            cameras=long_bundle.cameras,
        )
        out_dir = Path(td) / "trimmed_ok"
        save_rv_bundle(fixed_bundle, out_dir)
        _assert_bundles_bit_exact(fixed_bundle, load_rv_bundle(out_dir))


def test_size_caps_on_save_and_zip_bomb_protection_on_load() -> None:
    bundle = _make_sample_bundle(n_points=1024, bev_steps=16, bev_hw=(32, 32))
    est = estimate_bundle_bytes(bundle)

    with tempfile.TemporaryDirectory() as td:
        # 1) Uncompressed cap failure leaves no files behind
        uncomp_dir = Path(td) / "uncomp_fail"
        try:
            save_rv_bundle(
                bundle,
                uncomp_dir,
                max_uncompressed_bytes=est["total_uncompressed_bytes"] - 1,
            )
            raise AssertionError("expected BundleSizeCapError for uncompressed cap")
        except BundleSizeCapError:
            pass
        assert not (uncomp_dir / "manifest.json").exists()
        assert not (uncomp_dir / "payload.npz").exists()

        # 2) On-disk total cap failure leaves no partial files behind
        disk_dir = Path(td) / "disk_fail"
        try:
            save_rv_bundle(bundle, disk_dir, max_bundle_bytes=512)
            raise AssertionError("expected BundleSizeCapError for on-disk cap")
        except BundleSizeCapError:
            pass
        assert not (disk_dir / "manifest.json").exists()
        assert not (disk_dir / "payload.npz").exists()

        # 3) Save normally, then enforce stricter cap on load (blocks before npz load)
        ok_dir = Path(td) / "ok_bundle"
        manifest = save_rv_bundle(bundle, ok_dir, compressed=True)
        try:
            load_rv_bundle(ok_dir, max_bundle_bytes=manifest["total_bytes"] - 1)
            raise AssertionError("expected BundleSizeCapError on load max_bundle_bytes")
        except BundleSizeCapError:
            pass
        try:
            load_rv_bundle(
                ok_dir,
                max_uncompressed_bytes=manifest["uncompressed_bytes"] - 1,
            )
            raise AssertionError("expected BundleSizeCapError on load max_uncompressed_bytes")
        except BundleSizeCapError:
            pass

        # Inflated manifest.uncompressed_bytes alone must also be rejected pre-decompression
        mpath = ok_dir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["uncompressed_bytes"] = manifest["uncompressed_bytes"] + 10_000_000
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        try:
            load_rv_bundle(
                ok_dir,
                max_uncompressed_bytes=manifest["uncompressed_bytes"] + 1024,
            )
            raise AssertionError("expected BundleSizeCapError on inflated declared uncompressed_bytes")
        except BundleSizeCapError:
            pass


def test_integrity_tamper_and_path_traversal_rejection() -> None:
    bundle = _make_sample_bundle(n_points=64, bev_steps=4, bev_hw=(8, 8))
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "tamper_test"
        save_rv_bundle(bundle, bdir)

        # 1) Flip one byte in payload.npz -> BundleIntegrityError
        npz_path = bdir / "payload.npz"
        orig_npz = npz_path.read_bytes()
        tampered = bytearray(orig_npz)
        tampered[-1] ^= 0xFF
        npz_path.write_bytes(bytes(tampered))
        try:
            load_rv_bundle(bdir, verify_checksums=True)
            raise AssertionError("expected BundleIntegrityError on payload byte flip")
        except BundleIntegrityError:
            pass
        report = verify_rv_bundle(bdir)
        assert report["ok"] is False and len(report["errors"]) >= 1
        npz_path.write_bytes(orig_npz)

        # 2) Tamper per-array sha256 in manifest.json -> BundleIntegrityError
        mpath = bdir / "manifest.json"
        orig_manifest = mpath.read_text(encoding="utf-8")
        mdata = json.loads(orig_manifest)
        mdata["arrays"]["points/xyz"]["sha256"] = "0" * 64
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        try:
            load_rv_bundle(bdir, verify_checksums=True)
            raise AssertionError("expected BundleIntegrityError on array sha256 mismatch")
        except BundleIntegrityError:
            pass

        # 3) Path traversal / dotdot in npz_filename -> BundleIntegrityError / BundleSchemaError
        for bad_name in ("../evil.npz", "evil..npz"):
            mdata = json.loads(orig_manifest)
            mdata["npz_filename"] = bad_name
            mpath.write_text(json.dumps(mdata), encoding="utf-8")
            try:
                inspect_rv_bundle_manifest(bdir)
                raise AssertionError(f"expected inspect rejection of unsafe npz_filename={bad_name!r}")
            except (BundleIntegrityError, BundleSchemaError):
                pass

        # 4) Restore manifest -> clean load again
        mpath.write_text(orig_manifest, encoding="utf-8")
        _assert_bundles_bit_exact(bundle, load_rv_bundle(bdir, verify_checksums=True))


def test_schema_and_numeric_validation_rejects_bad_inputs() -> None:
    with tempfile.TemporaryDirectory() as td:
        # 1) NaN in 3D points
        b = _make_sample_bundle(n_points=16, bev_steps=4, bev_hw=(8, 8))
        bad_xyz = b.points.xyz.copy()
        bad_xyz[0, 1] = np.nan
        b_nan = RvBundle(
            bundle_id=b.bundle_id,
            clip_id=b.clip_id,
            spot_timestamp_s=b.spot_timestamp_s,
            points=PointCloud3D(xyz=bad_xyz),
            bev_memory=b.bev_memory,
            conditioning=b.conditioning,
            cameras=b.cameras,
        )
        try:
            save_rv_bundle(b_nan, Path(td) / "nan_pts")
            raise AssertionError("expected BundleSchemaError for NaN xyz")
        except BundleSchemaError:
            pass

        # 2) Negative depth map
        bad_depth = dict(b.conditioning.depth_maps)
        first_cam = next(iter(bad_depth))
        bad_depth[first_cam] = bad_depth[first_cam].copy()
        bad_depth[first_cam][0, 0] = -0.5
        b_neg_d = RvBundle(
            bundle_id=b.bundle_id,
            clip_id=b.clip_id,
            spot_timestamp_s=b.spot_timestamp_s,
            points=b.points,
            bev_memory=b.bev_memory,
            conditioning=ConditioningMaps(
                depth_maps=bad_depth,
                support_masks=b.conditioning.support_masks,
                ego_pose_4x4=b.conditioning.ego_pose_4x4,
            ),
            cameras=b.cameras,
        )
        try:
            save_rv_bundle(b_neg_d, Path(td) / "neg_depth")
            raise AssertionError("expected BundleSchemaError for negative depth")
        except BundleSchemaError:
            pass

        # 3) Non-monotonic BEV timestamps
        bad_ts = b.bev_memory.timestamps_s.copy()
        bad_ts[2] = bad_ts[1] - 0.1
        b_ts = RvBundle(
            bundle_id=b.bundle_id,
            clip_id=b.clip_id,
            spot_timestamp_s=b.spot_timestamp_s,
            points=b.points,
            bev_memory=BevMemory15s(
                grid=b.bev_memory.grid,
                timestamps_s=bad_ts,
                ego_poses_4x4=b.bev_memory.ego_poses_4x4,
                bounds_m=b.bev_memory.bounds_m,
                resolution_m=b.bev_memory.resolution_m,
            ),
            conditioning=b.conditioning,
            cameras=b.cameras,
        )
        try:
            save_rv_bundle(b_ts, Path(td) / "non_mono_ts")
            raise AssertionError("expected BundleSchemaError for non-monotonic BEV ts")
        except BundleSchemaError:
            pass

        # 4) Unknown camera in depth_maps
        b_unk = RvBundle(
            bundle_id=b.bundle_id,
            clip_id=b.clip_id,
            spot_timestamp_s=b.spot_timestamp_s,
            points=b.points,
            bev_memory=b.bev_memory,
            conditioning=ConditioningMaps(
                depth_maps={"ghost_cam": np.ones((24, 32), dtype=np.float32)},
                support_masks={},
                ego_pose_4x4=b.conditioning.ego_pose_4x4,
            ),
            cameras=b.cameras,
        )
        try:
            save_rv_bundle(b_unk, Path(td) / "unk_cam")
            raise AssertionError("expected BundleSchemaError for unknown camera in depth_maps")
        except BundleSchemaError:
            pass

        # 5) Forbidden sim-GT key in extra_meta
        b_gt = RvBundle(
            bundle_id=b.bundle_id,
            clip_id=b.clip_id,
            spot_timestamp_s=b.spot_timestamp_s,
            points=b.points,
            bev_memory=b.bev_memory,
            conditioning=b.conditioning,
            cameras=b.cameras,
            extra_meta={"depth_gt": "sim_cheat"},
        )
        try:
            save_rv_bundle(b_gt, Path(td) / "gt_meta")
            raise AssertionError("expected BundleSchemaError for forbidden GT key")
        except BundleSchemaError:
            pass

        # 6) Degenerate zero-normal ground_plane
        b_gp = RvBundle(
            bundle_id=b.bundle_id,
            clip_id=b.clip_id,
            spot_timestamp_s=b.spot_timestamp_s,
            points=b.points,
            bev_memory=b.bev_memory,
            conditioning=ConditioningMaps(
                depth_maps={},
                support_masks={},
                ego_pose_4x4=b.conditioning.ego_pose_4x4,
                ground_plane=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            ),
            cameras=b.cameras,
        )
        try:
            save_rv_bundle(b_gp, Path(td) / "bad_gp")
            raise AssertionError("expected BundleSchemaError for zero-normal ground_plane")
        except BundleSchemaError:
            pass


def test_atomic_overwrite_manifest_inspect_and_cli() -> None:
    b1 = _make_sample_bundle(n_points=32, bev_steps=4, bev_hw=(8, 8), seed=1)
    b2 = _make_sample_bundle(n_points=48, bev_steps=6, bev_hw=(8, 8), seed=2)
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "spot_dir"
        save_rv_bundle(b1, bdir)

        # Overwrite False refuses existing manifest
        try:
            save_rv_bundle(b2, bdir, overwrite=False)
            raise AssertionError("expected FileExistsError when overwrite=False")
        except FileExistsError:
            pass

        # Overwrite True atomically replaces with b2
        save_rv_bundle(b2, bdir, overwrite=True)
        meta = inspect_rv_bundle_manifest(bdir)
        assert meta["bundle_id"] == b2.bundle_id
        assert meta["arrays"]["points/xyz"]["shape"] == [48, 3]
        _assert_bundles_bit_exact(b2, load_rv_bundle(bdir))

        # CLI inspect & verify
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        for cmd in ("inspect", "verify"):
            proc = subprocess.run(
                [sys.executable, "-m", "python.viz.rv_bundle_saver", cmd, str(bdir)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"CLI {cmd} failed: {proc.stderr}\n{proc.stdout}"
            assert b2.bundle_id in proc.stdout


def test_static_isolation_pure_stdlib_numpy() -> None:
    src_path = REPO_ROOT / "python" / "viz" / "rv_bundle_saver.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    forbidden_roots = {
        "torch",
        "cv2",
        "beamngpy",
        "PIL",
        "scipy",
        "rvcomp",
        "pixlean",
        "rv_far_view",
        "actuate",
        "engage_io",
        "frame_gate",
        "conf_gate",
        "heartbeat",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in forbidden_roots, f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            parts = set(node.module.split("."))
            assert not (parts & forbidden_roots), f"forbidden import from: {node.module}"


def main() -> int:
    tests = [
        test_lossless_round_trip_compressed_and_uncompressed,
        test_bev_15s_window_and_trim_helper,
        test_size_caps_on_save_and_zip_bomb_protection_on_load,
        test_integrity_tamper_and_path_traversal_rejection,
        test_schema_and_numeric_validation_rejects_bad_inputs,
        test_atomic_overwrite_manifest_inspect_and_cli,
        test_static_isolation_pure_stdlib_numpy,
    ]
    for fn in tests:
        fn()
    print(f"test_rv_bundle_saver: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
