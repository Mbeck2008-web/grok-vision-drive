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


# ---------------------------------------------------------------------------
# R2 regression tests (Skeptic 2 R1 fix list: probes p1-p11 + surviving mutants)
# ---------------------------------------------------------------------------

import dataclasses
import io
import struct
import warnings
import zipfile

from python.viz import rv_bundle_saver as _rbs  # noqa: E402
from python.viz.rv_bundle_saver import BundleError  # noqa: E402


def _expect(exc_types, fn, msg: str) -> BaseException:
    try:
        fn()
    except exc_types as exc:
        return exc
    raise AssertionError(msg)


def _read_manifest(bdir: Path) -> dict:
    return json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(bdir: Path, m: dict) -> None:
    (bdir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


def _refresh_npz_integrity(bdir: Path) -> None:
    """Re-point manifest npz_bytes/npz_sha256 at the current payload.npz."""
    m = _read_manifest(bdir)
    npz = bdir / "payload.npz"
    m["npz_bytes"] = npz.stat().st_size
    m["npz_sha256"] = hashlib.sha256(npz.read_bytes()).hexdigest()
    _write_manifest(bdir, m)


def _rewrite_npz(bdir: Path, arrays: dict, *, compressed: bool = True) -> None:
    buf = io.BytesIO()
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    (bdir / "payload.npz").write_bytes(buf.getvalue())
    _refresh_npz_integrity(bdir)


def _load_npz_arrays(bdir: Path) -> dict:
    out = {}
    with zipfile.ZipFile(bdir / "payload.npz") as zf:
        for zi in zf.infolist():
            with zf.open(zi) as fh:
                out[zi.filename[: -len(".npy")]] = np.lib.format.read_array(
                    io.BytesIO(fh.read()), allow_pickle=True
                )
    return out


def _small_bundle(**kw) -> RvBundle:
    base = dict(n_points=16, bev_steps=4, bev_hw=(8, 8), n_cams=2)
    base.update(kw)
    return _make_sample_bundle(**base)


def _replace(obj, **kw):
    return dataclasses.replace(obj, **kw)


def _big_grid_bundle() -> RvBundle:
    b = _make_sample_bundle(n_points=16, bev_steps=16, bev_hw=(256, 256))
    big_grid = np.zeros((16, 4, 256, 256), dtype=np.float32)  # 16 MiB, compresses tiny
    return _replace(
        b,
        bev_memory=_replace(b.bev_memory, grid=big_grid),
    )


def _spy_zip_opens():
    opened: list = []
    orig_open = zipfile.ZipFile.open

    def spy_open(self, name, *args, **kwargs):
        fn = name if isinstance(name, str) else name.filename
        opened.append((fn, self.getinfo(fn).file_size))
        return orig_open(self, name, *args, **kwargs)

    return opened, orig_open, spy_open


def test_r2_zip_bomb_lying_manifest_rejected_before_decompression() -> None:
    with tempfile.TemporaryDirectory() as td:
        # (a) manifest lies small on every array (probe p1)
        bdir = Path(td) / "bomb_all"
        m = save_rv_bundle(_big_grid_bundle(), bdir, compressed=True)
        m["uncompressed_bytes"] = 100
        for k in m["arrays"]:
            m["arrays"][k]["nbytes"] = 1
        _write_manifest(bdir, m)
        opened, orig_open, spy_open = _spy_zip_opens()
        zipfile.ZipFile.open = spy_open
        try:
            _expect(
                BundleSizeCapError,
                lambda: load_rv_bundle(bdir, max_uncompressed_bytes=1024),
                "expected BundleSizeCapError for lying-manifest zip bomb",
            )
        finally:
            zipfile.ZipFile.open = orig_open
        assert opened == [], f"members decompressed before cap check: {opened}"

        # (b) manifest lies ONLY about bev/grid nbytes (mutant probe)
        bdir = Path(td) / "bomb_grid"
        m = save_rv_bundle(_big_grid_bundle(), bdir, compressed=True)
        m["arrays"]["bev/grid"]["nbytes"] = 64
        m["uncompressed_bytes"] = sum(v["nbytes"] for v in m["arrays"].values())
        _write_manifest(bdir, m)
        opened, orig_open, spy_open = _spy_zip_opens()
        zipfile.ZipFile.open = spy_open
        try:
            _expect(
                BundleSizeCapError,
                lambda: load_rv_bundle(bdir, max_uncompressed_bytes=512_000),
                "expected BundleSizeCapError for bev/grid zip bomb",
            )
        finally:
            zipfile.ZipFile.open = orig_open
        assert not [x for x in opened if x[1] > 1_000_000], f"big member decompressed: {opened}"
        assert opened == [], f"members decompressed before cap check: {opened}"


def _forge_central_uncompressed_sizes(raw: bytes, new_size_for) -> bytes:
    data = bytearray(raw)
    idx = 0
    while True:
        j = data.find(b"PK\x01\x02", idx)
        if j < 0:
            break
        nlen, xlen = struct.unpack("<HH", data[j + 28 : j + 32])
        name = bytes(data[j + 46 : j + 46 + nlen]).decode("utf-8")
        new = new_size_for(name)
        if new is not None:
            struct.pack_into("<I", data, j + 24, new)
        idx = j + 4
    return bytes(data)


def test_r2_zip_bomb_forged_zip_header_bounded_streaming() -> None:
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "forged"
        save_rv_bundle(_big_grid_bundle(), bdir, compressed=True)
        raw = (bdir / "payload.npz").read_bytes()
        # Forge the central-directory uncompressed size of bev/grid.npy down to 100 B.
        forged = _forge_central_uncompressed_sizes(
            raw, lambda n: 100 if n == "bev/grid.npy" else None
        )
        (bdir / "payload.npz").write_bytes(forged)
        m = _read_manifest(bdir)
        # Manifest also lies small, and checksums are disabled so only the bounded
        # streaming reader stands between the attacker and a 16 MiB decompression.
        m["uncompressed_bytes"] = 100
        for k in m["arrays"]:
            m["arrays"][k]["nbytes"] = 1
        _write_manifest(bdir, m)

        real_read = zipfile.ZipExtFile.read
        delivered = {"bytes": 0, "big": 0}

        def spy_read(self, n=-1):
            chunk = real_read(self, n)
            delivered["bytes"] += len(chunk)
            if getattr(self, "name", "") == "bev/grid.npy":
                delivered["big"] += len(chunk)
            return chunk

        zipfile.ZipExtFile.read = spy_read
        try:
            _expect(
                BundleError,
                lambda: load_rv_bundle(
                    bdir, verify_checksums=False, max_uncompressed_bytes=512_000
                ),
                "expected rejection of forged-header zip bomb",
            )
        finally:
            zipfile.ZipExtFile.read = real_read
        slack = 4096 * 64
        assert delivered["bytes"] <= 512_000 + slack, f"streamed too much: {delivered}"


def test_r2_actual_decompressed_cap_with_honest_small_manifest() -> None:
    # Honest zip headers but cap between manifest-declared total and nothing else:
    # bounded reader must reject based on cap alone.
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "cap"
        m = save_rv_bundle(_small_bundle(), bdir, compressed=True)
        total = m["uncompressed_bytes"]
        load_rv_bundle(bdir, max_uncompressed_bytes=total)
        # Manifest lies small (uncompressed_bytes and every nbytes) so only the
        # post-decompression actual-bytes cap can reject cap = total - 1.
        m["uncompressed_bytes"] = 1
        for k in m["arrays"]:
            m["arrays"][k]["nbytes"] = 1
        _write_manifest(bdir, m)
        # Every member is far above this tiny cap -> header pre-check rejects.
        _expect(
            BundleSizeCapError,
            lambda: load_rv_bundle(bdir, max_uncompressed_bytes=1),
            "expected BundleSizeCapError with tiny cap",
        )
        save_rv_bundle(_small_bundle(), bdir, overwrite=True)
        _expect(
            BundleSizeCapError,
            lambda: load_rv_bundle(bdir, max_uncompressed_bytes=total - 1),
            "expected BundleSizeCapError when cap is one byte below actual size",
        )


def test_r2_whitespace_camera_names_rejected() -> None:
    b = _small_bundle(n_cams=1)
    c0 = b.cameras[0]
    for bad in (" main", "main ", " main ", "\tmain"):
        c_ws = _replace(c0, name=bad)
        b_ws = _replace(
            b,
            conditioning=ConditioningMaps(
                depth_maps={}, support_masks={}, ego_pose_4x4=b.conditioning.ego_pose_4x4
            ),
            cameras=(c_ws,),
        )
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(b_ws),
            f"expected BundleSchemaError for whitespace camera name {bad!r}",
        )
    # Duplicate differing only by surrounding whitespace is rejected too.
    b_dup = _replace(
        b,
        conditioning=ConditioningMaps(
            depth_maps={}, support_masks={}, ego_pose_4x4=b.conditioning.ego_pose_4x4
        ),
        cameras=(c0, _replace(c0, name=f" {c0.name} ")),
    )
    _expect(
        BundleSchemaError,
        lambda: _rbs.validate_rv_bundle(b_dup),
        "expected BundleSchemaError for whitespace-variant duplicate camera",
    )
    # Manifest-side whitespace camera name rejected on load.
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "ws_manifest"
        save_rv_bundle(b, bdir)
        m = _read_manifest(bdir)
        m["cameras"][0]["name"] = f" {m['cameras'][0]['name']} "
        _write_manifest(bdir, m)
        _expect(
            BundleSchemaError,
            lambda: load_rv_bundle(bdir),
            "expected BundleSchemaError for whitespace camera name in manifest",
        )


def test_r2_manifest_parse_hardening() -> None:
    with tempfile.TemporaryDirectory() as td:
        # Non-UTF-8 manifest
        bdir = Path(td) / "bad_utf8"
        bdir.mkdir()
        (bdir / "manifest.json").write_bytes(b"\xff\xfe\x00\x01")
        _expect(
            BundleIntegrityError,
            lambda: inspect_rv_bundle_manifest(bdir),
            "expected BundleIntegrityError for non-UTF-8 manifest",
        )

        b = _small_bundle()
        # bool schema_version
        bdir = Path(td) / "bool_sv"
        save_rv_bundle(b, bdir)
        m = _read_manifest(bdir)
        m["schema_version"] = True
        _write_manifest(bdir, m)
        _expect(
            BundleSchemaError,
            lambda: inspect_rv_bundle_manifest(bdir),
            "expected BundleSchemaError for bool schema_version",
        )
        # unsupported schema_version (M27)
        m["schema_version"] = 2
        _write_manifest(bdir, m)
        _expect(
            BundleSchemaError,
            lambda: inspect_rv_bundle_manifest(bdir),
            "expected BundleSchemaError for schema_version=2",
        )
        m["schema_version"] = "1"
        _write_manifest(bdir, m)
        _expect(
            BundleSchemaError,
            lambda: inspect_rv_bundle_manifest(bdir),
            "expected BundleSchemaError for schema_version='1'",
        )

        # verify_rv_bundle never crashes on malformed size fields
        for key, bad in (
            ("total_bytes", "not-an-int"),
            ("total_bytes", None),
            ("uncompressed_bytes", "x"),
            ("uncompressed_bytes", [1]),
            ("total_bytes", True),
        ):
            bdir = Path(td) / "bad_tb"
            save_rv_bundle(b, bdir)
            m = _read_manifest(bdir)
            m[key] = bad
            _write_manifest(bdir, m)
            rep = verify_rv_bundle(bdir)
            assert isinstance(rep["total_bytes"], int) and isinstance(rep["uncompressed_bytes"], int)
            if key in ("total_bytes",) and bad in ("not-an-int", None, True):
                assert rep["ok"] is False, f"verify should flag malformed {key}={bad!r}"
            shutil_rm = bdir
            for f in shutil_rm.iterdir():
                f.unlink()
            shutil_rm.rmdir()

        # Non-RFC-8259 constants rejected on inspect + CLI
        for const in ("NaN", "Infinity", "-Infinity"):
            bdir = Path(td) / "nan_m"
            save_rv_bundle(b, bdir)
            txt = (bdir / "manifest.json").read_text(encoding="utf-8")
            assert '"spot_timestamp_s": 115.0' in txt
            (bdir / "manifest.json").write_text(
                txt.replace('"spot_timestamp_s": 115.0', f'"spot_timestamp_s": {const}'),
                encoding="utf-8",
            )
            _expect(
                BundleIntegrityError,
                lambda: inspect_rv_bundle_manifest(bdir),
                f"expected BundleIntegrityError for manifest constant {const}",
            )
            proc = subprocess.run(
                [sys.executable, "-m", "python.viz.rv_bundle_saver", "inspect", str(bdir)],
                cwd=str(REPO_ROOT), capture_output=True, text=True, check=False,
            )
            assert proc.returncode != 0 and "Traceback" not in proc.stderr
            for f in bdir.iterdir():
                f.unlink()
            bdir.rmdir()

        # manifest.json symlink escaping bundle_dir
        outside = Path(td) / "outside"
        save_rv_bundle(b, outside)
        link_dir = Path(td) / "link_dir"
        link_dir.mkdir()
        (link_dir / "manifest.json").symlink_to(outside / "manifest.json")
        (link_dir / "payload.npz").write_bytes((outside / "payload.npz").read_bytes())
        _expect(
            BundleIntegrityError,
            lambda: inspect_rv_bundle_manifest(link_dir),
            "expected BundleIntegrityError for manifest symlink escape",
        )
        _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(link_dir),
            "expected BundleIntegrityError for manifest symlink escape on load",
        )

        # manifest.json exceeding max_manifest_bytes (M33)
        bdir = Path(td) / "big_manifest"
        save_rv_bundle(b, bdir)
        size = (bdir / "manifest.json").stat().st_size
        inspect_rv_bundle_manifest(bdir, max_manifest_bytes=size)
        _expect(
            BundleSizeCapError,
            lambda: inspect_rv_bundle_manifest(bdir, max_manifest_bytes=size - 1),
            "expected BundleSizeCapError for oversized manifest.json",
        )

        # CLI inspect errors are clean (no traceback), non-zero exit
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        corrupt = Path(td) / "corrupt_cli"
        corrupt.mkdir()
        (corrupt / "manifest.json").write_text("{not json", encoding="utf-8")
        missing_key = Path(td) / "missing_key_cli"
        save_rv_bundle(b, missing_key)
        m = _read_manifest(missing_key)
        del m["schema_version"]
        _write_manifest(missing_key, m)
        for target in (Path(td) / "nonexistent_bundle_xyz", corrupt):
            proc = subprocess.run(
                [sys.executable, "-m", "python.viz.rv_bundle_saver", "inspect", str(target)],
                cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False,
            )
            assert proc.returncode != 0, f"CLI inspect should fail for {target}"
            assert "Traceback" not in proc.stderr, proc.stderr
            assert "error:" in proc.stderr, proc.stderr


def test_r2_strict_manifest_field_validation_on_load() -> None:
    b = _small_bundle()
    b_nod = _replace(
        b,
        conditioning=ConditioningMaps(
            depth_maps={}, support_masks={}, ego_pose_4x4=b.conditioning.ego_pose_4x4
        ),
    )

    def mutate(fn, bundle=b):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "m"
            save_rv_bundle(bundle, bdir)
            m = _read_manifest(bdir)
            fn(m)
            _write_manifest(bdir, m)
            return load_rv_bundle(bdir)

    def _del(path):
        def f(m):
            cur = m
            for p in path[:-1]:
                cur = cur[p]
            del cur[path[-1]]
        return f

    def _set(path, value):
        def f(m):
            cur = m
            for p in path[:-1]:
                cur = cur[p]
            cur[path[-1]] = value
        return f

    cases = [
        ("null bundle_id", _set(("bundle_id",), None), b),
        ("int clip_id", _set(("clip_id",), 5), b),
        ("missing bundle_id", _del(("bundle_id",)), b),
        ("missing clip_id", _del(("clip_id",)), b),
        ("missing spot_timestamp_s", _del(("spot_timestamp_s",)), b),
        ("bool spot_timestamp_s", _set(("spot_timestamp_s",), True), b),
        ("missing bev_memory", _del(("bev_memory",)), b),
        ("list bev_memory", _set(("bev_memory",), []), b),
        ("missing resolution_m", _del(("bev_memory", "resolution_m")), b),
        ("missing bounds_m", _del(("bev_memory", "bounds_m")), b),
        ("bool bounds_m", _set(("bev_memory", "bounds_m"), [True, 25.0, -10.0, 70.0]), b),
        ("missing cameras", _del(("cameras",)), b),
        ("missing camera name", _del(("cameras", 0, "name")), b),
        ("missing camera width", _del(("cameras", 0, "width")), b_nod),
        ("bool width", _set(("cameras", 0, "width"), True), b_nod),
        ("float height", _set(("cameras", 0, "height"), 24.0), b_nod),
        ("camera entry not object", _set(("cameras", 0), "main"), b),
        ("list extra_meta", _set(("extra_meta",), [1, 2, 3]), b),
        ("null extra_meta", _set(("extra_meta",), None), b),
        ("depth_cameras not list", _set(("depth_cameras",), "main"), b),
        ("array shape not list", _set(("arrays", "points/xyz", "shape"), "16x3"), b),
        ("array dtype not str", _set(("arrays", "points/xyz", "dtype"), 3), b),
        ("coordinate_frame int", _set(("coordinate_frame",), 7), b),
    ]
    for label, fn, bundle in cases:
        _expect(
            BundleError,
            lambda: mutate(fn, bundle),
            f"expected BundleError for malformed manifest: {label}",
        )

    # Missing required arrays referenced by manifest -> BundleError, not KeyError
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "missing_arr"
        save_rv_bundle(b, bdir)
        arrays = _load_npz_arrays(bdir)
        del arrays["points/xyz"]
        _rewrite_npz(bdir, arrays)
        m = _read_manifest(bdir)
        del m["arrays"]["points/xyz"]
        _write_manifest(bdir, m)
        _expect(
            BundleError,
            lambda: load_rv_bundle(bdir),
            "expected BundleError for missing points/xyz",
        )


def test_r2_overflow_safe_extreme_floats() -> None:
    b = _small_bundle(n_cams=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for gp in (
            np.array([1e200, 1e200, 1e200, 0.0]),
            np.array([1e308, -1e308, 1e308, 1.0]),
            np.array([0.0, 0.0, 1.0, 0.0]),
            np.array([1e-5, 0.0, 0.0, 0.0]),
        ):
            bb = _replace(b, conditioning=_replace(b.conditioning, ground_plane=gp))
            _rbs.validate_rv_bundle(bb)
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(
                _replace(
                    b,
                    conditioning=_replace(
                        b.conditioning, ground_plane=np.array([1e-9, 0.0, 0.0, 1.0])
                    ),
                )
            ),
            "expected BundleSchemaError for near-zero ground plane normal",
        )
        for ts in ([-1e308, 0.0, 1.0, 1e308], [0.0, 1.0, 2.0, 1e308], [-1e308, -1e308, -1e308, -1e308]):
            bev = _replace(b.bev_memory, timestamps_s=np.array(ts, dtype=np.float64))
            if ts[0] == ts[-1]:
                _rbs._validate_bev_memory(bev)
            else:
                _expect(
                    BundleSchemaError,
                    lambda: _rbs._validate_bev_memory(bev),
                    f"expected BundleSchemaError for overflowing span {ts}",
                )
        bev_dec = _replace(b.bev_memory, timestamps_s=np.array([1e308, -1e308, 0.0, 1.0], dtype=np.float64))
        _expect(
            BundleSchemaError,
            lambda: _rbs._validate_bev_memory(bev_dec),
            "expected BundleSchemaError for decreasing extreme timestamps",
        )
        _expect(
            BundleSchemaError,
            lambda: trim_bev_memory_to_window(
                _replace(b.bev_memory, timestamps_s=np.array([5.0, 4.0, 6.0, 7.0]))
            ),
            "expected BundleSchemaError for non-monotonic trim input",
        )
        cond = _replace(
            b.conditioning,
            pose_timestamps_s=np.array([1e308, -1e308, 0.0, 1.0, 2.0]),
        )
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, conditioning=cond)),
            "expected BundleSchemaError for decreasing extreme pose timestamps",
        )


def test_r2_max_points_argument_validated() -> None:
    b = _small_bundle()
    for bad in (True, False, -1, 2.5, "10", None):
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(b, max_points=bad),
            f"expected BundleSchemaError for max_points={bad!r}",
        )
        with tempfile.TemporaryDirectory() as td:
            _expect(
                BundleSchemaError,
                lambda: save_rv_bundle(b, Path(td) / "s", max_points=bad),
                f"expected BundleSchemaError for save max_points={bad!r}",
            )
            save_rv_bundle(b, Path(td) / "ok")
            _expect(
                BundleSchemaError,
                lambda: load_rv_bundle(Path(td) / "ok", max_points=bad),
                f"expected BundleSchemaError for load max_points={bad!r}",
            )
    _rbs.validate_rv_bundle(b, max_points=0 + 16)


def test_r2_surviving_mutant_killers() -> None:
    b = _small_bundle()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # M01: pickled object array inside payload.npz rejected (allow_pickle=False)
        bdir = root / "m01"
        save_rv_bundle(b, bdir)
        arrays = _load_npz_arrays(bdir)
        arrays["points/rgb"] = np.full(arrays["points/rgb"].shape, {"a": 1}, dtype=object)
        _rewrite_npz(bdir, arrays)
        exc = _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(bdir),
            "expected BundleIntegrityError for pickled object array",
        )
        assert "allow_pickle=False" in str(exc), str(exc)

        # M04: tampered manifest npz_bytes with matching npz_sha256
        bdir = root / "m04"
        save_rv_bundle(b, bdir)
        m = _read_manifest(bdir)
        m["npz_bytes"] = m["npz_bytes"] + 1
        _write_manifest(bdir, m)
        _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(bdir, verify_checksums=True),
            "expected BundleIntegrityError for tampered manifest npz_bytes",
        )

        # M07: uncompressed_bytes small but sum(arrays[*].nbytes) > cap
        bdir = root / "m07"
        m = save_rv_bundle(b, bdir)
        total = m["uncompressed_bytes"]
        m["uncompressed_bytes"] = 10
        biggest = max(m["arrays"], key=lambda k: m["arrays"][k]["nbytes"])
        m["arrays"][biggest]["nbytes"] = total + 10_000
        _write_manifest(bdir, m)
        _expect(
            BundleSizeCapError,
            lambda: load_rv_bundle(bdir, max_uncompressed_bytes=total + 100),
            "expected BundleSizeCapError when declared array nbytes sum exceeds cap",
        )

        # M08: manifest lies small, zip headers honest, but the FIRST decompressed
        # array (sorted key "bev/ego_poses_4x4") alone exceeds the cap, so the
        # actual-bytes cap must fire before any nbytes-mismatch check.
        bdir = root / "m08"
        bb = _small_bundle(bev_steps=64, bev_dt_s=0.2, bev_hw=(1, 1), n_cams=1)
        m = save_rv_bundle(bb, bdir, compressed=True)
        first_key = sorted(m["arrays"])[0]
        assert first_key == "bev/ego_poses_4x4", first_key
        cap = m["arrays"][first_key]["nbytes"] - 1
        assert sum(v["nbytes"] for v in m["arrays"].values()) > cap
        m["uncompressed_bytes"] = 1
        for k in m["arrays"]:
            m["arrays"][k]["nbytes"] = 1
        _write_manifest(bdir, m)
        exc = _expect(
            BundleSizeCapError,
            lambda: load_rv_bundle(bdir, max_uncompressed_bytes=cap),
            "expected BundleSizeCapError from actual decompressed bytes > cap",
        )
        assert "decompressed bytes" in str(exc), str(exc)

        # M28: missing / extra array key in payload.npz
        for mode in ("missing", "extra"):
            bdir = root / f"m28_{mode}"
            save_rv_bundle(b, bdir)
            arrays = _load_npz_arrays(bdir)
            if mode == "missing":
                arrays.pop("points/rgb")
            else:
                arrays["points/extra"] = np.zeros(3, dtype=np.float32)
            _rewrite_npz(bdir, arrays)
            _expect(
                BundleIntegrityError,
                lambda: load_rv_bundle(bdir),
                f"expected BundleIntegrityError for {mode} array key",
            )

        # M29: manifest shape mismatch (same nbytes)
        bdir = root / "m29"
        save_rv_bundle(b, bdir)
        m = _read_manifest(bdir)
        shp = m["arrays"]["points/xyz"]["shape"]
        assert shp == [16, 3]
        m["arrays"]["points/xyz"]["shape"] = [3, 16]
        _write_manifest(bdir, m)
        _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(bdir),
            "expected BundleIntegrityError for manifest shape mismatch",
        )

        # M30: manifest dtype mismatch (same itemsize => same nbytes & sha)
        bdir = root / "m30"
        save_rv_bundle(b, bdir)
        m = _read_manifest(bdir)
        assert m["arrays"]["points/xyz"]["dtype"] == "float32"
        m["arrays"]["points/xyz"]["dtype"] = "int32"
        _write_manifest(bdir, m)
        _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(bdir),
            "expected BundleIntegrityError for manifest dtype mismatch",
        )

    # M17 / M18: gt_* prefix and *_gt suffix keys
    for key in ("gt_lanes", "lanes_gt", "GT_Lanes", "Lanes_GT"):
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, extra_meta={"nested": {key: 1}})),
            f"expected BundleSchemaError for forbidden GT key {key!r}",
        )

    c0 = b.cameras[0]
    # M20: fx <= 0 and fy <= 0
    for (i, j) in ((0, 0), (1, 1)):
        k = c0.intrinsics.copy()
        k[i, j] = 0.0
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, cameras=(_replace(c0, intrinsics=k),) + b.cameras[1:])),
            f"expected BundleSchemaError for focal length <= 0 at {(i, j)}",
        )
        k[i, j] = -5.0
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, cameras=(_replace(c0, intrinsics=k),) + b.cameras[1:])),
            f"expected BundleSchemaError for negative focal length at {(i, j)}",
        )

    # M21: fov_deg >= 180
    for fov in (180.0, 200.0):
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, cameras=(_replace(c0, fov_deg=fov),) + b.cameras[1:])),
            f"expected BundleSchemaError for fov_deg={fov}",
        )

    # M22: invalid extrinsic_convention
    _expect(
        BundleSchemaError,
        lambda: _rbs.validate_rv_bundle(
            _replace(b, cameras=(_replace(c0, extrinsic_convention="T_world_from_cam"),) + b.cameras[1:])
        ),
        "expected BundleSchemaError for invalid extrinsic_convention",
    )

    # M23: confidence outside [0, 1]
    for bad_val, idx in ((1.5, 0), (-0.1, 1)):
        conf = b.points.confidence.copy()
        conf[idx] = bad_val
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, points=_replace(b.points, confidence=conf))),
            f"expected BundleSchemaError for confidence {bad_val}",
        )

    # M24: n > max_points
    _expect(
        BundleSchemaError,
        lambda: _rbs.validate_rv_bundle(b, max_points=15),
        "expected BundleSchemaError for n > max_points",
    )
    _rbs.validate_rv_bundle(b, max_points=16)

    # M25: unpaired pose trajectory / timestamps
    for kw in ({"pose_trajectory_4x4": None}, {"pose_timestamps_s": None}):
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, conditioning=_replace(b.conditioning, **kw))),
            f"expected BundleSchemaError for unpaired pose trajectory {kw}",
        )

    # M26: non-monotonic pose timestamps
    pts = b.conditioning.pose_timestamps_s.copy()
    pts[3] = pts[2] - 0.25
    _expect(
        BundleSchemaError,
        lambda: _rbs.validate_rv_bundle(
            _replace(b, conditioning=_replace(b.conditioning, pose_timestamps_s=pts))
        ),
        "expected BundleSchemaError for non-monotonic pose_timestamps_s",
    )

    # M32: invalid bounds ordering
    for bounds in ((25.0, -25.0, -10.0, 70.0), (-25.0, 25.0, 70.0, -10.0), (1.0, 1.0, -1.0, 1.0)):
        _expect(
            BundleSchemaError,
            lambda: _rbs.validate_rv_bundle(_replace(b, bev_memory=_replace(b.bev_memory, bounds_m=bounds))),
            f"expected BundleSchemaError for bounds_m={bounds}",
        )

    # M34: duplicate camera names
    _expect(
        BundleSchemaError,
        lambda: _rbs.validate_rv_bundle(_replace(b, cameras=b.cameras + (c0,))),
        "expected BundleSchemaError for duplicate camera names",
    )

    # M35: unknown camera key in support_masks
    sm = dict(b.conditioning.support_masks)
    sm["ghost_cam"] = np.ones((24, 32), dtype=np.bool_)
    _expect(
        BundleSchemaError,
        lambda: _rbs.validate_rv_bundle(
            _replace(b, conditioning=_replace(b.conditioning, support_masks=sm))
        ),
        "expected BundleSchemaError for unknown camera in support_masks",
    )


def test_r2_total_bytes_fixed_point_exact() -> None:
    for n in (0, 16, 5000):
        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td) / "fp"
            m = save_rv_bundle(_small_bundle(n_points=n), bdir, compressed=False)
            on_disk = (bdir / "payload.npz").stat().st_size + (bdir / "manifest.json").stat().st_size
            assert m["total_bytes"] == on_disk, (m["total_bytes"], on_disk)
            assert _read_manifest(bdir)["total_bytes"] == on_disk


# ---------------------------------------------------------------------------
# R3 regression tests (Skeptic 2 R2 fix list: atomic overwrite rollback + R2M02/04/07)
# ---------------------------------------------------------------------------


def _dir_listing(bdir: Path) -> list[str]:
    return sorted(p.name for p in bdir.iterdir())


def test_r3_failed_overwrite_rolls_back_existing_bundle() -> None:
    b_a = _replace(_small_bundle(), bundle_id="bundle_A")
    b_b = _replace(_small_bundle(n_points=40, seed=7), bundle_id="bundle_B")
    real_replace = os.replace

    def failing_manifest_replace(src, dst, *args, **kwargs):
        if Path(dst).name == "manifest.json":
            raise OSError("injected manifest commit failure")
        return real_replace(src, dst, *args, **kwargs)

    real_commit = _rbs._commit_staged_manifest
    real_atomic = _rbs._atomic_write_bytes

    def inject(kind: str):
        if kind == "os.replace":
            os.replace = failing_manifest_replace
        else:
            def boom(*args, **kwargs):
                raise OSError("injected manifest commit failure")
            _rbs._commit_staged_manifest = boom
            _rbs._atomic_write_bytes = boom

    def restore():
        os.replace = real_replace
        _rbs._commit_staged_manifest = real_commit
        _rbs._atomic_write_bytes = real_atomic

    with tempfile.TemporaryDirectory() as td:
        # 1) Existing bundle A must survive a failed overwrite by B.
        bdir = Path(td) / "spot"
        save_rv_bundle(b_a, bdir)
        before = {p.name: p.read_bytes() for p in bdir.iterdir()}
        for kind in ("os.replace", "commit_hook"):
            inject(kind)
            try:
              raised = False
              try:
                  save_rv_bundle(b_b, bdir, overwrite=True)
              except OSError:
                  raised = True
            finally:
              restore()
            assert raised, f"expected injected manifest commit failure ({kind}) to propagate"
            assert _dir_listing(bdir) == ["manifest.json", "payload.npz"], _dir_listing(bdir)
            after = {p.name: p.read_bytes() for p in bdir.iterdir()}
            assert after == before, f"failed overwrite ({kind}) must leave bundle A byte-identical"
            rep = verify_rv_bundle(bdir)
            assert rep["ok"] is True, rep
            _assert_bundles_bit_exact(b_a, load_rv_bundle(bdir))

        # Successful overwrite afterwards still works and leaves no temp/backup files.
        save_rv_bundle(b_b, bdir, overwrite=True)
        assert _dir_listing(bdir) == ["manifest.json", "payload.npz"], _dir_listing(bdir)
        _assert_bundles_bit_exact(b_b, load_rv_bundle(bdir))

        # 2) Fresh directory: failed manifest commit must not leave a lone payload.
        fresh = Path(td) / "fresh"
        inject("os.replace")
        try:
            raised = False
            try:
                save_rv_bundle(b_b, fresh)
            except OSError:
                raised = True
        finally:
            restore()
        assert raised
        assert not fresh.exists() or _dir_listing(fresh) == [], (
            _dir_listing(fresh) if fresh.exists() else None
        )


def _forge_central_sizes_r3(raw: bytes, new_size: int) -> bytes:
    data = bytearray(raw)
    idx = 0
    while True:
        j = data.find(b"PK\x01\x02", idx)
        if j < 0:
            break
        struct.pack_into("<I", data, j + 24, new_size)
        idx = j + 4
    return bytes(data)


def _count_streamed_bytes():
    counter = {"n": 0}
    real_read = zipfile.ZipExtFile.read

    def spy_read(self, n=-1):
        chunk = real_read(self, n)
        counter["n"] += len(chunk)
        return chunk

    return counter, real_read, spy_read


def test_r3_zip_declared_sum_precheck_before_any_decompression() -> None:
    # R2M02: every member declares <= budget, but the declared sizes sum to > budget.
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "sum_bomb"
        save_rv_bundle(_small_bundle(n_cams=8), bdir, compressed=True)
        raw = (bdir / "payload.npz").read_bytes()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            n_members = len(zf.infolist())
        assert n_members >= 4
        cap = 200_000
        budget = cap + 4096 * n_members
        per_member = budget * 3 // 4  # each fits the budget, two or more exceed it
        assert per_member <= budget and 2 * per_member > budget
        (bdir / "payload.npz").write_bytes(_forge_central_sizes_r3(raw, per_member))
        m = _read_manifest(bdir)
        m["uncompressed_bytes"] = 1
        for k in m["arrays"]:
            m["arrays"][k]["nbytes"] = 1
        _write_manifest(bdir, m)

        counter, real_read, spy_read = _count_streamed_bytes()
        zipfile.ZipExtFile.read = spy_read
        try:
            exc = _expect(
                BundleSizeCapError,
                lambda: load_rv_bundle(bdir, verify_checksums=False, max_uncompressed_bytes=cap),
                "expected BundleSizeCapError when declared member sizes sum past the budget",
            )
        finally:
            zipfile.ZipExtFile.read = real_read
        assert "zip members declare" in str(exc), str(exc)
        assert counter["n"] == 0, f"decompressed {counter['n']} B before sum pre-check"


def _rewrite_zip_members(bdir: Path, members: list) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            zf.writestr(name, data)
    (bdir / "payload.npz").write_bytes(buf.getvalue())
    _refresh_npz_integrity(bdir)


def _raw_zip_members(bdir: Path) -> list:
    out = []
    with zipfile.ZipFile(bdir / "payload.npz") as zf:
        for zi in zf.infolist():
            with zf.open(zi) as fh:
                out.append((zi.filename, fh.read()))
    return out


def test_r3_duplicate_zip_member_rejected() -> None:
    # R2M04
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "dup"
        save_rv_bundle(_small_bundle(), bdir)
        members = _raw_zip_members(bdir)
        dup = [m for m in members if m[0] == "points/xyz.npy"]
        assert len(dup) == 1
        import warnings as _warnings

        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", UserWarning)
            _rewrite_zip_members(bdir, members + dup)
        with zipfile.ZipFile(bdir / "payload.npz") as zf:
            names = [zi.filename for zi in zf.infolist()]
        assert names.count("points/xyz.npy") == 2
        exc = _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(bdir),
            "expected BundleIntegrityError for duplicate zip member",
        )
        assert "duplicate member" in str(exc), str(exc)


def test_r3_trailing_bytes_after_npy_rejected() -> None:
    # R2M07
    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "trail"
        save_rv_bundle(_small_bundle(), bdir)
        members = _raw_zip_members(bdir)
        members = [
            (name, data + b"\x00TRAILING" if name == "points/xyz.npy" else data)
            for name, data in members
        ]
        _rewrite_zip_members(bdir, members)
        exc = _expect(
            BundleIntegrityError,
            lambda: load_rv_bundle(bdir),
            "expected BundleIntegrityError for trailing bytes after .npy payload",
        )
        assert "trailing bytes" in str(exc), str(exc)


# ---------------------------------------------------------------------------
# R4 regression tests (Skeptic 2 R3 fix list: backup preserved on failed restore,
# R3M05 dangling-symlink rollback, R3M06 KeyboardInterrupt rollback, R3M09 dir cleanup)
# ---------------------------------------------------------------------------


def _r4_pair():
    b_a = _replace(_small_bundle(seed=1), bundle_id="B1")
    b_b = _replace(_small_bundle(n_points=40, seed=2), bundle_id="B2")
    return b_a, b_b


def test_r4_failed_restore_preserves_backup() -> None:
    b_a, b_b = _r4_pair()
    real_replace = os.replace
    real_atomic = _rbs._atomic_write_bytes

    def fail_restore(src, dst, *args, **kwargs):
        if ".bak." in Path(src).name:
            raise OSError("injected restore failure")
        return real_replace(src, dst, *args, **kwargs)

    def fail_manifest(*args, **kwargs):
        raise OSError("injected manifest commit failure")

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "spot"
        save_rv_bundle(b_a, bdir)
        old_payload = (bdir / "payload.npz").read_bytes()
        os.replace = fail_restore
        _rbs._atomic_write_bytes = fail_manifest
        try:
            exc = None
            try:
                save_rv_bundle(b_b, bdir, overwrite=True)
            except BaseException as e:  # noqa: BLE001
                exc = e
        finally:
            os.replace = real_replace
            _rbs._atomic_write_bytes = real_atomic
        assert exc is not None, "expected failure to propagate"
        backups = sorted(p for p in bdir.iterdir() if ".bak." in p.name)
        assert len(backups) == 1, f"backup of old payload must be preserved: {_dir_listing(bdir)}"
        assert backups[0].read_bytes() == old_payload, "backup must hold the original payload bytes"
        assert str(backups[0]) in str(exc), f"error should name the backup path: {exc}"
        leftovers = [
            p.name for p in bdir.iterdir() if p.name.startswith(".")
        ]
        assert leftovers == [], f"temp files must be cleaned: {leftovers}"


def test_r4_dangling_symlink_payload_rollback() -> None:
    # R3M05
    _b_a, b_b = _r4_pair()
    real_atomic = _rbs._atomic_write_bytes

    def fail_manifest(*args, **kwargs):
        raise OSError("injected manifest commit failure")

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "spot"
        bdir.mkdir()
        (bdir / "payload.npz").symlink_to(Path(td) / "missing_target.npz")
        _rbs._atomic_write_bytes = fail_manifest
        try:
            raised = False
            try:
                save_rv_bundle(b_b, bdir, overwrite=True)
            except OSError:
                raised = True
        finally:
            _rbs._atomic_write_bytes = real_atomic
        assert raised
        link = bdir / "payload.npz"
        assert link.is_symlink(), f"dangling payload symlink must be restored: {_dir_listing(bdir)}"
        assert os.readlink(link) == str(Path(td) / "missing_target.npz")
        assert _dir_listing(bdir) == ["payload.npz"], _dir_listing(bdir)


def test_r4_keyboard_interrupt_rolls_back_overwrite() -> None:
    # R3M06
    b_a, b_b = _r4_pair()
    real_atomic = _rbs._atomic_write_bytes
    real_commit = _rbs._commit_staged_manifest

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt()

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "spot"
        save_rv_bundle(b_a, bdir)
        before = {p.name: p.read_bytes() for p in bdir.iterdir()}
        _rbs._atomic_write_bytes = interrupt
        _rbs._commit_staged_manifest = interrupt
        try:
            raised = False
            try:
                save_rv_bundle(b_b, bdir, overwrite=True)
            except KeyboardInterrupt:
                raised = True
        finally:
            _rbs._atomic_write_bytes = real_atomic
            _rbs._commit_staged_manifest = real_commit
        assert raised, "KeyboardInterrupt must propagate"
        assert {p.name: p.read_bytes() for p in bdir.iterdir()} == before
        _assert_bundles_bit_exact(b_a, load_rv_bundle(bdir))


def test_r4_failed_fresh_save_removes_new_dir() -> None:
    # R3M09
    _b_a, b_b = _r4_pair()
    real_atomic = _rbs._atomic_write_bytes

    def fail_manifest(*args, **kwargs):
        raise OSError("injected manifest commit failure")

    with tempfile.TemporaryDirectory() as td:
        fresh = Path(td) / "fresh_manifest_fail"
        _rbs._atomic_write_bytes = fail_manifest
        try:
            raised = False
            try:
                save_rv_bundle(b_b, fresh)
            except OSError:
                raised = True
        finally:
            _rbs._atomic_write_bytes = real_atomic
        assert raised
        assert not fresh.exists(), "failed fresh save must remove the directory it created"

        cap_dir = Path(td) / "fresh_cap_fail"
        _expect(
            BundleSizeCapError,
            lambda: save_rv_bundle(b_b, cap_dir, max_bundle_bytes=512),
            "expected BundleSizeCapError on tiny on-disk cap",
        )
        assert not cap_dir.exists(), "cap failure on fresh save must remove the directory it created"

        pre = Path(td) / "preexisting_empty"
        pre.mkdir()
        _rbs._atomic_write_bytes = fail_manifest
        try:
            try:
                save_rv_bundle(b_b, pre)
            except OSError:
                pass
        finally:
            _rbs._atomic_write_bytes = real_atomic
        assert pre.is_dir() and _dir_listing(pre) == []


def test_r5_restore_keyboard_interrupt_preserves_backup() -> None:
    # Manifest commit fails, then the rollback restore is interrupted by KeyboardInterrupt.
    b_a, b_b = _r4_pair()
    real_replace = os.replace
    real_atomic = _rbs._atomic_write_bytes

    def interrupt_restore(src, dst, *args, **kwargs):
        if ".bak." in Path(src).name:
            raise KeyboardInterrupt()
        return real_replace(src, dst, *args, **kwargs)

    def fail_manifest(*args, **kwargs):
        raise OSError("injected manifest commit failure")

    with tempfile.TemporaryDirectory() as td:
        bdir = Path(td) / "spot"
        save_rv_bundle(b_a, bdir)
        old_payload = (bdir / "payload.npz").read_bytes()
        os.replace = interrupt_restore
        _rbs._atomic_write_bytes = fail_manifest
        try:
            raised = False
            try:
                save_rv_bundle(b_b, bdir, overwrite=True)
            except KeyboardInterrupt:
                raised = True
        finally:
            os.replace = real_replace
            _rbs._atomic_write_bytes = real_atomic
        assert raised, "KeyboardInterrupt during restore must propagate"
        backups = sorted(p for p in bdir.iterdir() if ".bak." in p.name)
        assert len(backups) == 1, f"backup of old payload must be preserved: {_dir_listing(bdir)}"
        assert backups[0].read_bytes() == old_payload, "backup must hold the original payload bytes"
        leftovers = [p.name for p in bdir.iterdir() if p.name.startswith(".")]
        assert leftovers == [], f"temp files must be cleaned: {leftovers}"


def main() -> int:
    tests = [
        test_lossless_round_trip_compressed_and_uncompressed,
        test_bev_15s_window_and_trim_helper,
        test_size_caps_on_save_and_zip_bomb_protection_on_load,
        test_integrity_tamper_and_path_traversal_rejection,
        test_schema_and_numeric_validation_rejects_bad_inputs,
        test_atomic_overwrite_manifest_inspect_and_cli,
        test_static_isolation_pure_stdlib_numpy,
        test_r2_zip_bomb_lying_manifest_rejected_before_decompression,
        test_r2_zip_bomb_forged_zip_header_bounded_streaming,
        test_r2_actual_decompressed_cap_with_honest_small_manifest,
        test_r2_whitespace_camera_names_rejected,
        test_r2_manifest_parse_hardening,
        test_r2_strict_manifest_field_validation_on_load,
        test_r2_overflow_safe_extreme_floats,
        test_r2_max_points_argument_validated,
        test_r2_surviving_mutant_killers,
        test_r2_total_bytes_fixed_point_exact,
        test_r3_failed_overwrite_rolls_back_existing_bundle,
        test_r3_zip_declared_sum_precheck_before_any_decompression,
        test_r3_duplicate_zip_member_rejected,
        test_r3_trailing_bytes_after_npy_rejected,
        test_r4_failed_restore_preserves_backup,
        test_r4_dangling_symlink_payload_rollback,
        test_r4_keyboard_interrupt_rolls_back_overwrite,
        test_r4_failed_fresh_save_removes_new_dir,
        test_r5_restore_keyboard_interrupt_preserves_backup,
    ]
    for fn in tests:
        fn()
    print(f"test_rv_bundle_saver: {len(tests)}/{len(tests)} OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
