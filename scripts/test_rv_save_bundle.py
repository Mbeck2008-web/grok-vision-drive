#!/usr/bin/env python3
"""B12: offline tests for the opt-in 15 s Reality View bundle producer."""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from python.viz import rv_bundle_producer as P
from python.viz.rv_bundle_saver import load_rv_bundle

CLI = ROOT / "scripts" / "rv_save_bundle.py"
REAL = {
    "clip015": Path(os.environ.get("GVD_RV_CLIP015", "/workspace/rv-preview-run/clips/clip015")),
    "clip_000": Path(os.environ.get("GVD_RV_CLIP000", "/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")),
    "clip_005": Path(os.environ.get("GVD_RV_CLIP005", "/workspace/rv-preview/drift_eval/clip_005_rain_italy/clip005")),
}
H, W = 12, 16
CLASSES = {"0": "unknown", "2": "ASPHALT", "4": "BUILDINGS", "5": "CAR", "9": "GRASS", "21": "SKY", "27": "TRUCK"}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj), encoding="utf-8")


def make_clip(root: Path, n: int = 18, dt: float = 1.0, cars: bool = True, moving: bool = False) -> Path:
    clip = root / "clip"
    clip.mkdir(parents=True)
    cams = []
    for name in ("main", "rear"):
        rear = name == "rear"
        cams.append({
            "id": name, "pos_m": [0.0, 0.0, 1.0],
            "direction": [0.0, -1.0, 0.0] if rear else [0.0, 1.0, 0.0],
            "up": [0.0, 0.0, 1.0], "resolution": [W, H], "fov_v": 60.0,
            "far_m": 300.0, "depth_kind": "planar_z_cm",
            "intrinsics": {"model": "pinhole", "fx": 10.0, "fy": 10.0, "cx": 8.5, "cy": 6.5,
                           "distortion": None},
        })
    write_json(clip / "cameras.json", {"depth_kind": "planar_z_cm", "cameras": cams})
    write_json(clip / "sem_classes.json", {"classes": CLASSES})
    write_json(clip / "collect.json", {"ego": {"model": "sbr"}})
    rows = []
    for i in range(n):
        entries = {}
        for name in (("main", "rear") if i % 2 == 0 or i == n - 1 else ("main",)):
            rgb = np.zeros((H, W, 3), np.uint8)
            rgb[:] = (10, 20, 200)  # BGR
            depth = np.full((H, W), 2000, np.uint16)
            sem = np.full((H, W), 2, np.uint8)
            depth[0, :] = 30005
            sem[0, :] = 21
            depth[1, 0] = 0
            if name == "main":
                # Distinct semantic labels mark time: before any default trailing window is impossible,
                # so use grass at the beginning and buildings near the end.
                if i == 0:
                    sem[2, 15] = 9
                    depth[2, 15] = 700
                if i == 2:
                    sem[3, 15] = 4
                    depth[3, 15] = 800
                if cars and i == 3:
                    sem[4, 3] = 5
                    depth[4, 3] = 600
                if cars and i > 3:
                    sem[4, 3] = 4
                    depth[4, 3] = 300  # occluding wall in front of the remembered car
                if cars and i in (15, 17):
                    sem[5, 12] = 27
                    depth[5, 12] = 500
            for suffix, arr in (("", rgb), ("_depth", depth), ("_sem", sem)):
                rel = f"raw/{name}{suffix}/{i:06d}.png"
                f = clip / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(f), arr)
                entries[name + suffix] = {"file": rel}
        rows.append({
            "i": i, "t": 1000.0 + 2.0 * i * dt, "segment": "s0", "map": "test",
            "ego": {"sim_t": 100.0 + i * dt, "pos": [0.0, (i * 0.5 if moving else 0.0), 0.0],
                    "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]},
            "cams": entries,
        })
    save_rows(clip, rows)
    jbeam = root / "vehicle.jbeam"
    jbeam.write_text((ROOT / "tests/fixtures/vehicles/sbr_refnodes.jbeam").read_text(encoding="utf-8")
                     .replace("-0.33,    -0.92,     0.14", "0.0,     0.0,     0.0"), encoding="utf-8")
    return clip


def save_rows(clip: Path, rows):
    (clip / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read_rows(clip: Path):
    return [json.loads(x) for x in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines()]


def snapshot(t=115.0, **kw):
    d = {
        "schema_version": 2, "t_s": t, "horizon_s": 15.0,
        "track_id": [7], "pos_xyz": [[-10.5, 10.5, 1.0]], "vel_xy": [[0.0, 0.0]],
        "size_lwh": [[2.0, 1.0, 1.5]], "yaw_rad": [1.5707963267948966], "class_id": [5],
        "age_s": [2.0], "visible": [False], "confidence": [0.8],
        "cov_xy": [[[1.0, 0.0], [0.0, 1.0]]], "p_exist": [0.9], "vis_state": [1],
        "mode_probs": [[1.0, 0.0]],
    }
    d.update(kw)
    return d

class Base(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="rv_save_test_")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.clip = make_clip(self.tmp)
        self.out = self.tmp / "out"

    def produce(self, **kw):
        opts = dict(enabled=True, stride=1, voxel_m=0.1, vehicle_jbeam=self.tmp / "vehicle.jbeam")
        opts.update(kw)
        return P.produce_bundle(self.clip, self.out, **opts)

    def load(self, **kw):
        self.produce(**kw)
        return P.load_produced_bundle(self.out)

    def assert_closed(self, pattern=None, **kw):
        with self.assertRaises(P.ProducerError) as cm:
            self.produce(**kw)
        if pattern:
            self.assertRegex(str(cm.exception), pattern)
        self.assertFalse(os.path.lexists(self.out), "failed run left an output")
        leftovers = [p.name for p in self.tmp.iterdir() if p.name.startswith(".rv-save-")]
        self.assertEqual(leftovers, [])

    def edit_rows(self, fn):
        rows = read_rows(self.clip)
        fn(rows)
        save_rows(self.clip, rows)


class TestProducer(Base):
    def test_opt_in_is_strict(self):
        for value in (False, None, 1, "true", "yes"):
            with self.subTest(value=value):
                self.assert_closed("opt-in", enabled=value)
        with self.assertRaises(P.ProducerError):
            P.produce_bundle(self.clip, self.out)
        self.assertFalse(self.out.exists())

    def test_complete_bundle_and_hashes(self):
        summary = self.produce()
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["manifest.json", "payload.npz"])
        m = json.loads((self.out / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(m["schema_version"], 1)
        payload = (self.out / "payload.npz").read_bytes()
        self.assertIn(hashlib.sha256(payload).hexdigest(), json.dumps(m))
        b = load_rv_bundle(self.out)
        self.assertEqual(b.clip_id, "clip")
        self.assertEqual(b.spot_timestamp_s, 115.0)
        self.assertEqual([c.name for c in b.cameras], ["main", "rear"])
        for c in ("main", "rear"):
            self.assertEqual(b.conditioning.depth_maps[c].shape, (H, W))
            self.assertEqual(b.conditioning.support_masks[c].shape, (H, W))
            d = b.conditioning.depth_maps[c]
            self.assertEqual(float(d[6, 8]), 20.0)
            self.assertEqual(float(d[0, 0]), 0.0)
            self.assertTrue(bool(b.conditioning.support_masks[c][6, 8]))
            self.assertFalse(bool(b.conditioning.support_masks[c][0, 0]))
            self.assertFalse(bool(b.conditioning.support_masks[c][1, 0]))
        pts = b.points
        n = len(pts.xyz)
        self.assertGreater(n, 0)
        for arr in (pts.rgb, pts.confidence, pts.semantics, pts.timestamps_s):
            self.assertEqual(len(arr), n)
        self.assertNotIn(21, pts.semantics.tolist())
        self.assertTrue(np.all(pts.rgb == np.array([200, 20, 10], np.uint8)))
        self.assertEqual(summary["point_count"], n)
        self.assertEqual(summary["duration_s"], 15.0)
        self.assertEqual(b.bev_memory.channel_names, P.BEV_CHANNELS)
        self.assertEqual(b.bev_memory.window_s, 15.0)
        self.assertTrue(b.extra_meta["offline_only"])

        expected = [100.0 + i for i in range(16)]
        np.testing.assert_array_equal(b.bev_memory.timestamps_s, expected)
        np.testing.assert_array_equal(b.conditioning.pose_timestamps_s, expected)
        self.assertEqual(len(b.conditioning.pose_trajectory_4x4), 16)
        self.assertEqual(len(b.bev_memory.ego_poses_4x4), 16)
        self.assertTrue(np.all(np.diff(b.bev_memory.timestamps_s) > 0))
        self.assertGreaterEqual(float(pts.timestamps_s.min()), 100.0)
        self.assertLessEqual(float(pts.timestamps_s.max()), 115.0)
        # The observation from exactly 15 s before the spot is retained.
        self.assertIn(9, pts.semantics.tolist())
        self.assertEqual(b.extra_meta["camera_timestamps_s"]["main"], 115.0)
        self.assertEqual(b.extra_meta["camera_timestamps_s"]["rear"], 114.0)

    def test_geometry_and_vehicle_offset(self):
        b = self.load()
        xyz = b.points.xyz
        self.assertTrue(np.any(np.all(np.isclose(xyz, [0.0, 20.0, 1.0], atol=1e-4), axis=1)))
        self.assertTrue(np.any(np.all(np.isclose(xyz, [0.0, -20.0, 1.0], atol=1e-4), axis=1)))
        # Pixel to the right and below center maps to +X and -Z.
        right_down = np.array([(9.5 - 8.5) / 10 * 20, 20.0, 1.0 - (7.5 - 6.5) / 10 * 20])
        self.assertTrue(np.any(np.all(np.isclose(xyz, right_down, atol=1e-4), axis=1)))
        shutil.rmtree(self.out)
        b2 = self.load(vehicle_jbeam=None)
        pose = b2.conditioning.ego_pose_4x4
        np.testing.assert_allclose(pose[:3, 3], [-0.33, -0.92, -0.14], atol=1e-6)
        np.testing.assert_allclose(b2.points.xyz, b.points.xyz, atol=1e-5)

    def test_motion_compensation(self):
        shutil.rmtree(self.clip)
        self.clip = make_clip(self.tmp, moving=True, cars=False)
        rows = read_rows(self.clip)
        # Rotate the whole world: ego faces world -X, ego right is world +Y.
        for i, r in enumerate(rows):
            r["ego"]["pos"] = [-0.5 * i, 0.0, 0.0]
            r["ego"]["dir"] = [-1.0, 0.0, 0.0]
        save_rows(self.clip, rows)
        b = self.load()
        # The unique early point: pixel (15, 2), depth 7 m, at time 0.
        x = (15.5 - 8.5) / 10 * 7
        z = 1.0 - (2.5 - 6.5) / 10 * 7
        grass = b.points.xyz[b.points.semantics == 9]
        self.assertEqual(len(grass), 1)
        np.testing.assert_allclose(grass[0], [x, 7.0 - 7.5, z], atol=1e-4)
        world = b.conditioning.ego_pose_4x4 @ np.append(grass[0].astype(np.float64), 1.0)
        np.testing.assert_allclose(world[:3], [-7.0, x, z], atol=1e-4)

    def test_window_excludes_past_and_future(self):
        self.edit_rows(lambda rows: rows[1]["cams"]["main_depth"].update(file="raw/missing_outside.png"))
        b = self.load(at_s=17.0)
        self.assertEqual(b.spot_timestamp_s, 117.0)
        np.testing.assert_array_equal(b.bev_memory.timestamps_s, [100.0 + i for i in range(2, 18)])
        self.assertNotIn(9, b.points.semantics.tolist())
        self.assertGreaterEqual(float(b.points.timestamps_s.min()), 102.0)

    def test_no_future_frames_used(self):
        def corrupt_future(rows):
            rows[16]["cams"]["main_depth"]["file"] = "raw/missing_future.png"
        self.edit_rows(corrupt_future)
        b = self.load(at_s=15.5)
        self.assertEqual(b.spot_timestamp_s, 115.0)
        self.assertLessEqual(float(b.points.timestamps_s.max()), 115.0)

    def test_memory_retention_boundary(self):
        mem = P.StaticWorldMemory(voxel_m=0.5, max_points=100)
        def arr(n, v):
            return np.full((n, 3), v, np.float64)
        mem.add(np.array([[1.0, 1, 1], [2.0, 1, 1]]), np.zeros((2, 3), np.uint8),
                np.array([2, 2], np.int32), 10.0)
        mem.add(np.array([[3.0, 1, 1]]), np.full((1, 3), 255, np.uint8), np.array([4], np.int32), 20.0)
        mem.expire(20.0)
        self.assertEqual(len(mem), 3)
        mem.expire(25.0)
        self.assertEqual(len(mem), 3)
        mem.expire(25.0001)
        self.assertEqual(len(mem), 1)

        # Newest observation of the same voxel wins.
        mem.add(np.array([[3.1, 1, 1]]), np.zeros((1, 3), np.uint8), np.array([9], np.int32), 26.0)
        data = mem.arrays()
        self.assertEqual(len(data[0]), 1)
        self.assertEqual(int(data[2][0]), 9)
        self.assertEqual(float(data[3][0]), 26.0)

    def test_memory_keeps_exact_boundary_while_expiring_older(self):
        mem = P.StaticWorldMemory(voxel_m=0.5, max_points=100)
        for t in (10.0, 11.0, 12.0):
            mem.add(np.array([[t, 1.0, 1.0]]), np.zeros((1, 3), np.uint8),
                    np.array([2], np.int32), t)
            mem.arrays()
        mem.expire(26.0)
        np.testing.assert_array_equal(mem.arrays()[3], [11.0, 12.0])

    def test_hidden_objects_only_in_bev(self):
        b = self.load()
        sem = b.points.semantics
        self.assertNotIn(5, sem.tolist())
        self.assertIn(27, sem.tolist())  # currently visible truck remains
        g = b.bev_memory.grid
        vis = P.BEV_CHANNELS.index("visible_objects")
        hid = P.BEV_CHANNELS.index("hidden_objects")
        x = (3.5 - 8.5) / 10 * 6
        ix = int(np.floor((x - P.BEV_BOUNDS[0]) / P.BEV_RESOLUTION_M))
        iy = int(np.floor((6.0 - P.BEV_BOUNDS[2]) / P.BEV_RESOLUTION_M))
        self.assertGreater(float(g[3, vis, iy, ix]), 0.0)
        self.assertEqual(float(g[3, hid, iy, ix]), 0.0)
        self.assertGreater(float(g[4, hid, iy, ix]), 0.0)
        self.assertGreater(float(g[15, hid, iy, ix]), 0.0)
        self.assertEqual(float(g[15, vis, iy, ix]), 0.0)
        depth = b.conditioning.depth_maps["main"]
        self.assertEqual(float(depth[4, 3]), 3.0)

    def test_seen_through_object_is_dropped(self):
        def change(rows):
            for i in range(4, 18):
                f = self.clip / rows[i]["cams"]["main_depth"]["file"]
                d = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
                d[4, 3] = 2000
                cv2.imwrite(str(f), d)
        self.edit_rows(change)
        b = self.load()
        hid = P.BEV_CHANNELS.index("hidden_objects")
        self.assertEqual(float(b.bev_memory.grid[4:, hid].max()), 0.0)

    def test_batched_depth_recording(self):
        # Recorder cadence: RGB every tick, depth and semantics every other tick.
        shutil.rmtree(self.clip)
        self.clip = make_clip(self.tmp, n=34, dt=0.5, cars=False)

        def thin(rows):
            for i, r in enumerate(rows):
                if i % 2 == 1:
                    for name in ("main", "rear"):
                        r["cams"].pop(name + "_depth", None)
                        r["cams"].pop(name + "_sem", None)
                    if "rear" not in r["cams"]:
                        continue
        self.edit_rows(thin)
        b = self.load(stride=2, cameras=("main",))
        self.assertEqual(b.spot_timestamp_s, 115.0)
        self.assertEqual(b.conditioning.pose_timestamps_s[0], 100.0)
        self.assertEqual(len(b.conditioning.pose_trajectory_4x4), 31)
        np.testing.assert_array_equal(b.bev_memory.timestamps_s, [100.0 + i for i in range(16)])

    def test_round_trip_and_deterministic(self):
        first = self.produce()
        second_dir = self.tmp / "out2"
        P.produce_bundle(self.clip, second_dir, enabled=True, stride=1, voxel_m=0.1,
                         vehicle_jbeam=self.tmp / "vehicle.jbeam")
        b1 = P.load_produced_bundle(self.out)
        b2 = P.load_produced_bundle(second_dir)
        for name in ("xyz", "rgb", "confidence", "semantics", "timestamps_s"):
            np.testing.assert_array_equal(getattr(b1.points, name), getattr(b2.points, name))
        np.testing.assert_array_equal(b1.bev_memory.grid, b2.bev_memory.grid)
        self.assertEqual(b1.extra_meta, b2.extra_meta)
        m1 = json.loads((self.out / "manifest.json").read_text())
        m2 = json.loads((second_dir / "manifest.json").read_text())
        self.assertEqual(m1["arrays"], m2["arrays"])
        self.assertEqual(first["payload_sha256"], hashlib.sha256((self.out / "payload.npz").read_bytes()).hexdigest())
        np.testing.assert_array_equal(np.sort(b1.points.timestamps_s), b1.points.timestamps_s)

    def test_existing_output_is_not_overwritten(self):
        self.produce()
        before = (self.out / "payload.npz").read_bytes()
        with self.assertRaisesRegex(P.ProducerError, "already exists"):
            self.produce()
        self.assertEqual((self.out / "payload.npz").read_bytes(), before)
        with self.assertRaisesRegex(P.ProducerError, "inside"):
            P.produce_bundle(self.clip, self.clip / "bundle", enabled=True,
                             vehicle_jbeam=self.tmp / "vehicle.jbeam")

    def test_tampered_bundle_rejected(self):
        self.produce()
        p = self.out / "payload.npz"
        data = bytearray(p.read_bytes())
        data[len(data) // 2] ^= 0xFF
        p.write_bytes(bytes(data))
        with self.assertRaises(P.ProducerError):
            P.load_produced_bundle(self.out)

    def test_point_cap_retains_whole_window(self):
        b = self.load(max_points=120)
        self.assertLessEqual(len(b.points.xyz), 120)
        self.assertGreater(len(b.points.xyz), 0)
        self.assertEqual(b.extra_meta["point_count"], len(b.points.xyz))
        self.assertGreater(b.extra_meta["thinning_events"], 0)
        # Temporal spread is preserved rather than evicting the oldest history.
        self.assertLess(float(b.points.timestamps_s.min()), 108.0)

    def test_adapter_adds_only_bev(self):
        base = self.load()
        shutil.rmtree(self.out)
        adapted = self.load(bev_snapshots=[snapshot()])
        np.testing.assert_array_equal(base.points.xyz, adapted.points.xyz)
        np.testing.assert_array_equal(base.points.semantics, adapted.points.semantics)
        for c in base.conditioning.depth_maps:
            np.testing.assert_array_equal(base.conditioning.depth_maps[c], adapted.conditioning.depth_maps[c])
            np.testing.assert_array_equal(base.conditioning.support_masks[c], adapted.conditioning.support_masks[c])
        hid = P.BEV_CHANNELS.index("hidden_objects")
        ix = int(np.floor((-10.5 - P.BEV_BOUNDS[0]) / P.BEV_RESOLUTION_M))
        iy = int(np.floor((10.5 - P.BEV_BOUNDS[2]) / P.BEV_RESOLUTION_M))
        self.assertEqual(float(base.bev_memory.grid[-1, hid, iy, ix]), 0.0)
        self.assertAlmostEqual(float(adapted.bev_memory.grid[-1, hid, iy, ix]), 0.8, places=3)
        np.testing.assert_array_equal(base.bev_memory.grid[:-1], adapted.bev_memory.grid[:-1])

    def test_adapter_expired_and_invalid(self):
        base = self.load()
        shutil.rmtree(self.out)
        expired = self.load(bev_snapshots=[snapshot(age_s=[15.1])])
        np.testing.assert_array_equal(base.bev_memory.grid, expired.bev_memory.grid)
        shutil.rmtree(self.out)
        bad = [
            snapshot(schema_version=1),
            snapshot(t=116.0),
            snapshot(t=99.0),
            snapshot(confidence=[float("nan")]),
            snapshot(pos_xyz=[[1.0, 2.0]]),
            snapshot(confidence=[]),
        ]
        for s in bad:
            with self.subTest(s=s):
                self.assert_closed("snapshot", bev_snapshots=[s])
        self.assert_closed("snapshot", bev_snapshots=[snapshot(t=114.0), snapshot(t=113.0)])


class TestFailClosed(Base):
    def test_short_clip(self):
        self.edit_rows(lambda rows: rows.__delitem__(slice(15, None)))
        for r in range(15):
            pass
        self.assert_closed("clip is shorter than 15 s")

    def test_too_early_and_invalid_spot(self):
        self.assert_closed("15", at_s=14.0)
        self.assert_closed(at_s=100.0)
        self.assert_closed(at_s=-1.0)
        self.assert_closed(at_s=float("nan"))
        self.assert_closed(at_s=True)

    def test_missing_metadata(self):
        for name in ("state.jsonl", "cameras.json", "sem_classes.json", "collect.json"):
            with self.subTest(name=name):
                p = self.clip / name
                data = p.read_bytes()
                p.unlink()
                try:
                    self.assert_closed()
                finally:
                    p.write_bytes(data)

    def test_missing_stream_and_file(self):
        rows = read_rows(self.clip)
        for key in ("main", "main_depth", "main_sem", "rear_depth"):
            with self.subTest(key=key):
                p = self.clip / rows[5 if key != "rear_depth" else 4]["cams"][key]["file"]
                data = p.read_bytes()
                p.unlink()
                try:
                    self.assert_closed("missing")
                finally:
                    p.write_bytes(data)
        def no_depth(rs):
            for r in rs:
                for k in list(r["cams"]):
                    if k.endswith("_depth") or k.endswith("_sem"):
                        del r["cams"][k]
        self.edit_rows(no_depth)
        self.assert_closed("depth")

    def test_unpaired_stream(self):
        self.edit_rows(lambda rows: rows[4]["cams"].pop("main_sem"))
        self.assert_closed("main_sem")

    def test_png_checksum_corruption(self):
        rows = read_rows(self.clip)
        p = self.clip / rows[6]["cams"]["main"]["file"]
        data = bytearray(p.read_bytes())
        # Flip the CRC of the IHDR chunk; the remainder is a complete PNG.
        data[29] ^= 0x01
        p.write_bytes(bytes(data))
        self.assert_closed("PNG checksum")

    def test_side_camera_without_depth(self):
        def change(rows):
            for r in rows:
                r["cams"].pop("rear_depth", None)
                r["cams"].pop("rear_sem", None)
        self.edit_rows(change)
        self.assert_closed("rear")
        b = self.load(cameras=("main",))
        self.assertEqual([c.name for c in b.cameras], ["main"])

    def test_corrupt_images(self):
        rows = read_rows(self.clip)
        cases = [("main", "garbage"), ("main_depth", "truncated"), ("main_sem", "shape"),
                 ("main_depth", "dtype"), ("main_sem", "label"), ("main", "truncated")]
        for key, kind in cases:
            with self.subTest(key=key, kind=kind):
                p = self.clip / rows[6]["cams"][key]["file"]
                data = p.read_bytes()
                try:
                    if kind == "garbage":
                        p.write_bytes(b"not an image")
                    elif kind == "truncated":
                        p.write_bytes(data[:-20])
                    elif kind == "shape":
                        cv2.imwrite(str(p), np.zeros((3, 3), np.uint8))
                    elif kind == "dtype":
                        cv2.imwrite(str(p), np.zeros((H, W), np.uint8))
                    elif kind == "label":
                        cv2.imwrite(str(p), np.full((H, W), 99, np.uint8))
                    self.assert_closed()
                finally:
                    p.write_bytes(data)

    def test_bad_timestamps_poses_and_segments(self):
        def dup(rs): rs[5]["ego"]["sim_t"] = rs[4]["ego"]["sim_t"]
        def nan(rs): rs[5]["ego"]["sim_t"] = float("nan")
        def missing(rs): del rs[5]["ego"]["sim_t"]
        def pose(rs): rs[5]["ego"]["dir"] = [0.0, 0.0, 0.0]
        def seg(rs):
            for r in rs[8:]:
                r["segment"] = "s1"
        changes = [dup, nan, missing, pose, seg]
        original = (self.clip / "state.jsonl").read_bytes()
        for fn in changes:
            with self.subTest(fn=fn.__name__):
                (self.clip / "state.jsonl").write_bytes(original)
                self.edit_rows(fn)
                self.assert_closed()
        (self.clip / "state.jsonl").write_bytes(original)
        # A backwards timestamp outside the selected window still invalidates the recording.
        self.edit_rows(lambda rs: rs[0]["ego"].update(sim_t=101.5))
        self.assert_closed("strictly increasing", at_s=17.0)
        (self.clip / "state.jsonl").write_bytes(original + b"{broken\n")
        self.assert_closed()

    def test_gap_rejected(self):
        def gap(rows):
            del rows[5:8]
            for i, r in enumerate(rows):
                r["i"] = i
        self.edit_rows(gap)
        # First default spot after the gap may move later; request an explicit spot spanning it.
        self.assert_closed("gap", at_s=17.0)

    def test_unsafe_path(self):
        outside = self.tmp / "outside.png"
        shutil.copy(self.clip / "raw/main/000004.png", outside)
        for bad in ("../outside.png", str(outside), "C:\\outside.png"):
            with self.subTest(bad=bad):
                self.edit_rows(lambda rows: rows[4]["cams"]["main"].update(file=bad))
                self.assert_closed("unsafe")

    def test_empty_geometry(self):
        for p in (self.clip / "raw").glob("*_depth/*.png"):
            cv2.imwrite(str(p), np.zeros((H, W), np.uint16))
        self.assert_closed("no usable")

    def test_save_failure_cleans_up(self):
        with mock.patch.object(P, "save_rv_bundle", side_effect=OSError("disk full")):
            self.assert_closed("disk full")
        self.assert_closed(max_bundle_bytes=100)

    def test_invalid_options(self):
        for kw in ({"stride": 0}, {"stride": True}, {"voxel_m": 0}, {"max_points": 0},
                   {"max_points": 500001}, {"cameras": ()}, {"cameras": ("unknown",)},
                   {"cameras": ("main", "main")}):
            with self.subTest(kw=kw):
                self.assert_closed(**kw)


class TestFailClosedBranches(Base):
    def test_metadata_rejection_branches(self):
        def edit_json(name, fn):
            p = self.clip / name
            d = json.loads(p.read_text(encoding="utf-8"))
            fn(d)
            write_json(p, d)

        cases = [
            ("cameras.json", lambda d: d.update(depth_kind="radial"), "unsupported depth_kind"),
            ("cameras.json", lambda d: d["cameras"].append(dict(d["cameras"][0])), "duplicate camera"),
            ("cameras.json", lambda d: d["cameras"][0].pop("intrinsics"), "only pinhole"),
            ("cameras.json", lambda d: d["cameras"][0]["intrinsics"].update(distortion=[0.1]), "distorted"),
            ("sem_classes.json", lambda d: d.update(classes={}), "missing classes"),
            ("collect.json", lambda d: d["ego"].update(model="../sbr"), "invalid ego model"),
        ]
        for name, fn, pattern in cases:
            with self.subTest(pattern=pattern):
                p = self.clip / name
                original = p.read_bytes()
                try:
                    edit_json(name, fn)
                    self.assert_closed(pattern)
                finally:
                    p.write_bytes(original)

        state = self.clip / "state.jsonl"
        original = state.read_bytes()
        try:
            self.edit_rows(lambda rs: rs[4].update(i=40))
            self.assert_closed("non-contiguous frame index")
            self.state_restore(original)
            self.edit_rows(lambda rs: [r.update(segment="other") for r in rs[7:]])
            self.assert_closed("crosses a recording segment")
            self.state_restore(original)
            state.write_text("", encoding="utf-8")
            self.assert_closed("contains no frames")
        finally:
            state.write_bytes(original)

    def state_restore(self, data):
        (self.clip / "state.jsonl").write_bytes(data)

    def test_frame_specific_rejection_branches(self):
        original = (self.clip / "state.jsonl").read_bytes()
        try:
            self.edit_rows(lambda rs: rs[5]["cams"]["main"].update(pos_m=[0.5, 0.0, 1.0]))
            self.assert_closed("calibration pos_m changed")
            (self.clip / "state.jsonl").write_bytes(original)

            self.edit_rows(lambda rs: rs[5]["cams"].pop("main_depth"))
            self.assert_closed("frame 5: missing required stream main_depth")
            (self.clip / "state.jsonl").write_bytes(original)

            def stale(rs):
                for i in range(11, 18):
                    for suffix in ("", "_depth", "_sem"):
                        rs[i]["cams"].pop("rear" + suffix, None)
            self.edit_rows(stale)
            self.assert_closed("camera rear: latest depth is stale")
        finally:
            (self.clip / "state.jsonl").write_bytes(original)

        p = self.clip / "raw/main_sem/000006.png"
        arr = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        arr[5, 5] = 99
        cv2.imwrite(str(p), arr)
        self.assert_closed("unknown semantic class ids")

    def test_entire_stream_absent_is_reported(self):
        for suffix, label in (("_depth", "depth"), ("_sem", "semantic")):
            d = self.clip / ("raw/rear" + suffix)
            moved = self.tmp / ("moved" + suffix)
            d.rename(moved)
            try:
                self.assert_closed(f"missing required {label} stream for camera rear")
            finally:
                moved.rename(d)

    def test_loaded_bundle_semantic_checks(self):
        from dataclasses import replace
        b = self.load()

        def changed_meta(**kw):
            m = dict(b.extra_meta)
            m.update(kw)
            return replace(b, extra_meta=m)

        def bad_points(delta_index, value):
            ts = b.points.timestamps_s.copy()
            ts[delta_index] = value
            return replace(b, points=replace(b.points, timestamps_s=ts))

        depth = dict(b.conditioning.depth_maps)
        depth.pop("rear")
        support = dict(b.conditioning.support_masks)
        support.pop("rear")
        cases = [
            (changed_meta(producer="other"), "not created by"),
            (changed_meta(window_start_s=99.0), "does not describe a 15 s window"),
            (changed_meta(point_count=len(b.points.xyz) + 1), "point count does not match"),
            (replace(b, conditioning=replace(b.conditioning, depth_maps=depth)), "missing camera depth"),
            (replace(b, conditioning=replace(b.conditioning, support_masks=support)), "missing camera depth"),
            (bad_points(0, 99.5), "point timestamps are outside"),
            (bad_points(-1, 115.5), "point timestamps are outside"),
            (replace(b, points=replace(b.points, rgb=None)), "point attributes are incomplete"),
        ]
        P.check_complete(b)
        for bundle, pattern in cases:
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(P.ProducerError, pattern):
                    P.check_complete(bundle)


class TestAtomicPublish(Base):
    def test_destination_appears_only_after_verification(self):
        real_save = P.save_rv_bundle
        real_load = P.load_produced_bundle
        real_rename = os.rename
        seen = []

        def save(bundle, dest, **kw):
            dest = Path(dest)
            self.assertFalse(self.out.exists())
            self.assertNotEqual(dest, self.out)
            self.assertEqual(dest.parent.parent, self.out.parent)
            seen.append("save")
            return real_save(bundle, dest, **kw)

        def load(dest):
            self.assertFalse(self.out.exists())
            seen.append("verify")
            return real_load(dest)

        def rename(src, dst):
            self.assertEqual(seen, ["save", "verify"])
            self.assertEqual(sorted(p.name for p in Path(src).iterdir()), ["manifest.json", "payload.npz"])
            seen.append("rename")
            return real_rename(src, dst)

        with mock.patch.object(P, "save_rv_bundle", side_effect=save), \
             mock.patch.object(P, "load_produced_bundle", side_effect=load), \
             mock.patch.object(P.os, "rename", side_effect=rename):
            self.produce()
        self.assertEqual(seen, ["save", "verify", "rename"])
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.startswith(".rv-save-")], [])

    def test_publish_failures_leave_nothing(self):
        from dataclasses import replace
        real_save = P.save_rv_bundle
        real_load = P.load_produced_bundle

        def partial_save(bundle, dest, **kw):
            dest = Path(dest)
            dest.mkdir(parents=True)
            (dest / "payload.npz").write_bytes(b"partial")
            raise OSError("partial write")

        def corrupt_after_save(bundle, dest, **kw):
            result = real_save(bundle, dest, **kw)
            (Path(dest) / "payload.npz").write_bytes(b"corrupt")
            return result

        def fewer_points(dest):
            b = real_load(dest)
            p = b.points
            return replace(b, points=replace(p, xyz=p.xyz[:-1]))

        def interrupted(*args, **kw):
            raise KeyboardInterrupt()

        cases = [
            ("save_rv_bundle", partial_save, P.ProducerError, "partial write"),
            ("save_rv_bundle", corrupt_after_save, P.ProducerError, "cannot load bundle"),
            ("load_produced_bundle", fewer_points, P.ProducerError, "point count changed on reload"),
            ("rename", interrupted, KeyboardInterrupt, None),
        ]
        for target, fn, exc, pattern in cases:
            with self.subTest(target=target, fn=fn.__name__):
                obj = P.os if target == "rename" else P
                with mock.patch.object(obj, target, side_effect=fn):
                    with self.assertRaises(exc) as cm:
                        self.produce()
                if pattern:
                    self.assertIn(pattern, str(cm.exception))
                self.assertFalse(os.path.lexists(self.out))
                self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.startswith(".rv-save-")], [])

    def test_nested_output_cleanup_and_concurrent_destination(self):
        nested = self.tmp / "new_parent" / "deeper" / "bundle"
        with mock.patch.object(P.os, "rename", side_effect=OSError("rename failed")):
            with self.assertRaisesRegex(P.ProducerError, "rename failed"):
                P.produce_bundle(self.clip, nested, enabled=True, stride=2,
                                 vehicle_jbeam=self.tmp / "vehicle.jbeam")
        self.assertFalse((self.tmp / "new_parent").exists())

        real_load = P.load_produced_bundle
        def race(dest):
            b = real_load(dest)
            self.out.mkdir()
            (self.out / "keep.txt").write_text("existing", encoding="utf-8")
            return b
        with mock.patch.object(P, "load_produced_bundle", side_effect=race):
            with self.assertRaisesRegex(P.ProducerError, "already exists"):
                self.produce()
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["keep.txt"])
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.startswith(".rv-save-")], [])


class TestWindowAndCapBoundaries(Base):
    def test_exact_inclusive_window_at_both_ends(self):
        # Request exactly 16 s: [1, 16]. The shortest complete clip is 16 frames at 1 Hz.
        b = self.load(at_s=16.0, cameras=("main",))
        np.testing.assert_array_equal(b.conditioning.pose_timestamps_s, [101.0 + i for i in range(16)])
        self.assertEqual(b.extra_meta["first_frame_index"], 1)
        self.assertEqual(b.extra_meta["spot_frame_index"], 16)
        np.testing.assert_array_equal(b.bev_memory.timestamps_s[[0, -1]], [101.0, 116.0])
        shutil.rmtree(self.out)

        self.edit_rows(lambda rows: rows.__delitem__(slice(16, None)))
        b = self.load(cameras=("main",), at_s=15.0)
        self.assertEqual(b.spot_timestamp_s, 115.0)
        self.assertEqual(b.extra_meta["first_frame_index"], 0)
        self.assertEqual(b.extra_meta["state_frame_count"], 16)
        self.assertIn(100.0, b.points.timestamps_s.tolist())
        self.assertIn(115.0, b.points.timestamps_s.tolist())
        shutil.rmtree(self.out)

        # A clip one millisecond shorter than 15 s is rejected.
        def shorten(rows):
            rows[-1]["ego"]["sim_t"] = 114.999
        self.edit_rows(shorten)
        self.assert_closed("clip is shorter than 15 s")

    def test_explicit_spot_just_before_fifteen_seconds(self):
        self.assert_closed("less than 15 s", at_s=14.999)
        self.edit_rows(lambda rows: rows[15]["ego"].update(sim_t=115.0))
        b = self.load(at_s=15.0, cameras=("main",))
        self.assertEqual(b.spot_timestamp_s, 115.0)

    def test_default_cap_is_200000(self):
        import inspect
        self.assertEqual(inspect.signature(P.produce_bundle).parameters["max_points"].default, 200_000)
        seen = []
        real_init = P.StaticWorldMemory.__init__

        def init(mem, *args, **kw):
            real_init(mem, *args, **kw)
            seen.append(mem.max_points)

        with mock.patch.object(P.StaticWorldMemory, "__init__", init):
            result = P.produce_bundle(self.clip, self.out, enabled=True, stride=2,
                                      vehicle_jbeam=self.tmp / "vehicle.jbeam")
        self.assertEqual(seen, [200_000, 200_000])
        self.assertEqual(P.load_produced_bundle(self.out).extra_meta["max_points"], 200_000)
        self.assertGreater(result["point_count"], 0)

        # Drive the default-size memory beyond 200,000 points without decoding a large clip.
        mem = P.StaticWorldMemory(voxel_m=1.0)
        count = 0
        for batch in range(6):
            idx = np.arange(count, count + 60_000)
            count += 60_000
            xyz = np.stack([idx % 1000, idx // 1000, np.zeros(len(idx))], axis=1).astype(np.float64)
            mem.add(xyz, np.zeros((len(idx), 3), np.uint8), np.full(len(idx), 2, np.int32), float(batch))
            self.assertLessEqual(len(mem), 250_000)
        data = mem.arrays()
        self.assertLessEqual(len(data[0]), 250_000)
        self.assertGreater(mem.thinning_events, 0)
        self.assertEqual(float(data[3].min()), 0.0)
        self.assertEqual(float(data[3].max()), 5.0)

    def test_thinning_is_uniform_and_preserves_exact_cap(self):
        np.testing.assert_array_equal(P._thin(10, 10), np.arange(10))
        np.testing.assert_array_equal(P._thin(1001, 11), np.arange(0, 1001, 100))
        np.testing.assert_array_equal(P._thin(101, 1), [100])

        b = self.load(cameras=("main",))
        n = len(b.points.xyz)
        self.assertEqual(b.extra_meta["thinning_events"], 0)
        shutil.rmtree(self.out)
        exact = self.load(cameras=("main",), max_points=n)
        np.testing.assert_array_equal(exact.points.xyz, b.points.xyz)
        self.assertEqual(exact.extra_meta["thinning_events"], 0)
        shutil.rmtree(self.out)

        # These caps trigger only the final thinning pass. Expected indices are evenly spaced.
        for cap in (n - 1, 160):
            with self.subTest(cap=cap):
                thinned = self.load(cameras=("main",), max_points=cap)
                self.assertEqual(thinned.extra_meta["thinning_events"], 1)
                idx = [int(i * (n - 1) / (cap - 1)) for i in range(cap)]
                self.assertEqual(len(thinned.points.xyz), cap)
                np.testing.assert_array_equal(thinned.points.xyz, b.points.xyz[idx])
                np.testing.assert_array_equal(thinned.points.timestamps_s, b.points.timestamps_s[idx])
                np.testing.assert_array_equal(thinned.points.semantics, b.points.semantics[idx])
                shutil.rmtree(self.out)

        for cap in (1, 2, 40, 100):
            with self.subTest(cap=cap):
                thinned = self.load(max_points=cap)
                self.assertGreater(len(thinned.points.xyz), 0)
                self.assertLessEqual(len(thinned.points.xyz), cap)
                shutil.rmtree(self.out)


class TestConditioningWork(Base):
    def test_full_resolution_body_mask_only_for_latest_camera_frames(self):
        expected = {}
        for name, frame in (("main", 17), ("rear", 16)):
            dp = self.clip / f"raw/{name}_depth/{frame:06d}.png"
            sp = self.clip / f"raw/{name}_sem/{frame:06d}.png"
            depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
            sem = cv2.imread(str(sp), cv2.IMREAD_UNCHANGED)
            depth[6, 8] = 100   # inside the ego body
            depth[6, 15] = 200  # nearby point outside the ego body
            depth[8, 8] = 600
            sem[8, 8] = 5
            cv2.imwrite(str(dp), depth)
            cv2.imwrite(str(sp), sem)

            def remove(rows):
                for suffix in ("", "_depth", "_sem"):
                    rows[17]["cams"].pop("rear" + suffix, None)
            self.edit_rows(remove)

            z = depth.astype(np.float32) / np.float32(100)
            z[(depth == 0) | (depth >= 30000)] = 0
            support = (z > 0) & (sem != 21)
            support[6, 8] = False
            if frame != 17:
                support[8, 8] = False
            expected[name] = (np.where(support, z, np.float32(0)).astype(np.float32), support)

        with mock.patch.object(P, "_full_body_mask", wraps=P._full_body_mask) as full:
            b = self.load(at_s=17.0, stride=2)
        self.assertEqual([c.args[0].name for c in full.call_args_list], ["rear", "main"])
        for name, (depth, support) in expected.items():
            np.testing.assert_array_equal(b.conditioning.support_masks[name], support)
            np.testing.assert_array_equal(b.conditioning.depth_maps[name], depth)


class TestReviewRegressions(Base):
    def test_s06_reload_rejects_mismatched_manifest_checksum(self):
        self.produce()
        path = self.out / "manifest.json"
        original = path.read_bytes()
        payload = (self.out / "payload.npz").read_bytes()
        m = json.loads(original.decode("utf-8"))
        actual = hashlib.sha256(payload).hexdigest()
        self.assertEqual(m["npz_sha256"], actual)
        P.load_produced_bundle(self.out)
        m["npz_sha256"] = ("0" if actual[0] != "0" else "1") + actual[1:]
        write_json(path, m)
        with self.assertRaisesRegex(P.ProducerError, "payload SHA-256 mismatch"):
            P.load_produced_bundle(self.out)
        self.assertEqual((self.out / "payload.npz").read_bytes(), payload)
        path.write_bytes(original)
        P.load_produced_bundle(self.out)

    def test_s07_map_change_within_one_segment_is_rejected(self):
        def change(rows):
            for r in rows:
                r["map"] = "map_a" if r["i"] < 8 else "map_b"
        self.edit_rows(change)
        self.assertEqual({r["segment"] for r in read_rows(self.clip)}, {"s0"})
        self.assert_closed("crosses a recording segment or map boundary")
        # The same map throughout the window is valid and is recorded.
        self.edit_rows(lambda rows: [r.update(map="map_a") for r in rows])
        b = self.load()
        self.assertEqual(b.extra_meta["map"], "map_a")

    def test_s23_cli_default_point_cap_is_200000(self):
        import contextlib
        import importlib.util
        import io
        spec = importlib.util.spec_from_file_location("rv_save_bundle_cli_under_test", CLI)
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        args = ["--enable", "--clip", str(self.clip), "--out", str(self.out),
                "--stride", "2", "--vehicle-jbeam", str(self.tmp / "vehicle.jbeam")]
        real = P.produce_bundle
        with mock.patch.object(P, "produce_bundle", wraps=real) as produce, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(args), 0)
        self.assertEqual(produce.call_count, 1)
        self.assertEqual(produce.call_args.kwargs["max_points"], 200000)
        self.assertEqual(P.load_produced_bundle(self.out).extra_meta["max_points"], 200000)

    def test_s31_camera_with_exactly_one_observation_is_saved(self):
        def single(rows):
            for r in rows:
                if r["i"] != 14:
                    for suffix in ("", "_depth", "_sem"):
                        r["cams"].pop("rear" + suffix, None)
        self.edit_rows(single)
        depth_path = self.clip / "raw/rear_depth/000014.png"
        sem_path = self.clip / "raw/rear_sem/000014.png"
        depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        sem = cv2.imread(str(sem_path), cv2.IMREAD_UNCHANGED)
        depth[6, 8] = 900
        sem[6, 8] = 2
        depth[7, 8] = 700
        sem[7, 8] = 5  # stale dynamic object is omitted from the saved conditioning map
        self.assertTrue(cv2.imwrite(str(depth_path), depth))
        self.assertTrue(cv2.imwrite(str(sem_path), sem))

        for stride in (1, 2):
            with self.subTest(stride=stride):
                b = self.load(at_s=15.0, stride=stride)
                self.assertIn("rear", [c.name for c in b.cameras])
                self.assertEqual(b.extra_meta["camera_frame_counts"]["rear"], 1)
                self.assertEqual(b.extra_meta["camera_timestamps_s"]["rear"], 114.0)
                support = (depth > 0) & (depth < 30000) & (sem != 21) & (sem != 5)
                expected = np.where(support, depth.astype(np.float32) / np.float32(100),
                                    np.float32(0)).astype(np.float32)
                self.assertTrue(support.any())
                np.testing.assert_array_equal(b.conditioning.support_masks["rear"], support)
                np.testing.assert_array_equal(b.conditioning.depth_maps["rear"], expected)
                shutil.rmtree(self.out)

    def test_s03_nonfinite_literals_in_unused_input_fields_are_rejected(self):
        # One literal per subtest; insert text directly so each is a JSON literal.
        for name in ("cameras.json", "sem_classes.json", "collect.json", "state.jsonl"):
            path = self.clip / name
            original = path.read_bytes()
            for literal in ("NaN", "Infinity", "-Infinity"):
                with self.subTest(file=name, literal=literal):
                    try:
                        lines = original.decode("utf-8").splitlines()
                        index = 5 if name == "state.jsonl" else 0
                        self.assertTrue(lines[index].startswith("{"))
                        lines[index] = '{"unused_field": ' + literal + ", " + lines[index][1:]
                        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                        self.assert_closed("non-finite JSON value " + literal)
                    finally:
                        path.write_bytes(original)

    def test_mask_selection_matches_computing_every_observation(self):
        import types

        # Include near pixels inside and outside the ego body, plus stale and current cars.
        for name, frame in (("rear", 14), ("rear", 16), ("main", 16), ("main", 17)):
            dp = self.clip / f"raw/{name}_depth/{frame:06d}.png"
            sp = self.clip / f"raw/{name}_sem/{frame:06d}.png"
            depth = cv2.imread(str(dp), cv2.IMREAD_UNCHANGED)
            sem = cv2.imread(str(sp), cv2.IMREAD_UNCHANGED)
            depth[6, 8] = 100
            depth[6, 15] = 200
            depth[8, 8] = 600
            sem[8, 8] = 5
            depth[9, 8] = 1000 + frame
            self.assertTrue(cv2.imwrite(str(dp), depth))
            self.assertTrue(cv2.imwrite(str(sp), sem))

        def remove(rows):
            for suffix in ("", "_depth", "_sem"):
                rows[17]["cams"].pop("rear" + suffix, None)
        self.edit_rows(remove)

        # Reference implementation: the same producer, computing conditioning for every frame.
        source_path = Path(P.__file__)
        source = source_path.read_text(encoding="utf-8")
        condition = "if latest_camera_frame[name] == j:"
        self.assertEqual(source.count(condition), 1)
        reference = types.ModuleType("rv_bundle_producer_all_masks")
        reference.__file__ = str(source_path)
        exec(compile(source.replace(condition, "if True:"), str(source_path), "exec"),
             reference.__dict__)
        sys.modules[reference.__name__] = reference
        self.addCleanup(sys.modules.pop, reference.__name__, None)

        rows = read_rows(self.clip)
        for stride in (2, 1):
            with self.subTest(stride=stride):
                opt_out = self.tmp / f"optimized_{stride}"
                ref_out = self.tmp / f"reference_{stride}"
                decoded = []
                built = []
                real_read = P._read_camera
                real_mask = P._full_body_mask

                def read(clip, entries, cam, row):
                    decoded.append((cam.name, row))
                    return real_read(clip, entries, cam, row)

                def mask(cam, depth):
                    built.append((cam.name, decoded[-1][1]))
                    self.assertEqual(cam.name, decoded[-1][0])
                    return real_mask(cam, depth)

                opts = dict(enabled=True, at_s=17.0, stride=stride, voxel_m=0.1,
                            vehicle_jbeam=self.tmp / "vehicle.jbeam")
                with mock.patch.object(P, "_read_camera", side_effect=read), \
                     mock.patch.object(P, "_full_body_mask", side_effect=mask):
                    optimized = P.produce_bundle(self.clip, opt_out, **opts)
                with mock.patch.object(reference, "_full_body_mask",
                                       wraps=reference._full_body_mask) as all_masks:
                    full = reference.produce_bundle(self.clip, ref_out, **opts)

                observations = [
                    (name, r["i"]) for r in rows if 2 <= r["i"] <= 17
                    for name in P.RIG if name + "_depth" in r["cams"]
                ]
                self.assertEqual(decoded, observations)
                if stride == 1:
                    self.assertEqual(built, [])
                    self.assertEqual(all_masks.call_count, 0)
                else:
                    # Only the final observation of each camera is saved.
                    self.assertEqual(built, [("rear", 16), ("main", 17)])
                    self.assertEqual(all_masks.call_count, len(observations))
                    self.assertGreater(all_masks.call_count, len(built))

                a = (opt_out / "payload.npz").read_bytes()
                b = (ref_out / "payload.npz").read_bytes()
                self.assertEqual(hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest())
                self.assertEqual(optimized["payload_sha256"], full["payload_sha256"])
                ma = json.loads((opt_out / "manifest.json").read_text(encoding="utf-8"))
                mb = json.loads((ref_out / "manifest.json").read_text(encoding="utf-8"))
                ma.pop("created_utc", None)
                mb.pop("created_utc", None)
                self.assertEqual(ma, mb)


class TestCliAndIsolation(Base):
    def run_cli(self, *args):
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env["PYTHONIOENCODING"] = "cp1252"
        return subprocess.run([sys.executable, str(CLI), *map(str, args)], cwd=str(self.tmp),
                              env=env, capture_output=True, text=True, encoding="cp1252", timeout=120)

    def test_cli(self):
        common = ["--clip", self.clip, "--out", self.out, "--stride", "2",
                  "--vehicle-jbeam", self.tmp / "vehicle.jbeam"]
        r = self.run_cli(*common)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertFalse(self.out.exists())
        r = self.run_cli(*common, "--enable")
        self.assertEqual(r.returncode, 0, r.stderr)
        info = json.loads(r.stdout)
        self.assertEqual(info["status"], "saved")
        r = self.run_cli("--verify", self.out, "--enable")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["point_count"], info["point_count"])

    def test_cli_error_is_ascii(self):
        r = self.run_cli("--clip", self.tmp / "missing_\u80fd\u2603", "--out", self.out, "--enable")
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("Traceback", r.stderr)
        r.stderr.encode("ascii")
        r = self.run_cli("--clip", self.tmp / ("missing_" + chr(0x2603)), "--out", self.out, "--enable")
        self.assertEqual(r.returncode, 2)
        self.assertNotIn("Traceback", r.stderr)
        r.stderr.encode("ascii")

    def test_offline_imports(self):
        tree = ast.parse((ROOT / "python/viz/rv_bundle_producer.py").read_text(encoding="utf-8"))
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods.add(node.module)
        local = {m for m in mods if m.startswith("python")}
        self.assertEqual(local, {"python.viz.rv_bundle_saver", "python.debug.vehicle_origin"})
        for m in mods:
            self.assertNotIn(m.split(".")[0], {"torch", "beamngpy", "ultralytics"})
        for rel in ("python/run_vision.py", "python/control/actuate.py", "python/control/engage_io.py",
                    "python/perception/cipv.py", "python/perception/pipeline.py"):
            self.assertNotIn("rv_bundle_producer", (ROOT / rel).read_text(encoding="utf-8", errors="replace"))


_REAL_WORKER = r"""
import hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import numpy as np
from python.viz import rv_bundle_producer as P

clip, out = sys.argv[2], Path(sys.argv[3])
t0 = time.perf_counter()
try:
    summary = P.produce_bundle(clip, out, enabled=True)
except P.ProducerError as exc:
    print(json.dumps({"error": str(exc), "exists": out.exists(), "peak_rss_mib": P.peak_rss_mib(),
                      "wall_s": time.perf_counter() - t0}, ensure_ascii=True))
    sys.exit(0)
b = P.load_produced_bundle(out)
m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
ts = b.bev_memory.timestamps_s
hid = P.BEV_CHANNELS.index("hidden_objects")
print(json.dumps({
    "duration_s": float(b.spot_timestamp_s - b.extra_meta["window_start_s"]),
    "observed_span_s": float(ts[-1] - ts[0]),
    "state_frames": int(len(b.conditioning.pose_timestamps_s)),
    "bev_frames": int(len(ts)),
    "point_count": int(len(b.points.xyz)),
    "manifest_point_count": int(b.extra_meta["point_count"]),
    "saved_point_count": int(summary["point_count"]),
    "cameras": [c.name for c in b.cameras],
    "depth_cameras": sorted(b.conditioning.depth_maps),
    "support_cameras": sorted(b.conditioning.support_masks),
    "bev_channels": list(b.bev_memory.channel_names),
    "hidden_bev_cells": int(np.count_nonzero(b.bev_memory.grid[:, hid])),
    "first_point_age_s": float(b.spot_timestamp_s - b.points.timestamps_s.min()),
    "last_point_age_s": float(b.spot_timestamp_s - b.points.timestamps_s.max()),
    "monotonic": bool(np.all(np.diff(ts) > 0) and np.all(np.diff(b.points.timestamps_s) >= 0)),
    "payload_sha256": hashlib.sha256((out / "payload.npz").read_bytes()).hexdigest(),
    "saved_payload_sha256": summary["payload_sha256"],
    "disk_bytes": sum(p.stat().st_size for p in out.iterdir()),
    "warnings": b.extra_meta["warnings"],
    "wall_s": time.perf_counter() - t0,
    "peak_rss_mib": P.peak_rss_mib(),
}, ensure_ascii=True))
"""


def run_real(name: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="rv_save_real_") as td:
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        r = subprocess.run(
            [sys.executable, "-c", _REAL_WORKER, str(ROOT), str(REAL[name]), str(Path(td) / "bundle")],
            cwd=td, env=env, capture_output=True, text=True, timeout=600,  # >3x the measured clip015 wall time under heavy shared-machine load
        )
        if r.returncode != 0:
            raise AssertionError(f"{name} worker failed ({r.returncode}): {r.stdout}\n{r.stderr}")
        return json.loads(r.stdout)


class TestRealClips(unittest.TestCase):
    def check_saved(self, name):
        if not REAL[name].is_dir():
            self.skipTest(f"local real clip {name} is not present")
        r = run_real(name)
        self.assertNotIn("error", r, r.get("error"))
        self.assertEqual(r["duration_s"], 15.0)
        self.assertGreater(r["observed_span_s"], 13.5)
        self.assertLessEqual(r["observed_span_s"], 15.0 + 1e-6)
        self.assertGreater(r["point_count"], 0)
        self.assertEqual(r["point_count"], r["manifest_point_count"])
        self.assertEqual(r["point_count"], r["saved_point_count"])
        self.assertEqual(r["payload_sha256"], r["saved_payload_sha256"])
        self.assertTrue(r["monotonic"])
        self.assertLessEqual(r["first_point_age_s"], 15.0 + 1e-6)
        self.assertGreaterEqual(r["last_point_age_s"], -1e-6)
        self.assertEqual(r["cameras"], sorted(r["cameras"], key=P.RIG.index))
        self.assertEqual(sorted(r["cameras"]), r["depth_cameras"])
        self.assertEqual(sorted(r["cameras"]), r["support_cameras"])
        self.assertEqual(r["bev_channels"], list(P.BEV_CHANNELS))
        if r["peak_rss_mib"] is not None:
            self.assertLess(r["peak_rss_mib"], 2048)

    def test_real_clip015(self):
        self.check_saved("clip015")

    def test_real_clip_000(self):
        self.check_saved("clip_000")

    def test_real_clip_005_missing_depth_fails_closed(self):
        if not REAL["clip_005"].is_dir():
            self.skipTest("local real clip clip_005 is not present")
        clip = REAL["clip_005"]
        has_depth = False
        with (clip / "state.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    e = json.loads(line).get("cams", {}).get("main_depth")
                    if isinstance(e, dict) and (clip / e["file"]).is_file():
                        has_depth = True
                        break
        if has_depth:
            self.check_saved("clip_005")
            return
        r = run_real("clip_005")
        self.assertIn("error", r)
        self.assertIn("depth", r["error"])
        self.assertFalse(r["exists"])


def main() -> int:
    global _skip_real
    args = sys.argv[1:]
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    if args:
        suite = unittest.defaultTestLoader.loadTestsFromNames(args, sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1, stream=sys.stdout).run(suite)
    print("test_rv_save_bundle: %d run, %d failed, %d errors, %d skipped" % (
        result.testsRun, len(result.failures), len(result.errors), len(result.skipped)))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
