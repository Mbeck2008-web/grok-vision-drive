#!/usr/bin/env python3
"""``visible_keys`` only builds the ray samples that can land in the grid box.

The set of cells it returns must equal the dense reference (every ray sampled
at every step up to its depth hit, then the in-box filter): same keys, same
dtype, for the rig cameras at their own pose, for cameras moved far outside
the box, rays along the box faces, and sky / invalid pixels.
"""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from python.perception.occ_geometry import DEFAULT_GRID, rig_cams  # noqa: E402
from python.train.occ_labels import FAR_FRAC  # noqa: E402
from python.train.occ_map_labels import visible_keys  # noqa: E402
from python.perception.occ_geometry import backproject  # noqa: E402

CFG = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))


def reference(planes, cams, grid=DEFAULT_GRID, stride=4):
    """The dense formulation: a rays x n_max block, masked, then keys_of."""
    out = []
    step = float(grid.voxel_m) * 0.5
    for cid, (depth_cm, _sem) in planes.items():
        cam = cams[cid]
        d = np.asarray(depth_cm, dtype=np.float64)[::stride, ::stride] / 100.0
        vs, us = np.mgrid[0:depth_cm.shape[0]:stride, 0:depth_cm.shape[1]:stride]
        vs, us, d = vs.ravel(), us.ravel(), d.ravel()
        ok = d > 0.0
        d = np.where(d >= FAR_FRAC * cam.far_m, cam.far_m, d)
        hit = backproject(cam, d[ok], us[ok], vs[ok])
        o = np.asarray(cam.pos, dtype=np.float64)
        vec = hit - o
        dist = np.linalg.norm(vec, axis=1)
        unit = vec / np.maximum(dist, 1e-9)[:, None]
        n_max = int(np.ceil(dist.max() / step)) + 1 if dist.size else 0
        for c0 in range(0, unit.shape[0], 2048):
            u, dd = unit[c0:c0 + 2048], dist[c0:c0 + 2048]
            ts = np.arange(n_max) * step
            m = ts[None, :] <= dd[:, None] + step * 0.5
            pts = o + u[:, None, :] * np.minimum(ts[None, :], dd[:, None])[..., None]
            k = grid.keys_of(pts[m])
            out.append(np.unique(k[k >= 0]))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def _same(planes, cams, stride, what):
    want = reference(planes, cams, stride=stride)
    got = visible_keys(planes, cams, stride=stride)
    assert got.dtype == want.dtype and np.array_equal(got, want), f"{what} stride {stride}: {got.size} vs {want.size} keys"
    return want.size


def check_equivalent() -> None:
    cams = {c.cam_id: c.scaled(48) for c in rig_cams(CFG) if c.cam_id in ("main", "wide")}
    rng = np.random.default_rng(3)
    n_cases = n_keys = 0
    for case in range(10):
        planes, moved = {}, {}
        for cid, cam in cams.items():
            far = 40000.0 if case % 3 else 3000.0
            depth = (rng.random((cam.height, cam.width)) * far).astype(np.float32)
            depth[rng.random(depth.shape) < 0.1] = 0.0            # invalid pixels
            depth[rng.random(depth.shape) < 0.1] = 1.0e6          # sky / far plane
            planes[cid] = (depth, None)
            off = np.zeros(3) if case == 0 else rng.uniform(-45.0, 45.0, 3) * np.array([1.0, 1.0, 0.1])
            pos = np.asarray(cam.pos) + off
            if case % 4 == 1:                                      # on a lattice, so rays can run along box faces
                pos = np.round(pos)
            moved[cid] = dataclasses.replace(cam, pos=tuple(float(v) for v in pos))
        for stride in (1, 3):
            n_keys += _same(planes, moved, stride, f"case {case}")
            n_cases += 1
    assert n_keys > 0
    none = {"main": (np.zeros((cams["main"].height, cams["main"].width), np.float32), None)}
    assert visible_keys(none, cams).size == 0 and reference(none, cams).size == 0
    print(f"visible_keys == dense reference on {n_cases} random scenes ({n_keys} keys) and an all-invalid frame OK")


def main() -> None:
    check_equivalent()
    print("test_occ_visible_keys: all OK")


if __name__ == "__main__":
    main()
