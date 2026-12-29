"""Perception/collect perf + dead-code audit checks (gvd/perf-perception-collect).

* ``observed_mask`` (python/perception/occ_geometry.py) now marches rays in
  chunks of ``RAY_CHUNK``. Every case here compares it byte for byte with the
  pre-change implementation from origin/main 95254d6, kept below as
  ``_reference_observed_mask``.
* ``level_session._yaw_quat`` and the unused ``field`` import in
  ``perception/track.py`` were removed; the public surface must be unchanged.

Deterministic: no timing assertions. Runs under pytest or the stdlib runner in
scripts/test_perf_perception_collect.py.
"""
from __future__ import annotations

import ast
import importlib
import sys
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.perception import occ_geometry as G  # noqa: E402
from python.perception.occ_geometry import OccGrid, PinholeCam  # noqa: E402


# --- origin/main 95254d6 observed_mask, verbatim (reference) -----------------
def _reference_observed_mask(pts: np.ndarray, cams: Sequence[PinholeCam], occl: np.ndarray, grid: OccGrid,
                             chunk: int = 1024) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    obs = np.zeros(pts.shape[0], bool)
    v = float(grid.voxel_m)
    occl = np.asarray(occl, np.int64)
    occl = occl[occl >= 0]
    nx, ny, nz = grid.shape
    occ3d = None
    if occl.size:
        c = grid.cell_of_key(occl)
        inb = ((c[:, 0] >= 0) & (c[:, 0] < nx) & (c[:, 1] >= 0) & (c[:, 1] < ny) &
               (c[:, 2] >= 0) & (c[:, 2] < nz))
        if inb.any():
            occ3d = np.zeros((nx, ny, nz), dtype=bool)
            cc = c[inb]
            occ3d[cc[:, 0], cc[:, 1], cc[:, 2]] = True
    lo = np.array([grid.x_min, grid.y_min, grid.z_min], dtype=np.float64)
    inv = 1.0 / v
    _ = chunk  # kept for call-site compatibility
    BS = 32
    for cam in cams:
        _, _, ok = G.project(cam, pts)
        idx = np.flatnonzero(ok & ~obs)
        if not idx.size:
            continue
        o = np.asarray(cam.pos, np.float64)
        if occ3d is None:
            obs[idx] = True
            continue
        vec = pts[idx] - o
        dist = np.linalg.norm(vec, axis=1)
        unit = vec / np.maximum(dist, 1e-9)[:, None]
        span = dist - v
        dmax = float(dist.max()) if dist.size else 0.0
        ts_all = np.arange(0.0, dmax, v * 0.5) if dmax > 0 else np.zeros(0)
        blocked = np.zeros(idx.size, bool)
        ox, oy, oz = o
        for k0 in range(0, ts_all.size, BS):
            ts = ts_all[k0:k0 + BS]
            active = (~blocked) & (span > ts[0])
            if not active.any():
                break
            x = ox + unit[active, 0:1] * ts
            y = oy + unit[active, 1:2] * ts
            z = oz + unit[active, 2:3] * ts
            t_ok = ts[None, :] < span[active, None]
            ix = np.floor((x - lo[0]) * inv).astype(np.int64)
            iy = np.floor((y - lo[1]) * inv).astype(np.int64)
            iz = np.floor((z - lo[2]) * inv).astype(np.int64)
            inb = ((ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz) & t_ok)
            hit = np.zeros(t_ok.shape, dtype=bool)
            if inb.any():
                hit[inb] = occ3d[ix[inb], iy[inb], iz[inb]]
            blocked[active] |= hit.any(axis=1)
        obs[idx[~blocked]] = True
    return obs


def _cam(cid: str, pos, yaw_deg: float, pitch_deg: float = -5.0, w: int = 160, h: int = 120,
         fov: float = 60.0, near: float = 0.1, far: float = 120.0) -> PinholeCam:
    y = np.radians(yaw_deg)
    p = np.radians(pitch_deg)
    fwd = np.array([np.sin(y) * np.cos(p), np.cos(y) * np.cos(p), np.sin(p)])
    right = np.array([np.cos(y), -np.sin(y), 0.0])
    up = np.cross(right, fwd)
    up = up / np.linalg.norm(up)
    return PinholeCam(cid, tuple(float(c) for c in pos), tuple(right), tuple(up), tuple(fwd), w, h, fov, near, far)


CAMS = [
    _cam("main", (0.0, 1.6, 1.4), 0.0),
    _cam("wide", (-0.1, 1.6, 1.4), 0.0, -12.0, fov=90.0),
    _cam("pillarL", (-0.9, 1.0, 1.3), -78.0),
    _cam("pillarR", (0.9, 1.0, 1.3), 78.0),
    _cam("rear", (0.0, -2.0, 1.4), 180.0),
]

SMALL = OccGrid(x_min=-12.8, x_max=12.8, y_min=-12.8, y_max=25.6, z_min=-2.0, z_max=4.4, voxel_m=0.4)


def _scene(grid: OccGrid, seed: int, n_obj: int = 400):
    rng = np.random.default_rng(seed)
    nx, ny, nz = grid.shape
    ground = np.array([(ix * ny + iy) * nz + 4 for ix in range(nx) for iy in range(ny)], np.int64)
    wall = np.array([(int(nx * 0.5) * ny + iy) * nz + iz for iy in range(ny) for iz in range(5, min(nz, 14))], np.int64)
    obj = rng.choice(nx * ny * nz, min(n_obj, nx * ny * nz), replace=False)
    return np.unique(np.concatenate([ground, wall, obj]))


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _check(pts, cams, occl, grid, **kw) -> np.ndarray:
    with warnings.catch_warnings(record=True) as wref:
        warnings.simplefilter("always")
        ref = _reference_observed_mask(pts, cams, occl, grid, **kw)
        nref = len(wref)
    with warnings.catch_warnings(record=True) as wnew:
        warnings.simplefilter("always")
        got = G.observed_mask(pts, cams, occl, grid, **kw)
        nnew = len(wnew)
    assert _same(ref, got), (np.asarray(pts).shape, int(np.count_nonzero(ref != got)))
    assert nref == nnew, (nref, nnew)
    return got


def _all_centers(grid: OccGrid) -> np.ndarray:
    nx, ny, nz = grid.shape
    return grid.centers_of_keys(np.arange(nx * ny * nz))


def test_matches_main_on_full_small_grid_and_subsets():
    occl = _scene(SMALL, 1)
    full = _all_centers(SMALL)
    got = _check(full, CAMS, occl, SMALL)
    assert 0 < int(got.sum()) < got.size  # mixed observed / unobserved
    for stride in (3, 11):
        _check(full[::stride], CAMS, occl, SMALL)


def test_matches_main_across_chunk_boundaries():
    occl = _scene(SMALL, 2)
    full = _all_centers(SMALL)
    rng = np.random.default_rng(5)
    chunk = 4096
    for n in (chunk - 1, chunk, chunk + 1, 2 * chunk, 2 * chunk + 1, 3 * chunk + 7):
        sel = rng.choice(full.shape[0], n, replace=True)
        _check(full[sel], CAMS, occl, SMALL)


def test_matches_main_when_one_camera_sees_chunk_multiple_plus_one():
    """Per-camera ray count == k * RAY_CHUNK + 1 exercises the last partial chunk."""
    grid = G.DEFAULT_GRID
    occl = _scene(grid, 15, 3000)
    full = _all_centers(grid)
    cam = CAMS[1]
    vis = full[G.project(cam, full)[2]]
    seen = _reference_observed_mask(vis, [cam], occl, grid)
    assert seen.any() and (~seen).any()
    # Observed rays first, so a dropped tail ray of a k*RAY_CHUNK+1 block changes the output.
    order = np.concatenate([np.flatnonzero(seen), np.flatnonzero(~seen)])
    vis = vis[order]  # observed rays first, so indices 4096 and 8192 are observed
    assert vis.shape[0] > 8193 and bool(seen[order][8192])
    for n in (4097, 8193):
        got = _check(vis[:n], [cam], occl, grid)
        assert int(G.project(cam, vis[:n])[2].sum()) == n
        assert bool(got[-1])


def test_chunked_result_is_independent_of_ray_order():
    occl = _scene(SMALL, 3)
    full = _all_centers(SMALL)
    rng = np.random.default_rng(9)
    sel = rng.choice(full.shape[0], 9000, replace=False)
    perm = rng.permutation(sel.size)
    a = _check(full[sel], CAMS, occl, SMALL)
    b = _check(full[sel][perm], CAMS, occl, SMALL)
    back = np.empty_like(b)
    back[perm] = b
    assert _same(a, back)


def test_matches_main_on_default_grid_large():
    grid = G.DEFAULT_GRID
    occl = _scene(grid, 4, 3000)
    full = _all_centers(grid)
    _check(full[::4], CAMS, occl, grid)


def test_matches_main_with_coarse_and_fine_grids():
    for grid in (SMALL.coarse(2), OccGrid(x_min=-12.8, x_max=12.8, y_min=-12.8, y_max=25.6, z_min=-2.0, z_max=4.4, voxel_m=0.2)):
        occl = _scene(grid, 6, 1500)
        full = _all_centers(grid)
        _check(full[:: max(1, full.shape[0] // 9000)], CAMS, occl, grid)


def test_empty_single_and_no_camera_inputs():
    occl = _scene(SMALL, 7)
    full = _all_centers(SMALL)
    out = _check(np.zeros((0, 3)), CAMS, occl, SMALL)
    assert out.shape == (0,) and out.dtype == bool
    _check(full[[123]], CAMS, occl, SMALL)
    out = _check(full[::5], [], occl, SMALL)
    assert not out.any()
    _check(full[::5].tolist(), CAMS, occl, SMALL)


def test_occluder_edge_cases():
    full = _all_centers(SMALL)
    nx, ny, nz = SMALL.shape
    _check(full[::3], CAMS, np.zeros(0, np.int64), SMALL)
    _check(full[::3], CAMS, np.array([-1, -9]), SMALL)
    _check(full[::3], CAMS, np.array([nx * ny * nz + 3, -2, 5]), SMALL)
    out = _check(full[::3], CAMS, np.zeros(0, np.int64), SMALL)
    assert out.any()


def test_points_at_camera_positions_and_degenerate_rays():
    occl = _scene(SMALL, 8)
    at_cams = np.array([c.pos for c in CAMS], float)
    _check(at_cams, CAMS, occl, SMALL)
    _check(np.repeat(at_cams[:1], 5000, axis=0), CAMS, occl, SMALL)


def test_nan_inf_points_match_main_including_warnings():
    occl = _scene(SMALL, 10)
    pts = _all_centers(SMALL)[::2].copy()
    pts[::5, 0] = np.nan
    pts[1::7, 1] = np.inf
    pts[2::9, 2] = -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _check(pts, CAMS, occl, SMALL)


def test_far_points_and_random_points_match_main():
    occl = _scene(SMALL, 11)
    rng = np.random.default_rng(12)
    _check(rng.uniform(-200.0, 200.0, (6000, 3)), CAMS, occl, SMALL)
    _check(rng.uniform(-15.0, 30.0, (6000, 3)), CAMS[:2], occl, SMALL)


def test_sample_exactly_at_span_is_not_tested_strict_less_than():
    """Pin ``t_ok = ts < span``: a sample with ``ts == span`` (exactly one voxel
    before the point) is the "last voxel before the point" and is not tested.

    Axis-aligned ray from a camera at (0, 0, 1) along +Y, so distances are exact.
    Points sit at ``dist`` where ``span = dist - v`` equals a sample step, and the
    only occluder is the cell that boundary sample lands in. With ``<=`` those
    points would be reported blocked.
    """
    grid = SMALL
    v = float(grid.voxel_m)
    cam = _cam("axis", (0.0, 0.0, 1.0), 0.0, 0.0, w=160, h=120, fov=90.0, near=0.1, far=120.0)
    o = np.asarray(cam.pos, np.float64)
    lo = np.array([grid.x_min, grid.y_min, grid.z_min], dtype=np.float64)
    pts, keys, boundary_only = [], [], 0
    for ky in range(4, 60):
        p = np.array([0.0, ky * v / 2.0, 1.0])
        dist = float(np.linalg.norm(p - o))
        span = dist - v
        if span <= 0.0:
            continue
        ts = np.arange(0.0, dist, v * 0.5)
        tie = np.flatnonzero(ts == span)
        if tie.size != 1:
            continue
        t = float(ts[tie[0]])
        q = o + (p - o) / dist * t
        cell = np.floor((q - lo) / v).astype(np.int64)
        # the boundary sample's cell must not be hit by any earlier sample
        earlier = [np.floor((o + (p - o) / dist * float(te) - lo) / v).astype(np.int64) for te in ts[ts < span]]
        if any(np.array_equal(e, cell) for e in earlier):
            continue
        pts.append(p)
        keys.append(int(grid.key_of_cell(cell)))
        boundary_only += 1
    assert boundary_only >= 10, boundary_only
    pts_a = np.asarray(pts, np.float64)
    assert int(G.project(cam, pts_a)[2].sum()) == pts_a.shape[0]  # every ray is a candidate
    for key in sorted(set(keys)):
        got = _check(pts_a, [cam], np.array([key], np.int64), grid)
        # the points whose boundary cell is this occluder stay observed under '<'
        sel = np.array([k == key for k in keys])
        assert bool(got[sel].all()), (key, got[sel])


def test_chunk_argument_is_still_ignored_for_compatibility():
    occl = _scene(SMALL, 13)
    pts = _all_centers(SMALL)[::2]
    a = _check(pts, CAMS, occl, SMALL, chunk=1)
    b = _check(pts, CAMS, occl, SMALL, chunk=10**6)
    assert _same(a, b)


def test_chunk_bounds_peak_temporary_memory():
    """Large inputs no longer allocate temporaries proportional to the point count."""
    import tracemalloc

    occl = _scene(SMALL, 14)
    full = _all_centers(SMALL)
    pts = np.concatenate([full, full, full], axis=0)
    tracemalloc.start()
    G.observed_mask(pts, CAMS, occl, SMALL)
    _, peak_new = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tracemalloc.start()
    _reference_observed_mask(pts, CAMS, occl, SMALL)
    _, peak_ref = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Deterministic allocation sizes (not timing). Generous margin.
    assert peak_new < 0.6 * peak_ref, (peak_new, peak_ref)


def test_dead_level_session_yaw_quat_removed_and_spawn_api_intact():
    from python.collect import level_session

    assert not hasattr(level_session, "_yaw_quat")
    for name in ("road_spawn", "choose_spawn", "resolve_spawn", "begin_level", "polylines_xyz"):
        assert callable(getattr(level_session, name)), name
    from python.collect import spawn_mix

    assert callable(spawn_mix._yaw_quat)


def test_track_module_without_unused_field_import_still_tracks():
    src = (ROOT / "python" / "perception" / "track.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {a.asname or a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "field" not in imported
    track = importlib.import_module("python.perception.track")
    from python.perception.detect import Detection

    tr = track.IoUTracker()
    d = Detection(cls="car", conf=0.9, xyxy=(10.0, 10.0, 50.0, 60.0), x=0.5, y=20.0, yaw=0.0)
    tr.update([d], 0.0)
    out = tr.update([d], 0.1)
    assert len(out) == 1
    assert len(tr.as_dicts()) == 1
