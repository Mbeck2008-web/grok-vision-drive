#!/usr/bin/env python3
"""Backend speedups keep training frames and RV clouds exactly unchanged."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MISSING_DEP = None
try:
    import cv2
    import numpy as np

    from python.data import raw_frames as RF
    from python.train import train_scene as ts
    from python.train.cam_strip import extract_cams
    from python.viz import rv_far_view as F
except ModuleNotFoundError as exc:
    if (exc.name or "").split(".")[0] not in ("cv2", "numpy", "torch"):
        raise
    MISSING_DEP = exc.name


def _write(root: Path, cam: str, value: int, repaired: bool = False) -> None:
    img = np.full((12, 16, 3), value, dtype=np.uint8)
    img[0, 0] = (value, 3, 7)
    ok, data = cv2.imencode(".png", img)
    assert ok
    if repaired:
        broken = root / "raw" / cam / "000000.png"
        broken.parent.mkdir(parents=True, exist_ok=True)
        broken.write_bytes(b"broken")
        path = root / "raw_repaired" / cam / "000000.png"
    else:
        path = root / "raw" / cam / "000000.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.tobytes())


def _load(root: Path, cams, index: int = 0):
    with contextlib.redirect_stdout(io.StringIO()):
        return ts._frame_row(root, {"i": index}, cams=cams)


def check_training_reads_requested_cameras() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for k, cam in enumerate(("main", "narrow", "rear", "main_depth", "chase")):
            _write(root, cam, 60 + 30 * k)
        full = RF.load_training_bgr(root, 0)
        for cams in (("main",), ("narrow",), ("rear", "narrow"), ("main", "rear")):
            got = _load(root, cams)
            assert got is not None
            want = extract_cams(full, cams)
            assert got[0].dtype == want.dtype and got[0].shape == want.shape
            assert got[0].tobytes() == want.tobytes(), cams
        got = _load(root, None)
        assert got is not None and got[0].tobytes() == full.tobytes()
        try:
            _load(root, ("not-a-camera",))
        except ValueError as exc:
            assert "unknown camera" in str(exc)
        else:
            raise AssertionError("unknown camera accepted")
        missing = _load(root, ("not-a-camera",), index=5)
        assert missing is None
        missing = _load(root, ("main",), index=5)
        assert missing is None

        # Main absent: narrow still gives a frame; main is skipped as blank.
        other = Path(tmp) / "other"
        other.mkdir()
        _write(other, "narrow", 90)
        got = _load(other, ("narrow",))
        assert got is not None
        got = _load(other, ("main",))
        assert got is None

        alias = Path(tmp) / "alias"
        alias.mkdir()
        _write(alias, "cam_main", 120)
        _write(alias, "rear", 80)
        got = _load(alias, ("main",))
        assert got is not None
        assert got[0].tobytes() == extract_cams(RF.load_training_bgr(alias, 0), ("main",)).tobytes()

        fixed = Path(tmp) / "fixed"
        fixed.mkdir()
        _write(fixed, "main", 150, repaired=True)
        got = _load(fixed, ("main",))
        assert got is not None
        assert got[0].tobytes() == extract_cams(RF.load_training_bgr(fixed, 0), ("main",)).tobytes()


def _cam() -> F.CameraPose:
    return F.CameraPose(cam_id="t", pos=(0.0, 0.0, 1.0), right=(1.0, 0.0, 0.0), up=(0.0, 0.0, 1.0),
                        fwd=(0.0, 1.0, 0.0), width=9, height=9, fx=4.0, fy=4.0, cx=4.5, cy=4.5,
                        near_m=0.05, far_m=300.0)


def check_rv_merge_budgets() -> None:
    rng = np.random.default_rng(3)
    cam = _cam()
    items = []
    for cid in ("narrow", "main"):
        depth = rng.uniform(8.0, 30.0, size=(9, 9)).astype(np.float32)
        rgb = rng.integers(0, 256, size=(9, 9, 3), dtype=np.uint8)
        labels = rng.integers(0, 5, size=(9, 9), dtype=np.uint8)
        items.append((cid, F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=None, labels=labels), None))
    full = F.merge_cameras(items)
    n = int(full.pts.shape[0])
    assert n == 2 * 81
    p, c, f = F.unproject_unbounded(items[0][1])
    p2, c2, f2 = F.unproject_unbounded(items[1][1])
    assert full.pts.tobytes() == np.concatenate([p, p2]).tobytes()
    assert full.cols.tobytes() == np.concatenate([c, c2]).tobytes()
    assert full.foot.tobytes() == np.concatenate([f, f2]).tobytes()
    assert full.labels.tobytes() == np.concatenate([items[0][1].labels.reshape(-1), items[1][1].labels.reshape(-1)]).astype(
        full.labels.dtype).tobytes()
    for cap in (1, 17, n - 1, n, n + 10):
        got = F.merge_cameras(items, cap)
        keep = F.budget_indices(n, cap)
        for name in ("pts", "cols", "foot", "labels", "cam_index"):
            a, b = getattr(got, name), getattr(full, name)[keep]
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (cap, name)
        assert got.used_cams == full.used_cams
    try:
        F.merge_cameras(items, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero budget accepted")


def check_rv_memory_and_ego() -> None:
    rng = np.random.default_rng(7)
    p = rng.uniform(-3.0, 3.0, size=(300, 3))
    p[5] = np.nan
    p[9, 1] = np.inf
    p[12] = 1e12
    p[20] = p[21]
    rgb = rng.integers(0, 256, size=(300, 3), dtype=np.uint8)
    foot = rng.uniform(0.01, 0.2, size=300)
    veh = np.zeros(300, bool)
    veh[30] = True
    mem = F.WorldMemory()
    mem.add(p, rgb, foot, 0.0, vehicle=veh)
    mem.add(p[:100] + 0.01, rgb[:100], foot[:100], 1.0)

    # Reference selection: iterate in order, newest observation of each valid voxel wins.
    ref = {}
    order = []

    def cell(x, size):
        return tuple(int(v) for v in np.floor(x / size).astype(np.int64) + F._VOX_OFFSET)

    lim = 1 << F._VOX_BITS

    def valid(q):
        return all(0 <= v < lim for v in q)

    for pts, cols, fs, t, vs in (
        (p, rgb, foot, 0.0, veh),
        (p[:100] + 0.01, rgb[:100], foot[:100], 1.0, np.zeros(100, bool)),
    ):
        current = {}
        for i in range(len(pts)):
            if not np.isfinite(pts[i]).all():
                continue
            q = cell(pts[i], mem.voxel_m)
            if valid(q):
                current[i] = q
        near = set()
        for i in current:
            if vs[i]:
                vq = cell(pts[i], mem.veh_margin_m)
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1):
                        for d in (-1, 0, 1):
                            near.add((vq[0] + a, vq[1] + b, vq[2] + d))
        keep = []
        for i, q in current.items():
            if vs[i] or cell(pts[i], mem.veh_margin_m) in near:
                continue
            keep.append(i)
        by_key = {}
        for i in keep:
            by_key[current[i]] = i
        new = {key: (pts[idx].astype(np.float32), cols[idx], np.float32(fs[idx]), t) for key, idx in by_key.items()}
        packed = {q: int(np.left_shift(np.int64(q[0]), 2 * F._VOX_BITS) | np.int64(q[1]) << F._VOX_BITS | np.int64(q[2]))
                  for q in new}
        order = [q for q in order if q not in new] + sorted(new, key=lambda q: packed[q])
        ref.update(new)

    assert len(mem) == len(order), (len(mem), len(order))
    assert mem._pos.tobytes() == np.stack([ref[q][0] for q in order]).tobytes()
    assert mem._rgb.tobytes() == np.stack([ref[q][1] for q in order]).tobytes()
    assert mem._foot.tobytes() == np.asarray([ref[q][2] for q in order], np.float32).tobytes()
    assert mem._t.tolist() == [ref[q][3] for q in order]

    cam = _cam()
    depth = np.asarray([[0.5 + 0.1 * (y + x) for x in range(9)] for y in range(9)], np.float32)
    depth[0, 0] = np.nan
    got = F.ego_body_mask(cam, depth)
    expect = np.zeros((9, 9), bool)
    lo, hi = F.EGO_BODY_BOUNDS_M
    for y in range(9):
        for x in range(9):
            d = float(depth[y, x])
            if not np.isfinite(d) or d <= 0:
                continue
            ex = (x + 0.5 - cam.cx) / cam.fx * d
            ey = d
            ez = 1.0 - (y + 0.5 - cam.cy) / cam.fy * d
            expect[y, x] = lo[0] <= ex <= hi[0] and lo[1] <= ey <= hi[1] and lo[2] <= ez <= hi[2]
    assert np.array_equal(got, expect)
    assert got.any() and not got.all()


def main() -> int:
    if MISSING_DEP is not None:
        sys.path.insert(0, str(ROOT / "scripts"))
        from gvd_test_env import skip_check

        skip_check("backend_perf_exact", f"{MISSING_DEP} not installed")
        print(f"test_backend_perf_exact: SKIPPED ({MISSING_DEP} not installed)")
        return 0
    checks = (check_training_reads_requested_cameras, check_rv_merge_budgets, check_rv_memory_and_ego)
    failed = 0
    for check in checks:
        try:
            check()
        except Exception:
            import traceback

            traceback.print_exc()
            failed += 1
    print(f"test_backend_perf_exact: {len(checks) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
