#!/usr/bin/env python3
"""Property + fuzz checks for the Reality View render path (CPU, offline, hypothesis; Breaker, gvd/rv-props).

Entry points (all on main): ``reality_view_c.render_chase_depth_billboards``; ``rv_far_view``:
``recorded_depth_to_m``, ``stale_transform``, ``unproject_unbounded``, ``merge_cameras``, ``render_splats``,
``ribbon_samples`` / ``render_ribbon_layer`` / ``composite_ribbon``, ``SkyModel`` / ``sky_fill``,
``WorldMemory`` / ``render_memory`` / ``fill_unobserved``, ``shadow_fill``; ``rv_a_gen.generate_sh0`` /
``render_sh0``.

INVARIANTS (stated per entry point; each property below checks the ones that apply)
  N  No NaN / inf in any output pixel layer (depth, alpha, height are finite; uint8 layers are exact),
     and no NaN/inf in a stored or merged point unless the caller fed a non-finite pose (stated there).
  S  Output shape and dtype are fixed by the configured size, whatever the input: rgb (h, w, 3) uint8,
     depth float32 (h, w), observed bool (h, w), label int32 (h, w), height float32 (h, w).
  X  No exception on any in-contract input. Out-of-contract input (non-finite pose / intrinsics, 0-size
     frame, shape mismatch) may only raise ``ValueError``; it never raises anything else and never
     returns NaN pixels. Contract = the docstrings and ``_validate_pose``; depth is float32 as the
     recorder produces it (``recorded_depth_to_m``), any value including NaN/inf/<=0/3.4e38.
  D  Deterministic: the same input gives a bit-identical output (``tobytes`` equal), and inputs are
     never mutated.
  R  RSS bounded: traced allocations (``tracemalloc``, which numpy feeds) return to baseline over
     N repeated calls (growth < LEAK_BYTES), the per-call peak stays under PEAK_BYTES for the stated
     frame sizes, WorldMemory never holds more than ``max_voxels``, and a track that jumps by up to
     1e9 m completes inside a 2 GiB address-space limit (subprocess; Linux).
Plus value oracles where the answer is simple (z-buffer for radius-0 splats, round-trip of unproject,
dropped camera == the rest, ribbon = union of its finite runs) so the properties are not vacuous.

Judgment thresholds (unchanged when the probe was made cheaper): LEAK_BYTES = 2 MiB (python bookkeeping noise; the
160x90 chase layers of one call total ~170 KB, so retaining even one layer set per call over the 20 repeats
(~3.4 MB) is caught); PEAK_BYTES = 256 MiB (the 8-camera pipeline with the 160x90 chase peaks ~55 MiB traced with
the cheaper sky samples; ~4x headroom, allocation is deterministic). The probe got cheaper per call by giving
SkyModel.from_samples a sky sample in every elevation row (empty rows made it interpolate row by row in python,
~0.4 s of a ~0.5 s call) and by using 32x40 source frames (was 48x64); repeats went 40 -> 20, warm-up 3 -> 1.

Hypothesis runs derandomized with no example database, so a failure reproduces from the printed
example and the suite stays deterministic. RV_PROPS_EXAMPLES=<factor> scales max_examples and RV_PROPS_RANDOM=1 drops derandomize, for hunts.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import textwrap
import tracemalloc
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, assume, given, settings
    from hypothesis import strategies as st
    from hypothesis.extra import numpy as hnp
except ImportError:  # dev-only dep
    given = None

from python.viz import reality_view_c as C  # noqa: E402
from python.viz import rv_a_gen as A  # noqa: E402
from python.viz import rv_far_view as F  # noqa: E402

LEAK_BYTES = 2 * 1024 * 1024
PEAK_BYTES = 256 * 1024 * 1024
SCALE = float(os.environ.get("RV_PROPS_EXAMPLES", "1"))
RANDOM_HUNT = os.environ.get("RV_PROPS_RANDOM", "") == "1"  # hunts only: fresh random examples each run
F32_MAX = float(np.finfo(np.float32).max)
F32_01 = float(np.float32(0.01))


def _ci_requires_hypothesis() -> bool:
    def _on(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}
    return _on("CI") or _on("GITHUB_ACTIONS")


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def _fields(obj) -> list[np.ndarray]:
    return [np.asarray(v) for v in vars(obj).values() if v is not None and not isinstance(v, (int, float, str, tuple))]


def same_obj(a, b) -> bool:
    return all(same(x, y) for x, y in zip(_fields(a), _fields(b))) and getattr(a, "point_count", 0) == getattr(b, "point_count", 0)


def quiet(fn, *a, **k):
    """Call fn with numpy RuntimeWarnings counted, not raised (extreme inputs overflow float casts)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*a, **k)
    return out, len(w)


def check_layers(res, h: int, w: int, near: float, far: float, *, label: bool | None = None) -> None:
    """S + N for a SplatRender / RenderResult, plus the unobserved/observed contract."""
    assert res.rgb.shape == (h, w, 3) and res.rgb.dtype == np.uint8, (res.rgb.shape, res.rgb.dtype)
    assert res.depth_m.shape == (h, w) and res.depth_m.dtype == np.float32, (res.depth_m.shape, res.depth_m.dtype)
    assert res.observed.shape == (h, w) and res.observed.dtype == np.bool_
    assert np.isfinite(res.depth_m).all(), "non-finite depth pixel"
    obs = res.observed
    assert (res.depth_m[~obs] == 0.0).all(), "unobserved pixel with depth"
    assert (res.rgb[~obs] == np.asarray(C.UNKNOWN_RGB, np.uint8)).all(), "unobserved pixel not UNKNOWN_RGB"
    if obs.any():
        assert (res.depth_m[obs] >= np.float32(near)).all() and (res.depth_m[obs] <= np.float32(far)).all(), "depth outside clip"
    assert 0 <= res.point_count
    if hasattr(res, "label") and label is not None:
        lab = res.label
        assert (lab is not None) == label
        if lab is not None:
            assert lab.shape == (h, w) and lab.dtype == np.int32
            assert (lab[~obs] == -1).all(), "unobserved pixel with a label other than -1"
    if getattr(res, "height_m", None) is not None:
        assert res.height_m.shape == (h, w) and res.height_m.dtype == np.float32 and np.isfinite(res.height_m).all()


def rot_xyz(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Proper orthonormal 3x3 whose rows are the body axes in the parent frame."""
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0], [0, cp, -sp], [0, sp, cp]])
    ry = np.array([[cr, 0, sr], [0, 1.0, 0], [-sr, 0, cr]])
    return (rz @ rx @ ry).T


def pose(cam_id: str, pos, yaw: float, pitch: float, fov: float, w: int, h: int, near: float = 0.05, far: float = 1e6):
    return C.camera_from_angles(cam_id, pos, yaw, pitch, fov, w, h, near_m=near, far_m=far)


def poison(cam: C.CameraPose, name: str, val: float) -> C.CameraPose:
    if name == "pos":
        return replace(cam, pos=(val, cam.pos[1], cam.pos[2]))
    if name == "fwd":
        return replace(cam, fwd=(val, cam.fwd[1], cam.fwd[2]))
    return replace(cam, **{name: val})


# ---------------------------------------------------------------------------------------------
# strategies
# ---------------------------------------------------------------------------------------------
if given is not None:
    SPECIAL_DEPTH = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, -1.0, -1e30, 1e-45, 1e-30, 0.05, 1.0,
                     654.35, 655.35, 1e6, 1e6 + 1.0, F32_MAX]
    depth_elem = st.one_of(st.sampled_from(SPECIAL_DEPTH),
                           st.floats(min_value=F32_01, max_value=400.0, width=32))
    depth64_elem = st.one_of(st.sampled_from(SPECIAL_DEPTH + [1e12, 1e100, 1e300, 1.7e308]),
                             st.floats(min_value=0.01, max_value=400.0))
    uint8_img = lambda h, w: hnp.arrays(np.uint8, (h, w, 3))  # noqa: E731
    black_img = lambda h, w: st.just(np.zeros((h, w, 3), np.uint8))  # noqa: E731
    coord = st.one_of(st.floats(-50.0, 50.0), st.floats(-1e6, 1e6), st.sampled_from([0.0, 1e9, -1e9]))
    angle = st.one_of(st.floats(-180.0, 180.0), st.floats(-1e4, 1e4), st.sampled_from([0.0, 90.0, -90.0, 180.0, 360.0]))
    far_m = st.sampled_from([10.0, 1e3, 1e6, 1e12])
    SETTINGS = lambda n: settings(max_examples=max(5, int(n * SCALE)), deadline=None, derandomize=not RANDOM_HUNT,  # noqa: E731
                                  database=None, suppress_health_check=list(HealthCheck))

    @st.composite
    def chase_cams(draw, max_side: int = 40):
        w = draw(st.integers(1, max_side))
        h = draw(st.integers(1, max_side))
        return pose("chase", tuple(draw(coord) for _ in range(3)), draw(angle), draw(st.one_of(angle, st.floats(-89.9, 89.9))),
                    draw(st.floats(1.0, 179.0)), w, h, near=draw(st.sampled_from([1e-3, 0.05, 1.0])), far=draw(far_m))

    @st.composite
    def source_cams(draw, cam_id: str = "main", max_side: int = 10):
        w = draw(st.integers(1, max_side))
        h = draw(st.integers(1, max_side))
        return pose(cam_id, tuple(draw(st.floats(-5.0, 5.0)) for _ in range(3)), draw(st.floats(-180.0, 180.0)),
                    draw(st.floats(-60.0, 60.0)), draw(st.floats(10.0, 120.0)), w, h,
                    near=draw(st.sampled_from([1e-3, 0.05, 2.0])), far=draw(far_m))

    @st.composite
    def frames(draw, cam_id: str = "main", with_labels: bool = False, black: bool = False):
        cam = draw(source_cams(cam_id))
        h, w = cam.height, cam.width
        depth = draw(hnp.arrays(np.float32, (h, w), elements=depth_elem))
        rgb = draw(black_img(h, w) if black else uint8_img(h, w))
        keep = draw(st.one_of(st.none(), hnp.arrays(np.bool_, (h, w))))
        labels = draw(hnp.arrays(np.int32, (h, w), elements=st.integers(-3, 40))) if with_labels else None
        return F.SourceFrame(cam=cam, rgb=rgb, depth_m=depth, keep_mask=keep, stride=draw(st.sampled_from([1, 1, 2, 3, 7])),
                             labels=labels)

    @st.composite
    def point_clouds(draw, max_n: int = 60, extreme: bool = True):
        n = draw(st.one_of(st.sampled_from([0, 1]), st.integers(0, max_n)))
        big = st.sampled_from([float("nan"), float("inf"), float("-inf"), 1e30, -1e30, 1e300]) if extreme else st.nothing()
        e = st.one_of(st.floats(-60.0, 60.0), st.floats(-1e5, 1e5), big)
        pts = np.array(draw(st.lists(st.tuples(e, e, e), min_size=n, max_size=n)), np.float64).reshape(n, 3)
        cols = draw(hnp.arrays(np.uint8, (n, 3)))
        foot_e = st.one_of(st.floats(0.0, 3.0), st.floats(-1.0, 1e4),
                           st.sampled_from([0.0, 1e-300, float("nan"), float("inf"), float("-inf"), 1e30]))
        foot = np.array(draw(st.lists(foot_e, min_size=n, max_size=n)), np.float64).reshape(n)
        return pts, cols, foot

    @st.composite
    def tracks(draw, extent: float = 2000.0):
        n = draw(st.one_of(st.sampled_from([0, 1, 2]), st.integers(0, 12)))
        e = st.one_of(st.floats(-extent, extent), st.floats(-30.0, 30.0))
        bad = st.sampled_from([float("nan"), float("inf"), float("-inf")])
        rows = []
        for _ in range(n):
            if draw(st.integers(0, 5)) == 0:
                rows.append((draw(bad), draw(e), draw(e)) if draw(st.booleans()) else (draw(e), draw(e), draw(bad)))
            elif rows and draw(st.integers(0, 6)) == 0:
                rows.append(rows[-1])  # repeated sample / stationary car
            else:
                rows.append((draw(e), draw(e), draw(st.floats(-3.0, 3.0))))
        return np.array(rows, np.float64).reshape(n, 3)


# ---------------------------------------------------------------------------------------------
# properties
# ---------------------------------------------------------------------------------------------
def _build_props() -> list:
    if given is None:
        return []
    props = []

    def add(f):
        props.append(f)
        return f

    # --- reality_view_c.render_chase_depth_billboards -------------------------------------
    @add
    @SETTINGS(60)
    @given(views=st.lists(st.tuples(source_cams(), st.booleans()), min_size=0, max_size=3), chase=chase_cams(),
           rad=st.sampled_from([0, 1, 2, 16]), cap=st.sampled_from([1, 7, 300_000]), data=st.data())
    def prop_c_render(views, chase, rad, cap, data):
        vs = []
        for cam, black in views:
            h, w = cam.height, cam.width
            depth = data.draw(hnp.arrays(np.float32, (h, w), elements=depth_elem))
            rgb = data.draw(black_img(h, w) if black else uint8_img(h, w))
            mask = data.draw(st.one_of(st.none(), hnp.arrays(np.bool_, (h, w))))
            vs.append(C.DepthColorView(cam, rgb, depth, mask))
        snap = [(v.rgb.copy(), v.depth_m.copy()) for v in vs]
        res, _ = quiet(C.render_chase_depth_billboards, vs, chase, billboard_radius_px=rad, max_points=cap)
        check_layers(res, chase.height, chase.width, chase.near_m, chase.far_m)
        assert res.point_count <= cap
        res2, _ = quiet(C.render_chase_depth_billboards, vs, chase, billboard_radius_px=rad, max_points=cap)
        assert same_obj(res, res2), "not deterministic"
        for v, (r0, d0) in zip(vs, snap):
            assert same(v.rgb, r0) and same(v.depth_m, d0), "input mutated"

    @add
    @SETTINGS(60)
    @given(chase=chase_cams(), name=st.sampled_from(["pos", "fx", "fy", "cx", "cy", "near_m", "far_m", "fwd"]),
           val=st.sampled_from([float("nan"), float("inf"), float("-inf")]), src=source_cams(), to_src=st.booleans())
    def prop_c_poisoned_pose_raises_value_error_only(chase, name, val, src, to_src):
        bad = poison(chase, name, val)
        views = [C.DepthColorView(src, np.zeros((src.height, src.width, 3), np.uint8), np.ones((src.height, src.width), np.float32))]
        try:
            if to_src:
                C.render_chase_depth_billboards([C.DepthColorView(poison(src, name, val), views[0].rgb, views[0].depth_m)], chase)
            else:
                C.render_chase_depth_billboards(views, bad)
        except ValueError:
            return
        raise AssertionError(f"non-finite {name}={val} was accepted")

    @add
    @SETTINGS(25)
    @given(src=source_cams(), data=st.data())
    def prop_c_empty_frames_value_error_only(src, data):
        shape = data.draw(st.sampled_from([(0, 4), (4, 0), (0, 0), (1, 0)]))
        view = C.DepthColorView(src, np.zeros(shape + (3,), np.uint8), np.zeros(shape, np.float32))
        chase = pose("chase", (0, -5, 3), 0, -10, 60, 8, 6)
        try:
            C.render_chase_depth_billboards([view], chase)
        except ValueError:
            return
        raise AssertionError("0-size frame accepted")

    # --- rv_far_view.recorded_depth_to_m ---------------------------------------------------
    @add
    @SETTINGS(80)
    @given(cm=hnp.arrays(np.uint16, hnp.array_shapes(min_dims=1, max_dims=3, min_side=0, max_side=6)),
           far=st.one_of(st.floats(1e-9, 1e9), st.sampled_from([655.35, 655.36, 0.01, 3.4e38, 1e-300])))
    def prop_recorded_depth(cm, far):
        out = F.recorded_depth_to_m(cm, far)
        assert out.shape == cm.shape and out.dtype == np.float32
        assert not np.isinf(out).any(), "recorded depth produced inf"
        sentinel = min(65535, int(round(far * 100.0)))
        sent = (cm >= sentinel) | (cm <= 0)
        assert (np.isnan(out) == sent).all(), "NaN exactly where no-return (>= sentinel or 0)"
        ok = ~sent
        assert same(out[ok], (cm[ok].astype(np.float64) / 100.0).astype(np.float32))
        assert same(F.recorded_depth_to_m(cm.copy(), far), out)

    # --- rv_far_view.stale_transform -------------------------------------------------------
    @add
    @SETTINGS(80)
    @given(a=st.tuples(angle, angle, angle), b=st.tuples(angle, angle, angle),
           pi=st.tuples(coord, coord, coord), pj=st.tuples(coord, coord, coord),
           ref=st.tuples(st.floats(-5, 5), st.floats(-5, 5), st.floats(-5, 5)))
    def prop_stale_transform(a, b, pi, pj, ref):
        ri, rj = rot_xyz(*map(math.radians, a)), rot_xyz(*map(math.radians, b))
        R, t = F.stale_transform(ri, pi, rj, pj, ref)
        assert R.shape == (3, 3) and t.shape == (3,) and np.isfinite(R).all() and np.isfinite(t).all()
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9), "stale rotation not orthonormal"
        R0, t0 = F.stale_transform(ri, pi, ri, pi, ref)  # same tick: identity (no motion)
        assert np.allclose(R0, np.eye(3), atol=1e-9) and np.allclose(t0, 0.0, atol=1e-6 * (1 + max(map(abs, pi)))), "identity"
        R2, t2 = F.stale_transform(ri.copy(order="K"), pi, rj.copy(order="K"), pj, ref)  # same layout: BLAS may round a transposed view differently
        assert same(R, R2) and same(t, t2)

    # --- rv_far_view.unproject_unbounded / merge_cameras ----------------------------------
    @add
    @SETTINGS(70)
    @given(fr=frames(with_labels=True))
    def prop_unproject(fr):
        snap = (fr.rgb.copy(), fr.depth_m.copy())
        (p, c, f), _ = quiet(F.unproject_unbounded, fr)
        d = fr.depth_m.astype(np.float64)
        valid = np.isfinite(d) & (d > 0)
        if fr.keep_mask is not None:
            valid &= fr.keep_mask
        grid = np.zeros_like(valid)
        grid[:: fr.stride, :: fr.stride] = True
        valid &= grid
        n = int(valid.sum())
        assert p.shape == (n, 3) and p.dtype == np.float64 and c.shape == (n, 3) and c.dtype == np.uint8 and f.shape == (n,)
        assert np.isfinite(p).all() and np.isfinite(f).all() and (f >= 0).all(), "non-finite / negative point or footprint"
        assert same(c, fr.rgb[valid]), "colour/point misaligned"
        lab = F.unproject_labels(fr)
        assert same(lab, fr.labels[valid]), "label/point misaligned"
        if n:  # round trip: the camera-frame z of every point is its depth, and it reprojects to its own pixel centre
            z = (p - np.asarray(fr.cam.pos)) @ fr.cam.rotation_matrix().T
            assert np.allclose(z[:, 2], d[valid], rtol=1e-9, atol=1e-12 * (1.0 + np.abs(p).max() + np.abs(fr.cam.pos).max()))
            ys, xs = np.nonzero(valid)
            mid = (d[valid] >= 1e-3) & (d[valid] <= 1e6)  # beyond that, pos + d*k loses the pixel in float64
            u = fr.cam.cx + fr.cam.fx * z[:, 0] / z[:, 2]
            v = fr.cam.cy - fr.cam.fy * z[:, 1] / z[:, 2]
            assert np.allclose(u[mid], xs[mid] + 0.5, atol=1e-6) and np.allclose(v[mid], ys[mid] + 0.5, atol=1e-6), "pixel centre"
        (p2, c2, f2), _ = quiet(F.unproject_unbounded, fr)
        assert same(p, p2) and same(c, c2) and same(f, f2), "not deterministic"
        assert same(fr.rgb, snap[0]) and same(fr.depth_m, snap[1]), "input mutated"

    @add
    @SETTINGS(40)
    @given(fr=frames(black=True))
    def prop_unproject_black_frames(fr):
        (_, c, _), _ = quiet(F.unproject_unbounded, fr)
        assert (c == 0).all()

    @st.composite
    def rigs(draw):
        cams = draw(st.lists(st.sampled_from(F.RV_FAR_RIG), min_size=0, max_size=8, unique=True))
        items = []
        for cid in cams:
            fr = draw(frames(cid, with_labels=draw(st.booleans())))
            mode = draw(st.sampled_from(["none", "none", "stale", "stale"]))
            tf = None
            if mode == "stale":
                a, b = draw(st.tuples(angle, angle, angle)), draw(st.tuples(angle, angle, angle))
                tf = F.stale_transform(rot_xyz(*map(math.radians, a)), draw(st.tuples(coord, coord, coord)),
                                       rot_xyz(*map(math.radians, b)), draw(st.tuples(coord, coord, coord)),
                                       draw(st.tuples(st.floats(-5, 5), st.floats(-5, 5), st.floats(-5, 5))))
            items.append((cid, fr, tf))
        return items

    @add
    @SETTINGS(60)
    @given(items=rigs(), budget=st.one_of(st.none(), st.integers(1, 50)), data=st.data())
    def prop_merge(items, budget, data):
        cloud, _ = quiet(F.merge_cameras, items, budget)
        n = cloud.pts.shape[0]
        assert cloud.pts.shape == (n, 3) and cloud.pts.dtype == np.float64
        assert cloud.cols.shape == (n, 3) and cloud.cols.dtype == np.uint8
        assert cloud.foot.shape == (n,) and cloud.labels.shape == (n,) and cloud.labels.dtype == np.int32
        assert cloud.cam_index.shape == (n,) and cloud.cam_index.dtype == np.int8
        assert np.isfinite(cloud.pts).all() and np.isfinite(cloud.foot).all(), "non-finite point out of a finite rig"
        assert list(cloud.used_cams) == [c for c in F.RV_FAR_RIG if c in {i[0] for i in items} and c in cloud.used_cams]
        if budget is not None:
            assert n <= budget
        full, _ = quiet(F.merge_cameras, items)
        if budget is None and n:  # ego body is cut before the stale transform: with no transform nothing is inside it
            for cid, fr, tf in items:
                if tf is None:
                    sel = full.cam_index == F.RV_FAR_RIG.index(cid)
                    assert F.outside_ego_body(full.pts[sel]).all()
            for cid, fr, tf in items:  # a frame without labels gives label -1 for every point
                if fr.labels is None:
                    assert (full.labels[full.cam_index == F.RV_FAR_RIG.index(cid)] == -1).all()
        # input order does not matter (rig order is canonical)
        perm = data.draw(st.permutations(range(len(items))))
        again, _ = quiet(F.merge_cameras, [items[i] for i in perm], budget)
        assert same_obj_cloud(cloud, again), "merge depends on input order"
        # dropped frames: removing cameras leaves exactly the other cameras' points
        if items and budget is None:
            keep_ids = data.draw(st.lists(st.sampled_from([i[0] for i in items]), unique=True))
            sub, _ = quiet(F.merge_cameras, [i for i in items if i[0] in keep_ids])
            sel = np.isin(full.cam_index, [F.RV_FAR_RIG.index(k) for k in keep_ids])
            assert same(sub.pts, full.pts[sel]) and same(sub.cols, full.cols[sel]) and same(sub.labels, full.labels[sel])

    @add
    @SETTINGS(40)
    @given(items=rigs(), val=st.sampled_from([float("nan"), float("inf")]), chase=chase_cams(30))
    def prop_merge_nonfinite_pose_never_reaches_pixels(items, val, chase):
        """A corrupt recorded pose may NaN a stale camera's points; the render must still be NaN-free."""
        bad = [(cid, fr, (np.full((3, 3), val), np.full(3, val))) for cid, fr, _ in items]
        cloud, _ = quiet(F.merge_cameras, bad)
        res, _ = quiet(F.render_splats, cloud.pts, cloud.cols, cloud.foot, chase, labels=cloud.labels)
        check_layers(res, chase.height, chase.width, chase.near_m, chase.far_m, label=True)

    @add
    @SETTINGS(25)
    @given(fr=frames(), bad=st.sampled_from(["keep_mask", "rgb", "stride0", "ndim", "fx"]))
    def prop_unproject_malformed_raises_value_error_only(fr, bad):
        h, w = fr.cam.height, fr.cam.width
        if bad == "keep_mask":
            fr = replace(fr, keep_mask=np.ones((h + 1, w), bool))
        elif bad == "rgb":
            fr = replace(fr, rgb=np.zeros((h, w + 1, 3), np.uint8))
        elif bad == "stride0":
            fr = replace(fr, stride=0)
        elif bad == "ndim":
            fr = replace(fr, depth_m=np.zeros((h, w, 1), np.float32))
        else:
            fr = replace(fr, cam=replace(fr.cam, fx=0.0))
        try:
            F.unproject_unbounded(fr)
        except ValueError:
            return
        raise AssertionError(f"malformed frame ({bad}) accepted")

    # --- rv_far_view.render_splats -------------------------------------------------------
    @add
    @SETTINGS(80)
    @given(cloud=point_clouds(), chase=chase_cams(), maxr=st.sampled_from([0, 1, 8]), with_labels=st.booleans(), data=st.data())
    def prop_render_splats(cloud, chase, maxr, with_labels, data):
        pts, cols, foot = cloud
        labels = data.draw(hnp.arrays(np.int32, (len(pts),))) if with_labels else None
        snap = (pts.copy(), cols.copy(), foot.copy())
        res, _ = quiet(F.render_splats, pts, cols, foot, chase, labels=labels, max_radius_px=maxr)
        check_layers(res, chase.height, chase.width, chase.near_m, chase.far_m, label=with_labels)
        assert res.point_count <= len(pts)
        if len(pts) == 0:
            assert not res.observed.any() and res.point_count == 0
        res2, _ = quiet(F.render_splats, pts, cols, foot, chase, labels=labels, max_radius_px=maxr)
        assert same_obj(res, res2), "not deterministic"
        assert same(pts, snap[0]) and same(cols, snap[1]) and same(foot, snap[2]), "input mutated"
        # a splat of radius <= maxr cannot touch pixels farther than maxr from its centre: no output at all with 0 points in frame
        if res.point_count == 0:
            assert not res.observed.any()

    @add
    @SETTINGS(100)
    @given(cloud=point_clouds(extreme=False), chase=chase_cams(30), data=st.data())
    def prop_render_splats_zbuffer_oracle(cloud, chase, data):
        """Zero-footprint splats are single pixels: the result is the z-buffer (nearest wins, ties -> highest index)."""
        pts, cols, _ = cloud
        labels = data.draw(hnp.arrays(np.int32, (len(pts),)))
        res, _ = quiet(F.render_splats, pts, cols, np.zeros(len(pts)), chase, labels=labels)
        h, w = chase.height, chase.width
        best: dict[tuple[int, int], tuple[float, int]] = {}
        n_in = 0
        for i, p in enumerate(pts):
            c = chase.rotation_matrix() @ (p - np.asarray(chase.pos))
            z = c[2]
            if abs(z - chase.near_m) < 1e-7 * max(1.0, z) or abs(z - chase.far_m) < 1e-7 * max(1.0, z):
                assume(False)  # clip-plane boundary: float rounding may legitimately flip it
            if not (z > chase.near_m and z <= chase.far_m):
                continue
            fu, fv = chase.cx + chase.fx * c[0] / z, chase.cy - chase.fy * c[1] / z
            if abs(fu - round(fu)) < 1e-6 or abs(fv - round(fv)) < 1e-6:
                assume(False)  # pixel-edge boundary
            u, v = math.floor(fu), math.floor(fv)
            if not (0 <= u < w and 0 <= v < h):
                continue
            n_in += 1
            cur = best.get((v, u))
            if cur is not None and abs(cur[0] - z) <= 1e-6 * max(1.0, z) and cur[0] != z:
                assume(False)  # near-tie that float noise may order either way
            if cur is None or z < cur[0] or (z == cur[0] and i > cur[1]):
                best[(v, u)] = (z, i)
        assert res.point_count == n_in
        assert int(res.observed.sum()) == len(best), "observed pixel set differs from the z-buffer"
        for (v, u), (z, i) in best.items():
            assert res.observed[v, u]
            assert abs(float(res.depth_m[v, u]) - z) <= 1e-6 * max(1.0, z), "depth is not the nearest point's"
            assert (res.rgb[v, u] == cols[i]).all(), "colour is not the nearest point's"
            assert res.label[v, u] == labels[i], "label is not the nearest point's"

    @add
    @SETTINGS(60)
    @given(cloud=point_clouds(), chase=chase_cams(), name=st.sampled_from(["pos", "fx", "fy", "cx", "cy", "near_m", "far_m", "fwd"]),
           val=st.sampled_from([float("nan"), float("inf"), float("-inf"), 0.0, -1.0]))
    def prop_render_splats_poisoned_chase(cloud, chase, name, val):
        """render_splats does not validate the pose; a poisoned chase must still give shape-fixed, NaN-free output."""
        pts, cols, foot = cloud
        res, _ = quiet(F.render_splats, pts, cols, foot, poison(chase, name, val))
        check_layers(res, chase.height, chase.width, -math.inf, math.inf)

    @add
    @SETTINGS(12)
    @given(chase=chase_cams(60), seed=st.integers(0, 2**32 - 1))
    def prop_render_splats_point_cap(chase, seed):
        """Max point count: a full 300k-point cloud (the C path cap) renders with fixed shapes and bounded memory."""
        rng = np.random.default_rng(seed)
        n = C.MAX_POINTS
        pts = rng.uniform(-40, 40, (n, 3))
        tracemalloc.start()
        res = F.render_splats(pts, rng.integers(0, 256, (n, 3), dtype=np.uint8), rng.uniform(0, 1, n), chase)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        check_layers(res, chase.height, chase.width, chase.near_m, chase.far_m)
        assert peak < PEAK_BYTES, f"300k-point render peaked at {peak / 2**20:.0f} MiB"

    # --- ribbon -----------------------------------------------------------------------------
    @add
    @SETTINGS(80)
    @given(track=tracks(), width=st.sampled_from([0.1, 1.8, 2.4]))
    def prop_ribbon_samples(track, width):
        g, _ = quiet(F.ribbon_samples, track, width_m=width)
        assert g.ndim == 2 and g.shape[1] == 3 and g.dtype == np.float64 and np.isfinite(g).all()
        runs = F._finite_runs(track)
        parts = [F.ribbon_samples(r, width_m=width) for r in runs]
        parts = [p for p in parts if p.shape[0]]
        want = np.concatenate(parts) if parts else np.empty((0, 3))
        assert same(g, want), "ribbon is not exactly the union of its finite runs (a non-finite row must break it, never bridge)"
        if g.shape[0]:
            fin = track[np.isfinite(track).all(axis=1)]
            lo, hi = fin.min(axis=0), fin.max(axis=0)
            pad = width / 2.0 + 1e-6 + 1e-9 * (np.abs(hi) + np.abs(lo))
            assert (g[:, :2] >= lo[:2] - pad[:2]).all() and (g[:, :2] <= hi[:2] + pad[:2]).all(), "ribbon strays off its track"
            assert (g[:, 2] >= lo[2] + F.RIBBON_LIFT_M - 1e-9).all() and (g[:, 2] <= hi[2] + F.RIBBON_LIFT_M + 1e-9).all()
        assert same(g, F.ribbon_samples(track.copy(), width_m=width))

    @add
    @SETTINGS(60)
    @given(track=tracks(300.0), chase=chase_cams(40), style=st.sampled_from(sorted(F.RIBBON_STYLES)), data=st.data())
    def prop_ribbon_layer(track, chase, style, data):
        h, w = chase.height, chase.width
        sd = data.draw(hnp.arrays(np.float32, (h, w), elements=depth_elem))
        so = data.draw(hnp.arrays(np.bool_, (h, w)))
        sh = data.draw(st.one_of(st.none(), hnp.arrays(np.float32, (h, w), elements=depth_elem)))
        (rgb, alpha, depth), _ = quiet(F.render_ribbon_layer, track, chase, sd, so, scene_height_m=sh, style=style)
        assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
        assert alpha.shape == (h, w) and alpha.dtype == np.float32 and np.isfinite(alpha).all() and (alpha >= 0).all() and (alpha <= 1).all()
        assert depth.shape == (h, w) and depth.dtype == np.float32 and np.isfinite(depth).all() and (depth >= 0).all()
        assert (alpha[depth > 0] > 0).all(), "ribbon core without alpha"
        assert (rgb[alpha == 0] == 0).all(), "colour where the layer is transparent"
        (rgb2, alpha2, depth2), _ = quiet(F.render_ribbon_layer, track.copy(), chase, sd.copy(), so.copy(), scene_height_m=None if sh is None else sh.copy(), style=style)
        assert same(rgb, rgb2) and same(alpha, alpha2) and same(depth, depth2), "not deterministic"
        img = data.draw(uint8_img(h, w))
        before = img.copy()
        out = F.composite_ribbon(img, rgb, alpha)
        assert out is img and out.dtype == np.uint8 and out.shape == (h, w, 3)
        assert same(out[alpha == 0], before[alpha == 0]), "composite changed a pixel with alpha 0"
        full = alpha == 1.0
        assert same(out[full], rgb[full]), "alpha 1 must show the ribbon colour"

    @add
    @SETTINGS(40)
    @given(rgb=hnp.arrays(np.uint8, (6, 7, 3)), alpha=hnp.arrays(np.float32, (6, 7), elements=st.floats(0.0, 1.0, width=32)),
           lay=hnp.arrays(np.uint8, (6, 7, 3)))
    def prop_composite_blend_bounds(rgb, alpha, lay):
        out = F.composite_ribbon(rgb.copy(), lay, alpha)
        lo, hi = np.minimum(rgb, lay), np.maximum(rgb, lay)
        assert (out >= lo).all() and (out <= hi).all(), "blend left the [image, layer] interval"

    # --- sky / shadow ----------------------------------------------------------------------
    @add
    @SETTINGS(60)
    @given(n=st.sampled_from([0, 1, F.SKY_MIN_SAMPLES - 1, F.SKY_MIN_SAMPLES, 120]), data=st.data(), chase=chase_cams(30))
    def prop_sky(n, data, chase):
        e = st.one_of(st.floats(-1.0, 1.0), st.sampled_from([0.0, float("nan"), float("inf"), 1e300]))
        dirs = np.array(data.draw(st.lists(st.tuples(e, e, e), min_size=n, max_size=n)), np.float64).reshape(n, 3)
        rgb = data.draw(hnp.arrays(np.uint8, (n, 3)))
        model, _ = quiet(F.SkyModel.from_samples, dirs, rgb)
        g = model.grid
        assert g.shape == (F.SKY_EL_BINS, F.SKY_AZ_BINS, 3) and g.dtype == np.float32 and np.isfinite(g).all()
        assert g.min() >= -1e-3 and g.max() <= 255.001
        assert model.source in ("camera", "fallback_gradient")
        h, w = chase.height, chase.width
        obs = data.draw(hnp.arrays(np.bool_, (h, w)))
        img = data.draw(uint8_img(h, w))
        before = img.copy()
        out, mask = quiet(F.sky_fill, img, obs, chase, model)[0]
        assert out.shape == (h, w, 3) and out.dtype == np.uint8 and mask.shape == (h, w) and mask.dtype == np.bool_
        assert not (mask & obs).any() and same(img, before), "sky touched an observed pixel / mutated input"
        assert same(out[~mask], before[~mask])
        out2, mask2 = quiet(F.sky_fill, img, obs, chase, model)[0]
        assert same(out, out2) and same(mask, mask2)

    @add
    @SETTINGS(60)
    @given(chase=chase_cams(30), radius=st.sampled_from([1e-6, 1.0, 25.0, 1e6]), gz=st.sampled_from([0.0, -3.0, 1e9, -1e9]),
           dk=st.sampled_from([0.0, 0.55, 1.0, 3.0]), data=st.data())
    def prop_shadow(chase, radius, gz, dk, data):
        h, w = chase.height, chase.width
        taken = data.draw(hnp.arrays(np.bool_, (h, w)))
        img = data.draw(uint8_img(h, w))
        before = img.copy()
        col = data.draw(st.tuples(*[st.integers(0, 255)] * 3))
        (out, mask), _ = quiet(F.shadow_fill, img, taken, chase, col, radius, gz, dk)
        assert out.shape == (h, w, 3) and out.dtype == np.uint8 and mask.shape == (h, w) and mask.dtype == np.bool_
        assert not (mask & taken).any() and same(img, before)
        assert same(out[~mask], before[~mask]), "shadow changed a pixel outside its mask"

    # --- world memory ------------------------------------------------------------------------
    @st.composite
    def memory_ops(draw):
        ops = []
        for _ in range(draw(st.integers(1, 6))):
            n = draw(st.sampled_from([0, 1, 5, 30]))
            e = st.one_of(st.floats(-20.0, 20.0), st.floats(-2e5, 2e5), st.sampled_from([float("nan"), float("inf"), -1e30, 0.0]))
            pts = np.array(draw(st.lists(st.tuples(e, e, e), min_size=n, max_size=n)), np.float64).reshape(n, 3)
            rgb = draw(hnp.arrays(np.uint8, (n, 3)))
            foot = draw(hnp.arrays(np.float64, (n,), elements=st.floats(0.0, 2.0)))
            veh = draw(st.one_of(st.none(), hnp.arrays(np.bool_, (n,))))
            t = draw(st.one_of(st.floats(-1e3, 1e3), st.sampled_from([0.0, 5.0, 5.0, 1e9])))  # repeated / backwards / jumping clocks
            ops.append((pts, rgb, foot, t, veh))
        return ops

    @add
    @SETTINGS(80)
    @given(ops=memory_ops(), vox=st.sampled_from([0.01, 0.1, 5.0]), age=st.sampled_from([0.5, 10.0, 1e4]),
           mv=st.integers(1, 40), margin=st.sampled_from([0.5, 1.5]))
    def prop_world_memory(ops, vox, age, mv, margin):
        mem = F.WorldMemory(voxel_m=vox, max_age_s=age, max_voxels=mv, veh_margin_m=margin)
        clone = F.WorldMemory(voxel_m=vox, max_age_s=age, max_voxels=mv, veh_margin_m=margin)
        for pts, rgb, foot, t, veh in ops:
            snap = pts.copy()
            kept, _ = quiet(mem.add, pts, rgb, foot, t, veh)
            clone.add(pts.copy(), rgb.copy(), foot.copy(), t, None if veh is None else veh.copy())
            assert same(pts, snap), "input mutated"
            assert 0 <= kept <= len(pts) and len(mem) <= mv
            p, c, f, ts = mem.points()
            assert p.shape == (len(mem), 3) and c.shape == (len(mem), 3) and c.dtype == np.uint8 and f.shape == ts.shape == (len(mem),)
            assert np.isfinite(p).all() and np.isfinite(f).all() and np.isfinite(ts).all()
            assert len(np.unique(mem._keys)) == len(mem), "two entries share a voxel"
            pw, _, _, tw = mem.points(t)
            assert (float(t) - tw <= age).all() and len(pw) <= len(mem)
            if veh is not None and veh.any():  # in an empty store: no vehicle point, nor anything in its margin cell, is kept
                solo = F.WorldMemory(voxel_m=vox, max_age_s=age, max_voxels=max(mv, len(pts) + 1), veh_margin_m=margin)
                quiet(solo.add, pts, rgb, foot, t, veh)
                vp = pts[veh & (np.abs(pts) < 1e6).all(axis=1)]  # (|x| >= 1e6 would overflow this check's own int64 cells)
                sp = solo.points()[0]
                if len(vp) and len(sp):
                    q = np.floor(sp / margin).astype(np.int64)
                    vq = np.floor(vp / margin).astype(np.int64)
                    assert not (np.abs(q[:, None, :] - vq[None, :, :]).max(axis=2) <= 1).any(), "stored a point next to a vehicle point"
        assert same(mem._keys, clone._keys) and same(mem._pos, clone._pos) and same(mem._t, clone._t), "not deterministic"

    @add
    @SETTINGS(60)
    @given(n=st.sampled_from([0, 1, 40]), chase=chase_cams(30), dil=st.sampled_from([0, 1, 8]), data=st.data())
    def prop_render_memory_and_fill(n, chase, dil, data):
        e = st.one_of(st.floats(-60.0, 60.0), st.sampled_from([float("nan"), float("inf"), 1e30]))
        pts = np.array(data.draw(st.lists(st.tuples(e, e, e), min_size=n, max_size=n)), np.float64).reshape(n, 3)
        rgb = data.draw(hnp.arrays(np.uint8, (n, 3)))
        foot = data.draw(hnp.arrays(np.float64, (n,), elements=st.floats(0.0, 3.0)))
        age = data.draw(hnp.arrays(np.float64, (n,), elements=st.floats(-1e3, 1e3)))
        h, w = chase.height, chase.width
        obs = data.draw(hnp.arrays(np.bool_, (h, w)))
        layer, _ = quiet(F.render_memory, pts, rgb, foot, age, chase, obs, dil)
        check_layers(layer, h, w, chase.near_m, chase.far_m, label=True)
        img = data.draw(uint8_img(h, w))
        before = img.copy()
        out, filled = F.fill_unobserved(img, obs, layer)
        assert out.dtype == np.uint8 and out.shape == (h, w, 3) and not (filled & obs).any() and same(img, before)
        assert same(out[obs], before[obs]), "memory fill painted over an observed pixel"
        assert same(out[~filled], before[~filled])
        layer2, _ = quiet(F.render_memory, pts, rgb, foot, age, chase, obs, dil)
        assert same_obj(layer, layer2)

    # --- pixel-anchored oracles (points are built from chase pixels, so frustum edges are exercised) ---
    @st.composite
    def pixel_points(draw, chase):
        """World points that project to chase pixel centres (u, v in -2..w+1, so edge pixels and just-outside ones occur)."""
        n = draw(st.integers(0, 40))
        w, h = chase.width, chase.height
        us = np.array(draw(st.lists(st.integers(-2, w + 1), min_size=n, max_size=n)), np.float64).reshape(n)
        vs = np.array(draw(st.lists(st.integers(-2, h + 1), min_size=n, max_size=n)), np.float64).reshape(n)
        zs = np.array(draw(st.lists(st.one_of(st.floats(0.5, 50.0), st.sampled_from([0.04, 0.06, 1e3])), min_size=n, max_size=n)),
                      np.float64).reshape(n)
        cam = np.stack([(us + 0.5 - chase.cx) / chase.fx * zs, -(vs + 0.5 - chase.cy) / chase.fy * zs, zs], axis=1)
        pts = np.asarray(chase.pos) + cam @ chase.rotation_matrix()
        return pts, us.astype(np.int64), vs.astype(np.int64), zs

    @add
    @SETTINGS(100)
    @given(chase=chase_cams(24), data=st.data())
    def prop_render_splats_pixel_oracle(chase, data):
        """Points built on pixel centres land exactly there: in-frame iff 0<=u<w, 0<=v<h and near<z<=far; nearest wins."""
        pts, us, vs, zs = data.draw(pixel_points(chase))
        cols = data.draw(hnp.arrays(np.uint8, (len(pts), 3)))
        labels = data.draw(hnp.arrays(np.int32, (len(pts),)))
        res, _ = quiet(F.render_splats, pts, cols, np.zeros(len(pts)), chase, labels=labels)
        best: dict[tuple[int, int], int] = {}
        n_in = 0
        for i in range(len(pts)):
            z = zs[i]
            if abs(z - chase.near_m) < 1e-6 or abs(z - chase.far_m) < 1e-6 * max(1.0, z):
                assume(False)
            if not (chase.near_m < z <= chase.far_m and 0 <= us[i] < chase.width and 0 <= vs[i] < chase.height):
                continue
            n_in += 1
            k = (int(vs[i]), int(us[i]))
            if k not in best or z < zs[best[k]] or (z == zs[best[k]] and i > best[k]):
                best[k] = i
            elif abs(z - zs[best[k]]) <= 1e-9 * max(1.0, z) and z != zs[best[k]]:
                assume(False)
        assert res.point_count == n_in
        assert int(res.observed.sum()) == len(best)
        for (v, u), i in best.items():
            assert res.observed[v, u] and (res.rgb[v, u] == cols[i]).all() and res.label[v, u] == labels[i]
            assert abs(float(res.depth_m[v, u]) - zs[i]) <= 1e-6 * max(1.0, zs[i])

    @add
    @SETTINGS(80)
    @given(chase=chase_cams(24), dil=st.sampled_from([0, 2]), data=st.data())
    def prop_render_memory_equals_splats_on_unobserved(chase, dil, data):
        """render_memory == render_splats of exactly the points whose pixel is within ``dil`` of an unobserved pixel."""
        pts, us, vs, zs = data.draw(pixel_points(chase))
        n = len(pts)
        rgb = data.draw(hnp.arrays(np.uint8, (n, 3)))
        foot = data.draw(hnp.arrays(np.float64, (n,), elements=st.floats(0.0, 1.0)))
        age = data.draw(hnp.arrays(np.float64, (n,), elements=st.floats(-50.0, 50.0)))
        obs = data.draw(hnp.arrays(np.bool_, (chase.height, chase.width)))
        for z in zs:
            if abs(z - chase.near_m) < 1e-6 or abs(z - chase.far_m) < 1e-6 * max(1.0, z):
                assume(False)
        layer, _ = quiet(F.render_memory, pts, rgb, foot, age, chase, obs, dil)
        h, w = chase.height, chase.width
        sel = []
        for i in range(n):
            if chase.near_m < zs[i] <= chase.far_m and 0 <= us[i] < w and 0 <= vs[i] < h:
                v0, v1, u0, u1 = max(0, vs[i] - dil), min(h, vs[i] + dil + 1), max(0, us[i] - dil), min(w, us[i] + dil + 1)
                if (~obs[v0:v1, u0:u1]).any():  # a pixel within dil (Chebyshev) is unobserved
                    sel.append(i)
        sel = np.array(sel, np.int64)
        want, _ = quiet(F.render_splats, pts[sel], rgb[sel], np.maximum(foot[sel], F.MEMORY_FOOT_VOXEL_FACTOR * F.MEMORY_VOXEL_M), chase,
                        labels=np.rint(age[sel] * 1000.0).astype(np.int32))
        assert same_obj(layer, want), "render_memory is not splats of the near-unobserved memory points"

    @add
    @SETTINGS(60)
    @given(chase=chase_cams(30), radius=st.sampled_from([1.0, 25.0, 300.0]), gz=st.sampled_from([0.0, -2.0, 1.5]),
           dk=st.sampled_from([0.0, 0.55, 1.0]), data=st.data())
    def prop_shadow_oracle(chase, radius, gz, dk, data):
        h, w = chase.height, chase.width
        taken = data.draw(hnp.arrays(np.bool_, (h, w)))
        img = data.draw(uint8_img(h, w))
        col = np.array(data.draw(st.tuples(*[st.integers(0, 255)] * 3)), np.float64)
        out, mask = F.shadow_fill(img, taken, chase, tuple(col), radius, gz, dk)
        # independent geometry: ray through each pixel centre, ground-plane hit, horizontal distance from the ego origin
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        d = ((xs + 0.5 - chase.cx) / chase.fx)[..., None] * np.asarray(chase.right) + (-(ys + 0.5 - chase.cy) / chase.fy)[..., None] * np.asarray(chase.up) + np.asarray(chase.fwd)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        hit = d[..., 2] < -1e-6
        t = np.where(hit, (gz - chase.pos[2]) / np.where(hit, d[..., 2], 1.0), 0.0)
        gx, gy = chase.pos[0] + t * d[..., 0], chase.pos[1] + t * d[..., 1]
        r = np.hypot(gx, gy)
        alpha = np.where(hit, np.clip((radius - r) / (0.4 * radius), 0.0, 1.0), 0.0)
        edge = np.abs(alpha - F.SHADOW_MIN_ALPHA) < 1e-9
        want = ~taken & (alpha >= F.SHADOW_MIN_ALPHA)
        assert (mask[~edge] == want[~edge]).all(), "shadow mask differs from the ground-plane geometry"
        # default arguments are the documented constants
        o3, m3 = F.shadow_fill(img, taken, chase, tuple(col), F.SHADOW_RADIUS_M, 0.0, F.SHADOW_DARKEN)
        o4, m4 = F.shadow_fill(img, taken, chase, tuple(col))
        assert same(o3, o4) and same(m3, m4), "shadow_fill defaults differ from SHADOW_RADIUS_M / ground_z=0 / SHADOW_DARKEN"
        sel = mask & ~edge
        if sel.any():  # the blend is a convex combination of the pixel and the darkened ground colour
            lo = np.minimum(img[sel].astype(np.float64), col * dk) - 1.0
            hi = np.maximum(img[sel].astype(np.float64), col * dk) + 1.0
            assert ((out[sel] >= lo) & (out[sel] <= hi)).all()

    @add
    @SETTINGS(60)
    @given(r1=st.integers(0, F.SKY_EL_BINS - 1), r2=st.integers(0, F.SKY_EL_BINS - 1), ca=st.tuples(*[st.integers(0, 255)] * 3),
           cb=st.tuples(*[st.integers(0, 255)] * 3))
    def prop_sky_two_bands(r1, r2, ca, cb):
        """Sky samples at two elevation rows come back as those colours at the row centres; rows between blend between them."""
        assume(abs(r1 - r2) >= 2)
        binw = (F.SKY_EL_MAX_DEG - F.SKY_EL_MIN_DEG) / F.SKY_EL_BINS

        def ring(row, col, n=F.SKY_MIN_SAMPLES):
            el = math.radians(F.SKY_EL_MIN_DEG + (row + 0.5) * binw)
            az = np.linspace(-math.pi + 0.01, math.pi - 0.01, n)
            d = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.full(n, math.sin(el))], axis=1)
            return d, np.tile(np.asarray(col, np.uint8), (n, 1))

        da, ra = ring(r1, ca)
        db, rb = ring(r2, cb)
        model = F.SkyModel.from_samples(np.concatenate([da, db]), np.concatenate([ra, rb]))
        assert model.source == "camera"
        got_a = model.colors(da[:1]).astype(int)[0]
        got_b = model.colors(db[:1]).astype(int)[0]
        assert (np.abs(got_a - np.asarray(ca)) <= 1).all() and (np.abs(got_b - np.asarray(cb)) <= 1).all(), (got_a, ca, got_b, cb)
        lo, hi = np.minimum(ca, cb) - 1, np.maximum(ca, cb) + 1
        mid_row = (r1 + r2) // 2
        dm, _ = ring(mid_row, ca)
        gm = model.colors(dm[:1]).astype(int)[0]
        assert ((gm >= lo) & (gm <= hi)).all(), "interpolated sky left the [A, B] colour interval"

    @add
    @SETTINGS(60)
    @given(src=source_cams(max_side=8), data=st.data(), black=st.booleans())
    def prop_c_self_render_identity(src, data, black):
        """Rendering a view from its own pose (radius 0) gives back every valid pixel exactly (observed, rgb, depth)."""
        h, w = src.height, src.width
        depth = data.draw(hnp.arrays(np.float32, (h, w), elements=depth_elem))
        rgb = data.draw(black_img(h, w) if black else uint8_img(h, w))
        mask = data.draw(st.one_of(st.none(), hnp.arrays(np.bool_, (h, w))))
        view = C.DepthColorView(src, rgb, depth, mask)
        chase = replace(src, cam_id="chase", near_m=src.near_m * 0.5, far_m=src.far_m * 2.0)
        d = depth.astype(np.float64)
        valid = np.isfinite(d) & (d > 0) & (d >= src.near_m) & (d <= src.far_m)
        if mask is not None:
            valid &= mask
        # depths that fall within float noise of the chase clip planes or that are too small/large to survive
        # the float64 round trip are skipped (the chase is the same camera, so only near/far differ)
        assume(not (valid & ((d < 1e-3) | (d > 1e6))).any())
        res, _ = quiet(C.render_chase_depth_billboards, [view], chase, billboard_radius_px=0)
        assert (res.observed == valid).all(), "observed != valid pixels"
        assert same(res.rgb[valid], rgb[valid]) and (res.depth_m[valid] > 0).all()
        assert np.allclose(res.depth_m[valid].astype(np.float64), d[valid], rtol=1e-5)

    # --- rv_a_gen (path A): small sizes, python splat loop -----------------------------------
    @add
    @SETTINGS(25)
    @given(h=st.integers(1, 6), w=st.integers(1, 6), data=st.data(), nmax=st.sampled_from([1, 5, 100]),
           cam=chase_cams(16))
    def prop_a_gen_roundtrip(h, w, data, nmax, cam):
        depth = data.draw(hnp.arrays(np.float32, (h, w), elements=depth_elem))
        rgb = data.draw(uint8_img(h, w))
        K = np.array([[max(1.0, w), 0, w / 2.0], [0, max(1.0, w), h / 2.0], [0, 0, 1.0]])
        g, _ = quiet(A.generate_sh0, depth, rgb, K, n_max=nmax)
        assert g.n <= nmax
        for a in (g.means, g.scales, g.quats, g.opacity, g.sh0):
            assert a.dtype == np.float32 and np.isfinite(a).all()
        k2 = np.array([[cam.fx, 0, cam.cx], [0, cam.fy, cam.cy], [0, 0, 1.0]])
        w2c = A.look_at_w2c(np.array([0.0, -8.0, 3.0]), np.array([0.0, 0.0, 0.0]), down=np.array([0.0, 0.0, -1.0]))
        cc = A.ChaseCam(K=k2, w2c=w2c, width=cam.width, height=cam.height)
        res, _ = quiet(A.render_sh0, g, cc)
        assert res.rgb.shape == (cam.height, cam.width, 3) and res.rgb.dtype == np.uint8
        assert res.depth_m.dtype == np.float32 and np.isfinite(res.depth_m).all() and res.alpha.dtype == np.float32
        assert np.isfinite(res.alpha).all() and (res.alpha >= 0).all() and (res.alpha <= 1).all()
        assert (res.depth_m[~res.observed] == 0).all() and (res.rgb[~res.observed] == np.asarray(A.UNKNOWN_RGB, np.uint8)).all()
        res2, _ = quiet(A.render_sh0, g, cc)
        assert same(res.rgb, res2.rgb) and same(res.depth_m, res2.depth_m) and same(res.alpha, res2.alpha)

    return props


def same_obj_cloud(a: F.MergedCloud, b: F.MergedCloud) -> bool:
    return (same(a.pts, b.pts) and same(a.cols, b.cols) and same(a.foot, b.foot) and same(a.labels, b.labels)
            and same(a.cam_index, b.cam_index) and a.used_cams == b.used_cams)


PROPS = _build_props()


# ---------------------------------------------------------------------------------------------
# example checks (no hypothesis needed)
# ---------------------------------------------------------------------------------------------
def _pipeline_once(seed: int = 0, side: tuple[int, int] = (32, 40)) -> bytes:
    """The whole far-chase tick (8 cams -> splats -> memory -> sky -> shadow -> ribbon) on synthetic frames."""
    rng = np.random.default_rng(seed)
    h, w = side
    chase = C.chase_pose_preset("far", 160, 90)
    items = []
    for k, cid in enumerate(F.RV_FAR_RIG):
        cam = pose(cid, (0.0, 1.0 + 0.1 * k, 1.3), 45.0 * k, -5.0, 70.0, w, h, far=F.RV_FAR_UNBOUNDED_M)
        depth = rng.uniform(1.0, 80.0, (h, w)).astype(np.float32)
        depth[rng.random((h, w)) < 0.2] = np.nan
        items.append((cid, F.SourceFrame(cam, rng.integers(0, 256, (h, w, 3), dtype=np.uint8), depth, stride=1), None))
    cloud = F.merge_cameras(items)
    sc = F.render_splats(cloud.pts, cloud.cols, cloud.foot, chase, labels=cloud.labels)
    mem = F.WorldMemory(max_voxels=50_000)
    mem.add(cloud.pts, cloud.cols, cloud.foot, 0.0)
    pw, mc, mf, ts = mem.points(1.0)
    layer = F.render_memory(pw, mc, mf, F.WorldMemory.age_s(ts, 1.0), chase, sc.observed)
    img, filled = F.fill_unobserved(sc.rgb, sc.observed, layer)
    _sky_d, _sky_c = [], []  # sky samples spread over every elevation row: empty rows would make from_samples
    for _el in np.linspace(-25.0, 85.0, F.SKY_EL_BINS):  # interpolate row by row (O(rows*bins) python np.interp)
        for _az in np.linspace(-179.0, 179.0, F.SKY_AZ_BINS):
            _e, _a = math.radians(_el), math.radians(_az)
            _sky_d.append([math.cos(_e) * math.sin(_a), math.cos(_e) * math.cos(_a), math.sin(_e)])
            _sky_c.append([200, 210, 230])
    img, sky = F.sky_fill(img, sc.observed | filled, chase, F.SkyModel.from_samples(np.array(_sky_d), np.array(_sky_c, np.uint8)))
    img, sh = F.shadow_fill(img, sc.observed | filled | sky, chase, (90, 90, 90))
    track = np.stack([np.zeros(60), np.linspace(2.4, 100.0, 60), np.zeros(60)], axis=1)
    r, a, d = F.render_ribbon_layer(track, chase, sc.depth_m, sc.observed, scene_height_m=sc.height_m)
    return F.composite_ribbon(img, r, a).tobytes() + d.tobytes()


def check_rss_bounded_repeated_calls() -> None:
    """R: 20 repeated full-pipeline calls return to baseline; one call's peak stays under PEAK_BYTES."""
    first = _pipeline_once()
    assert _pipeline_once() == first, "pipeline not deterministic"
    for _ in range(1):
        _pipeline_once()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    for _ in range(20):
        assert _pipeline_once() == first
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert cur - base < LEAK_BYTES, f"traced memory grew {(cur - base) / 1024:.0f} KiB over 20 calls"
    assert peak - base < PEAK_BYTES, f"pipeline peak {(peak - base) / 2**20:.0f} MiB"
    print(f"check_rss_bounded_repeated_calls: growth {(cur - base) / 1024:.1f} KiB, peak {(peak - base) / 2**20:.1f} MiB OK")


def check_world_memory_bounded() -> None:
    """R: 150 batches of 400 random points never push a max_voxels=1000 store past 1000 or leak."""
    rng = np.random.default_rng(1)
    mem = F.WorldMemory(max_voxels=1000, max_age_s=1e9)
    for i in range(20):
        mem.add(rng.uniform(-50, 50, (400, 3)), rng.integers(0, 256, (400, 3), dtype=np.uint8), rng.uniform(0, 1, 400), float(i))
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    for i in range(20, 170):
        mem.add(rng.uniform(-50, 50, (400, 3)), rng.integers(0, 256, (400, 3), dtype=np.uint8), rng.uniform(0, 1, 400), float(i))
        assert len(mem) <= 1000
    cur = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    assert len(mem) == 1000 and cur - base < LEAK_BYTES, (len(mem), cur - base)
    print("check_world_memory_bounded: OK")


def check_max_point_counts() -> None:
    """Point counts 0, 1 and the maximum (C.MAX_POINTS) through the C billboard path keep shapes fixed."""
    chase = pose("chase", (0.0, -8.0, 4.0), 0.0, -20.0, 60.0, 64, 36, far=100.0)
    for side in (1, 7, 1000):  # 1 px, 49 px, 1,000,000 px -> capped at MAX_POINTS
        src = pose("main", (0.0, 0.0, 1.0), 0.0, 0.0, 60.0, side, side, far=1e6)
        depth = np.full((src.height, src.width), 20.0, np.float32)
        rgb = np.full((src.height, src.width, 3), 9, np.uint8)
        tracemalloc.start()
        res = C.render_chase_depth_billboards([C.DepthColorView(src, rgb, depth)], chase, billboard_radius_px=1, max_points=C.MAX_POINTS)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        check_layers(res, 36, 64, chase.near_m, chase.far_m)
        assert res.point_count <= C.MAX_POINTS and peak < PEAK_BYTES, (side, res.point_count, peak)
    res0 = C.render_chase_depth_billboards([], chase)
    assert res0.point_count == 0 and not res0.observed.any()
    print("check_max_point_counts: OK")


def check_dropped_and_repeated_frames() -> None:
    """Dropped (missing / all-NaN / None-stale) and repeated frames: same cloud for a repeated frame, no crash."""
    src = pose("main", (0.0, 1.0, 1.3), 0.0, -5.0, 60.0, 8, 6, far=F.RV_FAR_UNBOUNDED_M)
    fr = F.SourceFrame(src, np.full((6, 8, 3), 5, np.uint8), np.full((6, 8), 30.0, np.float32))
    nan_fr = replace(fr, depth_m=np.full((6, 8), np.nan, np.float32))
    a = F.merge_cameras([("main", fr, None)])
    b = F.merge_cameras([("main", fr, None)])  # repeated frame / timestamp
    assert same_obj_cloud(a, b) and a.pts.shape[0] == 48
    for items in ([], [("main", nan_fr, None)]):
        c = F.merge_cameras(items)
        assert c.pts.shape == (0, 3) and c.used_cams == () and c.cam_index.dtype == np.int8
    # a camera outside the rig is a ValueError, not a crash deeper down
    try:
        F.merge_cameras([("gt_depth", fr, None)])
    except ValueError:
        pass
    else:
        raise AssertionError("unknown camera accepted")
    # WorldMemory with repeated and backwards timestamps keeps the newest write per voxel
    mem = F.WorldMemory()
    p = np.array([[1.0, 2.0, 0.0]])
    mem.add(p, np.array([[1, 1, 1]], np.uint8), [0.5], 5.0)
    mem.add(p, np.array([[2, 2, 2]], np.uint8), [0.5], 5.0)
    mem.add(p, np.array([[3, 3, 3]], np.uint8), [0.5], 1.0)  # clock went backwards: still a write
    assert len(mem) == 1 and tuple(mem.points()[1][0]) == (3, 3, 3)
    print("check_dropped_and_repeated_frames: OK")


JUMP_CHILD = textwrap.dedent(
    """
    import resource, sys
    resource.setrlimit(resource.RLIMIT_AS, (2 << 30, 2 << 30))
    sys.path.insert(0, %(root)r)
    import numpy as np
    from python.viz import rv_far_view as F
    from python.viz import reality_view_c as C
    chase = C.chase_pose_preset("far", 64, 36)
    bad = 0
    for jump in (1e3, 1e4, 1e5, 1e6, 1e9):
        for track in (np.array([[0.0, 0.0, 0.0], [0.0, jump, 0.0]]), np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [jump, jump, 0.0]])):
            try:
                g = F.ribbon_samples(track)
                F.render_ribbon_layer(track, chase, np.zeros((36, 64), np.float32), np.zeros((36, 64), bool))
                assert g.shape[0] > 0 and np.isfinite(g).all() and g.shape[0] <= 250_000, g.shape
                near = g[np.hypot(g[:, 0], g[:, 1]) < 5.0]
                assert near.shape[0] > 0, "ribbon lost its start"
                print("OK", jump, g.shape[0])
            except BaseException as e:  # MemoryError / ValueError('Maximum allowed size exceeded') / assertion
                bad += 1
                print("BAD", jump, type(e).__name__, str(e)[:80])
    sys.exit(1 if bad else 0)
    """
)


def check_jumping_track_is_bounded() -> None:
    """R + X: a recorded pose jump (BeamNG reset / teleport) inside the ribbon horizon cannot blow memory."""
    try:
        import resource  # noqa: F401
    except ImportError:
        skip_check("jumping_track_is_bounded", "no resource module (RLIMIT_AS) on this OS")
        return
    r = subprocess.run([sys.executable, "-c", JUMP_CHILD % {"root": str(ROOT)}], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f"jumping track not bounded (rc={r.returncode}):\n{r.stdout}\n{r.stderr[-400:]}"
    print("check_jumping_track_is_bounded: OK")


def _run_hypothesis_props_or_skip() -> None:
    if given is not None:
        warnings.simplefilter("ignore", RuntimeWarning)  # numpy float->int casts of 1e30 / inf warn; the products mask those rows
        for prop in PROPS:
            prop()
            print(f"{prop.__name__}: holds OK")
        return
    if _ci_requires_hypothesis():
        raise SystemExit("FAIL hypothesis_properties: hypothesis is not installed under CI (requirements-dev.txt pins it).")
    skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")


def main() -> None:
    check_dropped_and_repeated_frames()
    check_max_point_counts()
    check_world_memory_bounded()
    _run_hypothesis_props_or_skip()
    if os.environ.get("RV_PROPS_FAST") != "1":  # mutation runs skip the two slow checks and rerun survivors with them
        check_rss_bounded_repeated_calls()
        check_jumping_track_is_bounded()
    check_ribbon_truncation_is_visible()
    check_input_guards()
    print("test_rv_render_props: OK")




# Pytest entrypoints
def test_dropped_and_repeated_frames() -> None:
    check_dropped_and_repeated_frames()


def test_max_point_counts() -> None:
    check_max_point_counts()


def test_world_memory_bounded() -> None:
    check_world_memory_bounded()


def test_rss_bounded_repeated_calls() -> None:
    check_rss_bounded_repeated_calls()


def test_jumping_track_is_bounded() -> None:
    check_jumping_track_is_bounded()


def test_ribbon_truncation_is_visible() -> None:
    check_ribbon_truncation_is_visible()


def test_input_guards() -> None:
    check_input_guards()


def test_hypothesis_props() -> None:
    _run_hypothesis_props_or_skip()


def check_ribbon_truncation_is_visible() -> None:
    """The RIBBON_MAX_LEN_M cap must not truncate silently: ribbon_samples returns a RibbonSamples array that
    carries ``truncated_runs`` (finite runs longer than the cap) and ``truncated_m`` (metres dropped), also recorded in ``F.RIBBON_TRUNCATION``; render_ribbon_layer records the same. Short tracks report 0 / 0.0."""
    assert F.RIBBON_MAX_LEN_M == 2000.0
    short = np.stack([np.zeros(20), np.linspace(0.0, 100.0, 20), np.zeros(20)], axis=1)
    g = F.ribbon_samples(short)
    assert isinstance(g, np.ndarray) and g.shape[1] == 3
    assert (g.truncated_runs, g.truncated_m) == (0, 0.0), (g.truncated_runs, g.truncated_m)
    assert (F.RIBBON_TRUNCATION.runs, F.RIBBON_TRUNCATION.metres) == (0, 0.0)
    # one run of 3000 m: first 2000 m kept, 1000 m dropped
    long_track = np.array([[0.0, 0.0, 0.0], [0.0, 3000.0, 0.0]])
    g = F.ribbon_samples(long_track)
    assert g.truncated_runs == 1 and abs(g.truncated_m - 1000.0) < 1e-6, (g.truncated_runs, g.truncated_m)
    assert g.shape[0] == (int(2000.0 / F.RIBBON_STEP_M) + 1) * len(np.arange(-F.RIBBON_WIDTH_M / 2, F.RIBBON_WIDTH_M / 2 + 1e-9, F.RIBBON_STEP_M)), g.shape
    assert (F.RIBBON_TRUNCATION.runs, F.RIBBON_TRUNCATION.metres) == (1, g.truncated_m)
    # exactly the cap is not truncated; two runs, one long (NaN row separates them)
    g = F.ribbon_samples(np.array([[0.0, 0.0, 0.0], [0.0, 2000.0, 0.0]]))
    assert g.truncated_runs == 0
    two = np.array([[0.0, 0.0, 0.0], [0.0, 500.0, 0.0], [np.nan, np.nan, np.nan], [0.0, 600.0, 0.0], [0.0, 3100.0, 0.0]])
    g = F.ribbon_samples(two)
    assert g.truncated_runs == 1 and abs(g.truncated_m - 500.0) < 1e-6, (g.truncated_runs, g.truncated_m)
    # render_ribbon_layer goes through ribbon_samples and records the same numbers
    chase = C.chase_pose_preset("far", 64, 36)
    F.render_ribbon_layer(long_track, chase, np.zeros((36, 64), np.float32), np.zeros((36, 64), bool))
    assert F.RIBBON_TRUNCATION.runs == 1 and abs(F.RIBBON_TRUNCATION.metres - 1000.0) < 1e-6
    print("check_ribbon_truncation_is_visible: OK")


def _expect_error(exc_types, fn, *a, what: str, **k) -> None:
    try:
        fn(*a, **k)
    except exc_types as e:
        assert str(e).strip(), f"{what}: error has no message"
        return
    except BaseException as e:  # a crash deep inside (IndexError / AttributeError / TypeError from numpy)
        raise AssertionError(f"{what}: raised {type(e).__name__}: {str(e)[:100]}") from None
    raise AssertionError(f"{what}: accepted")


def check_input_guards() -> None:
    """Out-of-contract inputs get a clear early ValueError/TypeError with a message, never a crash deep inside:
    a None frame into merge_cameras and into the C-path render, a NaN ray direction into SkyModel.colors, a 0-d
    recorded depth into recorded_depth_to_m. Valid inputs are unaffected (checked by the property tests)."""
    src = pose("main", (0.0, 1.0, 1.3), 0.0, -5.0, 60.0, 8, 6, far=F.RV_FAR_UNBOUNDED_M)
    fr = F.SourceFrame(src, np.full((6, 8, 3), 5, np.uint8), np.full((6, 8), 30.0, np.float32))
    _expect_error(ValueError, F.merge_cameras, [("main", None, None)], what="merge_cameras(None frame)")
    _expect_error(ValueError, F.merge_cameras, [("main", fr, None), ("wide", None, None)], what="merge_cameras(one None frame)")
    chase = pose("chase", (0.0, -8.0, 4.0), 0.0, -20.0, 60.0, 32, 18, far=100.0)
    _expect_error(ValueError, C.render_chase_depth_billboards, [None], chase, what="C render([None])")
    _expect_error(ValueError, C.render_chase_depth_billboards, [C.DepthColorView(src, fr.rgb, fr.depth_m), None], chase,
                  what="C render([view, None])")
    model = F.SkyModel._fallback()
    _expect_error(ValueError, model.colors, np.array([[np.nan, 0.0, 0.0]]), what="SkyModel.colors(NaN dir)")
    _expect_error(ValueError, model.colors, np.array([[0.0, 1.0, 0.0], [0.0, np.nan, 1.0]]), what="SkyModel.colors(one NaN dir)")
    _expect_error((ValueError, TypeError), F.recorded_depth_to_m, np.uint16(500), 100.0, what="recorded_depth_to_m(0-d)")
    # unchanged behaviour on good input: valid dirs, 2-d depth, empty dirs
    assert model.colors(np.array([[0.0, 1.0, 0.0]])).shape == (1, 3) and model.colors(np.zeros((0, 3))).shape == (0, 3)
    assert F.recorded_depth_to_m(np.array([[500, 0]], np.uint16), 100.0).shape == (1, 2)
    assert F.merge_cameras([("main", fr, None)]).pts.shape[0] == 48
    print("check_input_guards: OK")


if __name__ == "__main__":
    main()
