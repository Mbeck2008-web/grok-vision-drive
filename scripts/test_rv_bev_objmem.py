#!/usr/bin/env python3
"""Offline checks for rv-bev-objmem: 15 s RV memory + hidden-object memory fed ONLY to the BEV conditioning.

Prereg: docs/rv_bev_objmem_prereg.md (committed before this file and before the code).
O1 (AC1) one age constant 15.0 s: rv_far_view.MEMORY_MAX_AGE_S is the only literal; BevMemory / WorldMemory / ObjectMemory default to it.
O2 (AC2, AC5) a car seen at two ticks then hidden persists at the constant-velocity position, confidence 1 - age / 15.
O3 (AC2, AC5) contradicted -> dropped: live non-vehicle points inside the propagated footprint drop it; points elsewhere or above it do not.
O4 (AC2, AC5) > 15 s -> gone (14.9 s present with conf 1/150; 15.0 s and later gone, also pruned on ingest).
O5 (AC5) held-out cam never ingested: unit (held_out_source) and through fuse_conditioning on the synthetic clip (noise / delete the target
   cam -> byte-identical channels). O5c (prereg addendum 2, restores the O5 property): a car whose points come only from the held-out target
   cam (reported in used_cams, in the warm-up ticks or in the live tick) -> HoldoutLeak, never an object; the same car from a source cam -> 1 object.
O6 (AC5) deterministic: shuffled point order and reruns give byte-identical boxes; association keeps ids inside the 3 m gate.
O7 (AC3) flag OFF byte-identical (default == object_memory=False); ON changes nothing but the 3 appended planes (depth, bev[..., :4], geo equal).
O8 (AC3) channel geometry: a pixel whose ray crosses the box behind an occluder gets the box confidence; vx / vy in the ego frame
   (shifted and rotated world frame); pixels off the box are 0.
O9 (AC4) splat/dot render byte-identity for a clip with nothing older than 10 s: default (15 s) render == the same render with a 10 s memory
   (relative, host-independent); where the host reproduces the sha256 recorded at base 938903c (the box) that absolute pin is asserted as well.
O10 (AC isolation) only python/viz/rv_diff_cond.py, the AC1 eval script and this test import rv_obj_memory; render modules import neither
    it nor rv_diff_cond; rv_obj_memory imports numpy / stdlib + the age constant from rv_bev_densify (addendum 2 erratum), nothing else.
O11 (AC1 measurement validity) the eval's incremental per-cam memories == fresh BevMemory warm-ups (cap 10 and 15, binding clock).
O12 (addendum 2 A2-1, Skeptic 1) partial view: a stationary car seen whole then half hidden keeps v ~ 0 and stays within 1.5 m for 14.9 s; a car
    moving at 5 m/s that is then only half visible keeps its 5 m/s track (centre within 1.5 m at +3 s). Fails on fd2646d (centroid-jump velocity).
O13 (A2-6) 10-15 s render regime (O9 spans 5.5 s only): same clip, clock x3 (16.5 s): default render == the 15 s memory render, the 10 s memory render
    differs (relative); absolute recorded hashes (10 s one == base 938903c default) asserted only where the host reproduces the base sha256.  O14 (A2-3) AC1 tail report on a synthetic per-pair list.
"""
from __future__ import annotations

import ast
import hashlib
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None

CAR = 5
VEH = {5}
RENDER_HASH_938903C = "66cc778beb9610c7d28ac09894d21635c3c8caf9473b808294325baba441130c"
RENDER_HASH_X3_CAP15 = "7d4cd405038e6084b74e8f7a651eb7fd5b9f21e5ffe15405da00c67f90e75880"  # O13: default (15 s) render of the x3-clock preview clip
RENDER_HASH_X3_CAP10 = "fcf79d8b1d25430a382887e88c660cdc0c185d7b069062d5cd63981bdc9a81ae"  # O13: WorldMemory(max_age_s=10.0) render of the same clip == what base 938903c renders by default


def _car(cx, cy, L=4.5, W=1.8, H=1.5, step=0.2, yaw=0.0):
    """Surface points of a car box (top + 4 sides), world frame, label CAR."""
    hl, hw = L / 2, W / 2
    xs = np.arange(-hl, hl + 1e-9, step)
    ys = np.arange(-hw, hw + 1e-9, step)
    zs = np.arange(0.2, H + 1e-9, step)
    pts = []
    gx, gy = np.meshgrid(xs, ys)
    pts.append(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, H)], 1))
    for x in (-hl, hl):
        a, b = np.meshgrid(ys, zs)
        pts.append(np.stack([np.full(a.size, x), a.ravel(), b.ravel()], 1))
    for y in (-hw, hw):
        a, b = np.meshgrid(xs, zs)
        pts.append(np.stack([a.ravel(), np.full(a.size, y), b.ravel()], 1))
    p = np.concatenate(pts)
    c, s = np.cos(yaw), np.sin(yaw)
    p = np.stack([c * p[:, 0] - s * p[:, 1] + cx, s * p[:, 0] + c * p[:, 1] + cy, p[:, 2]], 1)
    return p, np.full(p.shape[0], CAR, np.int64)


def _ground(x0, x1, y0, y1, z=0.0, step=0.2, label=2):
    gx, gy = np.meshgrid(np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step))
    p = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], 1)
    return p, np.full(p.shape[0], label, np.int64)


def _cat(*parts):
    return np.concatenate([p for p, _ in parts]), np.concatenate([lab for _, lab in parts])


def _cut(part, xmin=None, xmax=None):
    """The visible part of (points, labels): keep x >= xmin / x <= xmax (an occluder hides the rest)."""
    p, lab = part
    m = np.ones(p.shape[0], bool)
    if xmin is not None:
        m &= p[:, 0] >= xmin
    if xmax is not None:
        m &= p[:, 0] <= xmax
    return p[m], lab[m]


def _ing(mem, parts, t, src=0, **kw):
    p, lab = _cat(*parts)
    mem.ingest(p, lab, np.full(p.shape[0], src, np.int64), t, vehicle_ids=VEH, **kw)


def check_o1_constant() -> None:
    from python.viz import rv_bev_densify as DZ
    from python.viz import rv_far_view as F
    from python.viz import rv_obj_memory as OM

    assert F.MEMORY_MAX_AGE_S == 15.0 and DZ.MEMORY_FILL_MAX_AGE_S == 15.0 and OM.OBJ_MAX_AGE_S == 15.0
    assert DZ.BevMemory().max_age_s == 15.0 and F.WorldMemory().max_age_s == 15.0 and OM.ObjectMemory().max_age_s == 15.0
    lits = []
    for rel in ("python/viz/rv_far_view.py", "python/viz/rv_bev_densify.py", "python/viz/rv_obj_memory.py"):
        tree = ast.parse((ROOT / rel).read_text())
        for node in ast.walk(tree):
            tgt = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if isinstance(node, ast.Assign) else None)
            if isinstance(tgt, ast.Name) and tgt.id in ("MEMORY_MAX_AGE_S", "MEMORY_FILL_MAX_AGE_S", "OBJ_MAX_AGE_S"):
                if isinstance(node.value, ast.Constant):
                    lits.append((rel, tgt.id, node.value.value))
    assert lits == [("python/viz/rv_far_view.py", "MEMORY_MAX_AGE_S", 15.0)], f"one literal only, got {lits}"
    print("O1 age cap: one literal (rv_far_view.MEMORY_MAX_AGE_S = 15.0); BevMemory / WorldMemory / ObjectMemory default to it OK")


def check_o2_persist() -> None:
    from python.viz import rv_obj_memory as OM

    m = OM.ObjectMemory()
    _ing(m, [_car(10.0, 20.0), _ground(-5, 5, 0, 5)], 0.0)
    _ing(m, [_car(12.5, 20.0), _ground(-5, 5, 0, 5)], 0.5)
    for k in range(1, 7):  # hidden: only ground far from the car's path
        _ing(m, [_ground(-5, 5, 0, 5)], 0.5 + 0.5 * k)
    b = m.query(3.5)
    assert len(b.ids) == 1, b
    assert abs(b.centre[0, 0] - 27.5) < 1e-6 and abs(b.centre[0, 1] - 20.0) < 1e-6, b.centre
    assert np.allclose(b.vel[0], [5.0, 0.0], atol=1e-9) and abs(b.conf[0] - (1.0 - 3.0 / 15.0)) < 1e-9, (b.vel, b.conf)
    assert abs(b.half[0, 0] - 2.25) < 0.01 and abs(b.half[0, 1] - 0.9) < 0.01 and abs(b.z1[0] - 1.5) < 1e-9, (b.half, b.z1)
    assert int(b.cls[0]) == CAR
    print(f"O2 hidden car persists: centre {b.centre[0].round(3).tolist()} (predicted 27.5, 20.0), v {b.vel[0].tolist()}, conf {b.conf[0]:.3f} OK")


def check_o3_contradicted() -> None:
    from python.viz import rv_obj_memory as OM

    def seen_two():
        m = OM.ObjectMemory()
        _ing(m, [_car(10.0, 20.0)], 0.0)
        _ing(m, [_car(12.5, 20.0)], 0.5)
        return m

    m = seen_two()  # predicted at t=1.0: x = 15.0; a live view shows road there -> dropped
    _ing(m, [_ground(12.0, 18.0, 18.5, 21.5)], 1.0)
    assert len(m.query(1.0).ids) == 0, "live road inside the predicted footprint must drop the object"
    m = seen_two()  # road elsewhere (old position, not the predicted one) -> kept
    _ing(m, [_ground(5.0, 11.0, 18.5, 21.5)], 1.0)
    assert len(m.query(1.0).ids) == 1, "road outside the predicted footprint is no contradiction"
    m = seen_two()  # canopy above the roof -> kept
    _ing(m, [_ground(12.0, 18.0, 18.5, 21.5, z=4.0, label=12)], 1.0)
    assert len(m.query(1.0).ids) == 1, "points above the box top are no contradiction"
    m = seen_two()  # a single seen cell is not enough
    _ing(m, [_ground(15.0, 15.1, 20.0, 20.1)], 1.0)
    assert len(m.query(1.0).ids) == 1, "one seen-empty cell (< 50 % / < 2 cells) is no contradiction"
    print("O3 contradicted -> dropped (road at the predicted footprint); road elsewhere / canopy above / one cell -> kept OK")


def check_o4_age() -> None:
    from python.viz import rv_obj_memory as OM

    m = OM.ObjectMemory()
    _ing(m, [_car(0.0, 30.0)], 100.0)
    b = m.query(114.9)
    assert len(b.ids) == 1 and abs(b.conf[0] - 0.1 / 15.0) < 1e-9, b.conf
    assert len(m.query(115.0).ids) == 0 and len(m.query(115.1).ids) == 0 and len(m.query(130.0).ids) == 0
    assert len(m.query(99.0).ids) == 0, "no answer before the object was seen"
    _ing(m, [_ground(-5, 5, 0, 5)], 115.2)
    assert len(m) == 0, "ingest prunes objects older than 15 s"
    print("O4 age: 14.9 s present (conf 1/150), >= 15 s gone (query and ingest prune) OK")


def check_o5_held_out_unit() -> None:
    from python.viz import rv_obj_memory as OM

    m = OM.ObjectMemory()
    _ing(m, [_car(0.0, 30.0)], 0.0, src=3, held_out_source=3)
    assert len(m) == 0 and len(m.query(0.0).ids) == 0, "held-out source points must never enter"
    _ing(m, [_car(0.0, 30.0)], 0.0, src=2, held_out_source=3)
    assert len(m) == 1
    try:
        m.ingest(np.zeros((1, 3)), np.array([CAR]), np.array([-1]), 1.0, vehicle_ids=VEH)
    except ValueError:
        pass
    else:
        raise AssertionError("non-camera points (source < 0: fills / memory) must be refused")
    print("O5a held-out source never ingested; non-camera points refused OK")


def _car_clip(tmp: Path, cams=("narrow", "main", "wide")) -> Path:
    import json

    import test_rv_far_preview as TFP

    clip_dir = TFP.build_clip(tmp)
    cj = json.loads((clip_dir / "sem_classes.json").read_text())
    cj["classes"]["5"] = "CAR"
    (clip_dir / "sem_classes.json").write_text(json.dumps(cj))
    for cid in cams:
        for f in sorted((clip_dir / "raw").glob(f"{cid}_sem/*/*.png")):
            a = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            a[5:9, 10:50] = 5
            assert cv2.imwrite(str(f), a)
    return clip_dir


def _car_p(P, target: str, peek_target: bool = False):
    """A gather stand-in: the real held-out gather + car-labelled points from a SOURCE camera at ticks 0..5 (world centre (-10, 4 + 2 t),
    hidden from tick 6). peek_target=True decides the car from the target cam's own sem file instead (must raise under the guard)."""
    from python.viz import rv_diff_cond as C
    from python.viz.rv_far_view import MergedCloud

    class CarP:
        def __getattr__(self, k):
            return getattr(P, k)

        @staticmethod
        def gather(clip, i, *a, **k):
            with C.held_out(P, target):
                cl, used = P.gather(clip, i, *a, **k)
            if peek_target:
                clip.frame_file(target, i, "_sem")
            if i > 5 or cl.pts.shape[0] == 0:
                return cl, used
            t = float(clip.t[i] - clip.t[0])
            wp, lab = _car(-10.0, 4.0 + 2.0 * t)
            ep = np.asarray(clip.to_origin(wp, i), np.float64)
            n = ep.shape[0]
            src = np.full(n, int(cl.cam_index[0]), cl.cam_index.dtype)
            return MergedCloud(np.concatenate([cl.pts, ep]), np.concatenate([cl.cols, np.zeros((n, 3), cl.cols.dtype)]),
                               np.concatenate([cl.foot, np.full(n, 0.2, cl.foot.dtype)]),
                               np.concatenate([cl.labels, lab.astype(cl.labels.dtype)]), np.concatenate([cl.cam_index, src]),
                               cl.used_cams), used

    return CarP()


def check_o5_held_out_export(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    clip_dir = _car_clip(tmp / "o5", cams=())  # CAR class in sem_classes; the car itself comes from a source cam (stand-in gather)
    PP = _car_p(P, "pillarL")

    def run():
        return C.fuse_conditioning(P.Clip(clip_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, object_memory=True, P=PP)

    d0, b0, i0 = run()
    clip = P.Clip(clip_dir)
    conf = 1.0 - float(clip.t[8] - clip.t[5]) / 15.0
    assert b0.shape == (64, 64, 7) and i0["obj_tracked"] == 1 and i0["obj_ticks_ingested"] == 9, i0
    vals = np.unique(b0[..., 4])
    assert i0["obj_px"] > 0 and all(v == 0.0 or abs(v - conf) < 1e-6 for v in vals.tolist()), (vals, conf, i0["obj_px"])
    rng = np.random.default_rng(7)
    for f in sorted((clip_dir / "raw").glob("pillarL*/*/*.png")):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        assert cv2.imwrite(str(f), rng.integers(0, np.iinfo(img.dtype).max, img.shape, dtype=img.dtype))
    d1, b1, i1 = run()
    assert d1.tobytes() == d0.tobytes() and b1.tobytes() == b0.tobytes() and i1["obj_tracked"] == i0["obj_tracked"]
    shutil.rmtree(clip_dir / "raw" / "pillarL_depth")
    shutil.rmtree(clip_dir / "raw" / "pillarL")
    d2, b2, _ = run()
    assert d2.tobytes() == d0.tobytes() and b2.tobytes() == b0.tobytes(), "deleting the held-out cam changed the object channels"
    peek_dir = _car_clip(tmp / "o5t", cams=())
    try:
        C.fuse_conditioning(P.Clip(peek_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, object_memory=True,
                            P=_car_p(P, "pillarL", peek_target=True))
    except C.HoldoutLeak:
        pass
    else:
        raise AssertionError("a car decided from the held-out target cam's own files must be refused (HoldoutLeak)")
    print(f"O5b held-out via fuse_conditioning: 1 object from a source cam (hidden 1.5 s, conf {conf:.3f}, {i0['obj_px']} px); "
          "noise / delete target -> byte-identical; a car read from the target cam's files raises HoldoutLeak OK")


def check_o6_deterministic() -> None:
    from python.viz import rv_obj_memory as OM

    ticks = [([_car(10.0, 20.0), _car(-8.0, 25.0, yaw=0.4), _ground(-5, 5, 0, 5)], 0.0),
             ([_car(11.0, 20.0), _car(-8.0, 26.5, yaw=0.4), _ground(-5, 5, 0, 5)], 0.5)]
    rng = np.random.default_rng(3)
    outs = []
    for shuffle in (False, True, True):
        m = OM.ObjectMemory()
        for parts, t in ticks:
            p, lab = _cat(*parts)
            if shuffle:
                o = rng.permutation(p.shape[0])
                p, lab = p[o], lab[o]
            m.ingest(p, lab, np.zeros(p.shape[0], np.int64), t, vehicle_ids=VEH)
        b = m.query(2.0)
        outs.append(b"".join(np.ascontiguousarray(a).tobytes() for a in (b.ids, b.cls, b.centre, b.yaw, b.half, b.z0, b.z1, b.vel, b.conf)))
        assert len(b.ids) == 2 and sorted(b.ids.tolist()) == [0, 1], b.ids
    assert outs[0] == outs[1] == outs[2], "point order / rerun changed the object memory"
    m = OM.ObjectMemory()
    _ing(m, [_car(0.0, 30.0)], 0.0)
    _ing(m, [_car(5.0, 30.0)], 0.5)  # 5 m jump > 3 m gate -> a new object
    assert sorted(m.query(0.5).ids.tolist()) == [0, 1], "a detection outside the 3 m gate starts a new id"
    m = OM.ObjectMemory()
    _ing(m, [_car(0.0, 30.0)], 0.0)
    _ing(m, [_car(2.0, 30.0)], 0.5)  # 2 m inside the gate -> same id, v = 4 m/s
    b = m.query(0.5)
    assert b.ids.tolist() == [0] and np.allclose(b.vel[0], [4.0, 0.0]), (b.ids, b.vel)
    print("O6 deterministic: shuffled points / reruns byte-identical; ids kept inside the 3 m gate, new id outside OK")


def check_o7_flag(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    clip_dir = _car_clip(tmp / "o7", cams=())
    clip = P.Clip(clip_dir)
    PP = _car_p(P, "pillarL")
    kw = dict(memory_ticks=12, P=PP)
    dd, bd, idf = C.fuse_conditioning(clip, 8, "pillarL", [0, 2, 12, 12], 64, **kw)
    df, bf, iff = C.fuse_conditioning(clip, 8, "pillarL", [0, 2, 12, 12], 64, object_memory=False, **kw)
    assert dd.tobytes() == df.tobytes() and bd.tobytes() == bf.tobytes() and idf == iff and bd.shape == (64, 64, 4)
    assert not any(k.startswith("obj_") for k in idf)
    don, bon, ion = C.fuse_conditioning(clip, 8, "pillarL", [0, 2, 12, 12], 64, object_memory=True, **kw)
    assert ion["obj_tracked"] == 1 and ion["obj_px"] > 0 and bon[..., 4].max() > 0, ion
    assert don.tobytes() == df.tobytes() and np.ascontiguousarray(bon[..., :4]).tobytes() == bf.tobytes(), "objects leaked into depth / bev"
    pk_off, pk_on = C.pack(df, bf), C.pack(don, bon)
    assert set(pk_off) == {"depth", "bev", "geo"} and set(pk_on) == {"depth", "bev", "geo", "bev_obj"}
    assert all(pk_on[k].tobytes() == pk_off[k].tobytes() for k in pk_off) and pk_on["bev_obj"].dtype == np.float16
    a_on, _ = C.export_pair(PP, clip, 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, object_memory=True)
    assert all(a_on[k].tobytes() == pk_on[k].tobytes() for k in pk_on), "export_pair == pack(fuse_conditioning) with the flag on"
    d0, b0, _ = C.fuse_conditioning(clip, 8, "pillarL", [0, 2, 12, 12], 64, P=PP)  # memory off: live tick only
    d0b, b0b, _ = C.fuse_conditioning(clip, 8, "pillarL", [0, 2, 12, 12], 64, object_memory=True, P=PP)
    assert d0.tobytes() == d0b.tobytes() and np.ascontiguousarray(b0b[..., :4]).tobytes() == b0.tobytes()
    print(f"O7 flag: default == OFF (4-ch bev, no obj_ keys); ON: depth / bev[:4] / geo byte-identical, +bev_obj fp16, "
          f"{ion['obj_tracked']} objects, {ion['obj_px']} px OK")


def check_o8_geometry() -> None:
    from python.viz import rv_diff_cond as C
    from python.viz import rv_obj_memory as OM
    from test_rv_diff_cond import _cam

    cam = _cam(w=64, h=48)
    for yaw_frame, off in ((0.0, (0.0, 0.0, 0.0)), (np.pi / 2, (100.0, -37.0, 5.0))):
        c, s = np.cos(yaw_frame), np.sin(yaw_frame)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        o = np.asarray(off)

        def to_world(q, R=R, o=o):
            return np.asarray(q, np.float64).reshape(-1, 3) @ R.T + o

        def to_origin(q, R=R, o=o):
            return (np.asarray(q, np.float64).reshape(-1, 3) - o) @ R

        m = OM.ObjectMemory()
        for t, x in ((0.0, 0.0), (0.5, 2.5)):  # ego frame: car 20 m ahead moving +x at 5 m/s, seen then hidden
            p, lab = _car(x, 20.0)
            m.ingest(to_world(p), lab, np.zeros(p.shape[0], np.int64), t, vehicle_ids=VEH)
        boxes = m.query(0.5)
        pl = C.object_planes(cam, boxes, to_world=to_world, to_origin=to_origin)
        assert pl.shape == (48, 64, 3) and pl.dtype == np.float32
        u, v = 32 + int(round(40 * 2.5 / 20.0)), 24 + int(round(40 * (1.2 - 0.75) / 20.0))  # ray through the box centre
        assert abs(pl[v, u, 0] - 1.0) < 1e-6 and np.allclose(pl[v, u, 1:], [5.0, 0.0], atol=1e-6), (pl[v, u], yaw_frame)
        assert pl[24, 2, 0] == 0.0 and not pl[24, 2, 1:].any() and pl[2, 32, 0] == 0.0, "off-box pixels must be 0"
        on = pl[..., 0] > 0
        assert 10 < on.sum() < 48 * 64 / 4, on.sum()
        later = C.object_planes(cam, m.query(1.5), to_world=to_world, to_origin=to_origin)  # hidden 1 s: moved 5 m, conf 14/15
        u2 = 32 + int(round(40 * 7.5 / 20.0))
        assert abs(later[v, u2, 0] - 14.0 / 15.0) < 1e-6 and later[v, u, 0] == 0.0, (later[v, u2], later[v, u])
    # behind an occluder: the planes ignore depth, conditioning_from_cloud appends them unchanged after the wall's depth / bev
    from test_rv_diff_cond import _cloud, _ident, _wall

    wp, wl = _wall(y=12.0, x0=-3.0, x1=3.0)
    cur = _cloud(wp, wl)
    m = OM.ObjectMemory()
    p, lab = _car(0.0, 20.0)
    m.ingest(p, lab, np.zeros(p.shape[0], np.int64), 0.0, vehicle_ids=VEH)
    d_off, b_off = C.conditioning_from_cloud(*cur, cam, to_world=_ident, to_origin=_ident, ground_ids={2}, dynamic_ids=VEH)
    d_on, b_on = C.conditioning_from_cloud(*cur, cam, to_world=_ident, to_origin=_ident, ground_ids={2}, dynamic_ids=VEH, objects=m.query(1.0))
    behind = (b_on[..., 4] > 0) & (d_on > 0) & (d_on < 13.0)
    assert d_on.tobytes() == d_off.tobytes() and np.ascontiguousarray(b_on[..., :4]).tobytes() == b_off.tobytes()
    assert behind.sum() > 10 and np.allclose(b_on[behind, 4], 1.0 - 1.0 / 15.0), "the car behind the wall is known in the channel"
    print(f"O8 channel: ray through the box -> conf / ego-frame v (shifted + 90 deg rotated world), hidden 1 s -> moved 5 m conf 14/15, "
          f"{int(behind.sum())} px behind a wall carry the car OK")


_HOST_BASE = {}  # memoised: does this host reproduce the sha256 recorded at base 938903c?


def _o9_digests(tmp: Path):
    """(default-cap render sha256, WorldMemory(max_age_s=10.0) render sha256) of the 5.5 s synthetic preview clip (nothing older than 10 s)."""
    import rv_far_preview as P
    import test_rv_far_preview as TFP
    from python.viz import rv_far_view as F

    out = []
    for cap in (None, 10.0):
        clip = P.Clip(TFP.build_clip(tmp / f"o9_{cap}"))
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        enh = P.make_enhance(clip)
        if cap is not None:
            enh.memory = F.WorldMemory(max_age_s=cap)
        P.warm_memory(clip, enh, 0, 3, "all", road)
        h = hashlib.sha256()
        for k in range(3, len(clip.t)):
            img, _ = P.render_tick(clip, k, chase, None, "all", road, "green", 10.0, enh=enh)
            h.update(img.tobytes())
        img, _ = P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0)
        h.update(img.tobytes())
        out.append(h.hexdigest())
    return out[0], out[1]


def _host_matches_base(tmp: Path) -> bool:
    if "v" not in _HOST_BASE:
        d15, d10 = _o9_digests(tmp)
        _HOST_BASE["v"] = (d10 == RENDER_HASH_938903C, d15, d10)
    return _HOST_BASE["v"][0]


def check_o9_render_hash(tmp: Path) -> None:
    """Render byte-identity for frames with nothing older than 10 s. The gate is RELATIVE (default 15 s memory render == the same code with a
    10 s memory, the only difference base 938903c -> head in any render module is that constant) because float output differs across hosts
    (GitHub runner: CI run on fd2646d / e1153e6 failed the absolute pin). Where the host reproduces the sha256 recorded at base 938903c
    (the box), the absolute pin is asserted too."""
    d15, d10 = _o9_digests(tmp / "o9d")
    assert d15 == d10, f"the 15 s default changed a frame that has nothing older than 10 s: {d15} vs {d10}"
    matches = _host_matches_base(tmp / "o9h")
    if matches:
        assert d15 == RENDER_HASH_938903C, d15
    print(f"O9 render: default 15 s == 10 s memory render on the 5.5 s clip ({d15[:12]}); absolute 938903c pin "
          f"{'asserted (host reproduces base sha256 ' + RENDER_HASH_938903C[:12] + ')' if matches else 'not asserted: this host renders base differently (' + d10[:12] + ')'} OK")


def check_o12_partial_view(only="abc") -> None:
    from python.viz import rv_obj_memory as OM

    gnd = _ground(-5, 5, 0, 5)
    if "a" in only:
        # (a) stationary car at (10, 20): whole x3, then only its x >= 10 half visible (centroid of the visible part jumps ~1.1 m), then hidden
        m = OM.ObjectMemory()
        for k in range(3):
            _ing(m, [_car(10.0, 20.0), gnd], 0.15 * k)
        _ing(m, [_cut(_car(10.0, 20.0), xmin=10.0), gnd], 0.15 * 3)  # one half-visible tick, then it is gone (a steady half view would reset v to 0)
        t_last = 0.15 * 3  # last time any part of the car was seen
        for k in range(1, 8):  # hidden: only far ground is ingested
            _ing(m, [gnd], t_last + 0.15 * k)
        for dt in (0.0, 5.0, 14.8):
            b = m.query(t_last + dt)
            assert len(b.ids) == 1, (dt, b.ids)
            err = float(np.hypot(*(b.centre[0] - np.array([10.0, 20.0]))))
            assert err < 1.5 and float(np.hypot(*b.vel[0])) < 0.5, f"stationary half-occluded car drifted {err:.2f} m, v {b.vel[0]} at +{dt} s"
    if "b" in only:
        # (b) whole, whole, half, whole (last seen): still stationary, the whole box is adopted back and no half <-> whole velocity sticks
        m = OM.ObjectMemory()
        for k, part in enumerate([_car(10.0, 20.0), _car(10.0, 20.0), _cut(_car(10.0, 20.0), xmin=10.0), _car(10.0, 20.0)]):
            _ing(m, [part, gnd], 0.15 * k)
        b = m.query(0.45 + 14.0)
        assert len(b.ids) == 1 and float(np.hypot(*b.vel[0])) < 0.5 and float(np.hypot(*(b.centre[0] - [10.0, 20.0]))) < 0.5, (b.centre, b.vel)
    if "c" in only:
        # (c) 5 m/s car seen whole at t = 0 / 0.5, then only its far half is visible at t = 1.0 (true centre x = 15): the 5 m/s track must survive
        m = OM.ObjectMemory()
        _ing(m, [_car(10.0, 20.0), gnd], 0.0)
        _ing(m, [_car(12.5, 20.0), gnd], 0.5)
        _ing(m, [_cut(_car(15.0, 20.0), xmin=15.0), gnd], 1.0)
        b = m.query(4.0)  # true centre x = 10 + 5 * 4 = 30
        assert len(b.ids) == 1 and abs(b.centre[0, 0] - 30.0) < 1.5 and abs(b.vel[0, 0] - 5.0) < 0.5, f"moving partly hidden car: centre {b.centre[0]}, v {b.vel[0]}"
    print(f"O12[{only}] partial view: stationary half-hidden car stays within 1.5 m for 14.8 s (v < 0.5), whole -> half -> whole stays put, 5 m/s car keeps its track OK")


def _leak_p(P, target: str, ticks, how: str):
    """gather stand-in: the real held-out gather, then a car at `ticks` that is attributed to the TARGET cam (how = "used": in the returned
    used set; "cloud": in cloud.used_cams). It deliberately does NOT hide the leak: fuse_conditioning's own guard must catch it."""
    from python.viz import rv_diff_cond as C
    from python.viz.rv_far_view import MergedCloud

    class LeakP:
        def __getattr__(self, k):
            return getattr(P, k)

        @staticmethod
        def gather(clip, i, *a, **k):
            with C.held_out(P, target):
                cl, used = P.gather(clip, i, *a, **k)
            if i not in ticks or cl.pts.shape[0] == 0:
                return cl, used
            wp, lab = _car(-10.0, 4.0 + 2.0 * float(clip.t[i] - clip.t[0]))
            ep = np.asarray(clip.to_origin(wp, i), np.float64)
            n = ep.shape[0]
            src = np.full(n, int(cl.cam_index[0]), cl.cam_index.dtype)
            ucams = tuple(cl.used_cams) + ((target,) if how == "cloud" else ())
            cl2 = MergedCloud(np.concatenate([cl.pts, ep]), np.concatenate([cl.cols, np.zeros((n, 3), cl.cols.dtype)]),
                              np.concatenate([cl.foot, np.full(n, 0.2, cl.foot.dtype)]),
                              np.concatenate([cl.labels, lab.astype(cl.labels.dtype)]), np.concatenate([cl.cam_index, src]), ucams)
            return cl2, (set(used) | {target} if how == "used" else used)

    return LeakP()


def check_o5c_target_only_car(tmp: Path) -> None:
    import rv_far_preview as P
    from python.viz import rv_diff_cond as C

    clip_dir = _car_clip(tmp / "o5c", cams=())
    n = 0
    for how in ("used", "cloud"):
        for ticks in ({3}, {8}):  # a warm-up tick / the live tick (row 8)
            try:
                C.fuse_conditioning(P.Clip(clip_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, object_memory=True,
                                    P=_leak_p(P, "pillarL", ticks, how))
            except C.HoldoutLeak:
                n += 1
            else:
                raise AssertionError(f"a car attributed to the held-out target cam must never reach the object memory (how={how}, ticks={sorted(ticks)})")
    _, _, ok = C.fuse_conditioning(P.Clip(clip_dir), 8, "pillarL", [0, 2, 12, 12], 64, memory_ticks=12, object_memory=True,
                                   P=_car_p(P, "pillarL"))
    assert ok["obj_tracked"] == 1, "the same car from a source cam is one object"
    print(f"O5c target-only car: {n}/4 leak variants (used / cloud.used_cams x warm-up / live tick) raise HoldoutLeak, 0 objects; same car from a source cam -> 1 object OK")


def check_o13_render_10_15s(tmp: Path) -> None:
    import rv_far_preview as P
    import test_rv_far_preview as TFP
    from python.viz import rv_far_view as F

    def digest(cap):
        clip = P.Clip(TFP.build_clip(tmp / f"o13_{cap}"))
        clip.t = clip.t * 3.0  # 16.5 s span: the 10 s and 15 s caps bind differently at the last ticks
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        enh = P.make_enhance(clip)
        if cap is not None:
            enh.memory = F.WorldMemory(max_age_s=cap)
        P.warm_memory(clip, enh, 0, 3, "all", road)
        h = hashlib.sha256()
        for k in range(3, len(clip.t)):
            img, _ = P.render_tick(clip, k, chase, None, "all", road, "green", 10.0, enh=enh)
            h.update(img.tobytes())
        return h.hexdigest()

    d15, d10, dd = digest(15.0), digest(10.0), digest(None)
    assert dd == d15, "the default memory cap must be the 15 s constant"
    assert d15 != d10, "vacuous: 10-15 s content must change the render on the x3 clock"
    pinned = _host_matches_base(tmp / "o9h")  # absolute hashes only where the host reproduces the base sha256 (float output is host-dependent)
    if pinned:
        assert d15 == RENDER_HASH_X3_CAP15 and d10 == RENDER_HASH_X3_CAP10, (d15, d10)
    print(f"O13 render 10-15 s regime (x3 clock): default == 15 s memory render ({d15[:12]}), 10 s memory render ({d10[:12]}) differs; "
          f"absolute hashes {'asserted' if pinned else 'not asserted on this host'} OK")


def check_o14_tail_report() -> None:
    import rv_bev_objmem_age_eval as E

    def rec(pair, a, b, ma=100, mb=100):
        return {"pair": pair, "cap10": {"P10": a, "px_mem": ma}, "cap15": {"P10": b, "px_mem": mb}}

    per = [rec("p1", 0.60, 0.50, 10, 4010), rec("p2", 0.50, 0.495), rec("p3", 0.40, 0.40), rec("p4", 0.30, 0.31), rec("p5", 0.20, 0.25)] + \
          [rec(f"q{i}", 0.5, 0.5 + 0.001 * i) for i in range(10)]
    t = E.tail_report(per)
    assert t["pairs"] == 15 and t["n_worse"] == 2 and t["n_worse_gt_1pt"] == 1, t
    assert [w["pair"] for w in t["worst5"]][:2] == ["p1", "p2"] and abs(t["worst5"][0]["d"] + 0.10) < 1e-9 and t["worst5"][0]["px_mem_delta"] == 4000, t
    d = np.array([-0.10, -0.005, 0.0, 0.01, 0.05] + [0.001 * i for i in range(10)])
    assert abs(t["p10"] - float(np.percentile(d, 10))) < 1e-9 and abs(t["p90"] - float(np.percentile(d, 90))) < 1e-9 and abs(t["mean"] - float(d.mean())) < 1e-9, t
    assert E.tail_report([])["pairs"] == 0
    print(f"O14 tail report: n_worse {t['n_worse']}/{t['pairs']}, worst {t['worst5'][0]['pair']} {t['worst5'][0]['d']:+.3f}, p10 {t['p10']:+.4f} p90 {t['p90']:+.4f} OK")


def _imports(path: Path) -> set[str]:
    try:
        tree = ast.parse(path.read_text(errors="replace"))
    except SyntaxError:
        return set()
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            out.add(mod)
            out |= {f"{mod}.{a.name}" for a in node.names}
    return out


def check_o10_isolation() -> None:
    allowed = {"python/viz/rv_diff_cond.py", "scripts/rv_bev_objmem_age_eval.py", "scripts/test_rv_bev_objmem.py"}
    users = []
    for f in sorted(ROOT.rglob("*.py")):
        rel = f.relative_to(ROOT).as_posix()
        if rel.startswith((".git/", "venv", ".venv")) or "/site-packages/" in rel:
            continue
        if any("rv_obj_memory" in m for m in _imports(f)):
            users.append(rel)
    assert users and set(users) <= allowed, f"rv_obj_memory imported outside the BEV conditioning: {sorted(set(users) - allowed)}"
    for rel in ("scripts/rv_far_preview.py", "python/viz/rv_far_view.py", "python/viz/rv_far_depth.py", "python/viz/reality_view_c.py",
                "python/viz/rv_bev_densify.py"):
        f = ROOT / rel
        if f.exists():
            bad = [m for m in _imports(f) if "rv_obj_memory" in m or "rv_diff_cond" in m]
            assert not bad, f"{rel} imports {bad}"
    own = _imports(ROOT / "python/viz/rv_obj_memory.py")
    own = {m for m in own if m.split(".")[0] not in ("__future__", "math", "dataclasses", "numpy")}
    assert own <= {"python.viz.rv_bev_densify", "python.viz.rv_bev_densify.MEMORY_FILL_MAX_AGE_S"}, own  # stdlib / numpy + the age constant
    print(f"O10 isolation: rv_obj_memory imported only by {sorted(users)}; render modules import neither it nor rv_diff_cond; "
          f"its own imports {sorted(own)} OK")


def check_o11_eval_memory(tmp: Path) -> None:
    import rv_bev_objmem_age_eval as E
    import rv_far_preview as P
    from python.viz import rv_bev_densify as DZ
    from python.viz import rv_diff_cond as C

    clip = P.Clip(_car_clip(tmp / "o11"))
    clip.t = clip.t * 5.0  # 2.5 s / tick: at row 8 the 10 s cap is binding, the 15 s one keeps more
    road = P.road_classes(clip.sem)
    dyn = {clip.sem[n] for n in P.VEHICLE_CLASSES if n in clip.sem}
    got = {}  # query at yield time: the generator keeps ingesting into the same memories afterwards
    for row, mems, _cloud in E.incremental(P, clip, "pillarL", [5, 8], (10.0, 15.0), road, dyn):
        got[row] = {cap: tuple(np.array(x, copy=True) for x in m.query(float(clip.t[row]))) for cap, m in mems.items()}
    assert sorted(got) == [5, 8]
    n = {}
    for row in (5, 8):
        for cap in (10.0, 15.0):
            ref = DZ.BevMemory(max_age_s=cap)
            for k in range(row):
                with C.held_out(P, "pillarL"):
                    cl, _ = P.gather(clip, k, "all", road)
                ref.ingest(clip.to_world(cl.pts, k), cl.cols, cl.labels, cl.cam_index, float(clip.t[k]), dynamic_ids=dyn)
            pa, pb = got[row][cap], ref.query(float(clip.t[row]))
            assert all(np.asarray(x).tobytes() == np.asarray(y).tobytes() for x, y in zip(pa, pb)), (row, cap)
            n[(row, cap)] = int(pa[0].shape[0])
    assert n[(8, 10.0)] < n[(8, 15.0)], f"vacuous: the 10 s cap must bind at row 8 on the x5 clock {n}"
    print(f"O11 eval memories == fresh warm-ups (query-equal) at rows 5 / 8, caps 10 / 15; voxels at row 8: {n[(8, 10.0)]} (10 s) < {n[(8, 15.0)]} (15 s) OK")


def main() -> int:
    if cv2 is None:
        skip_check("all", "cv2 not installed")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix="rv_objmem_"))
    checks = [("O1", check_o1_constant, ()), ("O2", check_o2_persist, ()), ("O3", check_o3_contradicted, ()), ("O4", check_o4_age, ()),
              ("O5a", check_o5_held_out_unit, ()), ("O5b", check_o5_held_out_export, (tmp,)), ("O5c", check_o5c_target_only_car, (tmp,)), ("O6", check_o6_deterministic, ()),
              ("O7", check_o7_flag, (tmp,)), ("O8", check_o8_geometry, ()), ("O9", check_o9_render_hash, (tmp,)),
              ("O10", check_o10_isolation, ()), ("O11", check_o11_eval_memory, (tmp,)),
              ("O12", check_o12_partial_view, ()), ("O13", check_o13_render_10_15s, (tmp,)), ("O14", check_o14_tail_report, ())]
    failed = []
    try:
        for name, fn, args in checks:
            try:
                fn(*args)
            except Exception:  # noqa: BLE001 (each check reports on its own; any failure fails the script)
                failed.append(name)
                print(f"{name} FAIL")
                traceback.print_exc(limit=3)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"test_rv_bev_objmem: {len(checks) - len(failed)} passed, {len(failed)} failed {failed}")
    if failed:
        return 1
    print("test_rv_bev_objmem: all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
