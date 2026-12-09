#!/usr/bin/env python3
"""Argus raster piece 2: the raster-twin renderer (``python/raster/twin.py``, offline only).

* projection chain: world -> vehicle-origin frame at the capture-stamp pose (state ``pos`` is the ref node, so the
  jbeam ref offset is added) -> camera (``cameras.json`` pos_m / direction / up) -> pixel (K scaled to 192x108).
  A known synthetic point lands on its known pixel and back-projects to itself.
* depth: the twin's own z-buffer (a near box hides a far one) and the recorded ``<cam>_depth`` (a wall the map does
  not know about hides a box behind it).
* hidden occupancy: what is occluded goes to the hidden planes only; the visible class / instance planes and the
  PNG never carry it.
* per-cam: each camera renders from its own mount and K.
* empty scene, points behind the camera, triangles crossing the near plane, off-frame geometry.
* the fidelity metric (lateral error vs label lines, occlusion violations) on hand-built inputs.

Every check runs even after one fails, so a run on an older tree lists all that fail.
"""
from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

REAL = Path("/data/gvd_iqu45_copy/clips/clips_20261203_211923_1")


def _tw():
    from python.raster import twin

    return twin


def _cam(**kw):
    tw = _tw()
    meta = {"id": "syn", "pos_m": [0.0, 0.0, 1.0], "direction": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
            "resolution": [192, 108], "near_m": 0.05, "far_m": 300.0,
            "intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 96.0, "cy": 54.0}}
    meta.update(kw)
    return tw.Camera.from_meta(meta, out_wh=(192, 108))


def _pose(pos=(0.0, 0.0, 0.0), direction=(0.0, 1.0, 0.0), ref=(0.0, 0.0, 0.0)):
    return _tw().EgoPose(pos=list(pos), dir=list(direction), up=[0.0, 0.0, 1.0], ref_in_origin=tuple(ref))


def _car(x, y, length=4.0, width=2.0, height=1.5, z=0.0, direction=(0.0, 1.0, 0.0)):
    return {"pos": [x, y, z], "dir": list(direction), "length_m": length, "width_m": width, "height_m": height}


def check_projection_round_trip() -> None:
    tw = _tw()
    cam, pose = _cam(), _pose()
    pc = tw.world_to_cam(np.asarray([[1.0, 11.0, 1.0]]), pose, cam)
    assert np.allclose(pc, [[1.0, 0.0, 11.0]]), pc
    uv, z, ok = tw.project(cam, pc)
    assert ok.tolist() == [True] and np.allclose(uv, [[96.0 + 100.0 / 11.0, 54.0]]) and np.allclose(z, [11.0]), (uv, z)
    # A turned, offset car with a jbeam ref offset: the chain must invert exactly.
    pose2 = _pose(pos=(100.0, -50.0, 20.0), direction=(1.0, 0.0, 0.0), ref=(0.33, 0.92, 0.14))
    rng = np.random.default_rng(0)
    world = np.asarray(pose2.pos) + np.c_[rng.uniform(5, 40, 50), rng.uniform(-8, 8, 50), rng.uniform(-1, 2, 50)]
    pc = tw.world_to_cam(world, pose2, cam)
    uv, z, ok = tw.project(cam, pc)
    back = tw.pixel_to_world(cam, pose2, uv[:, 0], uv[:, 1], z)
    assert np.allclose(back, world, atol=1e-9), np.abs(back - world).max()
    # The ref offset is applied: a point straight ahead of the ref node sits 0.33 m right of the origin.
    o = tw.world_to_origin(np.asarray([[110.0, -50.0, 20.0]]), pose2)
    assert np.allclose(o, [[0.33, 10.92, 0.14]]), o


def check_depth_occlusion() -> None:
    tw = _tw()
    cam, pose = _cam(), _pose()
    scene = tw.traffic_scene([_car(0.0, 10.0), _car(0.0, 20.0)])
    out = tw.render(scene, pose, cam)
    centre = out.inst[54, 96]
    assert centre == 0, f"near box (instance 0) must be in front at the image centre, got {centre}"
    assert 1 not in set(np.unique(out.inst).tolist()), "the far box is fully behind the near one"
    assert out.cls[54, 96] == tw.CLASS_ID["traffic"]
    # The near box's front face is at y = 8 (length 4 about y = 10): planar depth 8 m.
    assert abs(float(out.z[54, 96]) - 8.0) < 1e-6, out.z[54, 96]
    # Recorded depth: a wall at 5 m the map does not know about hides both boxes.
    wall = np.full((108, 192), 5.0)
    out2 = tw.render(scene, pose, cam, depth_m=wall)
    assert not (out2.cls == tw.CLASS_ID["traffic"]).any(), "a box behind a recorded wall was drawn"
    assert (out2.hidden_cls == tw.CLASS_ID["traffic"]).any()
    # No wall (sky, inf): the near box stays.
    sky = np.full((108, 192), np.inf)
    out3 = tw.render(scene, pose, cam, depth_m=sky)
    assert out3.inst[54, 96] == 0


def check_hidden_not_in_visible() -> None:
    tw = _tw()
    cam, pose = _cam(), _pose()
    scene = tw.traffic_scene([_car(0.0, 10.0, width=1.0), _car(0.0, 20.0, width=6.0)])
    out = tw.render(scene, pose, cam)
    # The wide far box shows on both sides of the near one, and is hidden behind it.
    assert (out.inst == 1).any(), "the far box's sides are visible"
    hidden_far = out.hidden_inst == 1
    assert hidden_far.any(), "the part of the far box behind the near one is a hidden label"
    assert not (out.inst[hidden_far] == 1).any(), "hidden pixels leaked into the visible instance plane"
    assert (out.inst[hidden_far] == 0).all()
    png = tw.twin_png(out)
    assert png.shape == (108, 192, 3) and png.dtype == np.uint8
    # The PNG is drawn from the visible plane only.
    vis_colour = np.asarray(tw.PALETTE_BGR, dtype=np.uint8)[out.cls]
    assert np.array_equal(png, vis_colour)
    # A box fully behind a recorded wall: hidden plane only, nothing visible, PNG void.
    out2 = tw.render(scene, pose, cam, depth_m=np.full((108, 192), 3.0))
    assert (out2.cls == 0).all() and (out2.inst < 0).all() and (out2.hidden_inst >= 0).any()
    assert np.array_equal(tw.twin_png(out2), np.zeros((108, 192, 3), np.uint8) + np.asarray(tw.PALETTE_BGR[0], np.uint8))
    assert tw.hidden_leak(out) == 0 and tw.hidden_leak(out2) == 0


def check_per_cam_perspective() -> None:
    tw = _tw()
    pose = _pose()
    front = _cam()
    left = _cam(id="left", pos_m=[-1.1, 0.0, 1.0], direction=[-1.0, 0.0, 0.0])
    scene = tw.traffic_scene([_car(-10.0, 0.0, length=2.0, width=2.0)])
    a, b = tw.render(scene, pose, front), tw.render(scene, pose, left)
    assert not (a.cls == tw.CLASS_ID["traffic"]).any(), "a box 10 m to the left is outside the front cam"
    assert (b.cls == tw.CLASS_ID["traffic"]).any(), "the left-facing cam sees it"
    clip = REAL / "clip_008_heavy_traffic_west_coast_usa"
    if (clip / "cameras.json").is_file():
        metas = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text())["cameras"]}
        cams = {k: tw.Camera.from_meta(metas[k]) for k in ("main", "wide", "narrow")}
        p = np.asarray([[2.0, 30.0, 0.0]])
        px = {k: tw.project(c, tw.world_to_cam(p, pose, c))[0][0] for k, c in cams.items()}
        du = {k: px[k][0] - cams[k].K[0, 2] for k in px}
        assert du["narrow"] > du["main"] > du["wide"] > 0, du
        # Same mount direction for main and narrow is not assumed: each uses its own pos_m / direction / up.
        assert not np.allclose(cams["main"].R, cams["wide"].R)


def check_empty_scene() -> None:
    tw = _tw()
    out = tw.render(tw.Scene.empty(), _pose(), _cam(), depth_m=np.full((108, 192), 7.0))
    assert out.cls.shape == (108, 192) and (out.cls == 0).all() and (out.inst == -1).all()
    assert np.isinf(out.z).all() and (out.hidden_cls == 0).all() and (out.hidden_inst == -1).all()
    assert tw.occlusion_violations(out, np.full((108, 192), 7.0)) == 0
    res = tw.lateral_errors(np.zeros((0, 2)), [[(-1.8, 5.0)]])
    assert res["matched"] == 0 and res["missed"] == 1 and math.isnan(res["median_m"])


def check_behind_and_off_frame() -> None:
    tw = _tw()
    cam, pose = _cam(), _pose()
    uv, z, ok = tw.project(cam, tw.world_to_cam(np.asarray([[0.0, -5.0, 1.0], [500.0, 5.0, 1.0], [0.0, 5.0, 1.0]]), pose, cam))
    assert ok.tolist() == [False, False, True], ok
    # A car behind and one far off to the side draw nothing.
    out = tw.render(tw.traffic_scene([_car(0.0, -10.0), _car(200.0, 5.0)]), pose, cam)
    assert (out.cls == 0).all() and (out.hidden_cls == 0).all()
    # A ground quad from behind the camera to 50 m ahead: clipped at the near plane, drawn below the horizon only.
    ground = tw.Scene.from_quads([[[-3, -5, 0], [3, -5, 0], [3, 50, 0], [-3, 50, 0]]], cls=tw.CLASS_ID["road"])
    g = tw.render(ground, pose, cam)
    rows = np.where((g.cls == tw.CLASS_ID["road"]).any(axis=1))[0]
    assert len(rows) and rows.min() > 54 and rows.max() == 107, rows
    assert np.isfinite(g.z[g.cls > 0]).all() and (g.z[g.cls > 0] > 0).all()
    # Pixel v on the ground plane at depth z: v = cy + fy * h / z (camera 1 m up).
    v = 54 + 100.0 / 10.0
    col = g.z[int(v), 96]
    assert abs(col - 10.0) < 0.6, col


def check_fidelity_metric() -> None:
    tw = _tw()
    pts = []
    for y in (5.0, 10.0, 20.0):
        for dx in np.linspace(-0.05, 0.05, 5):
            pts += [(-1.8 + dx, y), (1.7 + dx, y)]
    gt = [[(-2.0, 5.0), (-2.0, 10.0), (-2.0, 20.0)], [(1.5, 5.0), (1.5, 10.0), (1.5, 20.0)]]
    res = tw.lateral_errors(np.asarray(pts), gt)
    assert res["matched"] == 6 and res["missed"] == 0, res
    assert abs(res["median_m"] - 0.2) < 1e-9, res
    # A label line with no twin paint within the search radius is a miss, not a large error.
    res2 = tw.lateral_errors(np.asarray(pts), gt + [[(6.0, 10.0)]])
    assert res2["missed"] == 1 and res2["matched"] == 6 and abs(res2["median_m"] - 0.2) < 1e-9
    # Occlusion violation: a visible traffic pixel where the recorded depth is well in front of it.
    out = tw.render(tw.traffic_scene([_car(0.0, 10.0)]), _pose(), _cam())
    depth = np.full((108, 192), np.inf)
    assert tw.occlusion_violations(out, depth) == 0
    depth[54, 96] = 2.0  # an occluder at 2 m in front of the box face at 8 m
    assert tw.occlusion_violations(out, depth) == 1
    # Back-projected twin paint in the label frame: pixel -> world -> (x right, y forward) of the label pose.
    cam, pose = _cam(), _pose()
    xy = tw.points_label_frame(np.asarray([[1.0, 11.0, 0.0]]), label_pos=[0.0, 1.0, 0.0], label_dir=[0.0, 1.0, 0.0])
    assert np.allclose(xy, [[1.0, 10.0]]), xy


def check_map_classes() -> None:
    tw = _tw()
    decals = [
        {"material": "line_white", "nodes": [[1.5, 0, 0, 0.15], [1.5, 30, 0, 0.15]]},
        {"material": "line_yellowblack", "nodes": [[-1.5, 0, 0, 0.6], [-1.5, 30, 0, 0.6]]},
        {"material": "line_white", "nodes": [[-3.0, 15, 0, 0.4], [3.0, 15, 0, 0.4]]},  # across the lane: stop bar
        {"material": "line_dashed_short", "nodes": [[4.5, 0, 0, 0.15], [4.5, 30, 0, 0.15]]},
        {"material": "line_white", "nodes": [[1.5, 0, 9, 0.15], [1.5, 30, 9, 0.15]]},  # another deck: dropped
    ]
    mp = tw.MapIndex(roads=[], decals=decals)
    cam, pose = _cam(), _pose()
    out = tw.render(mp.scene_for(pose, cam), pose, cam)
    got = {tw.CLASS_NAME[c] for c in np.unique(out.cls).tolist()}
    assert {"lane_white", "double_yellow", "stop_bar", "lane_dashed"} <= got, got
    # Deck gate: nothing from the decal 9 m up is in the scene.
    sc = mp.scene_for(pose, cam)
    assert sc.tris[:, :, 2].max() < 3.0


def check_real_frame() -> None:
    tw = _tw()
    clip = REAL / "clip_008_heavy_traffic_west_coast_usa"
    if not clip.is_dir():
        print("check_real_frame: no real clip on this box, skipped")
        return
    from python.raster import pair as P

    cp = P.pair_clip(P.load_clip(clip), cams=["main"])
    p = next(x for x in cp.pairs if x.i == 100)
    mp = tw.MapIndex.from_fixtures(decals_path=None)
    twin = tw.render_pair(clip, p, mp)
    assert twin.cls.shape == (108, 192)
    assert (twin.cls == tw.CLASS_ID["road"]).any(), "clip_008 i=100: the road is in front of the main cam"
    assert tw.hidden_leak(twin) == 0


def check_ref_offset_provenance() -> None:
    """The ref-node offset is read per vehicle from model data (vehicle zip / in-repo jbeam excerpt); missing -> loud."""
    import os
    import tempfile

    tw = _tw()
    tw._clip_meta.cache_clear()
    clip = REAL / "clip_008_heavy_traffic_west_coast_usa"
    if clip.is_dir():
        ref, src = tw.resolve_ref_offset(clip)
        assert ref == (0.33, 0.92, 0.14) and "sbr_refnodes.jbeam" in src, (ref, src)
    zip_path = Path("/workspace/rv-preview/vehicles/sbr.zip")
    if zip_path.is_file() and clip.is_dir():
        ref, src = tw.resolve_ref_offset(clip, vehicle_zip=zip_path)
        assert ref == (0.33, 0.92, 0.14) and "sbr.zip" in src, (ref, src)
    # A clip whose model has no jbeam data: loud error, no default.
    with tempfile.TemporaryDirectory() as d:
        fake = Path(d) / "clip_fake"
        fake.mkdir()
        (fake / "collect.json").write_text(json.dumps({"ego": {"model": "nosuchcar"}}))
        old = os.environ.pop("GVD_VEHICLE_ZIP", None)
        try:
            tw.resolve_ref_offset(fake)
        except tw.RefOffsetMissing as exc:
            assert "nosuchcar" in str(exc), exc
        else:
            raise AssertionError("missing vehicle data must raise RefOffsetMissing")
        finally:
            if old is not None:
                os.environ["GVD_VEHICLE_ZIP"] = old
    # No number is typed into twin.py.
    src_text = (ROOT / "python" / "raster" / "twin.py").read_text()
    assert "0.92" not in src_text and "(0.33" not in src_text


def check_holdout_clip000_origin_cases() -> None:
    """Out-of-sample: the in-repo overlay-origin fixture (clip_000 sgt_slice, a different recording, not used to build
    twin.py). Recorded yellow-paint pixels back-projected through the fixture's depth, through twin's own chain
    (vehicle-origin frame with the jbeam ref offset), must land on their decal: signed perpendicular offset."""
    tw = _tw()
    fix = json.loads((ROOT / "tests" / "fixtures" / "overlay" / "clip000_origin_cases.json").read_text())
    ref, _src = tw.resolve_ref_offset_model("sbr")
    import importlib.util
    spec = importlib.util.spec_from_file_location("t_overlay", ROOT / "scripts" / "test_overlay_origin.py")
    ov = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ov)
    for case in fix["cases"]:
        cam = tw.Camera.from_meta(case["camera"], out_wh=None)
        ego = case["ego"]
        u, v, z = (np.asarray(col, float) for col in zip(*case["px"]))
        z = z / 100.0
        pts_none = tw.pixel_to_cam(cam, u + 0.5, v + 0.5, z) @ cam.R + cam.pos_m  # vehicle-origin frame, as ov._image_points
        assert np.allclose(pts_none, ov._image_points(case)[0], atol=1e-9), case["label"]
        r_ref = ov.residual(case, ref, world_to_origin=_w2o(tw, ref))
        r_none = ov.residual(case, (0.0, 0.0, 0.0), world_to_origin=_w2o(tw, (0.0, 0.0, 0.0)))
        assert abs(r_ref["median"]) <= 0.10, (case["label"], r_ref)
        # no-ref residual = n . t, so a chase camera whose line runs away from it shrinks it (straight_chase: 0.276 m)
        assert abs(r_none["median"]) > 0.25 and abs(r_none["median"]) > 5 * abs(r_ref["median"]), (case["label"], r_none)
        print(f"   holdout {case['label']}: with jbeam ref {r_ref['median']:+.3f} m, ref node as origin {r_none['median']:+.3f} m")


def _w2o(tw, ref):
    def fn(points, pos, d, up, _r):
        return tw.world_to_origin(points, tw.EgoPose(pos, d, up, tuple(ref)))

    return fn



def check_traffic_full_and_cross_check() -> None:
    """The full traffic raster (metric only) holds visible + hidden box pixels; a wall in front hides the box in the
    visible plane but not in the full raster; the two-way sem cross-check counts both directions."""
    import importlib.util

    tw = _tw()
    cam, pose = _cam(), _pose()
    scene = tw.traffic_scene([_car(0.0, 10.0)])
    a = tw.render(scene, pose, cam)
    box = a.cls == tw.CLASS_ID["traffic"]
    assert box.any() and np.array_equal(a.traffic_full, box)
    b = tw.render(scene, pose, cam, depth_m=np.full((108, 192), 3.0))
    assert not (b.cls == tw.CLASS_ID["traffic"]).any()
    assert np.array_equal(b.traffic_full, box), "full raster must ignore the recorded depth"
    assert not (tw.twin_png(b) == np.asarray(tw.PALETTE_BGR[tw.CLASS_ID["traffic"]], np.uint8)).all(axis=-1).any()
    spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts" / "eval_raster_twin.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    sem = np.full((108, 192), 2, np.uint8)  # ASPHALT
    sem[box] = 5  # CAR where the box is
    sem[-1, :] = 5  # ego hood along the bottom row
    o = {"fwd_miss": {}, "rev_miss": {}}
    ev.occ_cross_check(b, sem, o)
    assert o["fwd_twin_traffic_px"] == 0
    assert o["rev_sem_vehicle_px"] == int((sem == 5).sum()) and o["rev_twin_traffic"] == 0
    assert o["rev_miss"].get("twin hid it (box in hidden plane), sem shows vehicle", 0) == int(box.sum()), o["rev_miss"]
    assert o["rev_miss"].get("ego bodywork (component touches bottom row)", 0) == 192, o["rev_miss"]
    assert o["depthsem_behind_occluder"] == int(box.sum()), o


def check_cross_check_cell_reliability() -> None:
    """Root cause of the clip_026 wide "16%" (swarm-2, gvd/argus-twin-seg): the pooled forward figure of a (clip, cam)
    cell was dominated by 2 of 50 sampled frames (1844 of 2019 px; an oncoming car passing at the frustum edge), while
    over all frames the same cell is 58%. A cell must therefore carry its frame count and its largest single-frame
    share, and be flagged ``low_px`` / ``frame_dominated`` instead of being reported as a bare percentage; and the
    cross-check sample must be able to cover every stamped pair (``occ_sample(pairs, 0)``)."""
    import importlib.util

    tw = _tw()
    spec = importlib.util.spec_from_file_location("ev", ROOT / "scripts" / "eval_raster_twin.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    cam, pose = _cam(), _pose()

    def frame(o, y, agree, width=2.0):
        t = tw.render(tw.traffic_scene([_car(0.0, y, width=width)]), pose, cam)
        box = t.cls == tw.CLASS_ID["traffic"]
        sem = np.full((108, 192), 2, np.uint8)
        if agree:
            sem[box] = 5
        ev.occ_cross_check(t, sem, o)
        return int(box.sum())

    new = lambda: {"fwd_miss": {}, "rev_miss": {}}  # noqa: E731
    # one big frame that disagrees + four small frames that agree: pooled figure is bad, the cell is frame dominated
    o = new()
    big = frame(o, 4.0, False, width=3.0)
    small = [frame(o, 60.0, True) for _ in range(4)]
    assert o["fwd_frames"] == 5 and o["fwd_max_frame_px"] == big, o
    assert big > 0.5 * (big + sum(small)), (big, small)
    assert "frame_dominated" in ev.cell_flags(o), ev.cell_flags(o)
    # a handful of pixels is low_px whatever the percentage
    assert "low_px" in ev.cell_flags(o) or o["fwd_twin_traffic_px"] >= ev.MIN_CELL_PX
    t = new()
    frame(t, 60.0, True)
    assert "low_px" in ev.cell_flags(t), ev.cell_flags(t)
    # many comparable frames: no flag
    m = new()
    for k in range(12):
        frame(m, 6.0 + k, k % 2 == 0)
    assert m["fwd_twin_traffic_px"] >= ev.MIN_CELL_PX and ev.cell_flags(m) == [], (m["fwd_twin_traffic_px"], ev.cell_flags(m))
    # sampler: 0 = every pair; n = evenly spaced
    pairs = list(range(100))
    assert ev.occ_sample(pairs, 0) == pairs
    assert ev.occ_sample(pairs, 10) == ev.sample(pairs, 10) and len(ev.occ_sample(pairs, 10)) == 10

CHECKS = [
    check_projection_round_trip,
    check_depth_occlusion,
    check_hidden_not_in_visible,
    check_per_cam_perspective,
    check_empty_scene,
    check_behind_and_off_frame,
    check_fidelity_metric,
    check_map_classes,
    check_real_frame,
    check_ref_offset_provenance,
    check_holdout_clip000_origin_cases,
    check_traffic_full_and_cross_check,
    check_cross_check_cell_reliability,
]


def main() -> None:
    failed = []
    for check in CHECKS:
        try:
            check()
        except Exception as exc:  # run the rest: the list of failures is the point on an older tree
            failed.append(check.__name__)
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {str(exc)[:300]}")
            traceback.print_exc(limit=3, file=sys.stdout)
    if failed:
        print(f"test_raster_twin: {len(failed)} FAILED: {', '.join(failed)}")
        sys.exit(1)
    print("test_raster_twin: all OK")


if __name__ == "__main__":
    main()
