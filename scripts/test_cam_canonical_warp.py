#!/usr/bin/env python3
"""Tests for opt-in per-camera canonical pose warp (python/viz/cam_warp.py)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.data.strip_writer import (  # noqa: E402
    CANVAS_H,
    CANVAS_W,
    EGO_EDGE_FRAC,
    GAP_PX as STRIP_GAP_PX,
    SECTORS,
    STRIP_ORDER,
    compose_strip,
    place_sector,
)
from python.perception.stitch360 import (  # noqa: E402
    GAP_PX as STITCH_GAP_PX,
    SECTOR_H,
    SECTOR_W,
    STITCH_ORDER,
    stitch_frames,
)
from python.train.frame_cache import (  # noqa: E402
    FrameCache,
    build_frame_cache,
    build_multi_frame_cache,
)
from python.viz.cam_warp import (  # noqa: E402
    CANONICAL_POSES,
    CamPose,
    CanonicalWarpRig,
    build_warp_lut,
    camera_rotation_cam_to_veh,
    default_canonical_rig,
    intrinsics_matrix,
    warp_frame,
)


def _native_hw(cam_id: str) -> tuple[int, int]:
    return (360, 640) if cam_id in ("wide", "rear") else (480, 640)


def _render_synthetic_horizon(pose: CamPose, width: int, height: int) -> np.ndarray:
    """Independent ground-truth pinhole renderer of horizon (z_veh == 0) + azimuth grid.

    Does NOT call cam_warp.intrinsics_matrix or cam_warp.camera_rotation_cam_to_veh,
    so tests cannot share a bug with the implementation under test.
    """
    f = (float(height) * 0.5) / math.tan(math.radians(pose.fov_v_deg) * 0.5)
    cx = (float(width) - 1.0) * 0.5
    cy = (float(height) - 1.0) * 0.5

    yaw = math.radians(pose.yaw_deg)
    pitch = math.radians(pose.pitch_deg)
    roll = math.radians(pose.roll_deg)
    fwd = np.array([math.sin(yaw) * math.cos(pitch), math.cos(yaw) * math.cos(pitch), math.sin(pitch)])
    up0 = np.array([-math.sin(yaw) * math.sin(pitch), -math.cos(yaw) * math.sin(pitch), math.cos(pitch)])
    right0 = np.cross(fwd, up0)
    down0 = -up0
    right = right0 * math.cos(roll) + down0 * math.sin(roll)
    down = -right0 * math.sin(roll) + down0 * math.cos(roll)
    R = np.column_stack((right, down, fwd))

    us, vs = np.meshgrid(
        np.arange(width, dtype=np.float64),
        np.arange(height, dtype=np.float64),
    )
    rays_cam = np.stack([(us - cx) / f, (vs - cy) / f, np.ones_like(us)], axis=-1)
    rays_cam = rays_cam / np.maximum(np.linalg.norm(rays_cam, axis=-1, keepdims=True), 1e-12)
    rays_veh = rays_cam @ R.T

    # Elevation angle above/below vehicle horizontal plane z = 0
    elev = np.arcsin(np.clip(rays_veh[..., 2], -1.0, 1.0))
    # Azimuth around +Z
    az = np.arctan2(rays_veh[..., 0], rays_veh[..., 1])

    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Ground (elev < 0) dark blue-grey, sky (elev > 0) light grey-blue
    img[elev < 0] = (40, 45, 50)
    img[elev >= 0] = (90, 80, 70)
    # Crisp bright horizon stripe within +-0.008 rad (~0.46 deg) of z_veh == 0
    horizon_mask = np.abs(elev) < 0.008
    img[horizon_mask] = (0, 255, 255)
    # Vertical azimuth markers every 15 deg
    az_deg = np.degrees(az)
    grid_mask = np.abs(((az_deg + 7.5) % 15.0) - 7.5) < 0.45
    img[grid_mask & (~horizon_mask)] = (220, 120, 60)
    return img


def test_identity_warp_byte_exact() -> None:
    rng = np.random.default_rng(12345)
    for cam_id in STRIP_ORDER:
        pose = CANONICAL_POSES[cam_id]
        h, w = _native_hw(cam_id)
        img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        lut = build_warp_lut(pose, pose, src_w=w, src_h=h, dst_w=w, dst_h=h)
        out = warp_frame(img, lut)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert out.tobytes() == img.tobytes(), f"identity warp drifted on {cam_id}"


def test_pitch_roll_fov_recovers_level_horizon() -> None:
    cases = [
        ("main", CamPose(yaw_deg=0.0, pitch_deg=-9.0, roll_deg=7.5, fov_v_deg=40.0)),
        ("pillarL", CamPose(yaw_deg=-78.0, pitch_deg=-6.0, roll_deg=-11.0, fov_v_deg=65.3)),
        ("wide", CamPose(yaw_deg=0.0, pitch_deg=5.0, roll_deg=6.0, fov_v_deg=88.7)),
        ("rear", CamPose(yaw_deg=180.0, pitch_deg=-10.0, roll_deg=-8.0, fov_v_deg=80.0)),
    ]
    for cam_id, src_pose in cases:
        dst_pose = CANONICAL_POSES[cam_id]
        h, w = _native_hw(cam_id)
        src_img = _render_synthetic_horizon(src_pose, w, h)
        lut = build_warp_lut(src_pose, dst_pose, src_w=w, src_h=h, dst_w=w, dst_h=h)
        warped = warp_frame(src_img, lut)

        # Detect bright yellow horizon pixels (G > 200 and R > 200 and B < 60)
        mask = (warped[:, :, 1] > 200) & (warped[:, :, 2] > 200) & (warped[:, :, 0] < 60)
        ys_per_col = []
        xs_per_col = []
        for x in range(w // 6, 5 * w // 6):
            ys = np.flatnonzero(mask[:, x])
            if ys.size > 0:
                xs_per_col.append(float(x))
                ys_per_col.append(float(ys.mean()))
        assert len(xs_per_col) >= w // 2, f"{cam_id}: horizon lost ({len(xs_per_col)} cols)"
        xs_arr = np.array(xs_per_col)
        ys_arr = np.array(ys_per_col)
        cy = (h - 1.0) * 0.5
        max_err = float(np.max(np.abs(ys_arr - cy)))
        slope = float(np.polyfit(xs_arr, ys_arr, 1)[0])
        assert max_err <= 1.0, f"{cam_id}: horizon y max_err={max_err:.3f} px (cy={cy})"
        assert abs(slope) < 0.005, f"{cam_id}: horizon not level slope={slope:.5f}"

    # Two vehicles with different pitch/roll/FOV viewing the same synthetic scene
    # should converge to the same canonical view on their shared valid overlap.
    dst = CANONICAL_POSES["main"]
    pose_a = CamPose(yaw_deg=0.0, pitch_deg=-6.0, roll_deg=0.0, fov_v_deg=34.0)
    pose_b = CamPose(yaw_deg=1.5, pitch_deg=-9.0, roll_deg=5.0, fov_v_deg=38.0)
    img_a = _render_synthetic_horizon(pose_a, 640, 480)
    img_b = _render_synthetic_horizon(pose_b, 640, 480)
    wa = warp_frame(img_a, build_warp_lut(pose_a, dst, 640, 480, 256, 192))
    wb = warp_frame(img_b, build_warp_lut(pose_b, dst, 640, 480, 256, 192))
    valid = (wa.sum(axis=2) > 0) & (wb.sum(axis=2) > 0)
    assert int(valid.sum()) > 256 * 192 * 0.5
    mae = float(np.abs(wa[valid].astype(np.float32) - wb[valid].astype(np.float32)).mean())
    assert mae < 4.0, f"cross-vehicle canonical mismatch mae={mae:.2f}"


def test_default_off_byte_identical_and_layout_preserved() -> None:
    rng = np.random.default_rng(7)
    frames = {
        cid: rng.integers(10, 245, size=(*_native_hw(cid), 3), dtype=np.uint8)
        for cid in STRIP_ORDER
    }

    # Default OFF equals explicit canonical_warp=False
    s_def = compose_strip(frames)
    s_off = compose_strip(frames, canonical_warp=False)
    assert s_def.shape == (CANVAS_H, CANVAS_W, 3) == (192, 2272, 3)
    assert s_def.tobytes() == s_off.tobytes()

    st_def = stitch_frames(frames)
    st_off = stitch_frames(frames, canonical_warp=False)
    assert st_def.bgr.tobytes() == st_off.bgr.tobytes()

    # Enabled: exact 2272x192 layout, 8 px gaps, ego mask, missing sector stays black
    s_on = compose_strip(frames, canonical_warp=True)
    assert s_on.shape == (192, 2272, 3) and s_on.dtype == np.uint8
    assert s_on.tobytes() != s_def.tobytes(), "canonical_warp=True had no effect on pitched rig"
    for left, right in zip(SECTORS, SECTORS[1:]):
        gap = s_on[:, left.x1 : right.x0]
        assert gap.shape[1] == STRIP_GAP_PX and int(gap.max()) == 0
    # Repeater ego-edge masks strictly zero
    rep_l = next(sec for sec in SECTORS if sec.cam_id == "repeatL")
    rep_r = next(sec for sec in SECTORS if sec.cam_id == "repeatR")
    n_l = max(1, int(round(rep_l.width * EGO_EDGE_FRAC)))
    n_r = max(1, int(round(rep_r.width * EGO_EDGE_FRAC)))
    assert int(s_on[:, rep_l.x0 : rep_l.x0 + n_l].max()) == 0
    assert int(s_on[:, rep_r.x1 - n_r : rep_r.x1].max()) == 0

    # Missing camera stays black
    partial = {k: v for k, v in frames.items() if k != "pillarR"}
    s_part = compose_strip(partial, canonical_warp=True)
    pr = next(sec for sec in SECTORS if sec.cam_id == "pillarR")
    assert int(s_part[:, pr.x0 : pr.x1].max()) == 0

    # stitch360 layout preserved when canonical_warp=True
    st_on = stitch_frames(frames, canonical_warp=True)
    expect_w = len(STITCH_ORDER) * SECTOR_W + (len(STITCH_ORDER) - 1) * STITCH_GAP_PX
    assert st_on.bgr.shape == (SECTOR_H, expect_w, 3)
    assert st_on.bgr.tobytes() != st_def.bgr.tobytes()
    for a, b in zip(st_on.sectors, st_on.sectors[1:]):
        assert int(st_on.bgr[:, a.x1 : b.x0].max()) == 0
    assert np.array_equal(st_on.ego_body, st_def.ego_body)


def test_live_vs_cache_byte_parity_all_8_cams() -> None:
    import cv2

    rng = np.random.default_rng(99)
    frames = {
        cid: rng.integers(15, 240, size=(*_native_hw(cid), 3), dtype=np.uint8)
        for cid in STRIP_ORDER
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "rec0"
        for cid, img in frames.items():
            d = root / "raw" / cid
            d.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(d / "000000.png"), img)
        (root / "state.jsonl").write_text(json.dumps({"i": 0, "t": 0.0}) + "\n", encoding="utf-8")

        # Single-root cache with canonical_warp=True
        cache_on = Path(tmp) / "cache_on"
        manifest_on = build_frame_cache(root, cache_on, ",".join(STRIP_ORDER), canonical_warp=True)
        assert manifest_on.get("canonical_warp") is True
        cached_strip = FrameCache(cache_on).canvas(0)
        live_strip = compose_strip(frames, canonical_warp=True)
        assert cached_strip is not None
        assert live_strip.shape == cached_strip.shape == (192, 2272, 3)
        assert live_strip.tobytes() == cached_strip.tobytes(), "live/cache byte parity mismatch (single)"

        # Default cache manifest must remain untouched (no canonical_warp key)
        cache_off = Path(tmp) / "cache_off"
        manifest_off = build_frame_cache(root, cache_off, ",".join(STRIP_ORDER))
        assert "canonical_warp" not in manifest_off
        cached_off = FrameCache(cache_off).canvas(0)
        assert cached_off is not None
        assert cached_off.tobytes() == compose_strip(frames).tobytes()

        # Multi-root cache parity with canonical_warp=True
        root2 = Path(tmp) / "rec1"
        for cid, img in frames.items():
            d = root2 / "raw" / cid
            d.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(d / "000000.png"), img)
        (root2 / "state.jsonl").write_text(json.dumps({"i": 0, "t": 0.0}) + "\n", encoding="utf-8")
        cache_multi = Path(tmp) / "cache_multi"
        manifest_multi = build_multi_frame_cache(
            [root, root2], cache_multi, ",".join(STRIP_ORDER), canonical_warp=True
        )
        assert manifest_multi.get("canonical_warp") is True
        fc_multi = FrameCache(cache_multi)
        src_key = manifest_multi["sources"][0]["key"]
        cached_m = fc_multi.canvas(0, source=src_key)
        assert cached_m is not None
        assert cached_m.tobytes() == live_strip.tobytes(), "live/cache byte parity mismatch (multi)"


def test_edge_cases_and_lut_caching() -> None:
    # Behind-camera rays (huge yaw delta) must paint clean black, no crash/NaN
    src = CamPose(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=60.0)
    dst = CamPose(yaw_deg=150.0, pitch_deg=0.0, roll_deg=0.0, fov_v_deg=60.0)
    lut = build_warp_lut(src, dst, src_w=160, src_h=120, dst_w=160, dst_h=120)
    solid = np.full((120, 160, 3), 200, dtype=np.uint8)
    out = warp_frame(solid, lut)
    assert out.shape == (120, 160, 3) and int(out.max()) == 0

    # Invalid inputs raise ValueError
    for args in (
        (0.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 180.0),
        (float("nan"), 0.0, 0.0, 60.0),
    ):
        try:
            build_warp_lut(CamPose(*args), src, 64, 48, 64, 48)
            raise AssertionError(f"expected ValueError for {args}")
        except ValueError:
            pass
    try:
        build_warp_lut(src, src, 0, 48, 64, 48)
        raise AssertionError("expected ValueError for zero width")
    except ValueError:
        pass

    # Principal point sits at exact pixel grid center ((w-1)/2, (h-1)/2)
    K = intrinsics_matrix(640, 480, 34.0)
    assert abs(K[0, 2] - 319.5) < 1e-12 and abs(K[1, 2] - 239.5) < 1e-12

    # LUT caching returns identical object on repeated calls
    rig = default_canonical_rig()
    lut1 = rig.get_lut("main", src_w=640, src_h=480, dst_w=256, dst_h=192)
    lut2 = rig.get_lut("main", src_w=640, src_h=480, dst_w=256, dst_h=192)
    assert lut1 is lut2


def test_latency_overhead() -> None:
    rng = np.random.default_rng(2026)
    frames = {
        cid: rng.integers(10, 245, size=(*_native_hw(cid), 3), dtype=np.uint8)
        for cid in STRIP_ORDER
    }
    # Warm up LUT cache
    _ = compose_strip(frames, canonical_warp=False)
    _ = compose_strip(frames, canonical_warp=True)

    n_runs = 40
    times_off = []
    times_on = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        compose_strip(frames, canonical_warp=False)
        times_off.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        compose_strip(frames, canonical_warp=True)
        times_on.append((time.perf_counter() - t1) * 1000.0)

    med_off = float(np.median(times_off))
    med_on = float(np.median(times_on))
    p95_on = float(np.percentile(times_on, 95))
    print(
        f"[cam_warp latency] 8-cam 2272x192 compose: OFF median={med_off:.2f}ms "
        f"ON median={med_on:.2f}ms p95={p95_on:.2f}ms"
    )
    assert med_on < 25.0, f"canonical warp too slow: median={med_on:.2f}ms"


def test_cli_flags_default_off() -> None:
    """Real argparse check on both CLIs: default OFF, and --canonical-warp turns it ON."""
    import python.run_vision as run_vision
    from python.train import train_scene

    for name, mod in (("run_vision", run_vision), ("train_scene", train_scene)):
        default = mod.build_parser().parse_args([]).canonical_warp
        enabled = mod.build_parser().parse_args(["--canonical-warp"]).canonical_warp
        assert default is False, f"{name}: --canonical-warp default is {default!r}, expected False"
        assert enabled is True, f"{name}: --canonical-warp parsed as {enabled!r}, expected True"


def _pitched_frames() -> dict[str, np.ndarray]:
    """Synthetic horizon frames from a rig pitched/rolled away from the canonical poses."""
    frames: dict[str, np.ndarray] = {}
    for i, cid in enumerate(STRIP_ORDER):
        base = CANONICAL_POSES[cid]
        pose = CamPose(
            yaw_deg=base.yaw_deg,
            pitch_deg=base.pitch_deg - 6.0 + 1.5 * i,
            roll_deg=base.roll_deg + (5.0 if i % 2 == 0 else -4.0),
            fov_v_deg=base.fov_v_deg,
        )
        h, w = _native_hw(cid)
        frames[cid] = _render_synthetic_horizon(pose, w, h)
    return frames


def _capture_observe(runtime, frames, **kwargs):
    """runtime.observe(...) and the uint8 canvas SceneNet.forward actually received."""
    from python.train import scene_net

    real = scene_net._strip_nchw
    seen: list[np.ndarray] = []

    def spy(strip, **kw):
        seen.append(np.array(strip, copy=True))
        return real(strip, **kw)

    scene_net._strip_nchw = spy
    try:
        runtime.observe(frames, 0.1, **kwargs)
    finally:
        scene_net._strip_nchw = real
    assert len(seen) == 1, f"forward built {len(seen)} inputs, expected 1"
    return seen[0]


def _scene_ckpt_runtime(tmp: Path, cams: tuple[str, ...]):
    import torch

    sys.path.insert(0, str(ROOT / "scripts"))
    from python.train.scene_ckpt_runtime import SceneCkptRuntime
    from python.train.scene_net import SceneNet
    from test_scene_ckpt_shadow import _write_ckpt

    torch.manual_seed(11)
    net = SceneNet(cams=cams).cpu().eval()
    return SceneCkptRuntime(_write_ckpt(tmp, net))


def test_scene_ckpt_runtime_canonical_warp_parity() -> None:
    """--scene-ckpt live path: observe(canonical_warp=...) must match compose_strip / FrameCache."""
    import inspect

    import cv2

    from python.train.cam_strip import extract_cams
    from python.train.scene_ckpt_runtime import SceneCkptRuntime, _main_canvas

    sig = inspect.signature(SceneCkptRuntime.observe).parameters
    assert "canonical_warp" in sig and sig["canonical_warp"].default is False, sig.get("canonical_warp")

    pitched = _pitched_frames()
    rng = np.random.default_rng(2027)
    noisy = {cid: rng.integers(10, 245, size=(*_native_hw(cid), 3), dtype=np.uint8) for cid in STRIP_ORDER}
    subsets = [tuple(STRIP_ORDER), ("main",), ("main", "wide", "narrow")]

    with tempfile.TemporaryDirectory() as tmp:
        for label, frames in (("pitched", pitched), ("noise", noisy)):
            rec = Path(tmp) / f"rec_{label}"
            for cid, img in frames.items():
                d = rec / "raw" / cid
                d.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(d / "000000.png"), img)
            (rec / "state.jsonl").write_text(json.dumps({"i": 0, "t": 0.0}) + "\n", encoding="utf-8")

        for cams in subsets:
            runtime = _scene_ckpt_runtime(Path(tmp) / f"ck_{len(cams)}_{cams[0]}", cams)
            for label, frames in (("pitched", pitched), ("noise", noisy)):
                got_def = _capture_observe(runtime, frames)
                got_off = _capture_observe(runtime, frames, canonical_warp=False)
                got_on = _capture_observe(runtime, frames, canonical_warp=True)
                want_off = extract_cams(compose_strip(frames), cams)
                want_on = extract_cams(compose_strip(frames, canonical_warp=True), cams)
                tag = f"{label} cams={cams}"
                assert got_def.dtype == np.uint8 and got_def.shape == want_off.shape, (tag, got_def.shape)
                assert got_def.tobytes() == want_off.tobytes(), f"{tag}: default observe != unwarped compose_strip"
                assert got_off.tobytes() == got_def.tobytes(), f"{tag}: canonical_warp=False != default"
                assert want_on.tobytes() != want_off.tobytes(), f"{tag}: warp had no effect (vacuous)"
                assert got_on.tobytes() == want_on.tobytes(), (
                    f"{tag}: observe(canonical_warp=True) != warped compose_strip"
                )
                h, w = want_off.shape[:2]
                assert _main_canvas(frames, cams, h, w, 1.0).tobytes() == want_off.tobytes()
                assert _main_canvas(frames, cams, h, w, 1.0, canonical_warp=True).tobytes() == want_on.tobytes()
                # FrameCache built with the same flag, cut to the ckpt's cams
                for flag, want, got in ((False, want_off, got_off), (True, want_on, got_on)):
                    cdir = Path(tmp) / f"cache_{label}_{len(cams)}_{cams[0]}_{int(flag)}"
                    build_frame_cache(
                        Path(tmp) / f"rec_{label}", cdir, ",".join(STRIP_ORDER), canonical_warp=flag
                    )
                    cached = FrameCache(cdir).canvas(0)
                    assert cached is not None
                    cached_cams = extract_cams(cached, cams)
                    assert cached_cams.tobytes() == want.tobytes(), f"{tag}: cache flag={flag} mismatch"
                    assert got.tobytes() == cached_cams.tobytes(), f"{tag}: scene_ckpt observe flag={flag} != FrameCache"
    print("scene_ckpt_runtime canonical_warp: OFF byte-identical, ON == compose_strip/FrameCache (3 cam subsets) OK")


def test_run_vision_passes_canonical_warp_to_scene_ckpt() -> None:
    """The one scene_ckpt.observe call in run_vision passes canonical_warp=bool(args.canonical_warp)."""
    import ast

    src = (ROOT / "python" / "run_vision.py").read_text(encoding="utf-8")
    calls = [
        n
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "observe"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "scene_ckpt"
    ]
    assert len(calls) == 1, f"expected one scene_ckpt.observe call, found {len(calls)}"
    kw = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert "canonical_warp" in kw, f"scene_ckpt.observe lacks canonical_warp: {kw}"
    expr = kw["canonical_warp"].replace('"', "'")
    assert expr in ("bool(getattr(args, 'canonical_warp', False))", "bool(args.canonical_warp)"), expr
    print(f"run_vision -> scene_ckpt.observe(canonical_warp={kw['canonical_warp']}) OK")


def main() -> None:
    test_identity_warp_byte_exact()
    test_pitch_roll_fov_recovers_level_horizon()
    test_default_off_byte_identical_and_layout_preserved()
    test_live_vs_cache_byte_parity_all_8_cams()
    test_edge_cases_and_lut_caching()
    test_latency_overhead()
    test_cli_flags_default_off()
    test_scene_ckpt_runtime_canonical_warp_parity()
    test_run_vision_passes_canonical_warp_to_scene_ckpt()
    print("test_cam_canonical_warp: OK")


if __name__ == "__main__":
    main()
