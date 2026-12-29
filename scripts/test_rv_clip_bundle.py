"""Offline tests for Reality View diffusion toggle, clip-bundle export/load, and model-tier registry.

Zero downloads, deterministic, CPU-only. Exercises real BeamNG clip015 when present on disk.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.data.rv_support_mask import (
    FILLED_CONF_MAX,
    MOVING_VALUE,
    OBSERVED_BORDER_MIN,
    SUPPORT_MEASURED,
    SUPPORT_NO_DEPTH,
    depth_support,
    frame_validity,
)
from python.viz.reality_view_c import CameraPose, chase_pose_default
from python.viz.rv_clip_bundle import (
    _safe_bundle_path,
    BEV_MEMORY_HORIZON_S,
    BUNDLE_FORMAT,
    BUNDLE_SCHEMA_VERSION,
    BevMemoryEntry,
    BevObjectMemory,
    BundleFrame,
    ConditioningFrame,
    DiffusionToggle,
    EgoPose,
    RawSplats,
    RvBundleError,
    apply_diffusion_toggle,
    export_beamng_clip_bundle,
    export_clip_bundle,
    load_clip_bundle,
    resolve_diffusion_enabled,
)
from python.viz.rv_far_view import SkyModel, WorldMemory
from python.viz.rv_model_tiers import (
    LIVE_MAX_LONG_SIDE,
    LIVE_MAX_RSS_GB,
    LIVE_MAX_VRAM_GB,
    ModelTierSpec,
    TierBudgetError,
    get_model_tier,
    list_model_tiers,
    register_model_tier,
    select_model_tier,
    validate_tier_for_mode,
)


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__} from {fn!r}")


def check_model_tiers_registry() -> None:
    tiers = list_model_tiers()
    names = [t.name for t in tiers]
    assert names == ["small", "medium", "large"], f"unexpected tiers: {names}"

    small = get_model_tier("small")
    med = get_model_tier("medium")
    large = get_model_tier("large")

    # Hard GVD live budget constraints on small tier
    assert small.mode == "live" and small.allow_live is True
    assert small.max_vram_gb <= LIVE_MAX_VRAM_GB
    assert small.max_supervisor_rss_gb <= LIVE_MAX_RSS_GB
    assert small.max_input_long_side <= LIVE_MAX_LONG_SIDE
    assert max(small.target_resolution) <= LIVE_MAX_LONG_SIDE
    assert small.requires_clip_bundle is False

    # Offline tiers strictly larger and forbidden in live mode
    for t in (med, large):
        assert t.mode == "offline"
        assert t.allow_live is False
        assert t.requires_clip_bundle is True
    assert small.max_vram_gb < med.max_vram_gb < large.max_vram_gb
    assert small.temporal_window_frames < med.temporal_window_frames < large.temporal_window_frames
    assert small.num_inference_steps < med.num_inference_steps < large.num_inference_steps

    # Mode filtering
    assert [t.name for t in list_model_tiers(mode="live")] == ["small"]
    assert [t.name for t in list_model_tiers(mode="offline")] == ["medium", "large"]
    _assert_raises(ValueError, list_model_tiers, mode="turbo")
    _assert_raises(KeyError, get_model_tier, "xl")

    # Live selection NEVER picks medium/large even on an 11 GB or 24 GB GPU
    picked_live = select_model_tier(mode="live", available_vram_gb=24.0)
    assert picked_live.name == "small"
    _assert_raises(TierBudgetError, select_model_tier, mode="live", available_vram_gb=24.0, preferred="medium")
    _assert_raises(TierBudgetError, select_model_tier, mode="live", available_vram_gb=24.0, preferred="large")
    _assert_raises(TierBudgetError, select_model_tier, mode="live", available_vram_gb=1.0)
    _assert_raises(TierBudgetError, select_model_tier, mode="live", available_vram_gb=4.0, available_rss_gb=1.0)

    # Offline selection scales with VRAM budget
    assert select_model_tier(mode="offline", available_vram_gb=24.0).name == "large"
    assert select_model_tier(mode="offline", available_vram_gb=10.0).name == "medium"
    assert select_model_tier(mode="offline", available_vram_gb=4.0).name == "small"
    _assert_raises(TierBudgetError, select_model_tier, mode="offline", available_vram_gb=0.5)
    _assert_raises(TierBudgetError, select_model_tier, mode="offline", available_vram_gb=6.0, preferred="large")
    _assert_raises(ValueError, select_model_tier, mode="invalid", available_vram_gb=8.0)
    _assert_raises(ValueError, select_model_tier, mode="live", available_vram_gb=float("nan"))

    # validate_tier_for_mode
    assert validate_tier_for_mode("small", "live", available_vram_gb=4.0).name == "small"
    _assert_raises(TierBudgetError, validate_tier_for_mode, "medium", "live", available_vram_gb=16.0)
    _assert_raises(TierBudgetError, validate_tier_for_mode, "large", "offline", available_vram_gb=8.0)
    assert validate_tier_for_mode("large", "offline", available_vram_gb=24.0).name == "large"
    _assert_raises(TierBudgetError, validate_tier_for_mode, "small", "live", available_rss_gb=2.0)
    small_off = ModelTierSpec(
        name="small_offline_only",
        mode="offline",
        max_vram_gb=2.0,
        max_supervisor_rss_gb=4.0,
        max_input_long_side=640,
        target_resolution=(640, 480),
        temporal_window_frames=16,
        num_inference_steps=8,
        allow_live=False,
        requires_clip_bundle=True,
        description="offline-only small tier",
    )
    _assert_raises(TierBudgetError, validate_tier_for_mode, small_off, "live")

    # register_model_tier enforces live hard caps on custom registry
    custom: dict[str, ModelTierSpec] = {}
    ok_live = ModelTierSpec(
        name="tiny_live",
        mode="live",
        max_vram_gb=2.0,
        max_supervisor_rss_gb=6.0,
        target_resolution=(480, 270),
        max_input_long_side=480,
        temporal_window_frames=2,
        num_inference_steps=2,
        requires_clip_bundle=False,
        allow_live=True,
        description="test live tier",
    )
    register_model_tier(ok_live, registry=custom)
    assert "tiny_live" in custom

    # Unsafe live tiers must be rejected
    bad_vram = ModelTierSpec(
        name="bad_vram", mode="live", max_vram_gb=4.5, max_supervisor_rss_gb=8.0,
        target_resolution=(640, 360), max_input_long_side=640, temporal_window_frames=2,
        num_inference_steps=4, requires_clip_bundle=False, allow_live=True, description="bad",
    )
    _assert_raises(TierBudgetError, register_model_tier, bad_vram, registry=custom)

    bad_rss = ModelTierSpec(
        name="bad_rss", mode="live", max_vram_gb=3.0, max_supervisor_rss_gb=13.0,
        target_resolution=(640, 360), max_input_long_side=640, temporal_window_frames=2,
        num_inference_steps=4, requires_clip_bundle=False, allow_live=True, description="bad",
    )
    _assert_raises(TierBudgetError, register_model_tier, bad_rss, registry=custom)

    bad_side = ModelTierSpec(
        name="bad_side", mode="live", max_vram_gb=3.0, max_supervisor_rss_gb=8.0,
        target_resolution=(800, 450), max_input_long_side=800, temporal_window_frames=2,
        num_inference_steps=4, requires_clip_bundle=False, allow_live=True, description="bad",
    )
    _assert_raises(TierBudgetError, register_model_tier, bad_side, registry=custom)

    bad_combo = ModelTierSpec(
        name="bad_combo", mode="offline", max_vram_gb=8.0, max_supervisor_rss_gb=8.0,
        target_resolution=(960, 540), max_input_long_side=960, temporal_window_frames=8,
        num_inference_steps=16, requires_clip_bundle=True, allow_live=True, description="bad",
    )
    _assert_raises(ValueError, register_model_tier, bad_combo, registry=custom)
    print("model tiers registry: small/medium/large + live <=4GB hard cap + validation OK")


def check_diffusion_toggle_zero_overhead() -> None:
    # Default OFF
    st = DiffusionToggle()
    assert st.diffusion_enabled is False
    assert st.render_mode == "raw_splats"
    assert st.passthrough_count == 0
    assert st.diffused_count == 0

    # Precedence & strict parsing (never silently coerce garbage strings)
    assert resolve_diffusion_enabled() is False
    assert resolve_diffusion_enabled(cfg={"diffusion_enabled": True}) is True
    assert resolve_diffusion_enabled(cfg={"diffusion_enabled": True}, env={"GVD_RV_DIFFUSION_ENABLED": "0"}) is False
    assert resolve_diffusion_enabled(cfg={"diffusion_enabled": False}, env={"GVD_RV_DIFFUSION_ENABLED": "true"}) is True
    assert resolve_diffusion_enabled(
        cfg={"diffusion_enabled": False}, env={"GVD_RV_DIFFUSION_ENABLED": "0"}, cli=True
    ) is True
    assert resolve_diffusion_enabled(
        cfg={"diffusion_enabled": True}, env={"GVD_RV_DIFFUSION_ENABLED": "1"}, cli=False
    ) is False
    _assert_raises(ValueError, resolve_diffusion_enabled, cfg={"diffusion_enabled": "false"})
    _assert_raises(ValueError, resolve_diffusion_enabled, cfg={"diffusion_enabled": 1})
    _assert_raises(ValueError, resolve_diffusion_enabled, env={"GVD_RV_DIFFUSION_ENABLED": "maybe"})
    _assert_raises(ValueError, resolve_diffusion_enabled, cli="yes")

    # Zero overhead when OFF: exact object identity, callback NEVER invoked, works with diffuse_fn=None
    raw = np.arange(48 * 64 * 3, dtype=np.uint8).reshape(48, 64, 3)
    calls: list[int] = []

    def fake_diffuse(img, ctx):
        calls.append(1)
        return np.clip(img.astype(np.int32) + 5, 0, 255).astype(np.uint8)

    out_off = apply_diffusion_toggle(raw, st, diffuse_fn=fake_diffuse, context={"frame": 0})
    assert out_off is raw, "OFF must return exact raw array identity (zero copy)"
    assert calls == [], "OFF must never invoke diffuse_fn"
    assert st.passthrough_count == 1 and st.diffused_count == 0

    out_off_none = apply_diffusion_toggle(raw, st, diffuse_fn=None)
    assert out_off_none is raw
    assert st.passthrough_count == 2

    # Toggle ON
    assert st.toggle() is True
    assert st.diffusion_enabled is True
    assert st.render_mode == "diffusion"
    _assert_raises(RvBundleError, apply_diffusion_toggle, raw, st, diffuse_fn=None)

    out_on = apply_diffusion_toggle(raw, st, diffuse_fn=fake_diffuse, context={"frame": 1})
    assert out_on is not raw
    assert len(calls) == 1
    assert int(out_on[0, 0, 0]) == int(raw[0, 0, 0]) + 5
    assert st.diffused_count == 1

    # Toggle back OFF
    assert st.toggle() is False
    assert st.render_mode == "raw_splats"
    _assert_raises(TypeError, st.set_enabled, "true")

    # Live mode refuses offline tiers when diffusion is enabled
    _assert_raises(
        TierBudgetError,
        DiffusionToggle,
        diffusion_enabled=True,
        tier_name="large",
        mode="live",
        available_vram_gb=11.0,
    )
    # Offline mode allows large tier when VRAM fits
    st_offline = DiffusionToggle(
        diffusion_enabled=True, tier_name="large", mode="offline", available_vram_gb=24.0
    )
    assert st_offline.tier_name == "large"
    print("diffusion toggle: default OFF, zero-copy passthrough, ON validation, tier gate OK")


def check_bev_object_memory_15s() -> None:
    mem = BevObjectMemory()
    assert mem.horizon_s == BEV_MEMORY_HORIZON_S == 15.0
    _assert_raises(ValueError, BevObjectMemory, horizon_s=0.0)
    _assert_raises(ValueError, BevObjectMemory, horizon_s=-5.0)
    _assert_raises(ValueError, BevObjectMemory, horizon_s=float("nan"))

    e1 = BevMemoryEntry(
        track_id=101,
        pos_xyz=(10.0, 20.0, 0.5),
        vel_xy=(0.0, 2.0),
        size_lwh=(4.5, 2.0, 1.5),
        yaw_rad=math.pi / 2.0,
        class_id=5,
        confidence=1.0,
    )
    snap0 = mem.update(t_s=100.0, detections=[e1])
    assert len(snap0) == 1
    assert snap0.visible[0] == True
    assert snap0.age_s[0] == 0.0
    assert np.allclose(snap0.pos_xyz[0], [10.0, 20.0, 0.5])

    # Object hidden for 5 s -> retained, visible=False, extrapolated by vel*dt, decayed confidence
    snap5 = mem.update(t_s=105.0, detections=[])
    assert len(snap5) == 1
    assert snap5.track_id[0] == 101
    assert snap5.visible[0] == False
    assert math.isclose(float(snap5.age_s[0]), 5.0, abs_tol=1e-6)
    assert np.allclose(snap5.pos_xyz[0], [10.0, 30.0, 0.5], atol=1e-5)
    assert 0.0 < float(snap5.confidence[0]) < 1.0

    # Exact 15.0 s boundary -> still retained
    snap15 = mem.update(t_s=115.0, detections=[])
    assert len(snap15) == 1
    assert math.isclose(float(snap15.age_s[0]), 15.0, abs_tol=1e-6)

    # Strictly past 15.0 s -> pruned
    snap_exp = mem.update(t_s=115.01, detections=[])
    assert len(snap_exp) == 0

    # Re-observation before expiry resets age & visibility
    mem2 = BevObjectMemory(horizon_s=15.0)
    mem2.update(t_s=0.0, detections=[e1])
    mem2.update(t_s=10.0, detections=[])
    e1_reseen = BevMemoryEntry(
        track_id=101, pos_xyz=(11.0, 41.0, 0.5), vel_xy=(0.0, 1.0),
        size_lwh=(4.5, 2.0, 1.5), yaw_rad=1.5, class_id=5, confidence=0.95,
    )
    snap_re = mem2.update(t_s=12.0, detections=[e1_reseen])
    assert len(snap_re) == 1 and bool(snap_re.visible[0]) is True and float(snap_re.age_s[0]) == 0.0

    # Backward clock and NaN pose rejected
    _assert_raises(RvBundleError, mem2.update, t_s=11.0, detections=[])
    bad_entry = BevMemoryEntry(
        track_id=202, pos_xyz=(float("nan"), 0.0, 0.0), vel_xy=(0.0, 0.0),
        size_lwh=(4.0, 2.0, 1.5), yaw_rad=0.0, class_id=5,
    )
    _assert_raises(RvBundleError, mem2.update, t_s=13.0, detections=[bad_entry])
    print("bev object memory 15s: seen-then-hidden retention, extrapolation, 15s expiry, guards OK")


def _make_synthetic_bundle_inputs():
    h, w = 24, 32
    chase = chase_pose_default(width=w, height=h)
    sky_dirs = np.array([[0.0, 1.0, 0.4], [0.2, 0.9, 0.5], [-0.2, 0.9, 0.6]] * 20, dtype=np.float64)
    sky_rgb = np.tile(np.array([[130, 190, 245]], dtype=np.uint8), (sky_dirs.shape[0], 1))
    sky = SkyModel.from_samples(sky_dirs, sky_rgb)

    mem = BevObjectMemory(horizon_s=15.0)
    wmem = WorldMemory()
    wmem.add(
        np.array([[1.0, 8.0, 0.0], [-1.0, 9.0, 0.2]], dtype=np.float64),
        np.array([[120, 120, 120], [100, 140, 100]], dtype=np.uint8),
        np.array([0.2, 0.2], dtype=np.float64),
        t_s=10.0,
    )

    frames: list[BundleFrame] = []
    for idx in range(3):
        t_s = 10.0 + idx * 2.0
        xyz = np.array(
            [[0.0, 5.0 + idx, 0.2], [1.5, 8.0 + idx, 1.0], [-1.5, 10.0 + idx, 0.5]],
            dtype=np.float32,
        )
        rgb_pts = np.array([[200, 100, 50], [80, 180, 90], [60, 120, 220]], dtype=np.uint8)
        foot = np.array([0.15, 0.20, 0.25], dtype=np.float32)
        labels = np.array([2, 5, 12], dtype=np.int32)
        splats = RawSplats(xyz=xyz, rgb=rgb_pts, footprint_m=foot, labels=labels)

        # Depth + SPECTRA-ref support (0=measured, 4=filled, 255=no_depth even where depth>0) + moving
        depth_m = np.full((h, w), 12.0 + idx, dtype=np.float32)
        depth_m[:4, :] = np.nan  # sky no-return
        support = np.full((h, w), SUPPORT_MEASURED, dtype=np.uint8)
        support[:4, :] = SUPPORT_NO_DEPTH
        support[6:10, 6:12] = 4  # filled pixels (4 px from measured)
        support[12:15, 14:18] = SUPPORT_NO_DEPTH  # 255=no_depth even though depth_m > 0!
        moving = np.zeros((h, w), dtype=np.uint8)
        moving[16:20, 10:16] = MOVING_VALUE

        rgb_img = np.full((h, w, 3), 40 + idx * 20, dtype=np.uint8)
        cond = ConditioningFrame.from_arrays(
            cam_id="main",
            rgb=rgb_img,
            depth_m=depth_m,
            support=support,
            moving=moving,
        )

        dets = []
        if idx == 0:
            dets.append(
                BevMemoryEntry(
                    track_id=7, pos_xyz=(2.0, 15.0, 0.5), vel_xy=(0.0, 3.0),
                    size_lwh=(4.4, 1.9, 1.4), yaw_rad=0.1, class_id=5,
                )
            )
        bev_snap = mem.update(t_s=t_s, detections=dets)
        ego = EgoPose(
            t_s=t_s,
            pos_m=(0.0, float(idx) * 10.0, 0.0),
            direction=(0.0, 1.0, 0.0),
            up=(0.0, 0.0, 1.0),
            speed_mps=5.0,
            yaw_rate=0.0,
        )
        frames.append(
            BundleFrame(
                frame_index=idx,
                ego_pose=ego,
                chase_cam=chase,
                splats=splats,
                conditioning={"main": cond},
                bev_memory=bev_snap,
            )
        )
    return frames, sky, wmem


def _dir_sha256_map(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def check_bundle_roundtrip_and_determinism() -> None:
    frames, sky, wmem = _make_synthetic_bundle_inputs()
    tmp = Path(tempfile.mkdtemp(prefix="rv_bundle_test_"))
    try:
        dir_a = tmp / "bundle_a"
        dir_b = tmp / "bundle_b"
        manifest_a = export_clip_bundle(
            dir_a,
            clip_id="synth_clip_001",
            frames=frames,
            sky=sky,
            world_memory=wmem,
            target_tier="large",
        )
        manifest_b = export_clip_bundle(
            dir_b,
            clip_id="synth_clip_001",
            frames=frames,
            sky=sky,
            world_memory=wmem,
            target_tier="large",
        )
        assert manifest_a == manifest_b
        assert manifest_a["support_ref_schema"]["measured"] == SUPPORT_MEASURED
        assert manifest_a["support_ref_schema"]["no_depth"] == SUPPORT_NO_DEPTH
        assert _dir_sha256_map(dir_a) == _dir_sha256_map(dir_b), "bundle export must be byte-deterministic"

        loaded = load_clip_bundle(dir_a, verify_checksums=True)
        assert loaded.manifest["schema_version"] == BUNDLE_SCHEMA_VERSION
        assert loaded.manifest["format"] == BUNDLE_FORMAT
        assert loaded.manifest["clip_id"] == "synth_clip_001"
        assert loaded.manifest["frame_count"] == 3
        assert loaded.manifest["diffusion_enabled"] is False
        assert loaded.manifest["target_tier"] == "large"
        assert loaded.manifest["bev_memory_horizon_s"] == 15.0

        # Sky round-trip
        assert loaded.sky.source == sky.source
        assert np.array_equal(loaded.sky.grid, sky.grid)

        # WorldMemory static voxels round-trip
        assert loaded.world_memory_xyz is not None and loaded.world_memory_xyz.shape == (2, 3)

        # Per-frame round-trip & #385 alignment
        assert len(loaded.frames) == 3
        for orig, got in zip(frames, loaded.frames):
            assert got.frame_index == orig.frame_index
            assert np.array_equal(got.splats.xyz, orig.splats.xyz)
            assert np.array_equal(got.splats.rgb, orig.splats.rgb)
            assert np.array_equal(got.splats.footprint_m, orig.splats.footprint_m)
            assert np.array_equal(got.splats.labels, orig.splats.labels)
            assert got.ego_pose == orig.ego_pose
            assert got.chase_cam == orig.chase_cam

            # BEV 15s hidden-object memory round-trip
            assert np.array_equal(got.bev_memory.track_id, orig.bev_memory.track_id)
            assert np.array_equal(got.bev_memory.visible, orig.bev_memory.visible)
            assert np.allclose(got.bev_memory.pos_xyz, orig.bev_memory.pos_xyz)
            assert np.allclose(got.bev_memory.age_s, orig.bev_memory.age_s)

            # Conditioning & #385 rv_support_mask alignment
            c_orig = orig.conditioning["main"]
            c_got = got.conditioning["main"]
            assert np.array_equal(c_got.rgb, c_orig.rgb)
            assert np.array_equal(c_got.depth_m, c_orig.depth_m, equal_nan=True)
            assert np.array_equal(c_got.support, c_orig.support)
            assert np.array_equal(c_got.moving, c_orig.moving)
            assert np.array_equal(c_got.support_confidence, c_orig.support_confidence)
            assert c_got.validity == c_orig.validity

            # Verify exact agreement with python.data.rv_support_mask
            sm = depth_support(c_got.depth_m, support=c_got.support)
            fv = frame_validity(c_got.depth_m, support=c_got.support, moving=c_got.moving).to_dict()
            assert np.array_equal(c_got.support_confidence, sm.confidence)
            assert c_got.validity == fv
            # support == 255 must yield confidence == 0 even where depth_m > 0
            assert np.all(c_got.support_confidence[12:15, 14:18] == 0.0)
            # filled pixels must be in (0, FILLED_CONF_MAX]
            filled_conf = c_got.support_confidence[6:10, 6:12]
            assert np.all((filled_conf > 0.0) & (filled_conf <= FILLED_CONF_MAX))
            # interior measured pixels >= OBSERVED_BORDER_MIN
            assert float(c_got.support_confidence[10, 10]) >= OBSERVED_BORDER_MIN

        # Frame 2 specifically has track 7 hidden for 4.0 s
        assert len(loaded.frames[2].bev_memory) == 1
        assert bool(loaded.frames[2].bev_memory.visible[0]) is False
        assert math.isclose(float(loaded.frames[2].bev_memory.age_s[0]), 4.0, abs_tol=1e-6)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("bundle round-trip & determinism: byte-identical export, #385 alignment, 15s BEV OK")


def check_bundle_validation_and_tamper_rejection() -> None:
    frames, sky, _ = _make_synthetic_bundle_inputs()
    tmp = Path(tempfile.mkdtemp(prefix="rv_bundle_tamper_"))
    try:
        bdir = tmp / "b"
        export_clip_bundle(bdir, clip_id="tamper_test", frames=frames, sky=sky)

        # 1. Tamper with an npz byte -> checksum failure
        target = bdir / "frames" / "f000000_splats.npz"
        orig_bytes = target.read_bytes()
        target.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
        _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=True)
        target.write_bytes(orig_bytes)

        # 2. Missing file -> error
        target.unlink()
        _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=True)
        target.write_bytes(orig_bytes)

        # 3. Bad schema version -> error
        mpath = bdir / "manifest.json"
        m_orig = json.loads(mpath.read_text(encoding="utf-8"))
        m_bad_ver = dict(m_orig, schema_version=999)
        mpath.write_text(json.dumps(m_bad_ver), encoding="utf-8")
        _assert_raises(RvBundleError, load_clip_bundle, bdir)

        # 4. Path traversal in manifest files -> error
        m_trav = dict(m_orig)
        m_dot = dict(m_orig)
        m_dot["files"] = dict(m_orig["files"], **{"frames/../sky.npz": m_orig["files"]["sky.npz"]})
        mpath.write_text(json.dumps(m_dot), encoding="utf-8")
        _assert_raises(RvBundleError, load_clip_bundle, bdir)

        m_trav["files"] = dict(m_orig["files"], **{"../escape.npz": "0" * 64})
        mpath.write_text(json.dumps(m_trav), encoding="utf-8")
        _assert_raises(RvBundleError, load_clip_bundle, bdir)
        mpath.write_text(json.dumps(m_orig), encoding="utf-8")

        # 5. Export rejects NaN splats, negative footprints, mismatched shapes
        _assert_raises(
            RvBundleError,
            RawSplats,
            xyz=np.array([[float("nan"), 1.0, 0.0]], dtype=np.float32),
            rgb=np.array([[10, 20, 30]], dtype=np.uint8),
            footprint_m=np.array([0.1], dtype=np.float32),
        )
        _assert_raises(
            RvBundleError,
            RawSplats,
            xyz=np.array([[0.0, 1.0, 0.0]], dtype=np.float32),
            rgb=np.array([[10, 20, 30]], dtype=np.uint8),
            footprint_m=np.array([-0.1], dtype=np.float32),
        )
        _assert_raises(
            RvBundleError,
            ConditioningFrame.from_arrays,
            cam_id="main",
            rgb=np.zeros((16, 16, 3), dtype=np.uint8),
            depth_m=np.ones((16, 16), dtype=np.float32),
            support=np.zeros((8, 16), dtype=np.uint8),
        )
        _assert_raises(RvBundleError, export_clip_bundle, tmp / "empty", clip_id="e", frames=[], sky=sky)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("bundle validation & tamper rejection: checksum, missing, schema, traversal, NaN guards OK")


def check_safety_isolation() -> None:
    forbidden = ("safety", "aeb", "heartbeat", "engage", "actuation", "control", "supervisor")
    for rel in ("python/viz/rv_clip_bundle.py", "python/viz/rv_model_tiers.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for mod in names:
                parts = [p.lower() for p in mod.split(".")]
                for bad in forbidden:
                    assert bad not in parts, f"{rel} imports forbidden safety module {mod!r}"
    print("safety isolation: zero safety/actuation/heartbeat imports in new RV modules OK")


def check_real_clip015_roundtrip() -> None:
    clip_dir = Path("/workspace/rv-preview/v2src/clip015")
    depth_dir = Path("/workspace/rv-preview/v2src/gt_eval_only")
    if not (clip_dir / "state.jsonl").is_file():
        print("real clip015: not present on this host (skipped; synthetic suite covers all contracts)")
        return

    tmp = Path(tempfile.mkdtemp(prefix="rv_clip015_bundle_"))
    try:
        out_dir = tmp / "clip015_bundle"
        manifest = export_beamng_clip_bundle(
            clip_dir,
            out_dir,
            depth_dir=depth_dir if depth_dir.is_dir() else None,
            cam_id="main",
            start_frame=0,
            max_frames=16,
            stride=8,
            target_tier="large",
        )
        loaded = load_clip_bundle(out_dir, verify_checksums=True)
        assert loaded.manifest == manifest
        assert loaded.manifest["frame_count"] == 16
        assert loaded.manifest["diffusion_enabled"] is False
        assert loaded.manifest["bev_memory_horizon_s"] == 15.0

        total_pts = 0
        saw_hidden = False
        for fr in loaded.frames:
            assert np.all(np.isfinite(fr.splats.xyz))
            assert np.all(fr.splats.footprint_m >= 0.0)
            total_pts += int(fr.splats.xyz.shape[0])
            c = fr.conditioning["main"]
            assert c.rgb.ndim == 3 and c.rgb.shape[2] == 3
            assert c.depth_m.shape == c.rgb.shape[:2]
            assert c.support.shape == c.depth_m.shape
            assert "is_valid" in c.validity
            if len(fr.bev_memory) > 0 and bool(np.any(~fr.bev_memory.visible)):
                saw_hidden = True

            # Verify diffusion OFF zero-overhead passthrough on real frame RGB
            st = DiffusionToggle()
            assert apply_diffusion_toggle(c.rgb, st) is c.rgb

        assert total_pts > 0, "expected real unprojected splats from clip015"
        assert saw_hidden, "expected clip015 traffic tracks to exercise seen-then-hidden 15s BEV memory"
        print(
            f"real clip015 round-trip: 16 frames, {total_pts} splats, "
            f"sky={loaded.sky.source}, hidden_bev_seen={saw_hidden}, checksums OK"
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _export_fresh(tmp: Path, name: str, *, world_memory=None) -> Path:
    frames, sky, wmem = _make_synthetic_bundle_inputs()
    bdir = tmp / name
    export_clip_bundle(
        bdir, clip_id=name, frames=frames, sky=sky,
        world_memory=wmem if world_memory else None,
    )
    return bdir


def _read_manifest(bdir: Path) -> dict:
    return json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))


def _write_manifest(bdir: Path, m: dict) -> None:
    (bdir / "manifest.json").write_text(json.dumps(m), encoding="utf-8")


def check_r2_skeptic2_rework() -> None:
    """Regression tests for Skeptic 2 R1 findings on PR #389."""
    frames, sky, wmem = _make_synthetic_bundle_inputs()
    tmp = Path(tempfile.mkdtemp(prefix="rv_bundle_r2_"))
    try:
        # --- [Major] every referenced artifact must be listed in manifest["files"] ---
        referenced = [
            "sky.npz",
            "poses.json",
            "world_memory.npz",
            "frames/f000000_splats.npz",
            "frames/f000001_bev_memory.npz",
            "frames/f000002_cond_main.npz",
        ]
        for i, rel in enumerate(referenced):
            bdir = _export_fresh(tmp, f"omit_{i}", world_memory=True)
            m = _read_manifest(bdir)
            assert m["has_world_memory"] is True
            assert rel in m["files"], rel
            del m["files"][rel]
            _write_manifest(bdir, m)
            # tamper the artifact too (still a valid npz / json) -> must not load silently
            fp = bdir / rel
            if rel.endswith(".npz"):
                with np.load(fp, allow_pickle=False) as z:
                    arrs = {k: z[k].copy() for k in z.files}
                np.savez(fp, **arrs)
            _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=True)
            # unlisted but present: verify_checksums=False does not claim integrity, still loads
            load_clip_bundle(bdir, verify_checksums=False)

        # omitted + tampered splats content (exact Skeptic 2 P1)
        bdir = _export_fresh(tmp, "omit_tamper")
        m = _read_manifest(bdir)
        del m["files"]["frames/f000000_splats.npz"]
        _write_manifest(bdir, m)
        fp = bdir / "frames" / "f000000_splats.npz"
        with np.load(fp, allow_pickle=False) as z:
            arrs = {k: z[k].copy() for k in z.files}
        arrs["xyz"][0, 0] = 999.0
        np.savez(fp, **arrs)
        _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=True)

        # --- missing artifact -> RvBundleError even when unlisted / verify_checksums=False ---
        for verify in (True, False):
            for rel in ("sky.npz", "poses.json", "world_memory.npz", "frames/f000001_splats.npz",
                        "frames/f000000_bev_memory.npz", "frames/f000002_cond_main.npz"):
                bdir = _export_fresh(tmp, f"missing_{verify}_{rel.replace('/', '_')}", world_memory=True)
                m = _read_manifest(bdir)
                del m["files"][rel]
                _write_manifest(bdir, m)
                (bdir / rel).unlink()
                _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=verify)
            # listed but missing, verify_checksums=False
            bdir = _export_fresh(tmp, f"missing_listed_{verify}")
            (bdir / "sky.npz").unlink()
            _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=verify)

        # --- support_ref_schema validated against #385 constants ---
        good = {"measured": SUPPORT_MEASURED, "filled_max": 254, "no_depth": SUPPORT_NO_DEPTH, "moving": MOVING_VALUE}
        bdir = _export_fresh(tmp, "schema_ok")
        assert _read_manifest(bdir)["support_ref_schema"] == good
        load_clip_bundle(bdir)
        bad_schemas = [
            {"measured": 99, "filled_max": 1, "no_depth": 0, "moving": 1},
            dict(good, measured=1),
            dict(good, filled_max=253),
            dict(good, no_depth=0),
            dict(good, moving=1),
            dict(good, measured=False),
            dict(good, no_depth=255.0),
            {k: v for k, v in good.items() if k != "moving"},
            None,
            [0, 254, 255, 255],
        ]
        for i, bad in enumerate(bad_schemas):
            bdir = _export_fresh(tmp, f"schema_bad_{i}")
            m = _read_manifest(bdir)
            if bad is None:
                del m["support_ref_schema"]
            else:
                m["support_ref_schema"] = bad
            _write_manifest(bdir, m)
            _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=True)

        # --- N13: poses.json that is not a JSON object (with matching checksum) -> RvBundleError ---
        for i, bad_poses in enumerate ([[1], [], "frames", 5, None]):
            bdir = _export_fresh(tmp, f"poses_not_object_{i}")
            pj = bdir / "poses.json"
            pj.write_text(json.dumps(bad_poses), encoding="utf-8")
            m = _read_manifest(bdir)
            m["files"]["poses.json"] = hashlib.sha256(pj.read_bytes()).hexdigest()
            _write_manifest(bdir, m)
            try:
                load_clip_bundle(bdir, verify_checksums=True)
            except RvBundleError:
                pass
            except Exception as e:
                raise AssertionError(
                    f"poses.json={bad_poses!r} raised {type(e).__name__} instead of RvBundleError: {e}"
                )
            else:
                raise AssertionError(f"poses.json={bad_poses!r} loaded without error")

        # --- cam_id validation on export (no traversal / separators / drive / whitespace) ---
        fr0 = frames[0]
        for bad_cam in ("../../escaped_cam", "..", "a/b", "a\\b", "C:cam", "", " ", "main cam", "cam.npz"):
            evil_cond = dict(fr0.conditioning)
            evil_cond[bad_cam] = evil_cond.pop("main")
            evil = BundleFrame(
                frame_index=fr0.frame_index, ego_pose=fr0.ego_pose, chase_cam=fr0.chase_cam,
                splats=fr0.splats, conditioning=evil_cond, bev_memory=fr0.bev_memory,
            )
            out = tmp / "camid_parent" / "bundle"
            assert not out.exists()
            _assert_raises(RvBundleError, export_clip_bundle, out, clip_id="evil", frames=[evil], sky=sky)
            # N06: bad cam_id must be rejected BEFORE any directory/file is created (no partial bundle)
            assert not out.exists(), f"rejected export for cam_id={bad_cam!r} left partial output dir {out}"
            assert not (tmp / "camid_parent" / "escaped_cam.npz").exists()
            assert not (tmp / "escaped_cam.npz").exists()
        for ok_cam in ("main", "rear-left", "cam_2"):
            ok_cond = {ok_cam: next(iter(fr0.conditioning.values()))}
            okf = BundleFrame(
                frame_index=fr0.frame_index, ego_pose=fr0.ego_pose, chase_cam=fr0.chase_cam,
                splats=fr0.splats, conditioning=ok_cond, bev_memory=fr0.bev_memory,
            )
            out = tmp / f"camid_ok_{ok_cam}"
            export_clip_bundle(out, clip_id="ok", frames=[okf], sky=sky)
            assert ok_cam in load_clip_bundle(out).frames[0].conditioning

        # --- backslash / drive-prefix paths rejected by _safe_bundle_path itself ---
        for bad_rel in ("frames\\..\\sky.npz", "frames\\f000000_splats.npz", "C:/sky.npz", "C:sky.npz",
                        "\\\\server\\share\\sky.npz", "/sky.npz", "frames/./f000000_splats.npz",
                        "frames//f000000_splats.npz", "../sky.npz"):
            bdir = _export_fresh(tmp, "bs_" + str(abs(hash(bad_rel))))
            m = _read_manifest(bdir)
            m["files"][bad_rel] = m["files"]["sky.npz"]
            _write_manifest(bdir, m)
            try:
                load_clip_bundle(bdir, verify_checksums=True)
            except RvBundleError as e:
                msg = str(e)
                assert "missing bundle artifact" not in msg, f"{bad_rel!r} rejected only by is_file(): {msg}"
            else:
                raise AssertionError(f"unsafe manifest path accepted: {bad_rel!r}")
            _assert_raises(RvBundleError, _safe_bundle_path, bdir, bad_rel)
        bdir = _export_fresh(tmp, "safe_ok")
        assert _safe_bundle_path(bdir, "frames/f000000_splats.npz") == (bdir / "frames" / "f000000_splats.npz").resolve()

        # --- select_model_tier validates custom registry specs (preferred=None) ---
        def _spec(name, mode, **kw):
            base = dict(
                name=name, mode=mode, max_vram_gb=3.0, max_supervisor_rss_gb=8.0,
                target_resolution=(640, 360), max_input_long_side=640, temporal_window_frames=4,
                num_inference_steps=4, requires_clip_bundle=(mode == "offline"),
                allow_live=(mode == "live"), description="t",
            )
            base.update(kw)
            return ModelTierSpec(**base)

        sneaky = _spec("sneaky_live", "live", target_resolution=(1280, 720), max_input_long_side=1280)
        _assert_raises(TierBudgetError, select_model_tier, mode="live", available_vram_gb=4.0,
                       registry={"sneaky_live": sneaky})
        sneaky_res_only = _spec("sneaky_res", "live", target_resolution=(1280, 720), max_input_long_side=640)
        _assert_raises(TierBudgetError, select_model_tier, mode="live", available_vram_gb=4.0,
                       registry={"sneaky_res": sneaky_res_only})
        sneaky_offline = _spec("sneaky_off", "offline", max_vram_gb=8.0, allow_live=True)
        _assert_raises(ValueError, select_model_tier, mode="offline", available_vram_gb=24.0,
                       registry={"sneaky_off": sneaky_offline})
        # valid custom registry still selects normally
        assert select_model_tier(mode="live", available_vram_gb=4.0,
                                 registry={"tiny": _spec("tiny", "live")}).name == "tiny"

        # --- atomic BevObjectMemory.update ---
        mem = BevObjectMemory(horizon_s=15.0)
        good_det = BevMemoryEntry(track_id=1, pos_xyz=(1, 2, 0), vel_xy=(0, 0), size_lwh=(4, 2, 1.5), yaw_rad=0.0)
        bad_det = BevMemoryEntry(track_id=2, pos_xyz=(float("nan"), 2, 0), vel_xy=(0, 0), size_lwh=(4, 2, 1.5), yaw_rad=0.0)
        mem.update(t_s=5.0, detections=[good_det])
        before_tracks = dict(mem._tracks)
        before_t = mem._last_t_s
        _assert_raises(RvBundleError, mem.update, t_s=10.0, detections=[
            BevMemoryEntry(track_id=3, pos_xyz=(5, 5, 0), vel_xy=(0, 0), size_lwh=(4, 2, 1.5), yaw_rad=0.0),
            bad_det,
        ])
        assert mem._last_t_s == before_t, "failed update must not advance _last_t_s"
        assert mem._tracks == before_tracks, "failed update must not commit partial detections"
        snap6 = mem.update(t_s=6.0, detections=[])
        assert len(snap6) == 1 and int(snap6.track_id[0]) == 1
        # bad confidence / size on 2nd detection also rolls back
        before_tracks = dict(mem._tracks)
        before_t = mem._last_t_s
        _assert_raises(RvBundleError, mem.update, t_s=7.0, detections=[
            BevMemoryEntry(track_id=4, pos_xyz=(5, 5, 0), vel_xy=(0, 0), size_lwh=(4, 2, 1.5), yaw_rad=0.0),
            BevMemoryEntry(track_id=5, pos_xyz=(5, 5, 0), vel_xy=(0, 0), size_lwh=(0, 2, 1.5), yaw_rad=0.0),
        ])
        assert mem._last_t_s == before_t and mem._tracks == before_tracks

        # --- bev_memory_horizon_s must be finite and > 0 ---
        for bad_h in (-5.0, 0.0, float("nan"), float("inf"), True, "15"):
            _assert_raises(RvBundleError, export_clip_bundle, tmp / "bad_h", clip_id="h", frames=frames,
                           sky=sky, bev_memory_horizon_s=bad_h)
        m_ok = export_clip_bundle(tmp / "ok_h", clip_id="h", frames=frames, sky=sky, bev_memory_horizon_s=15.0)
        assert m_ok["bev_memory_horizon_s"] == 15.0

        # --- surviving mutants M02, M03, M15, M16 ---
        # M02: offline tier may not set allow_live=True (use budgets within live caps so only this guard rejects)
        off_allow = _spec("off_allow_live", "offline", max_vram_gb=2.0, max_supervisor_rss_gb=4.0, allow_live=True)
        reg2: dict = {}
        try:
            register_model_tier(off_allow, registry=reg2)
        except ValueError as e:
            assert "allow_live" in str(e), f"unexpected rejection reason: {e}"
        else:
            raise AssertionError("register_model_tier accepted mode='offline' with allow_live=True")
        assert "off_allow_live" not in reg2

        # M03: live tier with max_input_long_side=640 but target_resolution long side 1024
        live_big_target = _spec("live_big_target", "live", target_resolution=(1024, 576), max_input_long_side=640)
        _assert_raises(TierBudgetError, register_model_tier, live_big_target, registry={})
        _assert_raises(TierBudgetError, validate_tier_for_mode, live_big_target, "live")

        # M15: manifest.frame_count != len(poses.frames)
        bdir = _export_fresh(tmp, "frame_count")
        m = _read_manifest(bdir)
        assert m["frame_count"] == 3
        m["frame_count"] = 2
        _write_manifest(bdir, m)
        _assert_raises(RvBundleError, load_clip_bundle, bdir, verify_checksums=True)

        # M16: export validates target_tier for offline mode
        _assert_raises(KeyError, export_clip_bundle, tmp / "tier_unknown", clip_id="t", frames=frames,
                       sky=sky, target_tier="nonexistent_tier")
        assert export_clip_bundle(tmp / "tier_medium", clip_id="t", frames=frames, sky=sky,
                                  target_tier="medium")["target_tier"] == "medium"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("r2 skeptic2 rework: artifact listing, missing->RvBundleError, schema, cam_id, paths, tier validation, atomic BEV, horizon, M02/M03/M15/M16 OK")


def main() -> int:
    check_model_tiers_registry()
    check_diffusion_toggle_zero_overhead()
    check_bev_object_memory_15s()
    check_bundle_roundtrip_and_determinism()
    check_bundle_validation_and_tamper_rejection()
    check_r2_skeptic2_rework()
    check_safety_isolation()
    check_real_clip015_roundtrip()
    print("test_rv_clip_bundle: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
