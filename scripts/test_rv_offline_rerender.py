"""Tests for opt-in Offline Reality View Clip-Bundle Re-Renderer & Temporal Coherence CLI."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from python.data.rv_support_mask import (
    MOVING_VALUE,
    SUPPORT_MEASURED,
    SUPPORT_NO_DEPTH,
)
from python.viz.rv_offline_rerender import (
    BUNDLE_FORMAT,
    BUNDLE_SCHEMA_VERSION,
    SUPPORTED_TIERS,
    RerenderConfig,
    RerenderInputFrame,
    RvRerenderError,
    hole_only_temporal_refiner,
    load_beamng_clip_frames,
    load_bundle_frames,
    load_clip_sequence,
    main as cli_main,
    rerender_frame_if_enabled,
    run_offline_rerender,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_CLIP015 = Path("/workspace/rv-preview/v2src/clip015")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_bundle(
    root: Path,
    *,
    num_frames: int = 4,
    h: int = 96,
    w: int = 128,
    camera: str = "main",
    with_flickering_holes: bool = True,
    with_moving_hole: bool = False,
) -> Path:
    """Write a #389-compatible clip bundle on disk without importing #389."""
    frames_dir = root / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    pose_rows: list[dict] = []

    # Static textured background
    yy, xx = np.mgrid[0:h, 0:w]
    base_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    base_rgb[:, :, 0] = np.clip((xx * 255) // max(1, w - 1), 20, 220).astype(np.uint8)
    base_rgb[:, :, 1] = np.clip((yy * 255) // max(1, h - 1), 30, 210).astype(np.uint8)
    base_rgb[:, :, 2] = 120

    for idx in range(num_frames):
        rgb = base_rgb.copy()
        depth_m = np.full((h, w), 12.0, dtype=np.float32)
        support = np.full((h, w), SUPPORT_MEASURED, dtype=np.uint8)
        moving = np.zeros((h, w), dtype=np.uint8)

        # Carve a static hole rectangle in the center
        support[32:56, 44:76] = SUPPORT_NO_DEPTH
        depth_m[32:56, 44:76] = np.nan
        if with_flickering_holes:
            # Alternating bright/dark noise inside the hole across frames
            hole_val = 240 if (idx % 2 == 0) else 15
            rgb[32:56, 44:76] = hole_val
        else:
            rgb[32:56, 44:76] = 0

        if with_moving_hole:
            support[60:74, 80:100] = SUPPORT_NO_DEPTH
            depth_m[60:74, 80:100] = np.nan
            moving[60:74, 80:100] = MOVING_VALUE
            rgb[60:74, 80:100] = 250 if (idx % 2 == 0) else 10

        support_conf = np.where(support == SUPPORT_MEASURED, 1.0, 0.0).astype(np.float32)

        cond_rel = f"frames/f{idx:06d}_cond_{camera}.npz"
        np.savez_compressed(
            root / cond_rel,
            rgb=rgb,
            depth_m=depth_m,
            support=support,
            moving=moving,
            support_confidence=support_conf,
        )
        written.append(cond_rel)
        pose_rows.append(
            {
                "bundle_idx": idx,
                "frame_index": idx,
                "ego_pose": {"x": float(idx) * 2.0, "y": 0.0, "z": 0.0, "yaw": 0.0},
                "conditioning": {
                    camera: {
                        "file": cond_rel,
                        "validity": {"valid": True, "flags": []},
                    }
                },
            }
        )

    poses_rel = "poses.json"
    (root / poses_rel).write_text(json.dumps({"frames": pose_rows}, sort_keys=True), encoding="utf-8")
    written.append(poses_rel)

    manifest = {
        "format": BUNDLE_FORMAT,
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "clip_id": "synth_clip",
        "frame_count": num_frames,
        "cameras": [camera],
        "diffusion_enabled": False,
        "target_tier": "medium",
        "bev_memory_horizon_s": 15.0,
        "has_world_memory": False,
        "support_ref_schema": {
            "measured": SUPPORT_MEASURED,
            "filled_max": 254,
            "no_depth": SUPPORT_NO_DEPTH,
            "moving": MOVING_VALUE,
        },
        "files": {rel: _sha256_file(root / rel) for rel in sorted(written)},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return root


def _make_frame(idx: int = 0) -> RerenderInputFrame:
    h, w = 64, 80
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    rgb[:, :40, 0] = 180
    rgb[20:40, 30:50] = 0
    support = np.full((h, w), SUPPORT_MEASURED, dtype=np.uint8)
    support[20:40, 30:50] = SUPPORT_NO_DEPTH
    moving = np.zeros((h, w), dtype=np.uint8)
    return RerenderInputFrame(frame_index=idx, rgb=rgb, support=support, moving=moving)


def test_default_off_and_noop() -> None:
    cfg = RerenderConfig()
    assert cfg.enabled is False
    assert cfg.tier in SUPPORTED_TIERS
    assert cfg.write_video is False

    fr = _make_frame(0)
    out_none = rerender_frame_if_enabled(fr, prev_rendered=None, config=None)
    assert out_none is fr.rgb
    out_off = rerender_frame_if_enabled(fr, prev_rendered=None, config=cfg)
    assert out_off is fr.rgb

    with tempfile.TemporaryDirectory() as td:
        bdir = _write_synthetic_bundle(Path(td) / "bundle", num_frames=2)
        out_dir = Path(td) / "out_off"
        rep = run_offline_rerender(bdir, out_dir, RerenderConfig(enabled=False))
        assert rep.enabled is False
        assert rep.skipped is True
        assert rep.frame_count == 0
        assert not out_dir.exists()

        # CLI without --enable must stay default OFF and write nothing
        rc = cli_main(["--source", str(bdir), "--out", str(out_dir)])
        assert rc == 0
        assert not out_dir.exists()

    print("default-OFF toggle: zero-copy passthrough & no-op CLI OK")


def test_seen_pixel_lock_and_pluggable_tiers() -> None:
    fr = _make_frame(0)
    seen = fr.support == SUPPORT_MEASURED
    hole = ~seen

    # Built-in medium & large tiers must lock seen pixels to exact 0 drift and fill holes
    for tier in SUPPORTED_TIERS:
        cfg = RerenderConfig(enabled=True, tier=tier)
        out = rerender_frame_if_enabled(fr, prev_rendered=None, config=cfg)
        assert out is not fr.rgb
        assert out.shape == fr.rgb.shape and out.dtype == np.uint8
        assert np.array_equal(out[seen], fr.rgb[seen])
        assert int(np.count_nonzero(out[hole])) > 0

    # Both use effective radius=7 (medium=7 vs large=5+2=7), isolating the large-tier bilateral pass
    out_med = rerender_frame_if_enabled(fr, None, RerenderConfig(enabled=True, tier="medium", inpaint_radius=7))
    out_lrg = rerender_frame_if_enabled(fr, None, RerenderConfig(enabled=True, tier="large", inpaint_radius=5))
    assert np.array_equal(out_med[seen], out_lrg[seen])
    assert not np.array_equal(out_med[hole], out_lrg[hole])

    # Adversarial custom callable that tries to overwrite every pixel with 255
    # Seen pixels MUST still be strictly locked to fr.rgb (drift == 0.0)!
    def adversarial_tier(frame: RerenderInputFrame, prev: np.ndarray | None, cfg: RerenderConfig) -> np.ndarray:
        return np.full_like(frame.rgb, 255)

    out_adv = rerender_frame_if_enabled(
        fr,
        prev_rendered=None,
        config=RerenderConfig(enabled=True, tier="large"),
        tier_fn=adversarial_tier,
    )
    assert np.array_equal(out_adv[seen], fr.rgb[seen])
    assert np.all(out_adv[hole] == 255)

    # Bad callable output shape/dtype must raise RvRerenderError
    def bad_shape_tier(frame: RerenderInputFrame, prev: np.ndarray | None, cfg: RerenderConfig) -> np.ndarray:
        return np.zeros((10, 10, 3), dtype=np.uint8)

    try:
        rerender_frame_if_enabled(fr, None, RerenderConfig(enabled=True), tier_fn=bad_shape_tier)
        raise AssertionError("expected RvRerenderError for mismatched callable output shape")
    except RvRerenderError:
        pass

    def bad_dtype_tier(frame: RerenderInputFrame, prev: np.ndarray | None, cfg: RerenderConfig) -> np.ndarray:
        return np.zeros_like(frame.rgb, dtype=np.float32)

    try:
        rerender_frame_if_enabled(fr, None, RerenderConfig(enabled=True), tier_fn=bad_dtype_tier)
        raise AssertionError("expected RvRerenderError for non-uint8 callable output")
    except RvRerenderError:
        pass

    print("seen-pixel lock & pluggable tiers: 0.0 drift enforced even vs adversarial callable OK")


def test_temporal_coherence_and_moving_guard() -> None:
    with tempfile.TemporaryDirectory() as td:
        bdir = _write_synthetic_bundle(
            Path(td) / "bundle",
            num_frames=4,
            with_flickering_holes=True,
            with_moving_hole=True,
        )
        out_dir = Path(td) / "out_rerender"
        cfg = RerenderConfig(
            enabled=True,
            tier="medium",
            temporal_alpha=0.5,
            write_png=True,
            write_video=True,
            video_fps=5.0,
        )
        rep = run_offline_rerender(bdir, out_dir, cfg)
        assert rep.enabled is True
        assert rep.skipped is False
        assert rep.source_kind == "bundle"
        assert rep.frame_count == 4
        assert rep.seen_pixel_max_drift == 0.0
        assert rep.seen_pixel_mean_drift == 0.0
        assert rep.hole_fill_pct == 100.0
        # Raw holes alternate 240 <-> 15 (flicker > 200); refined holes must be vastly smoother
        assert rep.temporal_flicker_before > 100.0
        assert rep.temporal_flicker_after < rep.temporal_flicker_before * 0.25
        assert len(rep.output_pngs) == 4
        for rel in rep.output_pngs:
            p = out_dir / rel
            assert p.is_file()
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            assert img is not None and img.shape == (96, 128, 3)

        # Quality report JSON exists and matches
        qpath = out_dir / "quality_report.json"
        assert qpath.is_file()
        qdata = json.loads(qpath.read_text(encoding="utf-8"))
        assert qdata["seen_pixel_max_drift"] == 0.0
        assert qdata["seen_pixel_mean_drift"] == 0.0
        assert qdata["frame_count"] == 4
        assert len(qdata["per_frame"]) == 4

        # Video output exists and is non-empty
        assert rep.output_video is not None
        assert (out_dir / rep.output_video).is_file()
        assert (out_dir / rep.output_video).stat().st_size > 0

        # Determinism: second run produces byte-identical PNGs & identical quality metrics
        out_dir2 = Path(td) / "out_rerender_2"
        rep2 = run_offline_rerender(bdir, out_dir2, RerenderConfig(enabled=True, tier="medium", temporal_alpha=0.5))
        assert rep2.temporal_flicker_after == rep.temporal_flicker_after
        assert rep2.seen_pixel_max_drift == 0.0
        for rel in rep.output_pngs:
            assert (out_dir / rel).read_bytes() == (out_dir2 / rel).read_bytes()

        # Verify moving-hole pixels are NOT temporally blended from prev_rendered
        fr = _make_frame(1)
        fr.moving[20:40, 30:50] = MOVING_VALUE
        prev_bright = np.full_like(fr.rgb, 250)
        out_mov = hole_only_temporal_refiner(fr, prev_bright, RerenderConfig(enabled=True, temporal_alpha=0.8))
        out_no_prev = hole_only_temporal_refiner(fr, None, RerenderConfig(enabled=True, temporal_alpha=0.8))
        assert np.array_equal(out_mov[20:40, 30:50], out_no_prev[20:40, 30:50])

        # Verify static-hole pixels DO blend from prev_rendered when temporal_alpha > 0
        fr_static = _make_frame(1)
        out_stat_prev = hole_only_temporal_refiner(
            fr_static, prev_bright, RerenderConfig(enabled=True, temporal_alpha=0.8)
        )
        out_stat_none = hole_only_temporal_refiner(
            fr_static, None, RerenderConfig(enabled=True, temporal_alpha=0.8)
        )
        assert float(out_stat_prev[20:40, 30:50].mean()) > float(out_stat_none[20:40, 30:50].mean()) + 20.0

    print("temporal coherence, moving guard, PNG/video/JSON output & determinism OK")


def test_bundle_validation_and_security() -> None:
    with tempfile.TemporaryDirectory() as td:
        bdir = _write_synthetic_bundle(Path(td) / "bundle", num_frames=2)

        # Valid load + max_frames cap
        seq = load_bundle_frames(bdir, camera="main", max_frames=1)
        assert len(seq.frames) == 1
        assert seq.clip_id == "synth_clip"

        # Tampered checksum must fail
        cond_file = bdir / "frames/f000000_cond_main.npz"
        orig_bytes = cond_file.read_bytes()
        cond_file.write_bytes(orig_bytes + b"tamper")
        try:
            load_bundle_frames(bdir, verify_checksums=True)
            raise AssertionError("expected RvRerenderError on checksum mismatch")
        except RvRerenderError:
            pass
        cond_file.write_bytes(orig_bytes)

        # Path traversal in manifest must fail
        mpath = bdir / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["files"]["../escape.txt"] = "0" * 64
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        try:
            load_bundle_frames(bdir, verify_checksums=True)
            raise AssertionError("expected RvRerenderError on path traversal")
        except RvRerenderError:
            pass
        mdata["files"].pop("../escape.txt")

        # In-root dot-dot traversal ("frames/../poses.json") must also be rejected
        mdata["files"]["frames/../poses.json"] = mdata["files"]["poses.json"]
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        try:
            load_bundle_frames(bdir, verify_checksums=True)
            raise AssertionError("expected RvRerenderError on in-root dot-dot traversal")
        except RvRerenderError:
            pass
        mdata["files"].pop("frames/../poses.json")

        # Bad schema version must fail
        mdata["schema_version"] = 999
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        try:
            load_bundle_frames(bdir)
            raise AssertionError("expected RvRerenderError on unsupported schema_version")
        except RvRerenderError:
            pass

        # Bad format must fail
        mdata["schema_version"] = BUNDLE_SCHEMA_VERSION
        mdata["format"] = "wrong.format"
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        try:
            load_bundle_frames(bdir)
            raise AssertionError("expected RvRerenderError on wrong format")
        except RvRerenderError:
            pass

    # Config validation guards
    for bad_cfg in [
        RerenderConfig(enabled=True, tier="ultra"),
        RerenderConfig(enabled=True, temporal_alpha=-0.1),
        RerenderConfig(enabled=True, temporal_alpha=1.1),
        RerenderConfig(enabled=True, inpaint_radius=0),
        RerenderConfig(enabled=True, video_fps=0.0),
    ]:
        try:
            bad_cfg.validate()
            raise AssertionError(f"expected RvRerenderError for {bad_cfg}")
        except RvRerenderError:
            pass

    print("bundle checksum/traversal/schema & config validation guards OK")


def test_safety_isolation_and_cli() -> None:
    mod_path = REPO_ROOT / "python/viz/rv_offline_rerender.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)

    forbidden_prefixes = (
        "torch",
        "python.control",
        "python.runtime",
        "python.run_vision",
        "python.viz.rv_clip_bundle",
        "python.viz.rv_model_tiers",
        "python.viz.rl_view",
    )
    bad = [m for m in imports if any(m == p or m.startswith(p + ".") for p in forbidden_prefixes)]
    assert not bad, f"forbidden imports found: {bad}"

    with tempfile.TemporaryDirectory() as td:
        bdir = _write_synthetic_bundle(Path(td) / "bundle", num_frames=2)
        out_dir = Path(td) / "cli_out"
        rc = cli_main(
            [
                "--source",
                str(bdir),
                "--out",
                str(out_dir),
                "--enable",
                "--tier",
                "large",
                "--temporal-alpha",
                "0.4",
            ]
        )
        assert rc == 0
        qdata = json.loads((out_dir / "quality_report.json").read_text(encoding="utf-8"))
        assert qdata["tier"] == "large"
        assert qdata["seen_pixel_max_drift"] == 0.0
        assert qdata["frame_count"] == 2

    print("safety isolation & CLI --enable --tier large OK")


def test_real_beamng_clip015() -> None:
    if not REAL_CLIP015.is_dir():
        print("real BeamNG clip015 not present on runner; skipped")
        return

    seq = load_beamng_clip_frames(REAL_CLIP015, camera="main", max_frames=3)
    assert seq.source_kind == "beamng_clip"
    assert len(seq.frames) == 3

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "clip015_rerender"
        rep = run_offline_rerender(
            REAL_CLIP015,
            out_dir,
            RerenderConfig(enabled=True, tier="medium", max_frames=3, write_png=True),
        )
        assert rep.frame_count == 3
        assert rep.seen_pixel_max_drift == 0.0
        assert rep.seen_pixel_mean_drift == 0.0
        assert len(rep.output_pngs) == 3
        assert (out_dir / "quality_report.json").is_file()

        # Also test auto-detect via load_clip_sequence
        seq_auto = load_clip_sequence(REAL_CLIP015, camera="main", max_frames=2)
        assert len(seq_auto.frames) == 2

    print(
        f"real BeamNG clip015: {rep.frame_count} frames rendered, "
        f"seen_drift={rep.seen_pixel_max_drift:.1f}, hole_fill={rep.hole_fill_pct:.1f}% OK"
    )


def main() -> int:
    test_default_off_and_noop()
    test_seen_pixel_lock_and_pluggable_tiers()
    test_temporal_coherence_and_moving_guard()
    test_bundle_validation_and_security()
    test_safety_isolation_and_cli()
    test_real_beamng_clip015()
    print("test_rv_offline_rerender: all OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
