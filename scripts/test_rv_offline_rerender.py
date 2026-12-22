"""Tests for opt-in Offline Reality View Clip-Bundle Re-Renderer & Temporal Coherence CLI."""
from __future__ import annotations

import ast
import hashlib
import json
import os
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




# ---------------------------------------------------------------------------------------------
# R2: Skeptic 2 R1 rework coverage (Majors 1-4, Minors 5-7, surviving mutants M02-M10, M12, M16)
# ---------------------------------------------------------------------------------------------

REAL_CLIP015_GT_DEPTH = Path("/workspace/rv-preview/v2src/gt_eval_only/main_depth/000")
BEAMNG_FAR_DEPTH_U16 = 30005  # clip015 GT depth far/sky sentinel (main cam far_m = 300 m)


def _expect_rerender_error(fn, what: str) -> None:
    try:
        fn()
    except RvRerenderError:
        return
    except Exception as exc:  # raw exceptions leaking out are a failure too
        raise AssertionError(f"{what}: leaked raw {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{what}: expected RvRerenderError")


def _rewrite_manifest(bdir: Path, mutate) -> None:
    mpath = bdir / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    mutate(m)
    mpath.write_text(json.dumps(m), encoding="utf-8")


def _write_beamng_clip(root: Path, rgbs: list, depths: list | None, cam_files: list | None = None, depth_files: list | None = None) -> Path:
    (root / "raw/main/000").mkdir(parents=True, exist_ok=True)
    lines = []
    for i, rgb in enumerate(rgbs):
        cf = cam_files[i] if cam_files else f"raw/main/000/{i:06d}.png"
        if not cf.startswith(("..", "/")) and "\\\\" not in cf and ":" not in cf:
            (root / cf).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(root / cf), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cams = {"main": {"file": cf}}
        if depths is not None:
            df = depth_files[i] if depth_files else f"raw/main_depth/000/{i:06d}.png"
            if not df.startswith("..") and "\\\\" not in df and ":" not in df:
                (root / df).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / df), depths[i])
            cams["main_depth"] = {"file": df}
        lines.append(json.dumps({"i": i, "cams": cams}))
    (root / "state.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _real_clip015_rgb(idx: int) -> np.ndarray:
    bgr = cv2.imread(str(REAL_CLIP015 / f"raw/main/000/{idx:06d}.png"), cv2.IMREAD_COLOR)
    assert bgr is not None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_r2_manifest_completeness_and_schema() -> None:
    with tempfile.TemporaryDirectory() as td:
        # Major 1: poses.json omitted from files (cond files still listed)
        b = _write_synthetic_bundle(Path(td) / "b1", num_frames=2)
        _rewrite_manifest(b, lambda m: m["files"].pop("poses.json"))
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=True), "unlisted poses.json")
        # tampered unlisted poses.json must not load either
        (b / "poses.json").write_text('{"frames": []}', encoding="utf-8")
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=True), "tampered unlisted poses.json")

        # Major 1: one cond_rel omitted from files
        b = _write_synthetic_bundle(Path(td) / "b2", num_frames=2)
        _rewrite_manifest(b, lambda m: m["files"].pop("frames/f000001_cond_main.npz"))
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=True), "unlisted cond_rel")

        # cond_rel omitted beyond the max_frames prefix is still referenced -> reject
        b = _write_synthetic_bundle(Path(td) / "b3", num_frames=3)
        _rewrite_manifest(b, lambda m: m["files"].pop("frames/f000002_cond_main.npz"))
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=True, max_frames=1), "unlisted later cond_rel")

        # intact bundle still loads with verification
        b = _write_synthetic_bundle(Path(td) / "b4", num_frames=2)
        assert len(load_bundle_frames(b, verify_checksums=True).frames) == 2

        # support_ref_schema (present) must match #385 constants
        for bad in [
            {"measured": 1, "filled_max": 254, "no_depth": 255, "moving": 255},
            {"measured": 0, "filled_max": 254, "no_depth": 254, "moving": 255},
            {"measured": 0, "filled_max": 254, "no_depth": 255},
            {"measured": False, "filled_max": 254, "no_depth": 255, "moving": 255},
            "nope",
        ]:
            b = _write_synthetic_bundle(Path(td) / "b5", num_frames=1)
            _rewrite_manifest(b, lambda m, bad=bad: m.__setitem__("support_ref_schema", bad))
            _expect_rerender_error(lambda b=b: load_bundle_frames(b), f"bad support_ref_schema {bad!r}")
    print("R2 manifest completeness (poses.json + every cond_rel listed) & support_ref_schema OK")


def test_r2_honest_hole_fill_pct() -> None:
    with tempfile.TemporaryDirectory() as td:
        b = _write_synthetic_bundle(Path(td) / "b", num_frames=3, with_flickering_holes=False)  # black holes

        def noop_zero_refiner(fr, prev, cfg):
            return fr.rgb.copy()

        rep = run_offline_rerender(b, Path(td) / "noop", RerenderConfig(enabled=True), tier_fn=noop_zero_refiner)
        assert all(m.hole_pixels > 0 for m in rep.per_frame)
        assert rep.hole_fill_pct == 0.0, rep.hole_fill_pct
        assert all(m.hole_fill_pct == 0.0 for m in rep.per_frame)

        # half-filled: custom refiner fills only the left half of the hole -> ~50%
        def half_refiner(fr, prev, cfg):
            out = fr.rgb.copy()
            out[32:56, 44:60] = 90
            return out

        rep_half = run_offline_rerender(b, Path(td) / "half", RerenderConfig(enabled=True), tier_fn=half_refiner)
        assert abs(rep_half.hole_fill_pct - 50.0) < 1e-6, rep_half.hole_fill_pct

        for tier in SUPPORTED_TIERS:
            rep_b = run_offline_rerender(b, Path(td) / f"builtin_{tier}", RerenderConfig(enabled=True, tier=tier))
            assert rep_b.hole_fill_pct == 100.0, (tier, rep_b.hole_fill_pct)
    print("R2 honest hole_fill_pct: no-op black holes 0.0%, half 50.0%, built-in 100.0% OK")


def test_r2_beamng_loader_guards() -> None:
    h, w = 48, 64
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        rgb = np.full((h, w, 3), 120, dtype=np.uint8)
        rgb[:, :10] = 200
        depth = np.full((h, w), 1500, dtype=np.uint16)
        depth[10:20, 30:40] = 0  # 100 zero-depth holes
        clip = _write_beamng_clip(tdp / "clip", [rgb, rgb], [depth, depth])
        seq = load_beamng_clip_frames(clip)
        assert len(seq.frames) == 2
        for fr in seq.frames:
            assert fr.depth_m is not None and fr.depth_m.shape == (h, w)
            assert int(np.count_nonzero(fr.support == SUPPORT_NO_DEPTH)) == 100
            assert int(np.count_nonzero(fr.support == SUPPORT_MEASURED)) == h * w - 100
            assert abs(float(fr.depth_m[0, 0]) - 15.0) < 1e-5
        rep = run_offline_rerender(clip, tdp / "out", RerenderConfig(enabled=True))
        assert all(m.hole_pixels == 100 for m in rep.per_frame)
        assert rep.seen_pixel_max_drift == 0.0
        assert rep.hole_fill_pct == 100.0

        # traversal via state.jsonl camera / depth file entries
        cv2.imwrite(str(tdp / "outside.png"), np.full((h, w, 3), 9, dtype=np.uint8))
        cv2.imwrite(str(tdp / "outside_d.png"), depth)
        for bad in ["../outside.png", "raw/../../outside.png", "..\\\\outside.png", "raw\\\\main\\\\000\\\\000000.png", "C:/outside.png", "/etc/hostname"]:
            c = _write_beamng_clip(tdp / "clip_bad_cam", [rgb], None, cam_files=[bad])
            _expect_rerender_error(lambda c=c: load_beamng_clip_frames(c), f"beamng cam traversal {bad!r}")
        for bad in ["../outside_d.png", "..\\\\outside_d.png", "D:outside_d.png"]:
            c = _write_beamng_clip(tdp / "clip_bad_depth", [rgb], [depth], depth_files=[bad])
            _expect_rerender_error(lambda c=c: load_beamng_clip_frames(c), f"beamng depth traversal {bad!r}")
        # symlink escape
        c = _write_beamng_clip(tdp / "clip_link", [rgb], None)
        link = c / "raw/main/000/000000.png"
        link.unlink()
        os.symlink(tdp / "outside.png", link)
        _expect_rerender_error(lambda: load_beamng_clip_frames(c), "beamng symlink escape")

        # 3-channel depth PNG -> RvRerenderError
        c = _write_beamng_clip(tdp / "clip_3ch", [rgb], [np.dstack([depth] * 3)])
        _expect_rerender_error(lambda: load_beamng_clip_frames(c), "3-channel depth PNG")

        # Minor 5: max_frames < 1 rejected in both loaders
        b = _write_synthetic_bundle(tdp / "bundle", num_frames=3)
        for mf in (0, -1):
            _expect_rerender_error(lambda mf=mf: load_bundle_frames(b, max_frames=mf), f"bundle max_frames={mf}")
            _expect_rerender_error(lambda mf=mf: load_beamng_clip_frames(clip, max_frames=mf), f"beamng max_frames={mf}")
        assert len(load_bundle_frames(b, max_frames=2).frames) == 2
        assert len(load_beamng_clip_frames(clip, max_frames=1).frames) == 1
    print("R2 BeamNG loader: depth holes, traversal/backslash/drive/symlink guards, 3ch depth, max_frames OK")


def test_r2_bundle_corrupt_inputs_wrapped() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        b = _write_synthetic_bundle(tdp / "b1", num_frames=1)
        (b / "poses.json").write_text("{not json", encoding="utf-8")
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=False), "corrupt poses.json")

        b = _write_synthetic_bundle(tdp / "b2", num_frames=1)
        (b / "poses.json").write_text("[1, 2]", encoding="utf-8")
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=False), "non-object poses.json")

        b = _write_synthetic_bundle(tdp / "b3", num_frames=1)
        np.savez_compressed(b / "frames/f000000_cond_main.npz", only_junk=np.zeros((4, 4)))
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=False), "missing npz keys")

        b = _write_synthetic_bundle(tdp / "b4", num_frames=1)
        (b / "frames/f000000_cond_main.npz").unlink()
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=False), "missing cond file")

        b = _write_synthetic_bundle(tdp / "b5", num_frames=1)
        (b / "frames/f000000_cond_main.npz").write_bytes(b"not an npz")
        _expect_rerender_error(lambda: load_bundle_frames(b, verify_checksums=False), "corrupt cond npz")
    print("R2 corrupt poses.json / missing keys / missing or corrupt cond file wrapped in RvRerenderError OK")


def test_r2_video_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        b = _write_synthetic_bundle(tdp / "b", num_frames=2)
        # heterogeneous sizes
        np.savez_compressed(
            b / "frames/f000001_cond_main.npz",
            rgb=np.full((32, 40, 3), 100, dtype=np.uint8),
            support=np.full((32, 40), SUPPORT_MEASURED, dtype=np.uint8),
            moving=np.zeros((32, 40), dtype=np.uint8),
        )
        _rewrite_manifest(b, lambda m: m["files"].__setitem__("frames/f000001_cond_main.npz", _sha256_file(b / "frames/f000001_cond_main.npz")))
        _expect_rerender_error(
            lambda: run_offline_rerender(b, tdp / "o1", RerenderConfig(enabled=True, write_video=True)),
            "heterogeneous video frames",
        )

        # writer cannot open (output video path is a directory)
        b2 = _write_synthetic_bundle(tdp / "b2", num_frames=2)
        o2 = tdp / "o2"
        (o2 / "rerender.mp4").mkdir(parents=True)
        _expect_rerender_error(
            lambda: run_offline_rerender(b2, o2, RerenderConfig(enabled=True, write_video=True)),
            "video writer not opened",
        )

        # uniform frames still produce a 2-frame video
        o3 = tdp / "o3"
        rep = run_offline_rerender(b2, o3, RerenderConfig(enabled=True, write_video=True))
        cap = cv2.VideoCapture(str(o3 / "rerender.mp4"))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert rep.output_video == "rerender.mp4" and n == 2, n
    print("R2 video guards: heterogeneous (H, W) rejected, unopened writer rejected, uniform video OK")


def test_r2_surviving_mutant_guards() -> None:
    h, w = 64, 80
    # M02: config max_frames guard
    for mf in (0, -3):
        _expect_rerender_error(lambda mf=mf: RerenderConfig(enabled=True, max_frames=mf).validate(), f"cfg max_frames={mf}")
    # M03: empty camera
    for cam in ("", "   "):
        _expect_rerender_error(lambda cam=cam: RerenderConfig(enabled=True, camera=cam).validate(), f"cfg camera={cam!r}")
    # M04: NaN alpha
    _expect_rerender_error(lambda: RerenderConfig(enabled=True, temporal_alpha=float("nan")).validate(), "nan alpha")
    # M05: Inf/NaN fps
    for fps in (float("inf"), float("nan")):
        _expect_rerender_error(lambda fps=fps: RerenderConfig(enabled=True, video_fps=fps).validate(), f"fps={fps}")

    # M06/M07/M08: frame dtype/shape guards
    base = _make_frame(0)
    _expect_rerender_error(
        lambda: RerenderInputFrame(0, base.rgb.astype(np.float32), base.support, base.moving).validate(), "rgb float32"
    )
    _expect_rerender_error(
        lambda: RerenderInputFrame(0, base.rgb, base.support[: h - 1], base.moving).validate(), "support shape"
    )
    _expect_rerender_error(
        lambda: RerenderInputFrame(0, base.rgb, base.support.astype(np.int32), base.moving).validate(), "support dtype"
    )
    _expect_rerender_error(
        lambda: RerenderInputFrame(0, base.rgb, base.support, base.moving[:, : w - 1]).validate(), "moving shape"
    )
    _expect_rerender_error(
        lambda: RerenderInputFrame(0, base.rgb, base.support, base.moving.astype(bool)).validate(), "moving dtype"
    )

    with tempfile.TemporaryDirectory() as td:
        # M09: backslash in manifest path
        b = _write_synthetic_bundle(Path(td) / "b", num_frames=2)
        _rewrite_manifest(b, lambda m: m["files"].__setitem__("frames\\\\f000000_cond_main.npz", "0" * 64))
        _expect_rerender_error(lambda: load_bundle_frames(b), "backslash manifest path")
        b = _write_synthetic_bundle(Path(td) / "b_drive", num_frames=1)
        _rewrite_manifest(b, lambda m: m["files"].__setitem__("C:evil.txt", "0" * 64))
        _expect_rerender_error(lambda: load_bundle_frames(b), "drive-letter manifest path")

        # M10: poses.json frame_count mismatch
        b = _write_synthetic_bundle(Path(td) / "b2", num_frames=2)
        _rewrite_manifest(b, lambda m: m.__setitem__("frame_count", 3))
        _expect_rerender_error(lambda: load_bundle_frames(b), "poses frame_count mismatch")
    print("R2 config/frame/path/poses-count guards (M02-M10) OK")


def test_real_beamng_clip015() -> None:
    """Real BeamNG clip015 with REAL holes.

    clip015 on disk ships no raw/main_depth/, so the raw loader sees 0 holes. We therefore:
      (a) wrap real clip015 RGB frames + their real GT uint16 main depth (gt_eval_only) into a
          #389-format bundle whose #385 support marks the real far/sky sentinel (30005) as
          SUPPORT_NO_DEPTH holes, and
      (b) build a temporary BeamNG clip from real clip015 RGB + real uint16 GT depth PNGs with
          0-depth holes injected, exercising load_beamng_clip_frames depth loading.
    Both must have hole_pixels > 0 on every frame and seen_pixel_max_drift == 0.0.
    """
    if not REAL_CLIP015.is_dir():
        print("real BeamNG clip015 not present on runner; skipped")
        return

    seq = load_beamng_clip_frames(REAL_CLIP015, camera="main", max_frames=3)
    assert seq.source_kind == "beamng_clip"
    assert len(seq.frames) == 3
    seq_auto = load_clip_sequence(REAL_CLIP015, camera="main", max_frames=2)
    assert len(seq_auto.frames) == 2

    if not REAL_CLIP015_GT_DEPTH.is_dir():
        raise AssertionError("clip015 GT depth (/workspace/rv-preview/v2src/gt_eval_only/main_depth) missing; cannot test real holes")

    idxs = [80, 81, 82]
    rgbs = [_real_clip015_rgb(i) for i in idxs]
    depths = []
    for i in idxs:
        d = cv2.imread(str(REAL_CLIP015_GT_DEPTH / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED)
        assert d is not None and d.dtype == np.uint16 and d.shape == rgbs[0].shape[:2]
        depths.append(d)

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # (a) #389-format bundle from real clip015 frames with real GT-depth far/sky holes
        bdir = tdp / "clip015_bundle"
        (bdir / "frames").mkdir(parents=True)
        written, pose_rows, expect_holes = [], [], []
        for k, (i, rgb, d) in enumerate(zip(idxs, rgbs, depths)):
            hole = d >= BEAMNG_FAR_DEPTH_U16
            support = np.where(hole, SUPPORT_NO_DEPTH, SUPPORT_MEASURED).astype(np.uint8)
            rgb_in = rgb.copy()
            rgb_in[hole] = 0  # unseen pixels are black in the conditioning render
            rel = f"frames/f{k:06d}_cond_main.npz"
            np.savez_compressed(
                bdir / rel,
                rgb=rgb_in,
                support=support,
                moving=np.zeros(d.shape, dtype=np.uint8),
                depth_m=(d.astype(np.float32) / 100.0),
            )
            written.append(rel)
            expect_holes.append(int(hole.sum()))
            pose_rows.append({"bundle_idx": k, "frame_index": i, "conditioning": {"main": {"file": rel}}})
        assert all(hpx > 0 for hpx in expect_holes), expect_holes
        (bdir / "poses.json").write_text(json.dumps({"frames": pose_rows}), encoding="utf-8")
        written.append("poses.json")
        manifest = {
            "format": BUNDLE_FORMAT,
            "schema_version": BUNDLE_SCHEMA_VERSION,
            "clip_id": "clip015",
            "frame_count": len(idxs),
            "cameras": ["main"],
            "support_ref_schema": {"measured": SUPPORT_MEASURED, "filled_max": 254, "no_depth": SUPPORT_NO_DEPTH, "moving": MOVING_VALUE},
            "files": {rel: _sha256_file(bdir / rel) for rel in sorted(written)},
        }
        (bdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        rep_a = run_offline_rerender(bdir, tdp / "out_bundle", RerenderConfig(enabled=True, tier="medium"))
        assert rep_a.source_kind == "bundle" and rep_a.frame_count == 3
        assert [m.hole_pixels for m in rep_a.per_frame] == expect_holes
        assert all(m.hole_pixels > 0 for m in rep_a.per_frame)
        assert rep_a.seen_pixel_max_drift == 0.0 and rep_a.seen_pixel_mean_drift == 0.0
        assert rep_a.hole_fill_pct == 100.0, rep_a.hole_fill_pct
        rep_a_noop = run_offline_rerender(
            bdir, tdp / "out_bundle_noop", RerenderConfig(enabled=True), tier_fn=lambda fr, prev, cfg: fr.rgb.copy()
        )
        assert rep_a_noop.hole_fill_pct == 0.0, rep_a_noop.hole_fill_pct

        # (b) temporary BeamNG clip: real clip015 RGB + real uint16 GT depth with injected 0-depth holes
        punched = []
        for d in depths:
            dd = d.copy()
            dd[200:260, 280:360] = 0
            punched.append(dd)
        clip = _write_beamng_clip(tdp / "clip015_beamng_depth", rgbs, punched)
        seq_b = load_beamng_clip_frames(clip, camera="main")
        assert seq_b.source_kind == "beamng_clip" and len(seq_b.frames) == 3
        for fr, dd in zip(seq_b.frames, punched):
            assert fr.depth_m is not None, "depth PNG was not loaded"
            exp = int(np.count_nonzero(dd == 0))
            assert exp >= 60 * 80
            assert int(np.count_nonzero(fr.support != SUPPORT_MEASURED)) == exp
        rep_b = run_offline_rerender(clip, tdp / "out_beamng", RerenderConfig(enabled=True, tier="large"))
        assert rep_b.frame_count == 3
        assert all(m.hole_pixels > 0 for m in rep_b.per_frame)
        assert rep_b.seen_pixel_max_drift == 0.0 and rep_b.seen_pixel_mean_drift == 0.0
        assert rep_b.hole_fill_pct == 100.0, rep_b.hole_fill_pct
        rep_b_noop = run_offline_rerender(
            clip, tdp / "out_beamng_noop", RerenderConfig(enabled=True), tier_fn=lambda fr, prev, cfg: fr.rgb.copy()
        )
        # real clip015 RGB inside the punched rectangle is not black, so a no-op keeps it "filled";
        # check honesty on the bundle (black holes) above instead.
        assert rep_b_noop.seen_pixel_max_drift == 0.0

    print(
        f"real BeamNG clip015 w/ real holes: bundle holes/frame={[m.hole_pixels for m in rep_a.per_frame]} "
        f"fill={rep_a.hole_fill_pct:.1f}% noop_fill={rep_a_noop.hole_fill_pct:.1f}%; "
        f"beamng-depth holes/frame={[m.hole_pixels for m in rep_b.per_frame]} fill={rep_b.hole_fill_pct:.1f}%; "
        f"seen_drift={max(rep_a.seen_pixel_max_drift, rep_b.seen_pixel_max_drift):.1f} OK"
    )



def test_r3_manifest_type_guards() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for k, payload in enumerate(["[1, 2]", '"str"', "5", "null", "true"]):
            b = _write_synthetic_bundle(tdp / f"list_{k}", num_frames=1)
            (b / "manifest.json").write_text(payload, encoding="utf-8")
            _expect_rerender_error(lambda b=b: load_bundle_frames(b), f"non-object manifest {payload}")
            _expect_rerender_error(
                lambda b=b: run_offline_rerender(b, tdp / f"o_{k}", RerenderConfig(enabled=True)),
                f"non-object manifest via run {payload}",
            )
        for k, fc in enumerate(["abc", None, True, False, 1.0, [1], {"n": 1}]):
            b = _write_synthetic_bundle(tdp / f"fc_{k}", num_frames=1)
            _rewrite_manifest(b, lambda m, fc=fc: m.__setitem__("frame_count", fc))
            _expect_rerender_error(lambda b=b: load_bundle_frames(b), f"frame_count={fc!r}")
            _expect_rerender_error(lambda b=b: load_bundle_frames(b, verify_checksums=False), f"frame_count={fc!r} (no verify)")
        # valid integer frame_count still loads; mismatched integer still rejected
        b = _write_synthetic_bundle(tdp / "ok", num_frames=2)
        assert len(load_bundle_frames(b).frames) == 2
        _rewrite_manifest(b, lambda m: m.__setitem__("frame_count", 3))
        _expect_rerender_error(lambda: load_bundle_frames(b), "frame_count mismatch")
    print("R3 manifest object guard & integer frame_count guard OK")

def main() -> int:
    test_default_off_and_noop()
    test_seen_pixel_lock_and_pluggable_tiers()
    test_temporal_coherence_and_moving_guard()
    test_bundle_validation_and_security()
    test_safety_isolation_and_cli()
    test_r2_manifest_completeness_and_schema()
    test_r2_honest_hole_fill_pct()
    test_r2_beamng_loader_guards()
    test_r2_bundle_corrupt_inputs_wrapped()
    test_r2_video_guards()
    test_r2_surviving_mutant_guards()
    test_r3_manifest_type_guards()
    test_real_beamng_clip015()
    print("test_rv_offline_rerender: all OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
