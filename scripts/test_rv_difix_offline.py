#!/usr/bin/env python3
"""Fail-first offline test suite for Difix3D+ offline rerender backend (P3 PR #2).

Covers:
1. Model registry / config for nvidia/difix & nvidia/difix_ref (including ref requirement & unknown model rejection).
2. Strict pure-FP32 enforcement + <= 11.0 GB VRAM budget guard (boundary tests, non-finite/negative/bigint inputs, live-mode refusal).
3. Hard zero-residual sky lock (bit-for-bit equality even under adversarial sky-mutating backend, plus tunnel_alpha lock and non-sky refinement).
4. Toggle-off raw geometry preservation (exact identity, bit-for-bit equal, zero backend construction/loading).
5. Clip-bundle v1 and v2 compatibility (gbuffer.npz sky/tunnel/normal/bev_mem_proj, checksum completeness, path traversal, allow_nan=False JSON).
6. Offline stub backend end-to-end run, CLI integration, and lazy import isolation (no torch/diffusers/safety imports at import time).

Runnable standalone (UTF-8, cp1252, /tmp no-PYTHONPATH, pytest=None stdlib fallback) and under pytest -q -W error.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.data.rv_support_mask import (
    MOVING_VALUE,
    SUPPORT_FILLED_MAX,
    SUPPORT_MEASURED,
    SUPPORT_NO_DEPTH,
)
from python.viz.rv_offline_rerender import (
    BUNDLE_FORMAT,
    BUNDLE_SCHEMA_VERSION,
    BUNDLE_SCHEMA_VERSION_V2,
    DIFIX_ALLOWED_DTYPES,
    DIFIX_MODEL_IDS,
    DIFIX_MODEL_SPECS,
    OFFLINE_MAX_VRAM_GB,
    SUPPORTED_BACKENDS,
    SUPPORTED_BUNDLE_SCHEMA_VERSIONS,
    DifixConfig,
    DifixStubBackend,
    RerenderConfig,
    RerenderInputFrame,
    RvRerenderError,
    _write_json_atomic,
    apply_tunnel_fade_lock,
    build_difix_backend,
    enforce_sky_lock,
    estimate_difix_vram_gb,
    load_bundle_frames,
    main as cli_main,
    rerender_frame_if_enabled,
    resolve_sky_mask,
    run_offline_rerender,
    validate_difix_vram_budget,
)


def _expect_err(fn, what: str) -> RvRerenderError:
    try:
        fn()
    except RvRerenderError as exc:
        return exc
    except Exception as exc:
        raise AssertionError(f"{what}: expected RvRerenderError, got {type(exc).__name__}: {exc}") from exc
    raise AssertionError(f"{what}: expected RvRerenderError, did not raise")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_frame(
    h: int = 48,
    w: int = 64,
    *,
    frame_index: int = 0,
    with_sky: bool = True,
    with_depth_sky: bool = False,
    with_tunnel: bool = False,
    with_ref: bool = False,
) -> RerenderInputFrame:
    rng = np.random.default_rng(100 + frame_index)
    rgb = rng.integers(30, 210, size=(h, w, 3), dtype=np.uint8)
    support = np.full((h, w), SUPPORT_MEASURED, dtype=np.uint8)
    support[h // 2 :, w // 4 : 3 * w // 4] = SUPPORT_NO_DEPTH
    moving = np.zeros((h, w), dtype=np.uint8)
    sky_mask = None
    depth_m = None
    tunnel_alpha = None
    ref_rgb = None
    if with_sky:
        sky_mask = np.zeros((h, w), dtype=bool)
        sky_mask[: h // 3, :] = True
        rgb[sky_mask] = np.array([120, 175, 240], dtype=np.uint8)
    if with_depth_sky:
        depth_m = np.full((h, w), 25.0, dtype=np.float32)
        depth_m[: h // 3, :] = 300.05
        depth_m[h // 2 :, w // 4 : 3 * w // 4] = 0.0  # no-depth hole, NOT sky
    if with_tunnel:
        tunnel_alpha = np.ones((h, w), dtype=np.float32)
        tunnel_alpha[h // 3 : h // 2, :] = 0.0  # fully faded tunnel ceiling
    if with_ref:
        ref_rgb = np.clip(rgb.astype(np.int16) + 15, 0, 255).astype(np.uint8)
    return RerenderInputFrame(
        frame_index=frame_index,
        rgb=rgb,
        support=support,
        moving=moving,
        depth_m=depth_m,
        sky_mask=sky_mask,
        tunnel_alpha=tunnel_alpha,
        ref_rgb=ref_rgb,
    )


def _write_bundle(
    root: Path,
    *,
    schema_version: int = 1,
    num_frames: int = 3,
    h: int = 32,
    w: int = 48,
    include_gbuffer: bool = False,
    include_ref_cam: bool = False,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    fdir = root / "frames"
    fdir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    pose_rows: list[dict] = []

    for i in range(num_frames):
        fr = _make_frame(h, w, frame_index=i, with_sky=True, with_depth_sky=True, with_tunnel=True)
        rel_cond = f"frames/f{i:06d}_cond_main.npz"
        np.savez_compressed(
            root / rel_cond,
            rgb=fr.rgb,
            support=fr.support,
            moving=fr.moving,
            depth_m=fr.depth_m,
        )
        files[rel_cond] = _sha256(root / rel_cond)

        cond_map = {"main": {"file": rel_cond}}
        if include_ref_cam:
            rel_ref = f"frames/f{i:06d}_cond_chase.npz"
            chase_rgb = np.clip(fr.rgb.astype(np.int16) - 10, 0, 255).astype(np.uint8)
            np.savez_compressed(
                root / rel_ref,
                rgb=chase_rgb,
                support=fr.support,
                moving=fr.moving,
                depth_m=fr.depth_m,
            )
            files[rel_ref] = _sha256(root / rel_ref)
            cond_map["chase"] = {"file": rel_ref}

        row: dict = {
            "frame_index": i,
            "timestamp_s": float(i) * 0.1,
            "ego_pose": {"x": float(i), "y": 0.0, "z": 0.0, "yaw_rad": 0.0},
            "conditioning": cond_map,
        }

        if include_gbuffer:
            rel_gb = f"frames/f{i:06d}_gbuffer.npz"
            sky_tunnel = np.zeros((h, w, 2), dtype=np.uint8)
            sky_tunnel[: h // 3, :, 0] = 255  # sky_mask = 1
            sky_tunnel[:, :, 1] = 255  # tunnel_fade_alpha = 1.0
            sky_tunnel[h // 3 : h // 2, :, 1] = 0  # faded tunnel ceiling
            normal_cam = np.zeros((h, w, 3), dtype=np.int8)
            normal_cam[:, :, 2] = 127
            alpha_support = np.full((h, w, 2), 255, dtype=np.uint8)
            bev_mem_proj = np.zeros((h, w, 4), dtype=np.float16)
            flow_2d = np.zeros((h, w, 2), dtype=np.float16)
            np.savez_compressed(
                root / rel_gb,
                normal_cam=normal_cam,
                alpha_support=alpha_support,
                sky_tunnel_mask=sky_tunnel,
                bev_mem_proj=bev_mem_proj,
                flow_2d=flow_2d,
            )
            files[rel_gb] = _sha256(root / rel_gb)
            row["gbuffer"] = {"file": rel_gb}

        pose_rows.append(row)

    poses_path = root / "poses.json"
    poses_path.write_text(json.dumps({"frames": pose_rows}, indent=2, allow_nan=False), encoding="utf-8")
    files["poses.json"] = _sha256(poses_path)

    manifest = {
        "format": BUNDLE_FORMAT,
        "schema_version": schema_version,
        "clip_id": f"synth_v{schema_version}",
        "frame_count": num_frames,
        "support_ref_schema": {
            "measured": int(SUPPORT_MEASURED),
            "filled_max": int(SUPPORT_FILLED_MAX),
            "no_depth": int(SUPPORT_NO_DEPTH),
            "moving": int(MOVING_VALUE),
        },
        "files": files,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    return root


def test_model_registry_and_ref_requirement() -> None:
    assert "nvidia/difix" in DIFIX_MODEL_IDS
    assert "nvidia/difix_ref" in DIFIX_MODEL_IDS
    assert "difix" in SUPPORTED_BACKENDS
    assert "difix_stub" in SUPPORTED_BACKENDS
    assert DIFIX_ALLOWED_DTYPES == ("fp32",)
    assert BUNDLE_SCHEMA_VERSION == 1
    assert BUNDLE_SCHEMA_VERSION_V2 == 2
    assert SUPPORTED_BUNDLE_SCHEMA_VERSIONS == (1, 2)

    s_single = DIFIX_MODEL_SPECS["nvidia/difix"]
    s_ref = DIFIX_MODEL_SPECS["nvidia/difix_ref"]
    assert s_single.requires_ref is False
    assert s_ref.requires_ref is True
    assert s_single.nfe_steps == 1 and s_ref.nfe_steps == 1
    assert abs(s_single.active_params_m - 950.2) < 1e-6

    # Reject unknown model IDs
    _expect_err(lambda: DifixConfig(model_id="nvidia/unknown").validate(), "unknown model_id")
    _expect_err(lambda: DifixConfig(model_id="").validate(), "empty model_id")
    _expect_err(lambda: estimate_difix_vram_gb("sdxs-512", 640, 360), "unknown model in estimator")

    # difix_ref requires a valid reference RGB frame
    backend_ref = DifixStubBackend(DifixConfig(model_id="nvidia/difix_ref"))
    fr_no_ref = _make_frame(32, 48, with_ref=False)
    _expect_err(lambda: backend_ref.rerender_frame(fr_no_ref, ref_rgb=None), "difix_ref missing ref_rgb")

    bad_ref = np.zeros((16, 16, 3), dtype=np.uint8)
    _expect_err(lambda: backend_ref.rerender_frame(fr_no_ref, ref_rgb=bad_ref), "difix_ref mismatched ref shape")

    bad_ref_dtype = np.zeros((32, 48, 3), dtype=np.float32)
    _expect_err(lambda: backend_ref.rerender_frame(fr_no_ref, ref_rgb=bad_ref_dtype), "difix_ref non-uint8 ref")

    # Valid ref succeeds
    fr_with_ref = _make_frame(32, 48, with_ref=True)
    out = backend_ref.rerender_frame(fr_with_ref, ref_rgb=fr_with_ref.ref_rgb)
    assert out.shape == fr_with_ref.rgb.shape and out.dtype == np.uint8

    # Single-view difix works without ref_rgb
    backend_single = DifixStubBackend(DifixConfig(model_id="nvidia/difix"))
    out_s = backend_single.rerender_frame(fr_no_ref, ref_rgb=None)
    assert out_s.shape == fr_no_ref.rgb.shape and out_s.dtype == np.uint8
    print("model_registry_and_ref_requirement OK")


def test_fp32_and_vram_budget_guards() -> None:
    assert OFFLINE_MAX_VRAM_GB == 11.0

    # Exact brief numbers at 960x540 pure FP32
    est_single_960 = estimate_difix_vram_gb("nvidia/difix", 960, 540, dtype="fp32")
    est_ref_960 = estimate_difix_vram_gb("nvidia/difix_ref", 960, 540, dtype="fp32")
    assert abs(est_single_960 - 6.89) < 0.05, f"expected ~6.89 GB, got {est_single_960}"
    assert abs(est_ref_960 - 8.29) < 0.05, f"expected ~8.29 GB, got {est_ref_960}"
    assert validate_difix_vram_budget("nvidia/difix", 960, 540) == est_single_960
    assert validate_difix_vram_budget("nvidia/difix_ref", 960, 540) == est_ref_960

    # Reject non-FP32 dtypes (Pascal SM 6.1 FP16/BF16 hazard)
    for bad_dt in ("fp16", "bf16", "float16", "bfloat16", "fp8", "int8", "auto", "FP32", ""):
        _expect_err(lambda d=bad_dt: estimate_difix_vram_gb("nvidia/difix", 640, 360, dtype=d), f"bad dtype {bad_dt!r}")
        _expect_err(lambda d=bad_dt: DifixConfig(dtype=d).validate(), f"config bad dtype {bad_dt!r}")

    # Offline-only guard: refuse live mode explicitly
    for bad_mode in ("live", "LIVE", "realtime", "", None):
        _expect_err(
            lambda m=bad_mode: validate_difix_vram_budget("nvidia/difix", 640, 360, mode=m),  # type: ignore[arg-type]
            f"live/invalid mode {bad_mode!r}",
        )
        _expect_err(lambda m=bad_mode: DifixConfig(mode=m).validate(), f"config mode {bad_mode!r}")  # type: ignore[arg-type]

    # Boundary tests at/above 11.0 GB
    # Exact boundary: max_vram_gb == est_single_960 passes; est_single_960 - 1e-4 fails
    assert validate_difix_vram_budget("nvidia/difix", 960, 540, max_vram_gb=est_single_960) == est_single_960
    _expect_err(
        lambda: validate_difix_vram_budget("nvidia/difix", 960, 540, max_vram_gb=est_single_960 - 1e-3),
        "just over custom cap",
    )
    # High resolution exceeds 11.0 GB cap
    _expect_err(
        lambda: validate_difix_vram_budget("nvidia/difix_ref", 1600, 900, max_vram_gb=11.0),
        "1600x900 difix_ref > 11 GB",
    )
    _expect_err(
        lambda: validate_difix_vram_budget("nvidia/difix", 1920, 1080, max_vram_gb=11.0),
        "1920x1080 difix > 11 GB",
    )
    # Cannot raise cap above 11.0 GB
    _expect_err(
        lambda: validate_difix_vram_budget("nvidia/difix", 640, 360, max_vram_gb=11.1),
        "max_vram_gb > 11.0",
    )

    # Non-finite, negative, zero, bool, huge bigint inputs rejected
    for bad_v in (0.0, -1.0, float("nan"), float("inf"), float("-inf"), True, False, 10**400, "11.0"):
        _expect_err(
            lambda v=bad_v: validate_difix_vram_budget("nvidia/difix", 640, 360, max_vram_gb=v),  # type: ignore[arg-type]
            f"bad max_vram_gb {bad_v!r}",
        )
    for bad_dim in (0, -64, True, False, 64.5, float("nan"), 10**400, 20000):
        _expect_err(
            lambda d=bad_dim: estimate_difix_vram_gb("nvidia/difix", d, 360),  # type: ignore[arg-type]
            f"bad width {bad_dim!r}",
        )
        _expect_err(
            lambda d=bad_dim: estimate_difix_vram_gb("nvidia/difix", 640, d),  # type: ignore[arg-type]
            f"bad height {bad_dim!r}",
        )
    print("fp32_and_vram_budget_guards OK")


def test_hard_zero_residual_sky_lock_and_tunnel_lock() -> None:
    fr = _make_frame(48, 64, with_sky=True, with_tunnel=True)
    assert fr.sky_mask is not None
    assert fr.tunnel_alpha is not None

    # Adversarial candidate that tries to invert EVERY pixel including sky & faded tunnel
    adversarial = (255 - fr.rgb).astype(np.uint8)
    locked = enforce_sky_lock(fr.rgb, adversarial, fr.sky_mask)
    assert np.array_equal(locked[fr.sky_mask], fr.rgb[fr.sky_mask]), "sky pixels must be bit-for-bit identical"
    assert not np.array_equal(locked[~fr.sky_mask], fr.rgb[~fr.sky_mask]), "non-sky pixels should allow changes"

    # Tunnel fade lock prevents un-fading tunnel_alpha == 0 pixels
    t_locked = apply_tunnel_fade_lock(fr.rgb, adversarial, fr.tunnel_alpha, fr.sky_mask)
    assert np.array_equal(t_locked[fr.sky_mask], fr.rgb[fr.sky_mask])
    faded_region = (~fr.sky_mask) & (fr.tunnel_alpha == 0.0)
    assert np.any(faded_region)
    assert np.array_equal(t_locked[faded_region], fr.rgb[faded_region]), "faded tunnel pixels must stay locked"

    # Depth-sentinel sky resolution (when explicit sky_mask is None): 300.05m is sky, 0.0m hole is NOT sky
    fr_depth = _make_frame(48, 64, with_sky=False, with_depth_sky=True)
    dmask = resolve_sky_mask(fr_depth)
    assert bool(np.all(dmask[: 48 // 3, :]))
    assert not bool(np.any(dmask[48 // 2 :, 64 // 4 : 3 * 64 // 4]))

    # End-to-end through rerender_frame_if_enabled with adversarial tier_fn + lock_seen_pixels=False
    cfg = RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False)
    out = rerender_frame_if_enabled(fr, prev_rendered=None, config=cfg, tier_fn=lambda f, p, c: (255 - f.rgb).astype(np.uint8))
    assert np.array_equal(out[fr.sky_mask], fr.rgb[fr.sky_mask]), "sky lock must hold even with adversarial tier_fn"
    assert np.array_equal(out[faded_region], fr.rgb[faded_region]), "tunnel lock must hold with adversarial tier_fn"

    # DifixStubBackend with lock_seen_pixels=False refines seen non-sky pixels while keeping sky residual == 0
    out_stub = rerender_frame_if_enabled(fr, prev_rendered=None, config=cfg)
    assert np.array_equal(out_stub[fr.sky_mask], fr.rgb[fr.sky_mask])
    seen_active_non_sky = (~fr.sky_mask) & (fr.tunnel_alpha > 0.5) & (fr.support == SUPPORT_MEASURED)
    assert bool(np.any(seen_active_non_sky))
    assert not np.array_equal(out_stub[seen_active_non_sky], fr.rgb[seen_active_non_sky]), (
        "stub with lock_seen_pixels=False must refine seen non-sky pixels"
    )
    # With lock_seen_pixels=True, seen pixels stay bit-for-bit identical while sky also stays locked
    cfg_locked = RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=True)
    out_locked = rerender_frame_if_enabled(fr, prev_rendered=None, config=cfg_locked)
    assert np.array_equal(out_locked[fr.sky_mask], fr.rgb[fr.sky_mask])
    assert np.array_equal(out_locked[seen_active_non_sky], fr.rgb[seen_active_non_sky])
    print("hard_zero_residual_sky_lock_and_tunnel_lock OK")


def test_toggle_off_raw_geometry_preservation() -> None:
    fr = _make_frame(32, 48, with_sky=True)
    raw_copy = fr.rgb.copy()
    called = {"count": 0}

    def _boom_tier(f, p, c):
        called["count"] += 1
        raise AssertionError("tier_fn must never run when enabled=False")

    cfg_off = RerenderConfig(enabled=False, backend="difix", difix_model="nvidia/difix_ref")
    out = rerender_frame_if_enabled(fr, prev_rendered=None, config=cfg_off, tier_fn=_boom_tier)
    assert out is fr.rgb, "toggle OFF must return exact raw RGB object (zero-copy)"
    assert np.array_equal(out, raw_copy), "raw RGB must be bit-for-bit preserved"
    assert called["count"] == 0

    with tempfile.TemporaryDirectory() as td:
        rep = run_offline_rerender(Path(td) / "nonexistent_bundle", Path(td) / "out", config=cfg_off, tier_fn=_boom_tier)
        assert rep.enabled is False and rep.skipped is True and rep.frame_count == 0
        assert not (Path(td) / "out" / "quality_report.json").exists()
        assert called["count"] == 0
    print("toggle_off_raw_geometry_preservation OK")


def test_clip_bundle_v1_and_v2_compatibility() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        b_v1 = _write_bundle(root / "bundle_v1", schema_version=1, num_frames=2, include_gbuffer=False)
        b_v2 = _write_bundle(root / "bundle_v2", schema_version=2, num_frames=3, include_gbuffer=True, include_ref_cam=True)

        seq_v1 = load_bundle_frames(b_v1, camera="main", verify_checksums=True)
        assert seq_v1.schema_version == 1
        assert len(seq_v1.frames) == 2
        assert seq_v1.frames[0].gbuffer is None

        seq_v2 = load_bundle_frames(b_v2, camera="chase", ref_camera="main", verify_checksums=True)
        assert seq_v2.schema_version == 2
        assert len(seq_v2.frames) == 3
        f0 = seq_v2.frames[0]
        assert f0.sky_mask is not None and bool(np.all(f0.sky_mask[: 32 // 3, :]))
        assert f0.tunnel_alpha is not None and float(f0.tunnel_alpha[32 // 3, 0]) == 0.0
        assert f0.ref_rgb is not None and f0.ref_rgb.shape == f0.rgb.shape
        assert f0.gbuffer is not None and "normal_cam" in f0.gbuffer and "bev_mem_proj" in f0.gbuffer

        # Bool schema_version (True == 1 in Python!) must be rejected
        mpath = b_v1 / "manifest.json"
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        mdata["schema_version"] = True
        mpath.write_text(json.dumps(mdata), encoding="utf-8")
        _expect_err(lambda: load_bundle_frames(b_v1), "bool schema_version")

        # Missing gbuffer checksum in v2 must fail closed when verify_checksums=True
        m2path = b_v2 / "manifest.json"
        m2 = json.loads(m2path.read_text(encoding="utf-8"))
        del m2["files"]["frames/f000000_gbuffer.npz"]
        m2path.write_text(json.dumps(m2), encoding="utf-8")
        _expect_err(lambda: load_bundle_frames(b_v2, verify_checksums=True), "unlisted v2 gbuffer checksum bypass")

        # Path traversal in v2 gbuffer entry must fail closed
        b_trav = _write_bundle(root / "bundle_v2_trav", schema_version=2, num_frames=1, include_gbuffer=True)
        ppath = b_trav / "poses.json"
        pdata = json.loads(ppath.read_text(encoding="utf-8"))
        pdata["frames"][0]["gbuffer"] = {"file": "../escape.npz"}
        ppath.write_text(json.dumps(pdata), encoding="utf-8")
        m_trav = json.loads((b_trav / "manifest.json").read_text(encoding="utf-8"))
        m_trav["files"]["poses.json"] = _sha256(ppath)
        (b_trav / "manifest.json").write_text(json.dumps(m_trav), encoding="utf-8")
        _expect_err(lambda: load_bundle_frames(b_trav, verify_checksums=True), "v2 gbuffer path traversal")

        # Bad gbuffer channel shape in v2 must fail closed
        b_bad_gb = _write_bundle(root / "bundle_v2_badgb", schema_version=2, num_frames=1, include_gbuffer=True)
        gb_path = b_bad_gb / "frames/f000000_gbuffer.npz"
        np.savez_compressed(gb_path, normal_cam=np.zeros((32, 48, 2), dtype=np.int8))
        m_bg = json.loads((b_bad_gb / "manifest.json").read_text(encoding="utf-8"))
        m_bg["files"]["frames/f000000_gbuffer.npz"] = _sha256(gb_path)
        (b_bad_gb / "manifest.json").write_text(json.dumps(m_bg), encoding="utf-8")
        _expect_err(lambda: load_bundle_frames(b_bad_gb, verify_checksums=True), "v2 gbuffer bad normal_cam shape")

        # allow_nan=False in _write_json_atomic must reject NaN and Inf
        _expect_err(lambda: _write_json_atomic(root / "bad_nan.json", {"x": float("nan")}), "JSON NaN rejected")
        _expect_err(lambda: _write_json_atomic(root / "bad_inf.json", {"x": float("inf")}), "JSON Inf rejected")
    print("clip_bundle_v1_and_v2_compatibility OK")


def test_end_to_end_stub_cli_and_lazy_import_isolation() -> None:
    # 1. Static AST isolation: rv_offline_rerender.py must not import torch, diffusers, or safety modules
    mod_path = REPO_ROOT / "python/viz/rv_offline_rerender.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module)
    forbidden = ("torch", "diffusers", "python.control", "python.runtime", "python.run_vision")
    bad = [m for m in imports if any(m == p or m.startswith(p + ".") for p in forbidden)]
    assert not bad, f"forbidden imports in rv_offline_rerender.py: {bad}"

    # 2. Runtime lazy import check in fresh subprocess
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import python.viz.rv_offline_rerender; "
                "bad = [m for m in ('torch', 'diffusers', 'python.control', 'python.runtime', 'python.run_vision') if m in sys.modules]; "
                "assert not bad, f'loaded at import time: {bad}'"
            ),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"lazy import probe failed: {probe.stderr}"

    # 3. End-to-end v2 bundle run with difix_stub + nvidia/difix_ref via CLI
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        b_v2 = _write_bundle(root / "bundle_v2", schema_version=2, num_frames=3, include_gbuffer=True, include_ref_cam=True)
        out_dir = root / "out_difix_ref"
        rc = cli_main(
            [
                "--source",
                str(b_v2),
                "--out",
                str(out_dir),
                "--enable",
                "--camera",
                "chase",
                "--backend",
                "difix_stub",
                "--difix-model",
                "nvidia/difix_ref",
                "--difix-dtype",
                "fp32",
                "--difix-ref-source",
                "camera",
                "--difix-ref-camera",
                "main",
                "--unlock-seen-pixels",
            ]
        )
        assert rc == 0
        qpath = out_dir / "quality_report.json"
        raw_json = qpath.read_text(encoding="utf-8")
        assert "NaN" not in raw_json and "Infinity" not in raw_json
        qdata = json.loads(raw_json)
        assert qdata["backend"] == "difix_stub"
        assert qdata["difix_model"] == "nvidia/difix_ref"
        assert qdata["bundle_schema_version"] == 2
        assert qdata["sky_pixel_max_drift"] == 0.0
        assert qdata["frame_count"] == 3
        assert math.isfinite(qdata["estimated_vram_gb"]) and qdata["estimated_vram_gb"] <= 11.0
        assert len(qdata["output_pngs"]) == 3

        # Live backend fallback when allow_stub_fallback=True returns DifixStubBackend when CUDA/weights unavailable
        fb_backend = build_difix_backend(DifixConfig(model_id="nvidia/difix", allow_stub_fallback=True), use_stub=False)
        assert isinstance(fb_backend, DifixStubBackend)
    print("end_to_end_stub_cli_and_lazy_import_isolation OK")


def _run_all() -> int:
    tests = [
        test_model_registry_and_ref_requirement,
        test_fp32_and_vram_budget_guards,
        test_hard_zero_residual_sky_lock_and_tunnel_lock,
        test_toggle_off_raw_geometry_preservation,
        test_clip_bundle_v1_and_v2_compatibility,
        test_end_to_end_stub_cli_and_lazy_import_isolation,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
