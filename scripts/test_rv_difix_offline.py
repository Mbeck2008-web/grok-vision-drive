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
import importlib
import json
import math
import os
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
    difix_rerender_frame,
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


class _AdversarialBackend:
    def rerender_frame(self, frame: RerenderInputFrame, ref_rgb: np.ndarray | None = None) -> np.ndarray:
        return (255 - frame.rgb).astype(np.uint8)


def _invert(frame: RerenderInputFrame, prev, config) -> np.ndarray:
    return (255 - frame.rgb).astype(np.uint8)


def _assert_exact(a: np.ndarray, b: np.ndarray, what: str) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, what
    assert a.tobytes() == b.tobytes(), what


def _read_png_rgb(path: str | Path) -> np.ndarray:
    import cv2

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert bgr is not None, f"failed to read {path}"
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _replace_bundle_array(bundle: Path, rel: str, key: str, value: np.ndarray) -> None:
    path = bundle / rel
    with np.load(path, allow_pickle=False) as npz:
        arrays = {k: np.array(npz[k], copy=True) for k in npz.files}
    arrays[key] = value
    np.savez_compressed(path, **arrays)
    mpath = bundle / "manifest.json"
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["files"][rel] = _sha256(path)
    mpath.write_text(json.dumps(manifest), encoding="utf-8")


def test_nonfinite_depth_sky_lock_under_adversarial_backend() -> None:
    fr = _make_frame(48, 64, with_sky=False)
    h, w = fr.rgb.shape[:2]
    depth = np.full((h, w), 25.0, dtype=np.float32)
    depth[0:4, :] = np.nan
    depth[4:8, :] = np.inf
    depth[8:12, :] = -np.inf
    depth[12:16, :] = 290.0
    fr.depth_m = depth
    fr.support[:, :] = SUPPORT_NO_DEPTH
    fr.support[-8:, :8] = SUPPORT_MEASURED
    depth[-8:, -8:] = 0.0  # finite zero remains a refillable hole, not sky
    original = fr.rgb.copy()
    sky = ~np.isfinite(depth) | (depth >= 290.0)

    resolved = resolve_sky_mask(fr)
    assert np.array_equal(resolved, sky)
    assert int(np.count_nonzero(resolved)) == 16 * w

    for lock_seen in (False, True):
        cfg = RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=lock_seen)
        outputs = [
            difix_rerender_frame(fr, None, cfg, backend=_AdversarialBackend()),
            rerender_frame_if_enabled(fr, config=cfg, tier_fn=_invert),
            rerender_frame_if_enabled(fr, config=cfg),
        ]
        for out in outputs:
            for start in (0, 4, 8, 12):
                region = slice(start, start + 4)
                _assert_exact(out[region], original[region], f"sky drift in rows {start}:{start + 4}, lock_seen={lock_seen}")
            drift = np.abs(out[sky].astype(np.int16) - original[sky].astype(np.int16))
            assert float(drift.max()) == 0.0
        _assert_exact(outputs[0][~sky & (fr.support != SUPPORT_MEASURED)], (255 - original)[~sky & (fr.support != SUPPORT_MEASURED)], "non-sky holes must remain refinable")

    fr.tunnel_alpha = np.full((h, w), 0.5, dtype=np.float32)
    out_tunnel = difix_rerender_frame(
        fr, None, RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False), backend=_AdversarialBackend()
    )
    _assert_exact(out_tunnel[sky], original[sky], "non-finite depth sky changed with tunnel fade")
    _assert_exact(fr.rgb, original, "input RGB mutated")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bundle = _write_bundle(root / "bundle", num_frames=1, h=h, w=w)
        _replace_bundle_array(bundle, "frames/f000000_cond_main.npz", "rgb", fr.rgb)
        _replace_bundle_array(bundle, "frames/f000000_cond_main.npz", "depth_m", depth)
        _replace_bundle_array(bundle, "frames/f000000_cond_main.npz", "support", fr.support)
        for lock_seen in (False, True):
            rep = run_offline_rerender(
                bundle,
                root / f"out_{lock_seen}",
                RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=lock_seen),
                tier_fn=_invert,
            )
            rendered = _read_png_rgb(root / f"out_{lock_seen}" / rep.output_pngs[0])
            _assert_exact(rendered[sky], original[sky], "offline run changed non-finite depth sky")
            assert rep.per_frame[0].sky_pixels == int(np.count_nonzero(sky))
            assert rep.per_frame[0].sky_max_drift == 0.0
            assert rep.sky_pixel_max_drift == 0.0
    print("nonfinite_depth_sky_lock_under_adversarial_backend OK")


def _default_real_bundle() -> Path:
    return Path(os.environ.get("GVD_RV_REAL_BUNDLE", "/workspace/rv-preview-run/work/bundle_all"))


def test_real_389_bundle_nan_sky_lock() -> None:
    bundle = _default_real_bundle()
    if not bundle.is_dir():
        reason = f"real #389 bundle not present on runner ({bundle}); skipped"
        pytest = sys.modules.get("pytest")
        if pytest is not None and os.environ.get("PYTEST_CURRENT_TEST"):
            pytest.skip(reason)
        print(reason)
        return

    # Load the unmodified real bundle directly. clip015b frame 0 has no NaN sky,
    # so include enough frames to cover real NaN sky.
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "gvd_rv_clip_bundle"
    seq = load_bundle_frames(bundle)
    assert seq.clip_id == manifest.get("clip_id", bundle.name)
    assert len(seq.frames) == manifest["frame_count"]

    adversarial = RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False)
    total_nan = 0
    with_nan = []
    for idx, fr in enumerate(seq.frames):
        assert fr.depth_m is not None and fr.sky_mask is None
        nan_sky = np.isnan(fr.depth_m)
        if not bool(np.any(nan_sky)):
            continue
        with_nan.append(idx)
        total_nan += int(np.count_nonzero(nan_sky))
        assert bool(np.all(resolve_sky_mask(fr)[nan_sky])), f"real frame {fr.frame_index}: NaN depth not resolved as sky"
    assert total_nan > 0, "real bundle contains no NaN sky pixels"

    selected = sorted({with_nan[len(with_nan) * k // 4] for k in range(4)} | {with_nan[-1]})
    for idx in selected:
        fr = seq.frames[idx]
        assert fr.depth_m is not None
        nan_sky = np.isnan(fr.depth_m)
        outs = [
            difix_rerender_frame(fr, None, adversarial, backend=_AdversarialBackend()),
        ]
        if idx == selected[len(selected) // 2] or idx == selected[-1]:
            outs.extend([
                rerender_frame_if_enabled(fr, config=RerenderConfig(enabled=True, backend="difix_stub")),
                rerender_frame_if_enabled(fr, config=adversarial),
            ])
        for out in outs:
            _assert_exact(out[nan_sky], fr.rgb[nan_sky], f"real frame {fr.frame_index}: NaN sky changed")
            drift = np.abs(out[nan_sky].astype(np.int16) - fr.rgb[nan_sky].astype(np.int16))
            assert float(drift.max()) == 0.0
        assert not np.array_equal(outs[0][~resolve_sky_mask(fr)], fr.rgb[~resolve_sky_mask(fr)])

    # End-to-end run on the original bundle through the first frame with substantial NaN sky.
    limit = next((idx + 1 for idx in with_nan if int(np.count_nonzero(np.isnan(seq.frames[idx].depth_m))) >= 1000), with_nan[0] + 1)
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "out"
        rep = run_offline_rerender(
            bundle,
            out_dir,
            RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False, max_frames=limit),
            tier_fn=_invert,
        )
        assert rep.frame_count == limit and len(rep.output_pngs) == limit
        end_to_end_nan = 0
        for fr, png, metrics in zip(seq.frames[:limit], rep.output_pngs, rep.per_frame):
            assert fr.depth_m is not None
            nan_sky = np.isnan(fr.depth_m)
            if bool(np.any(nan_sky)):
                rendered = _read_png_rgb(out_dir / png)
                _assert_exact(rendered[nan_sky], fr.rgb[nan_sky], f"real frame {fr.frame_index}: output NaN sky changed")
                end_to_end_nan += int(np.count_nonzero(nan_sky))
                assert metrics.sky_pixels >= int(np.count_nonzero(nan_sky))
                assert metrics.sky_max_drift == 0.0
        assert end_to_end_nan > 0
        assert rep.sky_pixel_max_drift == 0.0
    print(f"real_389_bundle_nan_sky_lock OK ({len(seq.frames)} frames, {total_nan} NaN sky pixels, zero drift)")


def test_loads_bundle_written_by_rv_clip_bundle() -> None:
    from python.viz import rv_clip_bundle as writer
    from python.viz.reality_view_c import chase_pose_default
    from python.viz.rv_far_view import SkyModel

    h, w = 24, 32
    fr = _make_frame(h, w, with_sky=False)
    depth = np.full((h, w), 12.0, dtype=np.float32)
    depth[:6, :] = np.nan
    support = np.full((h, w), SUPPORT_NO_DEPTH, dtype=np.uint8)
    cond = writer.ConditioningFrame.from_arrays(cam_id="main", rgb=fr.rgb, depth_m=depth, support=support)
    sky_dirs = np.array([[0.0, 1.0, 0.4], [0.2, 0.9, 0.5], [-0.2, 0.9, 0.6]], dtype=np.float64)
    sky = SkyModel.from_samples(sky_dirs, np.tile(np.array([[130, 190, 245]], dtype=np.uint8), (3, 1)))
    splats = writer.RawSplats(
        xyz=np.array([[0.0, 5.0, 0.2]], dtype=np.float32),
        rgb=np.array([[200, 100, 50]], dtype=np.uint8),
        footprint_m=np.array([0.15], dtype=np.float32),
        labels=np.array([2], dtype=np.int32),
    )
    ego = writer.EgoPose(t_s=0.0, pos_m=(0.0, 0.0, 0.0), direction=(0.0, 1.0, 0.0), up=(0.0, 0.0, 1.0))
    frame = writer.BundleFrame(
        frame_index=0,
        ego_pose=ego,
        chase_cam=chase_pose_default(width=w, height=h),
        splats=splats,
        conditioning={"main": cond},
        bev_memory=writer.BevObjectMemory(horizon_s=15.0).update(t_s=0.0, detections=[]),
    )

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bundle = root / "written"
        writer.export_clip_bundle(bundle, clip_id="writer_clip", frames=[frame], sky=sky)
        mpath = bundle / "manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        assert manifest["format"] == writer.BUNDLE_FORMAT == "gvd_rv_clip_bundle"

        for fmt in ("gvd_rv_clip_bundle", "gvd.rv_clip_bundle"):
            manifest["format"] = fmt
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            seq = load_bundle_frames(bundle)
            assert seq.clip_id == "writer_clip" and len(seq.frames) == 1
            _assert_exact(seq.frames[0].rgb, fr.rgb, f"{fmt}: RGB mismatch")
            assert seq.frames[0].depth_m is not None
            assert np.array_equal(seq.frames[0].depth_m, depth, equal_nan=True)

        manifest["format"] = "gvd_rv_clip_bundle"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        rep = run_offline_rerender(
            bundle,
            root / "out",
            RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False),
            tier_fn=_invert,
        )
        rendered = _read_png_rgb(root / "out" / rep.output_pngs[0])
        _assert_exact(rendered[:6], fr.rgb[:6], "writer bundle NaN sky changed")
        assert not np.array_equal(rendered[6:], fr.rgb[6:])

        for schema_version in (1, 2):
            synth = _write_bundle(
                root / f"v{schema_version}", schema_version=schema_version, num_frames=1,
                include_gbuffer=(schema_version == 2),
            )
            spath = synth / "manifest.json"
            smanifest = json.loads(spath.read_text(encoding="utf-8"))
            smanifest["format"] = "gvd_rv_clip_bundle"
            spath.write_text(json.dumps(smanifest), encoding="utf-8")
            assert load_bundle_frames(synth).schema_version == schema_version

        for bad in ("unknown", "gvd_rv_clip_bundle_v3", "", None, 1, ["gvd_rv_clip_bundle"]):
            manifest["format"] = bad
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            err = _expect_err(lambda: load_bundle_frames(bundle), f"unknown bundle format {bad!r}")
            assert "unexpected bundle format" in str(err)
        manifest["format"] = "gvd_rv_clip_bundle"
        mpath.write_text(json.dumps(manifest), encoding="utf-8")
        cond_rel = next(rel for rel in manifest["files"] if rel.endswith("_cond_main.npz"))
        with open(bundle / cond_rel, "ab") as fh:
            fh.write(b"tampered")
        err = _expect_err(lambda: load_bundle_frames(bundle), "tampered writer bundle")
        assert "checksum mismatch" in str(err)
    print("loads_bundle_written_by_rv_clip_bundle OK")


def test_default_config_locks_seen_pixels() -> None:
    assert RerenderConfig().lock_seen_pixels is True
    cfg = RerenderConfig(enabled=True, backend="difix_stub")
    assert cfg.lock_seen_pixels is True
    assert cfg.to_difix_config().lock_seen_pixels is True

    fr = _make_frame(32, 48, with_sky=False, with_depth_sky=True)
    assert fr.depth_m is not None
    seen = (fr.support == SUPPORT_MEASURED) & (fr.depth_m < 290.0)
    holes = fr.support == SUPPORT_NO_DEPTH
    assert bool(np.any(seen)) and bool(np.any(holes))
    inverted = (255 - fr.rgb).astype(np.uint8)

    for out in (
        difix_rerender_frame(fr, None, cfg, backend=_AdversarialBackend()),
        rerender_frame_if_enabled(fr, config=cfg, tier_fn=_invert),
    ):
        _assert_exact(out[seen], fr.rgb[seen], "default config must lock seen pixels")
        _assert_exact(out[holes], inverted[holes], "unseen pixels must remain refinable")
    stub = rerender_frame_if_enabled(fr, config=cfg)
    _assert_exact(stub[seen], fr.rgb[seen], "default stub must lock seen pixels")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        bundle = _write_bundle(root / "bundle", num_frames=1)
        loaded = load_bundle_frames(bundle).frames[0]
        assert loaded.depth_m is not None
        loaded_seen = loaded.support == SUPPORT_MEASURED
        loaded_holes = loaded.support == SUPPORT_NO_DEPTH
        rep = run_offline_rerender(bundle, root / "default", cfg, tier_fn=_invert)
        out = _read_png_rgb(root / "default" / rep.output_pngs[0])
        _assert_exact(out[loaded_seen], loaded.rgb[loaded_seen], "default offline run must lock seen pixels")
        _assert_exact(out[loaded_holes], (255 - loaded.rgb)[loaded_holes], "default offline run must refine holes")
        assert rep.seen_pixel_max_drift == 0.0

        stub_rep = run_offline_rerender(bundle, root / "stub", cfg)
        stub_image = _read_png_rgb(root / "stub" / stub_rep.output_pngs[0])
        _assert_exact(stub_image[loaded_seen], loaded.rgb[loaded_seen], "default stub run must lock seen pixels")

        unlocked = run_offline_rerender(
            bundle,
            root / "unlocked",
            RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False),
            tier_fn=_invert,
        )
        unlocked_out = _read_png_rgb(root / "unlocked" / unlocked.output_pngs[0])
        active_seen = loaded_seen & (loaded.depth_m < 290.0)
        assert bool(np.any(active_seen))
        _assert_exact(unlocked_out[active_seen], (255 - loaded.rgb)[active_seen], "explicit unlock must refine seen pixels")
    print("default_config_locks_seen_pixels OK")


def test_live_loader_requests_and_enforces_pure_fp32() -> None:
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace
    from unittest import mock
    from python.viz import rv_difix_backend as live

    for model_id in DIFIX_MODEL_IDS:
        for pipeline_name in ("DifixPipeline", "DiffusionPipeline"):
            loads: list = []
            moves: list = []
            fake_torch = ModuleType("torch")
            fake_torch.float32 = object()
            fake_torch.float16 = object()
            fake_torch.bfloat16 = object()
            fake_torch.cuda = SimpleNamespace(
                is_available=lambda: True,
                get_device_properties=lambda idx: SimpleNamespace(total_memory=11 * 1024 ** 3),
            )
            fake_torch.no_grad = nullcontext

            class FakePipe:
                def __init__(self, dtype):
                    self.dtype = dtype

                def to(self, *args, **kwargs):
                    moves.append((args, kwargs))
                    return self

                def __call__(self, **kwargs):
                    return SimpleNamespace(images=[kwargs["image"]])

            class FakePipelineCls:
                @staticmethod
                def from_pretrained(name, **kwargs):
                    loads.append((name, kwargs))
                    return FakePipe(kwargs.get("torch_dtype"))

            fake_diffusers = ModuleType("diffusers")
            setattr(fake_diffusers, pipeline_name, FakePipelineCls)
            fakes = {"torch": fake_torch, "diffusers": fake_diffusers}
            real_import = importlib.import_module

            def fake_import(name, package=None):
                if name in fakes:
                    return fakes[name]
                return real_import(name, package)

            fake_importlib = SimpleNamespace(import_module=fake_import)
            fr = _make_frame(32, 48, with_sky=False, with_ref=True)
            with mock.patch.object(live, "importlib", fake_importlib):
                backend = live.DifixLiveBackend(DifixConfig(model_id=model_id))
                out = backend.rerender_frame(fr, ref_rgb=fr.ref_rgb)
                backend.rerender_frame(fr, ref_rgb=fr.ref_rgb)

            assert len(loads) == 1
            assert loads[0][0] == model_id
            assert loads[0][1].get("torch_dtype") is fake_torch.float32, f"live load requested {loads[0][1]!r}"
            assert len(moves) == 1
            args, kwargs = moves[0]
            assert args == ("cuda:0",)
            assert kwargs.get("dtype") is fake_torch.float32, f"live pipeline cast requested {kwargs!r}"
            assert backend._torch is fake_torch and backend._pipe is not None
            _assert_exact(out, fr.rgb, "mocked live output mismatch")
    print("live_loader_requests_and_enforces_pure_fp32 OK")


def test_v2_gbuffer_binary_sky_encodings() -> None:
    h, w = 32, 48
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        for encoding in (1, 255):
            bundle = _write_bundle(root / f"v2_{encoding}", schema_version=2, num_frames=1, h=h, w=w, include_gbuffer=True)
            expected = np.zeros((h, w), dtype=bool)
            # Mark lower-half pixels as sky only through the G-buffer, independently of depth.
            expected[24:28, 4:40] = True
            expected[2:4, 2:8] = True
            depth = np.full((h, w), 25.0, dtype=np.float32)
            _replace_bundle_array(bundle, "frames/f000000_cond_main.npz", "depth_m", depth)
            st = np.zeros((h, w, 2), dtype=np.uint8)
            st[expected, 0] = encoding
            st[:, :, 1] = 255
            st[30:, :, 1] = 128
            _replace_bundle_array(bundle, "frames/f000000_gbuffer.npz", "sky_tunnel_mask", st)

            seq = load_bundle_frames(bundle)
            fr = seq.frames[0]
            assert fr.sky_mask is not None and fr.sky_mask.dtype == np.bool_
            assert np.array_equal(fr.sky_mask, expected), f"sky encoding 0/{encoding} decoded incorrectly"
            assert np.array_equal(resolve_sky_mask(fr), expected)
            assert fr.tunnel_alpha is not None
            assert bool(np.all(fr.tunnel_alpha[:30] == 1.0))
            assert np.allclose(fr.tunnel_alpha[30:], 128.0 / 255.0)

            rep = run_offline_rerender(
                bundle,
                root / f"out_{encoding}",
                RerenderConfig(enabled=True, backend="difix_stub", lock_seen_pixels=False),
                tier_fn=_invert,
            )
            out = _read_png_rgb(root / f"out_{encoding}" / rep.output_pngs[0])
            _assert_exact(out[expected], fr.rgb[expected], f"sky encoding 0/{encoding} changed")
            _assert_exact(out[:30][~expected[:30]], (255 - fr.rgb[:30])[~expected[:30]], "zero G-buffer pixels must remain refinable")
            assert rep.per_frame[0].sky_pixels == int(np.count_nonzero(expected))
            assert rep.sky_pixel_max_drift == 0.0
    print("v2_gbuffer_binary_sky_encodings OK")


def _run_all() -> int:
    tests = [
        test_model_registry_and_ref_requirement,
        test_fp32_and_vram_budget_guards,
        test_hard_zero_residual_sky_lock_and_tunnel_lock,
        test_toggle_off_raw_geometry_preservation,
        test_clip_bundle_v1_and_v2_compatibility,
        test_end_to_end_stub_cli_and_lazy_import_isolation,
        test_nonfinite_depth_sky_lock_under_adversarial_backend,
        test_real_389_bundle_nan_sky_lock,
        test_loads_bundle_written_by_rv_clip_bundle,
        test_default_config_locks_seen_pixels,
        test_live_loader_requests_and_enforces_pure_fp32,
        test_v2_gbuffer_binary_sky_encodings,
    ]
    for fn in tests:
        fn()
    print(f"ALL {len(tests)} TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_all())
