#!/usr/bin/env python3
"""Offline adversarial, property, and render tests for GVD's original Forma ego-car GLB.

F1  Committed asset cpp/viz/assets/gvd_ego_car.glb satisfies GLB v2, size, triangle, finite,
    ego-frame grounding/centering, symmetry, and lamp-orientation invariants.
F2  Reality View chase render check: deterministic, bounded alpha, visible coverage, multi-tone
    shading, visible red tail lamps, clean alpha compositing, camera-inside safety.
F3  Selector (default/forma/gvd/path) and safe fallback chain (forma -> default -> wire box).
F4  glTF PBR material fallback (baseColorFactor/emissiveFactor -> sRGB + lamp alpha) and
    linear->sRGB monotonicity/bounds properties (Hypothesis + seeded fuzz).
F5  build_forma_ego_glb Y-up -> ego Z-up converter preserves extents/CCW winding and rejects
    malformed/Draco/non-finite/overflowing GLBs cleanly.
F6  License boundary (no vendored GPL node_modules/WASM), E6 import allowlist, retail string guard.
F7  scripts/rv_far_preview.py --ego-mesh CLI wiring and wire-box fallback toggle.
"""
from __future__ import annotations

import ast
import json
import random
import re
import struct
import sys
import tempfile
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "cpp" / "viz" / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "cpp" / "viz" / "tools"))

import numpy as np  # noqa: E402

import build_forma_ego_glb as B  # noqa: E402
from python.viz import rv_ego_model as E  # noqa: E402
from python.viz.reality_view_c import camera_from_angles, chase_pose_preset  # noqa: E402

try:
    from hypothesis import given, settings, strategies as st  # type: ignore[import-not-found]

    HAS_HYPOTHESIS = True
except Exception:
    HAS_HYPOTHESIS = False


def _pack_glb(gltf: dict, blob: bytes) -> bytes:
    j = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    j += b" " * (-len(j) % 4)
    blob = bytes(blob) + b"\x00" * (-len(blob) % 4)
    total = 12 + 8 + len(j) + 8 + len(blob)
    return (
        struct.pack("<III", 0x46546C67, 2, total)
        + struct.pack("<I4s", len(j), b"JSON")
        + j
        + struct.pack("<I4s", len(blob), b"BIN\x00")
        + blob
    )


def _make_pbr_glb(
    verts: np.ndarray,
    indices: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    materials: list[dict] | None = None,
    mat_idx: object = 0,
    forma_yup: bool = False,
    draco: bool = False,
    idx_dtype=np.uint16,
) -> bytes:
    v = np.asarray(verts, dtype=np.float32)
    idx = np.asarray(indices, dtype=idx_dtype).reshape(-1)
    ctype_idx = {np.uint16: 5123, np.uint32: 5125}[idx.dtype.type]
    parts = [idx.tobytes(), v.tobytes()]
    if normals is not None:
        parts.append(np.asarray(normals, dtype=np.float32).tobytes())
    blob = bytearray()
    views = []
    for part in parts:
        if len(blob) % 4:
            blob.extend(b"\x00" * (4 - len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(part)})
        blob.extend(part)
    accessors = [
        {"bufferView": 0, "componentType": ctype_idx, "count": int(idx.size), "type": "SCALAR"},
        {"bufferView": 1, "componentType": 5126, "count": int(len(v)), "type": "VEC3"},
    ]
    attrs = {"POSITION": 1}
    if normals is not None:
        accessors.append({"bufferView": 2, "componentType": 5126, "count": int(len(v)), "type": "VEC3"})
        attrs["NORMAL"] = 2
    prim: dict = {"attributes": attrs, "indices": 0, "mode": 4}
    if mat_idx is not None:
        prim["material"] = mat_idx
    if draco:
        prim["extensions"] = {"KHR_draco_mesh_compression": {}}
    gltf: dict = {
        "asset": {"version": "2.0", "extras": {"forma_yup": forma_yup}},
        "meshes": [{"primitives": [prim]}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if materials is not None:
        gltf["materials"] = materials
    return _pack_glb(gltf, bytes(blob))


def test_forma_asset_contract() -> None:
    p = E.FORMA_EGO_GLB
    assert p.is_file(), f"missing committed asset: {p}"
    assert 1024 < p.stat().st_size < 500 * 1024, f"unexpected asset size: {p.stat().st_size}"

    stats = B.validate_ego_glb(p)
    assert 100 <= stats["tris"] <= E.MAX_TRIANGLES, stats
    assert stats["tail_y_mean"] < -1.5 and stats["head_y_mean"] > 1.5, stats

    raw = E.load_glb(p)
    assert raw.verts.dtype == np.float32 and raw.verts.shape[1] == 3
    assert np.isfinite(raw.verts).all() and np.isfinite(raw.colors).all()
    assert raw.colors.shape == (len(raw.verts), 4)
    assert raw.colors.min() >= 0.0 and raw.colors.max() <= 1.0
    assert raw.faces.min() >= 0 and raw.faces.max() < len(raw.verts)

    for sel in ("forma", "gvd"):
        fitted = E.load_ego_mesh(asset=sel)
        assert fitted is not None
        lo, hi = fitted.bounds()
        ext = hi - lo
        assert np.allclose(ext, [E.MODEL3_WIDTH_M, E.MODEL3_LENGTH_M, E.MODEL3_HEIGHT_M], atol=1e-4), ext
        assert abs(lo[2]) < 1e-5, f"wheels must sit on z=0, got {lo[2]}"
        assert abs(0.5 * (lo[0] + hi[0])) < 1e-4, "must be x-centred"
        assert abs(abs(lo[0]) - abs(hi[0])) < 1e-4, "must be x-symmetric"
        assert abs(0.5 * (lo[1] + hi[1]) - E.BOX_Y_CENTER) < 1e-4, "lengthwise centre must match box centre"
        assert hi[0] <= E.BOX_HALF_W and lo[0] >= -E.BOX_HALF_W
        lamp = fitted.colors[:, 3] > 0.5
        red = lamp & (fitted.colors[:, 0] > 2.0 * fitted.colors[:, 1])
        head = lamp & ~red
        assert red.any() and head.any()
        assert fitted.verts[red, 1].mean() < E.BOX_Y_CENTER - 1.5
        assert fitted.verts[head, 1].mean() > E.BOX_Y_CENTER + 1.5


def test_forma_render_check() -> None:
    m = E.load_ego_mesh(asset="forma")
    assert m is not None
    for preset, min_cov in (("far", 0.01), ("near", 0.03)):
        chase = chase_pose_preset(preset, 320, 180)
        rgb, alpha = E.render_ego_layer(m, chase, supersample=2)
        assert rgb.shape == (180, 320, 3) and rgb.dtype == np.uint8
        assert alpha.shape == (180, 320) and alpha.dtype == np.float32
        assert np.isfinite(alpha).all() and 0.0 <= float(alpha.min()) and float(alpha.max()) <= 1.0
        cov = float((alpha > 0.99).mean())
        assert cov > min_cov, f"{preset} coverage too small: {cov}"
        # deterministic
        rgb2, alpha2 = E.render_ego_layer(m, chase, supersample=2)
        assert rgb.tobytes() == rgb2.tobytes() and alpha.tobytes() == alpha2.tobytes()
        # anti-aliased edges + multi-tone shading
        assert ((alpha > 0.0) & (alpha < 1.0)).any()
        uniq = len(np.unique(rgb[alpha > 0.99].reshape(-1, 3), axis=0))
        assert uniq > 30, f"expected shaded multi-tone car, got {uniq} unique colors"
        # red tail lamp visible from rear far-chase camera
        if preset == "far":
            covered = rgb[alpha > 0.9]
            red_dom = (covered[:, 0] > 160) & (covered[:, 0] > covered[:, 1] * 1.8) & (covered[:, 0] > covered[:, 2] * 1.8)
            assert int(red_dom.sum()) >= 20, f"expected visible red tail lamps in far chase view: {int(red_dom.sum())}"

    # high-res far chase check: pure unshaded red tailbar pixels
    rgb_hi, a_hi = E.render_ego_layer(m, chase_pose_preset("far", 640, 360), supersample=2)
    cov_hi = rgb_hi[a_hi > 0.9]
    red_strict = (cov_hi[:, 0] > 180) & (cov_hi[:, 1] < 90) & (cov_hi[:, 2] < 90)
    assert int(red_strict.sum()) >= 50, f"expected >=50 bright red tail pixels at 640x360, got {int(red_strict.sum())}"

    # composite & draw_ego
    chase = chase_pose_preset("far", 320, 180)
    bg = np.full((180, 320, 3), (12, 34, 56), dtype=np.uint8)
    out = bg.copy()
    assert E.draw_ego(out, chase, m) == "model"
    assert not np.array_equal(out, bg)
    # camera inside car: finite, no crash
    inside = camera_from_angles(
        cam_id="chase", pos_m=(0.0, -0.025, 0.7), yaw_deg=0.0, pitch_deg=0.0,
        fov_v_deg=60.0, width=160, height=90, near_m=0.05, far_m=100.0,
    )
    _, a_in = E.render_ego_layer(m, inside, supersample=1)
    assert np.isfinite(a_in).all()


def test_selector_and_fallback() -> None:
    assert E.resolve_ego_glb(None) == E.DEFAULT_GLB
    assert E.resolve_ego_glb("default") == E.DEFAULT_GLB
    assert E.resolve_ego_glb(" DEFAULT ") == E.DEFAULT_GLB
    assert E.resolve_ego_glb("forma") == E.FORMA_EGO_GLB
    assert E.resolve_ego_glb("gvd") == E.FORMA_EGO_GLB
    assert E.resolve_ego_glb(" Forma ") == E.FORMA_EGO_GLB
    custom = Path("/tmp/custom_ego.glb")
    assert E.resolve_ego_glb(custom) == custom
    assert E.resolve_ego_glb(str(custom)) == custom

    for bad in ("", "   ", 123, True, []):
        try:
            E.resolve_ego_glb(bad)  # type: ignore[arg-type]
        except ValueError:
            continue
        raise AssertionError(f"resolve_ego_glb accepted {bad!r}")

    try:
        E.load_ego_mesh(E.FORMA_EGO_GLB, asset="forma")
    except ValueError:
        pass
    else:
        raise AssertionError("load_ego_mesh must reject both path and asset")

    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "missing_forma.glb"
        corrupt = Path(td) / "corrupt_forma.glb"
        corrupt.write_bytes(b"not a glb")
        chase = chase_pose_preset("far", 320, 180)

        # Missing primary without fallback -> None -> wire box
        assert E.load_ego_mesh(missing) is None
        img = np.zeros((180, 320, 3), dtype=np.uint8)
        assert E.draw_ego(img, chase, None) == "box"
        assert (img == E.WIRE_RGB).all(axis=2).any()

        # Missing primary with fallback="default" -> loads default mesh
        fb_mesh = E.load_ego_mesh(missing, fallback="default")
        assert fb_mesh is not None

        # Corrupt primary with fallback="forma" -> warns and loads forma mesh
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            fb_forma = E.load_ego_mesh(corrupt, fallback="forma")
        assert fb_forma is not None and any(issubclass(x.category, RuntimeWarning) for x in w)

        # Missing primary + missing fallback -> None -> wire box
        missing2 = Path(td) / "also_missing.glb"
        assert E.load_ego_mesh(missing, fallback=missing2) is None

        # Fallback equal to primary -> None without error
        assert E.load_ego_mesh(missing, fallback=missing) is None


def test_pbr_material_fallback_and_properties() -> None:
    # Uncolored GLB primitives inherit PBR material colors cleanly
    tri = np.array([[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    with tempfile.TemporaryDirectory() as td:
        # 1) Shaded PBR baseColorFactor (linear 0.214 -> sRGB ~0.5)
        p_shaded = Path(td) / "shaded.glb"
        p_shaded.write_bytes(
            _make_pbr_glb(
                tri,
                idx,
                materials=[{"pbrMetallicRoughness": {"baseColorFactor": [0.214041, 0.0, 0.0, 1.0]}}],
                mat_idx=0,
            )
        )
        m_sh = E.load_glb(p_shaded)
        assert abs(float(m_sh.colors[0, 0]) - 0.5) < 0.02
        assert float(m_sh.colors[0, 3]) == 0.0

        # 2) Emissive material (> 0.2) -> lamp alpha = 1.0 (unshaded)
        p_lamp = Path(td) / "lamp.glb"
        p_lamp.write_bytes(
            _make_pbr_glb(
                tri,
                idx,
                materials=[{"emissiveFactor": [0.9, 0.05, 0.02], "pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.1, 1.0]}}],
                mat_idx=0,
            )
        )
        m_lm = E.load_glb(p_lamp)
        assert float(m_lm.colors[0, 3]) == 1.0
        assert float(m_lm.colors[0, 0]) > 0.9

        # 3) Weak emissive (<= 0.2) -> uses baseColorFactor, shaded (alpha = 0.0)
        p_weak = Path(td) / "weak_em.glb"
        p_weak.write_bytes(
            _make_pbr_glb(
                tri,
                idx,
                materials=[{"emissiveFactor": [0.1, 0.1, 0.1], "pbrMetallicRoughness": {"baseColorFactor": [0.0, 0.5, 0.0, 1.0]}}],
                mat_idx=0,
            )
        )
        m_wk = E.load_glb(p_weak)
        assert float(m_wk.colors[0, 3]) == 0.0 and float(m_wk.colors[0, 1]) > 0.7

        # 4) Bad/missing material indices fall back safely to default grey
        for bad_idx in (-1, 99, True, "0", None):
            p_bad = Path(td) / f"bad_{bad_idx}.glb"
            p_bad.write_bytes(_make_pbr_glb(tri, idx, materials=[{"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}], mat_idx=bad_idx))
            m_b = E.load_glb(p_bad)
            assert np.allclose(m_b.colors[0], [0.8, 0.8, 0.82, 0.0], atol=1e-6)

        # 5) Non-finite / string factors fall back safely
        for bad_mat in (
            {"emissiveFactor": ["x", 0, 0]},
            {"pbrMetallicRoughness": {"baseColorFactor": [float("nan"), 0.5, 0.5]}},
            "not_a_dict",
        ):
            out = E._material_rgba({"materials": [bad_mat]}, 0)
            assert np.allclose(out, [0.8, 0.8, 0.82, 0.0], atol=1e-6)

    # Property check: linear_to_srgb bounded, finite, monotonic, and matches build script
    def _check_srgb_vec(a: float, b: float, c: float) -> None:
        arr = np.array([a, b, c], dtype=np.float64)
        s1 = E._linear_to_srgb(arr)
        s2 = B.linear_to_srgb(arr)
        assert s1.shape == (3,) and s1.dtype == np.float32 and np.isfinite(s1).all()
        assert float(s1.min()) >= 0.0 and float(s1.max()) <= 1.0
        assert np.allclose(s1, s2, atol=1e-6)
        lo_v, hi_v = min(a, b), max(a, b)
        sl = E._linear_to_srgb(np.array([lo_v, hi_v]))
        assert float(sl[0]) <= float(sl[1]) + 1e-7

    if HAS_HYPOTHESIS:
        @settings(max_examples=80, deadline=None)
        @given(
            st.floats(-2.0, 3.0, allow_nan=False, allow_infinity=False),
            st.floats(-2.0, 3.0, allow_nan=False, allow_infinity=False),
            st.floats(-2.0, 3.0, allow_nan=False, allow_infinity=False),
        )
        def _prop(a: float, b: float, c: float) -> None:
            _check_srgb_vec(a, b, c)

        _prop()
    else:
        rng = random.Random(20261228)
        for _ in range(80):
            _check_srgb_vec(rng.uniform(-1.0, 2.0), rng.uniform(-1.0, 2.0), rng.uniform(-1.0, 2.0))
    for edge in (0.0, 0.0031308, 0.5, 1.0, -0.5, 1.5):
        _check_srgb_vec(edge, edge, edge)


def test_converter_roundtrip_and_fuzz() -> None:
    # Build a synthetic Forma Y-up mesh: rear-facing triangle (normal along +Z in glTF -> -Y in ego!)
    # Floating at y_gltf in [0.5, 1.5], shifted in x/z.
    # In glTF Y-up: (-1, 0.5, 2), (1, 0.5, 2), (0, 1.5, 2) has normal (0, 0, +1).
    # After +90 deg X rotation (x, -z, y): (-1, -2, 0.5), (1, -2, 0.5), (0, -2, 1.5) -> normal (0, -1, 0) toward -Y chase cam!
    verts_yup = np.array([[-1.0, 0.5, 2.0], [1.0, 0.5, 2.0], [0.0, 1.5, 2.0]], dtype=np.float32)
    norms_yup = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    idx = np.array([0, 1, 2], dtype=np.uint16)
    raw_glb = _make_pbr_glb(
        verts_yup,
        idx,
        normals=norms_yup,
        materials=[{"emissiveFactor": [0.95, 0.02, 0.02]}],
        mat_idx=0,
        forma_yup=True,
    )
    out_bytes = B.convert_forma_glb_bytes(raw_glb, name="unit_test")
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "out.glb"
        out_p.write_bytes(out_bytes)
        m = E.load_glb(out_p)
        lo, hi = m.bounds()
        assert np.allclose(hi - lo, [2.0, 0.0, 1.0], atol=1e-5)
        assert abs(lo[2]) < 1e-5, "converter must ground z_min on 0"
        assert abs(0.5 * (lo[0] + hi[0])) < 1e-5 and abs(0.5 * (lo[1] + hi[1])) < 1e-5
        # Outward CCW winding preserved: visible from rear chase camera at y=-4
        chase = camera_from_angles(
            cam_id="chase", pos_m=(0.0, -4.0, 0.5), yaw_deg=0.0, pitch_deg=0.0,
            fov_v_deg=60.0, width=64, height=64, near_m=0.05, far_m=100.0,
        )
        rgb, alpha = E.render_ego_layer(m, chase, supersample=1)
        assert float(alpha.max()) == 1.0
        assert rgb[32, 32, 0] > 200 and rgb[32, 32, 1] < 100

    # Adversarial malformed inputs must raise ValueError in converter and return None in load_ego_mesh
    bad_cases: list[bytes] = [
        b"",
        b"glTF" + b"\x00" * 10,
        struct.pack("<III", 0x46546C67, 1, 20) + b"\x00" * 8,
        struct.pack("<III", 0x46546C67, 2, 9999) + b"\x00" * 8,
        _pack_glb({"asset": {"version": "2.0"}, "meshes": []}, b""),
        _make_pbr_glb(verts_yup, idx, draco=True),
        _make_pbr_glb(np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32), idx),
        _make_pbr_glb(verts_yup, np.array([0, 1, 99], np.uint16)),
    ]
    with tempfile.TemporaryDirectory() as td:
        for i, payload in enumerate(bad_cases):
            try:
                B.convert_forma_glb_bytes(payload)
            except (ValueError, KeyError, json.JSONDecodeError, struct.error):
                pass
            else:
                raise AssertionError(f"converter accepted malformed payload #{i}")
            bp = Path(td) / f"bad_{i}.glb"
            bp.write_bytes(payload)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                assert E.load_ego_mesh(bp) is None


def test_license_and_boundaries() -> None:
    assert (ROOT / "cpp" / "viz" / "tools" / "gvd_ego_car.forma").is_file()
    assert (ROOT / "cpp" / "viz" / "tools" / "build_forma_ego_glb.py").is_file()
    doc = (ROOT / "docs" / "forma_ego_car.md").read_text(encoding="utf-8")
    assert "GPL" in doc and "vendored" in doc.lower() and "gvd_ego_car.glb" in doc

    # No vendored forma-3d / sculta-3d node_modules or WASM binaries in repo
    for sub in ("cpp", "python", "scripts", "tools"):
        base = ROOT / sub
        if not base.exists():
            continue
        for p in base.rglob("*"):
            low = p.name.lower()
            assert low != "node_modules", f"vendored node_modules forbidden: {p}"
            assert not low.endswith(".wasm"), f"vendored WASM forbidden: {p}"

    # E6 import allowlist on python/viz/rv_ego_model.py
    rv_src = (ROOT / "python" / "viz" / "rv_ego_model.py").read_text(encoding="utf-8")
    tree = ast.parse(rv_src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    allowed = {"__future__", "json", "struct", "warnings", "dataclasses", "pathlib", "numpy", "python"}
    assert mods <= allowed, f"disallowed imports in rv_ego_model.py: {mods - allowed}"

    # Retail brand-string guard on new symbols in rv_ego_model.py
    assert not re.search(r"\b(fsd|autopilot)\b", rv_src, re.I)


def test_rv_far_preview_ego_mesh_cli() -> None:
    import rv_far_preview as P

    a_def = P.parse_args(["--clip", "/tmp/c", "--out", "/tmp/o", "--start", "0"])
    assert a_def.ego_mesh == "forma"
    for val in ("forma", "gvd", "default", "box", "/tmp/custom.glb"):
        a = P.parse_args(["--clip", "/tmp/c", "--out", "/tmp/o", "--start", "0", "--ego-mesh", val])
        assert a.ego_mesh == val



# ---------------------------------------------------------------- R2 additions (Skeptic R1 fix list)


def _pack_scene_glb(
    meshes: list[dict],
    nodes: list[dict] | None,
    *,
    scenes: list[dict] | None = None,
    scene: int | None = 0,
    forma_yup: bool = True,
    materials: list[dict] | None = None,
) -> bytes:
    """Pack several meshes (each: verts, normals|None, indices, material|None) plus a node graph."""
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def _add(arr: np.ndarray, ctype: int, typ: str) -> int:
        if len(blob) % 4:
            blob.extend(b"\x00" * (4 - len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": int(arr.nbytes)})
        blob.extend(arr.tobytes())
        accessors.append({"bufferView": len(views) - 1, "componentType": ctype, "count": int(len(arr)), "type": typ})
        return len(accessors) - 1

    out_meshes = []
    for m in meshes:
        v = np.asarray(m["verts"], dtype=np.float32)
        idx = np.asarray(m["indices"], dtype=np.uint16).reshape(-1)
        attrs = {"POSITION": _add(v, 5126, "VEC3")}
        if m.get("normals") is not None:
            attrs["NORMAL"] = _add(np.asarray(m["normals"], dtype=np.float32), 5126, "VEC3")
        prim: dict = {"attributes": attrs, "indices": _add(idx, 5123, "SCALAR"), "mode": 4}
        if m.get("material") is not None:
            prim["material"] = m["material"]
        out_meshes.append({"primitives": [prim]})
    if len(blob) % 4:
        blob.extend(b"\x00" * (4 - len(blob) % 4))
    gltf: dict = {
        "asset": {"version": "2.0", "extras": {"forma_yup": forma_yup}},
        "meshes": out_meshes,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if nodes is not None:
        gltf["nodes"] = nodes
    if scenes is not None:
        gltf["scenes"] = scenes
        if scene is not None:
            gltf["scene"] = scene
    if materials is not None:
        gltf["materials"] = materials
    return _pack_glb(gltf, bytes(blob))


def _decode_ego(data: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g, b = B.parse_glb_bytes(data)
    pr = g["meshes"][0]["primitives"][0]
    v = B._read_accessor(g, b, pr["attributes"]["POSITION"]).astype(np.float64)
    n = B._read_accessor(g, b, pr["attributes"]["NORMAL"]).astype(np.float64)
    c = B._read_accessor(g, b, pr["attributes"]["COLOR_0"]).astype(np.float64)
    f = B._read_accessor(g, b, pr["indices"]).reshape(-1, 3).astype(np.int64)
    return v, n, c, f


_TRI_YUP = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
_TRI_N_YUP = np.array([[0.0, 0.0, 1.0]] * 3, dtype=np.float32)
_TRI_IDX = np.array([0, 1, 2], dtype=np.uint16)


def _tri_mesh(**kw) -> dict:
    d = {"verts": _TRI_YUP, "normals": _TRI_N_YUP, "indices": _TRI_IDX}
    d.update(kw)
    return d


def _lamp_car_meshes() -> tuple[list[dict], list[dict]]:
    """Forma-style Y-up multi-part car proxy: body + red tail lamps at +Z_gltf, white head lamps at -Z_gltf."""
    body = {
        "verts": np.array(
            [[-0.9, 0.0, -2.2], [0.9, 0.0, -2.2], [0.9, 0.0, 2.2], [-0.9, 0.0, 2.2],
             [-0.9, 1.4, -2.2], [0.9, 1.4, -2.2], [0.9, 1.4, 2.2], [-0.9, 1.4, 2.2]],
            dtype=np.float32,
        ),
        "indices": np.array([0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6, 0, 4, 5, 0, 5, 1, 3, 2, 6, 3, 6, 7], dtype=np.uint16),
        "material": 0,
    }
    tail = {"verts": np.array([[-0.6, 0.6, 2.25], [0.6, 0.6, 2.25], [0.0, 0.9, 2.25]], np.float32),
            "normals": np.array([[0, 0, 1]] * 3, np.float32), "indices": _TRI_IDX, "material": 1}
    head = {"verts": np.array([[-0.6, 0.6, -2.25], [0.0, 0.9, -2.25], [0.6, 0.6, -2.25]], np.float32),
            "normals": np.array([[0, 0, -1]] * 3, np.float32), "indices": _TRI_IDX, "material": 2}
    mats = [
        {"pbrMetallicRoughness": {"baseColorFactor": [0.2, 0.3, 0.6, 1.0]}},
        {"emissiveFactor": [0.9, 0.02, 0.02]},
        {"emissiveFactor": [0.9, 0.9, 0.85]},
    ]
    return [body, tail, head], mats


def _lamp_car_glb(nodes: list[dict] | None, scenes: list[dict] | None) -> bytes:
    meshes, mats = _lamp_car_meshes()
    return _pack_scene_glb(meshes, nodes, scenes=scenes, materials=mats)


def _expect_value_error(fn, needle: str = "") -> None:
    try:
        fn()
    except ValueError as e:
        assert needle.lower() in str(e).lower(), f"expected {needle!r} in {e!r}"
        return
    raise AssertionError(f"expected ValueError ({needle})")


def test_converter_yup_orientation_validated() -> None:
    """M09: converter output on a Forma-style multi-part Y-up scene must pass validate_ego_glb."""
    nodes = [{"mesh": 0}, {"mesh": 1}, {"mesh": 2, "translation": [0.0, 0.0, 0.0]}]
    raw = _lamp_car_glb(nodes, [{"nodes": [0, 1, 2]}])
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "car.glb"
        out.write_bytes(B.convert_forma_glb_bytes(raw))
        stats = B.validate_ego_glb(out)
        assert stats["tail_y_mean"] < -1.5 < 1.5 < stats["head_y_mean"], stats
        v, _n, c, _f = _decode_ego(out.read_bytes())
        lamp = c[:, 3] > 0.5
        red = lamp & (c[:, 0] > 2.0 * c[:, 1])
        head = lamp & ~red
        assert red.sum() == 3 and head.sum() == 3
        assert float(v[red, 1].max()) < 0.0 < float(v[head, 1].min()), "tail lamps at -Y, head lamps at +Y"
        # Same scene without a node graph (legacy mesh list) must agree.
        raw_list = _lamp_car_glb(None, None)
        out2 = Path(td) / "car_list.glb"
        out2.write_bytes(B.convert_forma_glb_bytes(raw_list))
        B.validate_ego_glb(out2)
        # A flipped Y-up sign is a front/rear mirror and must be rejected by validate_ego_glb.
        v2 = v.copy()
        v2[:, 1] = -v2[:, 1]
        flipped = Path(td) / "flipped.glb"
        flipped.write_bytes(B.write_ego_glb_bytes(v2.astype(np.float32), _n.astype(np.float32), c.astype(np.float32), _f))
        _expect_value_error(lambda: B.validate_ego_glb(flipped), "lamp orientation")


def test_scene_node_instancing() -> None:
    """Blocker: every scene-graph instance is expanded with its world transform."""
    ident_nodes = [{"mesh": 0}]
    base_raw = _pack_scene_glb([_tri_mesh()], ident_nodes, scenes=[{"nodes": [0]}])
    v0, n0, _c0, f0 = _decode_ego(B.convert_forma_glb_bytes(base_raw))
    assert len(v0) == 3 and len(f0) == 1

    # translation: 2 instances of one mesh -> 6 verts; the translated copy is shifted by +dx in ego X.
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0}, {"mesh": 0, "translation": [3.0, 0.0, 0.0]}],
                          scenes=[{"nodes": [0, 1]}])
    v, _n, _c, f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 6 and len(f) == 2 and sorted(f.reshape(-1).tolist()) == list(range(6))
    d = np.sort(v[3:, 0]) - np.sort(v[:3, 0])
    assert np.allclose(d, 3.0, atol=1e-5), d

    # scale: non-uniform scale stretches the instance (x * 2 -> ego X span doubles).
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "scale": [2.0, 1.0, 1.0]}], scenes=[{"nodes": [0]}])
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert abs(float(np.ptp(v[:, 0])) - 2.0) < 1e-5, np.ptp(v[:, 0])

    # rotation: +90 deg about glTF +Y, quaternion (0, sin45, 0, cos45): (x, y, z) -> (z, y, -x).
    s2 = float(np.sqrt(0.5))
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "rotation": [0.0, s2, 0.0, s2]}], scenes=[{"nodes": [0]}])
    v, n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    # triangle spans x in [-0.5, 0.5], z = 0 -> after rotation spans z_gltf in [-0.5, 0.5] -> ego Y span 1.
    assert abs(float(np.ptp(v[:, 1])) - 1.0) < 1e-5 and float(np.ptp(v[:, 0])) < 1e-5, (np.ptp(v),)
    # normal +Z_gltf -> +X_gltf -> ego +X
    assert np.allclose(n, [[1.0, 0.0, 0.0]] * 3, atol=1e-5), n
    # opposite quaternion sign convention check: -90 deg about +Y maps normal +Z_gltf -> -X.
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "rotation": [0.0, -s2, 0.0, s2]}], scenes=[{"nodes": [0]}])
    _v, n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert np.allclose(n, [[-1.0, 0.0, 0.0]] * 3, atol=1e-5), n

    # matrix (column-major): scale x by 3 plus translation.
    m = np.diag([3.0, 1.0, 1.0, 1.0])
    m[0, 3] = 1.0
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "matrix": m.reshape(-1, order="F").tolist()}],
                          scenes=[{"nodes": [0]}])
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert abs(float(np.ptp(v[:, 0])) - 3.0) < 1e-5
    # column-major layout: translation lives in elements 12..14. Two instances, one untransformed and one
    # with a glTF +Z translation via matrix; the offset must land on ego -Y (recentring keeps the offset).
    mt = np.eye(4)
    mt[2, 3] = 1.5
    raw_a = _pack_scene_glb([_tri_mesh()], [{"mesh": 0}, {"mesh": 0, "matrix": mt.reshape(-1, order="F").tolist()}],
                            scenes=[{"nodes": [0, 1]}])
    va, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw_a))
    assert len(va) == 6
    assert np.allclose(va[3:, 0] - va[:3, 0], 0.0, atol=1e-5) and np.allclose(va[3:, 2] - va[:3, 2], 0.0, atol=1e-5)
    assert np.allclose(va[3:, 1] - va[:3, 1], -1.5, atol=1e-5), va[3:, 1] - va[:3, 1]
    # matrix with rotation (90 deg about glTF Y) must rotate, not transpose-rotate: normal +Z -> +X.
    mr = np.eye(4)
    mr[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
    raw_r = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "matrix": mr.reshape(-1, order="F").tolist()}],
                            scenes=[{"nodes": [0]}])
    _v, nr, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw_r))
    assert np.allclose(nr, [[1.0, 0.0, 0.0]] * 3, atol=1e-5), nr

    # negative-determinant scale mirrors the instance: winding must be flipped so CCW stays outward,
    # and normals follow the inverse-transpose; winding must agree with vertex normals.
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "scale": [-1.0, 1.0, 1.0]}], scenes=[{"nodes": [0]}])
    v, n, _c, f = _decode_ego(B.convert_forma_glb_bytes(raw))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert float(np.einsum("ij,ij->i", fn, n[f].mean(1)).min()) > 0.0, "negative-det instance has flipped winding"
    assert np.allclose(n, n0, atol=1e-5), n  # mirror in X leaves a +Z_gltf normal unchanged
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "scale": [1.0, 1.0, -1.0]}], scenes=[{"nodes": [0]}])
    v, n, _c, f = _decode_ego(B.convert_forma_glb_bytes(raw))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    assert float(np.einsum("ij,ij->i", fn, n[f].mean(1)).min()) > 0.0
    assert np.allclose(n, -n0, atol=1e-5), n

    # non-uniform scale: normals use inverse-transpose. Plane tilted in glTF x/y, scaled x by 4.
    tilt = {"verts": np.array([[0, 0, 0], [1, 1, 0], [0, 0, 1]], np.float32),
            "normals": np.array([[1, -1, 0]] * 3, np.float32) / np.float32(np.sqrt(2.0)), "indices": _TRI_IDX}
    raw = _pack_scene_glb([tilt], [{"mesh": 0, "scale": [4.0, 1.0, 1.0]}], scenes=[{"nodes": [0]}])
    v, n, _c, f = _decode_ego(B.convert_forma_glb_bytes(raw))
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])[0]
    fn /= np.linalg.norm(fn)
    assert abs(float(fn @ n[0])) > 1.0 - 1e-5, (fn, n[0])
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)

    # singular scale (zero axis) must not crash or produce NaN normals.
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "scale": [1.0, 0.0, 1.0]}], scenes=[{"nodes": [0]}])
    _v, n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert np.isfinite(n).all()

    # child hierarchy: world = parent @ local. Parent translated, child translated + rotated.
    raw = _pack_scene_glb(
        [_tri_mesh()],
        [{"translation": [0.0, 0.0, 5.0], "children": [1]},
         {"mesh": 0, "translation": [2.0, 0.0, 0.0], "scale": [1.0, 1.0, 1.0]}],
        scenes=[{"nodes": [0]}],
    )
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 3
    # glTF +Z 5 -> ego -Y 5 (recentred), child +X 2 -> ego X. Compare to parent-less reference.
    ref = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "translation": [2.0, 0.0, 5.0]}], scenes=[{"nodes": [0]}])
    vr, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(ref))
    assert np.allclose(v, vr, atol=1e-5)
    raw = _pack_scene_glb(
        [_tri_mesh()],
        [{"rotation": [0.0, s2, 0.0, s2], "children": [1]}, {"mesh": 0, "translation": [1.0, 0.0, 0.0]}],
        scenes=[{"nodes": [0]}],
    )
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    # child offset +X rotated +90 about Y -> -Z_gltf -> ego +Y. Reference: translate [0,0,-1].
    ref = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "translation": [0.0, 0.0, -1.0],
                                          "rotation": [0.0, s2, 0.0, s2]}], scenes=[{"nodes": [0]}])
    vr, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(ref))
    assert np.allclose(v, vr, atol=1e-5), (v, vr)
    # composition order parent @ local, checked by RELATIVE offset (recentring removes absolute shifts):
    # anchor instance at the origin + parent(+90 deg Y) with a child translated +1 X.
    raw = _pack_scene_glb(
        [_tri_mesh()],
        [{"mesh": 0}, {"rotation": [0.0, s2, 0.0, s2], "children": [2]}, {"mesh": 0, "translation": [1.0, 0.0, 0.0]}],
        scenes=[{"nodes": [0, 1]}],
    )
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 6
    off = v[3:].mean(0) - v[:3].mean(0)
    # correct: child +X rotated by parent -> glTF -Z -> ego +Y by 1. reversed order leaves it at ego +X.
    assert np.allclose(off, [0.0, 1.0, 0.0], atol=1e-5), off
    # grandparent chain: root scale, child rotation, grandchild mesh with translation.
    raw = _pack_scene_glb(
        [_tri_mesh()],
        [{"scale": [2.0, 1.0, 1.0], "children": [1]},
         {"rotation": [0.0, s2, 0.0, s2], "children": [2]},
         {"mesh": 0, "translation": [0.0, 0.0, 1.0]}],
        scenes=[{"nodes": [0]}],
    )
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    # grandchild +Z -> child rotation +90Y: +Z maps to +X -> root scale x2 -> +2X ego.
    ref = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "translation": [2.0, 0.0, 0.0],
                                          "rotation": [0.0, s2, 0.0, s2]}], scenes=[{"nodes": [0]}])
    vr, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(ref))
    assert np.allclose(v, vr, atol=1e-5), (v, vr)

    # scenes absent: roots are nodes not referenced as children.
    raw = _pack_scene_glb([_tri_mesh()], [{"children": [1]}, {"mesh": 0}, {"mesh": 0, "translation": [4, 0, 0]}],
                          scenes=None)
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 6

    # nodes absent/empty: legacy mesh-list fallback.
    raw = _pack_scene_glb([_tri_mesh(), _tri_mesh()], [], scenes=None)
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 6

    # cycle rejection (self-cycle and 2-cycle), bad indices.
    _expect_value_error(lambda: B.convert_forma_glb_bytes(_pack_scene_glb(
        [_tri_mesh()], [{"mesh": 0, "children": [0]}], scenes=[{"nodes": [0]}])), "cycle")
    _expect_value_error(lambda: B.convert_forma_glb_bytes(_pack_scene_glb(
        [_tri_mesh()], [{"children": [1]}, {"mesh": 0, "children": [0]}], scenes=[{"nodes": [0]}])), "cycle")
    for bad_mesh in (7, -1, True, "0", 1.0):
        _expect_value_error(lambda bm=bad_mesh: B.convert_forma_glb_bytes(_pack_scene_glb(
            [_tri_mesh()], [{"mesh": bm}], scenes=[{"nodes": [0]}])), "mesh index")
    _expect_value_error(lambda: B.convert_forma_glb_bytes(_pack_scene_glb(
        [_tri_mesh()], [{"mesh": 0, "children": [5]}], scenes=[{"nodes": [0]}])), "child index")
    _expect_value_error(lambda: B.convert_forma_glb_bytes(_pack_scene_glb(
        [_tri_mesh()], [{"mesh": 0}], scenes=[{"nodes": [3]}])), "root")
    _expect_value_error(lambda: B.convert_forma_glb_bytes(_pack_scene_glb(
        [_tri_mesh()], [{"mesh": 0, "rotation": [0.0, 0.0, 0.0, 0.0]}], scenes=[{"nodes": [0]}])), "quaternion")


def test_scene_vertical_translation() -> None:
    """A09: glTF +Y node translation becomes ego +Z."""
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0}, {"mesh": 0, "translation": [0.0, 3.0, 0.0]}],
                          scenes=[{"nodes": [0, 1]}])
    v, _n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 6
    offset = v[3:] - v[:3]
    assert np.allclose(offset, [[0.0, 0.0, 3.0]] * 3, atol=1e-5), offset
    assert abs(float(v[:, 2].min())) < 1e-5


def test_scene_rotation_with_nonuniform_scale() -> None:
    """A02: one node applies scale first, then rotation (T @ R @ S)."""
    s2 = float(np.sqrt(0.5))
    node = {"mesh": 0, "translation": [1.0, 2.0, 3.0], "rotation": [0.0, s2, 0.0, s2],
            "scale": [2.0, 1.0, 1.0]}
    raw = _pack_scene_glb([_tri_mesh()], [node], scenes=[{"nodes": [0]}])
    v, n, _c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    # _TRI_YUP half-width in glTF X is 0.5; scaled by 2 then rotated onto ego Y -> half-width 1.0.
    # T @ S @ R would leave the ego-Y half-width at 0.5.
    half = 0.5 * float(np.ptp(v[:, 1]))
    assert abs(half - 1.0) < 1e-5, v
    assert float(np.ptp(v[:, 0])) < 1e-5, v
    assert abs(float(np.ptp(v[:, 2])) - 1.0) < 1e-5, v
    assert np.allclose(n, [[1.0, 0.0, 0.0]] * 3, atol=1e-5), n


def test_scene_rejects_negative_indices() -> None:
    """A04/A05: -1 would wrap to a different valid node in Python; it must still be rejected."""
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "children": [-1]}, {"mesh": 0}],
                          scenes=[{"nodes": [0]}])
    _expect_value_error(lambda: B.convert_forma_glb_bytes(raw), "child index out of range")
    raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0}, {"mesh": 0}], scenes=[{"nodes": [-1]}])
    _expect_value_error(lambda: B.convert_forma_glb_bytes(raw), "root node index out of range")


def test_scene_nonzero_default_scene() -> None:
    """A06: only the scene named by glTF "scene" is converted."""
    nodes = [
        {"mesh": 0, "scale": [5.0, 1.0, 1.0]},
        {"mesh": 0, "translation": [0.0, 0.0, 0.0]},
        {"mesh": 0, "translation": [3.0, 0.0, 0.0]},
    ]
    scenes = [{"nodes": [0]}, {"nodes": [1, 2]}]
    raw = _pack_scene_glb([_tri_mesh()], nodes, scenes=scenes, scene=1)
    v, _n, _c, f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert len(v) == 6 and len(f) == 2, (len(v), len(f))
    assert np.allclose(np.ptp(v[:3, 0]), 1.0, atol=1e-5), v
    assert np.allclose(np.ptp(v[3:, 0]), 1.0, atol=1e-5), v
    assert np.allclose(v[3:, 0] - v[:3, 0], 3.0, atol=1e-5), v
    assert abs(float(np.ptp(v[:, 0])) - 4.0) < 1e-5, v
    # scene 0 of the same asset converts to its own single wide triangle
    raw0 = _pack_scene_glb([_tri_mesh()], nodes, scenes=scenes, scene=0)
    v0, _n, _c, f0 = _decode_ego(B.convert_forma_glb_bytes(raw0))
    assert len(v0) == 3 and len(f0) == 1
    assert abs(float(np.ptp(v0[:, 0])) - 5.0) < 1e-5, v0


def test_scene_nonunit_quaternion_normalized() -> None:
    """A01: a nonzero quaternion of length 2 behaves like the equivalent unit quaternion."""
    s2 = float(np.sqrt(0.5))
    unit = [0.0, s2, 0.0, s2]
    outs = []
    for q in (unit, [2.0 * x for x in unit]):
        raw = _pack_scene_glb([_tri_mesh()], [{"mesh": 0, "rotation": q}], scenes=[{"nodes": [0]}])
        outs.append(_decode_ego(B.convert_forma_glb_bytes(raw)))
    (vu, nu, _cu, fu), (vq, nq, _cq, fq) = outs
    assert np.allclose(vq, vu, atol=1e-5), (vq, vu)
    assert np.allclose(nq, nu, atol=1e-5), (nq, nu)
    assert np.array_equal(fq, fu)
    assert abs(float(np.ptp(vq[:, 1])) - 1.0) < 1e-5, vq
    assert not np.isclose(float(np.ptp(vq[:, 1])), 3.0)
    assert float(np.ptp(vq[:, 0])) < 1e-5, vq


def _ortho_cam(kind: str, w: int = 240, h: int = 240):
    """Near-orthographic pinhole views (camera far away, narrow fov) built directly as CameraPose."""
    from python.viz.reality_view_c import CameraPose

    views = {
        # kind: (pos, right, up, fwd)
        "right": ((60.0, 0.0, 0.7), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
        "left": ((-60.0, 0.0, 0.7), (0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        "top": ((0.0, 0.0, 60.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
        "front": ((0.0, 60.0, 0.7), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
        "rear": ((0.0, -60.0, 0.7), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    }
    pos, right, up, fwd = views[kind]
    f = 0.5 * h / np.tan(np.deg2rad(3.0))
    return CameraPose(cam_id="ortho_" + kind, pos=pos, right=right, up=up, fwd=fwd, width=w, height=h,
                      fx=f, fy=f, cx=w / 2.0, cy=h / 2.0, near_m=0.05, far_m=1000.0)


def _committed_arrays():
    return _decode_ego(E.FORMA_EGO_GLB.read_bytes())


def test_committed_scene_instances_and_symmetry() -> None:
    """Blocker: committed GLB must contain the full expanded Forma scene (both sides complete)."""
    v, n, c, f = _committed_arrays()
    assert len(v) >= 2000 and len(f) >= 1800, (len(v), len(f))
    low = v[:, 2] < 0.68
    right = int((low & (v[:, 0] > 0.3)).sum())
    left = int((low & (v[:, 0] < -0.3)).sum())
    assert right > 500 and left > 500, (right, left)
    assert abs(right - left) <= 0.05 * max(right, left), (right, left)
    # wheels at front and rear on BOTH sides: low outer verts in each quadrant
    for sx in (-1, 1):
        for sy in (-1, 1):
            q = low & (np.sign(v[:, 0]) == sx) & (np.abs(v[:, 0]) > 0.6) & (np.sign(v[:, 1]) == sy)
            assert int(q.sum()) > 100, (sx, sy, int(q.sum()))
    # both mirrors: upper outer verts (|x| > 0.85, 0.8 < z < 1.2) on both sides
    for sx in (-1, 1):
        mm = (np.sign(v[:, 0]) == sx) & (np.abs(v[:, 0]) > 0.85) & (v[:, 2] > 0.8) & (v[:, 2] < 1.2)
        assert int(mm.sum()) > 5, (sx, int(mm.sum()))
    # winding agrees with vertex normals on (almost) every face
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    agree = float((np.einsum("ij,ij->i", fn, n[f].mean(1)) > 0).mean())
    assert agree > 0.99, agree

    m = E.load_ego_mesh(asset="forma")
    assert m is not None
    masks = {}
    for kind in ("right", "left", "top", "front", "rear"):
        _rgb, alpha = E.render_ego_layer(m, _ortho_cam(kind), supersample=1)
        masks[kind] = alpha > 0.5
        assert masks[kind].mean() > 0.02, (kind, masks[kind].mean())
    for a_kind, b_kind in (("right", "left"), ("top", "top"), ("front", "front"), ("rear", "rear")):
        a = masks[a_kind]
        b = masks[b_kind][:, ::-1]
        iou = float((a & b).sum()) / float(max((a | b).sum(), 1))
        assert iou > 0.97, f"{a_kind}/{b_kind} mirror IoU {iou:.4f}"
    # side views show two wheel arches/wheels: the silhouette bottom is not a single flat slab.
    side = masks["right"]
    cols = np.nonzero(side.any(0))[0]
    bottoms = np.array([np.nonzero(side[:, x])[0].max() for x in cols])
    assert bottoms.max() - bottoms.min() >= 3, "side silhouette should dip at the wheels"


def test_builder_emissive_linear_to_srgb() -> None:
    """M19: builder emissive branch converts linear -> sRGB."""
    lin = [0.5, 0.214041, 0.05]
    rgba = B._material_rgba({"materials": [{"emissiveFactor": lin}]}, 0)
    want = B.linear_to_srgb(np.array(lin))
    assert np.allclose(rgba[:3], want, atol=1e-4), (rgba, want)
    assert np.allclose(want, [0.7354, 0.5, 0.249], atol=2e-3), want
    assert not np.allclose(rgba[:3], lin, atol=1e-2)
    assert float(rgba[3]) == 1.0
    raw = _pack_scene_glb([_tri_mesh(material=0)], [{"mesh": 0}], scenes=[{"nodes": [0]}],
                          materials=[{"emissiveFactor": lin}])
    _v, _n, c, _f = _decode_ego(B.convert_forma_glb_bytes(raw))
    assert np.allclose(c[:, :3], want, atol=1e-4), c
    assert np.allclose(c[:, 3], 1.0)


_STUB = r'''
import sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
out.write_bytes(Path(a[-1]).read_bytes())
'''


def test_builder_atomic_write_and_cleanup() -> None:
    """M12: build_from_forma writes a same-directory temp file, validates it, then os.replace()s it."""
    import os

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        stub = tdp / "stub_forma.py"
        stub.write_text(_STUB, encoding="utf-8")
        good_src = tdp / "good.glb"
        nodes = [{"mesh": 0}, {"mesh": 1}, {"mesh": 2}]
        good_src.write_bytes(_lamp_car_glb(nodes, [{"nodes": [0, 1, 2]}]))
        outdir = tdp / "assets"
        outdir.mkdir()
        out = outdir / "ego.glb"
        calls: list[tuple[Path, Path]] = []
        real_replace = os.replace

        def spy(src, dst, *a, **k):
            calls.append((Path(src), Path(dst)))
            return real_replace(src, dst, *a, **k)

        B.os.replace = spy
        try:
            stats = B.build_from_forma(good_src, out, forma_cmd=[sys.executable, str(stub)])
        finally:
            B.os.replace = real_replace
        assert stats["verts"] > 0 and out.is_file()
        assert len(calls) == 1, calls
        tmp, dst = calls[0]
        assert tmp.parent == out.parent and tmp != out and dst == out, calls
        assert not list(outdir.glob(".*.tmp.*"))

        # failure during validation: stub emits a GLB with no lamps -> existing out untouched, no temp left
        before = out.read_bytes()
        bad_src = tdp / "nolamps.glb"
        bad_src.write_bytes(_pack_scene_glb([_tri_mesh()], [{"mesh": 0}], scenes=[{"nodes": [0]}]))
        try:
            B.build_from_forma(bad_src, out, forma_cmd=[sys.executable, str(stub)])
        except ValueError:
            pass
        else:
            raise AssertionError("lamp-less build must fail validation")
        assert out.read_bytes() == before, "failed build must leave existing --out untouched"
        leftovers = [p.name for p in outdir.iterdir() if p.name != out.name]
        assert leftovers == [], leftovers


def test_validate_rejects_ungrounded_uncentered_lampless() -> None:
    """M13: validate_ego_glb enforces z=0 grounding, X/Y centering, and lamp presence."""
    v, n, c, f = _committed_arrays()
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        B.validate_ego_glb(E.FORMA_EGO_GLB)
        p = tdp / "shift_z.glb"
        vz = v.copy()
        vz[:, 2] += 0.05
        p.write_bytes(B.write_ego_glb_bytes(vz.astype(np.float32), n.astype(np.float32), c.astype(np.float32), f))
        _expect_value_error(lambda: B.validate_ego_glb(p), "z=0")
        p = tdp / "shift_x.glb"
        vx = v.copy()
        vx[:, 0] += 0.05
        p.write_bytes(B.write_ego_glb_bytes(vx.astype(np.float32), n.astype(np.float32), c.astype(np.float32), f))
        _expect_value_error(lambda: B.validate_ego_glb(p), "centered")
        p = tdp / "shift_y.glb"
        vy = v.copy()
        vy[:, 1] -= 0.05
        p.write_bytes(B.write_ego_glb_bytes(vy.astype(np.float32), n.astype(np.float32), c.astype(np.float32), f))
        _expect_value_error(lambda: B.validate_ego_glb(p), "centered")
        p = tdp / "nolamps.glb"
        cn = c.copy()
        cn[:, 3] = 0.0
        p.write_bytes(B.write_ego_glb_bytes(v.astype(np.float32), n.astype(np.float32), cn.astype(np.float32), f))
        _expect_value_error(lambda: B.validate_ego_glb(p), "lamps")


def test_builder_npx_command() -> None:
    """M15: default forma-3d invocation is npx -y forma-3d eval --scene ... --strict --out ..."""
    seen: list[list[str]] = []

    class _R:
        returncode = 3
        stderr = "stub"
        stdout = ""

    def fake_run(cmd, *a, **k):
        seen.append([str(x) for x in cmd])
        return _R()

    real = B.subprocess.run
    B.subprocess.run = fake_run
    try:
        with tempfile.TemporaryDirectory() as td:
            try:
                B.build_from_forma(B.DEFAULT_SRC, Path(td) / "o.glb")
            except RuntimeError:
                pass
            else:
                raise AssertionError("stubbed forma failure must raise")
    finally:
        B.subprocess.run = real
    assert len(seen) == 1, seen
    cmd = seen[0]
    assert Path(cmd[0]).name.lower().startswith("npx"), cmd
    assert "-y" in cmd and "forma-3d" in cmd and cmd.index("-y") < cmd.index("forma-3d"), cmd
    assert cmd[cmd.index("forma-3d") + 1] == "eval", cmd
    for flag in ("--scene", "--strict", "--out"):
        assert flag in cmd, (flag, cmd)
    assert cmd.index("--out") > cmd.index("--strict") > cmd.index("--scene"), cmd


def _wire_px(path: Path) -> int:
    import cv2

    img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return int((img == np.array(E.WIRE_RGB, np.uint8)).all(axis=2).sum())


def test_preview_ego_fallback_end_to_end() -> None:
    """M16/M17: rv_far_preview.main draws the wire box when no mesh loads, and forma falls back to default."""
    import test_rv_far_preview as TF
    import rv_far_preview as P

    base = ["--start", "2", "--frames", "1", "--width", "640", "--height", "360", "--legacy"]  # 640x360: at 160x90 the HUD covers the ego wire box
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        clip = TF.build_clip(tdp)

        def run(tag: str, sel: str) -> tuple[int, bytes]:
            out = tdp / tag
            P.main(["--clip", str(clip), "--out", str(out), *base, "--ego-mesh", sel])
            fp = out / "frames" / "0000.png"
            assert fp.is_file(), tag
            return _wire_px(fp), fp.read_bytes()

        forma_wire, forma_png = run("forma", "forma")
        default_wire, default_png = run("default", "default")
        box_wire, _ = run("box", "box")
        assert forma_wire == 0 and default_wire == 0
        assert box_wire > 20, f"--ego-mesh box must draw the wire box, got {box_wire} WIRE_RGB px"
        assert forma_png != default_png, "forma asset should render differently from the default mesh"

        miss = tdp / "missing.glb"
        old_forma, old_default = E.FORMA_EGO_GLB, E.DEFAULT_GLB
        try:
            E.FORMA_EGO_GLB = miss
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w, png = run("forma_missing", "forma")
                assert w == 0 and png == default_png, "missing forma asset must fall back to DEFAULT_GLB"
                w, png = run("blank", "")
                assert w == 0 and png == default_png, "blank --ego-mesh must follow the forma fallback chain"
                E.DEFAULT_GLB = tdp / "missing_default.glb"
                w, _ = run("both_missing", "forma")
                assert w > 20, f"both assets missing must draw the wire box, got {w}"
                E.FORMA_EGO_GLB = old_forma
                w, _ = run("default_missing", "default")
                assert w > 20, f"missing default asset must draw the wire box, got {w}"
        finally:
            E.FORMA_EGO_GLB, E.DEFAULT_GLB = old_forma, old_default


def test_text_files_ascii_and_license_wording() -> None:
    files = [
        ROOT / "cpp" / "viz" / "tools" / "build_forma_ego_glb.py",
        ROOT / "cpp" / "viz" / "tools" / "gvd_ego_car.forma",
        ROOT / "docs" / "forma_ego_car.md",
        ROOT / "scripts" / "test_forma_ego_glb.py",
        ROOT / "python" / "viz" / "rv_ego_model.py",
        ROOT / "scripts" / "rv_far_preview.py",
    ]
    for p in files:
        data = p.read_bytes()
        bad = [i for i, b in enumerate(data) if b > 127]
        assert not bad, f"non-ASCII byte in {p} at offsets {bad[:5]}"
    for p in files[:3]:
        txt = p.read_text(encoding="ascii")
        assert not re.search(r"\bMIT\b", txt), f"stale MIT license claim in {p}"
        assert "repository license" in txt, p

def main() -> None:
    test_forma_asset_contract()
    test_forma_render_check()
    test_selector_and_fallback()
    test_pbr_material_fallback_and_properties()
    test_converter_roundtrip_and_fuzz()
    test_license_and_boundaries()
    test_rv_far_preview_ego_mesh_cli()
    test_converter_yup_orientation_validated()
    test_scene_node_instancing()
    test_scene_vertical_translation()
    test_scene_rotation_with_nonuniform_scale()
    test_scene_rejects_negative_indices()
    test_scene_nonzero_default_scene()
    test_scene_nonunit_quaternion_normalized()
    test_committed_scene_instances_and_symmetry()
    test_builder_emissive_linear_to_srgb()
    test_builder_atomic_write_and_cleanup()
    test_validate_rejects_ungrounded_uncentered_lampless()
    test_builder_npx_command()
    test_preview_ego_fallback_end_to_end()
    test_text_files_ascii_and_license_wording()
    print("test_forma_ego_glb: OK")


if __name__ == "__main__":
    main()
