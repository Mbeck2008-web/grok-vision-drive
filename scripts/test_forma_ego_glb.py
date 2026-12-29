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


def main() -> None:
    test_forma_asset_contract()
    test_forma_render_check()
    test_selector_and_fallback()
    test_pbr_material_fallback_and_properties()
    test_converter_roundtrip_and_fuzz()
    test_license_and_boundaries()
    test_rv_far_preview_ego_mesh_cli()
    print("test_forma_ego_glb: OK")


if __name__ == "__main__":
    main()
