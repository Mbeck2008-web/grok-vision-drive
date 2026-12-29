#!/usr/bin/env python3
"""Build cpp/viz/assets/gvd_ego_car.glb from cpp/viz/tools/gvd_ego_car.forma via forma-3d.

Licensing boundary:
- ``forma-3d`` is an external GPL-3.0-or-later CLI tool invoked out-of-process via ``npx -y forma-3d``.
- No GPL source code, npm packages, or WASM binaries are vendored into this repository.
- Both ``cpp/viz/tools/gvd_ego_car.forma`` and the resulting mesh ``cpp/viz/assets/gvd_ego_car.glb``
  are original GVD assets under the repository license.

Output contract (matches ``python/viz/rv_ego_model.py`` and ``cpp/viz/src/renderer.cpp``):
- Uncompressed glTF 2.0 GLB (no Draco), single mesh, uint32 triangle-list indices.
- Attributes: ``POSITION`` (VEC3 float32), ``NORMAL`` (VEC3 float32), ``COLOR_0`` (VEC4 float32).
- Coordinate frame: GVD ego frame (+X right, +Y forward, +Z up, x/y centred at 0, wheels on z = 0).
- ``COLOR_0``: sRGB in [0, 1]; alpha = 1.0 for unshaded emissive lamps, 0.0 for shaded surfaces.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
DEFAULT_SRC = TOOLS_DIR / "gvd_ego_car.forma"
DEFAULT_OUT = TOOLS_DIR.parent / "assets" / "gvd_ego_car.glb"

MAX_GLB_BYTES = 5 * 1024 * 1024
MAX_TRIANGLES = 50_000
_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    """Convert linear RGB float values in [0, 1] to sRGB in [0, 1]."""
    c = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    out = np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 0.0031308), 1.0 / 2.4) - 0.055)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def parse_glb_bytes(data: bytes) -> tuple[dict[str, Any], bytes]:
    """Parse a binary glTF 2.0 (GLB) buffer into (json_dict, bin_bytes)."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a valid GLB header")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or total_len > len(data):
        raise ValueError("unsupported or truncated GLB v2 container")
    off = 12
    chunks: dict[str, bytes] = {}
    while off + 8 <= total_len:
        clen, ctype = struct.unpack_from("<I4s", data, off)
        if off + 8 + clen > total_len:
            raise ValueError("GLB chunk extends past declared length")
        key = ctype.rstrip(b"\x00 ").decode("ascii", "replace")
        chunks[key] = bytes(data[off + 8 : off + 8 + clen])
        off += 8 + clen
    if "JSON" not in chunks or "BIN" not in chunks:
        raise ValueError("GLB requires both JSON and BIN chunks")
    gltf = json.loads(chunks["JSON"])
    if not isinstance(gltf, dict):
        raise ValueError("GLB JSON chunk must be an object")
    return gltf, chunks["BIN"]


def _read_accessor(gltf: dict[str, Any], blob: bytes, idx: int) -> np.ndarray:
    if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= len(gltf.get("accessors", [])):
        raise ValueError(f"accessor index out of range: {idx!r}")
    acc = gltf["accessors"][idx]
    bvs = gltf.get("bufferViews", [])
    bv_idx = acc["bufferView"]
    if not isinstance(bv_idx, int) or isinstance(bv_idx, bool) or bv_idx < 0 or bv_idx >= len(bvs):
        raise ValueError(f"bufferView index out of range: {bv_idx!r}")
    view = bvs[bv_idx]
    if "sparse" in acc or "byteStride" in view:
        raise ValueError("sparse or strided accessors are not supported")
    ncomp = _NCOMP[acc["type"]]
    dtype = np.dtype(_COMP[acc["componentType"]])
    off = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    count = int(acc["count"])
    if off < 0 or count < 0 or off + count * ncomp * dtype.itemsize > len(blob):
        raise ValueError("accessor runs outside BIN chunk")
    arr = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=off).reshape(count, ncomp)
    return arr.copy()


def _material_rgba(gltf: dict[str, Any], mat_idx: Any) -> np.ndarray:
    """Resolve a glTF PBR material into sRGB (r, g, b, lamp_alpha)."""
    default = np.array([0.8, 0.8, 0.82, 0.0], dtype=np.float32)
    mats = gltf.get("materials")
    if not isinstance(mats, list) or not isinstance(mat_idx, int) or isinstance(mat_idx, bool):
        return default
    if mat_idx < 0 or mat_idx >= len(mats) or not isinstance(mats[mat_idx], dict):
        return default
    mat = mats[mat_idx]
    pbr = mat.get("pbrMetallicRoughness") if isinstance(mat.get("pbrMetallicRoughness"), dict) else {}
    bcf = pbr.get("baseColorFactor")
    em = mat.get("emissiveFactor")
    em_arr = None
    if isinstance(em, list) and len(em) >= 3:
        em_try = np.asarray(em[:3], dtype=np.float64)
        if np.all(np.isfinite(em_try)) and float(em_try.max()) > 0.2:
            em_arr = em_try
    if em_arr is not None:
        rgb = linear_to_srgb(em_arr)
        return np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=np.float32)
    if isinstance(bcf, list) and len(bcf) >= 3:
        bc_try = np.asarray(bcf[:3], dtype=np.float64)
        if np.all(np.isfinite(bc_try)):
            rgb = linear_to_srgb(bc_try)
            return np.array([rgb[0], rgb[1], rgb[2], 0.0], dtype=np.float32)
    return default


def write_ego_glb_bytes(
    verts: np.ndarray,
    normals: np.ndarray,
    colors: np.ndarray,
    indices: np.ndarray,
    name: str = "gvd_ego_car",
) -> bytes:
    """Serialize one uncompressed GVD ego-frame GLB with POSITION/NORMAL/COLOR_0 and uint32 indices."""
    v = np.asarray(verts, dtype=np.float32)
    n = np.asarray(normals, dtype=np.float32)
    c = np.asarray(colors, dtype=np.float32)
    idx = np.asarray(indices, dtype=np.uint32).reshape(-1)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ValueError("verts must be non-empty (N, 3)")
    if n.shape != v.shape or c.shape != (len(v), 4):
        raise ValueError("normals/colors shape mismatch")
    if idx.size == 0 or idx.size % 3 != 0 or int(idx.max()) >= len(v):
        raise ValueError("invalid triangle indices")
    if not (np.isfinite(v).all() and np.isfinite(n).all() and np.isfinite(c).all()):
        raise ValueError("non-finite mesh attributes")

    parts = [idx.tobytes(), v.tobytes(), n.tobytes(), c.tobytes()]
    blob = bytearray()
    views = []
    for part in parts:
        if len(blob) % 4:
            blob.extend(b"\x00" * (4 - len(blob) % 4))
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(part)})
        blob.extend(part)
    if len(blob) % 4:
        blob.extend(b"\x00" * (4 - len(blob) % 4))

    accessors = [
        {
            "bufferView": 0,
            "componentType": 5125,
            "count": int(idx.size),
            "type": "SCALAR",
            "min": [int(idx.min())],
            "max": [int(idx.max())],
        },
        {
            "bufferView": 1,
            "componentType": 5126,
            "count": int(len(v)),
            "type": "VEC3",
            "min": v.min(axis=0).tolist(),
            "max": v.max(axis=0).tolist(),
        },
        {"bufferView": 2, "componentType": 5126, "count": int(len(n)), "type": "VEC3"},
        {"bufferView": 3, "componentType": 5126, "count": int(len(c)), "type": "VEC4"},
    ]
    gltf = {
        "asset": {"version": "2.0", "generator": "gvd build_forma_ego_glb"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"name": name, "mesh": 0}],
        "meshes": [
            {
                "name": name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 1, "NORMAL": 2, "COLOR_0": 3},
                        "indices": 0,
                        "mode": 4,
                    }
                ],
            }
        ],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    if len(json_bytes) % 4:
        json_bytes += b" " * (4 - len(json_bytes) % 4)
    total_len = 12 + 8 + len(json_bytes) + 8 + len(blob)
    out = bytearray()
    out += struct.pack("<III", 0x46546C67, 2, total_len)
    out += struct.pack("<I4s", len(json_bytes), b"JSON")
    out += json_bytes
    out += struct.pack("<I4s", len(blob), b"BIN\x00")
    out += blob
    return bytes(out)


def _is_index(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _finite_vec(val: Any, n: int, what: str) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != n:
        raise ValueError(f"node {what} must be a list of {n} numbers")
    try:
        arr = np.asarray(val, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"node {what} must be numeric") from e
    if arr.shape != (n,) or not np.isfinite(arr).all():
        raise ValueError(f"node {what} must be {n} finite numbers")
    return arr


def _quat_to_mat3(q: np.ndarray) -> np.ndarray:
    """Rotation matrix for a glTF quaternion (x, y, z, w); normalized first."""
    nq = float(np.linalg.norm(q))
    if not np.isfinite(nq) or nq < 1e-12:
        raise ValueError("node rotation quaternion has zero length")
    x, y, z, w = (q / nq).tolist()
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    """Local 4x4 transform of a glTF node: ``matrix`` (column-major) or T @ R @ S."""
    if "matrix" in node:
        m = _finite_vec(node["matrix"], 16, "matrix")
        return m.reshape(4, 4, order="F").copy()
    t = _finite_vec(node.get("translation", [0.0, 0.0, 0.0]), 3, "translation")
    q = _finite_vec(node.get("rotation", [0.0, 0.0, 0.0, 1.0]), 4, "rotation")
    sc = _finite_vec(node.get("scale", [1.0, 1.0, 1.0]), 3, "scale")
    local = np.eye(4, dtype=np.float64)
    local[:3, :3] = _quat_to_mat3(q) @ np.diag(sc)
    local[:3, 3] = t
    return local


def _scene_mesh_instances(gltf: dict[str, Any], meshes: list[Any]) -> list[tuple[int, np.ndarray]]:
    """Expand the active glTF scene graph into (mesh_index, world_4x4) instances.

    Walks ``scenes[scene].nodes`` depth-first (``children`` hierarchy, world = parent @ local).
    Without ``scenes`` the roots are the nodes not referenced as children. Only when ``nodes`` is
    absent or empty does it fall back to one identity instance per mesh (legacy mesh-list GLBs).
    Cycles and invalid indices raise ValueError.
    """
    nodes = gltf.get("nodes")
    if nodes is not None and not isinstance(nodes, list):
        raise ValueError("glTF nodes must be a list")
    if not nodes:
        return [(i, np.eye(4, dtype=np.float64)) for i in range(len(meshes))]

    def _children(node: dict[str, Any]) -> list[int]:
        ch = node.get("children", [])
        if ch is None:
            return []
        if not isinstance(ch, list):
            raise ValueError("node children must be a list")
        for c in ch:
            if not _is_index(c) or c < 0 or c >= len(nodes):
                raise ValueError(f"node child index out of range: {c!r}")
        return list(ch)

    scenes = gltf.get("scenes")
    if isinstance(scenes, list) and scenes:
        si = gltf.get("scene", 0)
        if not _is_index(si) or si < 0 or si >= len(scenes) or not isinstance(scenes[si], dict):
            raise ValueError(f"invalid default scene index: {si!r}")
        roots = scenes[si].get("nodes", []) or []
        if not isinstance(roots, list):
            raise ValueError("scene nodes must be a list")
        for r in roots:
            if not _is_index(r) or r < 0 or r >= len(nodes):
                raise ValueError(f"scene root node index out of range: {r!r}")
    else:
        referenced: set[int] = set()
        for nd in nodes:
            if isinstance(nd, dict):
                referenced.update(_children(nd))
        roots = [i for i in range(len(nodes)) if i not in referenced]

    out: list[tuple[int, np.ndarray]] = []
    on_path: set[int] = set()

    def _visit(i: int, parent: np.ndarray) -> None:
        if i in on_path:
            raise ValueError(f"cycle in glTF node hierarchy at node {i}")
        node = nodes[i]
        if not isinstance(node, dict):
            raise ValueError("glTF node must be an object")
        world = parent @ _node_local_matrix(node)
        if not np.isfinite(world).all():
            raise ValueError("non-finite node world transform")
        if "mesh" in node and node["mesh"] is not None:
            mi = node["mesh"]
            if not _is_index(mi) or mi < 0 or mi >= len(meshes):
                raise ValueError(f"node mesh index out of range: {mi!r}")
            out.append((mi, world))
        on_path.add(i)
        for c in _children(node):
            _visit(c, world)
        on_path.discard(i)

    for r in roots:
        _visit(r, np.eye(4, dtype=np.float64))
    return out


def _transform_normals(n: np.ndarray, lin: np.ndarray) -> np.ndarray:
    """Apply the inverse-transpose of a 3x3 linear transform to row normals (singular-safe)."""
    det = float(np.linalg.det(lin))
    scale = float(np.abs(lin).max()) if lin.size else 0.0
    if np.isfinite(det) and abs(det) > 1e-12 * max(scale, 1e-300) ** 3:
        nmat = np.linalg.inv(lin).T
    else:
        nmat = np.linalg.pinv(lin).T
    return n @ nmat.T


def convert_forma_glb_bytes(raw_glb: bytes, *, name: str = "gvd_ego_car") -> bytes:
    """Convert a forma-3d Y-up PBR GLB into GVD's ego-frame Z-up vertex-colored GLB."""
    gltf, blob = parse_glb_bytes(raw_glb)
    meshes = gltf.get("meshes")
    if not isinstance(meshes, list) or not meshes:
        raise ValueError("input GLB has no meshes")
    asset = gltf.get("asset") if isinstance(gltf.get("asset"), dict) else {}
    extras = asset.get("extras") if isinstance(asset.get("extras"), dict) else {}
    is_yup = bool(extras.get("forma_yup", True))

    verts_l: list[np.ndarray] = []
    norms_l: list[np.ndarray] = []
    cols_l: list[np.ndarray] = []
    faces_l: list[np.ndarray] = []
    base = 0

    for mesh_index, world in _scene_mesh_instances(gltf, meshes):
        mesh = meshes[mesh_index]
        if not isinstance(mesh, dict):
            raise ValueError("glTF mesh must be an object")
        lin = world[:3, :3]
        flip_winding = bool(np.linalg.det(lin) < 0.0)
        for prim in mesh.get("primitives", []):
            if not isinstance(prim, dict):
                raise ValueError("glTF primitive must be an object")
            attrs = prim.get("attributes", {})
            if prim.get("mode", 4) != 4 or "indices" not in prim or "POSITION" not in attrs:
                raise ValueError("only indexed triangle primitives with POSITION are supported")
            if "KHR_draco_mesh_compression" in prim.get("extensions", {}):
                raise ValueError("Draco-compressed GLB is not supported")
            v = _read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float64)
            if v.shape[1] != 3 or not np.isfinite(v).all():
                raise ValueError("invalid POSITION attribute")
            # Scene-graph world transform (identity for legacy mesh-list GLBs).
            v = v @ lin.T + world[:3, 3]
            if not np.isfinite(v).all():
                raise ValueError("non-finite transformed POSITION")
            if is_yup:
                # Proper +90 deg rotation around +X: (x, y_up, z_back) -> (x, -z_back, y_up); det = +1 preserves CCW winding.
                v = np.column_stack([v[:, 0], -v[:, 2], v[:, 1]])
            if "NORMAL" in attrs:
                n = _read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float64)
                if n.shape != v.shape or not np.isfinite(n).all():
                    raise ValueError("invalid NORMAL attribute")
                n = _transform_normals(n, lin)
                if is_yup:
                    n = np.column_stack([n[:, 0], -n[:, 2], n[:, 1]])
                nl = np.linalg.norm(n, axis=1, keepdims=True)
                n = np.where(nl > 1e-12, n / np.maximum(nl, 1e-12), np.array([[0.0, 0.0, 1.0]]))
            else:
                n = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (len(v), 1))
            if "COLOR_0" in attrs:
                c = _read_accessor(gltf, blob, attrs["COLOR_0"]).astype(np.float32)
                if c.shape[0] != len(v) or c.shape[1] not in (3, 4) or not np.isfinite(c).all():
                    raise ValueError("invalid COLOR_0 attribute")
                if c.shape[1] == 3:
                    c = np.concatenate([c, np.zeros((len(v), 1), dtype=np.float32)], axis=1)
                c = np.clip(c, 0.0, 1.0)
            else:
                rgba = _material_rgba(gltf, prim.get("material"))
                c = np.tile(rgba[None, :], (len(v), 1))
            idx = _read_accessor(gltf, blob, prim["indices"]).reshape(-1).astype(np.int64)
            if idx.size == 0 or idx.size % 3 != 0 or idx.min() < 0 or idx.max() >= len(v):
                raise ValueError("invalid primitive indices")
            tri = idx.reshape(-1, 3)
            if flip_winding:
                # Negative-determinant transform mirrors the mesh: swap winding so CCW stays outward.
                tri = tri[:, [0, 2, 1]]
            verts_l.append(v)
            norms_l.append(n)
            cols_l.append(c)
            faces_l.append((tri + base).astype(np.uint32))
            base += len(v)

    if not faces_l:
        raise ValueError("no triangle primitives found")
    verts = np.concatenate(verts_l, axis=0)
    normals = np.concatenate(norms_l, axis=0)
    colors = np.concatenate(cols_l, axis=0)
    faces = np.concatenate(faces_l, axis=0)
    if faces.shape[0] > MAX_TRIANGLES:
        raise ValueError(f"triangle count {faces.shape[0]} exceeds limit {MAX_TRIANGLES}")

    # Center X and Y on 0, place lowest point (wheels) exactly on z = 0.
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    shift = np.array([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), lo[2]], dtype=np.float64)
    verts = (verts - shift).astype(np.float32)

    out_bytes = write_ego_glb_bytes(verts, normals.astype(np.float32), colors.astype(np.float32), faces, name=name)
    if len(out_bytes) > MAX_GLB_BYTES:
        raise ValueError(f"output GLB {len(out_bytes)} bytes exceeds limit {MAX_GLB_BYTES}")
    return out_bytes


def validate_ego_glb(path: Path) -> dict[str, Any]:
    """Validate an ego GLB against GVD's contract and return summary stats."""
    data = path.read_bytes()
    if len(data) > MAX_GLB_BYTES:
        raise ValueError(f"GLB size {len(data)} > {MAX_GLB_BYTES}")
    gltf, blob = parse_glb_bytes(data)
    prim = gltf["meshes"][0]["primitives"][0]
    attrs = prim["attributes"]
    for req in ("POSITION", "NORMAL", "COLOR_0"):
        if req not in attrs:
            raise ValueError(f"missing required attribute {req}")
    v = _read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float64)
    n = _read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float64)
    c = _read_accessor(gltf, blob, attrs["COLOR_0"]).astype(np.float64)
    idx = _read_accessor(gltf, blob, prim["indices"]).reshape(-1).astype(np.int64)
    n_tris = int(idx.size // 3)
    if not (0 < n_tris <= MAX_TRIANGLES):
        raise ValueError(f"triangle count out of range: {n_tris}")
    if not (np.isfinite(v).all() and np.isfinite(n).all() and np.isfinite(c).all()):
        raise ValueError("non-finite attributes in GLB")
    if idx.size % 3 != 0 or idx.min() < 0 or idx.max() >= len(v):
        raise ValueError("indices out of bounds")
    if c.shape != (len(v), 4) or c.min() < -1e-6 or c.max() > 1.0 + 1e-6:
        raise ValueError("COLOR_0 must be (N, 4) in [0, 1]")
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    if abs(lo[2]) > 1e-4:
        raise ValueError(f"wheels not grounded on z=0: z_min={lo[2]:.6f}")
    if abs(0.5 * (lo[0] + hi[0])) > 1e-3 or abs(0.5 * (lo[1] + hi[1])) > 1e-3:
        raise ValueError("mesh not centered in X/Y")
    lamp = c[:, 3] > 0.5
    red = lamp & (c[:, 0] > 2.0 * c[:, 1])
    head = lamp & ~red
    if not red.any() or not head.any():
        raise ValueError("missing emissive tail or head lamps")
    if float(v[red, 1].mean()) >= -1.5 or float(v[head, 1].mean()) <= 1.5:
        raise ValueError("lamp orientation mismatch (expected red tail at -Y, head at +Y)")
    return {
        "bytes": len(data),
        "verts": int(len(v)),
        "tris": n_tris,
        "extents_m": [round(float(x), 4) for x in ext],
        "tail_y_mean": round(float(v[red, 1].mean()), 3),
        "head_y_mean": round(float(v[head, 1].mean()), 3),
    }


def build_from_forma(
    src: Path = DEFAULT_SRC,
    out: Path = DEFAULT_OUT,
    *,
    render_preview: Path | None = None,
    forma_cmd: list[str] | None = None,
) -> dict[str, Any]:
    """Run external forma-3d CLI on ``src``, convert to GVD ego GLB, validate, and write atomically."""
    if not src.is_file():
        raise FileNotFoundError(f"Forma source not found: {src}")
    cmd = list(forma_cmd) if forma_cmd is not None else ["npx", "-y", "forma-3d"]
    with tempfile.TemporaryDirectory(prefix="gvd_forma_") as td:
        raw_glb = Path(td) / "raw.glb"
        full_cmd = [*cmd, "eval", "--scene", "--strict", "--out", str(raw_glb)]
        if render_preview is not None:
            render_preview.parent.mkdir(parents=True, exist_ok=True)
            full_cmd += ["--render", str(render_preview), "--size", "512"]
        full_cmd.append(str(src))
        res = subprocess.run(full_cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not raw_glb.is_file():
            raise RuntimeError(f"forma-3d failed (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
        ego_bytes = convert_forma_glb_bytes(raw_glb.read_bytes(), name="gvd_ego_car")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out.parent / f".{out.name}.tmp.{os.getpid()}"
        try:
            tmp_out.write_bytes(ego_bytes)
            stats = validate_ego_glb(tmp_out)
            os.replace(tmp_out, out)
        except BaseException:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build or validate GVD's original Forma ego-car GLB.")
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC, help="Input .forma file")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output .glb path")
    ap.add_argument("--render-preview", type=Path, default=None, help="Optional quad preview PNG path")
    ap.add_argument("--check", action="store_true", help="Validate existing --out GLB without running forma-3d")
    args = ap.parse_args(argv)
    if args.check:
        stats = validate_ego_glb(args.out)
        print(f"build_forma_ego_glb --check OK: {stats}")
        return 0
    stats = build_from_forma(args.src, args.out, render_preview=args.render_preview)
    print(f"build_forma_ego_glb OK -> {args.out}: {stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
