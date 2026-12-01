#!/usr/bin/env python3
"""Clay Reality View (offline): ``gvd_scene`` dict -> chase-cam PNG from model outputs only.

Fail-first (rv_clay is new, so all four fail with ImportError on main b2ffec1):

1. no camera-pixel key is ever read: image / frame / pixel / rgb keys raise
   on any access, at the top level, in ``occ`` and in every track;
2. unknown space renders in the unknown style, never as free / drivable: an
   empty scene is all UNKNOWN_RGB; pixels no cell covers stay UNKNOWN_RGB; a
   cell with an unrecognised class index draws in the unknown style;
3. red only for road edges and curbs: the palette has red on edge/curb
   classes only, a scene without edges renders no red pixel, a parked track
   is orange;
4. deterministic: the same scene gives byte-identical arrays and PNGs.

Regression guards (pass on main today; they are not fail-first):

5. nothing on the supervisor / safety / actuation path imports rv_clay
   (static AST import walk, lazy imports included);
6. GVD ruling: the live supervisor path never imports occ_ego and never
   names its ``--ego-from-vehicle`` / ``imu_yaw_rate`` path.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

FORBIDDEN = ("image", "images", "frame", "frames", "pixels", "pixel", "rgb", "jpg", "png", "cams", "camera")
# Supervisor / safety / actuation path: the live supervisor plus control and
# the runtime gates (same set as test_occ_runtime_imports.SAFETY_MODULES).
SAFETY_ENTRIES = tuple(sorted(
    ["python.run_vision"]
    + [f"python.control.{p.stem}" for p in (ROOT / "python" / "control").glob("*.py") if p.stem != "__init__"]
    + [f"python.runtime.{m}" for m in ("conf_gate", "frame_gate", "state_io", "shadow")]
))
VEHICLE_EGO_NAMES = frozenset({"imu_yaw_rate", "from_vehicle", "ego_from_vehicle", "add_ego_args",
                               "VEHICLE_SIGNAL_KEYS", "--ego-from-vehicle"})


class Trap(dict):
    """A dict whose pixel-like keys raise on every kind of read."""

    def _chk(self, k):
        if isinstance(k, str) and k.lower() in FORBIDDEN:
            raise AssertionError(f"rv_clay read forbidden key {k!r}")

    def __getitem__(self, k):
        self._chk(k)
        return super().__getitem__(k)

    def get(self, k, d=None):
        self._chk(k)
        return super().get(k, d)

    def values(self):
        raise AssertionError("rv_clay iterated values()")

    def items(self):
        raise AssertionError("rv_clay iterated items()")


def scene(edges: bool = True) -> dict:
    """A small v1 scene: drivable strip, an 'other' post, a vehicle cell, tracks, edges, lanes."""
    cells = [[ix, iy, 4, 1] for ix in range(60, 68) for iy in range(20, 60, 2)]
    cells += [[70, 40, z, 0] for z in range(5, 10)] + [[64, 50, 5, 2]]
    msg = {"v": 1, "type": "gvd_scene", "seq": 0, "t": 0.0, "ego": {"engaged": False, "speed_mps": 10.0},
           "aeb": "off", "signs": [], "path": {"pts": []}, "path_conf": 1.0,
           "occ": {"voxel": 0.4, "origin": [-25.6, -12.8, -2.0], "classes": ["other", "drivable", "vehicle"],
                   "cells": cells},
           "tracks": [{"cls": "vehicle", "x": 0.0, "y": 12.0, "motion": "same_way", "color": "green",
                       "yaw": 1.571, "l": 4.5, "w": 1.9, "h": 1.5},
                      {"cls": "vehicle", "x": 3.5, "y": 20.0, "motion": "parked", "color": "orange",
                       "yaw": 1.571, "l": 4.5, "w": 1.9, "h": 1.5}],
           "lanes": [{"pts": [[-1.8, 0.0], [-1.8, 40.0]], "paint": "white", "color": "white", "kind": "detected"},
                     {"pts": [[1.8, 0.0], [1.8, 40.0]], "paint": "yellow", "color": "yellow", "kind": "detected"}],
           "edges": []}
    if edges:
        msg["edges"] = [{"pts": [[-5.0, 0.0], [-5.0, 40.0]], "kind": "predicted", "class": "road_edge", "color": "red"},
                        {"pts": [[5.0, 0.0], [5.0, 40.0]], "kind": "predicted", "class": "curb", "color": "red"}]
    return msg


def trap(msg: dict) -> Trap:
    t = Trap({k: v for k, v in msg.items()})
    for k in FORBIDDEN:
        dict.__setitem__(t, k, "PIXELS")
    if isinstance(msg.get("occ"), dict):
        o = Trap(msg["occ"])
        dict.__setitem__(o, "image", "PIXELS")
        dict.__setitem__(t, "occ", o)
    tracks = []
    for tr in msg.get("tracks", []):
        r = Trap(tr)
        dict.__setitem__(r, "frame", "PIXELS")
        dict.__setitem__(r, "rgb", "PIXELS")
        tracks.append(r)
    dict.__setitem__(t, "tracks", tracks)
    return t


def is_red(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (r >= 150) & (g <= 90) & (b <= 90)


def test_no_pixel_key_read():
    from python.viz import rv_clay
    res = rv_clay.render_scene(trap(scene()))
    assert res.rgb.shape == (rv_clay.DEFAULT_H, rv_clay.DEFAULT_W, 3) and res.rgb.dtype == np.uint8
    assert res.drawn > 0, "nothing drawn"
    print(f"no pixel key read: trapped scene rendered {res.drawn} primitives OK")


def test_unknown_never_free():
    from python.viz import rv_clay
    unk = np.array(rv_clay.UNKNOWN_RGB, dtype=np.uint8)
    empty = rv_clay.render_scene({"v": 1, "type": "gvd_scene"})
    assert (empty.rgb == unk).all() and not empty.observed.any(), "empty scene must be all unknown"
    res = rv_clay.render_scene(scene())
    assert (res.rgb[~res.observed] == unk).all(), "uncovered pixels must stay unknown"
    assert res.observed.any() and (~res.observed).any()
    free = np.array(rv_clay.CLASS_RGB["drivable"], dtype=np.uint8)
    assert not (res.rgb[~res.observed] == free).all(axis=-1).any()
    odd = {"occ": {"voxel": 0.4, "origin": [-25.6, -12.8, -2.0], "cells": [[64, 50, 5, 7], [64, 51, 5, -1]]}}
    r2 = rv_clay.render_scene(odd)
    assert r2.observed.any(), "bad-class cell should still draw"
    shades = {tuple(int(v) for v in (np.array(rv_clay.UNKNOWN_CELL_RGB) * f).astype(np.uint8)) for f in rv_clay.FACE_SHADE}
    got = {tuple(int(v) for v in px) for px in r2.rgb[r2.observed]}
    assert got <= shades, f"unrecognised class drew {got - shades}"
    print(f"unknown never free: empty=all unknown, {int((~res.observed).sum())} uncovered px unknown, bad class -> unknown style OK")


def test_red_only_edges():
    from python.viz import rv_clay
    pal = rv_clay.palette()
    red = {k for k, v in pal.items() if v[0] >= 150 and v[1] <= 90 and v[2] <= 90}
    assert red == {"edge:road_edge", "edge:curb"}, red
    r, g, b = pal["motion:parked"]
    assert r > 200 and 120 <= g <= 180 and b < 90, f"parked must be orange, got {(r, g, b)}"
    no_edges = rv_clay.render_scene(scene(edges=False))
    assert not is_red(no_edges.rgb).any(), "red without edges"
    with_edges = rv_clay.render_scene(scene())
    assert is_red(with_edges.rgb).any(), "edges did not draw red"
    print(f"red only edges/curbs: palette red={sorted(red)}, 0 red px without edges, {int(is_red(with_edges.rgb).sum())} with OK")


def test_deterministic():
    from python.viz import rv_clay
    a, b = rv_clay.render_scene(scene()), rv_clay.render_scene(json.loads(json.dumps(scene())))
    assert a.rgb.tobytes() == b.rgb.tobytes() and a.depth_m.tobytes() == b.depth_m.tobytes()
    pa, pb = rv_clay.render_png(scene()), rv_clay.render_png(scene())
    assert pa == pb and pa[:8] == b"\x89PNG\r\n\x1a\n"
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "s.json", Path(d) / "o.png"
        src.write_text(json.dumps(scene()), encoding="utf-8")
        rc = subprocess.run([sys.executable, "-m", "python.viz.rv_clay", "--scene", str(src), "--out", str(out)],
                            cwd=str(ROOT), capture_output=True, text=True, timeout=120)
        assert rc.returncode == 0, rc.stderr[-1500:]
        assert out.read_bytes() == pa, "CLI PNG differs from render_png"
    print(f"deterministic: arrays and {len(pa)}-byte PNG identical (API x2 + CLI) OK")


def _walker():
    sys.path.insert(0, str(ROOT / "scripts"))
    import test_occ_runtime_imports as tor  # reuse the repo's AST import walk
    return tor


def test_safety_path_never_imports_rv_clay():
    tor = _walker()
    seen = tor.reachable(SAFETY_ENTRIES)
    assert "python.run_vision" in seen and len(seen) > 5, "walk found nothing"
    assert "python.viz.rv_clay" not in seen, tor.chain(seen, "python.viz.rv_clay")
    probe = tor.reachable(("python.viz.rv_clay",)) if tor.module_path("python.viz.rv_clay") else {}
    assert not set(probe) & set(SAFETY_ENTRIES) - {"python.viz.rv_clay"}, "rv_clay pulls in the safety path"
    print(f"regression guard: {len(seen)} modules reachable from {len(SAFETY_ENTRIES)} safety entries, no rv_clay OK")


def test_supervisor_never_uses_vehicle_ego():
    tor = _walker()
    seen = tor.reachable(SAFETY_ENTRIES)
    assert "python.perception.occ_ego" not in seen, tor.chain(seen, "python.perception.occ_ego")
    hits = []
    for mod in sorted(seen):
        path = tor.module_path(mod)
        if path is None:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            name = (node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute)
                    else node.arg if isinstance(node, ast.keyword) else node.value
                    if isinstance(node, ast.Constant) and isinstance(node.value, str) else None)
            if name in VEHICLE_EGO_NAMES:
                hits.append(f"{mod}:{getattr(node, 'lineno', '?')} {name}")
    assert not hits, hits
    # the scan itself works: it does see the names in occ_ego
    own = {n.id if isinstance(n, ast.Name) else n.value for n in ast.walk(ast.parse(
        tor.module_path("python.perception.occ_ego").read_text(encoding="utf-8")))
        if isinstance(n, ast.Name) or (isinstance(n, ast.Constant) and isinstance(n.value, str))}
    assert {"VEHICLE_SIGNAL_KEYS", "imu_yaw_rate"} <= own, "scan probe failed"
    print(f"regression guard (GVD ruling): {len(seen)} supervisor-path modules, no occ_ego, no vehicle-ego names OK")


def main() -> int:
    for fn in (test_no_pixel_key_read, test_unknown_never_free, test_red_only_edges, test_deterministic,
               test_safety_path_never_imports_rv_clay, test_supervisor_never_uses_vehicle_ego):
        fn()
    print("test_rv_clay: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
