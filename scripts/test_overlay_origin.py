#!/usr/bin/env python3
"""Camera mounts are about the jbeam origin; the state pos is the ref node (python/debug/vehicle_origin.py).

f12 (clip000, car stopped, ``sbr``): the yellow centre line, back-projected from the recorded wide / chase frame with
the GT planar depth through ``cameras.json``, must land on its decal after ``world_to_origin_frame`` adds the ref node's
position from the sbr jbeam: |perpendicular offset| <= 0.10 m at ~4 m and ~9 m. With the ref node as the origin (what the
audit overlay's ``veh()`` did) the same pixels sit 0.77-0.87 m off. A second line orientation (straight road, line along
+y) separates the lateral part from the forward part. Mutants that revert / skew the shift must die.
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import python.debug.vehicle_origin as VO  # noqa: E402
from python.debug.painted_lanes import _catmull_rom  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "overlay" / "clip000_origin_cases.json"
SBR_JBEAM = ROOT / "tests" / "fixtures" / "vehicles" / "sbr_refnodes.jbeam"
TOL_M = 0.10
CASES = {c["label"]: c for c in json.loads(FIX.read_text())["cases"]}


def _decal_world(case: dict) -> np.ndarray:
    pts = []
    for d in case["decals"]:
        p = _catmull_rom(d["nodes"])[:, :3]
        for a, b in zip(p[:-1], p[1:]):
            n = max(2, int(np.linalg.norm(b - a) / 0.1))
            pts.append(np.linspace(a, b, n))
    return np.concatenate(pts)


def _image_points(case: dict) -> tuple[np.ndarray, np.ndarray]:
    """Recorded paint pixels -> camera-mount (vehicle-origin) frame points via planar depth."""
    cam = case["camera"]
    k = cam["intrinsics"]
    cd, cu, cp = (np.asarray(cam[key], float) for key in ("direction", "up", "pos_m"))
    cr = np.cross(cd, cu)
    u, v, z = (np.asarray(col, float) for col in zip(*case["px"]))
    z = z / 100.0
    pts = (
        cp
        + (((u + 0.5 - k["cx"]) * z / k["fx"])[:, None]) * cr
        - (((v + 0.5 - k["cy"]) * z / k["fy"])[:, None]) * cu
        + z[:, None] * cd
    )
    return pts, z


def residual(case: dict, ref_in_origin, world_to_origin=None) -> dict:
    """Signed perpendicular offset, image paint minus decal (+ = image right of the line), median / quartiles."""
    fn = world_to_origin or VO.world_to_origin_frame
    ego = case["ego"]
    dec = fn(_decal_world(case), ego["pos"], ego["dir"], ego["up"], ref_in_origin)
    pts, z = _image_points(case)
    dec = dec[np.abs(dec[:, 2] - np.median(pts[:, 2])) < 1.0]
    d2 = np.hypot(pts[:, None, 0] - dec[None, :, 0], pts[:, None, 1] - dec[None, :, 1])
    j = d2.argmin(1)
    near = d2[np.arange(len(pts)), j] < 2.0
    res, ang = [], []
    for p, jj in zip(pts[near], j[near]):
        nb = dec[max(0, jj - 5) : jj + 6, :2]
        if len(nb) < 3:
            continue
        u_dir = np.linalg.svd(nb - nb.mean(0))[2][0]
        if u_dir[1] < 0:
            u_dir = -u_dir
        n = np.array([u_dir[1], -u_dir[0]])
        res.append(float((p[:2] - dec[jj, :2]) @ n))
        ang.append(math.degrees(math.atan2(u_dir[0], u_dir[1])))
    assert len(res) >= 40, (case["label"], len(res))
    res_a = np.asarray(res)
    return {
        "median": float(np.median(res_a)),
        "p25": float(np.percentile(res_a, 25)),
        "p75": float(np.percentile(res_a, 75)),
        "line_deg": float(np.median(ang)),
        "n": len(res),
        "z_min": float(z[near].min()),
        "z_max": float(z[near].max()),
    }


def sbr_ref() -> tuple[float, float, float]:
    ref, src = VO.ref_in_origin_frame_m("sbr", jbeam=SBR_JBEAM)
    assert "f1r" in src, src
    return ref


def test_ref_from_jbeam() -> None:
    assert sbr_ref() == (0.33, 0.92, 0.14), sbr_ref()
    # the same lateral part as etk800, a different forward / up part: the model is not a detail
    etk, _ = VO.ref_in_origin_frame_m("etk800", jbeam=ROOT / "tests" / "fixtures" / "vehicles" / "etk800_refnodes.jbeam")
    assert etk == (0.33, 0.23, 0.23) and etk != sbr_ref(), etk
    assert VO.ego_model_from_collect({"ego": {"model": "sbr"}}) == "sbr"
    for bad in ({}, {"ego": {}}, {"ego": {"model": ""}}):
        try:
            VO.ego_model_from_collect(bad)
        except ValueError:
            continue
        raise AssertionError(f"no ego.model must raise, got a model for {bad}")


def test_f12_v0_residual_at_both_ranges() -> None:
    ref = sbr_ref()
    near, far = CASES["f12_v0_near"], CASES["f10_v0_far"]
    assert near["speed_mps"] < 0.05 and far["speed_mps"] < 0.05
    for case, lo, hi in ((near, 2.5, 5.5), (far, 8.0, 11.0)):
        r = residual(case, ref)
        assert lo <= r["z_min"] and r["z_max"] <= hi, (case["label"], r)
        assert abs(r["median"]) <= TOL_M, f"{case['label']}: |median| {r['median']:+.3f} m > {TOL_M} m ({r})"
        assert abs(r["line_deg"]) > 30.0, f"f12 line is the 38 deg diagonal, got {r['line_deg']}"


def test_ref_node_as_origin_is_the_bug() -> None:
    """Negative control: the ref node as the origin (no shift) leaves the paint 0.77-0.87 m off."""
    for label, lo in (("f12_v0_near", 0.75), ("f10_v0_far", 0.70)):
        r = residual(CASES[label], (0.0, 0.0, 0.0))
        assert r["median"] > lo, (label, r)


def test_second_orientation_separates_lateral_and_forward() -> None:
    """Residuals with NO shift are n . t for the unknown origin offset t = (tx, ty): lines along +y give tx alone,
    the 38 deg diagonal gives 0.79 tx + 0.62 ty. Solve for t from the images; it must equal the sbr jbeam."""
    rows, rhs = [], []
    for label, case in CASES.items():
        r = residual(case, (0.0, 0.0, 0.0))
        a = math.radians(r["line_deg"])
        rows.append([math.cos(a), -math.sin(a)])  # n = (u_y, -u_x), u = (sin a, cos a)
        rhs.append(r["median"])
        if label.startswith("straight"):
            assert abs(r["line_deg"]) < 3.0, (label, r)
    rows_a, rhs_a = np.asarray(rows), np.asarray(rhs)
    assert np.linalg.cond(rows_a) < 5.0, "the two orientations must be independent"
    (tx, ty), *_ = np.linalg.lstsq(rows_a, rhs_a, rcond=None)
    ref = sbr_ref()
    assert abs(tx - ref[0]) <= TOL_M, f"lateral from images {tx:+.3f} vs jbeam {ref[0]}"
    assert abs(ty - ref[1]) <= TOL_M, f"forward from images {ty:+.3f} vs jbeam {ref[1]}"
    # lateral alone, on the straights, with the jbeam shift: the forward part is invisible to a line along +y
    for label, case in CASES.items():
        if label.startswith("straight"):
            r = residual(case, ref)
            assert abs(r["median"]) <= TOL_M, (label, r)


CAM_AGREE_M = 0.30  # AC 2: wide/main and chase agree within this at v = 0


def test_v0_cameras_agree_with_the_decal_and_each_other() -> None:
    """AC 2. Car stopped (v < 0.05 m/s, no camera-time lag): the same yellow decal read from the wide camera (z 2.7-4.8 m,
    frames 10 and 12 = the same pose) and from the chase camera (z 8-11 m) must land on the decal, so the cameras agree.
    Before the origin shift each reads +0.77-0.87 m (red); there is no forward-camera term on top of it."""
    ref = sbr_ref()
    got = {label: residual(CASES[label], ref)["median"] for label in ("f12_v0_near", "f10_v0_wide", "f10_v0_far")}
    for label, m in got.items():
        assert CASES[label]["speed_mps"] < 0.05, label
        assert abs(m) <= CAM_AGREE_M, f"{label}: {m:+.3f} m is more than {CAM_AGREE_M} m off its decal"
    assert abs(got["f10_v0_wide"] - got["f10_v0_far"]) <= CAM_AGREE_M, got  # wide vs chase, same frame, same pose
    assert abs(got["f12_v0_near"] - got["f10_v0_far"]) <= CAM_AGREE_M, got
    assert abs(got["f12_v0_near"] - got["f10_v0_wide"]) <= 0.10, got  # two frames, one pose: repeatable
    # the same cameras with the ref node as the origin: all off by the origin term, none within the gate
    for label in got:
        assert residual(CASES[label], (0.0, 0.0, 0.0))["median"] > CAM_AGREE_M, label


def test_origin_term_is_camera_independent() -> None:
    """The origin offset moves every camera's world pose by the same vector, so it cannot make wide and chase read
    different amounts of one label. With NO shift and with the lateral-only shift a probe used (0.33 m, no forward part)
    wide and chase read the same residual to 0.15 m (+0.86 / +0.77, +0.60 / +0.51): a 1.4 m wide-vs-chase split, as
    in logs/p297r5/crosscheck.md, is not this term and not a camera mount."""
    for name, shift in (("no shift", (0.0, 0.0, 0.0)), ("lateral only", (0.33, 0.0, 0.0))):
        w = residual(CASES["f10_v0_wide"], shift)["median"]
        c = residual(CASES["f10_v0_far"], shift)["median"]
        assert w > 0.4 and c > 0.4, (name, w, c)
        assert abs(w - c) <= 0.15, f"{name}: wide {w:+.3f} vs chase {c:+.3f}"


def test_height_term_removes_the_below_surface_offset() -> None:
    """The ref node is 0.14 m above the sbr origin (up part of ``ref_in_origin_m``). Recorded depth sees the road surface;
    the decal laid in the origin frame without that term sits 0.09-0.18 m below it on every camera (the gallery's
    0.1-0.15 m shared constant), with it <= 0.07 m. Depth cannot see paint, so this says nothing about along-road."""
    ref = sbr_ref()
    for label in ("straight_main", "straight_narrow", "straight_main_b", "straight_chase", "straight_wide"):
        c = CASES[label]
        med = {}
        for name, r in (("none", (0.0, 0.0, 0.0)), ("full", ref)):
            dec = VO.world_to_origin_frame(_decal_world(c), c["ego"]["pos"], c["ego"]["dir"], c["ego"]["up"], r)
            pts, _ = _image_points(c)
            d2 = np.hypot(pts[:, None, 0] - dec[None, :, 0], pts[:, None, 1] - dec[None, :, 1])
            j = d2.argmin(1)
            m = d2[np.arange(len(pts)), j] < 0.5
            assert m.sum() >= 10, (label, name)
            med[name] = float(np.median(pts[m, 2] - dec[j[m], 2]))
        assert med["none"] >= 0.08, (label, med)
        assert abs(med["full"]) <= 0.07, (label, med)
        assert med["none"] - med["full"] >= 0.10, (label, med)  # the shift moves it by about the 0.14 m up part


def _f12_passes(world_to_origin, ref) -> bool:
    for label in ("f12_v0_near", "f10_v0_wide", "f10_v0_far"):
        if abs(residual(CASES[label], ref, world_to_origin)["median"]) > TOL_M:
            return False
    return True


def _mutated_module(old: str, new: str) -> types.ModuleType:
    src = (ROOT / "python" / "debug" / "vehicle_origin.py").read_text()
    assert src.count(old) == 1, (old, src.count(old))
    mod = types.ModuleType("python.debug._vehicle_origin_mutant")
    mod.__file__ = "<mutant>"
    sys.modules[mod.__name__] = mod
    try:
        exec(compile(src.replace(old, new), "<mutant>", "exec"), mod.__dict__)
    finally:
        sys.modules.pop(mod.__name__, None)
    return mod


def test_mutants_die() -> None:
    ref = sbr_ref()
    assert _f12_passes(None, ref), "control: unmutated must pass"
    # argument mutants: the shift reverted or skewed
    for name, bad in (
        ("no shift (ref node as origin)", (0.0, 0.0, 0.0)),
        ("lateral only", (ref[0], 0.0, 0.0)),
        ("etk800 numbers on an sbr clip", (0.33, 0.23, 0.23)),
        ("forward sign flipped", (ref[0], -ref[1], ref[2])),
        ("lateral sign flipped", (-ref[0], ref[1], ref[2])),
    ):
        assert not _f12_passes(None, bad), f"mutant survived: {name}"
    # source mutants of vehicle_origin.py
    add = "return rel @ rot.T + np.asarray(ref_in_origin_m, dtype=np.float64)"
    for name, old, new in (
        ("origin shift removed", add, "return rel @ rot.T"),
        ("origin shift subtracted", add, "return rel @ rot.T - np.asarray(ref_in_origin_m, dtype=np.float64)"),
        ("forward sign dropped in parser", "round(-jy, 4)", "round(jy, 4)"),
        ("lateral sign dropped in parser", "round(-jx, 4)", "round(jx, 4)"),
    ):
        mod = _mutated_module(old, new)
        try:
            mref, _ = mod.ref_in_origin_frame_m("sbr", jbeam=SBR_JBEAM)
        except Exception:
            continue  # died at the jbeam read
        assert not _f12_passes(mod.world_to_origin_frame, mref), f"source mutant survived: {name}"


def main() -> None:
    test_ref_from_jbeam()
    test_f12_v0_residual_at_both_ranges()
    test_ref_node_as_origin_is_the_bug()
    test_second_orientation_separates_lateral_and_forward()
    test_v0_cameras_agree_with_the_decal_and_each_other()
    test_origin_term_is_camera_independent()
    test_height_term_removes_the_below_surface_offset()
    test_mutants_die()
    print("test_overlay_origin: OK")


if __name__ == "__main__":
    main()
