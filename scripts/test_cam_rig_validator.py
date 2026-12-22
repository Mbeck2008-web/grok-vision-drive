#!/usr/bin/env python3
"""Tests for python/sensors/cam_rig_validator.py (CI-safe synthetic fixtures; optional --real-clip).

Usage:
    python scripts/test_cam_rig_validator.py                 # synthetic, CI-safe
    python scripts/test_cam_rig_validator.py --real-clip [PATH ...]   # + box clips if present
"""
from __future__ import annotations

import ast
import numpy as np
import copy
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.sensors import cam_rig_validator as V  # noqa: E402

try:
    from gvd_test_env import skip_check  # noqa: E402
except Exception:  # pragma: no cover
    def skip_check(name, reason=""):
        print(f"SKIP {name} {reason}", flush=True)

CLI = ROOT / "python" / "sensors" / "cam_rig_validator.py"
PY = sys.executable
RESULTS: list[bool] = []


def check(name: str, cond: bool, info="") -> None:
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info != "" else ""), flush=True)
    RESULTS.append(bool(cond))


def close(a, b, eps=1e-6) -> bool:
    return a is not None and b is not None and abs(a - b) <= eps


# ------------------------------------------------------------------ fixtures
RIG = [  # clip015 / config rig values
    ("narrow", [0.03, 1.2, 1.28], 0.0, -4.0, 21.4, [640, 480]),
    ("main", [0.0, 1.2, 1.26], 0.0, -6.0, 34.0, [640, 480]),
    ("wide", [-0.03, 1.2, 1.24], 0.0, -8.0, 88.7, [640, 360]),
    ("pillarL", [-0.88, 0.4, 1.18], -78.0, -6.0, 65.3, [640, 480]),
    ("pillarR", [0.88, 0.4, 1.18], 78.0, -6.0, 65.3, [640, 480]),
    ("repeatL", [-1.1, 0.0, 0.9], -150.0, -8.0, 55.4, [640, 480]),
    ("repeatR", [1.1, 0.0, 0.9], 150.0, -8.0, 55.4, [640, 480]),
    ("rear", [0.0, -2.25, 0.78], 180.0, -10.0, 80.0, [640, 360]),
]


def cam(cid, pos, yaw, pitch, fov, res, **extra):
    d, u = V.yaw_pitch_to_dir_up(yaw, pitch)
    w, h = res
    fy = (h / 2.0) / math.tan(math.radians(fov) / 2.0)
    e = {"id": cid, "pos_m": list(pos), "yaw_deg": yaw, "pitch_deg": pitch, "fov_v": fov,
         "resolution": list(res), "direction": list(d), "up": list(u), "near_m": 0.05, "far_m": 300.0,
         "intrinsics": {"model": "pinhole", "fx": fy, "fy": fy, "cx": w / 2.0, "cy": h / 2.0}}
    e.update(extra)
    return e


def rig(chase=True):
    cams = [cam(*r) for r in RIG]
    if chase:
        cams.append(cam("chase", [0.0, -8.0, 4.0], 0.0, -20.0, 60.0, [640, 360], recording_only=True))
    return {"kind": "gvd_raw_cameras", "cameras": cams}


def get(doc, cid):
    for c in doc["cameras"]:
        if c["id"] == cid:
            return c
    raise KeyError(cid)


def set_pose(doc, cid, yaw=None, pitch=None):
    c = get(doc, cid)
    if yaw is not None:
        c["yaw_deg"] = yaw
    if pitch is not None:
        c["pitch_deg"] = pitch
    d, u = V.yaw_pitch_to_dir_up(c["yaw_deg"], c["pitch_deg"])
    c["direction"], c["up"] = list(d), list(u)


def write(tmp: Path, doc, name="cameras.json") -> Path:
    p = tmp / name
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return p


def run(tmp: Path, doc, **kw) -> V.ValidationReport:
    return V.validate_rig(write(tmp, doc), **kw)


def errs(rep) -> list[str]:
    return rep.codes("error")


def cli(*args, cwd=None):
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    return subprocess.run([PY, str(CLI), *map(str, args)], capture_output=True, text=True, env=env, cwd=cwd or "/")


def png_header(w, h) -> bytes:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def jpeg_header(w, h) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = b"\xff\xc0" + struct.pack(">H", 17) + bytes([8]) + struct.pack(">HH", h, w) + bytes([3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1])
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


# ------------------------------------------------------------------ tests
def test_convention():
    check("wrap180 boundaries", V.wrap180(180) == 180 and V.wrap180(-180) == 180 and V.wrap180(190) == -170
          and V.wrap180(360) == 0 and V.wrap180(-370) == -10, [V.wrap180(x) for x in (180, -180, 190, 360, -370)])
    d, u = V.yaw_pitch_to_dir_up(90.0, 0.0)
    check("yaw +90 looks +X (right)", close(d[0], 1.0) and close(d[1], 0.0, 1e-12), d)
    d, u = V.yaw_pitch_to_dir_up(0.0, -10.0)
    check("pitch -10 looks down", d[2] < 0 and u[1] > 0, (d, u))
    try:
        from python.sensors.cameras import yaw_pitch_to_dir_up as repo_fn
        worst = 0.0
        for y in range(-180, 181, 15):
            for p in (-30, -10, 0, 7, 25):
                a, b = V.yaw_pitch_to_dir_up(y, p)
                c, e = repo_fn(y, p)
                worst = max(worst, max(abs(x - z) for x, z in zip(a + b, tuple(c) + tuple(e))))
        check("local yaw_pitch_to_dir_up == repo cameras.yaw_pitch_to_dir_up", worst < 1e-12, worst)
    except Exception as e:  # pragma: no cover
        check("repo cameras import for convention cross-check", False, repr(e))
    hf = V.hfov_from_vfov(90.0, 4, 3)
    check("hfov(vfov=90, 4:3) == 2*atan(4/3)", close(hf, 2 * math.degrees(math.atan(4 / 3)), 1e-9), hf)
    check("hfov(vfov=60, square) == 60", close(V.hfov_from_vfov(60.0, 100, 100), 60.0, 1e-9))


def test_canonical(tmp):
    rep = run(tmp, rig())
    check("canonical 8+chase rig passes", rep.ok and not errs(rep), rep.codes())
    check("canonical: no warnings", rep.counts()["warning"] == 0, [i.to_dict() for i in rep.issues if i.severity == "warning"])
    check("canonical: 9 parsed, chase recording_only", len(rep.cameras) == 9 and [c.id for c in rep.cameras if c.recording_only] == ["chase"])
    check("canonical: 2 L/R pairs symmetric", len(rep.symmetry) == 2 and all(s["ok"] for s in rep.symmetry), rep.symmetry)
    cv = rep.coverage
    check("canonical: full 360 coverage", cv["full_360"] and close(cv["covered_deg"], 360.0) and close(cv["coverage_fraction"], 1.0))
    check("canonical: chase excluded from coverage", "chase" not in cv["cameras_used"] and cv["excluded_recording_only"] == ["chase"])
    check("canonical: wide hfov ~120.167", close(cv["hfov_deg"]["wide"], 120.1668, 1e-3), cv["hfov_deg"]["wide"])
    seams = {(s["from"], s["to"]): s["overlap_deg"] for s in cv["seams"]}
    check("canonical: envelope seams are the 6 outer seams", set(seams) == {("wide", "pillarR"), ("pillarR", "repeatR"),
          ("repeatR", "rear"), ("rear", "repeatL"), ("repeatL", "pillarL"), ("pillarL", "wide")}, sorted(seams))
    check("canonical: pillarR->repeatR overlap ~3.501", close(seams.get(("pillarR", "repeatR")), 3.5013, 1e-3), seams)
    check("canonical: seams L/R symmetric", close(seams.get(("pillarL", "wide")), seams.get(("wide", "pillarR"))))
    red = {r["id"]: r["inside"] for r in cv["redundant"]}
    check("canonical: narrow inside main, main inside wide", red == {"narrow": "main", "main": "wide"}, red)
    d = rep.to_dict()
    js = json.dumps(d, allow_nan=False)
    check("report to_dict JSON-serialisable with schema", json.loads(js)["schema"] == V.SCHEMA and d["ok"] is True)
    rep8 = run(tmp, rig(chase=False))
    check("canonical 8-cam rig (no chase) passes", rep8.ok and len(rep8.cameras) == 8, rep8.codes())
    # list top-level and dict-of-cameras forms
    check("top-level list accepted", run(tmp, rig()["cameras"]).ok)
    dd = {"cameras": {c["id"]: {k: v for k, v in c.items() if k != "id"} for c in rig()["cameras"]}}
    check("cameras as dict keyed by id accepted", run(tmp, dd).ok)


def test_schema(tmp):
    cases = []
    d = rig(); get(d, "main")["pos_m"][1] = float("nan"); cases.append(("NaN pos", d, "non_finite"))
    d = rig(); get(d, "main")["yaw_deg"] = float("inf"); cases.append(("+Inf yaw", d, "non_finite"))
    d = rig(); get(d, "main")["pitch_deg"] = float("-inf"); cases.append(("-Inf pitch", d, "non_finite"))
    d = rig(); get(d, "main")["direction"][0] = float("nan"); cases.append(("NaN direction", d, "non_finite"))
    d = rig(); get(d, "main")["fov_v"] = float("nan"); cases.append(("NaN fov", d, "non_finite"))
    d = rig(); get(d, "main")["far_m"] = float("inf"); cases.append(("Inf far_m", d, "non_finite"))
    d = rig(); get(d, "main")["yaw_deg"] = True; cases.append(("bool yaw", d, "type"))
    d = rig(); get(d, "main")["pos_m"][0] = False; cases.append(("bool pos", d, "type"))
    d = rig(); get(d, "main")["fov_v"] = True; cases.append(("bool fov", d, "type"))
    d = rig(); get(d, "main")["resolution"] = [True, 480]; cases.append(("bool width", d, "resolution"))
    d = rig(); get(d, "main")["resolution"] = [640.0, 480]; cases.append(("float width", d, "resolution"))
    d = rig(); get(d, "main")["resolution"] = [0, 480]; cases.append(("zero width", d, "resolution"))
    d = rig(); get(d, "main")["resolution"] = [640, -480]; cases.append(("negative height", d, "resolution"))
    d = rig(); get(d, "main")["resolution"] = [640]; cases.append(("1-element resolution", d, "schema"))
    d = rig(); get(d, "main")["fov_v"] = 0.0; cases.append(("fov 0", d, "fov_range"))
    d = rig(); get(d, "main")["fov_v"] = -5.0; cases.append(("fov negative", d, "fov_range"))
    d = rig(); get(d, "main")["fov_v"] = 180.0; cases.append(("fov 180", d, "fov_range"))
    d = rig(); get(d, "main")["direction"] = [0.0, 2.0, 0.0]; cases.append(("non-unit direction", d, "dir_not_unit"))
    d = rig(); get(d, "main")["up"] = [0.0, 0.0, 0.5]; cases.append(("non-unit up", d, "up_not_unit"))
    d = rig(); get(d, "main")["direction"] = [0.0, 0.0, 0.0]; cases.append(("zero direction", d, "dir_not_unit"))
    d = rig(); c = get(d, "pillarR"); c["up"] = list(c["direction"]); cases.append(("up == direction (not orthogonal)", d, "not_orthogonal"))
    d = rig(); c = get(d, "rear"); c["up"] = [-x for x in c["up"]]; cases.append(("flipped up (left-handed)", d, "left_handed"))
    d = rig(); c = get(d, "pillarR"); c["direction"] = [-x for x in c["direction"]]; cases.append(("pillarR dir sign flip vs yaw", d, "dir_mismatch"))
    d = rig(); c = get(d, "pillarL"); dd, uu = V.yaw_pitch_to_dir_up(-c["yaw_deg"], c["pitch_deg"]); c["direction"], c["up"] = list(dd), list(uu)
    cases.append(("pillarL yaw sign convention flip in dir/up", d, "dir_mismatch"))
    d = rig(); c = get(d, "main"); c["pos_m"] = [0.0, 1.2]; cases.append(("2-element pos", d, "type"))
    d = rig(); del get(d, "main")["pos_m"]; cases.append(("missing pos", d, "type"))
    d = rig(); del get(d, "main")["id"]; cases.append(("missing id", d, "schema"))
    d = rig(); del get(d, "main")["resolution"]; cases.append(("missing resolution", d, "schema"))
    d = rig(); c = get(d, "main"); del c["fov_v"]; del c["intrinsics"]; cases.append(("missing fov_v", d, "schema"))
    d = rig(); c = get(d, "main"); del c["yaw_deg"]; del c["direction"]; cases.append(("missing yaw and direction", d, "schema"))
    d = rig(); get(d, "main")["near_m"] = 500.0; cases.append(("near >= far", d, "range"))
    d = rig(); get(d, "main")["far_m"] = -1; cases.append(("negative far", d, "range"))
    d = rig(); d["cameras"].append(copy.deepcopy(get(d, "main"))); cases.append(("duplicate id", d, "duplicate_id"))
    d = rig(); d["cameras"][0] = "narrow"; cases.append(("camera entry not object", d, "schema"))
    cases.append(("top-level string", '"hello"', "schema"))
    cases.append(("no cameras key", {"kind": "x"}, "schema"))
    cases.append(("empty cameras", {"cameras": []}, "schema"))
    cases.append(("cameras not list", {"cameras": 5}, "schema"))
    for name, doc, code in cases:
        rep = run(tmp, doc)
        check(f"schema: {name} -> error {code}", (not rep.ok) and code in errs(rep), rep.codes())
    rep = run(tmp, "{not json")
    check("schema: malformed JSON -> malformed_json", not rep.ok and "malformed_json" in errs(rep), rep.codes())
    rep = run(tmp, '{"cameras": [{"id": "main", "pos_m": [NaN, 0, 0]}]}')
    check("schema: JSON NaN literal -> non_finite", "non_finite" in errs(rep), rep.codes())

    # warnings / tolerated
    d = rig(); get(d, "main")["fov_v"] = 179.0
    check("fov 179 accepted by range check", "fov_range" not in errs(run(tmp, d)))
    d = rig(); get(d, "main")["intrinsics"]["fy"] *= 1.5
    rep = run(tmp, d)
    check("intrinsics fy inconsistent with fov_v -> warning, still ok", rep.ok and "intrinsics_fov" in rep.codes("warning"), rep.codes())
    d = rig(); c = get(d, "main"); del c["yaw_deg"]; del c["pitch_deg"]
    rep = run(tmp, d)
    m = [x for x in rep.cameras if x.id == "main"][0]
    check("missing yaw/pitch derived from direction", rep.ok and close(m.yaw_deg, 0.0) and close(m.pitch_deg, -6.0)
          and m.yaw_source == "derived_from_direction", (m.yaw_deg, m.pitch_deg))
    d = rig(); c = get(d, "pillarL"); del c["yaw_deg"]
    rep = run(tmp, d)
    m = [x for x in rep.cameras if x.id == "pillarL"][0]
    check("derived yaw keeps sign (pillarL -78)", close(m.yaw_deg, -78.0, 1e-6), m.yaw_deg)
    d = rig(); c = get(d, "wide"); del c["fov_v"]
    rep = run(tmp, d)
    m = [x for x in rep.cameras if x.id == "wide"][0]
    check("missing fov_v derived from intrinsics.fy", rep.ok and close(m.fov_v, 88.7, 1e-6), m.fov_v)
    d = rig(); d["cameras"] = [c for c in d["cameras"] if c["id"] != "rear"]
    rep = run(tmp, d)
    check("missing rear -> incomplete_rig warning (repeaters still overlap behind)", rep.ok and "incomplete_rig" in rep.codes("warning"), rep.codes())
    d = rig(); d["cameras"] = [c for c in d["cameras"] if c["id"] not in ("rear", "repeatL", "repeatR")]
    rep = run(tmp, d)
    check("missing rear + repeaters -> blind spot error", (not rep.ok) and "blind_spot" in errs(rep), rep.codes())
    d = rig(); get(d, "main")["direction"] = [v * (1 + 5e-4) for v in get(d, "main")["direction"]]
    check("unit tolerance: |dir|=1.0005 passes", "dir_not_unit" not in errs(run(tmp, d)))
    d = rig(); get(d, "main")["direction"] = [v * (1 + 2e-3) for v in get(d, "main")["direction"]]
    check("unit tolerance: |dir|=1.002 fails", "dir_not_unit" in errs(run(tmp, d)))


def test_symmetry(tmp):
    def codes_for(mut):
        d = rig(); mut(d); r = run(tmp, d); return r, errs(r)
    r, e = codes_for(lambda d: get(d, "pillarR")["pos_m"].__setitem__(0, 0.95))
    check("sym: lateral mirror error (pillarR x=0.95)", "sym_lateral" in e and not r.ok, e)
    r, e = codes_for(lambda d: get(d, "repeatL")["pos_m"].__setitem__(1, 0.2))
    check("sym: longitudinal mismatch", "sym_longitudinal" in e, e)
    r, e = codes_for(lambda d: get(d, "pillarL")["pos_m"].__setitem__(2, 1.25))
    check("sym: vertical mismatch", "sym_vertical" in e, e)
    r, e = codes_for(lambda d: set_pose(d, "pillarR", yaw=70.0))
    check("sym: yaw asymmetry (pillarR 70 vs pillarL -78)", "sym_yaw" in e, e)
    r, e = codes_for(lambda d: set_pose(d, "repeatL", pitch=-3.0))
    check("sym: pitch mismatch", "sym_pitch" in e, e)
    r, e = codes_for(lambda d: get(d, "repeatR").__setitem__("fov_v", 60.0))
    check("sym: fov mismatch", "sym_fov" in e, e)
    r, e = codes_for(lambda d: get(d, "pillarL").__setitem__("resolution", [640, 360]))
    check("sym: resolution mismatch", "sym_resolution" in e, e)

    def swap_both(d):
        for a, b in (("pillarL", "pillarR"),):
            A, B = get(d, a), get(d, b)
            for k in ("pos_m", "yaw_deg", "pitch_deg", "direction", "up"):
                A[k], B[k] = B[k], A[k]
    r, e = codes_for(swap_both)
    check("sym: L/R fully swapped -> side placement errors", "sym_side_pos" in e and "sym_side_yaw" in e, e)

    def flip_yaw(d):
        set_pose(d, "repeatL", yaw=150.0)
        set_pose(d, "repeatR", yaw=-150.0)
    r, e = codes_for(flip_yaw)
    check("sym: yaw signs flipped (sum still 0) -> sym_side_yaw", "sym_side_yaw" in e and "sym_yaw" not in e, e)

    # wrap-around near +/-180: repeaters at -185 / +185 are mirrors (sum 0 mod 360)
    d = rig(); set_pose(d, "repeatL", yaw=-179.0); set_pose(d, "repeatR", yaw=179.0)
    r = run(tmp, d)
    s = [x for x in r.symmetry if x["pair"][0] == "repeatL"][0]
    check("sym: wrap near +/-180 mirror (-179/+179) passes", s["ok"] and close(s["yaw_mirror_deg"], 0.0), s)
    d = rig(); set_pose(d, "repeatL", yaw=175.0); set_pose(d, "repeatR", yaw=185.0)
    r = run(tmp, d)
    check("sym: wrap case 175/185 is asymmetric", "sym_yaw" in errs(r) or "sym_side_yaw" in errs(r), errs(r))

    # tolerance boundaries
    d = rig(); get(d, "pillarR")["pos_m"][0] = 0.88 + 0.01
    check("sym: lateral error exactly pos_tol (0.01) passes", "sym_lateral" not in errs(run(tmp, d)))
    d = rig(); get(d, "pillarR")["pos_m"][0] = 0.88 + 0.0101
    check("sym: lateral error 0.0101 > pos_tol fails", "sym_lateral" in errs(run(tmp, d)))
    d = rig(); set_pose(d, "pillarR", yaw=78.1)
    check("sym: yaw error exactly angle_tol (0.1) passes", "sym_yaw" not in errs(run(tmp, d)))
    d = rig(); set_pose(d, "pillarR", yaw=78.11)
    check("sym: yaw error 0.11 > angle_tol fails", "sym_yaw" in errs(run(tmp, d)))
    d = rig(); get(d, "pillarR")["pos_m"][0] = 0.93
    check("sym: custom pos_tol 0.1 accepts 0.05 error",
          "sym_lateral" not in errs(V.validate_rig(write(tmp, d), tolerances=V.Tolerances(pos_tol_m=0.1))))

    # center cameras: narrow +0.03 / wide -0.03 are not pairs, no false positive
    r = run(tmp, rig())
    check("sym: center cams (narrow/main/wide/rear) not paired, no false positive", r.ok and r.unpaired_side_cameras == []
          and sorted(p["pair"][0] for p in r.symmetry) == ["pillarL", "repeatL"])
    d = rig(); d["cameras"].append(cam("fenderL", [-1.0, 2.0, 0.5], -40.0, -5.0, 50.0, [640, 480]))
    r = run(tmp, d)
    check("sym: unpaired fenderL -> warning", r.unpaired_side_cameras == ["fenderL"] and "unpaired_side_camera" in r.codes("warning"))
    d = rig()
    d["cameras"] += [cam("fenderL", [-1.0, 2.0, 0.5], -40.0, -5.0, 50.0, [640, 480]),
                    cam("fenderR", [1.0, 2.0, 0.5], 40.0, -5.0, 50.0, [640, 480])]
    r = run(tmp, d)
    check("sym: extra fenderL/R pair detected and symmetric", r.ok and len(r.symmetry) == 3, r.symmetry)


def _cov(specs):
    cams = [V.CameraSpec(cid, (0, 0, 0), yaw, 0.0, 60.0, 1, 1, hf) for cid, yaw, hf in specs]
    return V.coverage_map(cams, V.Tolerances())


def test_coverage(tmp):
    c = _cov([("a", 0, 100), ("b", 90, 100), ("c", 180, 100), ("d", 270, 100)])
    check("cov: 4x100 deg at 90 spacing -> full", c["full_360"] and close(c["covered_deg"], 360.0), c["covered_deg"])
    check("cov: seams overlap 10 each", all(close(s["overlap_deg"], 10.0) for s in c["seams"]) and len(c["seams"]) == 4, c["seams"])
    c = _cov([("a", 0, 90), ("b", 90, 90), ("c", 180, 90), ("d", 270, 90)])
    check("cov: touching seams overlap 0 -> full, degenerate seams", c["full_360"] and all(close(s["overlap_deg"], 0.0) for s in c["seams"]), c["seams"])
    rep = V.ValidationReport(source="x")
    V.check_coverage(rep, [V.CameraSpec(cid, (0, 0, 0), y, 0.0, 60.0, 1, 1, h) for cid, y, h in
                           [("a", 0, 90), ("b", 90, 90), ("c", 180, 90), ("d", 270, 90)]])
    check("cov: zero-overlap seam flagged degenerate_seam (warning)", rep.codes("warning").count("degenerate_seam") == 4, rep.codes())
    c = _cov([("a", 0, 80), ("b", 90, 90), ("c", 180, 90), ("d", 270, 90)])
    bs = c["blind_spots"]
    check("cov: narrow gap detected", len(bs) == 2 and all(close(b["width_deg"], 5.0) for b in bs), bs)
    check("cov: gap positions [40,45] and [-45,-40]", sorted(round(b["start_deg"], 6) for b in bs) == [-45.0, 40.0], bs)
    check("cov: covered = 350", close(c["covered_deg"], 350.0), c["covered_deg"])
    # wrap across +/-180: one camera centred at 180 covering [130, 230]; gap merges across 0/360? build rear gap
    c = _cov([("f", 0, 300)])
    bs = c["blind_spots"]
    check("cov: single 300deg cam -> blind 60 across rear", len(bs) == 1 and close(bs[0]["width_deg"], 60.0)
          and close(abs(bs[0]["start_deg"]), 150.0), bs)
    check("cov: single cam seam = hfov-360", len(c["seams"]) == 1 and close(c["seams"][0]["overlap_deg"], -60.0), c["seams"])
    c = _cov([("f", 0, 360)])
    check("cov: single 360 cam -> full", c["full_360"] and close(c["seams"][0]["overlap_deg"], 0.0))
    c = _cov([("r", 180, 80), ("f", 0, 300)])
    check("cov: rear cam across +/-180 closes wrap gap", c["full_360"], c["blind_spots"])
    c = _cov([("r", 180, 30), ("f", 0, 300)])
    bs = c["blind_spots"]
    check("cov: rear 30 leaves two 15 deg gaps", len(bs) == 2 and all(close(b["width_deg"], 15.0) for b in bs), bs)
    c = _cov([("a", 170, 40), ("b", -170, 40), ("c", 0, 300)])
    check("cov: intervals straddling +/-180 union", c["full_360"], c)
    c = _cov([])
    check("cov: no cameras -> blind 360", len(c["blind_spots"]) == 1 and close(c["blind_spots"][0]["width_deg"], 360.0), c)
    # redundant overlapping front cameras
    c = _cov([("wide", 0, 120), ("narrow", 0, 30), ("main", 0, 45), ("l", -120, 140), ("r", 120, 140), ("rear", 180, 140)])
    red = {x["id"]: x["inside"] for x in c["redundant"]}
    check("cov: redundant narrow/main inside wide", red.get("narrow") == "wide" and red.get("main") == "wide", red)
    # brute-force cross-check against fine sampling
    import random
    rng = random.Random(7)
    worst = 0.0
    for _ in range(40):
        specs = [(f"c{k}", rng.uniform(-180, 180), rng.uniform(5, 170)) for k in range(rng.randint(1, 8))]
        cm = _cov(specs)
        N = 36000
        hit = 0
        for k in range(N):
            a = -180 + (k + 0.5) * 360.0 / N
            if any(abs(V.wrap180(a - y)) <= h / 2 for _, y, h in specs):
                hit += 1
        worst = max(worst, abs(hit * 360.0 / N - cm["covered_deg"]))
    check("cov: exact union matches 0.01 deg sampling on 40 random rigs", worst < 0.02, worst)

    # via full pipeline: shrink pillarR fov -> blind spot
    d = rig(); get(d, "pillarR")["fov_v"] = 40.0
    get(d, "pillarR")["intrinsics"]["fy"] = 240 / math.tan(math.radians(20))
    r = run(tmp, d)
    check("cov: pipeline flags blind spot as error", (not r.ok) and "blind_spot" in errs(r), r.codes())
    d = rig(); set_pose(d, "repeatR", yaw=120.0)
    r = run(tmp, d)
    check("cov: repeatR yaw 120 -> seam/blind issues", not r.ok, r.codes())


def make_clip(tmp: Path, jpeg_cam=None, dims_override=None, drop_dir=None, rows=6, state_mut=None) -> Path:
    clip = tmp / "clip"
    clip.mkdir(exist_ok=True)
    doc = rig()
    write(clip, doc)
    ids = [c[0] for c in RIG]
    for cid in ids:
        if cid == drop_dir:
            continue
        dd = clip / "raw" / cid / "000"
        dd.mkdir(parents=True, exist_ok=True)
        c = get(doc, cid)
        w, h = (dims_override or {}).get(cid, c["resolution"])
        for k in range(rows):
            if cid == jpeg_cam:
                (dd / f"{k:06d}.jpg").write_bytes(jpeg_header(w, h))
            else:
                (dd / f"{k:06d}.png").write_bytes(png_header(w, h))
    lines = []
    for k in range(rows):
        row = {"i": k, "t": 1000.0 + 0.1 * k, "ego": {"speed_mps": 3.0, "pos": [1.0, 2.0, 3.0]},
               "cams": {cid: {"file": f"raw/{cid}/000/{k:06d}." + ("jpg" if cid == jpeg_cam else "png"),
                              "shape": [get(doc, cid)["resolution"][1], get(doc, cid)["resolution"][0], 3],
                              "yaw_deg": get(doc, cid)["yaw_deg"]} for cid in ids}}
        row["cams"]["chase"] = {"file": f"raw/chase/000/{k:06d}.png", "shape": [360, 640, 3]}
        lines.append(row)
    if state_mut:
        state_mut(lines)
    (clip / "state.jsonl").write_text("".join((l if isinstance(l, str) else json.dumps(l)) + "\n" for l in lines))
    return clip


def test_state_frames(tmp):
    check("png header parse", V.image_size(_wb(tmp, "a.png", png_header(640, 360))) == (640, 360))
    check("jpeg header parse", V.image_size(_wb(tmp, "a.jpg", jpeg_header(320, 240))) == (320, 240))
    import numpy as np
    np.save(tmp / "a.npy", np.zeros((12, 16, 3), dtype=np.uint8))
    check("npy header parse", V.image_size(tmp / "a.npy") == (16, 12))
    check("garbage header -> None", V.image_size(_wb(tmp, "g.bin", b"not an image")) is None)

    (tmp / "ok").mkdir()
    clip = make_clip(tmp / "ok")
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: valid synthetic clip passes", r.ok and not errs(r), r.codes())
    check("state/frames: 6 rows audited", r.state_audit["rows"] == 6, r.state_audit)
    check("state/frames: chase missing files only warning", "state_file_missing" in r.codes("warning")
          and "frames_dir_missing_recording_only" in r.codes("info"))
    check("state/frames: frames-dir accepts raw/ directly",
          V.validate_rig(clip / "cameras.json", None, clip / "raw").ok)

    base = tmp / "jpg"; base.mkdir()
    clip = make_clip(base, jpeg_cam="rear")
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: JPEG frames dims read", r.ok and r.frames_audit["cameras"]["rear"]["sampled_dims"] == [[640, 360]], r.codes())

    base = tmp / "dim"; base.mkdir()
    clip = make_clip(base, dims_override={"pillarL": (320, 240)})
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: mismatched image dims -> frame_dim_mismatch", "frame_dim_mismatch" in errs(r) and not r.ok, r.codes())

    base = tmp / "nodir"; base.mkdir()
    clip = make_clip(base, drop_dir="repeatR")
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: missing camera dir -> frames_dir_missing", "frames_dir_missing" in errs(r), r.codes())
    check("state/frames: declared files missing for rig cam -> error", "state_file_missing" in errs(r), r.codes())

    base = tmp / "nan"; base.mkdir()
    def nan_mut(lines):
        lines[2]["ego"]["speed_mps"] = float("nan")
    clip = make_clip(base, state_mut=nan_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: NaN in state -> state_non_finite", "state_non_finite" in errs(r), r.codes())

    base = tmp / "inf"; base.mkdir()
    def inf_mut(lines):
        lines[1]["ego"]["pos"][0] = float("inf")
    clip = make_clip(base, state_mut=inf_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: Inf nested in state -> state_non_finite", "state_non_finite" in errs(r), r.codes())

    base = tmp / "mono"; base.mkdir()
    def mono_mut(lines):
        lines[3]["t"] = lines[2]["t"] - 0.01
    clip = make_clip(base, state_mut=mono_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: non-monotonic t -> error", "state_time_not_monotonic" in errs(r), r.codes())

    base = tmp / "dup"; base.mkdir()
    def dup_mut(lines):
        lines[3]["t"] = lines[2]["t"]
    clip = make_clip(base, state_mut=dup_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: duplicate t (not strictly increasing) -> error", "state_time_not_monotonic" in errs(r), r.codes())

    base = tmp / "idx"; base.mkdir()
    def idx_mut(lines):
        lines[4]["i"] = 1
    clip = make_clip(base, state_mut=idx_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: non-monotonic i -> error", "state_index_not_monotonic" in errs(r), r.codes())

    base = tmp / "bad"; base.mkdir()
    def bad_mut(lines):
        lines[2] = "{broken"
        lines[3] = "[1, 2]"
    clip = make_clip(base, state_mut=bad_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: invalid JSON lines -> state_json", errs(r).count("state_json") == 2, r.codes())

    base = tmp / "shape"; base.mkdir()
    def shape_mut(lines):
        lines[1]["cams"]["wide"]["shape"] = [480, 640, 3]
    clip = make_clip(base, state_mut=shape_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: state shape mismatch -> error", "state_shape_mismatch" in errs(r), r.codes())

    base = tmp / "esc"; base.mkdir()
    def esc_mut(lines):
        lines[1]["cams"]["main"]["file"] = "../outside.png"
    clip = make_clip(base, state_mut=esc_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: declared path escaping clip -> state_file_escape", "state_file_escape" in errs(r), r.codes())

    base = tmp / "drift"; base.mkdir()
    def drift_mut(lines):
        lines[1]["cams"]["main"]["yaw_deg"] = 3.0
    clip = make_clip(base, state_mut=drift_mut)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: per-row calib drift -> warning", r.ok and "state_calib_drift" in r.codes("warning"), r.codes())

    base = tmp / "empty"; base.mkdir()
    clip = make_clip(base)
    (clip / "state.jsonl").write_text("")
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("state/frames: empty state.jsonl -> state_empty", "state_empty" in errs(r), r.codes())


def _wb(tmp: Path, name: str, data: bytes) -> Path:
    p = tmp / name
    p.write_bytes(data)
    return p


def test_cli(tmp):
    good = write(tmp, rig(), "good.json")
    p = cli(good)
    check("cli: valid -> exit 0", p.returncode == 0 and "PASS" in p.stdout, (p.returncode, p.stderr[-300:]))
    p = cli(good, "--json")
    try:
        j = json.loads(p.stdout)
        ok = j["ok"] is True and j["coverage"]["full_360"] is True
    except Exception:
        ok = False
    check("cli: --json valid JSON, exit 0", p.returncode == 0 and ok, p.stdout[:200])
    d = rig(); get(d, "pillarR")["pos_m"][0] = 1.2
    bad = write(tmp, d, "bad.json")
    p = cli(bad)
    check("cli: symmetry failure -> exit 1", p.returncode == 1, p.returncode)
    p = cli(bad, "--json")
    check("cli: failure --json still JSON with ok=false", p.returncode == 1 and json.loads(p.stdout)["ok"] is False)
    p = cli(tmp / "does_not_exist.json")
    check("cli: missing file -> exit 2", p.returncode == 2, (p.returncode, p.stderr))
    p = cli()
    check("cli: no args -> exit 2", p.returncode == 2, p.returncode)
    p = cli(good, "--bogus")
    check("cli: unknown flag -> exit 2", p.returncode == 2, p.returncode)
    p = cli(good, "--state-jsonl", tmp / "nope.jsonl")
    check("cli: missing state.jsonl -> exit 2", p.returncode == 2, p.returncode)
    p = cli(good, "--frames-dir", tmp / "nope_dir")
    check("cli: missing frames dir -> exit 2", p.returncode == 2, p.returncode)
    p = cli(good, "--pos-tol", "nan")
    check("cli: NaN tolerance -> exit 2", p.returncode == 2, p.returncode)
    p = cli(good, "--angle-tol", "-1")
    check("cli: negative tolerance -> exit 2", p.returncode == 2, p.returncode)
    mal = write(tmp, "{oops", "mal.json")
    check("cli: malformed JSON -> exit 1", cli(mal).returncode == 1)
    d = rig(); del get(d, "main")["direction"]
    warn = write(tmp, d, "warn.json")
    check("cli: warning only -> exit 0 without --strict", cli(warn).returncode == 0)
    check("cli: warning only -> exit 1 with --strict", cli(warn, "--strict").returncode == 1)
    d = rig(); get(d, "pillarR")["pos_m"][0] = 0.93
    tol = write(tmp, d, "tol.json")
    check("cli: --pos-tol 0.1 accepts 0.05 m error", cli(tol, "--pos-tol", "0.1").returncode == 0 and cli(tol).returncode == 1)


def _npy(hdr: bytes, major: int = 1) -> bytes:
    if major == 1:
        return b"\x93NUMPY\x01\x00" + len(hdr).to_bytes(2, "little") + hdr
    return b"\x93NUMPY" + bytes([major, 0]) + len(hdr).to_bytes(4, "little") + hdr


def cam_errs(rep, cid):
    return [i.code for i in rep.issues if i.camera == cid and i.severity == "error"]


def test_r2_regressions(tmp):
    # ---- Major 1: chase warnings must not silence rig-camera missing-file errors
    base = tmp / "cap"; base.mkdir()
    d = rig(); write(base, d)
    rows = [{"i": k, "t": 0.1 * k, "cams": {"chase": {"file": f"raw/chase/{k:04d}.png"}}} for k in range(7)]
    rows.append({"i": 7, "t": 0.7, "cams": {"main": {"file": "raw/main/0007.png"}}})
    rows.append({"i": 8, "t": 0.8, "cams": {"wide": {"file": "raw/wide/0008.png"}}})
    (base / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = V.validate_rig(base / "cameras.json", base / "state.jsonl")
    check("R2-1: 7 missing chase + missing main/wide -> main & wide errors, ok=False",
          (not r.ok) and "main" in [i.camera for i in r.issues if i.code == "state_file_missing" and i.severity == "error"]
          and "wide" in [i.camera for i in r.issues if i.code == "state_file_missing" and i.severity == "error"], r.codes())
    check("R2-1: chase missing still reported as warnings", "chase" in [i.camera for i in r.issues if i.code == "state_file_missing" and i.severity == "warning"])
    p = cli(base / "cameras.json", "--state-jsonl", base / "state.jsonl")
    check("R2-1: CLI exit 1", p.returncode == 1, p.returncode)

    # real clip015 shape: chase warnings first, then a rig miss
    # ---- Major 2: cross-check with only one of yaw/pitch present
    d = rig(); c = get(d, "narrow"); del c["pitch_deg"]
    c["direction"] = [1.0, 0.0, 0.0]; c["up"] = [0.0, 0.0, 1.0]
    r = run(tmp, d)
    check("R2-2: yaw_deg only, direction 90 deg off -> dir_mismatch", "dir_mismatch" in cam_errs(r, "narrow") and not r.ok, cam_errs(r, "narrow"))
    d = rig(); c = get(d, "narrow"); del c["yaw_deg"]
    dd, uu = V.yaw_pitch_to_dir_up(0.0, 45.0); c["direction"], c["up"] = list(dd), list(uu)
    r = run(tmp, d)
    check("R2-2: pitch_deg only, direction 49 deg off -> dir_mismatch", "dir_mismatch" in cam_errs(r, "narrow") and not r.ok, cam_errs(r, "narrow"))
    d = rig(); c = get(d, "narrow"); del c["yaw_deg"]
    dd, uu = V.yaw_pitch_to_dir_up(0.0, -4.0); dd, uu = V.yaw_pitch_to_dir_up(30.0, -4.0)
    # up inconsistent with pitch? use correct pitch but rolled up: rotate up about direction
    c["direction"], c["up"] = list(dd), list(uu)
    r = run(tmp, d)
    check("R2-2: pitch_deg only, consistent direction passes", "dir_mismatch" not in cam_errs(r, "narrow"), cam_errs(r, "narrow"))
    d = rig(); c = get(d, "pillarL"); del c["pitch_deg"]
    r = run(tmp, d)
    check("R2-2: pitch omitted but consistent -> passes", r.ok, r.codes())
    d = rig(); c = get(d, "pillarL"); del c["yaw_deg"]
    r = run(tmp, d)
    check("R2-2: yaw omitted but consistent -> passes", r.ok, r.codes())

    # ---- Minor 3: camera id path traversal in frames audit
    base = tmp / "trav"; outside = base / "outside"; frames = base / "clip" / "frames"
    outside.mkdir(parents=True); frames.mkdir(parents=True)
    (outside / "0000.png").write_bytes(png_header(640, 480))
    d = rig(chase=False); get(d, "narrow")["id"] = "../../outside"
    write(base / "clip", d)
    r = V.validate_rig(base / "clip" / "cameras.json", frames_dir=frames)
    info = (r.frames_audit or {}).get("cameras", {}).get("../../outside", {})
    check("R2-3: id '../../outside' cannot escape frames_dir", info.get("dir") is None and "frames_dir_missing" in errs(r), info)
    base = tmp / "trav2"; outside = base / "outside"; clip = base / "clip"; frames = clip / "raw"
    outside.mkdir(parents=True); frames.mkdir(parents=True)
    (outside / "0000.png").write_bytes(png_header(640, 480))
    os.symlink(outside, frames / "narrow")
    write(clip, rig(chase=False))
    r = V.validate_rig(clip / "cameras.json", frames_dir=clip)
    info = (r.frames_audit or {}).get("cameras", {}).get("narrow", {})
    check("R2-3: symlinked camera dir escaping frames_dir rejected", info.get("dir") is None, info)

    # ---- Minor 4: invalid UTF-8 state.jsonl
    base = tmp / "utf8"; base.mkdir(); write(base, rig(chase=False))
    (base / "state.jsonl").write_bytes(b"\xff\xfe\x00\x01not utf8\n")
    try:
        r = V.validate_rig(base / "cameras.json", base / "state.jsonl")
        ok = (not r.ok) and "state_encoding" in errs(r)
    except Exception as e:
        ok = False; r = None
    check("R2-4: non-UTF-8 state.jsonl -> state_encoding error, no crash", ok, None if r is None else r.codes())
    p = cli(base / "cameras.json", "--state-jsonl", base / "state.jsonl", "--json")
    check("R2-4: CLI non-UTF-8 state -> exit 1 + JSON", p.returncode == 1 and json.loads(p.stdout)["ok"] is False, (p.returncode, p.stderr[-200:]))

    # ---- Minor 5: malformed NPY headers
    bad_npys = {
        "truncated 6-byte": b"\x93NUMPY",
        "truncated 8-byte": b"\x93NUMPY\x01\x00",
        "non-dict header": _npy(b"123\n"),
        "int shape": _npy(b"{'shape': 42}\n"),
        "string shape": _npy(b"{'shape': 'abc'}\n"),
        "corrupt header": _npy(b"{'shape': (4,\n"),
        "negative dim": _npy(b"{'shape': (-4, 8)}\n"),
        "bool dim": _npy(b"{'shape': (True, 8)}\n"),
        "float dim": _npy(b"{'shape': (4.0, 8)}\n"),
        "bad version": b"\x93NUMPY\x09\x00\x04\x00{}\n",
        "v2 truncated len": b"\x93NUMPY\x02\x00\x04\x00",
    }
    for name, data in bad_npys.items():
        pth = _wb(tmp, "bad.npy", data)
        try:
            sz = V.image_size(pth); crashed = False
        except Exception as e:
            sz = None; crashed = True
        check(f"R2-5: npy {name} -> None, no crash", sz is None and not crashed, sz)
    import numpy as np
    np.save(tmp / "v3.npy", np.zeros((12, 16), dtype=np.float32))
    check("R2-5: valid npy still parsed", V.image_size(tmp / "v3.npy") == (16, 12))
    base = tmp / "npyclip"; (base / "raw" / "narrow").mkdir(parents=True)
    (base / "raw" / "narrow" / "0000.npy").write_bytes(b"\x93NUMPY")
    write(base, rig(chase=False))
    try:
        r = V.validate_rig(base / "cameras.json", frames_dir=base)
        ok = "frame_unreadable" in cam_errs(r, "narrow")
    except Exception:
        ok = False; r = None
    check("R2-5: truncated npy frame -> frame_unreadable", ok, None if r is None else r.codes())

    # ---- Minor 6: overflow in symmetry never breaks --json
    d = rig(); get(d, "pillarL")["pos_m"][0] = -1e308; get(d, "pillarR")["pos_m"][0] = -1e308
    pth = write(tmp, d, "huge.json")
    r = V.validate_rig(pth)
    try:
        js = json.dumps(r.to_dict(), allow_nan=False); ok = True
    except ValueError:
        ok = False
    sym = [x for x in r.symmetry if x["pair"][0] == "pillarL"]
    check("R2-6: pos 1e308 overflow -> report strict-JSON safe", ok)
    check("R2-6: overflow reported as sym_non_finite/sym error and not ok",
          (not r.ok) and sym and sym[0]["lateral_mirror_m"] is None or any(v is None for v in (sym[0].values() if sym else [])), sym)
    p = cli(pth, "--json")
    check("R2-6: CLI --json with 1e308 -> exit 1, valid JSON", p.returncode == 1 and json.loads(p.stdout)["ok"] is False, (p.returncode, p.stderr[-200:]))
    d = rig(); get(d, "repeatL")["pos_m"] = [-1e308, 1e308, -1e308]; get(d, "repeatR")["pos_m"] = [1e308, -1e308, 1e308]
    get(d, "repeatL")["yaw_deg"] = -1e308; get(d, "repeatR")["fov_v"] = 1e308
    p = cli(write(tmp, d, "huge2.json"), "--json")
    try:
        json.loads(p.stdout); ok = p.returncode == 1
    except Exception:
        ok = False
    check("R2-6: CLI --json with huge pos/yaw/fov -> exit 1, valid JSON", ok, (p.returncode, p.stderr[-200:]))

    # ---- M10: up_mismatch with matching direction and rolled unit/orthogonal up
    d = rig(); c = get(d, "main")
    dd = np.array(c["direction"]); uu = np.array(c["up"])
    right = np.cross(dd, uu)
    ang = math.radians(20.0)
    rolled = math.cos(ang) * uu + math.sin(ang) * right  # rotate up about direction: unit, orthogonal, same handedness
    c["up"] = [float(x) for x in rolled]
    r = run(tmp, d)
    e = cam_errs(r, "main")
    check("R2-7 (M10): rolled up with correct direction -> up_mismatch", "up_mismatch" in e and "dir_mismatch" not in e
          and "not_orthogonal" not in e and "up_not_unit" not in e and "left_handed" not in e, e)

    # ---- M11: near == far
    d = rig(); get(d, "main")["near_m"] = 300.0; get(d, "main")["far_m"] = 300.0
    r = run(tmp, d)
    check("R2-8 (M11): near_m == far_m -> range", "range" in cam_errs(r, "main"), cam_errs(r, "main"))

    # ---- M15: sym_side_pos on L only (both at +X)
    d = rig(); get(d, "pillarL")["pos_m"][0] = 0.88
    r = run(tmp, d)
    side = [(i.code, i.camera) for i in r.issues if i.code == "sym_side_pos"]
    check("R2-9 (M15): pillarL at +X -> sym_side_pos on pillarL", ("sym_side_pos", "pillarL") in side and not r.ok, side)

    # ---- M16: sym_side_yaw on L only (both positive yaw)
    d = rig(); set_pose(d, "pillarL", yaw=78.0)
    r = run(tmp, d)
    side = [(i.code, i.camera) for i in r.issues if i.code == "sym_side_yaw"]
    check("R2-10 (M16): pillarL yaw +78 -> sym_side_yaw on pillarL", ("sym_side_yaw", "pillarL") in side and not r.ok, side)

    # ---- M18: blind spot straddling 0/360 merged
    c = _cov([("r", 180.0, 200.0)])
    bs = c["blind_spots"]
    check("R2-11 (M18): single rear cam hfov 200 -> one merged 160 deg blind spot across 0", len(bs) == 1 and close(bs[0]["width_deg"], 160.0)
          and close(bs[0]["start_deg"], -80.0) and close(bs[0]["end_deg"], 80.0)
          and close(bs[0]["start_360"], 280.0) and close(bs[0]["end_360"], 440.0), bs)
    check("R2-11 (M18): covered = 200", close(c["covered_deg"], 200.0), c["covered_deg"])
    rep = V.ValidationReport(source="x", tolerances=V.Tolerances(max_blind_deg=160.0))
    V.check_coverage(rep, [V.CameraSpec("r", (0, 0, 0), 180.0, 0.0, 60.0, 1, 1, 200.0)])
    check("R2-11 (M18): --max-blind 160 -> merged blind spot is a warning", "blind_spot" in rep.codes("warning") and "blind_spot" not in rep.codes("error"), rep.codes())
    rep = V.ValidationReport(source="x", tolerances=V.Tolerances(max_blind_deg=159.9))
    V.check_coverage(rep, [V.CameraSpec("r", (0, 0, 0), 180.0, 0.0, 60.0, 1, 1, 200.0)])
    check("R2-11 (M18): --max-blind 159.9 -> merged blind spot is an error", "blind_spot" in rep.codes("error"), rep.codes())

    # ---- M23: duplicate i
    base = tmp / "dupi"; base.mkdir()
    def dupi(lines):
        lines[3]["i"] = lines[2]["i"]
    clip = make_clip(base, state_mut=dupi)
    r = V.validate_rig(clip / "cameras.json", clip / "state.jsonl", clip)
    check("R2-12 (M23): duplicate i == prev_i -> state_index_not_monotonic", "state_index_not_monotonic" in errs(r), r.codes())

    # ---- Nit 13: intrinsics codes
    for k, val, code in (("fy", -100.0, "range"), ("fy", 0.0, "range"), ("fx", -1.0, "range"), ("fx", 0, "range"),
                         ("fy", float("nan"), "non_finite"), ("fx", float("inf"), "non_finite"),
                         ("fy", True, "type"), ("fx", "a", "type"), ("cx", True, "type"), ("cy", float("nan"), "non_finite")):
        d = rig(); get(d, "narrow")["intrinsics"][k] = val
        r = run(tmp, d)
        e = cam_errs(r, "narrow")
        check(f"R2-13: intrinsics.{k}={val!r} -> {code}", code in e and not (code != "non_finite" and "non_finite" in e), e)

    # ---- Nit 14: bool shape
    base = tmp / "bshape"; base.mkdir()
    d = rig(chase=False); get(d, "narrow")["resolution"] = [1, 1]
    write(base, d)
    (base / "state.jsonl").write_text(json.dumps({"i": 0, "t": 0.0, "cams": {"narrow": {"shape": [True, True, 3]}}}) + "\n")
    r = V.validate_rig(base / "cameras.json", base / "state.jsonl")
    check("R2-14: state shape [True, True] rejected vs resolution [1, 1]", "state_shape_mismatch" in errs(r), r.codes())
    base = tmp / "fshape"; base.mkdir()
    write(base, rig(chase=False))
    (base / "state.jsonl").write_text(json.dumps({"i": 0, "t": 0.0, "cams": {"main": {"shape": [480.0, 640, 3]}}}) + "\n")
    r = V.validate_rig(base / "cameras.json", base / "state.jsonl")
    check("R2-14: state shape with float entry rejected", "state_shape_mismatch" in errs(r), r.codes())

    # ---- defensive sweep: bool i, bool t handled; NUL id; huge values JSON-safe
    base = tmp / "sweep"; base.mkdir()
    write(base, rig(chase=False))
    (base / "state.jsonl").write_text(json.dumps({"i": True, "t": True, "cams": {}}) + "\n")
    r = V.validate_rig(base / "cameras.json", base / "state.jsonl")
    check("sweep: bool t in state -> state_time_missing", "state_time_missing" in errs(r), r.codes())
    for field_, val in (("yaw_deg", 1e308), ("pitch_deg", -1e308)):
        d = rig(); get(d, "main")[field_] = val
        p = cli(write(tmp, d, "sweep.json"), "--json")
        try:
            json.loads(p.stdout); ok = p.returncode in (0, 1)
        except Exception:
            ok = False
        check(f"sweep: {field_}={val} -> CLI --json valid, no crash", ok, (p.returncode, p.stderr[-200:]))
    d = rig(); get(d, "main")["id"] = "main\u0000x"
    base = tmp / "nul"; (base / "raw").mkdir(parents=True); write(base, d)
    p = cli(base / "cameras.json", "--frames-dir", base, "--json")
    check("sweep: NUL in camera id with frames -> no crash", p.returncode in (0, 1), (p.returncode, p.stderr[-200:]))


def test_r3_regressions(tmp):
    # ---- R2 minor 1: huge yaw on both sides of a pair overflowed wrap180 -> ValueError
    for a, b in ((1e308, 1e308), (-1e308, -1e308), (1e308, -1e308), (-1e308, 1e308)):
        d = rig(); get(d, "pillarL")["yaw_deg"] = a; get(d, "pillarR")["yaw_deg"] = b
        pth = write(tmp, d, "hugeyaw.json")
        try:
            r = V.validate_rig(pth)
            crashed = None
        except Exception as e:
            r = None; crashed = repr(e)
        check(f"R3-1: pillar yaw {a}/{b} -> no crash", crashed is None, crashed)
        if a == b and r is not None:
            sym = [s for s in r.symmetry if s["pair"][0] == "pillarL"]
            check(f"R3-1: pillar yaw {a}/{b} -> sym_non_finite error, yaw_mirror_deg None, ok=False",
                  (not r.ok) and "sym_non_finite" in errs(r) and sym and sym[0]["yaw_mirror_deg"] is None, r.codes())
        p = cli(pth, "--json")
        try:
            j = json.loads(p.stdout); ok = p.returncode == 1 and j["ok"] is False
        except Exception:
            ok = False
        check(f"R3-1: CLI --json pillar yaw {a}/{b} -> exit 1, strict JSON report", ok, (p.returncode, p.stderr[-200:]))
    for f in (V.wrap180, V._norm360):
        for v in (float("inf"), float("-inf")):
            try:
                out = f(v); ok = not math.isfinite(out)
            except Exception:
                ok = False
            check(f"R3-1: {f.__name__}({v}) does not raise", ok)
    check("R3-1: wrap180 still wraps finite values", V.wrap180(190.0) == -170.0 and V.wrap180(-180.0) == 180.0
          and V._norm360(-90.0) == 270.0)
    d = rig(); get(d, "repeatL")["yaw_deg"] = 1e308; get(d, "repeatR")["yaw_deg"] = 1e308
    get(d, "repeatL")["pitch_deg"] = -1e308
    p = cli(write(tmp, d, "hugeyaw2.json"), "--json")
    try:
        json.loads(p.stdout); ok = p.returncode == 1
    except Exception:
        ok = False
    check("R3-1: CLI --json repeat yaw/pitch 1e308 -> exit 1, strict JSON", ok, (p.returncode, p.stderr[-200:]))

    # ---- R2 minor 4: sym_non_finite severity must be error
    d = rig(); get(d, "pillarL")["pos_m"][0] = -1e308; get(d, "pillarR")["pos_m"][0] = -1e308
    r = run(tmp, d)
    sev = [i.severity for i in r.issues if i.code == "sym_non_finite"]
    check("R3-4 (R2M14): sym_non_finite reported with severity error", sev and all(x == "error" for x in sev) and not r.ok, sev)
    d = rig(); get(d, "pillarL")["yaw_deg"] = 1e308; get(d, "pillarR")["yaw_deg"] = 1e308
    r = run(tmp, d)
    sev = [i.severity for i in r.issues if i.code == "sym_non_finite"]
    check("R3-4: yaw-overflow sym_non_finite severity error", sev and all(x == "error" for x in sev), sev)

    # ---- R2 minors 2/3: NPY versions
    body = b"{'descr': '|u1', 'fortran_order': False, 'shape': (12, 16, 3), }"
    v1 = b"\x93NUMPY\x01\x00" + len(body).to_bytes(2, "little") + body
    check("R3-2: valid NPY v1 parsed", V.image_size(_wb(tmp, "v1.npy", v1)) == (16, 12))
    for major in (2, 3):
        vn = b"\x93NUMPY" + bytes([major, 0]) + len(body).to_bytes(4, "little") + body
        check(f"R3-2 (R2M12): valid NPY v{major} parsed", V.image_size(_wb(tmp, f"v{major}.npy", vn)) == (16, 12),
              V.image_size(tmp / f"v{major}.npy"))
    big = body + b" " * 70000
    v2big = b"\x93NUMPY\x02\x00" + len(big).to_bytes(4, "little") + big
    check("R3-2: NPY v2 with >64 KiB header parsed", V.image_size(_wb(tmp, "v2big.npy", v2big)) == (16, 12))
    for major in (0, 4, 9, 255):
        unk = b"\x93NUMPY" + bytes([major, 0]) + len(body).to_bytes(2, "little") + body
        check(f"R3-3 (R2M13): NPY version {major} with valid v1 body -> None",
              V.image_size(_wb(tmp, f"u{major}.npy", unk)) is None)
    base = tmp / "npyv"; (base / "raw" / "narrow").mkdir(parents=True)
    (base / "raw" / "narrow" / "0000.npy").write_bytes(b"\x93NUMPY\x02\x00" + len(body).to_bytes(4, "little") + body)
    d = rig(chase=False); get(d, "narrow")["resolution"] = [16, 12]
    write(base, d)
    r = V.validate_rig(base / "cameras.json", frames_dir=base)
    check("R3-2: valid NPY v2 frame not reported unreadable", "frame_unreadable" not in cam_errs(r, "narrow"), cam_errs(r, "narrow"))


def test_isolation():
    src = CLI.read_text()
    tree = ast.parse(src)
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module:
            mods.add(n.module.split(".")[0])
    allowed = {"__future__", "argparse", "ast", "json", "math", "struct", "sys", "dataclasses", "pathlib", "typing", "numpy"}
    check("isolation: validator imports only stdlib + numpy", mods <= allowed, sorted(mods))


DEFAULT_REAL = [Path("/workspace/rv-preview/v2src/clip015")]


def real_clip(paths):
    clips: list[Path] = []
    for p in paths or DEFAULT_REAL:
        p = Path(p)
        if (p / "cameras.json").is_file():
            clips.append(p)
        elif p.is_dir():
            clips += sorted({c.parent for c in p.rglob("cameras.json")})
    gd = Path("/workspace/gvd-data")
    if not paths and gd.is_dir():
        clips += sorted({c.parent for c in gd.rglob("cameras.json")})
    if not clips:
        skip_check("real-clip", "no box clips with cameras.json present")
        return
    for clip in clips:
        st = clip / "state.jsonl"
        fr = clip if (clip / "raw").is_dir() else None
        try:
            r = V.validate_rig(clip / "cameras.json", st if st.is_file() else None, fr)
        except Exception as e:
            check(f"real-clip {clip}: audit runs", False, repr(e))
            continue
        cv = r.coverage or {}
        print(f"REAL {clip}: ok={r.ok} counts={r.counts()} cams={[c.id for c in r.cameras]} "
              f"pairs={[(s['pair'], s['ok']) for s in r.symmetry]} covered={cv.get('covered_deg')} "
              f"blind={cv.get('blind_spots')} seams={[(s['from'], s['to'], s['overlap_deg']) for s in cv.get('seams', [])]}", flush=True)
        for i in r.issues:
            if i.severity != "info":
                print(f"     [{i.severity}] {i.code} {i.camera or ''}: {i.message}", flush=True)
        # informational only: box copies may be partial extracts (frames stripped), so never fail on them
        print(f"     (informational: calibration errors={r.codes('error')})", flush=True)


def main(argv):
    real = "--real-clip" in argv
    paths = [a for a in argv[argv.index("--real-clip") + 1:] if not a.startswith("--")] if real else []
    with tempfile.TemporaryDirectory(prefix="cam_rig_validator_") as td:
        tmp = Path(td)
        test_convention()
        for fn in (test_canonical, test_schema, test_symmetry, test_coverage, test_state_frames, test_cli, test_r2_regressions, test_r3_regressions):
            sub = tmp / fn.__name__
            sub.mkdir()
            fn(sub)
        test_isolation()
        if real:
            real_clip(paths)
    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} checks passed, {n_fail} failed", flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
