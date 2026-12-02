#!/usr/bin/env python3
"""#297 AC (Skeptic r5 gate): a traffic-light lamp label is within 0.5 m (3-D) of the lamp head measured in depth.

Two checks:
* check_signal_stop_point_is_not_a_lamp (runs now): the map payload's traffic-light ``pos`` is the approach's STOP
  POINT on the stop bar (clip000 f10: on the bar paint, at road height), 4.8 / 8.4 m from the depth-measured heads.
  The labeler says so (``pos_kind = stop_point``) and must never present it as a lamp position.
* check_lamp_within_0p5m_of_depth_head: the gate itself, on the CapturedFrame contract (the recorder's
  ``cams.<cid>.cap_est`` + ``cap_clock``; the label is placed at ``cam_pose.camera_pose``, never the paired pose).
  BLOCKED until a stamped clip exists: set GVD_STAMPED_CLIP=<clip root> (state.jsonl, signals.jsonl, cameras.json,
  raw/main_sem, raw/main_depth) and GVD_REF_JBEAM=<the car's jbeam> (cameras are mounted about the body centreline,
  labels are ref-node frame: vehicle_origin.ref_right_of_centre_m, 0.33 m on the etk800). Today it would also FAIL: no recorded source carries a lamp-head position
  (labels carry the stop point only), so it asserts a ``head_pos`` on every lamp label first.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.collect import signal_labels as sl  # noqa: E402
from python.collect.cam_pose import camera_pose  # noqa: E402
from python.debug.vehicle_origin import ref_right_of_centre_m  # noqa: E402

LAMP_M = 0.5
SEM_TRAFFIC_SIGNALS = 25  # BeamNG semantic class id of signal heads (main_sem)
FIX = json.loads((ROOT / "tests" / "fixtures" / "michael_frames_r5" / "frames.json").read_text(encoding="utf-8"))
# clip000 f10 sem TRAFFIC_SIGNALS clusters back-projected with main_depth
# (/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa/raw/main_depth/000/000010.png), ego frame
# x right / y forward / z up at the PAIRED pose (speed 0.4 m/s, so <0.1 m of pose age); GVD pass-3 lamp sweep
# (/workspace/gvd-audits/pass3/out_lamp_sweep.json, i=10).
F10_HEADS = ((3.86, 17.85, 3.62), (-8.82, 34.58, 3.76))


def _raw(fr):
    return [{"instance": s["instance"], "pos": {"x": s["pos"][0], "y": s["pos"][1], "z": s["pos"][2]}, "state": "red"}
            for s in fr["signals"] if s["instance"].startswith("trafficLight")]


def _poly_dist(p: np.ndarray, poly: np.ndarray) -> float:
    best = math.inf
    for a, b in zip(poly[:-1], poly[1:]):
        d = b - a
        L2 = float(d @ d)
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a) @ d) / L2))
        best = min(best, float(np.hypot(*(p - (a + d * t)))))
    return best


def check_signal_stop_point_is_not_a_lamp() -> None:
    fr = FIX["frames"]["f3"]
    paint = [FIX["decals"][str(k)] for k in fr["decals"]]
    stop_paint = [np.asarray([q[:3] for q in d["nodes"]], dtype=float) for d in paint
                  if str(d.get("material") or "").lower() in {"line_white", "m_line_white"}]
    for s in fr["signals"]:
        if not s["instance"].startswith("trafficLight"):
            continue
        p = np.asarray(s["pos"][:3], dtype=float)
        best = min((_poly_dist(p[:2], n[:, :2]), float(np.min(np.abs(n[:, 2] - p[2])))) for n in stop_paint)
        assert best[0] <= 0.3 and best[1] <= 0.5, (s["instance"], "not on the stop paint at road height", best)
    rows = sl.labels_from_signals(_raw(fr), fr["pos"], fr["dir"])
    assert rows and all(r["pos_kind"] == sl.POS_KIND_STOP_POINT for r in rows), rows
    assert not any(k in r for r in rows for k in ("head_pos", "lamp_pos", "head")), rows
    near = [min(math.dist((r["x"], r["y"]), h[:2]) for r in rows) for h in F10_HEADS]
    assert min(near) > LAMP_M, near  # the stop point scored as a lamp would fail the gate by metres
    print(f"  lamp: map traffic-light pos = stop point on the bar (pos_kind=stop_point); "
          f"nearest label to each f10 depth head {near[0]:.1f} / {near[1]:.1f} m -> no lamp position exists")


def _heads_from_depth(root: Path, i: int, cams: dict, ref_right_m: float) -> list[np.ndarray]:
    """Lamp heads in the label (ref-node) frame: sem TRAFFIC_SIGNALS pixels x planar depth, camera about the body
    centreline (cameras.json pos_m), then shifted by the ref node's offset; median of each 2 m cell (>= 25 px)."""
    sem = cv2.imread(str(root / f"raw/main_sem/000/{i:06d}.png"), cv2.IMREAD_UNCHANGED)
    dep = cv2.imread(str(root / f"raw/main_depth/000/{i:06d}.png"), cv2.IMREAD_UNCHANGED)
    if sem is None or dep is None:
        return []
    c = cams["main"]
    K = c["intrinsics"]
    cd, cu, cp = np.asarray(c["direction"]), np.asarray(c["up"]), np.asarray(c["pos_m"])
    cr = np.cross(cd, cu)
    vs, us = np.nonzero(sem == SEM_TRAFFIC_SIGNALS)
    Z = dep[vs, us].astype(float) / 100.0
    ok = (Z > 0.5) & (Z < 80.0)
    vs, us, Z = vs[ok], us[ok], Z[ok]
    pv = cp + ((us + 0.5 - K["cx"]) * Z / K["fx"])[:, None] * cr - ((vs + 0.5 - K["cy"]) * Z / K["fy"])[:, None] * cu + Z[:, None] * cd
    pv[:, 0] -= ref_right_m  # body-centre x -> ref-node x (x_ref = x_body - ref_right_m: the ref node is ref_right_m right of the centreline)
    cells: dict[tuple[int, int], list[np.ndarray]] = {}
    for q in pv:
        cells.setdefault((int(q[0] // 2.0), int(q[1] // 2.0)), []).append(q)
    return [np.median(np.asarray(v), axis=0) for v in cells.values() if len(v) >= 25]


def check_lamp_within_0p5m_of_depth_head() -> None:
    root = os.environ.get("GVD_STAMPED_CLIP")
    if not root:
        print("  BLOCKED (not a pass): lamp <= 0.5 m gate needs a CapturedFrame-stamped clip (cams.main.cap_est); "
              "clip000 has none. Set GVD_STAMPED_CLIP to run it.")
        return
    jbeam = os.environ.get("GVD_REF_JBEAM")
    assert jbeam, "GVD_REF_JBEAM (the car's jbeam) is needed: labels are ref-node frame, cameras body-centre frame"
    ref_right_m, _src = ref_right_of_centre_m("", jbeam=jbeam)
    base = Path(root)
    rows = [json.loads(x) for x in (base / "state.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    sig = [json.loads(x) for x in (base / "signals.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    cams = {c["id"]: c for c in json.loads((base / "cameras.json").read_text(encoding="utf-8"))["cameras"]}
    checked = 0
    for i in range(len(rows)):
        got = camera_pose(rows, i, cam="main")
        if got["status"] != "camera" or i >= len(sig):
            continue
        heads = _heads_from_depth(base, i, cams, ref_right_m)
        if not heads:
            continue
        labels = [r for r in sl.labels_from_signals(sig[i].get("signals"), got["ego"]["pos"], got["ego"]["dir"])
                  if r.get("cls") == "traffic_light"]
        for r in labels:
            assert "head_pos" in r, ("no lamp-head position in the labels (pos is the stop point)", i, r)
        for h in heads:
            d = min(math.dist(r["head_pos"], h) for r in labels)
            assert d <= LAMP_M, (i, "lamp label off the depth head", d, h.tolist())
            checked += 1
    assert checked, "no frame with a camera pose at cap_est and a visible lamp head (unstamped clip?)"
    print(f"  lamp: {checked} depth heads within {LAMP_M} m of a lamp label (camera pose at cap_est)")


def main() -> int:
    check_signal_stop_point_is_not_a_lamp()
    check_lamp_within_0p5m_of_depth_head()
    print("test_lamp_head_r5: OK (lamp gate BLOCKED unless GVD_STAMPED_CLIP is set)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
