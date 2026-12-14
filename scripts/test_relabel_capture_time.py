#!/usr/bin/env python3
"""scripts/relabel_painted.py labels at the camera capture time, not state.t.

Synthetic straight road along +y with two painted lines that drift right by
0.1 m per metre of y, so the lane centre in the ego frame moves with the
along-track pose: a label taken at state.t and one taken at the camera
capture time differ.

* cams.main.t (wall clock, like row ``t``): pose by relabel_v103.frame_pose.
* cams.main.cap_est (perf clock, the #299 capture stamp): pose by
  capture_stamp.ego_pose_at on the ego perf reads.

Plain asserts, ``check``-style, so ``run_offline_suite.py`` runs it.
"""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.debug.lane_targets import lane_center_is_valid  # noqa: E402
from python.debug.painted_lanes import PaintedLanes  # noqa: E402
from scripts.relabel_painted import main as relabel_main  # noqa: E402

HALF = 1.75
DRIFT = 0.1  # lane centre moves +x by DRIFT * y
SPEED = 10.0


def _decal(x_at_0: float) -> dict:
    nodes = [[x_at_0 + DRIFT * y, float(y), 0.0, 0.2] for y in range(-40, 121, 5)]
    return {"class": "DecalRoad", "material": "line_white", "nodes": nodes}


def _write_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as z:
        body = "\n".join(json.dumps(_decal(x)) for x in (-HALF, HALF))
        z.writestr("levels/synth/main/MissionGroup/roads/items.level.json", body)


def _rows(main_cam) -> list[dict]:
    """Car drives along +y at 10 m/s, 0.2 s ticks: row k at y = 2 k, t = 100 + 0.2 k."""
    rows = []
    for k in range(6):
        t = 100.0 + 0.2 * k
        row = {
            "i": k, "t": t, "map": "synth", "segment": "synth#0",
            "ego": {"pos": [0.0, 2.0 * k, 0.0], "dir": [0.0, 1.0, 0.0], "speed_mps": SPEED, "yaw_rate": 0.0},
        }
        cam = main_cam(k, t)
        if cam is not None:
            row["cams"] = {"main": cam}
        rows.append(row)
    return rows


def _run(rows: list[dict]) -> list[dict]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_zip(root / "synth.zip")
        (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        assert relabel_main([str(root), "--zip", f"synth={root / 'synth.zip'}", "--out", "gt_painted.jsonl"]) == 0
        return [json.loads(x) for x in (root / "gt_painted.jsonl").read_text(encoding="utf-8").splitlines()]


def _label_at_y(y: float) -> list:
    """Painted label the labeler gives at the pose (x=0, y) heading +y (independent of relabel_painted)."""
    from python.debug.lane_targets import tech_from_painted

    lanes = PaintedLanes([
        {"material": "line_white", "nodes": _decal(-HALF)["nodes"]},
        {"material": "line_white", "nodes": _decal(HALF)["nodes"]},
    ])
    return tech_from_painted(lanes.lane_at([0.0, y, 0.0], [0.0, 1.0, 0.0]))["lane_gt"]


def _same(a: list, b: list, tol: float = 1e-3) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is not None or y is not None:
                return False
        elif x != x or y != y:  # NaN
            if (x != x) != (y != y):
                return False
        elif abs(x - y) > tol:
            return False
    return True


def check_cams_main_t() -> None:
    lag = 0.1  # camera frame 0.1 s before the state row: 1 m back at 10 m/s

    def cam(k: int, t: float):
        return {"t": t - lag, "file": f"raw/main/000/{k:06d}.png"}

    rows = _rows(cam)
    out = _run(rows)
    assert [r["i"] for r in out] == list(range(6)), out
    for k, rec in enumerate(out[1:], 1):
        cam_t = rows[k]["cams"]["main"]["t"]
        assert rec["tech"].get("gt_time") == "cams.main.t", (k, rec["tech"].get("gt_time"))
        assert rec.get("frame_t") == cam_t, (k, rec.get("frame_t"), cam_t)
        assert rec["t"] == rows[k]["t"]
        want_y = 2.0 * k - SPEED * lag
        pose = rec.get("pose") or {}
        assert pose.get("mode") == "interp", (k, pose)
        assert abs(pose["pos"][1] - want_y) < 1e-6, (k, pose["pos"], want_y)
        got = rec["tech"]["lane_gt"]
        assert lane_center_is_valid(rec["tech"]["lane_gt_valid"]), rec["tech"]
        assert _same(got, _label_at_y(want_y)), (k, got, _label_at_y(want_y))
        assert not _same(got, _label_at_y(2.0 * k), tol=0.05), (k, "label equals the state.t pose label", got)
    print("cams.main.t: gt_time=cams.main.t, frame_t=cams.main.t, pose interpolated to cams.main.t, label != state.t label")


def check_cap_est() -> None:
    """Stamped rows: perf-clock cap_est 0.15 s before the ego perf read; cams.main.t is 0.05 s before row t."""

    def cam(k: int, t: float):
        pc = 5000.0 + 0.2 * k  # ego read on the perf clock
        return {
            "t": t - 0.05, "file": f"raw/main/000/{k:06d}.png",
            "cap_lo": pc - 0.25, "cap_est": pc - 0.15, "cap_hi": pc - 0.05,
            "cap_unc_s": 0.1, "cap_how": "changed", "cap_clock": "perf",
        }

    rows = _rows(cam)
    for k, r in enumerate(rows):
        pc = 5000.0 + 0.2 * k
        r["ego"]["pc_before"] = pc
        r["ego"]["pc_after"] = pc
    out = _run(rows)
    for k, rec in enumerate(out[1:], 1):
        cap = rows[k]["cams"]["main"]["cap_est"]
        assert rec["tech"].get("gt_time") == "cams.main.cap_est", (k, rec["tech"].get("gt_time"))
        assert rec.get("frame_t") == cap, (k, rec.get("frame_t"), cap)
        want_y = 2.0 * k - SPEED * 0.15
        pose = rec.get("pose") or {}
        assert abs(pose["pos"][1] - want_y) < 1e-6, (k, pose["pos"], want_y)
        got = rec["tech"]["lane_gt"]
        assert _same(got, _label_at_y(want_y)), (k, got, _label_at_y(want_y))
        assert not _same(got, _label_at_y(2.0 * k), tol=0.05), (k, "label equals the state.t pose label", got)
    print("cap_est: gt_time=cams.main.cap_est, frame_t=cap_est, pose interpolated on the perf clock to cap_est")


def check_no_camera_keeps_state_pose() -> None:
    rows = _rows(lambda k, t: None)
    out = _run(rows)
    assert [r["i"] for r in out] == list(range(6)), out
    for k, rec in enumerate(out):
        assert rec["tech"].get("gt_time") == "state.t", (k, rec["tech"].get("gt_time"))
        assert _same(rec["tech"]["lane_gt"], _label_at_y(2.0 * k)), (k, rec["tech"]["lane_gt"])
    print("no camera stamp: row pose kept, gt_time=state.t")


def main() -> None:
    check_cams_main_t()
    check_cap_est()
    check_no_camera_keeps_state_pose()
    print("test_relabel_capture_time: OK")


if __name__ == "__main__":
    main()
