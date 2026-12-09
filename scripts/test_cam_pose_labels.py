#!/usr/bin/env python3
"""#297 Fix 1a: labels at the CAMERA pose (cams.<cid>.cap_est), one clock, no extrapolation, fail closed.

Offline, CPU only. Synthetic rows; no recorder, no BeamNG.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from synth_roads_fixture import write_roads  # noqa: E402  (the CLI fails closed without lane ribbons)

BAR_Y = 15.0
SIGN_Y = 20.0
SPEED = 10.0  # m/s along +y
DT = 0.1


def _decals() -> list[dict]:
    ys = [float(y) for y in range(-10, 61, 2)]
    return [
        {"material": "line_white", "nodes": [[-1.75, y, 0.0, 0.15] for y in ys]},
        {"material": "line_white", "nodes": [[1.75, y, 0.0, 0.15] for y in ys]},
        {"material": "line_white", "nodes": [[-2.0, BAR_Y, 0.0, 0.15], [2.0, BAR_Y, 0.0, 0.15]]},
    ]


def _rows(n: int = 6, *, cap: dict[int, float] | None = None, perf: bool = True, bracket_only: bool = False,
          sim_offset: float = 0.0) -> list[dict]:
    """Ego drives +y at 10 m/s; pose read at perf 100 + k*DT; wall t and sim_t on their own clocks."""
    rows = []
    for k in range(n):
        pc = 100.0 + k * DT
        ego = {"pos": [0.0, SPEED * k * DT, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0],
               "sim_t": 5.0 + k * DT + sim_offset}
        if perf:
            ego.update(pc_before=pc - 0.001, pc_after=pc + 0.001)
        main = {"t": 1.7e9 + k * 0.3}
        if cap is not None and k in cap:
            main["cap_est"] = cap[k]
        if bracket_only:
            main.update(cap_lo=pc - 0.2, cap_hi=pc + 0.002)
        rows.append({"i": k, "t": 1.7e9 + k * 0.3 + 0.01, "map": "synth", "segment": "s#0", "ego": ego,
                     "cams": {"main": main}})
    return rows


def _signals(rows: list[dict]) -> list[dict]:
    return [{"t": r["t"], "signals": [{"cls": "stop_sign", "pos": [2.0, SIGN_Y, 0.0]}]} for r in rows]


def _write(root: Path, rows: list[dict]) -> None:
    (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (root / "decals.json").write_text(json.dumps(_decals()), encoding="utf-8")
    (root / "signals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in _signals(rows)), encoding="utf-8")


def _run(rows: list[dict]) -> tuple[list[dict], list[dict], Path, tempfile.TemporaryDirectory]:
    import export_signal_labels as ex
    import label_stoplines as ls

    tmp = tempfile.TemporaryDirectory()
    root = Path(tmp.name)
    _write(root, rows)
    assert ls.main([str(root), "--decals", str(root / "decals.json"), "--roads", str(write_roads(root)), "--out", "stoplines.jsonl"]) == 0
    assert ex.main([str(root), "--signals", str(root / "signals.jsonl"), "--out", "signs.jsonl"]) == 0
    stops = [json.loads(x) for x in (root / "stoplines.jsonl").read_text(encoding="utf-8").splitlines()]
    signs = [json.loads(x) for x in (root / "signs.jsonl").read_text(encoding="utf-8").splitlines()]
    return stops, signs, root, tmp


def _bar_y(row: dict) -> float:
    ys = [float(b["y_m"]) for b in row.get("bars") or [] if b.get("src") == "stop_line"]
    assert ys, row
    return min(ys)


def _assert_untrainable(stops: list[dict], signs: list[dict], k: int, reason: str, root: Path) -> None:
    from python.train.intersection_labels import attach_sign_labels, attach_stop_lines

    for side in (stops[k], signs[k]):
        assert side.get("trainable") is False, side
        assert side.get("untrainable_reason") == reason, side
        assert not side.get("bars") and not side.get("masks") and not side.get("signs"), side
    joined = [{"t": stops[k]["t"], "source_root": str(root), "tech": {"signs": [{"cls": "stop_sign", "x": 0, "y": 1}]}}]
    c_stop = attach_stop_lines(joined)
    c_sign = attach_sign_labels(joined)
    assert float(joined[0]["stop_line_valid"].sum()) == 0.0, joined[0]["stop_line_valid"]
    assert "signs" not in joined[0]["tech"], joined[0]["tech"]
    assert c_stop.get("untrainable") == 1 and c_sign.get("untrainable") == 1, (c_stop, c_sign)


def check_labels_at_interpolated_camera_pose() -> None:
    """(1) cap_est between two pose reads: bars/signs are computed at the interpolated camera pose."""
    from python.collect.cam_pose import camera_pose

    # Row 3's image was captured at perf 100.15 (between pose reads 1 and 2): ego y = 1.5, not 3.0.
    rows = _rows(cap={k: 100.0 + k * DT for k in range(6)} | {3: 100.15})
    got = camera_pose(rows, 3)
    assert got["status"] == "camera" and got["from"] == [1, 2] and abs(got["w"] - 0.5) < 1e-9, got
    assert abs(got["ego"]["pos"][1] - 1.5) < 1e-9, got
    stops, signs, root, tmp = _run(rows)
    with tmp:
        assert stops[3]["trainable"] is True and stops[3]["pose_src"] == "camera:perf", stops[3]
        assert abs(_bar_y(stops[3]) - (BAR_Y - 1.5)) < 0.3, stops[3]          # 13.5, not the paired 12.0
        assert abs(_bar_y(stops[3]) - (BAR_Y - 3.0)) > 1.0, stops[3]
        sign = signs[3]["signs"][0]
        assert signs[3]["trainable"] is True and abs(float(sign["y"]) - (SIGN_Y - 1.5)) < 0.2, signs[3]
        # A stamp equal to its own pose read is that pose (w=0), not a fallback.
        assert abs(_bar_y(stops[2]) - (BAR_Y - 2.0)) < 0.3, stops[2]
        from python.train.intersection_labels import attach_stop_lines

        joined = [{"t": stops[3]["t"], "source_root": str(root)}]
        attach_stop_lines(joined)
        assert abs(float(joined[0]["stop_line"][0]) - 13.5) < 0.3 and float(joined[0]["stop_line_valid"][0]) == 1.0
    print("  cap_est between pose reads: bar 13.5 m (camera pose), not 12.0 m (paired pose); sign likewise")


def check_no_extrapolation_beyond_bracketing_rows() -> None:
    """(2) A stamp before the first / after the last pose read, or across a gap: not trainable."""
    from python.collect.cam_pose import NO_BRACKET, camera_pose

    rows = _rows(cap={0: 99.95, 5: 100.6, 2: 100.2})
    assert camera_pose(rows, 0)["reason"] == NO_BRACKET
    assert camera_pose(rows, 5)["reason"] == NO_BRACKET
    assert camera_pose(rows, 2)["status"] == "camera"
    gap = _rows(cap={1: 100.4})
    for r in gap[2:]:  # reads 2.. come 0.6 s late: a 0.7 s gap between reads 1 and 2
        r["ego"]["pc_before"] += 0.6
        r["ego"]["pc_after"] += 0.6
    assert camera_pose(gap, 1)["reason"] == NO_BRACKET
    teleport = _rows(cap={2: 100.15})
    teleport[2]["segment"] = "s#1"  # respawn between rows 1 and 2: no bracket across it
    assert camera_pose(teleport, 2)["reason"] == NO_BRACKET
    stops, signs, root, tmp = _run(rows)
    with tmp:
        _assert_untrainable(stops, signs, 0, NO_BRACKET, root)
        _assert_untrainable(stops, signs, 5, NO_BRACKET, root)
    print("  stamp outside the bracketing rows, a 0.7 s gap, or a respawn: untrainable (no_bracket)")


def check_missing_cap_est_is_not_trainable() -> None:
    """(3) Old clips: no cap_est -> untrainable, never the paired pose; a bracket-only stamp too."""
    from python.collect.cam_pose import CAP_BRACKET_ONLY, NO_CAP_EST, camera_pose

    rows = _rows(cap=None)
    assert all(camera_pose(rows, k)["reason"] == NO_CAP_EST for k in range(len(rows)))
    stops, signs, root, tmp = _run(rows)
    with tmp:
        for k in range(len(rows)):
            _assert_untrainable(stops, signs, k, NO_CAP_EST, root)
    brk = _rows(cap=None, bracket_only=True)
    assert camera_pose(brk, 2)["reason"] == CAP_BRACKET_ONLY
    print("  no cap_est: every row untrainable (no_cap_est); trainer masks bars and signs; bracket-only flagged")


def check_clock_mismatch_guard() -> None:
    """(4) The stamp and the pose must share one clock; no offset is ever applied."""
    from python.collect.cam_pose import CLOCK_MISMATCH, STEPPED_STAMPS, camera_pose

    # perf cap_est, but the rows only carry wall t and sim_t: never matched.
    rows = _rows(cap={2: 100.15}, perf=False)
    assert camera_pose(rows, 2)["reason"] == CLOCK_MISMATCH
    # The recorder declares the stamp's clock as wall: not perf, never converted.
    decl = _rows(cap={2: 100.15})
    decl[2]["cams"]["main"]["cap_est_clock"] = "wall"
    assert camera_pose(decl, 2)["reason"] == CLOCK_MISMATCH
    # The 0.667 s sim_t vs Timer offset does not enter a perf interpolation.
    a = camera_pose(_rows(cap={3: 100.15}), 3)
    b = camera_pose(_rows(cap={3: 100.15}, sim_offset=0.667), 3)
    assert a["ego"] == b["ego"], (a, b)
    # Under --stepped the stamp is sim time and pairs with ego.sim_t only.
    st = _rows(cap={3: 5.15}, perf=False)
    got = camera_pose(st, 3, stamps=STEPPED_STAMPS)
    assert got["status"] == "camera" and got["clock"] == "sim_state" and abs(got["ego"]["pos"][1] - 1.5) < 1e-9, got
    off = _rows(cap={3: 5.15}, perf=False, sim_offset=0.667)
    assert camera_pose(off, 3, stamps=STEPPED_STAMPS)["reason"] != "camera"
    stops, signs, root, tmp = _run(rows)
    with tmp:
        _assert_untrainable(stops, signs, 2, CLOCK_MISMATCH, root)
    print("  perf stamp vs wall/sim rows, a declared foreign clock: untrainable (clock_mismatch); no offset")


def check_recorder_cap_clock_contract() -> None:
    """(5) The recorder's own field (gvd/recorder-capture-stamp b542917): ``cams.<cid>.cap_clock`` names the
    clock of cap_est, and the labeler picks the pose samples in THAT clock (never converted)."""
    from python.collect.cam_pose import CLOCK_MISMATCH, camera_pose

    # --stepped clip: cap_lo = cap_est = cap_hi = ego.sim_t, cap_clock sim_state. Default stamps (the CLI).
    st = _rows(cap={3: 5.15})
    for r in st:
        r["cams"]["main"]["cap_clock"] = "sim_state"
    got = camera_pose(st, 3)
    assert got["status"] == "camera" and got["clock"] == "sim_state" and abs(got["ego"]["pos"][1] - 1.5) < 1e-9, got
    # Unstepped: cap_clock perf pairs with the pc_before/pc_after middle.
    pf = _rows(cap={3: 100.35})
    pf[3]["cams"]["main"]["cap_clock"] = "perf"
    got = camera_pose(pf, 3)
    assert got["status"] == "camera" and got["clock"] == "perf" and abs(got["ego"]["pos"][1] - 3.5) < 1e-9, got
    # A clock no pose sample is in (or an unknown name): untrainable, never mapped.
    for bad in ("wall_ns", "timer", "state.time"):
        x = _rows(cap={3: 5.15})
        x[3]["cams"]["main"]["cap_clock"] = bad
        assert camera_pose(x, 3)["reason"] == CLOCK_MISMATCH, bad
    # cap_clock sim_state but the rows carry no ego.sim_t: no sample in that clock.
    ns = _rows(cap={3: 5.15})
    for r in ns:
        r["ego"].pop("sim_t")
    ns[3]["cams"]["main"]["cap_clock"] = "sim_state"
    assert camera_pose(ns, 3)["reason"] == CLOCK_MISMATCH
    # End to end through both CLIs: a stepped clip is trainable at the sim-time pose.
    stops, signs, root, tmp = _run(st)
    with tmp:
        assert stops[3].get("trainable") is True and stops[3].get("pose_src") == "camera:sim_state", stops[3]
    print("  cap_clock sim_state -> ego.sim_t pose, perf -> pc middle; unknown/absent clock -> clock_mismatch")


def main() -> None:
    check_labels_at_interpolated_camera_pose()
    check_no_extrapolation_beyond_bracketing_rows()
    check_missing_cap_est_is_not_trainable()
    check_clock_mismatch_guard()
    check_recorder_cap_clock_contract()
    print("test_cam_pose_labels: OK")


if __name__ == "__main__":
    main()
