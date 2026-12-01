#!/usr/bin/env python3
"""Train-only sign/lamp GT from traffic_signals. No planner, no viz, no GPU."""
from __future__ import annotations

import ast
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cam_stamp_fixture import stamped  # noqa: E402  (#297 Fix 1a: camera pose == row pose)


def check_isolation() -> None:
    banned = ("signal_labels", "export_signal_labels", "traffic_signals")
    targets = [
        ROOT / "python" / "run_vision.py",
        ROOT / "python" / "control" / "actuate.py",
        ROOT / "python" / "planning" / "path_predictor.py",
    ]
    targets.extend(sorted((ROOT / "python" / "perception").glob("*.py")))
    targets.extend(sorted((ROOT / "python" / "viz").glob("*.py")))
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [alias.name for alias in node.names]
            for name in names:
                low = name.lower()
                assert not any(b in low for b in banned), f"{path.relative_to(ROOT)} imports {name}"
    print(f"  isolation: {len(targets)} runtime files import no signal_labels or traffic_signals")


def check_missing_api_is_masked() -> None:
    from python.collect.signal_labels import read_map_node_signals, sidecar_row

    raw, err = read_map_node_signals(object())
    assert raw is None and err
    row = sidecar_row(t=1.5, raw=raw, err=err, ego_pos=None, ego_dir=None)
    assert row == {"err": err, "t": 1.5}
    print("  missing traffic_signals -> err row, no invented lamps")


def check_labels_from_fake_signals() -> None:
    from python.collect.signal_labels import read_map_node_signals, sidecar_row

    class _API:
        @staticmethod
        def get_map_node_signals():
            return [
                {"cls": "traffic_light", "pos": [2.0, 10.0, 0.0], "state": "red"},
                {"name": "stop_sign", "pos": [0.0, 20.0, 0.0]},
                {"cls": "speed_limit", "pos": [-3.0, 8.0, 0.0], "state": "green"},
            ]

    class _Bng:
        traffic_signals = _API()

    raw, err = read_map_node_signals(_Bng())
    assert err is None and raw
    row = sidecar_row(
        t=2.0,
        raw=raw,
        err=None,
        ego_pos=(0.0, 0.0, 0.0),
        ego_dir=(0.0, 1.0, 0.0),
    )
    assert row["t"] == 2.0 and "err" not in row
    signs = {s["cls"]: s for s in row["signs"]}
    assert signs["traffic_light"]["state"] == "red"
    assert signs["traffic_light"]["src"] == "traffic_signals"
    assert abs(float(signs["traffic_light"]["y"]) - 10.0) < 0.2
    assert abs(float(signs["traffic_light"]["x"]) - 2.0) < 0.2
    assert signs["stop_sign"]["state"] == "unknown"
    assert signs["speed_limit"]["state"] == "unknown"  # speed_limit has no lamp
    print("  fake session: red light, unknown stop, speed_limit lamp stays unknown")


def check_empty_network() -> None:
    from python.collect.signal_labels import sidecar_row

    row = sidecar_row(t=0.0, raw=[], err=None, ego_pos=(0, 0, 0), ego_dir=(0, 1, 0))
    assert row == {"t": 0.0, "signs": []}
    print("  empty network -> empty signs, no exception")


DOCUMENTED_MAP_NODE_SIGNALS = {
    "node_a": {
        "node_b": [
            {
                "instance": "trafficLight 1",
                "pos": {"x": 2.0, "y": 10.0, "z": 0.0},
                "state": "red",
                "action": "stop",
            },
            {
                "instance": "stop 2",
                "pos": [0.0, 20.0, 0.0],
            },
        ]
    }
}


def check_documented_map_node_signals_shape() -> None:
    from python.collect.signal_labels import labels_from_signals, sidecar_row

    row = sidecar_row(
        t=1.0,
        raw=DOCUMENTED_MAP_NODE_SIGNALS,
        err=None,
        ego_pos=(0.0, 0.0, 0.0),
        ego_dir=(0.0, 1.0, 0.0),
    )
    assert "err" not in row, row
    signs = {s["cls"]: s for s in row["signs"]}
    light = signs["traffic_light"]
    assert light["state"] == "red"
    assert light["src"] == "traffic_signals"
    assert abs(float(light["x"]) - 2.0) < 0.2, light
    assert abs(float(light["y"]) - 10.0) < 0.2, light
    assert signs["stop_sign"]["state"] == "unknown"
    compact = {
        "n1": {
            "n2": [
                {
                    "instance": "trafficLight1",
                    "pos": {"x": 2.0, "y": 10.0, "z": 0.0},
                    "state": "red",
                }
            ]
        }
    }
    labels = labels_from_signals(compact, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert labels and labels[0]["cls"] == "traffic_light" and labels[0]["state"] == "red", labels
    print("  documented get_map_node_signals shape: red light at x~2 y~10, stop state unknown")


def check_list_instances_trafficLight_1() -> None:
    from python.collect.signal_labels import labels_from_signals

    raw = [
        {"name": "trafficLight 1", "pos": {"x": 2.0, "y": 10.0, "z": 0.0}, "state": "red"},
    ]
    labels = labels_from_signals(raw, (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    assert labels and labels[0]["cls"] == "traffic_light", labels
    assert labels[0]["state"] == "red" and abs(float(labels[0]["x"]) - 2.0) < 0.2
    print("  list_instances-like trafficLight 1 is classified as a red light")


def check_unrecognized_payload_is_err_row() -> None:
    from python.collect.signal_labels import sidecar_row

    for raw in ("not-a-dump", 42):
        row = sidecar_row(
            t=1.0, raw=raw, err=None, ego_pos=(0.0, 0.0, 0.0), ego_dir=(0.0, 1.0, 0.0)
        )
        assert "err" in row and row["t"] == 1.0, (raw, row)
        assert "signs" not in row, row
    print("  unrecognized payload -> err row, not a silent empty signs list")


def check_export_cli() -> None:
    import export_signal_labels as ex

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state.jsonl").write_text(
            json.dumps(stamped({"t": 1.0, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]})) + "\n",
            encoding="utf-8",
        )
        dump = root / "signals.json"
        dump.write_text(
            json.dumps([{"cls": "yield", "pos": [1.0, 5.0, 0.0], "state": "unknown"}]),
            encoding="utf-8",
        )
        out = root / "signs.jsonl"
        code = ex.main([str(root), "--signals", str(dump), "--out", out.name])
        assert code == 0, code
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert rows[0]["signs"][0]["cls"] == "yield"
        assert rows[0]["signs"][0]["state"] == "unknown"
        assert not (root / "gt.jsonl").exists()
        code = ex.main([str(root), "--signals", str(dump), "--out", "gt.jsonl"])
        assert code == 2
    print("  export CLI writes signs.jsonl and refuses gt.jsonl")


# clip000 f0 (rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa): the recorder's state row, pose
# under "ego", and five of that tick's signals (four heads at the junction ahead, one stop 121 m back).
CLIP000_F0_STATE = {
    "t": 1795496803.805202,
    "map": None,
    "ego": {
        "pos": [-723.3416956504807, 105.90657091513276, 118.45723301084217],
        "dir": [0.8191359043121338, 0.573530375957489, -0.008898909203708172],
        "up": [0.01265760324895382, -0.00222484371624887, 0.9999174475669861],
    },
}
CLIP000_F0_SIGNALS = {"t": 1795496803.805202, "signals": {
    "DR311_2": {"wpTown_6": [{"action": 0.0, "instance": "trafficLight 2", "pos": {"x": -701.586853, "y": 125.7940521, "z": 118.3676224}, "state": "greenTrafficLight"}]},
    "DR320_8": {"DR320_9": [{"action": 2.0, "instance": "trafficLight 3", "pos": {"x": -716.6714478, "y": 122.6875916, "z": 118.3746948}, "state": "redTrafficLight"}]},
    "DR558_7": {"DR687_1": [{"action": 3.0, "instance": "stop 31", "pos": {"x": -799.7785034, "y": 3.873301744, "z": 117.3072357}, "state": "basicStop"}]},
    "DR687_1": {"wpTown_6": [{"action": 0.0, "instance": "trafficLight 1", "pos": {"x": -710.4320068, "y": 105.6923981, "z": 118.3527527}, "state": "greenTrafficLight"}]},
    "DR94_2": {"wpTown_6": [{"action": 2.0, "instance": "trafficLight 4", "pos": {"x": -695.5675049, "y": 109.4028244, "z": 118.3132553}, "state": "redTrafficLight"}]},
}}


def check_recorder_row_pose_is_read() -> None:
    """S1 through the entry point: a real recorder row (pose under row["ego"]) must label, not err."""
    from python.collect.signal_labels import signs_for_state

    row = signs_for_state(CLIP000_F0_STATE, CLIP000_F0_SIGNALS)
    assert "err" not in row, row
    lights = [s for s in row["signs"] if s["cls"] == "traffic_light"]
    assert len(lights) == 4, row
    tl1 = next(s for s in lights if s["id"].endswith("@-710.4,105.7"))
    # 10.5 m ahead, 7.6 m right of the car (hand-checked from the world pose and heading)
    assert abs(tl1["y"] - 10.5) < 0.2 and abs(tl1["x"] - 7.6) < 0.2, tl1
    # BeamNG's own lamp names ("greenTrafficLight", ...) map to the lamp, not "unknown"
    assert tl1["state"] == "green", tl1
    states = sorted(s["state"] for s in lights)
    assert states == ["green", "green", "red", "red"], states
    assert signs_for_state({"t": 2.0, "ego": {}}, CLIP000_F0_SIGNALS) == {"err": "missing ego pose", "t": 2.0}
    print("  recorder row: pose read from ego, 4 heads labelled, tl1 10.5 m ahead")


def check_ego_pose_wins_over_top_level() -> None:
    """A row carrying both a top-level pose and row["ego"] is read from ego; top-level is fallback only."""
    from python.collect.signal_labels import ego_pose, signs_for_state

    both = dict(CLIP000_F0_STATE)
    both["pos"] = [0.0, 0.0, 0.0]          # stale/synthetic top-level pose, far from the lights
    both["dir"] = [1.0, 0.0, 0.0]
    row = signs_for_state(both, CLIP000_F0_SIGNALS)
    tl1 = next(s for s in row["signs"] if s["id"].endswith("@-710.4,105.7"))
    assert abs(tl1["y"] - 10.5) < 0.2 and abs(tl1["x"] - 7.6) < 0.2, tl1
    assert ego_pose(both) == (both["ego"]["pos"], both["ego"]["dir"])
    flat = {"t": 1.0, "pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]}
    assert ego_pose(flat) == (flat["pos"], flat["dir"])
    assert ego_pose({"t": 1.0, "ego": {"speed_mps": 3.0}}) is None
    print("  both poses present: ego wins; top-level read only as fallback")


def check_signs_behind_the_car_are_dropped() -> None:
    """G3: a sign more than SIGN_BEHIND_M behind the car is not labelled."""
    from python.collect.signal_labels import SIGN_BEHIND_M, sidecar_row
    from python.train.stop_events import LINE_TOL_M

    # invariant, not alias: a sign must outlive stage 2b's tracking window past the line
    assert SIGN_BEHIND_M >= LINE_TOL_M, (SIGN_BEHIND_M, LINE_TOL_M)
    row_f0 = sidecar_row(t=0.0, raw=CLIP000_F0_SIGNALS["signals"], err=None,
                         ego_pos=CLIP000_F0_STATE["ego"]["pos"], ego_dir=CLIP000_F0_STATE["ego"]["dir"])
    assert not any(s["cls"] == "stop_sign" for s in row_f0["signs"]), row_f0  # stop 31, 121 m back
    raw = [
        {"cls": "stop_sign", "pos": [0.0, -0.5, 0.0]},   # at the line: kept for stage 2b
        {"cls": "stop_sign", "pos": [0.5, -1.5, 0.0]},   # past it: dropped
        {"cls": "traffic_light", "pos": [3.0, -60.0, 0.0], "state": "red"},
        {"cls": "yield", "pos": [1.0, 12.0, 0.0]},
    ]
    row = sidecar_row(t=0.0, raw=raw, err=None, ego_pos=[0.0, 0.0, 0.0], ego_dir=[0.0, 1.0, 0.0])
    assert [(s["cls"], s["y"]) for s in row["signs"]] == [("stop_sign", -0.5), ("yield", 12.0)], row
    print(f"  behind the car: dropped past {SIGN_BEHIND_M} m (>= stop_events.LINE_TOL_M), kept at the line")


def check_export_cli_reads_recorder_rows() -> None:
    """S1 through the CLI: a recorder state.jsonl and a per-tick signals.jsonl."""
    import export_signal_labels as ex

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state.jsonl").write_text(json.dumps(stamped(CLIP000_F0_STATE)) + "\n", encoding="utf-8")
        (root / "signals.jsonl").write_text(json.dumps(CLIP000_F0_SIGNALS) + "\n", encoding="utf-8")
        code = ex.main([str(root), "--signals", str(root / "signals.jsonl"), "--out", "signs.jsonl"])
        assert code == 0, code
        rows = [json.loads(line) for line in (root / "signs.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and "err" not in rows[0] and len(rows[0]["signs"]) == 4, rows
        # Fix 5: the export flags every sign (one row: the car never moves, so unknown -> None)
        assert all("ego_approach" in s for s in rows[0]["signs"]), rows
        # one dump for every tick (.json): same pose read
        (root / "dump.json").write_text(json.dumps(CLIP000_F0_SIGNALS["signals"]), encoding="utf-8")
        code = ex.main([str(root), "--signals", str(root / "dump.json"), "--out", "signs2.jsonl"])
        assert code == 0, code
        rows = [json.loads(line) for line in (root / "signs2.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 1 and len(rows[0]["signs"]) == 4, rows
    print("  export CLI: recorder rows label on both the per-tick and the single-dump path")


# clip000 f0..f45 ego track (every 3rd row of rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa/state.jsonl):
# the car waits at the wpTown_6 junction and drives through trafficLight 1's approach (DR687_1>wpTown_6).
CLIP000_TRACK_F0_F45 = [
    [-723.34, 105.91, 118.46], [-723.93, 105.01, 118.44], [-724.51, 104.42, 118.44], [-725.1, 104.11, 118.44],
    [-725.13, 104.11, 118.44], [-724.73, 104.08, 118.44], [-723.45, 103.89, 118.44], [-721.47, 103.26, 118.43],
    [-718.79, 102.96, 118.45], [-716.41, 103.53, 118.47], [-714.01, 104.74, 118.48], [-711.4, 106.68, 118.49],
    [-708.5, 108.45, 118.49], [-705.66, 108.74, 118.48], [-702.88, 107.86, 118.47], [-700.4, 106.23, 118.45],
]


def check_yellow_lamp_alias() -> None:
    """Fix 10 (mutant M1b): BeamNG's yellowTrafficLight is a yellow lamp (clip000 has 1649 yellow rows)."""
    from python.collect.signal_labels import _norm_lamp, labels_from_signals

    assert _norm_lamp("yellowTrafficLight", cls="traffic_light") == "yellow"
    rows = labels_from_signals(
        [{"instance": "trafficLight 9", "pos": [0.0, 10.0, 0.0], "state": "yellowTrafficLight"}],
        [0.0, 0.0, 0.0], [0.0, 1.0, 0.0],
    )
    assert [r["state"] for r in rows] == ["yellow"], rows
    print("  yellowTrafficLight -> yellow")


def check_behind_boundary_is_pinned() -> None:
    """Fix 11 (mutants M3 '>' and M11 1.4 m): y = -SIGN_BEHIND_M is kept, 5 cm further back is dropped."""
    from python.collect.signal_labels import SIGN_BEHIND_M, sidecar_row

    assert SIGN_BEHIND_M == 1.0, SIGN_BEHIND_M
    raw = [
        {"cls": "stop_sign", "pos": [0.0, -1.0, 0.0]},
        {"cls": "yield", "pos": [0.0, -1.05, 0.0]},
    ]
    row = sidecar_row(t=0.0, raw=raw, err=None, ego_pos=[0.0, 0.0, 0.0], ego_dir=[0.0, 1.0, 0.0])
    assert [(s["cls"], round(s["y"], 3)) for s in row["signs"]] == [("stop_sign", -1.0)], row
    print("  behind boundary: y=-1.0 kept, y=-1.05 dropped")


def check_approach_key_and_z_are_kept() -> None:
    """Fix 5/6: each signal label keeps its approach (from>to) and its height (z, dz to the car)."""
    from python.collect.signal_labels import signs_for_state

    row = signs_for_state(CLIP000_F0_STATE, CLIP000_F0_SIGNALS)
    by_inst = {s["id"]: s for s in row["signs"]}
    tl1 = next(s for s in row["signs"] if s["id"].endswith("@-710.4,105.7"))
    assert tl1["approach"] == "DR687_1>wpTown_6", tl1
    assert abs(tl1["z"] - 118.3527527) < 1e-6 and abs(tl1["dz"] - (118.3527527 - 118.45723301084217)) < 1e-6, tl1
    tl4 = next(s for s in row["signs"] if s["id"].endswith("@-695.6,109.4"))
    assert tl4["approach"] == "DR94_2>wpTown_6", tl4
    assert len(by_inst) == 4
    print("  approach key and z/dz kept on every signal label")


def check_ego_approach_flag_clip000() -> None:
    """Fix 5: on CLIP000_F0 exactly the ego-approach head (trafficLight 1) is flagged, from the car's own later track."""
    from python.collect.signal_labels import flag_ego_approach, signs_for_state

    row = signs_for_state(CLIP000_F0_STATE, CLIP000_F0_SIGNALS)
    states = [{"t": CLIP000_F0_STATE["t"] + k, "ego": {"pos": p, "dir": [1.0, 0.0, 0.0]}}
              for k, p in enumerate(CLIP000_TRACK_F0_F45)]
    states[0] = CLIP000_F0_STATE
    rows = [row] + [{"t": s["t"], "signs": []} for s in states[1:]]
    flagged = flag_ego_approach(rows, states)
    signs = flagged[0]["signs"]
    ego = [s["approach"] for s in signs if s["ego_approach"] is True]
    assert ego == ["DR687_1>wpTown_6"], [(s["approach"], s["ego_approach"]) for s in signs]
    assert all(s["ego_approach"] is False for s in signs if s["approach"] != "DR687_1>wpTown_6"), signs
    print("  ego_approach: only trafficLight 1 (DR687_1>wpTown_6) is the ego's head on clip000 f0")


def check_cross_approach_red_is_not_a_stop_target() -> None:
    """Fix 5: stop_events does not take a red lamp on another approach as the ego's stop."""
    from python.train.stop_events import is_stop_target

    assert is_stop_target({"cls": "traffic_light", "state": "red", "ego_approach": True})
    assert not is_stop_target({"cls": "traffic_light", "state": "red", "ego_approach": False})
    assert not is_stop_target({"cls": "stop_sign", "ego_approach": False})
    assert is_stop_target({"cls": "traffic_light", "state": "red"})  # old sidecars: no flag, unchanged
    print("  stop_events: ego_approach=False targets are not stops; unflagged rows unchanged")


def main() -> None:
    check_isolation()
    check_missing_api_is_masked()
    check_labels_from_fake_signals()
    check_empty_network()
    check_documented_map_node_signals_shape()
    check_list_instances_trafficLight_1()
    check_unrecognized_payload_is_err_row()
    check_export_cli()
    check_recorder_row_pose_is_read()
    check_ego_pose_wins_over_top_level()
    check_signs_behind_the_car_are_dropped()
    check_export_cli_reads_recorder_rows()
    check_yellow_lamp_alias()
    check_behind_boundary_is_pinned()
    check_approach_key_and_z_are_kept()
    check_ego_approach_flag_clip000()
    check_cross_approach_red_is_not_a_stop_target()
    print("test_signal_labels: OK")


if __name__ == "__main__":
    main()
