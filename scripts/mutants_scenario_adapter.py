#!/usr/bin/env python3
"""Dev-only mutant check for python/collect/scenario_adapter.py (GVDP-30 round 3). Not in the offline suite.

Each mutant is an exact text edit of the adapter, compiled (a mutant that does not compile is INVALID), then
scripts/test_scenario_adapter.py is run. The file is restored byte-for-byte afterwards (also on Ctrl-C).
    python3 scripts/mutants_scenario_adapter.py
Exit 0 only if every mutant is KILLED.
"""
from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "python" / "collect" / "scenario_adapter.py"
TEST = "scripts/test_scenario_adapter.py"

M = [
    ("A01_right_sign", "return (x + s * math.cos(h) + d * math.sin(h), y + s * math.sin(h) - d * math.cos(h), z)",
     "return (x + s * math.cos(h) - d * math.sin(h), y + s * math.sin(h) + d * math.cos(h), z)"),
    ("A02_forward_swapped", "return (x + s * math.cos(h) + d * math.sin(h), y + s * math.sin(h) - d * math.cos(h), z)",
     "return (x + s * math.sin(h) + d * math.cos(h), y + s * math.cos(h) - d * math.sin(h), z)"),
    ("A03_cross_heading_side", "actor_yaw = h + int(actor[\"side\"]) * math.pi / 2.0 if cross else h",
     "actor_yaw = h - int(actor[\"side\"]) * math.pi / 2.0 if cross else h"),
    ("A04_cross_heading_along", "actor_yaw = h + int(actor[\"side\"]) * math.pi / 2.0 if cross else h", "actor_yaw = h"),
    ("A05_validation_off", "    if problems:\n        raise PlanError(f\"scenario is invalid", "    if False:\n        raise PlanError(f\"scenario is invalid"),
    ("A06_geometry_not_validated", "problems = sg.validate(scenario, geometry=True)", "problems = sg.validate(scenario, geometry=False)"),
    ("A07_node_speed_mean", "v = math.dist(pts[k], pts[k + 1]) / dt if dt > 0.0 else 0.0",
     "v = math.dist(pts[k], pts[k + 1]) / dt / 2.0 if dt > 0.0 else 0.0"),
    ("A08_node_speed_actor_speed", "v = math.dist(pts[k], pts[k + 1]) / dt if dt > 0.0 else 0.0",
     "v = sg.actor_track(actor, t)[2]"),
    ("A09_maneuver_times_dropped", "    for t in (t0, t1):\n        if 0.0 < t < duration:", "    for t in ():\n        if 0.0 < t < duration:"),
    ("A10_step_doubled", "while k * step < duration:", "while k * step * 2.0 < duration:"),
    ("A11_cross_clung", "\"cling\": not cross}", "\"cling\": True}"),
    ("A12_stalled_not_stopped", "'ai.setMode(\"stop\")'})\n    else:", "'ai.setSpeedMode(\"limit\")'})\n    else:"),
    ("A13_ego_ramp_instant", "mean_v = (sg.ego_position(ego, b) - sg.ego_position(ego, a)) / (b - a)", "mean_v = v1"),
    ("A14_ego_ramp_start_speed", "mean_v = (sg.ego_position(ego, b) - sg.ego_position(ego, a)) / (b - a)", "mean_v = ego_speed_at(ego, a)"),
    ("A15_ego_final_speed_dropped", "        if tc + sg.EGO_RAMP_S < duration:\n            events.append({\"t\": _r(tc + sg.EGO_RAMP_S)",
     "        if False:\n            events.append({\"t\": _r(tc + sg.EGO_RAMP_S)"),
    ("A16_ego_start_speed_speed1", "\"command\": f\"ai.setSpeed({_r(v0)})\"})", "\"command\": f\"ai.setSpeed({_r(v1)})\"})"),
    ("A17_events_unsorted", "    events.sort(key=lambda e: e[\"t\"])", "    events.sort(key=lambda e: -e[\"t\"])"),
    ("A18_vehicle_map_ignored", "        name = vmap[e[\"vehicle\"]]", "        name = e[\"vehicle\"]"),
    ("A19_missing_mapping_ok", "    if missing:\n        raise KeyError", "    if False:\n        raise KeyError"),
    ("A20_doc_not_unwrapped", "if isinstance(scenario, Mapping) and scenario.get(\"kind\") == \"gvd_scenario\" and \"scenario\" in scenario:",
     "if False:"),
    ("A21_fake_ignores_line_speed", "            mean_v = float(a[\"speed\"])  # the speed stored on a node governs the segment that leaves it\n            if length",
     "            mean_v = 10.0\n            if length"),
    ("A22_fake_wait_skipped", "seg_dur = float(b[\"t\"]) - float(a[\"t\"]) if \"t\" in a and \"t\" in b else 0.0", "seg_dur = 0.0"),
    ("A23_fake_ego_no_heading", "v[\"pos\"] = (x + v[\"speed\"] * dt * math.cos(v[\"yaw\"]), y + v[\"speed\"] * dt * math.sin(v[\"yaw\"]), z)",
     "v[\"pos\"] = (x + v[\"speed\"] * dt, y, z)"),
    ("A24_pose_nan_ok", "len(pose) != 4 or not all(_finite(v) for v in pose)", "len(pose) != 4"),
]


def main() -> int:
    orig = SRC.read_bytes()
    text = orig.decode("utf-8")
    killed = survived = bad = 0
    try:
        base = subprocess.run([sys.executable, TEST], cwd=ROOT, capture_output=True, text=True)
        print(f"baseline: rc={base.returncode} {base.stdout.strip().splitlines()[-1] if base.stdout.strip() else ''}")
        if base.returncode:
            return 2
        for name, old, new in M:
            n = text.count(old)
            if n != 1:
                print(f"{name:32s} BAD_EDIT(count={n})"); bad += 1; continue
            SRC.write_text(text.replace(old, new), encoding="utf-8")
            try:
                py_compile.compile(str(SRC), doraise=True)
            except py_compile.PyCompileError:
                print(f"{name:32s} INVALID"); bad += 1; SRC.write_bytes(orig); continue
            r = subprocess.run([sys.executable, TEST], cwd=ROOT, capture_output=True, text=True)
            SRC.write_bytes(orig)
            last = [l for l in (r.stdout + r.stderr).strip().splitlines() if l.strip()]
            why = last[-1][:120] if last else ""
            if r.returncode:
                killed += 1; print(f"{name:32s} KILLED    rc={r.returncode}  {why}")
            else:
                survived += 1; print(f"{name:32s} SURVIVED")
    finally:
        SRC.write_bytes(orig)
    print(f"MUTANTS: {len(M)} run, {killed} killed, {survived} survived, {bad} bad/invalid; restored={SRC.read_bytes() == orig}")
    return 0 if killed == len(M) else 1


if __name__ == "__main__":
    sys.exit(main())
