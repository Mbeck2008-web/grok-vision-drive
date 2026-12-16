#!/usr/bin/env python3
"""Dev-only mutant check for python/collect/scenario_adapter.py (GVDP-30 rounds 3-4). Not in the offline suite.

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
    ("A05_validation_off", "    if problems:\n        raise PlanError(f\"scenario is invalid", "    if False:\n        raise PlanError(f\"scenario is invalid"),
    ("A06_geometry_not_validated", "problems = sg.validate(scenario, geometry=True)", "problems = sg.validate(scenario, geometry=False)"),
    ("A09_maneuver_times_dropped", "    for t in (t0, t1):\n        if 0.0 < t < duration:", "    for t in ():\n        if 0.0 < t < duration:"),
    ("A11_cross_clung", "\"cling\": not cross}", "\"cling\": True}"),
    ("A13_ego_ramp_instant", "mean_v = (sg.ego_position(ego, b) - sg.ego_position(ego, a)) / (b - a)", "mean_v = v1"),
    ("A15_ego_final_speed_dropped", "        if tc + sg.EGO_RAMP_S < duration:\n            events.append({\"t\": _r(tc + sg.EGO_RAMP_S)",
     "        if False:\n            events.append({\"t\": _r(tc + sg.EGO_RAMP_S)"),
    ("A16_ego_start_speed_speed1", "\"speed\": _r(v0), \"mode\": \"set\"})", "\"speed\": _r(v1), \"mode\": \"set\"})"),
    ("A17_events_unsorted", "    events.sort(key=lambda e: e[\"t\"])", "    events.sort(key=lambda e: -e[\"t\"])"),
    ("A19_missing_mapping_ok", "    if missing:\n        raise KeyError", "    if False:\n        raise KeyError"),
    ("A20_doc_not_unwrapped", "if isinstance(scenario, Mapping) and scenario.get(\"kind\") == \"gvd_scenario\" and \"scenario\" in scenario:",
     "if False:"),
    ("A24_pose_nan_ok", "len(pose) != 4 or not all(_finite(v) for v in pose)", "len(pose) != 4"),
    # round 4: beamngpy shim
    ("B01_spawn_safe_spawn_default", "tuple(s[\"rot_quat\"]), safe_spawn=False)", "tuple(s[\"rot_quat\"]))"),
    ("B02_spawn_by_name_not_vehicle", "bng.vehicles.spawn(vehicles[s[\"vehicle\"]], tuple(s[\"pos\"])", "bng.vehicles.spawn(s[\"vehicle\"], tuple(s[\"pos\"])"),
    ("B03_steps_seconds_not_count", "return int(round(float(dt) * steps_per_second))", "return int(round(float(dt)))"),
    ("B04_steps_floor", "return int(round(float(dt) * steps_per_second))", "return int(float(dt) * steps_per_second)"),
    ("B05_step_wait_false", "bng.control.step(count, wait=True)\n                calls.append({\"op\": \"step\", \"count\": count})\n            now = t",
     "bng.control.step(count, wait=False)\n                calls.append({\"op\": \"step\", \"count\": count})\n            now = t"),
    ("B06_speed_mode_limit", "veh.ai.set_speed(float(e[\"speed\"]), mode=e[\"mode\"])", "veh.ai.set_speed(float(e[\"speed\"]))"),
    ("B07_stalled_mode_disabled", "\"op\": \"set_mode\", \"mode\": \"stopping\"}", "\"op\": \"set_mode\", \"mode\": \"disabled\"}"),
    ("B08_script_time_shifted", "script.append({\"x\": _r(x), \"y\": _r(y), \"z\": _r(z), \"t\": _r(t)})", "script.append({\"x\": _r(x), \"y\": _r(y), \"z\": _r(z), \"t\": _r(t + 1.0)})"),
    ("B09_script_xy_swapped", "script.append({\"x\": _r(x), \"y\": _r(y), \"z\": _r(z), \"t\": _r(t)})", "script.append({\"x\": _r(y), \"y\": _r(x), \"z\": _r(z), \"t\": _r(t)})"),
    ("B10_fake_script_ignores_start_time", "st[\"script\"], st[\"line\"], st[\"script_t0\"] = nodes, None, self._owner.time",
     "st[\"script\"], st[\"line\"], st[\"script_t0\"] = nodes, None, 0.0"),
    ("B11_fake_script_time_doubled", "tau = now + dt - st[\"script_t0\"]", "tau = 2.0 * (now + dt - st[\"script_t0\"])"),
    ("B12_fake_stopping_ignored", "        if mode == \"stopping\":\n            self._vehicle.state[\"stopped\"] = True",
     "        if False:\n            self._vehicle.state[\"stopped\"] = True"),
    ("B13_fake_spawn_signature_drift", "        safe_spawn: bool = True,\n        cling: bool | None = None,\n        connect: bool = True,\n    ) -> bool:",
     "        safe_spawn: bool = True,\n        connect: bool = True,\n    ) -> bool:"),
    ("B14_fake_step_signature_drift", "    def step(self, count: int, wait: bool = True) -> None:", "    def step(self, count: int) -> None:"),
    ("B15_fake_set_script_default_drift", "    def set_script(self, script: List[Dict[str, float]], cling: bool = True) -> None:\n        \"\"\"Follows",
     "    def set_script(self, script: List[Dict[str, float]], cling: bool = False) -> None:\n        \"\"\"Follows"),
    ("B16_fake_set_speed_param_renamed", "    def set_speed(self, speed: float, mode: str = \"limit\") -> None:", "    def set_speed(self, speed: float, speed_mode: str = \"limit\") -> None:"),
    ("B17_steps_per_second_unchecked", "    if type(steps_per_second) is not int or steps_per_second <= 0:", "    if False:"),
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
