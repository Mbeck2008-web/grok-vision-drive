#!/usr/bin/env python3
"""Independent hand-rolled mutation run for the scenario generator (Breaker, GVD swarm-4). Dev-only, not in the suite.

Every mutant is an exact text edit applied to a COPY of python/ + scripts/ under /tmp (the branch worktree is never
edited). A mutant that does not compile is INVALID. Each mutant runs Historian's scripts/test_scenario_gen.py and
scripts/test_scenario_gen_props.py (this branch's file) and records which one killed it. A props-suite kill means a PASS
property turned FAIL; DEFECT lines moving does not count. SURVIVED mutants are then judged equivalent by hand (see handoff).

    python3 scripts/mutants_scenario_gen_props.py [--jobs 4] [--only NAME ...] --out research/scengen_ffd8e5e/mutants_props.json
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SG, CM = "python/collect/scenario_gen.py", "python/collect/clip_mode.py"
HIST, PROPS = "scripts/test_scenario_gen.py", "scripts/test_scenario_gen_props.py"

# (name, file, old, new, note)
MUT = [
    ("X01_q_truncates", SG, "return round(round(float(value) / step) * step, 6)", "return round(int(float(value) / step) * step, 6)", "grid snap truncates"),
    ("X02_day_lower_exclusive", SG, 'return "day" if 8.0 <= hour < 17.0 else', 'return "day" if 8.0 < hour < 17.0 else', "< edge"),
    ("X03_day_upper_inclusive", SG, 'return "day" if 8.0 <= hour < 17.0 else', 'return "day" if 8.0 <= hour <= 17.0 else', "<= edge"),
    ("X04_night_morning_edge", SG, "if hour >= 21.0 or hour < 5.0:", "if hour >= 21.0 or hour <= 5.0:", "5.0 edge"),
    ("X05_density_none_edge", SG, "    if traffic <= 0:\n        return \"none\"", "    if traffic < 0:\n        return \"none\"", "0 traffic -> low"),
    ("X06_density_mid_edge", SG, '"mid" if traffic <= 4 else "high"', '"mid" if traffic < 4 else "high"', "4 traffic -> high"),
    ("X07_speed_fast_edge", SG, '("mid" if v < 18.0 else "fast")', '("mid" if v <= 18.0 else "fast")', "18.0 edge"),
    ("X08_bucket_uses_speed1", SG, 'speed_bucket(float(scenario["ego"]["speed0_mps"])),', 'speed_bucket(float(scenario["ego"]["speed1_mps"])),', "wrong ego speed in bucket"),
    ('X09_validate_nan_unchecked', SG, 'if not _is_num(val) or val != val:', 'if not _is_num(val):', "NaN passes bounds? (nan<lo False)"),  # retargeted by Historian after the R1-R5 rewrite
    ('X10_validate_bool_unchecked', SG, 'return isinstance(v, (int, float)) and not isinstance(v, bool)', 'return isinstance(v, (int, float))', "bool as number"),  # retargeted by Historian after the R1-R5 rewrite
    ("X11_actors_len_lt1", SG, "len(actors) != 1:", "len(actors) < 1:", "2 actors accepted"),
    ("X12_scope_inverted", SG, "if scope and scope != fam:", "if scope and scope == fam:", "family scoping inverted"),
    ("X13_rl_d1_unchecked", SG, 'if fam == "red_light_runner" and a.get("d1_m") != a.get("d0_m"):', "if False:", "rule dropped"),
    ("X14_stalled_d1_unchecked", SG, 'if fam == "stalled_car" and a.get("d1_m") != a.get("d0_m"):', "if False:", "rule dropped"),
    ("X15_brake_edge", SG, "- a.get(\"speed1_mps\", 0.0) > CUT_IN_MAX_BRAKE:", "- a.get(\"speed1_mps\", 0.0) >= CUT_IN_MAX_BRAKE:", "> -> >= on 4.0 m/s brake"),
    ('X16_side_zero_allowed', SG, 'or a.get("side") not in (-1, 1):', 'or a.get("side") not in (-1, 0, 1):', "side 0 accepted"),  # retargeted by Historian after the R1-R5 rewrite
    ("X17_spawn_seed_above_max", SG, "rng.randrange(1, SEED_MAX + 1)", "rng.randrange(1, 2 * SEED_MAX)", "draw beyond bound"),
    ("X18_cutin_relspeed_floor_removed", SG, '        v0 = max(v0, _qk(ego_v + CUT_IN_REL_SPEED[0], "speed0_mps"))\n', "", "redundant clamp?"),
    ("X19_rl_trigger_unclamped", SG, 'trigger = _qk(min(hi, max(lo, s0 / ego_v - span / 2.0 + margin)), "trigger_t_s")', 'trigger = _qk(s0 / ego_v - span / 2.0 + margin, "trigger_t_s")', "clamp dropped"),
    ("X20_rl_span_unclamped", SG, 'span = _qk(min(10.0, max(1.5, 2.0 * d0 / v0)), "maneuver_s")', 'span = _qk(2.0 * d0 / v0, "maneuver_s")', "clamp redundant?"),
    ("X21_route_t_always_zero", SG, 'route_t = 0.0 if route in ("lane_follow", "straight") else', "route_t = 0.0 if True else", "turn routes at t=0"),
    ("X22_weather_uniform", SG, "rng.choices(WEATHERS, weights=WEATHER_WEIGHTS)[0]", "rng.choice(WEATHERS)", "weights ignored"),
    ("X23_deck_inverted", SG, "deck = map_name == DECK_MAP", "deck = map_name != DECK_MAP", "spawn kinds on wrong map"),
    ("X24_load_skips_coverage_sum", SG, "or sum(sum(b.values()) for b in reg.coverage.values()) != reg.accepted:", ":", "coverage/accepted check dropped"),
    ("X25_save_not_atomic", SG, 'tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\\n", encoding="utf-8")\n        os.replace(tmp, target)', 'target.write_text(json.dumps(self.to_dict(), indent=1) + "\\n", encoding="utf-8")', "direct write"),
    ("X26_linear_not_smoothstep", SG, "smooth = u * u * (3.0 - 2.0 * u)", "smooth = u", "lane change profile"),
    ("X27_zero_duration_div", SG, "u = 1.0 if dur <= 0.0 else min(", "u = 1.0 if dur < 0.0 else min(", "dur=0 divides"),
    ("X28_ramp_distance_wrong", SG, "return v, v0 * t0 + (v0 + v) / 2.0 * u", "return v, v0 * t0 + v * u", "distance not the integral"),
    ("X29_cross_same_side", SG, "side * d0 + (-side * d1 - side * d0) * u,", "side * d0 + (side * d1 - side * d0) * u,", "runner never crosses"),
    ('X30_next_63_attempts', SG, 'limit = len(registry.hashes) + MAX_ATTEMPTS', 'limit = len(registry.hashes) + MAX_ATTEMPTS - 1', "off by one"),  # retargeted by Historian after the R1-R5 rewrite
    ("X31_speed_dist_t_le_t0", SG, "    if t <= t0:\n        return v0, v0 * max(t, 0.0)", "    if t < t0:\n        return v0, v0 * max(t, 0.0)", "equivalent at t==t0?"),
    ('X32_ctor_min_traffic_1', SG, 'not (0 <= max_traffic <= TRAFFIC_MAX)', 'not (1 <= max_traffic <= TRAFFIC_MAX)', "max_traffic 0 rejected"),  # retargeted by Historian after the R1-R5 rewrite
    ("X33_ctor_min_lt_max", SG, "if not (lo <= self.min_s <= self.max_s <= hi):", "if not (lo <= self.min_s < self.max_s <= hi):", "equal range rejected"),
    ("X34_get_index_off_by_one", SG, "obj = obj[i] if i < len(obj) else None", "obj = obj[i] if i <= len(obj) else None", "IndexError"),
    ("X35_json_ensure_ascii_off", SG, "ensure_ascii=True, allow_nan=False", "ensure_ascii=False, allow_nan=False", "non-ASCII map breaks hash encode"),
    ("X36_hash_15_hex", SG, ".hexdigest()[:16]", ".hexdigest()[:15]", "hash length"),
    ("X37_universe_no_weather", SG, "* len(WEATHERS) * len(DENSITY_BUCKETS)", "* len(DENSITY_BUCKETS)", "bucket total wrong"),
    ("X38_fraction_counts_not_buckets", SG, '"fraction": round(len(buckets) / total, 6) if total else 0.0,', '"fraction": round(sum(buckets.values()) / total, 6) if total else 0.0,', "fraction > 1"),
    ("X39_coverage_one_family", SG, 'fam = self.coverage.setdefault(str(scenario["family"]), {})', 'fam = self.coverage.setdefault("all", {})', "per-family lost"),
    ('X40_ego_speed_jump_8', SG, 'EGO_SPEED_DELTA = 4.0', 'EGO_SPEED_DELTA = 8.0', "ego profile too wild"),  # retargeted by Historian after the R1-R5 rewrite
    ("X41_cutin_v1_floor_removed", SG, 'v1 = _qk(max(2.0, v0 - rng.uniform(0.0, CUT_IN_MAX_BRAKE)), "speed1_mps")', 'v1 = _qk(v0 - rng.uniform(0.0, CUT_IN_MAX_BRAKE), "speed1_mps")', "floor 2.0 dropped"),
    ("X42_normal_v0_cap_removed", SG, 'v0 = _qk(min(30.0, max(3.0, ego_v + rng.uniform(-3.0, 3.0))), "speed0_mps")', 'v0 = _qk(max(3.0, ego_v + rng.uniform(-3.0, 3.0)), "speed0_mps")', "30 m/s cap dropped"),
    ("X43_tod_to_24", SG, 'tod = _qk(rng.uniform(*BOUNDS["tod_h"]), "tod_h")', 'tod = _qk(rng.uniform(0.0, 24.0), "tod_h")', "tod above 23.75"),
    ("X44_rl_spawn_highway", SG, "        elif fam == \"red_light_runner\":\n            spawn_kind = \"city\"", "        elif fam == \"red_light_runner\":\n            spawn_kind = \"highway\"", "runner on a highway"),
    ("X45_seed_concat_ambiguity", SG, 'f"gvd-scenario:{self.seed}:{int(index)}:{int(attempt)}"', 'f"gvd-scenario:{self.seed}{int(index)}:{int(attempt)}"', "(1,11) == (11,1)"),
    ("X46_provenance_seed_zero", SG, '"provenance": {"seed": int(seed),', '"provenance": {"seed": 0,', "provenance wrong"),
    ("X47_dup_hash_registered_twice", SG, "        self.hashes.add(h)\n        fam =", "        self.hashes.add(h)\n        self.hashes.add(h[::-1])\n        fam =", "extra hash per add"),
    ('X48_actor_speed_swapped', SG, 'v0, v1 = float(a["speed0_mps"]), float(a["speed1_mps"])\n    t0, dur = float(a["trigger_t_s"]), float(a["maneuver_s"])\n    if t <= t0:', 'v1, v0 = float(a["speed0_mps"]), float(a["speed1_mps"])\n    t0, dur = float(a["trigger_t_s"]), float(a["maneuver_s"])\n    if t <= t0:', "speeds swapped"),  # retargeted by Historian after the R1-R5 rewrite
    ("X49_trigger_ignored_in_track", SG, 't0, dur = float(actor["trigger_t_s"]), float(actor["maneuver_s"])\n    m = actor["maneuver"]', 't0, dur = 0.0, float(actor["maneuver_s"])\n    m = actor["maneuver"]', "lateral move ignores trigger"),
    ("X50_ego_speed_max_min", SG, "return min(e[\"speed0_mps\"], e[\"speed1_mps\"]), max(e[\"speed0_mps\"], e[\"speed1_mps\"])", "return max(e[\"speed0_mps\"], e[\"speed1_mps\"]), min(e[\"speed0_mps\"], e[\"speed1_mps\"])", "clamp swapped"),
    ("Y01_plan_duration_plus1", CM, 'duration_s=float(scenario["duration_s"]),', 'duration_s=float(scenario["duration_s"]) + 1.0,', "plan length wrong"),
    ("Y02_plan_tags_drop_family", CM, "tags=[SCENARIO_TAG, fam],", "tags=[SCENARIO_TAG],", "tag lost"),
    ("Y03_write_scenario_overwrites", CM, 'path = Path(clip) / SCENARIO_FILE\n    with open(path, "x", encoding="utf-8") as fh:', 'path = Path(clip) / SCENARIO_FILE\n    with open(path, "w", encoding="utf-8") as fh:', "x-mode lost"),
    ("Y04_coverage_rejected_is_accepted", CM, '"rejected_duplicates": registry.rejected,', '"rejected_duplicates": registry.accepted,', "wrong counter in coverage file"),
    ("Y05_long_clips_gt1_allowed", CM, "if int(long_clips) > 0:\n            raise ValueError(\"scenario_gen cannot", "if int(long_clips) > 1:\n            raise ValueError(\"scenario_gen cannot", "1 long clip allowed"),
    ("Y06_plan_seed_session_seed", CM, "plan = scenario_clip_plan(scenario, index, scenario_gen.seed)", "plan = scenario_clip_plan(scenario, index, seed)", "plan.seed = run seed (== gen seed via CLI)"),
    ("Y07_write_scenario_seed_zero", CM, "write_scenario(clip, scenario, seed=scenario_gen.seed, index=index)", "write_scenario(clip, scenario, seed=0, index=index)", "provenance seed wrong"),
    ("Y08_registry_saved_only_end", CM, "            scenario_registry.add(scenario)\n            scenario_registry.save()\n", "            scenario_registry.add(scenario)\n", "no cross-session dedupe (== Historian D10)"),
    ("Y09_coverage_file_not_written", CM, "            write_scenario_coverage(session, scenario_registry, maps)\n", "", "coverage file absent"),
    ("Y10_traffic_ahead_d0", CM, 'traffic_ahead_m=float(scenario["actors"][0]["s0_m"]) if fam == "cut_in" else None,', 'traffic_ahead_m=float(scenario["actors"][0]["d0_m"]) if fam == "cut_in" else None,', "wrong field"),
    ("Y11_plan_tod_dropped", CM, 'time_of_day_h=float(scenario["tod_h"]),', "time_of_day_h=12.0,", "time of day ignored"),
    ("Y12_plan_weather_clear", CM, 'weather=str(scenario["weather"]),', 'weather="clear",', "weather ignored"),
]


def run_py(py: str, cwd: Path, rel: str, env_extra: dict[str, str] | None = None) -> tuple[int, str]:
    env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", SCENGEN_PROPS_EXAMPLES=os.environ.get("SCENGEN_PROPS_EXAMPLES", "1"))
    env.update(env_extra or {})
    p = subprocess.run(["nice", "-n", "10", py, rel], cwd=str(cwd), capture_output=True, text=True, env=env, timeout=900)
    return p.returncode, p.stdout + p.stderr


def one(m, py: str, base: Path, only_props: bool) -> dict:
    name, rel, old, new, note = m
    work = Path(tempfile.mkdtemp(prefix=f"mut_{name}_", dir=str(base)))
    try:
        shutil.copytree(ROOT / "python", work / "python", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "scripts", work / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        path = work / rel
        text = path.read_text(encoding="utf-8")
        if text.count(old) != 1:
            return {"name": name, "result": "BAD_EDIT", "detail": f"target occurs {text.count(old)} times", "note": note}
        path.write_text(text.replace(old, new), encoding="utf-8")
        try:
            py_compile.compile(str(path), cfile=str(work / "x.pyc"), doraise=True)
        except py_compile.PyCompileError as exc:
            return {"name": name, "result": "INVALID", "detail": exc.msg.strip()[:100], "note": note}
        rc_h, out_h = run_py(py, work, HIST)
        rc_p, out_p = run_py(py, work, PROPS)
        failed = re.findall(r"^FAIL (\S+)", out_p, flags=re.M)
        hist_why = next((ln for ln in reversed(out_h.strip().splitlines()) if ln.strip()), "")[:110] if rc_h else ""
        killers = [k for k, rc in (("hist", rc_h), ("props", rc_p)) if rc]
        return {"name": name, "result": "KILLED" if killers else "SURVIVED", "by": killers, "props_failed": failed[:6],
                "hist_detail": hist_why, "note": note, "hist_rc": rc_h, "props_rc": rc_p}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--out", default="")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args()
    base = Path(tempfile.mkdtemp(prefix="scengen_mut_", dir="/tmp"))
    try:
        # baseline on an untouched copy: both suites must be green or the matrix means nothing
        probe = base / "baseline"
        shutil.copytree(ROOT / "python", probe / "python", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "scripts", probe / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
        rc_h, _ = run_py(a.python, probe, HIST)
        rc_p, _ = run_py(a.python, probe, PROPS)
        print(f"baseline copy: historian rc={rc_h} props rc={rc_p}", flush=True)
        if rc_h or rc_p:
            return 2
        todo = [m for m in MUT if not a.only or m[0] in a.only]
        results = []
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for r in ex.map(lambda m: one(m, a.python, base, False), todo):
                results.append(r)
                print(f"{r['name']:36s} {r['result']:9s} by={r.get('by')} props_failed={r.get('props_failed')} {r.get('hist_detail','')[:70]}", flush=True)
        k = [r for r in results if r["result"] == "KILLED"]
        print(f"mutants: {len(results)} run, {len(k)} killed, {sum(r['result']=='SURVIVED' for r in results)} survived "
              f"{[r['name'] for r in results if r['result']=='SURVIVED']}, invalid/bad {[r['name'] for r in results if r['result'] in ('INVALID','BAD_EDIT')]}")
        print(f"killed by historian only {sum(r['by']==['hist'] for r in k)}, props only {sum(r['by']==['props'] for r in k)}, both {sum(len(r['by'])==2 for r in k)}")
        if a.out:
            Path(a.out).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
        return 0
    finally:
        shutil.rmtree(base, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
