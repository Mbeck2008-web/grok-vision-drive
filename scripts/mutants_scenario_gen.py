#!/usr/bin/env python3
"""Dev-only mutant harness for scripts/test_scenario_gen.py (GVDP-30 scenario generator).

Not part of run_offline_suite.py. Each mutant is an exact text edit applied to the working tree, checked
with py_compile (a mutant that does not compile is INVALID, never KILLED), then scripts/test_scenario_gen.py
is run; files are restored byte-for-byte afterwards (also on Ctrl-C). One line per mutant:
KILLED / SURVIVED / INVALID. Exit 0 only if every mutant is KILLED.

Usage:  python3 scripts/mutants_scenario_gen.py [--only NAME ...] [--verbose]
"""
from __future__ import annotations

import argparse
import py_compile
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = "scripts/test_scenario_gen.py"
SG = "python/collect/scenario_gen.py"
CM = "python/collect/clip_mode.py"
CC = "scripts/collect_clips.py"


@dataclass
class Mutant:
    name: str
    edits: list[tuple[str, str, str]]  # (file, exact old text, new text); old text must occur exactly once
    what: str = ""
    group: str = "base"  # base: Historian's own; ported: Breaker's 23 gap mutants; new: this fix round (R1-R5, rulings, hash numerics)


M = Mutant
MUTANTS: list[Mutant] = [
    # --- hash: every field must count, canonically, with no collisions
    M("H1_hash_drops_weather", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({k: v for k, v in scenario.items() if k != 'weather'}).encode")], "a field dropped from the hash"),
    M("H2_hash_drops_ego", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({k: v for k, v in scenario.items() if k != 'ego'}).encode")], "a nested block dropped from the hash"),
    M("H3_hash_drops_spawn_seed", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({k: v for k, v in scenario.items() if k != 'spawn_seed'}).encode")]),
    M("H4_hash_truncated_to_1_hex", [(SG, ".hexdigest()[:16]", ".hexdigest()[:1]")], "collisions"),
    M("H5_hash_key_order_matters", [(SG, "json.dumps(_norm(scenario), sort_keys=True,", "json.dumps(_norm(scenario), sort_keys=False,")]),
    M("H6_hash_ignores_actor_side", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({**scenario, 'actors': [{k: v for k, v in a.items() if k != 'side'} for a in scenario['actors']]}).encode")], "a nested actor field dropped"),
    # --- dedupe
    M("D1_next_never_skips_registered", [(SG, "if scenario_hash(sc) not in registry.hashes:", "if True:")]),
    M("D2_registry_add_allows_duplicates", [(SG, "if h in self.hashes:\n            raise DuplicateScenario(h)", "if False:\n            raise DuplicateScenario(h)")]),
    M("D3_rejected_not_counted", [(SG, "            registry.rejected += 1\n", "            pass\n")]),
    M("D4_attempt_ignored_in_rng", [(SG, 'f"gvd-scenario:{self.seed}:{index}:{attempt}"', 'f"gvd-scenario:{self.seed}:{index}"')]),
    M("D5_index_ignored_in_rng", [(SG, 'f"gvd-scenario:{self.seed}:{index}:{attempt}"', 'f"gvd-scenario:{self.seed}:0:{attempt}"')]),
    M("D6_seed_ignored_in_rng", [(SG, 'f"gvd-scenario:{self.seed}:{index}:{attempt}"', 'f"gvd-scenario:{index}:{attempt}"')]),
    M("D7_exhaustion_returns_last_draw", [(SG, 'raise ScenarioSpaceExhausted(f"index {index}: {limit} draws were all already registered")', "return sc")]),
    M("D8_registry_load_trusts_inconsistent", [(SG, "if len(reg.hashes) != reg.accepted or sum(sum(b.values()) for b in reg.coverage.values()) != reg.accepted:", "if False:")]),
    M("D9_registry_load_bad_file_resets", [(SG, "        except (ValueError, KeyError, TypeError, AttributeError) as exc:\n            raise RegistryError(f\"{p}: unreadable scenario registry ({type(exc).__name__}: {exc})\") from exc", "        except (ValueError, KeyError, TypeError, AttributeError):\n            return cls(path)")], "a corrupt file silently empties the dedupe memory"),
    M("D10_session_registry_not_saved", [(CM, "            scenario_registry.add(scenario)\n            scenario_registry.save()\n", "            scenario_registry.add(scenario)\n")], "no cross-session dedupe"),
    # --- bounds
    M("B1_lower_bound_exclusive", [(SG, "elif val < lo or val > hi:", "elif val <= lo or val > hi:")], "< -> <= on the lower edge"),
    M("B2_upper_bound_exclusive", [(SG, "elif val < lo or val > hi:", "elif val < lo or val >= hi:")], "> -> >= on the upper edge"),
    M("B3_lower_bound_off_by_one_step", [(SG, "elif val < lo or val > hi:", "elif val < lo - 0.25 or val > hi:")]),
    M("B4_max_traffic_exclusive", [(SG, "traffic > max_traffic:", "traffic >= max_traffic:")]),
    M("B5_draw_exceeds_bound", [(SG, "return _qk(rng.uniform(lo, hi), name)", "return _qk(rng.uniform(lo, hi + 1.0), name)")]),
    M("B6_negative_traffic_allowed", [(SG, '    "traffic": (0, TRAFFIC_MAX),', '    "traffic": (-1, TRAFFIC_MAX),')]),
    M("B7_cut_in_rel_speed_unchecked", [(SG, "if rel < CUT_IN_REL_SPEED[0] - 1e-9 or rel > CUT_IN_REL_SPEED[1] + 1e-9:", "if False:")]),
    M("B8_weather_unchecked", [(SG, "if not isinstance(scenario.get(\"weather\"), str) or scenario.get(\"weather\") not in WEATHERS:", "if False:")]),
    M("B9_no_quantisation", [(SG, "    return round(round(float(value) / step) * step, 6)", "    return float(value)")], "float noise in the hash input"),
    # --- coverage
    M("C1_coverage_counts_double", [(SG, "fam[key] = fam.get(key, 0) + 1", "fam[key] = fam.get(key, 0) + 2")]),
    M("C2_density_edge_off_by_one", [(SG, 'return "low" if traffic <= 2 else', 'return "low" if traffic < 2 else')]),
    M("C3_tod_night_edge", [(SG, "if hour >= 21.0 or hour < 5.0:", "if hour > 21.0 or hour < 5.0:")]),
    M("C4_speed_bucket_edge", [(SG, 'return "slow" if v < 10.0 else', 'return "slow" if v <= 10.0 else')]),
    M("C5_coverage_not_updated", [(SG, "        fam[key] = fam.get(key, 0) + 1\n", "")]),
    M("C6_accepted_not_counted", [(SG, "        self.accepted += 1\n        return h", "        return h")]),
    # --- recorder wiring
    M("R1_default_argv_changed", [(CM, '        "--traffic", str(int(plan.traffic)),', '        "--traffic", str(int(plan.traffic) if plan.traffic else 1),')], "default recorder argv must stay byte-identical"),
    M("R2_flag_default_on", [(CC, '        "--scenario-gen",\n        action="store_true",', '        "--scenario-gen",\n        action="store_true",\n        default=True,')]),
    M("R3_speed_clamp_swapped", [(CM, "        speed_min=float(lo),\n        speed_max=float(hi),", "        speed_min=float(hi),\n        speed_max=float(lo),")]),
    M("R4_traffic_ahead_on_every_family", [(CM, 'traffic_ahead_m=float(scenario["actors"][0]["s0_m"]) if fam == "cut_in" else None,', 'traffic_ahead_m=float(scenario["actors"][0]["s0_m"]),')]),
    M("R5_scenario_json_not_written", [(CM, "            write_scenario(clip, scenario, seed=scenario_gen.seed, index=index)\n", "")]),
    M("R6_spawn_kind_dropped", [(CM, "        spawn_kind=scenario[\"spawn_kind\"],", "        spawn_kind=None,")]),
    M("R7_families_flag_without_gen_ok", [(CC, 'if families and not args.scenario_gen:\n        parser.error("--scenario-families needs --scenario-gen")', "if False:\n        pass")]),
]
G = lambda name, edits, what="": Mutant(name, edits, what, "ported")
N = lambda name, edits, what="": Mutant(name, edits, what, "new")
MUTANTS += [
    # --- Breaker's 23 gap mutants (X09..Y11 of research/scengen_ffd8e5e/mutant_matrix.md), retargeted at the current source
    G("G_X09_validate_nan_unchecked", [(SG, "if not _is_num(val) or val != val:", "if not _is_num(val):")], "NaN leaf passes validate"),
    G("G_X10_validate_bool_unchecked", [(SG, "return isinstance(v, (int, float)) and not isinstance(v, bool)", "return isinstance(v, (int, float))")], "bool accepted as a number"),
    G("G_X11_actors_len_lt1", [(SG, "len(actors) != 1:", "len(actors) < 1:")], "two actors accepted"),
    G("G_X13_rl_d1_unchecked", [(SG, 'if fam == "red_light_runner" and a.get("d1_m") != a.get("d0_m"):', "if False:")]),
    G("G_X14_stalled_d1_unchecked", [(SG, 'if fam == "stalled_car" and a.get("d1_m") != a.get("d0_m"):', "if False:")]),
    G("G_X16_side_zero_allowed", [(SG, 'or a.get("side") not in (-1, 1):', 'or a.get("side") not in (-1, 0, 1):')]),
    G("G_X23_deck_inverted", [(SG, "deck = map_name == DECK_MAP", "deck = map_name != DECK_MAP")]),
    G("G_X24_load_skips_coverage_sum", [(SG, " or sum(sum(b.values()) for b in reg.coverage.values()) != reg.accepted:", ":")]),
    G("G_X25_save_not_atomic", [(SG, 'tmp.write_text(json.dumps(self.to_dict(), indent=1) + "\\n", encoding="utf-8")\n        os.replace(tmp, target)', 'target.write_text(json.dumps(self.to_dict(), indent=1) + "\\n", encoding="utf-8")')]),
    G("G_X26_linear_not_smoothstep", [(SG, "smooth = u * u * (3.0 - 2.0 * u)", "smooth = u")]),
    G("G_X28_ramp_distance_wrong", [(SG, "return v, v0 * t0 + (v0 + v) / 2.0 * u", "return v, v0 * t0 + v * u")]),
    G("G_X30_next_off_by_one", [(SG, "limit = len(registry.hashes) + MAX_ATTEMPTS", "limit = len(registry.hashes) + MAX_ATTEMPTS - 1")]),
    G("G_X32_ctor_min_traffic_1", [(SG, "not (0 <= max_traffic <= TRAFFIC_MAX)", "not (1 <= max_traffic <= TRAFFIC_MAX)")]),
    G("G_X33_ctor_min_lt_max", [(SG, "if not (lo <= self.min_s <= self.max_s <= hi):", "if not (lo <= self.min_s < self.max_s <= hi):")]),
    G("G_X34_get_index_off_by_one", [(SG, "obj = obj[i] if i < len(obj) else None", "obj = obj[i] if i <= len(obj) else None")]),
    G("G_X35_json_ensure_ascii_off", [(SG, "ensure_ascii=True, allow_nan=False", "ensure_ascii=False, allow_nan=False")]),
    G("G_X36_hash_15_hex", [(SG, ".hexdigest()[:16]", ".hexdigest()[:15]")]),
    G("G_X40_ego_speed_jump_8", [(SG, "EGO_SPEED_DELTA = 4.0", "EGO_SPEED_DELTA = 8.0")]),
    G("G_X48_actor_speed_swapped", [(SG, 'v0, v1 = float(a["speed0_mps"]), float(a["speed1_mps"])\n    t0, dur = float(a["trigger_t_s"]), float(a["maneuver_s"])\n    if t <= t0:', 'v1, v0 = float(a["speed0_mps"]), float(a["speed1_mps"])\n    t0, dur = float(a["trigger_t_s"]), float(a["maneuver_s"])\n    if t <= t0:')]),
    G("G_Y03_write_scenario_overwrites", [(CM, 'path = Path(clip) / SCENARIO_FILE\n    with open(path, "x", encoding="utf-8") as fh:', 'path = Path(clip) / SCENARIO_FILE\n    with open(path, "w", encoding="utf-8") as fh:')]),
    G("G_Y04_coverage_rejected_is_accepted", [(CM, '"rejected_duplicates": registry.rejected,', '"rejected_duplicates": registry.accepted,')]),
    G("G_Y05_long_clips_gt1_allowed", [(CM, "if int(long_clips) > 0:\n            raise ValueError(\"scenario_gen cannot", "if int(long_clips) > 1:\n            raise ValueError(\"scenario_gen cannot")]),
    G("G_Y11_plan_tod_dropped", [(CM, 'time_of_day_h=float(scenario["tod_h"]),', "time_of_day_h=12.0,")]),
    # --- R1 (cut-in below 2 cars)
    N("N_R1_cut_in_min_traffic_1", [(SG, '"cut_in": 2,', '"cut_in": 1,')], "cut-in with a single car"),
    N("N_R1_skipped_not_dropped", [(SG, "self.families = tuple(f for f in wanted if f not in self.skipped_families)", "self.families = wanted")]),
    N("N_R1_skipped_not_listed", [(SG, "self.skipped_families = tuple(f for f in wanted if FAMILY_MIN_TRAFFIC[f] > self.max_traffic)", "self.skipped_families = ()")]),
    N("N_R1_no_error_when_none_left", [(SG, "        if not self.families:\n            need", "        if False:\n            need")]),
    # --- R2 (per-clip attempt budget)
    N("N_R2_attempts_capped_at_64", [(SG, "limit = len(registry.hashes) + MAX_ATTEMPTS", "limit = MAX_ATTEMPTS")]),
    N("N_R2_rejected_not_counted", [(SG, "            registry.rejected += 1\n        raise", "            pass\n        raise")]),
    # --- R3 (grid snap keeps [min, max])
    N("N_R3_k_lo_rounds", [(SG, "self._k_lo = math.ceil(self.min_s / step)", "self._k_lo = round(self.min_s / step)")]),
    N("N_R3_k_hi_rounds", [(SG, "self._k_hi = math.floor(self.max_s / step)", "self._k_hi = round(self.max_s / step)")]),
    N("N_R3_no_grid_point_accepted", [(SG, "if self._k_lo > self._k_hi:", "if False:")]),
    N("N_R3_draw_above_k_hi", [(SG, "rng.randint(self._k_lo, self._k_hi)", "rng.randint(self._k_lo, self._k_hi + 1)")]),
    N("N_R3_draw_below_k_lo", [(SG, "rng.randint(self._k_lo, self._k_hi)", "rng.randint(self._k_lo - 1, self._k_hi)")]),
    # --- R4 (failed Registry.add leaves nothing)
    N("N_R4_hash_registered_before_validation", [(SG, "            raise DuplicateScenario(h)\n        problems = validate(", "            raise DuplicateScenario(h)\n        self.hashes.add(h)\n        problems = validate(")]),
    N("N_R4_counted_before_validation", [(SG, "            raise DuplicateScenario(h)\n        problems = validate(", "            raise DuplicateScenario(h)\n        self.accepted += 1\n        problems = validate(")]),
    N("N_R4_bucket_failure_after_hash", [(SG, "        family, key = str(scenario[\"family\"]), bucket_of(scenario)\n", "        self.hashes.add(h)\n        family, key = str(scenario[\"family\"]), bucket_of(scenario)\n")]),
    # --- R5 (validate never raises)
    N("N_R5_validate_raises", [(SG, "    except (TypeError, ValueError, KeyError, IndexError, AttributeError, ArithmeticError) as exc:", "    except ZeroDivisionError as exc:")]),
    N("N_R5_validate_no_dict_guard", [(SG, 'return [f"scenario is a {type(scenario).__name__}, not a dict"]', "pass")]),
    # --- hash numerics (3 == 3.0, -0.0 == 0)
    N("N_H_hash_no_numeric_norm", [(SG, "json.dumps(_norm(scenario), sort_keys=True,", "json.dumps(scenario, sort_keys=True,")]),
    N("N_H_norm_skips_lists", [(SG, "        return [_norm(v) for v in obj]", "        return list(obj)")]),
    N("N_H_norm_skips_dicts", [(SG, "        return {k: _norm(v) for k, v in obj.items()}", "        return dict(obj)")]),
    N("N_H_norm_only_nonneg", [(SG, "if isinstance(obj, float) and math.isfinite(obj) and obj.is_integer():", "if isinstance(obj, float) and math.isfinite(obj) and obj.is_integer() and obj > 0:")], "-0.0 stays distinct from 0"),
    # --- runner speed1: removed, not hashed
    N("N_S_runner_speed1_back_in_draw", [(SG, '"s0_m": s0, "d0_m": d0, "d1_m": d0, "speed0_mps": v0,', '"s0_m": s0, "d0_m": d0, "d1_m": d0, "speed0_mps": v0, "speed1_mps": v0,')]),
    # --- coverage reachability (cut-in has no 'none' density)
    N("N_C_universe_ignores_family_min", [(SG, "for t in range(FAMILY_MIN_TRAFFIC[family], int(max_traffic) + 1)", "for t in range(0, int(max_traffic) + 1)")]),
    N("N_C_universe_ignores_max_traffic", [(SG, "for t in range(FAMILY_MIN_TRAFFIC[family], int(max_traffic) + 1)", "for t in range(FAMILY_MIN_TRAFFIC[family], TRAFFIC_MAX + 1)")]),
    N("N_C_report_counts_unreachable", [(SG, 'covered = sum(1 for k in buckets if k.rsplit("|", 4)[0] in pool and k.rsplit("|", 4)[3] in reachable)', "covered = len(buckets)")]),
    N("N_C_report_ignores_pool", [(SG, 'k.rsplit("|", 4)[0] in pool and k.rsplit("|", 4)[3] in reachable', 'k.rsplit("|", 4)[3] in reachable')]),
    # --- GVD geometry rulings
    N("N_G_cut_in_start_behind_allowed", [(SG, 'if a["s0_m"] < 0.0:', "if False:")]),
    N("N_G_cut_in_midway_overrun_allowed", [(SG, "if _gap_extremes(a, vmax, t_end) < 0.0:", "if False:")]),
    N("N_G_cut_in_end_too_close_allowed", [(SG, "if end_s - vmax * t_end < lo - 1e-9:", "if False:")]),
    N("N_G_cut_in_end_too_far_allowed", [(SG, "if end_s - vmin * t_end > hi + 1e-9:", "if False:")]),
    N("N_G_cut_in_uses_slow_ego", [(SG, "if _gap_extremes(a, vmax, t_end) < 0.0:", "if _gap_extremes(a, vmin, t_end) < 0.0:")]),
    N("N_G_cut_in_gap_lo_zero", [(SG, "CUT_IN_END_GAP_M = (8.0, 40.0)", "CUT_IN_END_GAP_M = (0.0, 40.0)")]),
    N("N_G_cut_in_gap_hi_100", [(SG, "CUT_IN_END_GAP_M = (8.0, 40.0)", "CUT_IN_END_GAP_M = (8.0, 100.0)")]),
    N("N_G_lead_overrun_allowed", [(SG, "if g < LEAD_MIN_GAP_M - 1e-9:", "if False:")]),
    N("N_G_lead_min_gap_negative", [(SG, "LEAD_MIN_GAP_M = 1.0", "LEAD_MIN_GAP_M = -50.0")]),
    N("N_G_lead_uses_slow_ego", [(SG, "        _vmin, vmax = _ego_clamp(scenario)\n        g = _gap_extremes(a, vmax,", "        vmax, _vmin = _ego_clamp(scenario)\n        g = _gap_extremes(a, vmax,")]),
    N("N_G_gap_ignores_ramp_vertex", [(SG, "        times.append(t0 + dur * (v_ego - v0) / (v1 - v0))", "        pass")]),
    N("N_G_runner_tol_5s", [(SG, "RUNNER_ARRIVAL_TOL_S = 1.0", "RUNNER_ARRIVAL_TOL_S = 5.0")]),
    N("N_G_runner_arrival_unchecked", [(SG, "if abs(dt) > RUNNER_ARRIVAL_TOL_S + 1e-9:", "if False:")]),
    N("N_G_runner_ok_window_wide", [(SG, "<= RUNNER_ARRIVAL_TOL_S - 1e-9\n        ]", "<= RUNNER_ARRIVAL_TOL_S + 3.0\n        ]")]),
    N("N_G_runner_cross_time_end", [(SG, 'return float(a["trigger_t_s"]) + float(a["maneuver_s"]) / 2.0', 'return float(a["trigger_t_s"]) + float(a["maneuver_s"])')]),
    N("N_G_ego_arrival_const_speed", [(SG, "        if ego_position(ego, mid) < distance:", "        if float(ego[\"speed0_mps\"]) * mid < distance:")], "runner timed with a constant-speed ego"),
    N("N_G_ego_ramp_instant", [(SG, "    u = min(t - tc, EGO_RAMP_S)\n", "    u = 0.0\n")]),
    N("N_G_cut_in_draw_not_checked", [(SG, 'return None if geometry_problems(probe) else actor\n\n    def _actor_red_light_runner', 'return actor\n\n    def _actor_red_light_runner')]),
    N("N_G_lead_draw_not_checked", [(SG, 'probe = {"family": "normal_traffic", "ego": ego, "actors": [actor], "duration_s": duration}\n        return None if geometry_problems(probe) else actor', 'return actor')]),
    N("N_G_run_clips_skips_geometry", [(CM, "max_traffic=scenario_gen.max_traffic, geometry=True)", "max_traffic=scenario_gen.max_traffic)")]),
    N("N_G_run_clips_ignores_problems", [(CM, "            if problems:  # validate before planning", "            if False:  # validate before planning")]),
]


def _apply(m: Mutant) -> dict[Path, str]:
    saved: dict[Path, str] = {}
    for rel, old, new in m.edits:
        path = ROOT / rel
        text = saved.setdefault(path, path.read_text(encoding="utf-8"))
        cur = path.read_text(encoding="utf-8")
        if cur.count(old) != 1:
            raise SystemExit(f"{m.name}: edit target occurs {cur.count(old)} times in {rel}: {old[:70]!r}")
        path.write_text(cur.replace(old, new), encoding="utf-8")
        del text
    return saved


def run(m: Mutant, verbose: bool) -> str:
    saved: dict[Path, str] = {}
    try:
        for rel, _o, _n in m.edits:
            path = ROOT / rel
            saved.setdefault(path, path.read_text(encoding="utf-8"))
        _apply(m)
        for path in saved:
            with tempfile.TemporaryDirectory() as td:
                try:
                    py_compile.compile(str(path), cfile=str(Path(td) / "x.pyc"), doraise=True)
                except py_compile.PyCompileError as exc:
                    return f"INVALID ({exc.msg.strip()[:80]})"
        proc = subprocess.run([sys.executable, str(ROOT / TEST)], cwd=str(ROOT), capture_output=True, text=True, timeout=600)
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-3:]
        if verbose:
            print("    " + "\n    ".join(tail))
        if proc.returncode != 0:
            why = next((ln for ln in reversed((proc.stdout + proc.stderr).strip().splitlines()) if ln.strip()), "")
            return f"KILLED  ({why[:100]})"
        return "SURVIVED"
    finally:
        for path, text in saved.items():
            path.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    base = subprocess.run([sys.executable, str(ROOT / TEST)], cwd=str(ROOT), capture_output=True, text=True)
    if base.returncode != 0:
        print("baseline test run FAILED; mutants are meaningless\n" + base.stdout[-800:] + base.stderr[-800:])
        return 2
    results = []
    for m in MUTANTS:
        if args.only and m.name not in args.only:
            continue
        r = run(m, args.verbose)
        results.append((m.name, r))
        print(f"{m.name:42s} {r}", flush=True)
    killed = sum(1 for _n, r in results if r.startswith("KILLED"))
    survived = [n for n, r in results if r.startswith("SURVIVED")]
    invalid = [n for n, r in results if r.startswith("INVALID")]
    for grp in ("base", "ported", "new"):
        names = {m.name for m in MUTANTS if m.group == grp}
        got = [(n, r) for n, r in results if n in names]
        print(f"  {grp:7s}: {len(got)} run, {sum(1 for _n, r in got if r.startswith('KILLED'))} killed")
    print(f"mutants: {len(results)} run, {killed} killed, {len(survived)} survived {survived}, {len(invalid)} invalid {invalid}")
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
