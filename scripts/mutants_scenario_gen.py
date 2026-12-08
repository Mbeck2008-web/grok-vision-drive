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


M = Mutant
MUTANTS: list[Mutant] = [
    # --- hash: every field must count, canonically, with no collisions
    M("H1_hash_drops_weather", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({k: v for k, v in scenario.items() if k != 'weather'}).encode")], "a field dropped from the hash"),
    M("H2_hash_drops_ego", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({k: v for k, v in scenario.items() if k != 'ego'}).encode")], "a nested block dropped from the hash"),
    M("H3_hash_drops_spawn_seed", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({k: v for k, v in scenario.items() if k != 'spawn_seed'}).encode")]),
    M("H4_hash_truncated_to_1_hex", [(SG, ".hexdigest()[:16]", ".hexdigest()[:1]")], "collisions"),
    M("H5_hash_key_order_matters", [(SG, "json.dumps(scenario, sort_keys=True,", "json.dumps(scenario, sort_keys=False,")]),
    M("H6_hash_ignores_actor_side", [(SG, "return hashlib.sha256(canonical_json(scenario).encode", "return hashlib.sha256(canonical_json({**scenario, 'actors': [{k: v for k, v in a.items() if k != 'side'} for a in scenario['actors']]}).encode")], "a nested actor field dropped"),
    # --- dedupe
    M("D1_next_never_skips_registered", [(SG, "if scenario_hash(sc) not in registry.hashes:", "if True:")]),
    M("D2_registry_add_allows_duplicates", [(SG, "if h in self.hashes:\n            raise DuplicateScenario(h)", "if False:\n            raise DuplicateScenario(h)")]),
    M("D3_rejected_not_counted", [(SG, "            registry.rejected += 1\n", "            pass\n")]),
    M("D4_attempt_ignored_in_rng", [(SG, 'f"gvd-scenario:{self.seed}:{int(index)}:{int(attempt)}"', 'f"gvd-scenario:{self.seed}:{int(index)}"')]),
    M("D5_index_ignored_in_rng", [(SG, 'f"gvd-scenario:{self.seed}:{int(index)}:{int(attempt)}"', 'f"gvd-scenario:{self.seed}:0:{int(attempt)}"')]),
    M("D6_seed_ignored_in_rng", [(SG, 'f"gvd-scenario:{self.seed}:{int(index)}:{int(attempt)}"', 'f"gvd-scenario:{int(index)}:{int(attempt)}"')]),
    M("D7_exhaustion_returns_last_draw", [(SG, 'raise ScenarioSpaceExhausted(f"index {index}: {MAX_ATTEMPTS} draws were all already registered")', "return sc")]),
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
    M("B8_weather_unchecked", [(SG, "if scenario.get(\"weather\") not in WEATHERS:", "if False:")]),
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
    print(f"mutants: {len(results)} run, {killed} killed, {len(survived)} survived {survived}, {len(invalid)} invalid {invalid}")
    return 0 if killed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
