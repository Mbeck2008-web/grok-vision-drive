"""Differential check that the survivors of the mutation run are EQUIVALENT mutants on the valid domain (Breaker, swarm-4).
Run from the repo root: python3 research/scengen_ffd8e5e/equivalence_check.py"""
import importlib.util, random, sys, shutil, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SG = ROOT / "python/collect/scenario_gen.py"
src = SG.read_text()
MUT = {
 "X18_cutin_relspeed_floor_removed": ('        v0 = max(v0, _qk(ego_v + CUT_IN_REL_SPEED[0], "speed0_mps"))\n', ""),
 "X20_rl_span_unclamped": ('span = _qk(min(10.0, max(1.5, 2.0 * d0 / v0)), "maneuver_s")', 'span = _qk(2.0 * d0 / v0, "maneuver_s")'),
 "X31_speed_dist_t_le_t0": ("    if t <= t0:\n        return v0, v0 * max(t, 0.0)", "    if t < t0:\n        return v0, v0 * max(t, 0.0)"),
}
def load(text, name):
    d = Path(tempfile.mkdtemp()); f = d / f"{name}.py"; f.write_text(text)
    spec = importlib.util.spec_from_file_location(name, f); m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
orig = load(src, "sg_orig")
MAPS = ("west_coast_usa", "italy")
for name, (old, new) in MUT.items():
    assert src.count(old) == 1
    mut = load(src.replace(old, new), "sg_" + name[:3])
    diffs = 0; n = 0
    for seed in (0, 1, 7):
        g1, g2 = orig.ScenarioGenerator(seed, MAPS), mut.ScenarioGenerator(seed, MAPS)
        for i in range(100000):
            n += 1; diffs += g1.draw(i) != g2.draw(i)
    td = 0; nt = 0
    rng = random.Random(5)
    g1 = orig.ScenarioGenerator(3, MAPS)
    for i in range(20000):
        a = g1.draw(i)["actors"][0]
        for t in (a["trigger_t_s"], a["trigger_t_s"] + a["maneuver_s"], -1.0, 0.0, rng.uniform(0, 80)):
            nt += 1; td += orig.actor_track(a, t) != mut.actor_track(a, t)
    print(f"{name}: draw() differs in {diffs}/{n} draws; actor_track differs in {td}/{nt} valid-domain evaluations (incl. t == trigger and t == trigger+maneuver)")
