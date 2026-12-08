"""Minimal reproducers for every confirmed defect / spec question in the scenario generator at ffd8e5e (Breaker, swarm-4).
Run from the repo root:  python3 research/scengen_ffd8e5e/counterexamples.py   (stdlib only, prints each case; exit 0)
Each block prints the minimal input and the observed output; nothing is asserted so it keeps working after a fix
(a fixed case prints "no longer reproduces")."""
import copy, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from python.collect import scenario_gen as sg

MAPS = ("west_coast_usa", "italy")
def base(fam, seed=11):
    return sg.ScenarioGenerator(seed, MAPS, families=(fam,)).draw(0)
def show(tag, text):
    print(f"[{tag}] {text}")

# K1: cut_in with --max-traffic 0 or 1 (collect_clips allows it: only > 8 is rejected)
for mt in (0, 1):
    g = sg.ScenarioGenerator(0, MAPS, families=("cut_in",), max_traffic=mt)
    sc = g.draw(0)
    show("K1", f"ScenarioGenerator(0, maps, families=('cut_in',), max_traffic={mt}).draw(0): traffic={sc['traffic']}; validate -> {sg.validate(sc, maps=MAPS, max_traffic=mt)}")

# K2: same --seed (default 0) across sessions sharing one registry: index 0 burns one attempt per session
g = sg.ScenarioGenerator(0, MAPS); reg = sg.Registry()
for k in range(1, 70):
    try:
        reg.add(g.next(0, reg))
    except sg.ScenarioSpaceExhausted as exc:
        show("K2", f"session #{k} (1 clip each, seed 0, shared registry): {type(exc).__name__}: {exc}"); break
else:
    show("K2", "no longer reproduces")

# K3: clip length outside the requested --min-s/--max-s because of the 0.5 s grid snap
g = sg.ScenarioGenerator(1, MAPS, min_s=30.75, max_s=30.85)
show("K3", f"min_s=30.75 max_s=30.85 -> durations {sorted({g.draw(i)['duration_s'] for i in range(12)})}")
g = sg.ScenarioGenerator(1, MAPS, min_s=59.8, max_s=59.9)
show("K3", f"min_s=59.8 max_s=59.9 -> durations {sorted({g.draw(i)['duration_s'] for i in range(12)})}")

# K4: validate() raises instead of listing problems on malformed input
for label, mut in (("actors=[None]", lambda d: d.__setitem__("actors", [None])), ("actors=[1]", lambda d: d.__setitem__("actors", [1])),
                   ("ego=1", lambda d: d.__setitem__("ego", 1)), ("ego='abc'", lambda d: d.__setitem__("ego", "abc")),
                   ("cut_in actors.0.speed0_mps='x'", lambda d: d["actors"][0].__setitem__("speed0_mps", "x"))):
    d = copy.deepcopy(base("cut_in")); mut(d)
    try:
        r = sg.validate(d, maps=MAPS)
        show("K4", f"{label}: returned {r[:2]}")
    except Exception as exc:
        show("K4", f"{label}: RAISES {type(exc).__name__}: {exc}")

# K5: validator accepts non-integer counts / off-grid values; K15: bool/float stand in for schema and side
d = base("normal_traffic"); d["traffic"] = 3.5; show("K5", f"traffic=3.5 -> {sg.validate(d, maps=MAPS)}")
d = base("normal_traffic"); d["traffic"] = 3.0; show("K5", f"traffic=3.0 -> {sg.validate(d, maps=MAPS)}; hash(3)!=hash(3.0): {sg.scenario_hash({**d,'traffic':3}) != sg.scenario_hash(d)} (K11)")
d = base("normal_traffic"); d["spawn_seed"] = 5.5; show("K5", f"spawn_seed=5.5 -> {sg.validate(d, maps=MAPS)}")
d = base("normal_traffic"); d["tod_h"] = d["tod_h"] + 0.013; show("K5c", f"tod_h off the 0.25 grid -> {sg.validate(d, maps=MAPS)}")
d = base("normal_traffic"); d["schema"] = True; show("K15", f"schema=True -> {sg.validate(d, maps=MAPS)}")
d = base("normal_traffic"); d["actors"][0]["side"] = True if d["actors"][0]["side"] == 1 else 1.0; show("K15", f"side={d['actors'][0]['side']!r} -> {sg.validate(d, maps=MAPS)}")

# K6: a failed Registry.add leaves the hash registered but not counted; the next save writes an unloadable file
reg = sg.Registry(); bad = base("cut_in"); del bad["ego"]
try: reg.add(bad)
except Exception as exc: show("K6", f"add(no ego) raised {type(exc).__name__}")
show("K6", f"after the failed add: hashes={len(reg.hashes)} accepted={reg.accepted} coverage={reg.coverage}")
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "r.json"; reg.save(p)
    try: sg.Registry.load(p); show("K6", "reload ok")
    except sg.RegistryError as exc: show("K6", f"reload -> RegistryError: {str(exc)[-50:]}")

# K7: load accepts negative bucket counts and non-hex hashes as long as the sums line up
reg = sg.Registry(); reg.add(base("cut_in")); doc = reg.to_dict(); fam = next(iter(doc["coverage"]))
doc["coverage"][fam] = {"a": 5, "b": -4}; doc["hashes"] = ["not a hash"]
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "r.json"; p.write_text(json.dumps(doc))
    try: r = sg.Registry.load(p); show("K7", f"loaded: hashes={r.hashes} coverage={r.coverage}")
    except sg.RegistryError: show("K7", "no longer reproduces")

# K8: cut-in car geometry. Actor frame = s ahead of the EGO START; ego holds its slowest profile speed.
g = sg.ScenarioGenerator(0, MAPS, families=("cut_in",)); worst = None; behind = 0; n = 5000
for i in range(n):
    sc = g.draw(i); a, e = sc["actors"][0], sc["ego"]; tm = a["trigger_t_s"] + a["maneuver_s"] / 2
    gap = sg.actor_track(a, tm)[0] - min(e["speed0_mps"], e["speed1_mps"]) * tm
    behind += gap < 0
    if worst is None or gap < worst[0]: worst = (gap, i, tm)
show("K8", f"{behind}/{n} cut_in draws (seed 0) have the cut-in car BEHIND the ego at mid lane-change; worst gap {worst[0]:.1f} m at index {worst[1]}, t={worst[2]} s")
sc = g.draw(worst[1]); show("K8", f"worst scenario ego={sc['ego']} actor={sc['actors'][0]}")

# K9: report() total includes buckets that cut_in cannot reach (traffic >= 2 -> density 'none' impossible)
g = sg.ScenarioGenerator(0, MAPS[:1], families=("cut_in",)); reached = {sg.bucket_of(g.draw(i)) for i in range(30000)}
show("K9", f"cut_in reaches {len(reached)} of {sg.bucket_universe(MAPS[:1])} buckets in 30000 draws (density 'none' unreachable) -> fraction caps at {len(reached)/sg.bucket_universe(MAPS[:1]):.3f}")

# K10 / K12 / K13 / K14
show("K10", f"ScenarioGenerator(0, 'italy').maps = {sg.ScenarioGenerator(0, 'italy').maps}")
for kw in (dict(seed=float('inf')), dict(seed=0, max_traffic=float('inf'))):
    s = kw.pop('seed')
    try: sg.ScenarioGenerator(s, MAPS, **kw)
    except Exception as exc: show("K12", f"ScenarioGenerator({s}, maps, **{kw}) -> {type(exc).__name__}: {exc}")
g = sg.ScenarioGenerator(0, MAPS); show("K13", f"draw(1.9) == draw(1): {g.draw(1.9) == g.draw(1)}")
a = base("normal_traffic")["actors"][0]; show("K14", f"actor_track(a, nan) = {sg.actor_track(a, float('nan'))}")

# K16: red_light_runner speed1_mps never affects actor_track (hashed, drawn, unused)
a = dict(base("red_light_runner")["actors"][0]); a["speed1_mps"] = a["speed0_mps"] + 5
show("K16", f"speed0={a['speed0_mps']} speed1={a['speed1_mps']} -> speeds over time {sorted({sg.actor_track(a, t)[2] for t in (0, a['trigger_t_s'] + a['maneuver_s'] / 2, 99)})}")

# red-light timing and normal-traffic overrun (measures)
g = sg.ScenarioGenerator(0, MAPS); dev = []
for i in range(20000):
    sc = g.draw(i)
    if sc["family"] == "red_light_runner":
        a, e = sc["actors"][0], sc["ego"]; dev.append(abs(a["trigger_t_s"] + a["maneuver_s"] / 2 - a["s0_m"] / e["speed0_mps"]))
show("M1", f"red_light_runner |t_runner_at_ego_path - t_ego_reaches_conflict| (ego const speed0): n={len(dev)} max={max(dev):.2f}s, >2s: {sum(d > 2 for d in dev)}")
