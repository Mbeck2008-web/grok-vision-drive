#!/usr/bin/env python3
"""Scenario generator (GVDP-30): determinism, dedupe, bounds, coverage, opt-in recorder wiring.

Offline, stdlib + the repo only. No BeamNG, no GPU.

    py -3 scripts/test_scenario_gen.py
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MAPS = ("west_coast_usa", "italy", "east_coast_usa", "small_island")
N_SAMPLES = 10_000

# Default recorder path, pinned from origin/main cfb17e5 BEFORE this feature existed:
# run_clips(root, clips=8, seed=3, maps=MAPS, max_traffic=6, min_s=30, max_s=60, session_id="golden")
# with a runner that writes nothing and returns 0 (collector --out path replaced by "<clip>").
GOLDEN_ARGV_SHA = "b22a0482e7695b3371b404064c3d3a0a484a312957d2c628e370f08b918745f4"
GOLDEN_SESSION_JSON_SHA = "eb3062163d73eff93e98cb3300f167e52c7cfcfd674606c0ac8b340c358a0db0"
GOLDEN_TREE_SHA = "b456fd4c44222477f49e9707573e87ae5ac97e21f59f9021f7d6333ce7a44a27"


def _gen(seed: int = 7, **kw):
    from python.collect.scenario_gen import ScenarioGenerator

    return ScenarioGenerator(seed, kw.pop("maps", MAPS), **kw)


def _leaves(obj, prefix=()):
    """(path tuple, value) for every scalar leaf; list items are indexed."""
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _leaves(obj[k], prefix + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, prefix + (i,))
    else:
        yield prefix, obj


def _set(obj, path, value):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


def check_module_is_stdlib_only() -> None:
    src = (ROOT / "python" / "collect" / "scenario_gen.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    allowed = set(sys.stdlib_module_names) | {"__future__"}
    extra = mods - allowed
    assert not extra, f"scenario_gen imports non-stdlib modules: {sorted(extra)}"
    assert "beamngpy" not in src and "BNG_HOME" not in src
    print(f"scenario_gen imports stdlib only: {sorted(mods)}")


def check_determinism() -> None:
    from python.collect.scenario_gen import FAMILIES, scenario_hash

    a = [_gen(7).draw(i) for i in range(300)]
    b = [_gen(7).draw(i) for i in range(300)]
    assert a == b
    assert [scenario_hash(x) for x in a] == [scenario_hash(x) for x in b]
    assert [_gen(8).draw(i) for i in range(300)] != a
    # different index => different scenario (the index is part of the rng key)
    assert len({scenario_hash(x) for x in a}) == 300
    assert {x["family"] for x in a} == set(FAMILIES)
    # draw() is pure: asking in another order gives the same answer
    g = _gen(7)
    assert g.draw(250) == a[250] and g.draw(3) == a[3] and g.draw(250) == a[250]
    assert g.draw(3, attempt=1) != g.draw(3, attempt=0)
    print("determinism: same (seed, index, attempt) -> same scenario and hash; seed/index/attempt all matter")


def check_determinism_across_hash_seeds() -> None:
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "from python.collect.scenario_gen import ScenarioGenerator, scenario_hash\n"
        "g = ScenarioGenerator(11, %r)\n"
        "print(','.join(scenario_hash(g.draw(i)) for i in range(40)))\n" % (str(ROOT), MAPS)
    )
    outs = set()
    for hs in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        outs.add(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert len(outs) == 1, "scenario hashes depend on PYTHONHASHSEED"
    print("determinism: identical across PYTHONHASHSEED 0/1/12345 (separate processes)")


def check_hash_is_canonical_and_sensitive() -> None:
    from python.collect.scenario_gen import FAMILIES, scenario_hash

    g = _gen(3)
    seen_paths = set()
    for fam in FAMILIES:
        sc = next(x for x in (g.draw(i) for i in range(400)) if x["family"] == fam)
        base = scenario_hash(sc)
        # key order never matters
        shuffled = json.loads(json.dumps(sc, sort_keys=True))
        assert scenario_hash(shuffled) == base
        assert scenario_hash(copy.deepcopy(sc)) == base
        # provenance never matters: it lives outside the scenario dict
        assert "seed" not in sc and "index" not in sc
        for path, val in _leaves(sc):
            seen_paths.add((fam,) + tuple(p if isinstance(p, str) else "#" for p in path))
            alt = copy.deepcopy(sc)
            if isinstance(val, bool):
                new = not val
            elif isinstance(val, (int, float)):
                new = val + 1
            elif val is None:
                new = "city"
            else:
                new = str(val) + "_x"
            _set(alt, path, new)
            assert scenario_hash(alt) != base, f"hash ignores {fam}:{path}"
        # an added field also changes the hash (no silent whitelist)
        extra = copy.deepcopy(sc)
        extra["zz_new_field"] = 1
        assert scenario_hash(extra) != base
    assert len(seen_paths) >= 25, seen_paths
    print(f"hash: canonical (key order) and sensitive to all {len(seen_paths)} (family, field) leaves checked")


def check_no_duplicates_over_10k() -> None:
    from python.collect.scenario_gen import Registry, scenario_hash

    g = _gen(21)
    reg = Registry()
    hashes = []
    for i in range(N_SAMPLES):
        sc = g.next(i, reg)
        hashes.append(reg.add(sc))
    assert len(hashes) == N_SAMPLES
    assert len(set(hashes)) == N_SAMPLES, "duplicate hashes in 10k stream"
    canon = {json.dumps(g.draw(i), sort_keys=True) for i in range(N_SAMPLES)}
    assert len(canon) == N_SAMPLES, "duplicate canonical params in 10k raw draws"
    assert reg.accepted == N_SAMPLES and len(reg.hashes) == N_SAMPLES
    print(f"dedupe: {N_SAMPLES} stream samples, {len(set(hashes))} distinct hashes, {reg.rejected} resamples")


def check_registry_blocks_repeats() -> None:
    from python.collect.scenario_gen import DuplicateScenario, Registry, ScenarioSpaceExhausted, scenario_hash

    g = _gen(5)
    reg = Registry()
    first = g.draw(9)
    reg.add(first)
    try:
        reg.add(copy.deepcopy(first))
    except DuplicateScenario:
        pass
    else:
        raise AssertionError("registry accepted the same params twice")
    assert reg.accepted == 1
    got = g.next(9, reg)
    assert scenario_hash(got) != scenario_hash(first), "next() returned a registered scenario"
    assert got == g.draw(9, attempt=1), "resample must be the deterministic attempt+1 draw"
    assert reg.rejected == 1

    class Tiny(type(g)):
        def draw(self, index, attempt=0):  # noqa: D401 - a space with only two scenarios
            return super().draw(0, attempt % 2)

    tiny = Tiny(5, MAPS)
    reg2 = Registry()
    reg2.add(tiny.next(0, reg2))
    reg2.add(tiny.next(1, reg2))
    try:
        tiny.next(2, reg2)
    except ScenarioSpaceExhausted:
        pass
    else:
        raise AssertionError("an exhausted space must raise ScenarioSpaceExhausted, not return a repeat")
    print("dedupe: registered hash is never returned again; resample is deterministic; exhaustion raises")


def check_bounds_every_draw() -> None:
    from python.collect.scenario_gen import BOUNDS, TRAFFIC_MAX, validate

    g = _gen(99, max_traffic=TRAFFIC_MAX)
    lows, highs = {}, {}
    for i in range(N_SAMPLES):
        sc = g.draw(i)
        problems = validate(sc, maps=MAPS, max_traffic=TRAFFIC_MAX)
        assert not problems, (i, problems, sc)
        for key, (lo, hi) in BOUNDS.items():
            val = _lookup(sc, key)
            if val is None:
                continue
            assert lo <= val <= hi, (key, val, lo, hi)
            lows[key] = min(lows.get(key, val), val)
            highs[key] = max(highs.get(key, val), val)
    # the draw reaches near both ends of every bound it uses (not a sampler stuck in the middle)
    for key, (lo, hi) in BOUNDS.items():
        if key not in lows:
            raise AssertionError(f"bound {key} never exercised in {N_SAMPLES} draws")
        span = hi - lo
        assert lows[key] <= lo + 0.1 * span + 1e-9, (key, lows[key], lo, hi)
        assert highs[key] >= hi - 0.1 * span - 1e-9, (key, highs[key], lo, hi)
    print(f"bounds: {N_SAMPLES} draws all inside {len(BOUNDS)} bounds and reach both ends")


def _lookup(sc, key):
    """BOUNDS key -> value. 'tod_h', 'ego.speed0_mps', 'cut_in:actors.0.s0_m' (family-scoped)."""
    fam = None
    if ":" in key:
        fam, key = key.split(":", 1)
        if sc["family"] != fam:
            return None
    obj = sc
    for part in key.split("."):
        if part.lstrip("-").isdigit():
            obj = obj[int(part)] if int(part) < len(obj) else None
        else:
            obj = obj[part] if obj is not None else None
        if obj is None:
            return None
    return obj


def _with(sc, key, value):
    out = copy.deepcopy(sc)
    if ":" in key:
        key = key.split(":", 1)[1]
    parts = key.split(".")
    obj = out
    for part in parts[:-1]:
        obj = obj[int(part)] if part.isdigit() else obj[part]
    obj[parts[-1]] = value
    return out


def check_validate_edges() -> None:
    """Exact bound is valid; one grid step outside is not. Kills `<` -> `<=` style mutants."""
    from python.collect.scenario_gen import BOUNDS, STEPS, TRAFFIC_MAX, validate

    g = _gen(4, max_traffic=TRAFFIC_MAX)
    pool = [g.draw(i) for i in range(600)]
    checked = 0
    for key, (lo, hi) in BOUNDS.items():
        fam = key.split(":", 1)[0] if ":" in key else None
        sc = next((x for x in pool if (fam is None or x["family"] == fam) and _lookup(x, key) is not None), None)
        assert sc is not None, key
        step = STEPS.get(key.rsplit(".", 1)[-1].rsplit(":", 1)[-1], 1)
        for val, ok in ((lo, True), (hi, True), (round(lo - step, 6), False), (round(hi + step, 6), False)):
            cand = _with(sc, key, val)
            # only the problem about this very key counts (dependent-field rules have their own labels)
            problems = [p for p in validate(cand, maps=MAPS, max_traffic=TRAFFIC_MAX) if p.startswith(key + " ")]
            if ok and problems:
                raise AssertionError(f"{key}={val} (bound edge) wrongly rejected: {problems}")
            if not ok and not problems:
                raise AssertionError(f"{key}={val} outside [{lo},{hi}] was accepted")
            checked += 1
    # cut-in relative rules: speed0 within ego-6 .. ego+1, speed1 within [speed0-4, speed0]
    cut = next(x for x in pool if x["family"] == "cut_in")
    cut["ego"]["speed0_mps"] = 15.0
    for v0, v1, ok in ((16.0, 16.0, True), (9.0, 9.0, True), (16.5, 16.0, False), (8.5, 8.5, False),
                       (16.0, 16.5, False), (16.0, 12.0, True), (16.0, 11.5, False)):
        cand = copy.deepcopy(cut)
        cand["actors"][0].update(speed0_mps=v0, speed1_mps=v1)
        bad = [q for q in validate(cand, maps=MAPS, max_traffic=TRAFFIC_MAX) if q.startswith("cut_in:rel_speed") or q.startswith("cut_in:brake")]
        assert bool(bad) is (not ok), (v0, v1, ok, bad)
    sc = pool[0]
    assert validate(sc, maps=MAPS, max_traffic=TRAFFIC_MAX) == []
    assert validate(sc, maps=("zz_map",), max_traffic=TRAFFIC_MAX), "map outside the pool must fail"
    bad = copy.deepcopy(sc)
    bad["weather"] = "snow"
    assert validate(bad, maps=MAPS, max_traffic=6)
    bad = copy.deepcopy(sc)
    bad["traffic"] = 7
    assert validate(bad, maps=MAPS, max_traffic=6), "traffic above the caller's max_traffic must fail"
    bad = copy.deepcopy(sc)
    bad["traffic"] = -1
    assert validate(bad, maps=MAPS, max_traffic=6)
    print(f"validate: {checked} edge cases (bound, bound+-step) behave; pool/weather/traffic checks fail closed")


def check_grid() -> None:
    from python.collect.scenario_gen import STEPS

    g = _gen(12)
    for i in range(2000):
        sc = g.draw(i)
        for path, val in _leaves(sc):
            if isinstance(val, float):
                name = [p for p in path if isinstance(p, str)][-1]
                step = STEPS[name]
                k = round(val / step)
                assert abs(val - k * step) < 1e-6, (path, val, step)
    print("grid: every float param sits on its quantisation step (stable hash input)")


def check_family_semantics() -> None:
    from python.collect import clip_mode
    from python.collect.scenario_gen import BOUNDS, FAMILIES, actor_track

    g = _gen(31)
    fams = {f: [] for f in FAMILIES}
    for i in range(1500):
        sc = g.draw(i)
        fams[sc["family"]].append(sc)
    assert all(len(v) > 100 for v in fams.values()), {k: len(v) for k, v in fams.items()}
    # cut-in bounds agree with the recorder's own cut-in observer (clip_mode CUT_IN_*)
    assert BOUNDS["cut_in:actors.0.d0_m"][0] >= clip_mode.CUT_IN_FROM_M
    assert BOUNDS["cut_in:actors.0.d1_m"][1] <= clip_mode.CUT_IN_TO_M
    assert BOUNDS["cut_in:actors.0.s0_m"][1] <= clip_mode.CUT_IN_AHEAD_MAX_M
    for sc in fams["cut_in"]:
        a = sc["actors"][0]
        assert len(sc["actors"]) == 1 and a["maneuver"] == "lane_change" and sc["ego"]["route"] == "lane_follow"
        assert a["d0_m"] >= 2.8 and a["d1_m"] <= 0.5 and a["side"] in (-1, 1)
        assert a["speed1_mps"] <= a["speed0_mps"]
        assert sc["traffic"] >= 2
        t0, t1 = a["trigger_t_s"], a["trigger_t_s"] + a["maneuver_s"]
        assert abs(actor_track(a, t0 - 0.5)[1] - a["side"] * a["d0_m"]) < 1e-9
        assert abs(actor_track(a, t1 + 0.5)[1] - a["side"] * a["d1_m"]) < 1e-9
        ds = [abs(actor_track(a, t0 + (t1 - t0) * k / 10)[1]) for k in range(11)]
        assert all(x >= y - 1e-9 for x, y in zip(ds, ds[1:])), "lateral approach must be monotone"
    for sc in fams["red_light_runner"]:
        a = sc["actors"][0]
        assert a["maneuver"] == "cross" and a["d1_m"] == a["d0_m"] and sc["spawn_kind"] == "city"
        t0, t1 = a["trigger_t_s"], a["trigger_t_s"] + a["maneuver_s"]
        d_start, d_end = actor_track(a, t0)[1], actor_track(a, t1)[1]
        assert d_start * d_end < 0, "a runner must end on the other side of the ego path"
        assert actor_track(a, t0)[0] == actor_track(a, t1)[0] == a["s0_m"]
        assert sc["ego"]["route"] in ("straight", "turn_left", "turn_right")
    for sc in fams["stalled_car"]:
        a = sc["actors"][0]
        assert a["maneuver"] == "hold" and a["speed0_mps"] == 0.0 and a["speed1_mps"] == 0.0
        assert actor_track(a, 5.0) == (a["s0_m"], a["side"] * a["d0_m"], 0.0)
    for sc in fams["normal_traffic"]:
        a = sc["actors"][0]
        assert a["maneuver"] == "follow" and len(sc["actors"]) == 1
    print("families: cut-in agrees with the recorder observer bounds; runner crosses; stalled holds; normal follows")


def check_coverage_counts() -> None:
    from python.collect.scenario_gen import FAMILIES, Registry, bucket_of, bucket_universe

    g = _gen(77)
    reg = Registry()
    specs = []
    for i in range(3000):
        sc = g.next(i, reg)
        reg.add(sc)
        specs.append(sc)
    # independent recount, straight from the specs
    exp = {}
    for sc in specs:
        tod = sc["tod_h"]
        tb = "night" if (tod >= 21.0 or tod < 5.0) else ("day" if 8.0 <= tod < 17.0 else "dawn_dusk")
        t = sc["traffic"]
        db = "none" if t == 0 else ("low" if t <= 2 else ("mid" if t <= 4 else "high"))
        v = sc["ego"]["speed0_mps"]
        sb = "slow" if v < 10.0 else ("mid" if v < 18.0 else "fast")
        key = f"{sc['map']}|{tb}|{sc['weather']}|{db}|{sb}"
        assert bucket_of(sc) == key, (bucket_of(sc), key)
        exp.setdefault(sc["family"], {}).setdefault(key, 0)
        exp[sc["family"]][key] += 1
    assert reg.coverage == exp
    assert sum(sum(b.values()) for b in reg.coverage.values()) == reg.accepted == 3000
    assert set(reg.coverage) <= set(FAMILIES)
    uni = bucket_universe(MAPS)
    assert uni == len(MAPS) * 3 * 3 * 4 * 3, uni
    rep = reg.report(MAPS)
    for fam in FAMILIES:
        assert rep[fam]["covered"] == len(exp[fam]) and rep[fam]["total"] == uni
        assert rep[fam]["count"] == sum(exp[fam].values())
        assert 0.0 < rep[fam]["fraction"] <= 1.0
    print(f"coverage: per-family/bucket counts match an independent recount ({reg.accepted} scenarios, {uni} buckets/family)")


def check_registry_persistence(tmp: Path) -> None:
    from python.collect.scenario_gen import Registry, RegistryError

    g = _gen(13)
    reg = Registry.load(tmp / "scenario_registry.json")
    assert reg.accepted == 0
    for i in range(50):
        reg.add(g.next(i, reg))
    reg.save()
    assert not list(tmp.glob("*.tmp")), "atomic save left a temp file"
    back = Registry.load(tmp / "scenario_registry.json")
    assert back.hashes == reg.hashes and back.coverage == reg.coverage and back.accepted == 50
    nxt = g.next(0, back)  # index 0 is already used: must resample
    assert nxt != g.draw(0)
    # corrupt / foreign files raise, never silently reset the dedupe memory
    p = tmp / "bad.json"
    for text in ("{not json", json.dumps({"kind": "other"}), json.dumps({"kind": "gvd_scenario_registry", "schema": 99})):
        p.write_text(text, encoding="utf-8")
        try:
            Registry.load(p)
        except RegistryError:
            pass
        else:
            raise AssertionError(f"bad registry accepted: {text}")
    # a registry whose counts disagree with its hashes is damaged: raise, do not trust it
    good = json.loads((tmp / "scenario_registry.json").read_text(encoding="utf-8"))
    for field, val in (("accepted", 49), ("hashes", good["hashes"][:-1])):
        broken = dict(good, **{field: val})
        p.write_text(json.dumps(broken), encoding="utf-8")
        try:
            Registry.load(p)
        except RegistryError:
            pass
        else:
            raise AssertionError(f"registry with inconsistent {field} accepted")
    print("registry: atomic save, round-trip equal, corrupt/foreign/inconsistent file raises")


def _fake_runner_factory(argvs):
    def runner(argv):
        out = Path(argv[argv.index("--out") + 1])
        argvs.append(list(argv))
        return 0

    return runner


def check_default_recorder_unchanged(tmp: Path) -> None:
    from python.collect.clip_mode import run_clips

    argvs = []

    def runner(argv):
        out = Path(argv[argv.index("--out") + 1])
        argvs.append([a.replace(str(out), "<clip>") for a in argv])
        return 0

    s = run_clips(tmp, clips=8, seed=3, maps=MAPS, max_traffic=6, runner=runner, min_s=30.0, max_s=60.0,
                  session_id="golden", log=lambda m: None)
    names = sorted(str(p.relative_to(s)) for p in s.rglob("*"))
    assert hashlib.sha256(json.dumps(argvs).encode()).hexdigest() == GOLDEN_ARGV_SHA
    assert hashlib.sha256((s / "session.json").read_text().encode()).hexdigest() == GOLDEN_SESSION_JSON_SHA
    assert hashlib.sha256(json.dumps(names).encode()).hexdigest() == GOLDEN_TREE_SHA
    assert not any("scenario" in n for n in names)
    assert not (tmp / "scenario_registry.json").exists()
    # explicit None is the same as not passing it
    argvs2 = []

    def runner2(argv):
        out = Path(argv[argv.index("--out") + 1])
        argvs2.append([a.replace(str(out), "<clip>") for a in argv])
        return 0

    s2 = run_clips(tmp, clips=8, seed=3, maps=MAPS, max_traffic=6, runner=runner2, min_s=30.0, max_s=60.0,
                   session_id="golden2", log=lambda m: None, scenario_gen=None)
    assert argvs2 == argvs
    import collect_clips

    args = collect_clips.parse_args(["--out", str(tmp)])
    assert args.scenario_gen is False and args.scenario_families is None
    print("default recorder: argv, session.json and folder tree byte-identical to the pre-feature golden; flag off by default")


def check_opt_in_run_clips(tmp: Path) -> None:
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import FAMILIES, Registry, ScenarioGenerator, scenario_hash, validate

    argvs: list = []
    gen = ScenarioGenerator(5, MAPS, max_traffic=6)
    s = run_clips(tmp, clips=12, seed=5, maps=MAPS, max_traffic=6, runner=_fake_runner_factory(argvs),
                  session_id="sg1", log=lambda m: None, scenario_gen=gen)
    clips = sorted(p for p in s.iterdir() if p.is_dir())
    assert len(clips) == 12
    reg = Registry.load(tmp / "scenario_registry.json")
    assert reg.accepted == 12 and len(reg.hashes) == 12
    hashes = []
    for clip, argv in zip(clips, argvs):
        doc = json.loads((clip / "scenario.json").read_text(encoding="utf-8"))
        assert doc["kind"] == "gvd_scenario" and doc["schema"] == 1
        sc = doc["scenario"]
        assert doc["hash"] == scenario_hash(sc) and doc["hash"] in reg.hashes
        assert not validate(sc, maps=MAPS, max_traffic=6)
        assert doc["provenance"]["seed"] == 5
        hashes.append(doc["hash"])
        tags = json.loads((clip / "clip_tags.json").read_text(encoding="utf-8"))
        assert tags["scenario"]["hash"] == doc["hash"] and tags["scenario"]["family"] == sc["family"]
        assert "scenario_gen" in tags["tags"] and sc["family"] in tags["tags"]
        # the flags the collector already understands carry the scenario
        assert argv[argv.index("--maps") + 1] == sc["map"]
        assert argv[argv.index("--traffic") + 1] == str(sc["traffic"])
        assert argv[argv.index("--weather") + 1] == sc["weather"]
        assert argv[argv.index("--spawn-seed") + 1] == str(sc["spawn_seed"])
        assert float(argv[argv.index("--clip-s") + 1]) == sc["duration_s"]
        assert float(argv[argv.index("--speed-min") + 1]) == min(sc["ego"]["speed0_mps"], sc["ego"]["speed1_mps"])
        assert float(argv[argv.index("--speed-max") + 1]) == max(sc["ego"]["speed0_mps"], sc["ego"]["speed1_mps"])
        if sc["spawn_kind"]:
            assert argv[argv.index("--spawn-kind") + 1] == sc["spawn_kind"]
        else:
            assert "--spawn-kind" not in argv
        if sc["family"] == "cut_in":
            assert float(argv[argv.index("--traffic-ahead-m") + 1]) == sc["actors"][0]["s0_m"]
        else:
            assert "--traffic-ahead-m" not in argv
    assert len(set(hashes)) == 12
    cov = json.loads((s / "scenario_coverage.json").read_text(encoding="utf-8"))
    assert cov["kind"] == "gvd_scenario_coverage" and cov["accepted"] == 12
    assert sum(sum(b.values()) for b in cov["coverage"].values()) == 12
    manifest = json.loads((s / "session.json").read_text(encoding="utf-8"))
    assert manifest["scenario_gen"]["families"] == list(FAMILIES) and manifest["scenario_gen"]["seed"] == 5
    # second session, same seed, same root: the registry forces new scenarios
    argvs2: list = []
    s2 = run_clips(tmp, clips=12, seed=5, maps=MAPS, max_traffic=6, runner=_fake_runner_factory(argvs2),
                   session_id="sg2", log=lambda m: None, scenario_gen=ScenarioGenerator(5, MAPS, max_traffic=6))
    hashes2 = [json.loads((c / "scenario.json").read_text(encoding="utf-8"))["hash"] for c in sorted(p for p in s2.iterdir() if p.is_dir())]
    assert not set(hashes) & set(hashes2), "a scenario repeated across sessions"
    reg2 = Registry.load(tmp / "scenario_registry.json")
    assert reg2.accepted == 24 and reg2.rejected >= 12
    print("opt-in: scenario.json/tags/registry/coverage written; flags reach the collector; no repeat across sessions")


def check_cli_flags(tmp: Path) -> None:
    import collect_clips

    a = collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", "--scenario-families", "cut_in,stalled_car"])
    assert a.scenario_gen is True and a.scenario_families == ("cut_in", "stalled_car")
    for bad in (
        ["--out", str(tmp), "--scenario-gen", "--scenario-families", "cut_in,nope"],
        ["--out", str(tmp), "--scenario-gen", "--long-clips", "1"],
        ["--out", str(tmp), "--scenario-families", "cut_in"],
        ["--out", str(tmp), "--scenario-gen", "--edge-cases", "night"],
    ):
        try:
            collect_clips.parse_args(bad)
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(f"accepted {bad}")
    print("cli: --scenario-gen/--scenario-families parse; conflicting flags exit 2")


def main() -> None:
    from gvd_test_env import collect_root

    check_module_is_stdlib_only()
    check_determinism()
    check_determinism_across_hash_seeds()
    check_hash_is_canonical_and_sensitive()
    check_no_duplicates_over_10k()
    check_registry_blocks_repeats()
    check_bounds_every_draw()
    check_validate_edges()
    check_grid()
    check_family_semantics()
    check_coverage_counts()
    with collect_root() as root:
        check_registry_persistence(Path(root))
    with collect_root() as root:
        check_default_recorder_unchanged(Path(root))
    with collect_root() as root:
        check_opt_in_run_clips(Path(root))
    with collect_root() as root:
        check_cli_flags(Path(root))
    print("test_scenario_gen: OK")


if __name__ == "__main__":
    main()
