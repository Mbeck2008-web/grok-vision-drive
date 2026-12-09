#!/usr/bin/env python3
"""Scenario generator (GVDP-30): determinism, dedupe, bounds, coverage, opt-in recorder wiring.

Offline, stdlib + the repo only. No BeamNG, no GPU.

    py -3 scripts/test_scenario_gen.py
"""
from __future__ import annotations

import ast
import contextlib
import copy
import io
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
    rep = reg.report(MAPS, 6)
    for fam in FAMILIES:
        # cut-in always has >= 2 traffic cars, so its "none" density buckets are unreachable and not counted
        want_total = uni if fam != "cut_in" else len(MAPS) * 3 * 3 * 3 * 3
        assert rep[fam]["covered"] == len(exp[fam]) and rep[fam]["total"] == want_total, (fam, rep[fam])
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


def check_run_clips_seed_comes_from_generator(tmp: Path) -> None:
    """run seed != generator seed: every recorded seed is the generator's (kills Y06)."""
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import ScenarioGenerator

    s = run_clips(tmp, clips=4, seed=77, maps=MAPS, max_traffic=6, runner=_fake_runner_factory([]),
                  session_id="sgseed", log=lambda m: None, scenario_gen=ScenarioGenerator(5, MAPS, max_traffic=6))
    clips = sorted(p for p in s.iterdir() if p.is_dir())
    assert len(clips) == 4
    for clip in clips:
        tags = json.loads((clip / "clip_tags.json").read_text(encoding="utf-8"))
        assert tags["seed"] == 5, f"clip_tags seed {tags['seed']} != generator seed 5"
        doc = json.loads((clip / "scenario.json").read_text(encoding="utf-8"))
        assert doc["provenance"]["seed"] == 5
    manifest = json.loads((s / "session.json").read_text(encoding="utf-8"))
    assert manifest["scenario_gen"]["seed"] == 5
    print("run_clips seed=77 with ScenarioGenerator(5): clip_tags, scenario.json and manifest record 5")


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


# ======================================================================================================
# Follow-up (Breaker props on ffd8e5e, GVD rulings): R1-R5, hash numerics, runner speed1, coverage
# reachability, geometry rulings, and the 23 gaps Breaker's mutants found in the first suite.
# ======================================================================================================
def _first(fam: str, seed: int = 11, maps=MAPS, **kw):
    from python.collect.scenario_gen import ScenarioGenerator

    return ScenarioGenerator(seed, maps, families=(fam,), **kw).draw(0)


def check_r1_min_traffic_families() -> None:
    """Families whose minimum traffic is above max_traffic are skipped; none left is an error; no cut-in below 2 cars."""
    from python.collect.scenario_gen import FAMILIES, ScenarioGenerator, validate

    for mt in (0, 1):
        try:
            ScenarioGenerator(0, MAPS, families=("cut_in",), max_traffic=mt)
        except ValueError as exc:
            assert "cut_in" in str(exc), exc
        else:
            raise AssertionError(f"cut_in alone with max_traffic={mt} must be an error, not a silent clamp")
        g = ScenarioGenerator(0, MAPS, max_traffic=mt)
        assert "cut_in" not in g.families and g.skipped_families == ("cut_in",), (g.families, g.skipped_families)
        assert set(g.families) == set(FAMILIES) - {"cut_in"}
        for i in range(1500):
            sc = g.draw(i)
            assert sc["family"] != "cut_in" and sc["traffic"] <= mt
            assert validate(sc, maps=MAPS, max_traffic=mt, geometry=True) == []
    g = ScenarioGenerator(0, MAPS, max_traffic=2)
    assert g.skipped_families == () and "cut_in" in g.families
    assert min(g.draw(i)["traffic"] for i in range(1500) if g.draw(i)["family"] == "cut_in") >= 2
    print("R1: cut_in is skipped (or the ctor raises when nothing is left) when max_traffic < 2; never a cut-in with < 2 cars")


def check_r1_run_clips_validates_before_planning(tmp: Path) -> None:
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import ScenarioGenerator

    class Bad(ScenarioGenerator):
        def draw(self, index, attempt=0):
            sc = super().draw(index, attempt)
            sc["weather"] = "snow"
            return sc

    calls = []
    try:
        run_clips(tmp, clips=2, seed=1, maps=MAPS, max_traffic=6, runner=lambda a: calls.append(a) or 0,
                  session_id="bad", log=lambda m: None, scenario_gen=Bad(1, MAPS))
    except ValueError as exc:
        assert "weather" in str(exc), exc
    else:
        raise AssertionError("an invalid scenario must stop run_clips before planning")
    assert not calls, "the collector ran for an invalid scenario"
    assert not [p for p in (tmp / "clips_bad").iterdir() if p.is_dir()], "a clip folder was made for an invalid scenario"
    print("R1: run_clips validates (with geometry) before planning; an invalid scenario never reaches the collector")


def check_r1_cli(tmp: Path) -> None:
    import collect_clips

    for argv in (["--scenario-families", "cut_in", "--max-traffic", "1"], ["--scenario-families", "cut_in", "--max-traffic", "0"]):
        try:
            collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", *argv])
        except SystemExit as exc:
            assert exc.code == 2
        else:
            raise AssertionError(f"cut_in with {argv} accepted")
    a = collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", "--max-traffic", "1"])
    assert a.scenario_generator.skipped_families == ("cut_in",)
    print("R1 cli: cut_in alone with --max-traffic < 2 exits 2; all families skips cut_in")


def check_r2_many_sessions_same_seed(tmp: Path) -> None:
    """65+ sessions on one seed share a registry: attempts are per clip, not burned per session."""
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import Registry, ScenarioGenerator, scenario_hash

    g = ScenarioGenerator(0, MAPS)
    reg = Registry()
    seen = []
    for k in range(1, 131):
        sc = g.next(0, reg)  # index 0 of session k, one clip per session, --seed 0
        seen.append(reg.add(sc))
    assert len(set(seen)) == 130
    assert scenario_hash(g.draw(0, 0)) == seen[0], "session 1 must still be the plain attempt-0 draw"
    argvs: list = []
    for k in range(70):
        run_clips(tmp, clips=1, seed=0, maps=MAPS, max_traffic=6, runner=_fake_runner_factory(argvs),
                  session_id=f"s{k:03d}", log=lambda m: None, scenario_gen=ScenarioGenerator(0, MAPS))
    assert len(argvs) == 70
    reg = Registry.load(tmp / "scenario_registry.json")
    assert reg.accepted == 70 and len(reg.hashes) == 70
    print("R2: 130 same-seed sessions through next() and 70 through run_clips (seed 0, one clip each): no ScenarioSpaceExhausted")


def check_r3_duration_inside_requested_range() -> None:
    from python.collect.scenario_gen import ScenarioGenerator

    for lo, hi in ((30.75, 30.85), (30.1, 30.2), (59.6, 59.9)):
        try:
            ScenarioGenerator(0, MAPS, min_s=lo, max_s=hi)
        except ValueError as exc:
            assert "grid" in str(exc), exc
        else:
            raise AssertionError(f"[{lo}, {hi}] holds no 0.5 s grid point: must raise a clear error")
    for lo, hi, want in ((30.4, 30.6, {30.5}), (59.8, 60.0, {60.0}), (30.0, 30.0, {30.0}), (44.5, 45.5, {44.5, 45.0, 45.5}),
                         (30.26, 31.4, {30.5, 31.0})):
        g = ScenarioGenerator(3, MAPS, min_s=lo, max_s=hi)
        got = {g.draw(i)["duration_s"] for i in range(400)}
        assert got <= want and (len(want) > 3 or got == want), (lo, hi, got, want)
        assert all(lo <= d <= hi for d in got)
    print("R3: clip length stays inside [min_s, max_s] (grid-aligned); a range with no 0.5 s grid point raises")


def check_r4_registry_add_is_atomic(tmp: Path) -> None:
    from python.collect.scenario_gen import Registry

    reg = Registry()
    good = _first("normal_traffic")
    reg.add(good)
    state = (set(reg.hashes), json.dumps(reg.coverage, sort_keys=True), reg.accepted, reg.rejected)
    bad_ego = _first("cut_in")
    del bad_ego["ego"]
    nan = _first("stalled_car")
    nan["tod_h"] = float("nan")
    wrong = _first("red_light_runner")
    wrong["map"] = None
    for bad in (bad_ego, nan, wrong, None, [], "x", {"family": "cut_in"}):
        try:
            reg.add(bad)
        except Exception:  # noqa: BLE001 - any failure is fine, a half-registered hash is not
            pass
        else:
            raise AssertionError(f"registry accepted {bad!r}")
        assert (set(reg.hashes), json.dumps(reg.coverage, sort_keys=True), reg.accepted, reg.rejected) == state, f"half-registered after {bad!r}"
    reg.save(tmp / "r.json")
    assert Registry.load(tmp / "r.json").hashes == reg.hashes
    print("R4: a failed Registry.add leaves hashes, coverage and counters untouched; the saved file still loads")


def check_r5_validate_never_raises() -> None:
    from python.collect.scenario_gen import validate

    base = _first("cut_in")
    inputs = [(("whole",), x) for x in (None, 1, "x", [], [base], {}, {"family": None}, {"family": []}, {"family": {}})]
    junks = (None, 1, "s", [], [None], [1], {}, 2.5, True, float("nan"), float("inf"))
    for key in ("ego", "actors", "weather", "map", "traffic", "tod_h", "spawn_kind", "schema"):
        for junk in junks:
            sc = copy.deepcopy(base)
            sc[key] = junk
            inputs.append(((key,), sc))
    for junk in junks:
        sc = copy.deepcopy(base)
        sc["actors"] = [junk]
        inputs.append((("actors", "[junk]"), sc))
        for k in base["actors"][0]:
            sc = copy.deepcopy(base)
            sc["actors"][0][k] = junk
            inputs.append((("actors", k), sc))
        for k in base["ego"]:
            sc = copy.deepcopy(base)
            sc["ego"][k] = junk
            inputs.append((("ego", k), sc))
    empties = set()
    for where, sc in inputs:
        out = validate(sc, maps=MAPS, max_traffic=6, geometry=True)  # must return, never raise
        assert isinstance(out, list), (where, out)
        if not out:
            val = sc if where == ("whole",) else _lookup_path(sc, where)
            empties.add((where, repr(val)))
    # the only junk values that are legal values for their field (a clock hour, a null spawn kind on a non-deck map, ...)
    legal = {(("tod_h",), "1"), (("tod_h",), "2.5"), (("spawn_kind",), "None"), (("schema",), "1"), (("actors", "side"), "1"),
             (("ego", "route_t_s"), "1"), (("ego", "speed_change_t_s"), "1"), (("ego", "route_t_s"), "2.5"),
             (("ego", "speed_change_t_s"), "2.5"), (("actors", "trigger_t_s"), "2.5"), (("actors", "maneuver_s"), "2.5")}
    assert empties == legal, f"malformed input that validated clean: {sorted(empties - legal)}; legal values rejected: {sorted(legal - empties)}"
    print(f"R5: validate returned a list for {len(inputs)} malformed inputs (never raised); only the {len(legal)} legal values came back clean")


def _lookup_path(sc, where):
    if where[0] == "actors":
        item = sc["actors"][0]
        return item if where[1] == "[junk]" else item[where[1]]
    return sc[where[0]] if len(where) == 1 else sc[where[0]][where[1]]


def check_validate_strict_types_and_grid() -> None:
    from python.collect.scenario_gen import validate

    for fam in ("cut_in", "red_light_runner", "stalled_car", "normal_traffic"):
        base = _first(fam)
        assert validate(base, maps=MAPS) == []
        for path, bad in ((("traffic",), 3.5), (("traffic",), 3.0), (("traffic",), True), (("spawn_seed",), 5.5), (("spawn_seed",), 5.0),
                          (("schema",), True), (("schema",), 1.0), (("actors", 0, "side"), True), (("actors", 0, "side"), 1.0),
                          (("tod_h",), base["tod_h"] + 0.013), (("duration_s",), base["duration_s"] + 0.013),
                          (("ego", "speed0_mps"), base["ego"]["speed0_mps"] + 0.01), (("actors", 0, "s0_m"), base["actors"][0]["s0_m"] + 0.013)):
            sc = copy.deepcopy(base)
            _set(sc, path, bad)
            assert validate(sc, maps=MAPS), (fam, path, bad)
    print("validate: integers only for traffic/spawn_seed/schema/side (no bool, no float), off-grid floats rejected")


def check_hash_normalises_numbers() -> None:
    from python.collect.scenario_gen import Registry, scenario_hash

    sc = _first("normal_traffic")
    a, b = copy.deepcopy(sc), copy.deepcopy(sc)
    a["traffic"], b["traffic"] = 3, 3.0
    assert scenario_hash(a) == scenario_hash(b)
    c = copy.deepcopy(sc)
    c["tod_h"] = 12.0
    d = copy.deepcopy(sc)
    d["tod_h"] = 12
    assert scenario_hash(c) == scenario_hash(d)
    e, f = copy.deepcopy(sc), copy.deepcopy(sc)
    e["ego"]["route_t_s"], f["ego"]["route_t_s"] = 0.0, -0.0
    assert scenario_hash(e) == scenario_hash(f)
    # distinct values and true/1 stay distinct
    g = copy.deepcopy(sc)
    g["traffic"] = 3.5
    assert scenario_hash(g) != scenario_hash(a)
    h = copy.deepcopy(sc)
    h["actors"][0]["side"] = True
    i = copy.deepcopy(sc)
    i["actors"][0]["side"] = 1
    assert scenario_hash(h) != scenario_hash(i)
    reg = Registry()
    reg.add(a)
    try:
        reg.add(b)
    except Exception as exc:  # noqa: BLE001
        assert type(exc).__name__ == "DuplicateScenario"
    else:
        raise AssertionError("3 and 3.0 are one scenario: second add must be a duplicate")
    print("hash: 3 == 3.0, 12 == 12.0, -0.0 == 0.0; 3.5 and true stay distinct; registry sees one scenario")


def check_runner_has_no_speed1() -> None:
    from python.collect.scenario_gen import BOUNDS, actor_track, scenario_hash

    sc = _first("red_light_runner")
    a = sc["actors"][0]
    assert "speed1_mps" not in a, "the runner crosses at constant speed0: speed1_mps was dropped from params and hash"
    assert not [k for k in BOUNDS if k.startswith("red_light_runner:") and k.endswith("speed1_mps")]
    speeds = {actor_track(a, t)[2] for t in (0.0, a["trigger_t_s"], a["trigger_t_s"] + a["maneuver_s"] / 2, 99.0)}
    assert speeds == {a["speed0_mps"]}, speeds
    other = copy.deepcopy(sc)
    other["actors"][0]["speed1_mps"] = 9.5  # an unknown extra field still changes the hash (no whitelist)
    assert scenario_hash(other) != scenario_hash(sc)
    print("runner speed1_mps removed: constant speed0 across the crossing; params, BOUNDS and hash carry no speed1")


def check_coverage_reaches_one() -> None:
    from python.collect.scenario_gen import FAMILIES, Registry, ScenarioGenerator, bucket_universe

    one = ("west_coast_usa",)
    for fam in FAMILIES:
        g = ScenarioGenerator(2, one, families=(fam,), max_traffic=6)
        reg = Registry()
        i = 0
        while i < 40000:
            reg.add(g.next(i, reg))
            i += 1
            if i % 500 == 0 and reg.report(one, 6)[fam]["fraction"] >= 1.0:
                break
        rep = reg.report(one, 6)[fam]
        assert rep["fraction"] == 1.0 and rep["covered"] == rep["total"] == bucket_universe(one, fam, 6), (fam, rep, i)
    assert bucket_universe(one, "cut_in", 6) == 81 and bucket_universe(one, "normal_traffic", 6) == 108
    assert bucket_universe(one, "cut_in", 2) == 27 and bucket_universe(one, "normal_traffic", 0) == 27
    assert bucket_universe(("a", "a", "b"), "stalled_car", 6) == 2 * 108, "duplicate maps must not double the universe"
    print("coverage: every family's sweep reaches fraction 1.0 (cut-in total counts reachable buckets only: 81 of 108/map)")


def check_maps_arg_normalised() -> None:
    from python.collect.scenario_gen import ScenarioGenerator

    assert ScenarioGenerator(0, "italy").maps == ("italy",)
    assert ScenarioGenerator(0, ["italy", "italy", "small_island"]).maps == ("italy", "small_island")
    for kw in (dict(seed=float("inf")), dict(seed=0, max_traffic=float("inf")), dict(seed=0.5), dict(seed=True), dict(seed="x")):
        kw = dict(kw)
        seed = kw.pop("seed")
        try:
            ScenarioGenerator(seed, MAPS, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted {seed!r} {kw}")
    g = ScenarioGenerator(0, MAPS)
    for bad in (1.9, "1", None, True, float("nan")):
        try:
            g.draw(bad)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"draw({bad!r}) accepted")
    print("ctor/draw: single map string, duplicate maps, non-int seed/index rejected with ValueError/TypeError")


def check_registry_load_strict(tmp: Path) -> None:
    from python.collect.scenario_gen import Registry, RegistryError, ScenarioGenerator

    g = ScenarioGenerator(5, MAPS)
    reg = Registry()
    reg.add(g.draw(0))
    doc = reg.to_dict()
    fam = next(iter(doc["coverage"]))
    bk = next(iter(doc["coverage"][fam]))
    cases = {
        "negative count": dict(doc, coverage={fam: {bk: 5, "x|y|z|w|v": -4}}),
        "non-hex hash": dict(doc, hashes=["not a hash"]),
        "upper-case hash": dict(doc, hashes=[doc["hashes"][0].upper()]),
        "bad bucket key": dict(doc, coverage={fam: {"nope": 1}}),
        "unknown family": dict(doc, coverage={"ghost": doc["coverage"][fam]}),
        "bool count": dict(doc, coverage={fam: {bk: True}}),
        "coverage sum != accepted": dict(doc, coverage={fam: {bk: 2}}),
        "negative rejected": dict(doc, rejected_duplicates=-1),
    }
    p = tmp / "strict.json"
    for name, bad in cases.items():
        p.write_text(json.dumps(bad), encoding="utf-8")
        try:
            Registry.load(p)
        except RegistryError:
            pass
        else:
            raise AssertionError(f"registry with {name} loaded")
    print(f"registry load: {len(cases)} kinds of well-formed-but-wrong content raise RegistryError")


def check_actor_track_nan_and_shape() -> None:
    from python.collect.scenario_gen import actor_track

    cut = _first("cut_in")["actors"][0]
    for bad in (float("nan"), "x", None):
        try:
            actor_track(cut, bad)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError(f"actor_track accepted t={bad!r}")
    t0, dur = cut["trigger_t_s"], cut["maneuver_s"]
    side, d0, d1 = cut["side"], cut["d0_m"], cut["d1_m"]
    # smoothstep at u = 0.25 and 0.75 (linear would give 0.25 / 0.75 of the way)
    for u, sm in ((0.25, 0.15625), (0.5, 0.5), (0.75, 0.84375)):
        _s, d, _v = actor_track(cut, t0 + u * dur)
        assert abs(d - (side * d0 + (side * d1 - side * d0) * sm)) < 1e-9, (u, d)
    # speeds: speed0 before the trigger, speed1 after, a straight ramp between; s is the integral of v
    assert actor_track(cut, t0 - 1.0)[2] == cut["speed0_mps"] and actor_track(cut, t0 + dur + 1.0)[2] == cut["speed1_mps"]
    for fam in ("cut_in", "normal_traffic"):
        a = _first(fam, seed=17)["actors"][0]
        end = a["trigger_t_s"] + a["maneuver_s"] + 3.0
        n = 4000
        dt = end / n
        s_num = a["s0_m"]
        for k in range(n):
            tm = (k + 0.5) * dt
            s_num += actor_track(a, tm)[2] * dt
        assert abs(actor_track(a, end)[0] - s_num) < 0.02, (fam, actor_track(a, end)[0], s_num)
        lo, hi = sorted((a["speed0_mps"], a["speed1_mps"]))
        assert all(lo - 1e-9 <= actor_track(a, k * end / 50)[2] <= hi + 1e-9 for k in range(51))
    print("actor_track: NaN time rejected; smoothstep lateral profile; speed0 -> ramp -> speed1; distance = integral of speed")


def check_deck_spawn_kinds_and_ego_delta() -> None:
    from python.collect.scenario_gen import DECK_MAP, EGO_SPEED_DELTA, ScenarioGenerator

    assert DECK_MAP == "west_coast_usa"
    g = ScenarioGenerator(8, MAPS)
    seen = {}
    for i in range(3000):
        sc = g.draw(i)
        fam, deck = sc["family"], sc["map"] == DECK_MAP
        seen.setdefault((fam, deck), set()).add(sc["spawn_kind"])
        assert abs(sc["ego"]["speed1_mps"] - sc["ego"]["speed0_mps"]) <= EGO_SPEED_DELTA + 1e-9
    assert seen[("cut_in", True)] == {"highway"} and seen[("cut_in", False)] == {None}
    assert seen[("red_light_runner", True)] == seen[("red_light_runner", False)] == {"city"}
    assert seen[("stalled_car", True)] == {"city", "highway"} and seen[("stalled_car", False)] == {"city"}
    assert seen[("normal_traffic", True)] == seen[("normal_traffic", False)] == {None}
    print(f"spawn kinds follow the deck rule per family; ego speed1 within +-{EGO_SPEED_DELTA} m/s of speed0")


def check_validate_nan_bool_and_actor_rules() -> None:

    from python.collect.scenario_gen import BOUNDS, validate

    for fam in ("cut_in", "red_light_runner", "stalled_car", "normal_traffic"):
        base = _first(fam)
        for key in BOUNDS:
            scope, _, path = key.rpartition(":")
            if scope and scope != fam:
                continue
            parts = [int(x) if x.isdigit() else x for x in path.split(".")]
            for junk in (float("nan"), float("inf"), -float("inf"), True, False, "7", None):
                sc = copy.deepcopy(base)
                _set(sc, parts, junk)
                assert [p for p in validate(sc, maps=MAPS) if p.startswith(key + " ")], (fam, key, junk)
        for acts in ([], [base["actors"][0], base["actors"][0]]):
            sc = copy.deepcopy(base)
            sc["actors"] = acts
            assert validate(sc, maps=MAPS), (fam, len(acts))
        for side in (0, 2, -2, True):
            sc = copy.deepcopy(base)
            sc["actors"][0]["side"] = side
            assert validate(sc, maps=MAPS), (fam, side)
    for fam in ("red_light_runner", "stalled_car"):
        sc = _first(fam)
        a = sc["actors"][0]
        a["d1_m"] = round(a["d0_m"] - 0.1, 6) if a["d0_m"] >= 0.1 + min(BOUNDS[f"{fam}:actors.0.d0_m"]) else round(a["d0_m"] + 0.1, 6)
        assert any("d1_m" in p for p in validate(sc, maps=MAPS)), fam
    print("validate: NaN/inf/bool/str/None in every bounded field, bad actor count/side, d1 != d0 (runner/stalled) all produce problems")


def check_hash_shape_and_nonascii() -> None:
    import re

    from python.collect.scenario_gen import ScenarioGenerator, scenario_hash

    g = ScenarioGenerator(3, ("Zürich", "東京", "naïve map"))
    hs = [scenario_hash(g.draw(i)) for i in range(300)]
    assert all(re.fullmatch(r"[0-9a-f]{16}", h) for h in hs) and len(set(hs)) == 300
    print("hash: 16 lowercase hex, non-ASCII map names hash fine")


def check_next_has_no_session_attempt_cap() -> None:
    """The attempt walk skips any number of registered attempts (the old cap was 64 per index across sessions)."""
    from python.collect.scenario_gen import Registry, ScenarioGenerator, scenario_hash

    g = ScenarioGenerator(4, MAPS)
    for k in (0, 1, 63, 64, 65, 200):
        reg = Registry()
        for a in range(k):
            reg.hashes.add(scenario_hash(g.draw(7, a)))
        got = g.next(7, reg)
        assert got == g.draw(7, k), k
        assert reg.rejected == k
    print("next: with k attempts already registered it returns attempt k (checked k = 0, 1, 63, 64, 65, 200)")


def check_run_clips_edges(tmp: Path) -> None:
    """Breaker Y04/Y05/Y03: coverage-file counters, long clips refused, scenario.json never overwritten, plan fields."""
    from python.collect.clip_mode import run_clips, scenario_clip_plan, write_scenario
    from python.collect.scenario_gen import ScenarioGenerator

    gen = ScenarioGenerator(9, MAPS)
    for sid in ("a", "b"):
        run_clips(tmp, clips=4, seed=9, maps=MAPS, max_traffic=6, runner=_fake_runner_factory([]), session_id=sid,
                  log=lambda m: None, scenario_gen=ScenarioGenerator(9, MAPS))
    cov = json.loads((tmp / "clips_b" / "scenario_coverage.json").read_text(encoding="utf-8"))
    assert cov["accepted"] == 8 and cov["rejected_duplicates"] == 4, cov
    for kw in (dict(long_clips=1), dict(long_clips=2)):
        try:
            run_clips(tmp, clips=3, seed=1, maps=MAPS, max_traffic=6, runner=lambda a: 0, session_id="L", log=lambda m: None,
                      scenario_gen=gen, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"scenario_gen with {kw} accepted")
    folder = tmp / "w"
    folder.mkdir()
    sc = gen.draw(0)
    write_scenario(folder, sc, seed=9, index=0)
    try:
        write_scenario(folder, sc, seed=9, index=0)
    except FileExistsError:
        pass
    else:
        raise AssertionError("scenario.json was overwritten")
    plan = scenario_clip_plan(sc, 0, 9)
    assert plan.time_of_day_h == sc["tod_h"] and plan.weather == sc["weather"] and plan.duration_s == sc["duration_s"]
    assert plan.tags == ["scenario_gen", sc["family"]] and plan.seed == 9
    print("run_clips: coverage file counters right, long clips refused, scenario.json x-mode, plan fields from the scenario")


# ---------------------------------------------------------------- geometry rulings (GVD, spec AC 8-10)
def _ego_x(ego, t, ramp):
    """Independent ego model: v0 until route_t... no: speed_change_t_s, then a linear ramp to v1 over `ramp`, then v1."""
    v0, v1, tc = ego["speed0_mps"], ego["speed1_mps"], ego["speed_change_t_s"]
    if t <= tc:
        return v0 * t
    u = min(t - tc, ramp)
    x = v0 * tc + v0 * u + (v1 - v0) * u * u / (2.0 * ramp)
    return x + v1 * max(0.0, t - tc - ramp)


def _ego_arrival(ego, s, ramp):
    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if _ego_x(ego, mid, ramp) < s:
            lo = mid
        else:
            hi = mid
    return hi


def _draws(fam, n, seed=5, **kw):
    from python.collect.scenario_gen import ScenarioGenerator

    g = ScenarioGenerator(seed, MAPS, families=(fam,), **kw)
    return [g.draw(i) for i in range(n)]


def check_ruling_constants() -> None:
    from python.collect import scenario_gen as sg

    assert sg.CUT_IN_END_GAP_M == (8.0, 40.0)
    assert sg.RUNNER_ARRIVAL_TOL_S == 1.0
    assert sg.LEAD_MIN_GAP_M > 0.0
    assert sg.EGO_RAMP_S > 0.0
    print("ruling constants are named and set: cut-in end gap 8-40 m, runner +-1.0 s, lead gap > 0, ego ramp")


def check_ruling_cut_in_ends_8_to_40_ahead_never_behind() -> None:
    from python.collect.scenario_gen import CUT_IN_END_GAP_M, actor_track

    lo_gap, hi_gap = CUT_IN_END_GAP_M
    worst = [1e9, -1e9]
    for sc in _draws("cut_in", 3000):
        a, e = sc["actors"][0], sc["ego"]
        vmin, vmax = min(e["speed0_mps"], e["speed1_mps"]), max(e["speed0_mps"], e["speed1_mps"])
        t_end = a["trigger_t_s"] + a["maneuver_s"]
        assert a["s0_m"] >= 0.0, "starts alongside or ahead"
        # ego fastest = worst case for "never behind"; slowest = worst case for "not too far ahead"
        n = int(t_end / 0.05) + 1
        for k in range(n + 1):
            t = min(t_end, k * 0.05)
            assert actor_track(a, t)[0] - vmax * t >= -1e-6, ("behind the ego", t, sc)
        gap_fast = actor_track(a, t_end)[0] - vmax * t_end
        gap_slow = actor_track(a, t_end)[0] - vmin * t_end
        assert gap_fast >= lo_gap - 1e-6 and gap_slow <= hi_gap + 1e-6, (gap_fast, gap_slow, sc)
        worst[0], worst[1] = min(worst[0], gap_fast), max(worst[1], gap_slow)
    print(f"ruling cut-in: 3000 draws never behind; lane change ends {worst[0]:.1f}..{worst[1]:.1f} m ahead (limits {lo_gap}-{hi_gap})")


def check_ruling_lead_never_overrun() -> None:
    from python.collect.scenario_gen import LEAD_MIN_GAP_M, actor_track

    worst = 1e9
    for sc in _draws("normal_traffic", 3000):
        a, e = sc["actors"][0], sc["ego"]
        vmax = max(e["speed0_mps"], e["speed1_mps"])
        n = int(sc["duration_s"] / 0.05)
        for k in range(n + 1):
            t = k * 0.05
            g = actor_track(a, t)[0] - vmax * t
            assert g > 0.0 and g >= LEAD_MIN_GAP_M - 1e-6, ("overrun", t, g, sc)
            worst = min(worst, g)
    print(f"ruling lead: 3000 draws, gap stays > 0 (min {worst:.2f} m, floor {LEAD_MIN_GAP_M} m) over the whole clip with the ego at its fastest")


def check_ruling_runner_arrival_within_tolerance() -> None:
    from python.collect.scenario_gen import EGO_RAMP_S, RUNNER_ARRIVAL_TOL_S, actor_track

    worst = 0.0
    for sc in _draws("red_light_runner", 3000):
        a = sc["actors"][0]
        # runner is at the conflict point when its lateral offset crosses 0 (found by bisection on actor_track, not by formula)
        lo, hi = a["trigger_t_s"], a["trigger_t_s"] + a["maneuver_s"]
        d_lo = actor_track(a, lo)[1]
        for _ in range(80):
            mid = (lo + hi) / 2
            if (actor_track(a, mid)[1] > 0) == (d_lo > 0):
                lo = mid
            else:
                hi = mid
        t_run = (lo + hi) / 2
        t_ego = _ego_arrival(sc["ego"], a["s0_m"], EGO_RAMP_S)
        worst = max(worst, abs(t_run - t_ego))
        assert abs(t_run - t_ego) <= RUNNER_ARRIVAL_TOL_S + 1e-6, (t_run, t_ego, sc)
    print(f"ruling runner: 3000 draws, max |runner - ego arrival| = {worst:.3f} s (limit {RUNNER_ARRIVAL_TOL_S} s)")


def check_geometry_validator_agrees_and_rejects() -> None:
    from python.collect.scenario_gen import validate

    for fam in ("cut_in", "red_light_runner", "stalled_car", "normal_traffic"):
        for sc in _draws(fam, 500, seed=21):
            assert validate(sc, maps=MAPS, max_traffic=6, geometry=True) == [], (fam, validate(sc, maps=MAPS, geometry=True))
    ci = _draws("cut_in", 1, seed=2)[0]
    ci["actors"][0]["s0_m"] = 10.0
    ci["actors"][0]["trigger_t_s"] = 12.0
    ci["actors"][0]["maneuver_s"] = 4.0
    ci["actors"][0]["speed0_mps"] = max(3.0, ci["ego"]["speed0_mps"] - 6.0)
    ci["actors"][0]["speed1_mps"] = max(2.0, ci["actors"][0]["speed0_mps"] - 4.0)
    assert any(p.startswith("cut_in:gap") for p in validate(ci, maps=MAPS, geometry=True)), "slow cut-in that ends far behind must fail"
    assert not any(p.startswith("cut_in:gap") for p in validate(ci, maps=MAPS, geometry=False)), "geometry is opt-in"
    lead = _draws("normal_traffic", 1, seed=2)[0]
    lead["ego"].update(speed0_mps=30.0, speed1_mps=30.0)
    lead["actors"][0].update(s0_m=20.0, speed0_mps=3.0, speed1_mps=3.0)
    assert any(p.startswith("normal_traffic:gap") for p in validate(lead, maps=MAPS, geometry=True))
    run = _draws("red_light_runner", 1, seed=2)[0]
    run["actors"][0]["trigger_t_s"] = 0.0
    run["actors"][0]["maneuver_s"] = 1.5
    run["ego"].update(speed0_mps=5.0, speed1_mps=5.0)
    run["actors"][0]["s0_m"] = 60.0
    assert any(p.startswith("red_light_runner:arrival") for p in validate(run, maps=MAPS, geometry=True))
    print("validate(geometry=True): accepts every draw, rejects a far-behind cut-in, an overrun lead and a late/early runner; off by default")


def check_mutant_gap_closers(tmp: Path) -> None:
    """Behaviours the first mutant run left unpinned: atomic save, exact exhaustion budget, message shapes, ego delta,
    atomic add at every step, nested numeric hash, report() arguments."""
    import python.collect.scenario_gen as sg

    # 1. save() is write-to-temp-then-replace: a failing replace leaves the old file whole (Breaker X25)
    reg = sg.Registry()
    reg.add(_first("normal_traffic"))
    path = tmp / "atomic.json"
    reg.save(path)
    before = path.read_text(encoding="utf-8")
    reg.add(_first("stalled_car"))
    real_replace = os.replace
    def boom(*_a, **_k):
        raise OSError("disk full")
    os.replace = boom
    try:
        try:
            reg.save(path)
        except OSError:
            pass
        else:
            raise AssertionError("save() did not go through os.replace (not atomic)")
    finally:
        os.replace = real_replace
    assert path.read_text(encoding="utf-8") == before, "a failed save damaged the registry file"
    assert sg.Registry.load(path).accepted == 1

    # 2. exhaustion: exactly len(hashes) + MAX_ATTEMPTS attempts are tried and all counted as rejected (Breaker X30)
    g = sg.ScenarioGenerator(3, MAPS)
    pool = [g.draw(0, a) for a in range(3)]
    calls: list[int] = []
    def cyc(index, attempt=0):
        calls.append(attempt)
        return pool[attempt % 3]
    g.draw = cyc  # a degenerate space: only 3 distinct scenarios
    full = sg.Registry()
    for sc in pool:
        full.add(sc)
    try:
        g.next(0, full)
    except sg.ScenarioSpaceExhausted:
        pass
    else:
        raise AssertionError("a degenerate space must exhaust")
    want = 3 + sg.MAX_ATTEMPTS
    assert calls == list(range(want)) and full.rejected == want, (len(calls), full.rejected, want)

    # 3. message shapes (Breaker X34 and the dict guard)
    sc = _first("cut_in")
    sc["actors"] = []
    probs = sg.validate(sc, maps=MAPS)
    assert probs and not any(pr.startswith("malformed") for pr in probs), probs  # an empty actors list is a clean problem, not a caught IndexError
    assert any("not a dict" in pr for pr in sg.validate(None)), sg.validate(None)
    ci = _first("cut_in")
    ci["actors"][0]["s0_m"] = -1.0
    assert any("starts behind" in pr for pr in sg.geometry_problems(ci)), sg.geometry_problems(ci)

    # 4. the ego's speed change is at most 4 m/s (plus the 0.5 grid), whatever the constant says (Breaker X40)
    assert sg.EGO_SPEED_DELTA == 4.0
    g2 = sg.ScenarioGenerator(5, MAPS)
    worst = max(abs(d["ego"]["speed1_mps"] - d["ego"]["speed0_mps"]) for d in (g2.draw(i) for i in range(3000)))
    assert worst <= 4.0 + 1e-9, worst
    assert worst >= 3.0, f"the ego speed change never gets near its 4 m/s limit ({worst})"

    # 5. Registry.add is atomic even if a late step fails (bucket_of raising after the hash was computed)
    reg2 = sg.Registry()
    reg2.add(_first("normal_traffic"))
    state = (set(reg2.hashes), json.dumps(reg2.coverage, sort_keys=True), reg2.accepted)
    real_bucket = sg.bucket_of
    def bad_bucket(_sc):
        raise RuntimeError("boom")
    sg.bucket_of = bad_bucket
    try:
        try:
            reg2.add(_first("stalled_car"))
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected the bucket failure to surface")
    finally:
        sg.bucket_of = real_bucket
    assert (set(reg2.hashes), json.dumps(reg2.coverage, sort_keys=True), reg2.accepted) == state, "half-registered after a late failure"

    # 6. 3 == 3.0 inside the actors list too (a list is normalised element by element)
    one = _first("normal_traffic")
    two = copy.deepcopy(one)
    one["actors"][0]["s0_m"] = 30.0
    two["actors"][0]["s0_m"] = 30
    assert sg.scenario_hash(one) == sg.scenario_hash(two)
    two["actors"][0]["s0_m"] = 31
    assert sg.scenario_hash(one) != sg.scenario_hash(two)

    # 7. report(maps, max_traffic) counts only buckets of those maps and of densities reachable at that max_traffic
    reg3 = sg.Registry()
    gg = sg.ScenarioGenerator(9, MAPS, families=("stalled_car",))
    for i in range(400):
        reg3.add(gg.next(i, reg3))
    full_rep = reg3.report(MAPS, 6)["stalled_car"]
    one_map = reg3.report(MAPS[:1], 6)["stalled_car"]
    assert one_map["total"] * len(MAPS) == full_rep["total"] and one_map["covered"] < full_rep["covered"], (one_map, full_rep)
    assert one_map["covered"] == sum(1 for k in reg3.coverage["stalled_car"] if k.rsplit("|", 4)[0] == MAPS[0])
    low = reg3.report(MAPS, 2)["stalled_car"]  # only none/low densities are reachable at max_traffic 2
    assert low["covered"] == sum(1 for k in reg3.coverage["stalled_car"] if k.rsplit("|", 4)[3] in ("none", "low")), low
    assert low["covered"] < full_rep["covered"]
    # 8. the lead's smallest gap can sit INSIDE a speed ramp (actor speeds up through the ego's speed): the vertex is checked
    lead = _first("normal_traffic")
    lead["ego"].update(speed0_mps=20.0, speed1_mps=20.0, speed_change_t_s=5.0)
    lead["duration_s"] = 30.0
    lead["actors"][0].update(s0_m=5.0, speed0_mps=10.0, speed1_mps=30.0, trigger_t_s=0.0, maneuver_s=10.0)
    gp = sg.geometry_problems(lead)
    assert any("lead gap falls to -20.00" in pr for pr in gp), gp  # min 5 - 10 t + t^2 = -20 at t = 5, between every breakpoint

    # 9. run_clips applies the GEOMETRY rulings (the registry only checks structure): a structurally valid but overrun lead never runs
    from python.collect.clip_mode import run_clips

    class Overrun(sg.ScenarioGenerator):
        def draw(self, index, attempt=0):
            sc = super().draw(index, attempt)
            sc.update(family="normal_traffic", spawn_kind=None, traffic=2)
            sc["ego"] = {"route": "lane_follow", "route_t_s": 0.0, "speed0_mps": 25.0, "speed1_mps": 25.0, "speed_change_t_s": 10.0}
            sc["actors"] = [{"role": "lead", "maneuver": "follow", "side": 1, "s0_m": 20.0, "d0_m": 0.0, "d1_m": 0.0,
                             "speed0_mps": 5.0, "speed1_mps": 5.0, "trigger_t_s": 0.0, "maneuver_s": 5.0}]
            return sc

    probe = Overrun(1, MAPS).draw(0)
    assert sg.validate(probe, maps=MAPS) == [], sg.validate(probe, maps=MAPS)  # structurally fine
    assert sg.geometry_problems(probe), "the stub must break the lead ruling"
    calls: list = []
    try:
        run_clips(tmp, clips=1, seed=1, maps=MAPS, max_traffic=6, runner=lambda a: calls.append(a) or 0,
                  session_id="geo", log=lambda m: None, scenario_gen=Overrun(1, MAPS))
    except ValueError as exc:
        assert "normal_traffic:gap" in str(exc), exc
    else:
        raise AssertionError("run_clips ran a scenario that breaks the geometry rulings")
    assert not calls and not (tmp / "scenario_registry.json").exists() or sg.Registry.load(tmp / "scenario_registry.json").accepted == 0
    # 10. cut-in: the mid-lane-change check judges the ego at its FASTEST speed. A generated cut-in never speeds up (speed1 <= speed0, so the
    #     gap is concave and its minimum is at an end); this hand-built one accelerates through the ego, dips behind it in the middle and
    #     ends 8+ m ahead, so only the mid-maneuver check can see it (and only with the fast ego: with the slow one the car stays ahead).
    ci = _first("cut_in")
    ci["ego"].update(speed0_mps=20.0, speed1_mps=16.0, speed_change_t_s=0.0)
    ci["actors"][0].update(s0_m=5.0, speed0_mps=10.0, speed1_mps=32.0, trigger_t_s=0.0, maneuver_s=6.0)
    gp = sg.geometry_problems(ci)
    assert len(gp) == 1 and "falls behind the ego during the lane change (ego at 20.0 m/s)" in gp[0], gp
    print("mutant gaps: atomic save, exact exhaustion budget, message shapes, ego delta <= 4, late-failure atomic add, nested 3 == 3.0, report(maps, max_traffic)")


# ---------------------------------------------------------------- Skeptic gate 27c72c5: six non-equivalent survivors (test gaps only)
def check_s21_ego_ramp_is_2s() -> None:
    """S21: EGO_RAMP_S 2.0 -> 1.0 survived because the constant was only asserted > 0 and the runner oracle read it."""
    from python.collect import scenario_gen as sg

    assert sg.EGO_RAMP_S == 2.0, f"spec: the ego speed change is a 2 s ramp, got EGO_RAMP_S={sg.EGO_RAMP_S}"
    # hand oracle with the literal 2.0 s ramp: v0=10 until tc=2 s, then a linear ramp to v1=20 over [2, 4] s, then v1
    ego = {"speed0_mps": 10.0, "speed1_mps": 20.0, "speed_change_t_s": 2.0}
    # t=3: 10*2 + 10*1 + 10*1^2/(2*2) = 32.5 (1 s ramp: 35); t=4: 20 + 20 + 10*4/(2*2) = 50 (1 s ramp: 55)
    got = (sg.ego_position(ego, 3.0), sg.ego_position(ego, 4.0))
    assert got == (32.5, 50.0), f"ego_position at 1 s / 2 s into the ramp: {got} != (32.5, 50.0) for a 2 s ramp"
    assert (_ego_x(ego, 3.0, 2.0), _ego_x(ego, 4.0, 2.0)) == (32.5, 50.0)
    print("S21: EGO_RAMP_S == 2.0 and ego_position matches the literal 2 s ramp oracle (32.5 m at +1 s, 50.0 m at +2 s)")


def check_r11_coverage_file_report_uses_max_traffic(tmp: Path) -> None:
    """R11: scenario_coverage.json "report" must be registry.report(maps, scenario_gen.max_traffic), not the default 8."""
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import Registry, ScenarioGenerator

    gen = ScenarioGenerator(5, MAPS, max_traffic=2)
    s = run_clips(tmp, clips=2, seed=5, maps=MAPS, max_traffic=2, runner=_fake_runner_factory([]), session_id="r11",
                  log=lambda m: None, scenario_gen=gen)
    cov = json.loads((s / "scenario_coverage.json").read_text(encoding="utf-8"))
    reg = Registry.load(tmp / "scenario_registry.json")
    want, default = reg.report(MAPS, 2), reg.report(MAPS)
    assert want != default, "max_traffic=2 and the default 8 give the same report; the test could not see the drop"
    assert cov["report"] == want, f"coverage-file report totals {[cov['report'][f]['total'] for f in sorted(cov['report'])]} " \
        f"!= report(maps, max_traffic=2) totals {[want[f]['total'] for f in sorted(want)]}"
    print("R11: scenario_coverage.json report at max_traffic=2 equals registry.report(maps, 2) and differs from the default-8 report")


def check_r13_session_records_skipped_families(tmp: Path) -> None:
    """R13 (spec AC8): session.json scenario_gen.skipped_families lists the families the generator skipped."""
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import ScenarioGenerator

    gen = ScenarioGenerator(5, MAPS, max_traffic=1)
    assert gen.skipped_families == ("cut_in",), gen.skipped_families
    s = run_clips(tmp, clips=2, seed=5, maps=MAPS, max_traffic=1, runner=_fake_runner_factory([]), session_id="r13",
                  log=lambda m: None, scenario_gen=gen)
    manifest = json.loads((s / "session.json").read_text(encoding="utf-8"))
    assert manifest["scenario_gen"]["skipped_families"] == ["cut_in"], \
        f"session.json scenario_gen.skipped_families = {manifest['scenario_gen']['skipped_families']} != ['cut_in']"
    print("R13: session.json scenario_gen.skipped_families == ['cut_in'] at max_traffic=1")


def check_r18_pathless_registry_gets_root_default(tmp: Path) -> None:
    """R18: a Registry() passed without a path is saved to <root>/scenario_registry.json."""
    from python.collect.clip_mode import run_clips
    from python.collect.scenario_gen import Registry, ScenarioGenerator

    reg = Registry()
    assert reg.path is None
    run_clips(tmp, clips=2, seed=5, maps=MAPS, max_traffic=6, runner=_fake_runner_factory([]), session_id="r18",
              log=lambda m: None, scenario_gen=ScenarioGenerator(5, MAPS), scenario_registry=reg)
    assert reg.path is not None and Path(reg.path) == tmp / "scenario_registry.json", \
        f"pathless registry path is {reg.path}, expected {tmp / 'scenario_registry.json'}"
    assert Registry.load(tmp / "scenario_registry.json").accepted == 2
    print("R18: Registry() without a path -> <root>/scenario_registry.json, saved with 2 accepted")


def check_r21_cli_accepts_max_traffic_8(tmp: Path) -> None:
    """R21: --max-traffic 8 (== TRAFFIC_MAX) is allowed with --scenario-gen; 9 is refused."""
    import collect_clips
    from python.collect.scenario_gen import TRAFFIC_MAX

    assert TRAFFIC_MAX == 8
    a = collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", "--max-traffic", "8"])
    assert a.max_traffic == 8 and a.scenario_generator.max_traffic == 8
    try:
        collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", "--max-traffic", "9"])
    except SystemExit as exc:
        assert exc.code == 2
    else:
        raise AssertionError("--scenario-gen --max-traffic 9 accepted")
    print("R21: CLI --scenario-gen --max-traffic 8 accepted; 9 exits 2")


def check_r22_cli_stderr_skip_notice(tmp: Path) -> None:
    """R22 (spec AC8): the CLI prints a stderr notice naming the skipped families."""
    import collect_clips

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        a = collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", "--max-traffic", "1"])
    assert a.scenario_generator.skipped_families == ("cut_in",)
    want = "--scenario-gen: skipping cut_in (needs more traffic cars than --max-traffic 1)"
    assert want in err.getvalue(), f"stderr notice missing: {err.getvalue()!r}"
    err2 = io.StringIO()
    with contextlib.redirect_stderr(err2):
        collect_clips.parse_args(["--out", str(tmp), "--scenario-gen", "--max-traffic", "8"])
    assert "skipping" not in err2.getvalue(), err2.getvalue()
    print("R22: CLI stderr notice names the skipped family at --max-traffic 1; no notice at 8")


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
        check_run_clips_seed_comes_from_generator(Path(root))
    with collect_root() as root:
        check_cli_flags(Path(root))
    # ---- follow-up: Breaker props findings R1-R5, GVD geometry rulings, ported mutant gaps
    check_r1_min_traffic_families()
    with collect_root() as root:
        check_r1_run_clips_validates_before_planning(Path(root))
    with collect_root() as root:
        check_r1_cli(Path(root))
    with collect_root() as root:
        check_r2_many_sessions_same_seed(Path(root))
    check_r3_duration_inside_requested_range()
    with collect_root() as root:
        check_r4_registry_add_is_atomic(Path(root))
    check_r5_validate_never_raises()
    check_validate_strict_types_and_grid()
    check_hash_normalises_numbers()
    check_runner_has_no_speed1()
    check_coverage_reaches_one()
    check_maps_arg_normalised()
    with collect_root() as root:
        check_registry_load_strict(Path(root))
    check_actor_track_nan_and_shape()
    check_deck_spawn_kinds_and_ego_delta()
    check_validate_nan_bool_and_actor_rules()
    check_hash_shape_and_nonascii()
    check_next_has_no_session_attempt_cap()
    with collect_root() as root:
        check_run_clips_edges(Path(root))
    check_ruling_constants()
    check_ruling_cut_in_ends_8_to_40_ahead_never_behind()
    check_ruling_lead_never_overrun()
    check_ruling_runner_arrival_within_tolerance()
    check_geometry_validator_agrees_and_rejects()
    with collect_root() as root:
        check_mutant_gap_closers(Path(root))
    # ---- Skeptic gate 27c72c5: close survivors S21, R11, R13, R18, R21, R22 (tests only)
    check_s21_ego_ramp_is_2s()
    with collect_root() as root:
        check_r11_coverage_file_report_uses_max_traffic(Path(root))
    with collect_root() as root:
        check_r13_session_records_skipped_families(Path(root))
    with collect_root() as root:
        check_r18_pathless_registry_gets_root_default(Path(root))
    with collect_root() as root:
        check_r21_cli_accepts_max_traffic_8(Path(root))
    with collect_root() as root:
        check_r22_cli_stderr_skip_notice(Path(root))
    print("test_scenario_gen: OK")


if __name__ == "__main__":
    main()
