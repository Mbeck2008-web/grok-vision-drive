"""Property / fuzz gate for the scenario generator (GVDP-30, python/collect/scenario_gen.py + its clip_mode wiring).

Breaker, GVD swarm-4. TEST ONLY: no generator code is changed. Needs `hypothesis` (dev-only; the file SKIPs visibly and
exits 0 when it is missing, so it can never turn a suite red by itself). CPU only, stdlib + hypothesis + the repo.

    py -3 scripts/test_scenario_gen_props.py                 # properties that hold on ffd8e5e must PASS; known defects print DEFECT
    SCENGEN_PROPS_STRICT=1 py -3 scripts/test_scenario_gen_props.py   # known defects count as failures (use after a fix)
    SCENGEN_PROPS_EXAMPLES=3 ...                              # scale hypothesis example counts

Output: one PASS / FAIL / DEFECT / MEASURE line per property with the number of hypothesis examples actually executed.
Exit 1 on any FAIL (and, in strict mode, any DEFECT). DEFECT = a confirmed, reproducible deviation from the stated intent
whose minimal counterexample is printed (and saved by research/scengen_ffd8e5e/counterexamples.py).
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from hypothesis import HealthCheck, given, settings, strategies as st
except Exception as exc:  # pragma: no cover
    print(f"SKIP test_scenario_gen_props: hypothesis not importable ({exc!r}); dev-only dependency")
    raise SystemExit(0)

from python.collect import scenario_gen as sg  # noqa: E402

STRICT = os.environ.get("SCENGEN_PROPS_STRICT") == "1"
EX = float(os.environ.get("SCENGEN_PROPS_EXAMPLES", "1"))
RESULTS: list[tuple[str, str]] = []
COUNT: dict[str, int] = {}
MAPS = ("west_coast_usa", "italy", "east_coast_usa", "small_island")
EPS = 1e-9


def S(n: int):
    return settings(derandomize=True, database=None, max_examples=max(5, int(n * EX)), deadline=None,
                    suppress_health_check=list(HealthCheck))


CURRENT = [""]


def tick(name: str = "") -> None:
    """Count one executed hypothesis example / case under the property that is running."""
    COUNT[CURRENT[0]] = COUNT.get(CURRENT[0], 0) + 1


def run(name: str, fn, *, defect: bool = False) -> None:
    """Run a property. A raise is a FAIL, or a DEFECT when ``defect`` (expected-failing known issue)."""
    COUNT[name] = 0
    CURRENT[0] = name
    try:
        fn()
        RESULTS.append((name, "PASS"))
        print(f"PASS   {name}  [{COUNT[name]} examples]", flush=True)
        if defect:
            print(f"       (marked defect but PASSES: the defect is fixed or not reproducible)", flush=True)
    except BaseException as exc:  # noqa: BLE001
        if isinstance(exc, KeyboardInterrupt):
            raise
        msg = " ".join(str(exc).split())[:700]
        kind = "DEFECT" if defect else "FAIL"
        RESULTS.append((name, kind))
        print(f"{kind} {name}  [{COUNT[name]} examples]\n       {type(exc).__name__}: {msg}", flush=True)


def measure(name: str, text: str) -> None:
    print(f"MEASURE {name}: {text}", flush=True)


# ---------------------------------------------------------------- strategies
SEEDS = st.one_of(st.integers(-2**70, 2**70),
                  st.sampled_from([0, 1, -1, 2**31 - 2, 2**31 - 1, 2**31, 2**32, 2**63 - 1, 2**63, 2**64, sg.SEED_MAX, sg.SEED_MAX + 1]))
INDEXES = st.one_of(st.integers(0, 50), st.integers(-2**40, 2**40), st.sampled_from([0, -1, 2**31, 2**63, 2**64]))
ATTEMPTS = st.one_of(st.integers(0, sg.MAX_ATTEMPTS + 5), st.integers(0, 2**40))
_MAP_TEXT = st.text(max_size=14).filter(lambda t: t != "")           # unicode, whitespace, control chars all allowed
MAP_LISTS = st.lists(st.one_of(st.sampled_from(MAPS), _MAP_TEXT), min_size=1, max_size=5)
FAMILY_SETS = st.lists(st.sampled_from(sg.FAMILIES), min_size=1, max_size=4, unique=True)
FLOAT_30_60 = st.floats(30.0, 60.0, allow_nan=False)


@st.composite
def generators(draw, min_traffic=2):
    seed = draw(SEEDS)
    maps = draw(MAP_LISTS)
    fams = draw(FAMILY_SETS)
    mt = draw(st.integers(min_traffic, sg.TRAFFIC_MAX))
    a, b = sorted((draw(FLOAT_30_60), draw(FLOAT_30_60)))
    a = math.floor(a * 2) / 2  # a clip-length range must hold a 0.5 s grid point (R3); [a, b] now always does
    if draw(st.booleans()):
        a = b = draw(st.sampled_from([30.0, 45.0, 60.0]))
    return sg.ScenarioGenerator(seed, maps, families=fams, max_traffic=mt, min_s=a, max_s=b)


def canon(x) -> str:
    return sg.canonical_json(x)


def leaves(obj, prefix=()):
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from leaves(obj[k], prefix + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, prefix + (i,))
    else:
        yield prefix, obj


def set_path(obj, path, value):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


def deep_reverse(x):
    if isinstance(x, dict):
        return {k: deep_reverse(x[k]) for k in reversed(list(x))}
    if isinstance(x, list):
        return [deep_reverse(v) for v in x]
    return x


def first_of_family(fam: str, seed: int = 11, maps=MAPS) -> dict:
    g = sg.ScenarioGenerator(seed, maps, families=(fam,))
    return g.draw(0)


# ---------------------------------------------------------------- oracle (independent of the module's bucket code)
def oracle_bucket(sc) -> str:
    h = sc["tod_h"]
    tod = "night" if (h >= 21 or h < 5) else ("day" if 8 <= h < 17 else "dawn_dusk")
    t = sc["traffic"]
    dens = "none" if t <= 0 else ("low" if t <= 2 else ("mid" if t <= 4 else "high"))
    v = sc["ego"]["speed0_mps"]
    sp = "slow" if v < 10 else ("mid" if v < 18 else "fast")
    return f"{sc['map']}|{tod}|{sc['weather']}|{dens}|{sp}"


# ================================================================ 1. determinism / purity
def prop_determinism():
    @S(300)
    @given(generators(), INDEXES, ATTEMPTS)
    def t(g, i, a):
        tick("determinism")
        x = g.draw(i, a)
        g.draw(i + 1, a)  # interleaved draw must not disturb state (draw is pure)
        g.draw(i, a + 1)
        y = g.draw(i, a)
        z = sg.ScenarioGenerator(g.seed, g.maps, families=g.families, max_traffic=g.max_traffic, min_s=g.min_s, max_s=g.max_s).draw(i, a)
        assert x == y == z and canon(x) == canon(y) == canon(z) and sg.scenario_hash(x) == sg.scenario_hash(z)
    t()


def prop_determinism_cross_process():
    tick()
    code = ("import sys,json;sys.path.insert(0,sys.argv[1]);from python.collect import scenario_gen as sg;"
            "out=[];"
            "[out.append(sg.canonical_json(sg.ScenarioGenerator(s,('west_coast_usa','italy')).draw(i,a))) "
            "for s in (0,1,-5,2**40) for i in (0,1,7,2**33) for a in (0,3)];print(json.dumps(out))")
    outs = []
    for hs in ("0", "1", "random"):
        env = dict(os.environ, PYTHONHASHSEED=hs, PYTHONDONTWRITEBYTECODE="1")
        r = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True, env=env, timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        outs.append(r.stdout)
    here = json.dumps([canon(sg.ScenarioGenerator(s, ("west_coast_usa", "italy")).draw(i, a))
                       for s in (0, 1, -5, 2**40) for i in (0, 1, 7, 2**33) for a in (0, 3)])
    assert outs[0].strip() == outs[1].strip() == outs[2].strip() == here, "draw differs across PYTHONHASHSEED / process"


def prop_key_injective_small_grid():
    tick()
    seen: dict[str, tuple] = {}
    for seed in range(0, 32):
        g = sg.ScenarioGenerator(seed, MAPS)
        for i in range(0, 32):
            for a in range(0, 4):
                h = sg.scenario_hash(g.draw(i, a))
                assert h not in seen, f"(seed,index,attempt) {(seed, i, a)} and {seen[h]} draw the same scenario"
                seen[h] = (seed, i, a)
    for a, b in (((1, 11, 0), (11, 1, 0)), ((1, 1, 11), (1, 11, 1)), ((-1, 1, 0), (1, -1, 0)), ((12, 3, 4), (1, 23, 4))):
        ha = sg.scenario_hash(sg.ScenarioGenerator(a[0], MAPS).draw(a[1], a[2]))
        hb = sg.scenario_hash(sg.ScenarioGenerator(b[0], MAPS).draw(b[1], b[2]))
        assert ha != hb, (a, b)


def prop_distinct_keys():
    @S(200)
    @given(SEEDS, INDEXES, ATTEMPTS, st.sampled_from(["seed", "index", "attempt"]))
    def t(seed, i, a, which):
        tick("distinct_keys")
        g = sg.ScenarioGenerator(seed, MAPS)
        base = g.draw(i, a)
        other = {"seed": lambda: sg.ScenarioGenerator(seed + 1, MAPS).draw(i, a),
                 "index": lambda: g.draw(i + 1, a), "attempt": lambda: g.draw(i, a + 1)}[which]()
        assert sg.scenario_hash(base) != sg.scenario_hash(other), (which, seed, i, a)
    t()


# ================================================================ 2. validity of everything drawn
def prop_draw_valid():
    @S(400)
    @given(generators(), INDEXES, ATTEMPTS)
    def t(g, i, a):
        tick("draw_valid")
        sc = g.draw(i, a)
        probs = sg.validate(sc, maps=g.maps, max_traffic=g.max_traffic)
        assert probs == [], probs
        assert sc["family"] in g.families and sc["map"] in g.maps and sc["traffic"] <= g.max_traffic
        assert sg.TRAFFIC_MAX >= sc["traffic"] >= (2 if sc["family"] == "cut_in" else 0)
        assert g.min_s - 0.25 - EPS <= sc["duration_s"] <= g.max_s + 0.25 + EPS, (sc["duration_s"], g.min_s, g.max_s)
        deck = sc["map"] == sg.DECK_MAP
        fam = sc["family"]
        if fam == "cut_in":
            assert sc["spawn_kind"] == ("highway" if deck else None)
        elif fam == "red_light_runner":
            assert sc["spawn_kind"] == "city"
        elif fam == "stalled_car":
            assert sc["spawn_kind"] in (("city", "highway") if deck else ("city",))
        else:
            assert sc["spawn_kind"] is None
        assert 1 <= sc["spawn_seed"] <= sg.SEED_MAX
    t()


def prop_draw_no_float_noise():
    @S(300)
    @given(generators(), INDEXES, ATTEMPTS)
    def t(g, i, a):
        tick("draw_no_float_noise")
        sc = g.draw(i, a)
        text = canon(sc)  # allow_nan=False: raises on NaN/inf
        numeric = canon({**sc, "map": ""})  # the map NAME may legitimately spell "Infinity"/"NaN"; only the numbers are checked
        assert "-0.0" not in numeric and "NaN" not in numeric and "Infinity" not in numeric, numeric[:600]
        for path, v in leaves(sc):
            if isinstance(v, float):
                assert math.isfinite(v)
                step = sg.STEPS.get(path[-1])
                if step:
                    assert sg._q(v, step) == v, (path, v, step)  # on its grid exactly (the hash input has no float noise)
            assert not isinstance(v, bool)
    t()


def prop_roundtrip_lossless():
    @S(300)
    @given(generators(), INDEXES, ATTEMPTS, SEEDS, INDEXES)
    def t(g, i, a, pseed, pidx):
        tick("roundtrip_lossless")
        sc = g.draw(i, a)
        back = json.loads(json.dumps(sc))
        assert back == sc and canon(back) == canon(sc) and sg.scenario_hash(back) == sg.scenario_hash(sc)
        assert sg.validate(back, maps=g.maps, max_traffic=g.max_traffic) == []
        doc = sg.scenario_doc(sc, seed=pseed, index=pidx, attempt=a)
        back_doc = json.loads(json.dumps(doc, indent=2))
        assert back_doc == doc and back_doc["scenario"] == sc and back_doc["hash"] == sg.scenario_hash(back_doc["scenario"])
        assert back_doc["bucket"] == sg.bucket_of(sc)
        assert back_doc["provenance"] == {"seed": pseed, "index": pidx, "attempt": a} and back_doc["schema"] == sg.SCHEMA
        # provenance never reaches the hash: another seed/index in the doc gives the same hash
        assert sg.scenario_doc(sc, seed=pseed + 1, index=pidx + 1)["hash"] == doc["hash"]
        assert "provenance" not in sc and "seed" not in sc and "index" not in sc
    t()


# ================================================================ 3. hash
def prop_hash_every_leaf():
    @S(120)
    @given(generators(), INDEXES, ATTEMPTS)
    def t(g, i, a):
        tick("hash_every_leaf")
        sc = g.draw(i, a)
        h0 = sg.scenario_hash(sc)
        assert sg.scenario_hash(deep_reverse(sc)) == h0, "key order leaks into the hash"
        assert len(h0) == 16 and all(c in "0123456789abcdef" for c in h0)
        for path, v in leaves(sc):
            c = copy.deepcopy(sc)
            if isinstance(v, bool):
                nv = not v
            elif isinstance(v, int):
                nv = v + 1
            elif isinstance(v, float):
                nv = v + 0.125
            elif v is None:
                nv = "zz"
            else:
                nv = str(v) + "~"
            set_path(c, path, nv)
            assert sg.scenario_hash(c) != h0, f"changing {path} {v!r}->{nv!r} left the hash unchanged"
        c = copy.deepcopy(sc)
        c["extra_unknown_field"] = 1
        assert sg.scenario_hash(c) != h0
    t()


def prop_hash_rejects_nan():
    @S(60)
    @given(generators(), INDEXES, st.sampled_from([float("nan"), float("inf"), float("-inf")]))
    def t(g, i, bad):
        tick("hash_rejects_nan")
        sc = g.draw(i)
        sc["tod_h"] = bad
        try:
            sg.scenario_hash(sc)
        except ValueError:
            pass
        else:
            raise AssertionError("NaN/inf was hashed instead of rejected")
        assert sg.validate(sc, maps=g.maps, max_traffic=g.max_traffic) != []
        reg = sg.Registry()
        try:
            reg.add(sc)
        except ValueError:
            assert not reg.hashes and reg.accepted == 0 and not reg.coverage
        else:
            raise AssertionError("registry accepted NaN scenario")
    t()


def prop_hash_stream_distinct():
    tick()
    n = 100_000
    g = sg.ScenarioGenerator(0, MAPS)
    seen = {sg.scenario_hash(g.draw(i)) for i in range(n)}
    assert len(seen) == n, f"{n - len(seen)} collisions in {n} draws"
    measure("hash_stream_distinct", f"{n} draws, {len(seen)} distinct 16-hex hashes")


# ================================================================ 4. dedupe via Registry / next()
def prop_next_oracle():
    """next() walks attempts per clip: with attempts `pre` registered it returns the first attempt not in `pre` (no 64-attempt cap, R2)."""
    @S(250)
    @given(SEEDS, INDEXES, st.integers(0, 150), st.lists(st.integers(0, 200), max_size=8))
    def t(seed, i, k, extra):
        tick("next_oracle")
        g = sg.ScenarioGenerator(seed, MAPS)
        reg = sg.Registry()
        pre = set(range(k)) | set(extra)
        for a in sorted(pre):
            reg.hashes.add(sg.scenario_hash(g.draw(i, a)))
        exp = next(a for a in range(len(pre) + 1) if a not in pre)
        got = g.next(i, reg)
        assert got == g.draw(i, exp), (exp,)
        assert sg.scenario_hash(got) not in reg.hashes
        assert reg.rejected == exp and reg.accepted == 0, (reg.rejected, exp)  # next() never registers
    t()


def prop_stream_registry_recount():
    @S(60)
    @given(generators(), st.integers(1, 60), st.integers(0, 3))
    def t(g, n, dups):
        tick("stream_registry_recount")
        reg = sg.Registry()
        specs = []
        for i in range(n):
            sc = g.next(i, reg)
            reg.add(sc)
            specs.append(sc)
        assert reg.accepted == n == len(reg.hashes) == len({sg.scenario_hash(s) for s in specs})
        for s in specs[:dups]:  # re-adding must raise and leave every counter alone
            before = (reg.accepted, set(reg.hashes), json.dumps(reg.coverage, sort_keys=True))
            try:
                reg.add(s)
            except sg.DuplicateScenario:
                pass
            else:
                raise AssertionError("duplicate accepted")
            assert (reg.accepted, set(reg.hashes), json.dumps(reg.coverage, sort_keys=True)) == before
        recount: dict = {}
        for s in specs:
            recount.setdefault(s["family"], {}).setdefault(oracle_bucket(s), 0)
            recount[s["family"]][oracle_bucket(s)] += 1
        assert reg.coverage == recount, "coverage differs from an independent recount"
        assert sum(sum(b.values()) for b in reg.coverage.values()) == reg.accepted
        rep = reg.report(g.maps, g.max_traffic)
        for fam, row in rep.items():
            assert row["count"] == sum(recount.get(fam, {}).values())
            assert row["covered"] == len(recount.get(fam, {})) <= row["total"] == sg.bucket_universe(g.maps, fam, g.max_traffic)
            assert 0.0 <= row["fraction"] <= 1.0 or len(set(g.maps)) != len(g.maps)
            assert row["fraction"] == round(row["covered"] / row["total"], 6), "fraction is not covered buckets / total buckets"
    t()


def prop_streams_with_shared_registry_disjoint():
    @S(25)
    @given(SEEDS, st.integers(2, 6), st.integers(1, 12))
    def t(seed, sessions, clips):
        tick("sessions_disjoint")
        g = sg.ScenarioGenerator(seed, MAPS)
        reg = sg.Registry()
        allh = []
        for _ in range(sessions):
            for i in range(clips):
                sc = g.next(i, reg)
                allh.append(reg.add(sc))
        assert len(set(allh)) == len(allh) == reg.accepted
    t()


# ================================================================ 5. registry persistence
def prop_registry_roundtrip():
    @S(60)
    @given(generators(), st.integers(0, 40), st.integers(0, 5))
    def t(g, n, rej):
        tick("registry_roundtrip")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "reg.json"
            reg = sg.Registry(p)
            for i in range(n):
                reg.add(g.next(i, reg))
            reg.rejected += rej
            reg.save()
            assert not Path(str(p) + ".tmp").exists()
            back = sg.Registry.load(p)
            assert (back.hashes, back.coverage, back.accepted, back.rejected) == (reg.hashes, reg.coverage, reg.accepted, reg.rejected)
            assert json.loads(p.read_text()) == reg.to_dict()
            # absent file = new empty registry; saving again is idempotent
            assert sg.Registry.load(Path(td) / "nope.json").accepted == 0
            reg.save()
            assert json.loads(p.read_text()) == back.to_dict()
    t()


def prop_registry_atomic_save():
    @S(40)
    @given(generators(), st.integers(1, 12), st.floats(0.05, 0.95))
    def t(g, n, frac):
        tick("registry_atomic_save")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "reg.json"
            reg = sg.Registry(p)
            reg.add(g.draw(0))
            reg.save()
            old = p.read_bytes()
            for i in range(1, n + 1):
                reg.add(g.draw(i, 1))
            orig = Path.write_text

            def dying_write(self, data, *a, **kw):  # a crash half-way through writing whatever file save() writes to
                orig(self, data[: max(1, int(len(data) * frac))], *a, **kw)
                raise OSError("simulated crash mid-write")

            with mock.patch.object(Path, "write_text", dying_write):
                try:
                    reg.save()
                except OSError:
                    pass
            assert p.read_bytes() == old, "a crash during save corrupted the live registry file"
            assert sg.Registry.load(p).accepted == 1
    t()


def _mutate_text(text: str, how: str, a: int, b: int) -> str:
    n = len(text)
    a %= max(1, n)
    b %= max(1, n)
    lo, hi = min(a, b), max(a, b)
    if how == "truncate":
        return text[:a]
    if how == "delete":
        return text[:lo] + text[hi:]
    if how == "flip":
        return text[:a] + chr((ord(text[a]) + 1 + b) % 0x7F or 0x41) + text[a + 1:]
    if how == "dup":
        return text[:hi] + text[lo:hi] + text[hi:]
    return text[:a] + "null" + text[a + 1:]


def prop_registry_load_fuzz():
    @S(400)
    @given(st.integers(1, 8), st.sampled_from(["truncate", "delete", "flip", "dup", "null"]), st.integers(0, 10**6), st.integers(0, 10**6))
    def t(n, how, a, b):
        tick("registry_load_fuzz")
        g = sg.ScenarioGenerator(5, MAPS)
        reg = sg.Registry()
        for i in range(n):
            reg.add(g.draw(i))
        text = json.dumps(reg.to_dict(), indent=1) + "\n"
        bad = _mutate_text(text, how, a, b)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            p.write_text(bad, encoding="utf-8")
            try:
                back = sg.Registry.load(p)
            except sg.RegistryError:
                return
            # loaded: it must be self-consistent, and a truncated file must not have loaded as a smaller registry
            assert len(back.hashes) == back.accepted == sum(sum(v.values()) for v in back.coverage.values())
            if how == "truncate" and bad.strip() != text.strip():
                raise AssertionError("a truncated file loaded")
    t()


def prop_registry_load_binary_fuzz():
    @S(120)
    @given(st.binary(max_size=200))
    def t(blob):
        tick("registry_load_binary_fuzz")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            p.write_bytes(blob)
            try:
                sg.Registry.load(p)
            except sg.RegistryError:
                pass
    t()


JUNKS = [None, True, False, 0, 1, -1, 2**70, 1.5, float("nan"), "x", "", [], {}, [1], {"a": 1}]


def prop_registry_load_structure_fuzz():
    @S(300)
    @given(st.sampled_from(["kind", "schema", "accepted", "rejected_duplicates", "hashes", "coverage"]), st.sampled_from(JUNKS))
    def t(key, junk):
        tick("registry_load_structure_fuzz")
        g = sg.ScenarioGenerator(5, MAPS)
        reg = sg.Registry()
        for i in range(3):
            reg.add(g.draw(i))
        doc = reg.to_dict()
        doc[key] = junk
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "r.json"
            p.write_text(json.dumps(doc), encoding="utf-8")  # json.dumps writes NaN as a bare token; json.loads reads it back
            try:
                back = sg.Registry.load(p)
            except sg.RegistryError:
                return
            assert len(back.hashes) == back.accepted == sum(sum(v.values()) for v in back.coverage.values())
            assert isinstance(back.rejected, int)
    t()


# ================================================================ 6. validate: bounds
def _scope_ok(key: str, fam: str) -> bool:
    scope, _, _ = key.rpartition(":")
    return not scope or scope == fam


def _path_of(key: str) -> str:
    return key.rpartition(":")[2]


COUPLED = {"cut_in": {"actors.0.speed0_mps", "actors.0.speed1_mps"}, "red_light_runner": {"actors.0.d0_m", "actors.0.d1_m"},
           "stalled_car": {"actors.0.d0_m", "actors.0.d1_m"}}


def _problems_for(sc, key: str, maps=MAPS) -> list[str]:
    return [p for p in sg.validate(sc, maps=maps) if p.startswith(key + " ")]


def prop_validate_bounds_exact_and_outside():
    @S(1)
    @given(st.just(0))
    def t(_):
        tick("validate_bounds")
        for fam in sg.FAMILIES:
            base = first_of_family(fam)
            assert sg.validate(base, maps=MAPS) == []
            for key, (lo, hi) in sg.BOUNDS.items():
                if not _scope_ok(key, fam):
                    continue
                path = _path_of(key).split(".")
                path = [int(x) if x.isdigit() else x for x in path]
                for edge, label in ((lo, "lo"), (hi, "hi")):
                    sc = copy.deepcopy(base)
                    set_path(sc, path, edge)
                    assert _problems_for(sc, key) == [], f"{fam} {key} exact bound {label}={edge} rejected: {_problems_for(sc, key)}"
                for label, out in (("lo-ulp", math.nextafter(lo, -math.inf)), ("hi+ulp", math.nextafter(hi, math.inf)),
                                   ("lo-1", lo - 1), ("hi+1", hi + 1), ("-inf", -math.inf), ("inf", math.inf), ("nan", math.nan)):
                    sc = copy.deepcopy(base)
                    set_path(sc, path, out)
                    assert _problems_for(sc, key) != [], f"{fam} {key} just outside ({label}={out!r}) accepted"
    t()


def prop_validate_max_traffic():
    @S(120)
    @given(st.integers(0, sg.TRAFFIC_MAX), st.sampled_from(["red_light_runner", "stalled_car", "normal_traffic"]), SEEDS)
    def t(mt, fam, seed):
        tick("validate_max_traffic")
        sc = first_of_family(fam, seed=seed % 1000)
        sc["traffic"] = mt
        assert sg.validate(sc, maps=MAPS, max_traffic=mt) == []
        if mt < sg.TRAFFIC_MAX:
            sc["traffic"] = mt + 1
            assert any("max_traffic" in p for p in sg.validate(sc, maps=MAPS, max_traffic=mt))
    t()


def prop_validate_coupled_rules():
    tick()
    cut = first_of_family("cut_in")
    for ego_v in (5.0, 17.5, 30.0):
        for rel in (-6.0, -6.0 - 0.5, 1.0, 1.5, 0.0):
            for brake in (0.0, 4.0, 4.5, -0.5):
                sc = copy.deepcopy(cut)
                sc["ego"]["speed0_mps"] = ego_v
                v0 = ego_v + rel
                if not (3.0 <= v0 <= 30.0):
                    continue
                sc["actors"][0]["speed0_mps"] = v0
                v1 = v0 - brake
                if not (2.0 <= v1 <= 30.0):
                    continue
                sc["actors"][0]["speed1_mps"] = v1
                ok = (-6.0 <= rel <= 1.0) and (0.0 <= brake <= 4.0)
                got = sg.validate(sc, maps=MAPS) == []
                assert got == ok, (ego_v, rel, brake, got, sg.validate(sc, maps=MAPS))
    for fam in ("red_light_runner", "stalled_car"):
        sc = first_of_family(fam)
        a = sc["actors"][0]
        assert sg.validate(sc, maps=MAPS) == []
        a["d1_m"] = round(a["d0_m"] + 0.1, 6) if a["d0_m"] < 2.9 or fam == "red_light_runner" and a["d0_m"] < 39.9 else round(a["d0_m"] - 0.1, 6)
        assert any("d1_m" in p for p in sg.validate(sc, maps=MAPS)), fam


def prop_validate_enums():
    tick()
    for fam in sg.FAMILIES:
        base = first_of_family(fam)
        for path, bad in ((("family",), "nope"), (("weather",), "snow"), (("map",), "atlantis"), (("schema",), 2),
                          (("spawn_kind",), "airport"), (("ego", "route"), "hover"), (("actors", 0, "role"), "ghost"),
                          (("actors", 0, "maneuver"), "teleport"), (("actors", 0, "side"), 0), (("actors", 0, "side"), 2),
                          (("actors", 0, "side"), True) if False else (("actors", 0, "side"), 0.5)):
            sc = copy.deepcopy(base)
            set_path(sc, path, bad)
            assert sg.validate(sc, maps=MAPS) != [], (fam, path, bad)
        for acts in ([], [base["actors"][0], base["actors"][0]]):
            sc = copy.deepcopy(base)
            sc["actors"] = acts
            assert sg.validate(sc, maps=MAPS) != [], (fam, len(acts))
        sc = copy.deepcopy(base)
        del sc["actors"]
        assert sg.validate(sc, maps=MAPS) != []
        # a role/maneuver from ANOTHER family is wrong
        other = "stalled_car" if fam != "stalled_car" else "cut_in"
        sc = copy.deepcopy(base)
        sc["actors"][0]["role"], sc["actors"][0]["maneuver"] = sg.ROLE[other], sg.MANEUVER[other]
        assert sg.validate(sc, maps=MAPS) != []
        # route of another family
        for other in sg.FAMILIES:
            for r in sg.EGO_ROUTES[other]:
                sc = copy.deepcopy(base)
                sc["ego"]["route"] = r
                assert (sg.validate(sc, maps=MAPS) == []) == (r in sg.EGO_ROUTES[fam]), (fam, r)


JUNK_ST = st.one_of(st.none(), st.booleans(), st.integers(-10**12, 10**12), st.floats(allow_nan=True, allow_infinity=True),
                    st.text(max_size=5), st.just([]), st.just({}), st.lists(st.integers(), max_size=2), st.dictionaries(st.text(max_size=2), st.integers(), max_size=2))


def _all_paths(sc):
    return [p for p, _ in leaves(sc)]


def prop_validate_junk_never_passes():
    """A junk value in any constrained field never yields an empty problem list (exceptions are counted separately: K4)."""
    @S(600)
    @given(st.sampled_from(sg.FAMILIES), st.integers(0, 200), st.integers(0, 10**6), JUNK_ST)
    def t(fam, seed, which, junk):
        tick("validate_junk_never_passes")
        sc = first_of_family(fam, seed=seed)
        paths = [p for p in _all_paths(sc) if p != ("spawn_kind",)]
        path = paths[which % len(paths)]
        orig = sc
        for p in path:
            orig = orig[p]
        if junk == orig or (isinstance(junk, (bool, float)) and path[-1] in ("schema", "side") and junk in (1, -1)):
            return  # equal by value (True == 1 for schema is K15, probed separately)
        if isinstance(junk, (int, float)) and not isinstance(junk, bool) and junk == junk and abs(junk) != math.inf:
            if path[-1] in ("traffic", "spawn_seed"):
                return  # non-integer numbers are K5; in-range numbers are legal values
        set_path(sc, path, junk)
        try:
            probs = sg.validate(sc, maps=MAPS)
        except Exception:
            return  # K4 (validate raising) is its own property
        in_range_number = isinstance(junk, (int, float)) and not isinstance(junk, bool) and junk == junk
        if in_range_number:
            # a number may be a legal value for a bounded numeric field; only require rejection when out of every bound
            keys = [k for k in sg.BOUNDS if _scope_ok(k, fam) and _path_of(k) == ".".join(map(str, path))]
            if keys and all(sg.BOUNDS[k][0] <= junk <= sg.BOUNDS[k][1] for k in keys):
                return
            if path[-1] in ("d0_m", "d1_m", "speed0_mps", "speed1_mps"):
                return  # may stay valid or fail a coupled rule
        assert probs != [], f"{fam} {path} = {junk!r} validated clean"
    t()


def prop_validate_junk_never_raises():
    @S(600)
    @given(st.sampled_from(sg.FAMILIES), st.integers(0, 200), st.integers(0, 10**6), JUNK_ST)
    def t(fam, seed, which, junk):
        tick("validate_junk_never_raises")
        sc = first_of_family(fam, seed=seed)
        paths = _all_paths(sc)
        set_path(sc, paths[which % len(paths)], junk)
        out = sg.validate(sc, maps=MAPS)
        assert isinstance(out, list)
    t()


def prop_validate_container_junk_never_raises():
    @S(300)
    @given(st.sampled_from(sg.FAMILIES), st.sampled_from(["ego", "actors", "actors0"]), st.sampled_from([None, 1, "s", [], [None], [1], ["a"], {}, 2.5, True]))
    def t(fam, where, junk):
        tick("validate_container_junk")
        sc = first_of_family(fam)
        if where == "actors0":
            sc["actors"] = [junk]
        else:
            sc[where] = junk
        out = sg.validate(sc, maps=MAPS)
        assert isinstance(out, list) and out != []
    t()


def prop_validate_integers_only():
    @S(100)
    @given(st.sampled_from(sg.FAMILIES), st.sampled_from(["traffic", "spawn_seed"]), st.floats(0.01, 0.99))
    def t(fam, key, frac):
        tick("validate_integers_only")
        sc = first_of_family(fam, seed=3)
        sc[key] = sc[key] + 0 if False else (max(sc[key], 3) - frac if key == "traffic" else sc[key] - frac)
        if key == "traffic":
            sc[key] = max(2, min(sc[key], 7)) + 0.5
        assert sg.validate(sc, maps=MAPS) != [], f"{key}={sc[key]!r} accepted (a count / seed must be an integer)"
    t()


def prop_validate_unquantised():
    @S(100)
    @given(st.sampled_from(sg.FAMILIES), st.sampled_from(["tod_h", "duration_s"]))
    def t(fam, key):
        tick("validate_unquantised")
        sc = first_of_family(fam, seed=4)
        sc[key] = sc[key] + 0.013
        assert sg.validate(sc, maps=MAPS) != [], f"{key} off the STEPS grid accepted"
    t()


# ================================================================ 7. actor_track kinematics
def _tracks():
    return st.builds(lambda fam, seed, idx: sg.ScenarioGenerator(seed, MAPS, families=(fam,)).draw(idx)["actors"][0],
                     st.sampled_from(sg.FAMILIES), st.integers(0, 10**6), st.integers(0, 10**4))


TIMES = st.floats(-50.0, 200.0, allow_nan=False, allow_infinity=False)


def _v1(a) -> float:
    """The actor's end speed; a red-light runner has no speed1 (it crosses at constant speed0)."""
    return a["speed1_mps"] if "speed1_mps" in a else a["speed0_mps"]


def prop_actor_track_bounds():
    @S(500)
    @given(_tracks(), TIMES)
    def t(a, tm):
        tick("actor_track_bounds")
        s, d, v = sg.actor_track(a, tm)
        assert all(math.isfinite(x) for x in (s, d, v))
        v0, v1 = a["speed0_mps"], _v1(a)
        assert min(v0, v1) - EPS <= v <= max(v0, v1) + EPS and v >= 0.0
        side, d0, d1 = a["side"], a["d0_m"], a["d1_m"]
        end = -side * d1 if a["maneuver"] == "cross" else side * d1
        lo, hi = sorted((side * d0, end))
        assert lo - EPS <= d <= hi + EPS, (d, lo, hi)
        assert s >= a["s0_m"] - EPS, "actor moved backwards past its start"
        if a["maneuver"] == "cross":
            assert s == a["s0_m"]
        if a["maneuver"] == "hold":
            assert (s, d, v) == (a["s0_m"], side * d0, 0.0)
    t()


def prop_actor_track_monotone_continuous():
    @S(300)
    @given(_tracks(), st.lists(TIMES, min_size=2, max_size=10))
    def t(a, ts):
        tick("actor_track_monotone")
        ts = sorted(ts)
        prev = None
        vmax = max(a["speed0_mps"], _v1(a))
        for tm in ts:
            cur = sg.actor_track(a, tm)
            if prev is not None:
                dt = tm - prev[0]
                assert cur[0] >= prev[1][0] - EPS, "s decreased with time"
                assert cur[0] - prev[1][0] <= vmax * dt + 1e-7, "s jumped faster than max speed"
                dur = a["maneuver_s"]
                if dur > 0:
                    assert abs(cur[2] - prev[1][2]) <= abs(_v1(a) - a["speed0_mps"]) / dur * dt + 1e-7
                    dmax = (2.0 * a["d0_m"] if a["maneuver"] == "cross" else 1.5 * abs(a["d1_m"] - a["d0_m"])) / dur
                    assert abs(cur[1] - prev[1][1]) <= (dmax * dt if dmax else 0.0) + 1e-7 or a["maneuver"] == "cross" and abs(cur[1] - prev[1][1]) <= (a["d0_m"] + a["d1_m"]) / dur * dt + 1e-7
            prev = (tm, cur)
    t()


def prop_actor_track_endpoints():
    @S(300)
    @given(_tracks(), st.floats(0.0, 100.0))
    def t(a, x):
        tick("actor_track_endpoints")
        side, d0, d1 = a["side"], a["d0_m"], a["d1_m"]
        t0, dur = a["trigger_t_s"], a["maneuver_s"]
        s, d, v = sg.actor_track(a, t0 - x)
        assert d == side * d0 and v == a["speed0_mps"]  # (cross: speed is speed0 throughout; speed1 is ignored, see K16)
        s2, d2, v2 = sg.actor_track(a, t0 + dur + x)
        end = -side * d1 if a["maneuver"] == "cross" else side * d1
        assert abs(d2 - end) <= 1e-9 and v2 == (a["speed0_mps"] if a["maneuver"] == "cross" else _v1(a))
        if a["maneuver"] != "hold" and a["maneuver"] != "cross":
            ramp = a["speed0_mps"] * t0 + (a["speed0_mps"] + _v1(a)) / 2.0 * dur
            assert abs(s2 - (a["s0_m"] + ramp + _v1(a) * x)) <= 1e-7
    t()


def prop_actor_track_shape():
    """smoothstep for lane_change/follow, linear for cross, ramp distance is the integral of speed."""
    @S(300)
    @given(_tracks(), st.floats(0.05, 0.95))
    def t(a, u):
        tick("actor_track_shape")
        dur = a["maneuver_s"]
        if dur <= 0:
            return
        t0 = a["trigger_t_s"]
        side, d0, d1 = a["side"], a["d0_m"], a["d1_m"]
        s, d, v = sg.actor_track(a, t0 + u * dur)
        if a["maneuver"] == "cross":
            assert abs(d - (side * d0 + (-side * d1 - side * d0) * u)) <= 1e-9
        else:
            sm = u * u * (3 - 2 * u)
            assert abs(d - (side * d0 + (side * d1 - side * d0) * sm)) <= 1e-9
        if a["maneuver"] != "cross":
            assert abs(v - (a["speed0_mps"] + (_v1(a) - a["speed0_mps"]) * u)) <= 1e-9
        if a["maneuver"] not in ("hold", "cross"):
            # distance = integral of speed: numeric trapezoid over [0, t0 + u*dur]
            T = t0 + u * dur
            n = 50
            acc = 0.0
            for lo_, hi_ in ((0.0, t0), (t0, T)):  # speed is piecewise linear with a kink at the trigger: trapezoid is exact per piece
                for k in range(n):
                    ta, tb = lo_ + (hi_ - lo_) * k / n, lo_ + (hi_ - lo_) * (k + 1) / n
                    acc += (sg.actor_track(a, ta)[2] + sg.actor_track(a, tb)[2]) / 2 * (tb - ta)
            assert abs((s - a["s0_m"]) - acc) <= 1e-9 * max(1.0, acc) + 1e-7, (s - a["s0_m"], acc)
    t()


def prop_actor_track_nan_time():
    @S(30)
    @given(_tracks(), st.sampled_from([float("nan")]))
    def t(a, tm):
        tick("actor_track_nan_time")
        try:
            out = sg.actor_track(a, tm)
        except (ValueError, TypeError):
            return
        raise AssertionError(f"actor_track(NaN) returned {out} instead of rejecting NaN")
    t()


def prop_ego_speed():
    @S(300)
    @given(generators(), INDEXES)
    def t(g, i):
        tick("ego_speed")
        sc = g.draw(i)
        lo, hi = sg.ego_speed(sc)
        e = sc["ego"]
        assert lo <= hi and {lo, hi} == {e["speed0_mps"], e["speed1_mps"]} and 5.0 <= lo and hi <= 30.0
        assert abs(e["speed1_mps"] - e["speed0_mps"]) <= 4.0 + 0.5 + EPS  # draw: v0 + U(-4, 4), then clamp and snap
        if e["route"] in ("lane_follow", "straight"):
            assert e["route_t_s"] == 0.0
        else:
            assert 1.0 <= e["route_t_s"] <= 10.0
    t()


# ================================================================ 8. buckets
def prop_bucket_edges():
    edges_h = [0.0, 4.75, 5.0, 5.25, 7.75, 8.0, 8.25, 16.75, 17.0, 17.25, 20.75, 21.0, 21.25, 23.75]

    @S(500)
    @given(st.one_of(st.sampled_from(edges_h), st.floats(0.0, 23.75), st.integers(0, 95).map(lambda k: k * 0.25)),
           st.integers(0, 8), st.floats(5.0, 30.0))
    def t(h, tr, v):
        tick("bucket_edges")
        sc = {"map": "m", "weather": "clear", "tod_h": h, "traffic": tr, "ego": {"speed0_mps": v}}
        assert sg.tod_bucket(h) in sg.TOD_BUCKETS and sg.density_bucket(tr) in sg.DENSITY_BUCKETS and sg.speed_bucket(v) in sg.SPEED_BUCKETS
        assert sg.bucket_of(sc) == oracle_bucket(sc)
    t()
    for h, want in ((4.99, "night"), (5.0, "dawn_dusk"), (7.99, "dawn_dusk"), (8.0, "day"), (16.99, "day"), (17.0, "dawn_dusk"),
                    (20.99, "dawn_dusk"), (21.0, "night"), (0.0, "night")):
        assert sg.tod_bucket(h) == want, (h, sg.tod_bucket(h), want)
    for tr, want in ((0, "none"), (1, "low"), (2, "low"), (3, "mid"), (4, "mid"), (5, "high"), (8, "high")):
        assert sg.density_bucket(tr) == want
    for v, want in ((9.99, "slow"), (10.0, "mid"), (17.99, "mid"), (18.0, "fast")):
        assert sg.speed_bucket(v) == want


def prop_bucket_universe_contains_draws():
    @S(60)
    @given(generators(min_traffic=5))
    def t(g):
        tick("bucket_universe")
        uni = {f"{m}|{t_}|{w}|{d}|{s}" for m in g.maps for t_ in sg.TOD_BUCKETS for w in sg.WEATHERS for d in sg.DENSITY_BUCKETS for s in sg.SPEED_BUCKETS}
        assert len(uni) == sg.bucket_universe(sorted(set(g.maps))) or "|" in "".join(g.maps)
        for i in range(30):
            b = sg.bucket_of(g.draw(i))
            assert b in uni or "|" in "".join(g.maps), b
    t()


# ================================================================ 9. constructor
def prop_constructor_rejects_bad():
    tick()
    nan, inf = float("nan"), float("inf")
    cases = [
        dict(seed=0, maps=[], ), dict(seed=0, maps=[""]), dict(seed=0, maps=MAPS, families=[]), dict(seed=0, maps=MAPS, families=["x"]),
        dict(seed=0, maps=MAPS, families=["cut_in", "x"]), dict(seed=0, maps=MAPS, max_traffic=-1), dict(seed=0, maps=MAPS, max_traffic=9),
        dict(seed=0, maps=MAPS, max_traffic=nan), dict(seed=0, maps=MAPS, min_s=nan), dict(seed=0, maps=MAPS, max_s=nan),
        dict(seed=0, maps=MAPS, min_s=29.99), dict(seed=0, maps=MAPS, max_s=60.01), dict(seed=0, maps=MAPS, min_s=50.0, max_s=40.0),
        dict(seed=0, maps=MAPS, min_s=inf), dict(seed=0, maps=MAPS, max_s=inf), dict(seed=nan, maps=MAPS),
    ]
    for kw in cases:
        kw = dict(kw)
        seed, maps = kw.pop("seed"), kw.pop("maps")
        try:
            sg.ScenarioGenerator(seed, maps, **kw)
        except ValueError:
            continue
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(f"{kw} raised {type(exc).__name__} (not ValueError)")
        raise AssertionError(f"{kw} accepted")
    for kw in (dict(max_traffic=0), dict(max_traffic=8), dict(min_s=30.0, max_s=30.0), dict(min_s=60.0, max_s=60.0), dict(families=("cut_in",))):
        sg.ScenarioGenerator(0, MAPS, **kw).draw(0)


# ================================================================ 10. recorder wiring (clip_mode)
def _runner_collect(argvs):
    def runner(argv):
        argvs.append(list(argv))
        return 0
    return runner


def prop_wiring_run_clips():
    from python.collect import clip_mode as cm

    @S(14)
    @given(st.integers(0, 2**31 - 2), st.integers(1, 5), st.integers(2, 8), FAMILY_SETS, st.sampled_from([MAPS, MAPS[:1], MAPS[1:3]]))
    def t(seed, clips, mt, fams, maps):
        tick("wiring_run_clips")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outs = []
            for sess in ("a", "b"):
                g = sg.ScenarioGenerator(seed, maps, families=fams, max_traffic=mt)
                argvs: list = []
                s = cm.run_clips(root, clips=clips, seed=seed, maps=maps, max_traffic=mt, runner=_runner_collect(argvs),
                                 session_id=sess, log=lambda m: None, scenario_gen=g)
                outs.append((s, argvs))
            reg = sg.Registry.load(root / cm.SCENARIO_REGISTRY_FILE)
            assert reg.accepted == 2 * clips == len(reg.hashes)
            seen = []
            for s, argvs in outs:
                sj = json.loads((s / "session.json").read_text())
                assert len(sj["results"]) == clips and sj["scenario_gen"]["seed"] == seed
                cov = json.loads((s / cm.SCENARIO_COVERAGE_FILE).read_text())
                assert cov["accepted"] <= reg.accepted and sum(sum(b.values()) for b in cov["coverage"].values()) == cov["accepted"]
                for entry in sj["results"]:
                    doc = json.loads((s / entry["dir"] / cm.SCENARIO_FILE).read_text())
                    assert doc["hash"] == entry["scenario_hash"] == sg.scenario_hash(doc["scenario"]) and doc["kind"] == "gvd_scenario"
                    assert sg.validate(doc["scenario"], maps=maps, max_traffic=mt) == []
                    assert doc["scenario"]["family"] in fams and doc["bucket"] == sg.bucket_of(doc["scenario"])
                    assert doc["hash"] in reg.hashes
                    assert doc["provenance"]["seed"] == seed and doc["provenance"]["index"] == int(entry["dir"].split("_")[1])
                    seen.append(doc["hash"])
            last = json.loads((outs[-1][0] / cm.SCENARIO_COVERAGE_FILE).read_text())
            assert last["accepted"] == reg.accepted and last["rejected_duplicates"] == reg.rejected, (last["accepted"], last["rejected_duplicates"], reg.accepted, reg.rejected)
            assert len(seen) == len(set(seen)) == 2 * clips, "a scenario repeated across sessions that share one registry"
            # a third session that tells the registry about nothing new still never repeats
            assert all(h in reg.hashes for h in seen)
        # determinism across roots: same seed, fresh registry -> same scenario hashes in the same order
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            hs = []
            for tdir in (t1, t2):
                g = sg.ScenarioGenerator(seed, maps, families=fams, max_traffic=mt)
                s = cm.run_clips(Path(tdir), clips=clips, seed=seed, maps=maps, max_traffic=mt, runner=_runner_collect([]),
                                 session_id="x", log=lambda m: None, scenario_gen=g)
                hs.append([e["scenario_hash"] for e in json.loads((s / "session.json").read_text())["results"]])
            assert hs[0] == hs[1]
    t()


def prop_wiring_clip_plan():
    from python.collect import clip_mode as cm

    @S(300)
    @given(generators(), INDEXES, st.integers(0, 2**31 - 2), st.integers(0, 10**4))
    def t(g, i, seed, idx):
        tick("wiring_clip_plan")
        sc = g.draw(i)
        plan = cm.scenario_clip_plan(sc, idx, seed)
        assert plan.edge_case == sc["family"] and plan.map == sc["map"] and plan.traffic == sc["traffic"]
        assert plan.spawn_seed == sc["spawn_seed"] and plan.spawn_kind == sc["spawn_kind"] and plan.weather == sc["weather"]
        assert plan.duration_s == sc["duration_s"] and plan.time_of_day_h == sc["tod_h"]
        assert plan.speed_min == min(sc["ego"]["speed0_mps"], sc["ego"]["speed1_mps"]) <= plan.speed_max
        assert (plan.traffic_ahead_m == sc["actors"][0]["s0_m"]) if sc["family"] == "cut_in" else plan.traffic_ahead_m is None
        assert plan.tags == [cm.SCENARIO_TAG, sc["family"]] and plan.index == idx and plan.seed == seed
        argv = cm.clip_argv(plan, Path("/tmp/out_x"))
        assert all(isinstance(a, str) for a in argv)
        assert "nan" not in " ".join(argv).lower() and "inf" not in " ".join(argv).lower().replace("info", "")
    t()


def prop_wiring_write_scenario_x_mode():
    from python.collect import clip_mode as cm
    tick()
    with tempfile.TemporaryDirectory() as td:
        sc = sg.ScenarioGenerator(1, MAPS).draw(0)
        p = cm.write_scenario(td, sc, seed=1, index=0)
        before = p.read_bytes()
        try:
            cm.write_scenario(td, sg.ScenarioGenerator(1, MAPS).draw(1), seed=1, index=1)
        except FileExistsError:
            pass
        else:
            raise AssertionError("an existing scenario.json was replaced")
        assert p.read_bytes() == before
        assert json.loads(before)["scenario"] == sc


def prop_wiring_rejects_long_clips():
    from python.collect import clip_mode as cm
    tick()
    with tempfile.TemporaryDirectory() as td:
        g = sg.ScenarioGenerator(1, MAPS)
        try:
            cm.run_clips(Path(td), clips=2, seed=1, maps=MAPS, max_traffic=4, runner=lambda a: 0, log=lambda m: None, scenario_gen=g, long_clips=1)
        except ValueError:
            pass
        else:
            raise AssertionError("scenario_gen + long_clips accepted")
        assert not list(Path(td).glob("*")), "files created before the conflict was rejected"


# ================================================================ 11. distribution sanity (5-sigma bands)
def prop_distribution():
    tick()
    n = 20_000
    g = sg.ScenarioGenerator(0, MAPS, max_traffic=8)
    S_ = [g.draw(i) for i in range(n)]

    def band(p):
        return 5.0 * math.sqrt(p * (1 - p) / n)
    from collections import Counter
    fam = Counter(s["family"] for s in S_)
    for f in sg.FAMILIES:
        assert abs(fam[f] / n - 0.25) <= band(0.25), (f, fam[f] / n)
    w = Counter(s["weather"] for s in S_)
    for k, p in zip(sg.WEATHERS, sg.WEATHER_WEIGHTS):
        assert abs(w[k] / n - p) <= band(p), (k, w[k] / n, p)
    m = Counter(s["map"] for s in S_)
    for k in MAPS:
        assert abs(m[k] / n - 0.25) <= band(0.25), (k, m[k] / n)
    sd = Counter(s["side"] if "side" in s else s["actors"][0]["side"] for s in S_)
    assert abs(sd[1] / n - 0.5) <= band(0.5)
    # every bounded field is actually exercised near both ends (the generator does not collapse to a point)
    for key, (lo, hi) in sg.BOUNDS.items():
        if hi == lo:
            continue
        scope, _, path = key.rpartition(":")
        vals = []
        for s in S_:
            if scope and s["family"] != scope:
                continue
            v = s
            for part in path.split("."):
                v = v[int(part)] if part.isdigit() else v[part]
            vals.append(v)
        span = hi - lo
        assert min(vals) <= lo + 0.1 * span and max(vals) >= hi - 0.1 * span, f"{key} range collapsed: [{min(vals)}, {max(vals)}] of [{lo}, {hi}]"
    tr = Counter(s["traffic"] for s in S_ if s["family"] != "cut_in")
    assert set(tr) == set(range(0, 9)), tr


# ================================================================ KNOWN DEFECTS / SPEC QUESTIONS (DEFECT unless STRICT)
def defect_k1_cut_in_low_max_traffic():
    """R1 (GVD): a family whose minimum traffic is above --max-traffic is skipped; none left is an error. Never a cut-in below 2 cars."""
    @S(50)
    @given(st.integers(0, 1), SEEDS, INDEXES)
    def t(mt, seed, i):
        tick("K1_cut_in_max_traffic_lt_2")
        try:
            sg.ScenarioGenerator(seed, MAPS, families=("cut_in",), max_traffic=mt)
        except ValueError:
            pass
        else:
            raise AssertionError("cut_in alone with max_traffic < 2 was accepted")
        g = sg.ScenarioGenerator(seed, MAPS, max_traffic=mt)
        assert tuple(g.skipped_families) == ("cut_in",) and "cut_in" not in g.families
        sc = g.draw(i)
        assert sc["family"] != "cut_in" and sg.validate(sc, maps=MAPS, max_traffic=mt, geometry=True) == [], (mt, sc["traffic"])
    t()


def defect_k2_session_exhaustion():
    tick()
    g = sg.ScenarioGenerator(0, MAPS)  # default --seed 0
    reg = sg.Registry()
    for k in range(1, 80):
        reg.add(g.next(0, reg))  # index 0 of session k (one clip per session): must not raise ScenarioSpaceExhausted


def defect_k3_duration_outside_requested():
    """R3: the clip length stays inside [min_s, max_s]; a range with no 0.5 s grid point is a ValueError."""
    @S(60)
    @given(st.floats(30.0, 59.9), SEEDS)
    def t(lo, seed):
        tick("K3_duration_vs_min_max_s")
        hi = min(60.0, lo + 0.1)
        try:
            g = sg.ScenarioGenerator(seed, MAPS, min_s=lo, max_s=hi)
        except ValueError:
            assert math.ceil(lo * 2) > math.floor(hi * 2), (lo, hi)  # only when no grid point fits
            return
        for i in range(8):
            d = g.draw(i)["duration_s"]
            assert lo <= d <= hi, (lo, hi, d)
    t()


def defect_k4_validate_raises():
    sc = first_of_family("normal_traffic")
    sc["actors"] = [None]
    tick()
    sg.validate(sc, maps=MAPS)


def defect_k5_non_integer_counts():
    sc = first_of_family("normal_traffic")
    sc["traffic"] = 3.5
    tick()
    assert sg.validate(sc, maps=MAPS) != [], "traffic=3.5 validated clean"


def defect_k6_registry_add_atomicity():
    tick()
    reg = sg.Registry()
    bad = first_of_family("cut_in")
    del bad["ego"]
    try:
        reg.add(bad)
    except Exception:
        pass
    assert not reg.hashes and reg.accepted == 0 and not reg.coverage, f"failed add left hashes={len(reg.hashes)} accepted={reg.accepted} coverage={reg.coverage}"


def defect_k7_registry_load_accepts_garbage():
    tick()
    reg = sg.Registry()
    reg.add(sg.ScenarioGenerator(5, MAPS).draw(0))
    doc = reg.to_dict()
    fam = next(iter(doc["coverage"]))
    (bk, bv), = [(k, v) for k, v in doc["coverage"][fam].items()]
    doc["coverage"][fam] = {bk: 5, "other": -4}  # sums to 1 == accepted
    doc["hashes"] = ["not a hash"]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "r.json"
        p.write_text(json.dumps(doc))
        try:
            sg.Registry.load(p)
        except sg.RegistryError:
            return
        raise AssertionError("registry with negative bucket count and a non-hex 'hash' loaded")


def prop_ruling_cut_in():
    """GVD ruling: the cut-in car starts alongside/ahead and finishes its lane change 8-40 m ahead; never behind (ego at its fastest)."""
    @S(300)
    @given(SEEDS, INDEXES)
    def t(seed, i):
        tick("ruling_cut_in")
        sc = sg.ScenarioGenerator(seed, MAPS, families=("cut_in",)).draw(i)
        a, e = sc["actors"][0], sc["ego"]
        vmin, vmax = min(e["speed0_mps"], e["speed1_mps"]), max(e["speed0_mps"], e["speed1_mps"])
        t_end = a["trigger_t_s"] + a["maneuver_s"]
        assert a["s0_m"] >= 0.0
        for k in range(41):
            tm = t_end * k / 40
            assert sg.actor_track(a, tm)[0] - vmax * tm >= -1e-6, f"cut-in car behind the ego at t={tm}"
        s_end = sg.actor_track(a, t_end)[0]
        lo, hi = sg.CUT_IN_END_GAP_M
        assert s_end - vmax * t_end >= lo - 1e-6 and s_end - vmin * t_end <= hi + 1e-6
    t()


def prop_ruling_lead_never_overrun():
    @S(300)
    @given(SEEDS, INDEXES)
    def t(seed, i):
        tick("ruling_lead")
        sc = sg.ScenarioGenerator(seed, MAPS, families=("normal_traffic",)).draw(i)
        a, e = sc["actors"][0], sc["ego"]
        vmax = max(e["speed0_mps"], e["speed1_mps"])
        for k in range(61):
            tm = sc["duration_s"] * k / 60
            assert sg.actor_track(a, tm)[0] - vmax * tm >= sg.LEAD_MIN_GAP_M - 1e-6 > 0.0, f"lead overrun at t={tm}"
    t()


def prop_ruling_runner_arrival():
    @S(300)
    @given(SEEDS, INDEXES)
    def t(seed, i):
        tick("ruling_runner")
        sc = sg.ScenarioGenerator(seed, MAPS, families=("red_light_runner",)).draw(i)
        a = sc["actors"][0]
        t_run = a["trigger_t_s"] + a["maneuver_s"] / 2.0
        assert abs(sg.actor_track(a, t_run)[1]) <= 1e-9, "runner is not on the ego path half way through its crossing"
        assert abs(t_run - sg.ego_arrival_time(sc["ego"], a["s0_m"])) <= sg.RUNNER_ARRIVAL_TOL_S + 1e-9
    t()


def defect_k9_coverage_total_unreachable():
    tick()
    g = sg.ScenarioGenerator(0, MAPS[:1], families=("cut_in",))
    reached = {sg.bucket_of(g.draw(i)) for i in range(30000)}
    total = sg.bucket_universe(MAPS[:1], "cut_in", 6)
    assert len(reached) == total, f"cut_in can reach only {len(reached)} of the {total} buckets report() divides by (fraction can never be 1.0)"


def defect_k10_maps_string_and_duplicates():
    tick()
    g = sg.ScenarioGenerator(0, "italy")
    assert g.maps == ("italy",), f"maps='italy' became {g.maps}"


def defect_k11_hash_int_float():
    tick()
    sc = first_of_family("normal_traffic")
    a, b = copy.deepcopy(sc), copy.deepcopy(sc)
    a["traffic"], b["traffic"] = 3, 3.0
    assert sg.scenario_hash(a) == sg.scenario_hash(b), "traffic 3 and 3.0 hash differently (same scenario, two registry entries)"


def defect_k12_ctor_overflow():
    tick()
    for kw in (dict(seed=float("inf")), dict(seed=0, max_traffic=float("inf"))):
        seed = kw.pop("seed")
        try:
            sg.ScenarioGenerator(seed, MAPS, **kw)
        except ValueError:
            continue
        raise AssertionError("accepted")


def defect_k15_schema_bool():
    tick()
    sc = first_of_family("normal_traffic")
    for bad in (True, 1.0):
        sc["schema"] = bad
        assert sg.validate(sc, maps=MAPS) != [], f"schema={bad!r} accepted (== 1)"
    sc["schema"] = 1
    sc["actors"][0]["side"] = True if sc["actors"][0]["side"] == 1 else 1.0
    assert sg.validate(sc, maps=MAPS) != [], f"actors.0.side={sc['actors'][0]['side']!r} accepted (== +-1)"


def defect_k16_cross_speed1_ignored():
    """The runner's unused speed1_mps was dropped from the params and the hash: it crosses at constant speed0."""
    tick()
    a = dict(first_of_family("red_light_runner")["actors"][0])
    assert "speed1_mps" not in a, "red_light_runner still carries a speed1_mps"
    assert not [k for k in sg.BOUNDS if "red_light_runner" in str(k) and "speed1_mps" in str(k)]
    sp = {sg.actor_track(a, t)[2] for t in (0.0, a["trigger_t_s"] + 0.5 * a["maneuver_s"], 100.0)}
    assert sp == {a["speed0_mps"]}, sp


def defect_k13_index_alias():
    tick()
    g = sg.ScenarioGenerator(0, MAPS)
    try:
        other = g.draw(1.9)
    except (TypeError, ValueError):
        return
    assert other != g.draw(1), "draw(1.9) silently equals draw(1) (int() truncation aliases indices)"


def main() -> int:
    props = [
        prop_determinism, prop_determinism_cross_process, prop_key_injective_small_grid, prop_distinct_keys, prop_draw_valid, prop_draw_no_float_noise,
        prop_roundtrip_lossless, prop_hash_every_leaf, prop_hash_rejects_nan, prop_hash_stream_distinct, prop_next_oracle,
        prop_stream_registry_recount, prop_streams_with_shared_registry_disjoint, prop_registry_roundtrip, prop_registry_atomic_save,
        prop_registry_load_fuzz, prop_registry_load_binary_fuzz, prop_registry_load_structure_fuzz,
        prop_validate_bounds_exact_and_outside, prop_validate_max_traffic, prop_validate_coupled_rules, prop_validate_enums,
        prop_validate_junk_never_passes, prop_actor_track_bounds,
        prop_actor_track_monotone_continuous, prop_actor_track_endpoints, prop_actor_track_shape, prop_ego_speed,
        prop_bucket_edges, prop_bucket_universe_contains_draws, prop_constructor_rejects_bad, prop_wiring_run_clips,
        prop_wiring_clip_plan, prop_wiring_write_scenario_x_mode, prop_wiring_rejects_long_clips, prop_distribution, prop_ruling_cut_in, prop_ruling_lead_never_overrun, prop_ruling_runner_arrival,
    ]
    defects = [
        (defect_k1_cut_in_low_max_traffic, "K1"), (defect_k2_session_exhaustion, "K2"), (defect_k3_duration_outside_requested, "K3"),
        (prop_validate_junk_never_raises, "K4a validate(junk leaf) raises"), (prop_validate_container_junk_never_raises, "K4c validate(junk container) raises"),
        (defect_k15_schema_bool, "K15"), (defect_k16_cross_speed1_ignored, "K16"), (defect_k4_validate_raises, "K4b validate(actors=[None]) raises"),
        (defect_k5_non_integer_counts, "K5"), (prop_validate_integers_only, "K5b non-integer traffic/spawn_seed"),
        (prop_validate_unquantised, "K5c off-grid tod/duration"), (defect_k6_registry_add_atomicity, "K6"),
        (defect_k7_registry_load_accepts_garbage, "K7"), (defect_k9_coverage_total_unreachable, "K9"),
        (defect_k10_maps_string_and_duplicates, "K10"), (defect_k11_hash_int_float, "K11"), (defect_k12_ctor_overflow, "K12"),
        (defect_k13_index_alias, "K13"), (prop_actor_track_nan_time, "K14 actor_track(NaN) returns a number"),
    ]
    for p in props:
        run(p.__name__.replace("prop_", ""), p)
    for p, label in defects:
        run(f"{label} :: {p.__name__}", p, defect=True)
    # MEASUREs (no verdict): numbers for the handoff
    g = sg.ScenarioGenerator(0, MAPS)
    n = 20000
    sc = [g.draw(i) for i in range(n)]
    rl = [abs(s["actors"][0]["trigger_t_s"] + s["actors"][0]["maneuver_s"] / 2 - sg.ego_arrival_time(s["ego"], s["actors"][0]["s0_m"])) for s in sc if s["family"] == "red_light_runner"]
    measure("red_light_runner |t_cross - t_ego_arrives| (ego speed profile, GVD limit 1.0 s)", f"n={len(rl)} max={max(rl):.2f}s p95={sorted(rl)[int(len(rl)*.95)]:.2f}s >2s: {sum(x > 2 for x in rl)}")
    ci = [s for s in sc if s["family"] == "cut_in"]
    behind = 0
    for s in ci:
        a, e = s["actors"][0], s["ego"]
        tm = a["trigger_t_s"] + a["maneuver_s"] / 2
        behind += (sg.actor_track(a, tm)[0] - e["speed0_mps"] * tm) < 0
    measure("cut_in car behind ego at mid-maneuver (ego holds speed0)", f"{behind}/{len(ci)} = {behind/len(ci):.3f}")
    nt = [s for s in sc if s["family"] == "normal_traffic"]
    over = sum((sg.actor_track(s["actors"][0], s["duration_s"])[0] - s["ego"]["speed0_mps"] * s["duration_s"]) < 0 for s in nt)
    measure("normal_traffic lead overrun by ego at clip end (ego holds speed0)", f"{over}/{len(nt)} = {over/len(nt):.3f}")

    n_pass = sum(1 for _, k in RESULTS if k == "PASS")
    n_fail = sum(1 for _, k in RESULTS if k == "FAIL")
    n_def = sum(1 for _, k in RESULTS if k == "DEFECT")
    total_ex = sum(COUNT.values())
    print(f"\ntest_scenario_gen_props: {n_pass} PASS, {n_fail} FAIL, {n_def} DEFECT (known, confirmed), {total_ex} examples/cases executed; strict={STRICT}")
    if n_fail or (STRICT and n_def):
        return 1
    print("test_scenario_gen_props: OK" if not n_def else "test_scenario_gen_props: OK (known defects listed above)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
