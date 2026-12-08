"""tech.yaml cache: read/parse once, reload only when (st_mtime_ns, st_size) changes.

Counts real file opens of tech.yaml made by the loader (python/sensors/tech.py) with a
sys.addaudithook (the "open" audit event), so it counts reads whichever API the loader uses
(Path.read_text, open, yaml). Opens made by the test itself (fixture writes, the independent
reference parse) are excluded by checking the call stack.

Fail-first: on origin/main, load_tech_config / ExtraSensors.poll re-read + re-parse tech.yaml on
every call, so the read-count asserts fail. With the cache they pass.

Run: python scripts/test_tech_yaml_cache.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_OPENED: list[str] = []
_LOADER_SUFFIX = "/python/sensors/tech.py"


def _audit(event: str, args: tuple) -> None:
    if event == "open" and args:
        f = args[0]
        if isinstance(f, (str, bytes, os.PathLike)):
            s = os.fsdecode(f)
            if s.replace("\\", "/").endswith("tech.yaml"):
                if any(fr.filename.replace("\\", "/").endswith(_LOADER_SUFFIX)
                       for fr in traceback.extract_stack()):
                    _OPENED.append(s)


sys.addaudithook(_audit)

from python.sensors import tech  # noqa: E402
from python.sensors.extras import ExtraSensors, nav_hint_from_bundle, ref_ll  # noqa: E402
from python.sensors.tech import load_tech_config  # noqa: E402

BASE = """host: localhost
port: 25252
gps:
  ref_lat: 53.0793
  ref_lon: 8.8017
nav:
  pin_lat: ~
"""


def _reference_parse(p: Path) -> dict:
    """Independent re-implementation of origin/main load_tech_config (no cache)."""
    import yaml

    data = {}
    try:
        if p.is_file():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    return data


def _clear_cache() -> None:
    """Drop the module cache if this build has one (origin/main has none)."""
    c = getattr(tech, "_TECH_CONFIG_CACHE", None)
    if isinstance(c, dict):
        c.clear()


class _TechYaml:
    def __init__(self, text: str | None = BASE) -> None:
        self.dir = Path(tempfile.mkdtemp(prefix="gvd_techyaml_"))
        self.p = self.dir / "tech.yaml"
        if text is not None:
            self.p.write_text(text, encoding="utf-8")

    def close(self) -> None:
        os.chmod(self.dir, 0o755)
        shutil.rmtree(self.dir, ignore_errors=True)


def _count(fn, n: int) -> tuple[int, list]:
    _OPENED.clear()
    outs = [fn() for _ in range(n)]
    return len(_OPENED), outs


def test_reads_once_over_n_calls_when_unchanged() -> None:
    _clear_cache()
    t = _TechYaml()
    try:
        n = 50
        reads, outs = _count(lambda: load_tech_config(t.p), n)
        assert all(o == outs[0] for o in outs)
        assert reads == 1, f"load_tech_config: {reads} tech.yaml reads in {n} calls (want 1)"
    finally:
        t.close()


def test_extras_poll_reads_once_over_n_ticks() -> None:
    """The live hot path: ExtraSensors.poll -> ref_ll() -> load_tech_config() (default config/tech.yaml)."""
    _clear_cache()
    ex = ExtraSensors()
    n = 30
    reads, _ = _count(ex.poll, n)
    assert reads == 1, f"ExtraSensors.poll: {reads} tech.yaml reads in {n} ticks (want 1)"


def test_reload_after_real_change() -> None:
    _clear_cache()
    t = _TechYaml()
    try:
        _OPENED.clear()
        assert ref_ll(load_tech_config(t.p)) == (53.0793, 8.8017)
        for _ in range(10):
            load_tech_config(t.p)
        assert len(_OPENED) == 1, f"initial load + 10 calls: {len(_OPENED)} loader reads (want 1)"
        # real change: content + size + mtime
        t.p.write_text(BASE.replace("53.0793", "40.0") + "extra_key: 1\n", encoding="utf-8")
        cfg = load_tech_config(t.p)
        assert cfg["gps"]["ref_lat"] == 40.0, cfg["gps"]
        assert len(_OPENED) == 2, f"after change: {len(_OPENED)} reads (want 2)"
        for _ in range(10):
            load_tech_config(t.p)
        assert len(_OPENED) == 2, f"after change + 10 calls: {len(_OPENED)} reads (want 2)"
    finally:
        t.close()


def test_same_mtime_edit_with_size_change_reloads() -> None:
    """Skeptic's case: edit content, change size, restore the old mtime with os.utime(ns=...)."""
    _clear_cache()
    t = _TechYaml()
    try:
        before = t.p.stat()
        assert load_tech_config(t.p)["gps"]["ref_lat"] == 53.0793
        t.p.write_text(BASE.replace("  ref_lon: 8.8017\n", "  ref_lon: 8.8017\n  ref_alt: 12.0\n"), encoding="utf-8")
        os.utime(t.p, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = t.p.stat()
        assert after.st_mtime_ns == before.st_mtime_ns, "test setup: mtime not restored"
        assert after.st_size != before.st_size, "test setup: size did not change"
        _OPENED.clear()
        cfg = load_tech_config(t.p)
        assert cfg["gps"].get("ref_alt") == 12.0, f"stale config after same-mtime edit: {cfg['gps']}"
        assert len(_OPENED) == 1, len(_OPENED)
    finally:
        t.close()


def test_returned_dict_is_fresh_caller_mutation_does_not_leak() -> None:
    _clear_cache()
    t = _TechYaml()
    try:
        a = load_tech_config(t.p)
        a["host"] = "mutated"
        a["gps"]["ref_lat"] = -1.0
        b = load_tech_config(t.p)
        assert b is not a
        assert b["host"] == "localhost", b["host"]
        assert b["gps"]["ref_lat"] == 53.0793, b["gps"]
        assert b == _reference_parse(t.p)
    finally:
        t.close()


def test_missing_file_matches_reference() -> None:
    _clear_cache()
    t = _TechYaml(text=None)
    try:
        assert not t.p.exists()
        _OPENED.clear()
        for _ in range(5):
            assert load_tech_config(t.p) == {} == _reference_parse(t.p)
        assert len(_OPENED) == 0, len(_OPENED)
        # file appears later -> picked up
        t.p.write_text(BASE, encoding="utf-8")
        assert load_tech_config(t.p) == _reference_parse(t.p)
        assert load_tech_config(t.p)["port"] == 25252
        # file deleted again -> {} again (no stale cached config)
        t.p.unlink()
        assert load_tech_config(t.p) == {}
    finally:
        t.close()


def test_bad_yaml_and_non_dict_match_reference() -> None:
    _clear_cache()
    for text in ("gps: [unclosed\n  : :\n", "- a\n- b\n", "", "just a string\n"):
        t = _TechYaml(text=text)
        try:
            got = load_tech_config(t.p)
            assert got == _reference_parse(t.p) == {}, (text, got)
            assert load_tech_config(t.p) == {}
        finally:
            t.close()


def test_unreadable_file_matches_reference() -> None:
    _clear_cache()
    if os.geteuid() == 0:
        print("  (root: chmod 000 is still readable, skipped)")
        return
    t = _TechYaml()
    try:
        # warm the cache with a good read first, then make it unreadable (mtime/size unchanged)
        assert load_tech_config(t.p)["port"] == 25252
        os.chmod(t.p, 0)
        assert load_tech_config(t.p) == {} == _reference_parse(t.p)
        assert load_tech_config(t.p) == {}
        os.chmod(t.p, 0o644)
        # readable again; content unchanged so mtime/size unchanged -> still the parsed config
        assert load_tech_config(t.p) == _reference_parse(t.p)
    finally:
        t.close()


def test_default_path_matches_repo_file_and_ref_ll() -> None:
    repo = ROOT / "config" / "tech.yaml"
    _clear_cache()
    _OPENED.clear()
    cfg = load_tech_config()
    for _ in range(20):
        ref_ll()
        load_tech_config()
    n_default = len(_OPENED)
    assert cfg == _reference_parse(repo)
    assert ref_ll() == ref_ll(cfg) == ref_ll(_reference_parse(repo))
    from python.sensors.extras import GpsFix, SensorBundle

    b = SensorBundle()
    b.gps = GpsFix(lat=53.0, lon=8.8, source="lua_pose", ok=True)
    for _ in range(10):
        nav_hint_from_bundle(b)
    assert nav_hint_from_bundle(b) == nav_hint_from_bundle(b, tech_cfg=_reference_parse(repo))
    print(f"     default config/tech.yaml: {len(_OPENED)} opens over 1 load + 20 ref_ll + 20 load + 11 nav_hint")
    assert len(_OPENED) == 1, f"default config/tech.yaml: {len(_OPENED)} opens (want 1)"


# ---------------------------------------------------------------------------------------------
# Skeptic REWORK on d5278c6 (verdict_d5278c6.md, Fix list 1-4 + 6). Each test below targets one
# skeptic mutant of python/sensors/tech.py (/workspace/skeptic/techyaml/mutants/).
# ---------------------------------------------------------------------------------------------

SAME_LEN_A = "gps:\n  ref_lat: 53.0793\n  ref_lon: 8.8017\n"
SAME_LEN_B = "gps:\n  ref_lat: 41.0000\n  ref_lon: 8.8017\n"
BAD_YAML = "gps: [unclosed\n  : :\n"
LIST_YAML = "- a\n- b\n"
WITH_LIST = BASE + "origin_offset: [1.0, 2.0, 3.0]\n"


def _lat(v: dict):
    g = v.get("gps") if isinstance(v, dict) else None
    return g.get("ref_lat") if isinstance(g, dict) else None


def _entry(p: Path):
    """Cache entry (key, data) for p, or None (origin/main has no cache)."""
    c = getattr(tech, "_TECH_CONFIG_CACHE", None)
    if not isinstance(c, dict):
        return None
    return c.get(os.path.abspath(p))


def test_warm_then_invalid_yaml_returns_empty_not_stale_last_good() -> None:
    """Fix 1 (m5 stale-last-good): warm the cache with good YAML, edit to invalid YAML (key moves),
    the read must return {} as on main, twice; bad -> good recovers; good -> list YAML -> {}."""
    _clear_cache()
    t = _TechYaml()
    try:
        assert _lat(load_tech_config(t.p)) == 53.0793
        assert _lat(load_tech_config(t.p)) == 53.0793  # warm hit
        before = t.p.stat()
        t.p.write_text(BAD_YAML, encoding="utf-8")
        os.utime(t.p, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        for i in range(2):
            got = load_tech_config(t.p)
            assert got == {} == _reference_parse(t.p), f"bad yaml after good (call {i + 1}): expected {{}}, got {got}"
        assert _entry(t.p) is None, f"invalid file left a cache entry: {_entry(t.p)}"
        # bad -> good recovers
        t.p.write_text(BASE, encoding="utf-8")
        os.utime(t.p, ns=(before.st_atime_ns, before.st_mtime_ns + 4_000_000_000))
        assert load_tech_config(t.p) == _reference_parse(t.p) and _lat(load_tech_config(t.p)) == 53.0793
        # good -> list (non-dict) YAML -> {}
        t.p.write_text(LIST_YAML, encoding="utf-8")
        os.utime(t.p, ns=(before.st_atime_ns, before.st_mtime_ns + 6_000_000_000))
        got = load_tech_config(t.p)
        assert got == {} == _reference_parse(t.p), f"list yaml after good: {got}"
        got = load_tech_config(t.p)
        assert got == {}, f"list yaml after good (2nd call): {got}"
    finally:
        t.close()


def test_same_size_edit_with_new_mtime_reloads() -> None:
    """Fix 2 (m2 size-only key): same-length edit, mtime moved forward; mtime alone must trigger reload."""
    assert len(SAME_LEN_A) == len(SAME_LEN_B)
    _clear_cache()
    t = _TechYaml(text=SAME_LEN_A)
    try:
        assert _lat(load_tech_config(t.p)) == 53.0793
        assert _lat(load_tech_config(t.p)) == 53.0793  # warm hit
        before = t.p.stat()
        t.p.write_text(SAME_LEN_B, encoding="utf-8")
        os.utime(t.p, ns=(before.st_atime_ns, before.st_mtime_ns + 3_000_000_000))
        after = t.p.stat()
        assert after.st_size == before.st_size, "test setup: size changed"
        assert after.st_mtime_ns != before.st_mtime_ns, "test setup: mtime did not change"
        _OPENED.clear()
        got = load_tech_config(t.p)
        assert _lat(got) == 41.0, f"stale config after same-size edit with new mtime: {got.get('gps')}"
        assert got == _reference_parse(t.p)
        assert len(_OPENED) == 1, f"same-size edit: {len(_OPENED)} loader reads (want 1)"
    finally:
        t.close()


def test_cache_hit_returns_deepcopy() -> None:
    """Fix 3 (m7 no deepcopy on hit): mutate the result of a HIT (nested dict + list); next hit pristine."""
    _clear_cache()
    t = _TechYaml(text=WITH_LIST)
    try:
        miss = load_tech_config(t.p)  # miss: fills the cache
        hit1 = load_tech_config(t.p)  # hit
        assert hit1 is not miss
        hit1["host"] = "mutated-on-hit"
        hit1["gps"]["ref_lat"] = -1.0
        hit1["origin_offset"].append(9.0)
        hit1["origin_offset"][0] = 99.0
        hit2 = load_tech_config(t.p)  # hit
        assert hit2 is not hit1, "cache hit returned the same dict object as the previous hit"
        assert hit2["host"] == "localhost", hit2["host"]
        assert hit2["gps"]["ref_lat"] == 53.0793, hit2["gps"]
        assert hit2["origin_offset"] == [1.0, 2.0, 3.0], hit2["origin_offset"]
        assert hit2 == _reference_parse(t.p)
    finally:
        t.close()


def test_cold_unreadable_then_readable_recovers() -> None:
    """Fix 4 (m8 cache errors): chmod 000 before the first load, then 644. mtime/size unchanged (ctime
    moves), so a cached error {} would be served forever. Must return the parsed config after restore."""
    _clear_cache()
    if os.geteuid() == 0:
        print("  (root: chmod 000 is still readable, skipped)")
        return
    t = _TechYaml()
    try:
        st0 = t.p.stat()
        os.chmod(t.p, 0)
        assert load_tech_config(t.p) == {} == _reference_parse(t.p)
        assert load_tech_config(t.p) == {}
        os.chmod(t.p, 0o644)
        st1 = t.p.stat()
        assert (st1.st_mtime_ns, st1.st_size) == (st0.st_mtime_ns, st0.st_size), "test setup: mtime/size moved"
        got = load_tech_config(t.p)
        assert got == _reference_parse(t.p) and got.get("port") == 25252, f"stale {{}} after cold-unreadable -> readable: {got}"
        assert load_tech_config(t.p) == _reference_parse(t.p)
    finally:
        t.close()


def _restore_cache_hooks(orig_lock, orig_key) -> None:
    if orig_lock is not None:
        tech._TECH_CONFIG_CACHE_LOCK = orig_lock
    if orig_key is not None:
        tech._tech_config_reload_key = orig_key


class _TrackedLock:
    """Wraps the cache lock and records whether it is held by the calling thread (depth > 0).
    The loader uses it only as ``with _TECH_CONFIG_CACHE_LOCK:``."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self._depth = 0

    @property
    def held(self) -> bool:
        return self._depth > 0

    def __enter__(self):
        self._inner.acquire()
        self._depth += 1
        return self

    def __exit__(self, *exc) -> None:
        self._depth -= 1
        self._inner.release()


def test_restat_before_store_drops_entry_changed_during_read() -> None:
    """Fix 5/6 (m9 no re-stat before store): deterministic mid-read change. Wrap yaml.safe_load so the
    file is edited right AFTER the read returns and BEFORE the store. The re-stat before the store must
    see the new (mtime_ns, size) and not cache the copy read under the old key. Then restore the file's
    original mtime: the next call must return the current file content, not the old copy.
    The mid-read edit is injected by wrapping yaml.safe_load (called inside the read, before the store),
    so the test also runs against origin/main, which has no _read_tech_config."""
    assert len(SAME_LEN_A) == len(SAME_LEN_B)
    import yaml

    _clear_cache()
    t = _TechYaml(text=SAME_LEN_A)
    orig_load = yaml.safe_load
    fired = []
    orig_lock = getattr(tech, "_TECH_CONFIG_CACHE_LOCK", None)
    orig_key = getattr(tech, "_tech_config_reload_key", None)
    has_cache = orig_lock is not None and orig_key is not None
    lock = _TrackedLock(orig_lock) if has_cache else None
    restat_calls: list[bool] = []  # lock held? for each reload-key call made after the parse

    def keyed(cfg_path: Path):
        if fired:
            restat_calls.append(lock.held)
        return orig_key(cfg_path)

    try:
        st0 = t.p.stat()

        def safe_load_then_edit(stream, *a, **k):
            res = orig_load(stream, *a, **k)
            if not fired:
                fired.append(True)
                # same-length edit to B, mtime moved: the key at store time differs from the pre-read key K0,
                # while the data just parsed is the OLD content A.
                t.p.write_text(SAME_LEN_B, encoding="utf-8")
                os.utime(t.p, ns=(st0.st_atime_ns, st0.st_mtime_ns + 5_000_000_000))
            return res

        yaml.safe_load = safe_load_then_edit
        if has_cache:
            tech._TECH_CONFIG_CACHE_LOCK = lock
            tech._tech_config_reload_key = keyed
        try:
            miss = load_tech_config(t.p)
        finally:
            yaml.safe_load = orig_load
            _restore_cache_hooks(orig_lock, orig_key)
        assert fired, "test setup: yaml.safe_load wrapper never ran"
        assert _lat(miss) == 53.0793, miss  # this call read A (before the edit)
        ent = _entry(t.p)
        cur_key = tech._tech_config_reload_key(t.p) if hasattr(tech, "_tech_config_reload_key") else None
        assert ent is None or (ent[0] == cur_key and ent[1] == _reference_parse(t.p)), \
            f"stale entry cached after mid-read change: entry_key={ent[0]} current_key={cur_key} entry_lat={_lat(ent[1])}"
        # back to the original mtime: key == K0 again; content is B
        os.utime(t.p, ns=(st0.st_atime_ns, st0.st_mtime_ns))
        assert t.p.read_text(encoding="utf-8") == SAME_LEN_B
        got = load_tech_config(t.p)
        assert _lat(got) == 41.0 == _lat(_reference_parse(t.p)), \
            f"stale copy from before the mid-read change served: lat={_lat(got)} (file has 41.0)"
        if has_cache:
            assert restat_calls, "no re-stat of the reload key between the read and the store"
            assert all(restat_calls), f"re-stat before store ran outside the cache lock: held={restat_calls}"
        else:
            print("  (origin/main: no cache, re-stat/lock pin not applicable)")
    finally:
        yaml.safe_load = orig_load
        _restore_cache_hooks(orig_lock, orig_key)
        t.close()


def main() -> None:
    tests = [
        test_reads_once_over_n_calls_when_unchanged,
        test_extras_poll_reads_once_over_n_ticks,
        test_reload_after_real_change,
        test_same_mtime_edit_with_size_change_reloads,
        test_returned_dict_is_fresh_caller_mutation_does_not_leak,
        test_missing_file_matches_reference,
        test_bad_yaml_and_non_dict_match_reference,
        test_unreadable_file_matches_reference,
        test_default_path_matches_repo_file_and_ref_ll,
        test_warm_then_invalid_yaml_returns_empty_not_stale_last_good,
        test_same_size_edit_with_new_mtime_reloads,
        test_cache_hit_returns_deepcopy,
        test_cold_unreadable_then_readable_recovers,
        test_restat_before_store_drops_entry_changed_during_read,
    ]
    failed = 0
    for fn in tests:
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
        else:
            print(f"ok   {fn.__name__}")
    print(f"test_tech_yaml_cache: {len(tests) - failed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)
    print("test_tech_yaml_cache: OK")


if __name__ == "__main__":
    main()
