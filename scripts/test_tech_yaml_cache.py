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
