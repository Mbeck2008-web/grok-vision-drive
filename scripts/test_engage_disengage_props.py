#!/usr/bin/env python3
"""Offline CPU checks for #143 rework (Skeptic 9.2, PR #285): forced disengage must land.

gvd_engage.json is held open and rewritten by Lua while the Alt+G latch is on. On Windows
that makes ``replace`` raise PermissionError, the exact case the 10 ms tick budget cuts
short. A dropped ``engaged:false`` must never be silent.

Rework 3 (CI hand-rule pin): actuate.py stays byte-identical to main. The pending retry
lives in ``state_io`` (actuate's writers already call ``atomic_write_json``), and the
readers production uses are ``python.control.engage_io`` (D5 checks nobody bypasses them).

Invariants:
D1  A forced disengage that cannot land right away is kept pending, and the engage readers
    (``engage_io.read_engage_flag``, ``engage_io.BotEngage.poll``) report OFF while it is
    pending. latch_on never comes back from the stale ``engaged:true`` file.
D2  The pending disengage is retried on every read and lands as soon as the file is free.
    After that, the file on disk says ``engaged:false``.
D3  A transient hold longer than the tick budget (15 ms) still lands inside the first call.
D4  A newer engage write supersedes a pending disengage only once it lands.
D5  No production module reads Alt+G / the bot latch through ``actuate`` directly.
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import python.control.actuate as act  # noqa: E402
import python.control.engage_io as eio  # noqa: E402
import python.runtime.state_io as _S  # noqa: E402

_REAL_REPLACE = Path.replace


@contextmanager
def bus(monkey_dir: Path):
    eng = monkey_dir / "gvd_engage.json"
    bot = monkey_dir / "gvd_bot_engage.json"
    old_e, old_b = act.engage_path, act.bot_engage_path
    act.engage_path = lambda: eng
    act.bot_engage_path = lambda: bot
    _S.reset_pending_disengage()
    try:
        yield eng, bot
    finally:
        act.engage_path, act.bot_engage_path = old_e, old_b
        _S.reset_pending_disengage()


@contextmanager
def held(target_name: str, *, fails: int | None = None, seconds: float | None = None):
    """Lua holds ``target_name``: replace onto it raises PermissionError."""
    state = {"left": fails, "until": None if seconds is None else _S.time.monotonic() + seconds, "on": True}

    def fake(self, dst):
        d = Path(dst)
        if state["on"] and d.name == target_name:
            if state["left"] is not None and state["left"] > 0:
                state["left"] -= 1
                raise PermissionError(13, "held by Lua", str(d))
            if state["until"] is not None and _S.time.monotonic() < state["until"]:
                raise PermissionError(13, "held by Lua", str(d))
            if state["left"] is None and state["until"] is None:
                raise PermissionError(13, "held by Lua", str(d))  # held until released
        return _REAL_REPLACE(self, dst)

    Path.replace = fake
    try:
        yield state
    finally:
        Path.replace = _REAL_REPLACE


class _FakeClock:
    """state_io's clock for D3: advances only by sleep(), so the hold vs budget is exact."""

    def __init__(self, real) -> None:
        self._real, self.now = real, 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s

    def __getattr__(self, name):
        return getattr(self._real, name)


@contextmanager
def fake_clock():
    real = _S.time
    _S.time = _FakeClock(real)
    try:
        yield _S.time
    finally:
        _S.time = real


def lua_latch_on(eng: Path) -> None:
    eng.write_text(json.dumps({"engaged": True, "mtime": time.time()}), encoding="utf-8")


def on_disk(p: Path) -> bool | None:
    try:
        return bool(json.loads(p.read_text(encoding="utf-8")).get("engaged"))
    except Exception:
        return None


def pending(name: str = "gvd_engage.json") -> bool:
    return _S.disengage_pending(name)


def landed_engage(engaged: bool, **kw) -> bool:
    """actuate.write_engage_flag returns None on main; the landed/dropped result is the pending flag."""
    assert act.write_engage_flag(engaged, **kw) is None
    return not pending()


def test_dropped_disengage_not_silent() -> None:
    """D1/D2: Lua holds the file through the whole disengage call and two more ticks."""
    with tempfile.TemporaryDirectory() as d, bus(Path(d)) as (eng, _bot):
        lua_latch_on(eng)
        assert eio.read_engage_flag() is True
        with held("gvd_engage.json") as st:
            assert landed_engage(False, disengage_reason="crash") is False, "drop must be surfaced"
            assert eio.read_engage_flag() is False, "latch_on came back from the stale engaged:true"
            assert eio.read_engage_flag() is False
            assert _S.atomic_write_json(eng, {"engaged": False, "mtime": time.time()}, indent=None) is False, \
                "a dropped engage-file write must return False"
            st["on"] = False
        assert eio.read_engage_flag() is False
        assert on_disk(eng) is False, "pending disengage never landed once the file was free"
        lua_latch_on(eng)  # a new human Alt+G after the disengage landed is honored again
        assert eio.read_engage_flag() is True, "pending disengage was never cleared after landing"
        assert landed_engage(False, disengage_reason="shutdown") is True


def test_hold_longer_than_tick_budget_lands() -> None:
    """D3: a 20 ms hold (2x the 10 ms tick budget) lands in the same call."""
    with tempfile.TemporaryDirectory() as d, bus(Path(d)) as (eng, _bot):
        lua_latch_on(eng)
        with fake_clock(), held("gvd_engage.json", seconds=0.020):
            assert landed_engage(False, disengage_reason="override") is True
        assert on_disk(eng) is False


def test_bot_clear_dropped_not_silent() -> None:
    """D1/D2 for gvd_bot_engage.json via BotEngage.clear()."""
    with tempfile.TemporaryDirectory() as d, bus(Path(d)) as (_eng, bot):
        be = eio.BotEngage()
        act.write_bot_engage(True)
        assert be.poll() is True
        with held("gvd_bot_engage.json") as st:
            be.clear()
            assert pending("gvd_bot_engage.json") is True, "dropped bot clear must be surfaced"
            assert be.poll() is False, "bot latch came back from the stale engaged:true"
            assert be.latched is False, "in-memory bot latch left on while the clear is pending"
            st["on"] = False
        assert be.poll() is False
        assert on_disk(bot) is False
        assert pending("gvd_bot_engage.json") is False


def test_bot_direct_clear_drops_in_memory_latch() -> None:
    """D1 for a direct ``write_bot_engage(False)`` (no ``clear()``): poll must also drop
    the in-memory latch while the write is pending, not only return False."""
    with tempfile.TemporaryDirectory() as d, bus(Path(d)) as (_eng, bot):
        be = eio.BotEngage()
        act.write_bot_engage(True)
        assert be.poll() is True and be.latched is True
        with held("gvd_bot_engage.json") as st:
            act.write_bot_engage(False)
            assert pending("gvd_bot_engage.json") is True
            assert be.poll() is False
            assert be.latched is False, "in-memory bot latch left on while the clear is pending"
            st["on"] = False
        assert be.poll() is False and be.latched is False
        assert on_disk(bot) is False


def test_engage_supersedes_pending_only_when_landed() -> None:
    """D4."""
    with tempfile.TemporaryDirectory() as d, bus(Path(d)) as (eng, _bot):
        lua_latch_on(eng)
        with held("gvd_engage.json"):
            act.write_engage_flag(False, disengage_reason="reverse")
            act.write_engage_flag(True)  # cannot land either
            assert pending() is True, "an engage that did not land dropped the pending disengage"
            assert eio.read_engage_flag() is False
        act.write_engage_flag(True)
        assert eio.read_engage_flag() is True


def test_hypothesis_disengage_eventually_lands() -> None:
    from hypothesis import given, settings, strategies as hs

    @settings(max_examples=40, deadline=None, derandomize=True)
    @given(fails=hs.integers(min_value=0, max_value=40), bot=hs.booleans())
    def prop(fails: int, bot: bool) -> None:
        with tempfile.TemporaryDirectory() as d, bus(Path(d)) as (eng, botp):
            name = "gvd_bot_engage.json" if bot else "gvd_engage.json"
            be = eio.BotEngage()
            if bot:
                act.write_bot_engage(True)
                assert be.poll() is True
            else:
                lua_latch_on(eng)
            with held(name, fails=fails):
                (be.clear() if bot else act.write_engage_flag(False, disengage_reason="crash"))
                for _ in range(fails + 2):
                    on = be.poll() if bot else eio.read_engage_flag()
                    assert on is False
                    if on_disk(botp if bot else eng) is False:
                        break
            assert on_disk(botp if bot else eng) is False

    prop()


def test_production_reads_engage_through_engage_io() -> None:
    """D5: actuate.read_engage_flag / actuate.BotEngage ignore a pending disengage (actuate.py
    is pinned to main), so no production module may read them directly."""
    import ast

    banned = {"read_engage_flag", "BotEngage"}
    hits: list[str] = []
    for f in sorted((ROOT / "python").rglob("*.py")):
        rel = f.relative_to(ROOT).as_posix()
        if rel in ("python/control/actuate.py", "python/control/engage_io.py"):
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or "").endswith("actuate"):
                hits += [f"{rel}:{node.lineno} import {a.name}" for a in node.names if a.name in banned]
            elif isinstance(node, ast.Attribute) and node.attr in banned:
                base = node.value
                name = base.id if isinstance(base, ast.Name) else getattr(base, "attr", "")
                if name in ("actuate", "act", "_act"):
                    hits.append(f"{rel}:{node.lineno} {name}.{node.attr}")
    assert not hits, f"bypasses engage_io (pending disengage ignored): {hits}"
    # and the wrappers really are the ones production imports
    import python.run_vision as rv  # noqa: F401  (import check only)

    assert rv.read_engage_flag is eio.read_engage_flag and rv.BotEngage is eio.BotEngage


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
