#!/usr/bin/env python3
"""Offline CPU checks for #143: ``atomic_write_json`` on the supervisor tick.

The supervisor tick writes gvd_cmd.json / gvd_state.json / gvd_sensors.json through
``python.runtime.state_io.atomic_write_json`` (and gvd_engage.json is written by both the
supervisor and the mod side). Heartbeat period P = 66.7 ms.

Invariants:
A1  Round-trip: a True return means the target parses back to exactly the payload.
A2  No torn reads, one writer: concurrent readers only ever see a complete JSON document
    that is one of the payloads written (never empty, partial, or invalid).
A3  No torn reads, two writer processes on the same target (gvd_engage.json case).
A4  Bounded time: under persistent PermissionError / OSError the call returns within
    ATOMIC_WRITE_BUDGET_S plus at most one attempt's own latency, and never sleeps after
    its last attempt.
A5  No exception escapes into the tick on an OS failure (mkdir, write, replace, ENOSPC);
    it returns False instead.
A6  Old-or-new: a failed write leaves the previous target content byte-identical.
A7  No leaked temp files after any return (success or failure).
A8  Windows reader-holds-file case still lands: a couple of transient PermissionErrors
    are retried and the write succeeds.
"""
from __future__ import annotations

import errno
import json
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep (hypothesis, pinned in requirements.txt)
    given = None

import python.runtime.state_io as S  # noqa: E402
from python.runtime.state_io import atomic_write_json  # noqa: E402

HEARTBEAT_P_S = 1.0 / 15.0
# Only the single wall-clock smoke test uses real time; it checks "returns, no hang", not ms.
WALLCLOCK_SMOKE_S = 0.5


class FakeClock:
    """Deterministic stand-in for state_io's ``time`` module (#143 Skeptic Minor: wall-clock
    bounds flake under load). monotonic() only advances by sleep() and injected per-attempt
    latency, so the A4 bounds are exact, not scheduler-dependent."""

    def __init__(self, real) -> None:
        self._real = real
        self.now = 1000.0
        self.sleeps: list[tuple[float, float]] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        assert s >= 0, f"negative sleep {s}"
        self.sleeps.append((self.now, s))
        self.now += s

    def advance(self, s: float) -> None:
        self.now += s

    def __getattr__(self, name):  # time.time() etc. stay real
        return getattr(self._real, name)


def _budget() -> float:
    return float(getattr(S, "ATOMIC_WRITE_BUDGET_S", 0.010))


@contextmanager
def _faults(*, replace_fail: int = 0, write_fail: int = 0, exc: type = PermissionError,
            latency_s: float = 0.0, err: int | None = None):
    """Patch os.replace / Path.write_text: each attempt costs latency_s; first N raise."""
    real_replace, real_write = os.replace, Path.write_text
    calls = {"replace": 0, "write": 0, "sleep": []}
    real_time = S.time
    clock = FakeClock(real_time)
    calls["clock"] = clock

    def mk(e):
        return e(err, os.strerror(err)) if err is not None else e("injected")

    def fake_write(self, *a, **kw):
        calls["write"] += 1
        if latency_s:
            clock.advance(latency_s)
        if calls["write"] <= write_fail:
            real_write(self, "{\"partial\": ", encoding="utf-8")  # half-written tmp
            raise mk(exc)
        return real_write(self, *a, **kw)

    def fake_replace(src, dst, *a, **kw):
        calls["replace"] += 1
        if calls["replace"] <= replace_fail:
            raise mk(exc)
        return real_replace(src, dst, *a, **kw)

    calls["sleep"] = clock.sleeps
    os.replace, Path.write_text = fake_replace, fake_write
    S.time = clock  # state_io's module-level `time` only; the real module is untouched
    try:
        yield calls
    finally:
        os.replace, Path.write_text = real_replace, real_write
        S.time = real_time


def _leftovers(d: Path, target: Path) -> list[str]:
    return sorted(x.name for x in d.iterdir() if x.name != target.name)


def check_bounded_time_persistent_failure() -> None:
    """A4/A5/A6/A7 under a reader that never lets go (Windows) and a full disk."""
    for exc, err, kind in ((PermissionError, None, "replace"), (OSError, errno.ENOSPC, "write")):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gvd_cmd.json"
            p.write_text('{"old": 1}', encoding="utf-8")
            kw = {"replace_fail": 10**6} if kind == "replace" else {"write_fail": 10**6}
            with _faults(exc=exc, err=err, **kw) as calls:
                t0 = calls["clock"].monotonic()
                ok = atomic_write_json(p, {"new": 2})
                dt = calls["clock"].monotonic() - t0
            assert ok is False, (exc, ok)
            assert dt <= _budget() + 1e-9, f"A4 {exc.__name__}: {dt*1e3:.1f} ms > budget {_budget()*1e3:.0f} ms"
            end = t0 + dt
            if calls["sleep"]:
                last_t, last_s = calls["sleep"][-1]
                attempts = calls[kind]
                # A4: no trailing sleep: the last action before returning is an attempt.
                assert attempts >= len(calls["sleep"]) + 1, f"A4 trailing sleep: {attempts} attempts, {len(calls['sleep'])} sleeps"
                assert last_t + last_s <= t0 + _budget() + 1e-9, "A4 slept past the deadline"
                assert sum(x for _, x in calls["sleep"]) <= _budget() + 1e-9, "A4 total sleep over budget"
            assert p.read_text(encoding="utf-8") == '{"old": 1}', "A6 old content lost"
            assert _leftovers(Path(td), p) == [], f"A7 leaked {_leftovers(Path(td), p)}"
            del end
    print("check_bounded_time_persistent_failure: OK")


def check_slow_fs_bound() -> None:
    """A4: with every attempt stalling 20 ms and failing, at most budget + one attempt."""
    lat = 0.020
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gvd_state.json"
        with _faults(replace_fail=10**6, latency_s=lat) as calls:
            t0 = calls["clock"].monotonic()
            ok = atomic_write_json(p, {"x": 1})
            dt = calls["clock"].monotonic() - t0
        assert ok is False
        assert calls["write"] == 1 and calls["sleep"] == [], "A4 slow fs: retried/slept past the deadline"
        assert dt <= _budget() + lat + 1e-9, f"A4 slow fs: {dt*1e3:.1f} ms > {(_budget()+lat)*1e3:.0f} ms"
        assert _leftovers(Path(td), p) == [], f"A7 leaked {_leftovers(Path(td), p)}"
    print("check_slow_fs_bound: OK")


def check_three_writes_fit_heartbeat() -> None:
    """A4 at tick level: cmd + state + sensors all failing still fits inside P."""
    with tempfile.TemporaryDirectory() as td:
        names = ("gvd_cmd.json", "gvd_state.json", "gvd_sensors.json")
        with _faults(replace_fail=10**6, latency_s=0.001) as calls:
            t0 = calls["clock"].monotonic()
            for n in names:
                atomic_write_json(Path(td) / n, {"n": n})
            dt = calls["clock"].monotonic() - t0
        assert dt <= 3 * (_budget() + 0.001) + 1e-9 and dt < HEARTBEAT_P_S, f"A4 tick: 3 failing writes took {dt*1e3:.1f} ms >= P {HEARTBEAT_P_S*1e3:.1f} ms"
    print("check_three_writes_fit_heartbeat: OK")


def check_no_exception_escapes() -> None:
    """A5: OS errors anywhere (incl. mkdir of the parent) return False, never raise."""
    with tempfile.TemporaryDirectory() as td:
        blocker = Path(td) / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")
        try:
            ok = atomic_write_json(blocker / "gvd_cmd.json", {"a": 1})
        except OSError as e:
            raise AssertionError(f"A5 escaped: {type(e).__name__}: {e}") from None
        assert ok is False
    print("check_no_exception_escapes: OK")


def check_transient_permission_lands() -> None:
    """A8: two PermissionErrors (Lua mid-read) are retried and the write lands."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gvd_cmd.json"
        with _faults(replace_fail=2):
            ok = atomic_write_json(p, {"seq": 5})
        assert ok is True and json.loads(p.read_text(encoding="utf-8")) == {"seq": 5}
        assert _leftovers(Path(td), p) == []
    print("check_transient_permission_lands: OK")


def check_concurrent_readers_one_writer() -> None:
    """A2: readers polling while one writer rewrites never see a torn document."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gvd_cmd.json"
        atomic_write_json(p, {"seq": -1, "pad": ""})
        stop = threading.Event()
        bad: list[str] = []
        seen = [0]

        def reader():
            while not stop.is_set():
                try:
                    txt = p.read_text(encoding="utf-8")
                except FileNotFoundError:
                    bad.append("missing")
                    continue
                try:
                    d = json.loads(txt)
                    assert d["seq"] < 0 or d["pad"] == "x" * (d["seq"] % 997)
                    seen[0] += 1
                except Exception:
                    bad.append(repr(txt[:60]))

        ts = [threading.Thread(target=reader) for _ in range(3)]
        for t in ts:
            t.start()
        for i in range(1500):
            atomic_write_json(p, {"seq": i, "pad": "x" * (i % 997)}, indent=None)
        stop.set()
        for t in ts:
            t.join()
        assert not bad, f"A2 torn reads: {len(bad)} e.g. {bad[:3]}"
        assert seen[0] > 0
    print(f"check_concurrent_readers_one_writer: OK ({seen[0]} reads)")


def _writer_proc(path: str, tag: int, n: int) -> None:
    sys.path.insert(0, str(ROOT))
    from python.runtime.state_io import atomic_write_json as w
    for i in range(n):
        w(Path(path), {"tag": tag, "i": i, "pad": "y" * (200 + (i * 37 + tag * 101) % 3000)}, indent=None)


def check_two_writer_processes() -> None:
    """A3: supervisor + mod-side writer on one target (gvd_engage.json) never tear."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gvd_engage.json"
        atomic_write_json(p, {"tag": 0, "i": -1, "pad": "y" * 200})
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=_writer_proc, args=(str(p), t, 800)) for t in (1, 2)]
        for pr in procs:
            pr.start()
        bad: list[str] = []
        reads = 0
        while any(pr.is_alive() for pr in procs):
            try:
                txt = p.read_text(encoding="utf-8")
            except FileNotFoundError:
                bad.append("missing")
                continue
            try:
                d = json.loads(txt)
                assert len(d["pad"]) == 200 + (d["i"] * 37 + d["tag"] * 101) % 3000 if d["i"] >= 0 else True
                reads += 1
            except Exception:
                bad.append(repr(txt[:40]) + f"...len={len(txt)}")
        for pr in procs:
            pr.join()
        assert not bad, f"A3 torn reads with 2 writers: {len(bad)}/{len(bad)+reads} e.g. {bad[:3]}"
        left = _leftovers(Path(td), p)
        assert left == [], f"A7 leaked after 2 writers: {left}"
    print(f"check_two_writer_processes: OK ({reads} reads)")


def check_attempt_count_and_no_trailing_sleep() -> None:
    """A4: attempts=N failing -> N attempts, N-1 sleeps (no sleep after the last);
    attempts<=0 still makes one attempt (old contract)."""
    for attempts, want_tries in ((0, 1), (1, 1), (2, 2), (3, 3)):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gvd_cmd.json"
            with _faults(replace_fail=10**6) as calls:
                ok = atomic_write_json(p, {"a": 1}, attempts=attempts)
            assert ok is False
            assert calls["replace"] == want_tries, (attempts, calls["replace"])
            assert len(calls["sleep"]) == want_tries - 1, f"A4 trailing sleep: attempts={attempts} sleeps={len(calls['sleep'])}"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gvd_cmd.json"
            assert atomic_write_json(p, {"a": attempts}, attempts=attempts) is True
            assert json.loads(p.read_text(encoding="utf-8")) == {"a": attempts}
    print("check_attempt_count_and_no_trailing_sleep: OK")


def check_transient_oserror_lands() -> None:
    """A8: a transient non-permission OSError (e.g. ENOSPC blip, AV lock) is retried too."""
    for kind in ("replace", "write"):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gvd_sensors.json"
            kw = {"replace_fail": 1} if kind == "replace" else {"write_fail": 1}
            with _faults(exc=OSError, err=errno.ENOSPC, **kw):
                ok = atomic_write_json(p, {"k": kind})
            assert ok is True, f"A8 transient OSError on {kind} not retried"
            assert _leftovers(Path(td), p) == []
    print("check_transient_oserror_lands: OK")


def check_two_writer_threads() -> None:
    """A3 in one process: two threads writing one target never tear (per-thread tmp)."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gvd_engage.json"
        atomic_write_json(p, {"tag": 0, "i": -1, "pad": ""})
        bad: list[str] = []

        def w(tag: int) -> None:
            for i in range(1500):
                atomic_write_json(p, {"tag": tag, "i": i, "pad": "z" * (100 + (i * 53 + tag) % 2500)}, indent=None)

        ts = [threading.Thread(target=w, args=(t,)) for t in (1, 2)]
        for t in ts:
            t.start()
        while any(t.is_alive() for t in ts):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                assert d["i"] < 0 or len(d["pad"]) == 100 + (d["i"] * 53 + d["tag"]) % 2500
            except Exception as e:  # FileNotFoundError, JSONDecodeError, wrong body
                bad.append(type(e).__name__)
        for t in ts:
            t.join()
        assert not bad, f"A3 torn reads with 2 writer threads: {len(bad)} e.g. {bad[:3]}"
        assert _leftovers(Path(td), p) == [], _leftovers(Path(td), p)
    print("check_two_writer_threads: OK")


def _build_props():
    if given is None:
        return []
    json_leaf = st.none() | st.booleans() | st.integers(-2**31, 2**31) | st.floats(allow_nan=False, allow_infinity=False) | st.text(max_size=40)
    payloads = st.recursive(json_leaf, lambda c: st.lists(c, max_size=5) | st.dictionaries(st.text(max_size=10), c, max_size=5), max_leaves=30)

    @settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(payload=payloads, indent=st.sampled_from([None, 2]), fails=st.integers(0, 2))
    def prop_round_trip_and_transient_retry(payload, indent, fails):
        """A1/A7/A8."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gvd_state.json"
            with _faults(replace_fail=fails):
                ok = atomic_write_json(p, payload, indent=indent)
            assert ok is True
            assert json.loads(p.read_text(encoding="utf-8")) == payload
            assert _leftovers(Path(td), p) == []

    @settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
    @given(fails=st.integers(0, 12), lat_ms=st.integers(0, 15),
           kind=st.sampled_from(["replace", "write"]),
           exc=st.sampled_from([PermissionError, OSError]),
           attempts=st.integers(1, 8))
    def prop_bounded_old_or_new(fails, lat_ms, kind, exc, attempts):
        """A4/A5/A6/A7 for any failure count, per-attempt latency, error kind and attempts."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "gvd_cmd.json"
            p.write_text('{"old": true}', encoding="utf-8")
            kw = {"replace_fail": fails} if kind == "replace" else {"write_fail": fails}
            with _faults(exc=exc, latency_s=lat_ms / 1000.0, **kw) as calls:
                t0 = calls["clock"].monotonic()
                ok = atomic_write_json(p, {"new": fails}, attempts=attempts)
                dt = calls["clock"].monotonic() - t0
            assert dt <= _budget() + lat_ms / 1000.0 + 1e-9, f"{dt*1e3:.3f} ms"
            assert len(calls["sleep"]) <= max(0, calls[kind] - 1), "A4 trailing sleep"
            assert sum(x for _, x in calls["sleep"]) <= _budget() + 1e-9, "A4 total sleep over budget"
            body = json.loads(p.read_text(encoding="utf-8"))
            assert body == ({"new": fails} if ok else {"old": True}), (ok, body)
            assert _leftovers(Path(td), p) == [], _leftovers(Path(td), p)

    return [prop_round_trip_and_transient_retry, prop_bounded_old_or_new]


PROPS = _build_props()


def _ci_requires_hypothesis() -> bool:
    def _on(name: str) -> bool:
        return os.environ.get(name, "").strip().lower() in {"1", "true", "yes"}
    return _on("CI") or _on("GITHUB_ACTIONS")


def _run_hypothesis_props_or_skip() -> None:
    if given is not None:
        for prop in PROPS:
            prop()
            print(f"{prop.__name__}: holds OK")
        return
    if _ci_requires_hypothesis():
        raise SystemExit("FAIL hypothesis_properties: hypothesis is not installed under CI "
                         "(CI must install requirements.txt, which pins hypothesis).")
    skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")


CHECKS = [
    check_bounded_time_persistent_failure,
    check_slow_fs_bound,
    check_three_writes_fit_heartbeat,
    check_no_exception_escapes,
    check_transient_permission_lands,
    check_concurrent_readers_one_writer,
    check_two_writer_processes,
    check_attempt_count_and_no_trailing_sleep,
    check_transient_oserror_lands,
    check_two_writer_threads,
]


def main() -> None:
    for c in CHECKS:
        c()
    _run_hypothesis_props_or_skip()
    print("test_atomic_write_props: OK")


if __name__ == "__main__":
    main()


# Pytest entrypoints (for mutmut 3.8.1)
def test_bounded_time_persistent_failure() -> None:
    check_bounded_time_persistent_failure()


def test_slow_fs_bound() -> None:
    check_slow_fs_bound()


def test_three_writes_fit_heartbeat() -> None:
    check_three_writes_fit_heartbeat()


def test_no_exception_escapes() -> None:
    check_no_exception_escapes()


def test_transient_permission_lands() -> None:
    check_transient_permission_lands()


def test_concurrent_readers_one_writer() -> None:
    check_concurrent_readers_one_writer()


def test_two_writer_processes() -> None:
    check_two_writer_processes()


def test_attempt_count_and_no_trailing_sleep() -> None:
    check_attempt_count_and_no_trailing_sleep()


def test_transient_oserror_lands() -> None:
    check_transient_oserror_lands()


def test_two_writer_threads() -> None:
    check_two_writer_threads()


def test_wallclock_smoke_no_hang() -> None:
    """Loose, real-clock smoke (non-precise): persistent PermissionError returns quickly."""
    real_replace = os.replace

    def deny(src, dst, *a, **kw):
        raise PermissionError("held")

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "gvd_cmd.json"
        os.replace = deny
        try:
            t0 = time.perf_counter()
            ok = atomic_write_json(p, {"a": 1})
            dt = time.perf_counter() - t0
        finally:
            os.replace = real_replace
        assert ok is False and dt < WALLCLOCK_SMOKE_S, f"{dt*1e3:.1f} ms"
        assert _leftovers(Path(td), p) == []


def test_hypothesis_props() -> None:
    _run_hypothesis_props_or_skip()
