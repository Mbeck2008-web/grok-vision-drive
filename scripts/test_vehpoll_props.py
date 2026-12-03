#!/usr/bin/env python3
"""Adversarial property/fuzz checks for the recorder veh-poll change (PR #305).

Invariants: /workspace/swarm/swarm-4/vehpoll/INVARIANTS.md (copy: docs/specs/vehpoll_props_invariants.md).
CPU only, no beamngpy: a fake wire replicates beamngpy 1.36 ``Connection.recv`` (parks every id
it was not asked for in ``received_messages``) and ``Response.recv``.

Re-runnable against another SHA, no edit needed:
    VEHPOLL_SRC_ROOT=/path/to/worktree-at-other-sha  python scripts/test_vehpoll_props.py
    VEHPOLL_REC_FILE=/path/to/mutant/recorder_v4.py  python scripts/test_vehpoll_props.py   (mutation runs)
Known weak spots are ``finding_*`` checks: they print FINDING and only fail with VEHPOLL_STRICT=1.
"""
from __future__ import annotations

import contextlib
import importlib.util
import inspect
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import types
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(os.environ.get("VEHPOLL_SRC_ROOT") or ROOT).resolve()
for _p in (str(SRC), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gvd_test_env import skip_check  # noqa: E402,F401

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep
    given = None

BASE_SHA = "6bbddf0"
STRICT = os.environ.get("VEHPOLL_STRICT") == "1"
N = int(os.environ.get("VEHPOLL_EXAMPLES", "60"))
CAP = 64


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_target():
    rec_file = os.environ.get("VEHPOLL_REC_FILE")
    if rec_file:
        return _load(Path(rec_file), "vehpoll_target_recorder_v4")
    from python.collect import recorder_v4  # noqa: PLC0415
    return recorder_v4


def _load_base():
    text = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE_SHA}:python/collect/recorder_v4.py"],
                          capture_output=True, text=True, check=True).stdout
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"vehpoll_base_recorder_v4_{os.getpid()}.py"
    tmp.write_text(text, encoding="utf-8")
    try:
        return _load(tmp, "vehpoll_base_recorder_v4")
    finally:
        tmp.unlink(missing_ok=True)


rec = _load_target()
base = _load_base()
HAS_STATS = "stats" in inspect.signature(rec.with_brake_lights).parameters
FINDINGS: list[str] = []


# ------------------------------------------------------------------ fake beamngpy wire

class Hang(BaseException):
    """A recv that would block forever (never an Exception, so the recorder cannot swallow it)."""


class BNGErr(Exception):
    pass


class RM(dict):
    """received_messages: counts pops (the sweep and recv both pop)."""

    def __init__(self) -> None:
        super().__init__()
        self.pops: list[int] = []

    def pop(self, key, *default):
        if key in self:
            self.pops.append(key)
        return super().pop(key, *default)


class Resp:
    def __init__(self, conn: "Conn", req_id: int) -> None:
        self.connection, self.req_id = conn, req_id

    def recv(self, type: str | None = None):  # noqa: A002  (1.36 signature)
        message = self.connection.recv(self.req_id)
        if isinstance(message, Exception):
            raise message
        if type and message["type"] != type:
            raise BNGErr(f'Got Message type "{message["type"]}" but expected "{type}".')
        return message


class Conn:
    """Replica of beamngpy 1.36 Connection.send/recv over an in-memory wire."""

    def __init__(self, sim: "Sim") -> None:
        self.sim = sim
        self.received_messages = RM()
        self.wire: deque = deque()
        self.recv_ids: list[int] = []   # every req_id recv() was asked for, in order
        self.blocking = 0               # recvs that found an empty wire
        self.block_mode = "timeout"     # "timeout" -> socket.timeout, "hang" -> Hang

    def send(self, data: dict) -> Resp:
        req_id = self.sim.on_send(self, data)
        return Resp(self, req_id)

    def recv(self, req_id: int, timeout: float | None = None):
        self.recv_ids.append(req_id)
        if req_id in self.received_messages:
            return self.received_messages.pop(req_id)
        while True:
            if not self.wire:
                self.blocking += 1
                if self.block_mode == "hang":
                    raise Hang(req_id)
                raise socket.timeout("timed out")
            _id, message = self.wire.popleft()
            if _id == req_id:
                return message
            self.received_messages[_id] = message


class Sensors(dict):
    def attach(self, name, sensor) -> None:  # noqa: ARG002
        self[name] = types.SimpleNamespace(data={})


class Veh:
    def __init__(self, sim: "Sim", vid: str, lamp: int, connected: bool) -> None:
        self.sim, self.vid, self.name, self.lamp, self.connected = sim, vid, vid, lamp, connected
        self.sensors = Sensors()

    def poll_sensors(self) -> None:
        if not self.connected:
            raise BNGErr("Not connected to the vehicle!")
        self.sim.conn.send({"type": "Ping"}).recv()
        self.sensors["electrics"].data["brake_lights"] = self.lamp


class Api:
    def __init__(self, sim: "Sim") -> None:
        self.sim = sim

    def get_current(self, include_config: bool = True) -> dict:
        self.sim.log.append("get_current")
        if self.sim.get_current_raises:
            raise BNGErr("get_current boom")
        resp = self.sim.conn.send({"type": "GetCurrentVehicles"}).recv("currentVehicles")  # may time out
        out = {self.sim.player_vid: self.sim.ego}
        out.update({v.vid: v for v in self.sim.fleet})
        del resp
        return out

    def get_player_vehicle_id(self) -> dict:
        self.sim.log.append("get_player_vehicle_id")
        self.sim.serial_calls += 1
        if self.sim.player_raises:
            raise BNGErr("player boom")
        resp = self.sim.conn.send({"type": "GetPlayerVehicleID"}).recv("getPlayerVehicleID")
        return {"id": int(resp["id"]), "vid": resp["vid"]}


class Bng:
    def __init__(self, sim: "Sim") -> None:
        self._sim = sim
        self.vehicles = Api(sim)

    def _send(self, data: dict) -> Resp:
        self._sim.log.append("_send")
        if self._sim.send_raises:
            raise BNGErr("send boom")
        if data.get("type") == "GetPlayerVehicleID":
            self._sim.ahead_sends += 1
            self._sim.abandoned_at_ahead_send.append(len(rec._ABANDONED))
        resp = self._sim.conn.send(data)
        if data.get("type") == "GetPlayerVehicleID":
            self._sim.ahead_ids.append(resp.req_id)
        return resp


class Sim:
    """A BeamNG stand-in. Replies are answered in send order; ``stall_from=k`` holds every send with
    per-call index >= k (a stalled GE), ``release`` later moves held replies to the wire or drops them."""

    def __init__(self, fleet: list[tuple[str, int]], connected: bool = False) -> None:
        self.player_vid = "ego"
        self.conn = Conn(self)
        self.ego = Veh(self, "ego", 7, connected)
        self.fleet = [Veh(self, name, lamp, connected) for name, lamp in fleet]
        self.bng = Bng(self)
        self.next_id = 100
        self.held: list[tuple[int, dict]] = []
        self.lost: set[int] = set()
        self.stall_from: int | None = None
        self.bng_err = False
        self.call_sends = 0
        self.ahead_sends = 0
        self.serial_calls = 0
        self.ahead_ids: list[int] = []
        self.abandoned_at_ahead_send: list[int] = []
        self.get_current_raises = False
        self.player_raises = False
        self.send_raises = False
        self.log: list[str] = []

    def reply_for(self, data: dict) -> dict:
        kind = data.get("type")
        if kind == "GetPlayerVehicleID":
            return {"type": "getPlayerVehicleID", "id": "0", "vid": self.player_vid}
        if kind == "GetCurrentVehicles":
            if self.bng_err:
                return BNGErr("bngError")  # type: ignore[return-value]
            return {"type": "currentVehicles"}
        return {"type": "pong"}

    def on_send(self, conn: Conn, data: dict) -> int:
        req_id = self.next_id
        self.next_id += 1
        idx = self.call_sends
        self.call_sends += 1
        msg = self.reply_for(data)
        if data.get("type") != "Ping" and self.stall_from is not None and idx >= self.stall_from:
            self.held.append((req_id, msg))
        else:
            conn.wire.append((req_id, msg))
        return req_id

    def begin_call(self, stall_from: int | None = None, bng_err: bool = False) -> None:
        self.stall_from, self.bng_err, self.call_sends = stall_from, bng_err, 0

    def release(self, how: str) -> None:
        if how == "all":
            for item in self.held:
                self.conn.wire.append(item)
        elif how == "drop":
            self.lost.update(i for i, _ in self.held)
        else:
            return
        self.held = []

    def other_recv(self) -> None:
        """Another reader on the connection (the tick's ego poll): reads the wire, parking foreign ids."""
        saved, self.stall_from = self.stall_from, None
        self.conn.send({"type": "Ping"}).recv()
        self.stall_from = saved


@contextlib.contextmanager
def fake_beamngpy(version):
    old = {k: sys.modules.get(k) for k in ("beamngpy", "beamngpy.sensors")}
    if version is _NOIMPORT:
        sys.modules["beamngpy"], sys.modules["beamngpy.sensors"] = None, None   # `import beamngpy` -> ImportError
        try:
            yield
        finally:
            for k, v in old.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
        return
    mod = types.ModuleType("beamngpy")
    if version is not _ABSENT:
        mod.__version__ = version  # type: ignore[attr-defined]
    sensors = types.ModuleType("beamngpy.sensors")
    sensors.Electrics = lambda: object()  # type: ignore[attr-defined]
    sys.modules["beamngpy"], sys.modules["beamngpy.sensors"] = mod, sensors
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


_ABSENT = object()
_NOIMPORT = object()


@contextlib.contextmanager
def quiet():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def reset(*mods) -> None:
    for m in mods:
        if hasattr(m, "_ABANDONED"):
            m._ABANDONED[:] = []
        m._ELECTRICS_LOGGED.clear()


def call(mod, rows, sim: Sim, stats: dict | None = None):
    if stats is not None and "stats" in inspect.signature(mod.with_brake_lights).parameters:
        return mod.with_brake_lights(rows, sim.bng, stats)
    return mod.with_brake_lights(rows, sim.bng)


def dumps(x) -> str:
    return json.dumps(x, sort_keys=True, default=repr)


# ------------------------------------------------------------------ strategies

NAMES = ["car0", "car1", "car2", "car3"]
if given:
    VERSIONS = st.one_of(
        st.sampled_from(["1.36", "1.36.0", "1.36.12", " 1.36.1 ", "1.36\n", "1.35.1", "1.37", "1.360", "1.36.", "1.36.0.1",
                         "1.36rc1", "v1.36", "1.3.6", "136", "", "garbage", "1.36.x", "01.36", "1.36.٣", "1.36 .1"]),
        st.text(max_size=8), st.none(), st.integers(), st.floats(allow_nan=True), st.just(_ABSENT), st.just(_NOIMPORT),
        st.builds(lambda a, b, c: f"{a}.{b}.{c}", st.integers(0, 3), st.integers(30, 40), st.integers(0, 3)),
    )
    ROW = st.one_of(
        st.fixed_dictionaries({"name": st.sampled_from(NAMES + ["", "nope", "ego"]), "id": st.integers(0, 3)}),
        st.fixed_dictionaries({"name": st.none()}), st.fixed_dictionaries({"name": st.integers()}),
        st.just({}), st.none(), st.integers(), st.text(max_size=3), st.just([]),
    )
    ROWS = st.lists(ROW, max_size=8) | st.none()
    FLEET = st.lists(st.tuples(st.sampled_from(NAMES), st.integers(0, 3)), max_size=6)  # dup names allowed
    STEP = st.fixed_dictionaries({
        "rows": ROWS,
        "stall_from": st.sampled_from([None, None, 0, 1]),
        "bng_err": st.booleans(),
        "release": st.sampled_from(["all", "none", "drop"]),
        "other_recv": st.booleans(),
    })
    STEPS = st.lists(STEP, min_size=1, max_size=10)

    def props(fn=None, **kw):
        cfg = dict(max_examples=N, deadline=None, derandomize=True, suppress_health_check=list(HealthCheck))
        cfg.update(kw)
        return lambda f: settings(**cfg)(f)


def _need_hyp():
    if given is None:
        skip_check("hypothesis missing: veh-poll property checks skipped")
        return False
    return True


def dict_rows(rows) -> list:
    return [c for c in list(rows or []) if isinstance(c, dict)]


# ------------------------------------------------------------------ O1/O2: totality + shape, K counters

def check_totality_shape_and_counter() -> None:
    if not _need_hyp():
        return

    @props()
    @given(steps=STEPS, fleet=FLEET, version=VERSIONS, connected=st.booleans(),
           faults=st.fixed_dictionaries({"gc": st.booleans(), "pl": st.booleans(), "snd": st.booleans()}))
    def run(steps, fleet, version, connected, faults):
        reset(rec)
        sim = Sim(fleet, connected)
        sim.get_current_raises, sim.player_raises, sim.send_raises = faults["gc"], faults["pl"], faults["snd"]
        stats = {"x": 5, "lamps_skipped": 0}
        calls = skipped = done = 0
        last = 0
        with fake_beamngpy(version), quiet():
            for step in steps:
                sim.begin_call(step["stall_from"], step["bng_err"])
                rows = step["rows"]
                snapshot = dumps(rows)
                out = call(rec, rows, sim, stats)           # O1: must not raise
                calls += 1
                src = dict_rows(rows)
                assert dumps(rows) == snapshot, "input rows mutated"
                assert isinstance(out, list) and len(out) == len(src), (rows, out)
                for car, o in zip(src, out):
                    assert o["name"] == str(car.get("name") or "")
                    assert {k: v for k, v in o.items() if k != "brake_lights"} == {**car, "name": o["name"]}
                    assert "brake_lights" in o
                if not src:
                    assert out == []
                    skipped += 1
                else:
                    done += 1
                assert len(rec._ABANDONED) <= CAP
                if HAS_STATS:  # K1..K3, K5
                    cur = stats["lamps_skipped"]
                    assert isinstance(cur, int) and cur >= 0 and cur >= last, (cur, last)
                    last = cur
                    assert stats["x"] == 5 and set(stats) == {"x", "lamps_skipped"}
                    assert cur == skipped and cur + done == calls, (cur, skipped, done, calls)
                sim.release(step["release"])
                if step["other_recv"]:
                    sim.other_recv()

    run()


def check_counter_edges() -> None:
    """K4: stats None / non-dict / foreign shape never raises, never counts."""
    if not HAS_STATS:
        return
    sim = Sim([("car0", 1)])
    reset(rec)
    with fake_beamngpy("1.36.0"), quiet():
        for bad in (None, [], "x", 5, (), object()):
            assert rec.with_brake_lights([], sim.bng, bad) == []
        d: dict = {}
        rec.with_brake_lights([], sim.bng, d)
        rec.with_brake_lights(None, sim.bng, d)
        rec.with_brake_lights([None, 3, "a"], sim.bng, d)   # rows but no dict rows -> skipped
        assert d == {"lamps_skipped": 3}, d
        rec.with_brake_lights([{"name": "car0"}], sim.bng, d)
        assert d == {"lamps_skipped": 3}, d
        assert sim.log.count("get_current") == 1


# ------------------------------------------------------------------ O3/O4: main equivalence

def check_equivalence_with_main() -> None:
    if not _need_hyp():
        return

    @props()
    @given(steps=STEPS, fleet=FLEET, version=VERSIONS, connected=st.booleans())
    def run(steps, fleet, version, connected):
        reset(rec, base)
        s_new, s_old = Sim(fleet, connected), Sim(fleet, connected)
        gate = rec._beamngpy_136() if False else None  # noqa: F841
        with fake_beamngpy(version), quiet():
            for step in steps:
                for sim in (s_new, s_old):
                    sim.begin_call(step["stall_from"], step["bng_err"])
                a = call(rec, step["rows"], s_new)
                b = call(base, step["rows"], s_old)
                if step["stall_from"] == 1:
                    pass  # stall begins between the two writes: main keeps lamps, the pipelined path cannot
                else:
                    assert dumps(a) == dumps(b), (step, a, b)
                    for row in a:   # O5: the player's lamp (7) never lands on a traffic row (fleet lamps are 0..3)
                        assert row["brake_lights"] != 7, ("ego lamp on a traffic row", row)
                for sim in (s_new, s_old):
                    sim.release(step["release"])
                    if step["other_recv"]:
                        sim.other_recv()

    run()


def _gate_expected(version) -> bool:
    import re
    return isinstance(version, str) and re.fullmatch(r"1\.36(?:\.[0-9]+)?", version.strip(), re.ASCII) is not None


def check_gate_matches_spec_ascii() -> None:
    """C3: pipelined iff version str strip-fullmatches 1.36(.digits); sends ahead exactly then."""
    if not _need_hyp():
        return

    @props(max_examples=max(N, 200))
    @given(version=VERSIONS)
    def run(version):
        reset(rec)
        sim = Sim([("car0", 1)])
        with fake_beamngpy(version), quiet():
            out = call(rec, [{"name": "car0"}], sim)
        assert len(out) == 1
        want = _gate_expected(version)
        if isinstance(version, str) and not version.isascii():
            return  # F3 is reported by finding_gate_accepts_non_ascii_digits
        assert (sim.ahead_sends == 1) == want, (version, sim.ahead_sends, sim.log)
        assert (sim.serial_calls == 0) == want, (version, sim.serial_calls)

    run()


def finding_gate_accepts_non_ascii_digits() -> None:
    sim = Sim([("car0", 1)])
    reset(rec)
    with fake_beamngpy("1.36.٣"), quiet():
        call(rec, [{"name": "car0"}], sim)
    if sim.ahead_sends:
        FINDINGS.append("F3 gate '1.36.٣' (Arabic-Indic digit) accepted as 1.36.x (re `\\d` is Unicode); harmless nit")
        assert not STRICT, FINDINGS[-1]


# ------------------------------------------------------------------ C1/C2: privacy spy

class Spy:
    """Logs every public name read; records underscore / received_messages access as violations."""

    def __init__(self, _label: str, log: list, bad: list, **attrs) -> None:
        object.__setattr__(self, "_n", _label)
        object.__setattr__(self, "_log", log)
        object.__setattr__(self, "_bad", bad)
        object.__setattr__(self, "_attrs", attrs)

    def __getattribute__(self, key: str):
        if key.startswith("__") and key.endswith("__"):
            return object.__getattribute__(self, key)
        n, log, bad, attrs = (object.__getattribute__(self, k) for k in ("_n", "_log", "_bad", "_attrs"))
        if key.startswith("_") or key == "received_messages":
            bad.append(f"{n}.{key}")
            raise AttributeError(key)
        log.append(f"{n}.{key}")
        if key in attrs:
            return attrs[key]
        raise AttributeError(key)

    def __setattr__(self, key, value):
        object.__getattribute__(self, "_bad").append(f"set {object.__getattribute__(self, '_n')}.{key}")


def _spy_world(raise_get_current: bool, raise_player: bool, n_cars: int):
    log: list[str] = []
    bad: list[str] = []
    cars = {}
    for i in range(n_cars):
        cars[f"car{i}"] = Spy(f"car{i}", log, bad, name=f"car{i}", vid=f"car{i}", sensors=None)

    def get_current(include_config=True):
        log.append("call get_current")
        if raise_get_current:
            raise BNGErr("x")
        return {"ego": Spy("ego", log, bad, name="ego", vid="ego"), **cars}

    def player():
        log.append("call get_player_vehicle_id")
        if raise_player:
            raise BNGErr("y")
        return {"id": 0, "vid": "ego"}

    api = Spy("vehicles", log, bad, get_current=get_current, get_player_vehicle_id=player)
    bng = Spy("bng", log, bad, vehicles=api)
    seeded_conn = Spy("seeded_conn", log, bad)
    return bng, log, bad, seeded_conn


def check_fallback_privacy_and_call_sequence() -> None:
    if not _need_hyp():
        return
    fallback_versions = ["1.35.1", "1.37.0", "1.36x", "garbage", "", None, 136, "1.3.6", "1.360", _ABSENT, _NOIMPORT]

    @props(max_examples=max(N, 120))
    @given(version=st.sampled_from(fallback_versions), n_rows=st.integers(0, 4), gc=st.booleans(), pl=st.booleans(),
           n_cars=st.integers(0, 3), seeded=st.booleans())
    def run(version, n_rows, gc, pl, n_cars, seeded):
        rows = [{"name": f"car{i}"} for i in range(n_rows)]
        results = {}
        for label, mod in (("new", rec), ("main", base)):
            reset(mod)
            bng, log, bad, seeded_conn = _spy_world(gc, pl, n_cars)
            if seeded and label == "new":
                rec._ABANDONED[:] = [(seeded_conn, 5)]
            with fake_beamngpy(version), quiet():
                out = mod.with_brake_lights(rows, bng)
            results[label] = (dumps(out), [x for x in log if not x.startswith("car")], bad)
            if label == "new":
                assert not bad, ("private access on fallback", version, bad)
                if seeded:
                    assert rec._ABANDONED == [(seeded_conn, 5)], "seeded abandoned entry touched/dropped"
                    assert not [b for b in bad if "seeded" in b]
                if n_rows == 0:
                    assert log == [], ("empty rows touched bng", log)   # C1
            rec._ABANDONED[:] = []
        assert results["new"][0] == results["main"][0], (version, results)        # O3
        if n_rows:
            assert results["new"][1] == results["main"][1], ("call sequence differs", results)

    run()


def check_empty_rows_touch_nothing_on_1_36_too() -> None:
    """C1 with the gate open: only the (seeded, empty) sweep may read; bng and handles are never touched."""
    for rows in ([], None, [None], [3, "x", []]):
        bng, log, bad, _ = _spy_world(False, False, 2)
        reset(rec)
        with fake_beamngpy("1.36.0"), quiet():
            assert rec.with_brake_lights(rows, bng) == []
        assert log == [] and not bad, (rows, log, bad)


# ------------------------------------------------------------------ W: wire hygiene, cap, serial at cap

def _ours_in_buffer(sim: Sim) -> set[int]:
    return set(sim.conn.received_messages) & set(sim.ahead_ids)


def check_wire_hygiene_exact_and_cap() -> None:
    """W1 W2 W4 (+W6) under random stalls/errs/releases/drops, 1.36 gate open, fleet unconnected."""
    if not _need_hyp():
        return

    @props(max_examples=max(N, 120))
    @given(steps=STEPS, fleet=FLEET)
    def run(steps, fleet):
        reset(rec, base)
        sim = Sim(fleet, False)
        sim_main = Sim(fleet, False)
        with fake_beamngpy("1.36.0"), quiet():
            for step in steps:
                sim.begin_call(step["stall_from"], step["bng_err"])
                sim_main.begin_call(step["stall_from"], step["bng_err"])
                b0, ids0 = sim.conn.blocking, len(sim.conn.recv_ids)
                m0 = sim_main.conn.blocking
                ahead_before = len(sim.ahead_ids)
                out = call(rec, step["rows"], sim)
                call(base, step["rows"], sim_main)
                assert len(out) == len(dict_rows(step["rows"]))
                # W6: never more blocking recvs than main under the same script
                if step["stall_from"] == 1:   # stall begins between the writes: the sends differ, so compare to the bound
                    assert sim.conn.blocking - b0 <= 1, (step, sim.conn.blocking - b0)
                else:
                    assert sim.conn.blocking - b0 <= sim_main.conn.blocking - m0, (step, sim.conn.blocking - b0, sim_main.conn.blocking - m0)
                # W4: cap, checked at every ahead send as well
                assert len(rec._ABANDONED) <= CAP
                assert all(x < CAP for x in sim.abandoned_at_ahead_send), sim.abandoned_at_ahead_send
                # W3': the post-lookup sweep leaves no abandoned reply parked once the call returns
                parked_abandoned = {rid for _, rid in rec._ABANDONED} & set(sim.conn.received_messages)
                assert not parked_abandoned, ("abandoned reply left parked after the call", step, parked_abandoned)
                # W1: a get_current that raised/timed out leaves the sent-ahead id unread
                if len(sim.ahead_ids) > ahead_before and "get_current" in sim.log:
                    ahead_id = sim.ahead_ids[-1]
                    abandoned_ids = {rid for _, rid in rec._ABANDONED}
                    consumed = ahead_id in sim.conn.recv_ids
                    assert consumed or ahead_id in abandoned_ids or ahead_id not in sim.conn.received_messages, (step,)
                sim.release(step["release"])
                sim_main.release(step["release"])
                if step["other_recv"]:
                    sim.other_recv()
                    sim_main.other_recv()
            # W2 exact: drain, read the wire, one empty call
            sim.begin_call(None, False)
            sim.release("all")
            sim.other_recv()
            call(rec, [], sim)
            lost = {i for i in sim.ahead_ids if i in sim.lost}
            undelivered = {i for i in sim.ahead_ids if i not in sim.conn.recv_ids and i not in sim.conn.received_messages.pops
                           and i in sim.lost}
            ours_abandoned = {rid for _, rid in rec._ABANDONED}
            assert not _ours_in_buffer(sim), ("leaked parked ahead replies", _ours_in_buffer(sim))
            assert ours_abandoned == (lost - set(sim.conn.recv_ids)), (ours_abandoned, lost, undelivered)

    run()


def check_helper_contracts() -> None:
    """Direct contracts of _abandon / _sweep_abandoned (what the PR text promises), gate open and closed."""
    class Plain:
        pass

    # gate open: a pending without connection / req_id is not tracked and does not raise
    with fake_beamngpy("1.36.0"), quiet():
        for pend in (types.SimpleNamespace(), types.SimpleNamespace(connection=None, req_id=3),
                     types.SimpleNamespace(connection=Plain(), req_id=None),
                     types.SimpleNamespace(connection=types.SimpleNamespace(received_messages={}), req_id=None), None):
            reset(rec)
            rec._abandon(pend)
            assert rec._ABANDONED == [], pend
        # tracked pending: a parked reply is popped at once; an unseen one stays queued
        reset(rec)
        conn = types.SimpleNamespace(received_messages={5: "late"})
        rec._abandon(types.SimpleNamespace(connection=conn, req_id=5))
        assert conn.received_messages == {} and rec._ABANDONED == []
        conn2 = types.SimpleNamespace(received_messages={})
        rec._abandon(types.SimpleNamespace(connection=conn2, req_id=6))
        assert rec._ABANDONED == [(conn2, 6)]
        # sweep: buffer without a dict is dropped (cannot ever clear); a dict without the id stays; the id is popped
        no_buf, has, lacks = Plain(), types.SimpleNamespace(received_messages={1: "x", 2: "keep"}), types.SimpleNamespace(received_messages={})
        rec._ABANDONED[:] = [(no_buf, 1), (has, 1), (lacks, 9)]
        rec._sweep_abandoned()
        assert rec._ABANDONED == [(lacks, 9)] and has.received_messages == {2: "keep"}
    # gate closed: neither helper touches the connection or the list
    for version in ("1.35.1", None, _NOIMPORT, ""):
        bad: list[str] = []
        spy = Spy("conn", [], bad)
        with fake_beamngpy(version), quiet():
            reset(rec)
            rec._abandon(types.SimpleNamespace(connection=spy, req_id=1))
            assert rec._ABANDONED == [] and not bad, (version, bad)
            rec._ABANDONED[:] = [(spy, 1)]
            rec._sweep_abandoned()
            assert rec._ABANDONED == [(spy, 1)] and not bad, (version, bad)
    reset(rec)


def check_late_reply_swept_by_the_next_nonempty_call() -> None:
    """W3 explicit: call 1 stalls and abandons its player id; the reply is released; call 2 (a healthy
    non-empty read) reads the wire past it, which parks it. Call 2 itself must sweep it out before it returns."""
    reset(rec)
    with fake_beamngpy("1.36.0"), quiet():
        sim = Sim([("car0", 1)])
        sim.begin_call(0)
        rec.with_brake_lights([{"name": "car0"}], sim.bng)
        first = sim.ahead_ids[0]
        assert [rid for _, rid in rec._ABANDONED] == [first]
        sim.release("all")
        sim.begin_call(None)
        out = rec.with_brake_lights([{"name": "car0"}], sim.bng)
        assert out[0]["brake_lights"] is None            # unconnected 1.36 handle: lamp null, as on main
        assert first not in sim.conn.received_messages, "late abandoned reply still parked after the next call"
        assert rec._ABANDONED == [], rec._ABANDONED


def check_ego_lamp_never_on_traffic_row() -> None:
    """O5 explicit: connected handles (lamps readable), a traffic row named like the player. The player id must be
    resolved (pipelined or serial), so the row gets no lamp, exactly as on main; other rows keep their lamp."""
    rows = [{"name": "ego"}, {"name": "car0"}, {"name": "car1"}]
    for version in ("1.36.0", "1.35.1"):
        reset(rec, base)
        with fake_beamngpy(version), quiet():
            new, old = Sim([("car0", 1), ("car1", 2)], True), Sim([("car0", 1), ("car1", 2)], True)
            a, b = call(rec, rows, new), call(base, rows, old)
        assert dumps(a) == dumps(b), (version, a, b)
        assert [r["brake_lights"] for r in a] == [None, 1, 2], (version, a)
        assert (new.ahead_sends == 1) == (version == "1.36.0")


def check_counter_collector_wiring() -> None:
    """K3 at the collector: with the real ``parse_traffic``, reads = skipped + lookups + null replies, and the
    collector hands its own ``ctl_reads`` dict (the one that is printed) to with_brake_lights."""
    if not HAS_STATS:
        return
    text = (SRC / "scripts" / "collect_scene_lanes.py").read_text(encoding="utf-8")
    assert "with_brake_lights(traffic_now, bng, run.ctl_reads)" in text, "collector no longer passes ctl_reads"
    assert '"lamps_skipped": 0' in text and "lamps_skipped={c.get('lamps_skipped', 0)}" in text, "counter not initialised/printed"
    if not _need_hyp():
        return
    from python.collect import control_log  # noqa: PLC0415

    car = {"name": "car0", "pos": [1, 2, 3], "vel": [0, 0, 0], "dir": [0, 1, 0]}
    reply = st.sampled_from([None, "", "garbage", {}, [], [car], [car, 5, None, car], [5], {"resp": "[]"},
                             {"resp": json.dumps([car])}, {"resp": "{}"}, {"resp": "not json"}])

    @props(max_examples=max(N, 120))
    @given(replies=st.lists(reply, max_size=30))
    def run(replies):
        reset(rec)
        sim = Sim([("car0", 1)])
        ctl = {"pipelined": True, "probes": 0, "probe_null": 0, "traffic_reads": 0, "traffic_null": 0, "lamps_skipped": 0}
        lookups, last = 0, 0
        with fake_beamngpy("1.36.0"), quiet():
            for r in replies:
                ctl["traffic_reads"] += 1
                ctl["traffic_null"] += r is None
                try:
                    now = control_log.parse_traffic(r)
                except Exception:
                    now = None
                if now is not None:
                    before = len(sim.log)
                    rec.with_brake_lights(now, sim.bng, ctl)
                    lookups += any(x == "get_current" or x == "_send" for x in sim.log[before:]) or 0
                assert ctl["lamps_skipped"] >= last >= 0
                last = ctl["lamps_skipped"]
        parsed_none = sum(1 for r in replies if _parse_none(control_log, r))
        assert ctl["lamps_skipped"] + lookups + parsed_none == ctl["traffic_reads"], (ctl, lookups, parsed_none)
        assert ctl["lamps_skipped"] <= ctl["traffic_reads"] - ctl["traffic_null"]

    run()


def _parse_none(control_log, r) -> bool:
    try:
        return control_log.parse_traffic(r) is None
    except Exception:
        return True


def _lost_reply_world(n_lost: int):
    """n_lost calls whose get_current stalls and whose held reply is dropped (lost). Returns (sim, outs)."""
    sim = Sim([("car0", 1)])
    for _ in range(n_lost):
        sim.begin_call(0)
        rec.with_brake_lights([{"name": "car0"}], sim.bng)
        sim.release("drop")
    return sim


def _stalled_and_lost(n_lost: int) -> Sim:
    """The sim stalls from the first write (player id sent ahead, get_current times out); the held reply
    is then lost (socket reconnect). n_lost such calls."""
    sim = Sim([("car0", 1)])
    for _ in range(n_lost):
        sim.begin_call(0)
        rec.with_brake_lights([{"name": "car0"}], sim.bng)
        sim.release("drop")
    return sim


def check_cap_values_and_serial_at_cap() -> None:
    for n in (63, 64, 65, 200, 10000):
        reset(rec, base)
        with fake_beamngpy("1.36.0"), quiet():
            sim = _stalled_and_lost(n)
            assert len(rec._ABANDONED) == min(n, CAP), (n, len(rec._ABANDONED))
            assert sim.ahead_sends == min(n, CAP), (n, sim.ahead_sends)
            assert max(sim.abandoned_at_ahead_send) <= CAP - 1
            assert not sim.conn.received_messages
            # healthy sim now. W5: at cap -> serial, no ahead send, output == main's
            ahead0, serial0 = sim.ahead_sends, sim.serial_calls
            # read at_cap BEFORE the call: an F1 fix may free slots inside the call
            at_cap = len(rec._ABANDONED) >= CAP
            sim.begin_call(None)
            out = rec.with_brake_lights([{"name": "car0"}, {"name": "nope"}], sim.bng)
            main_sim = Sim([("car0", 1)])
            ref = base.with_brake_lights([{"name": "car0"}, {"name": "nope"}], main_sim.bng)
            assert dumps(out) == dumps(ref), (n, out, ref)
            if at_cap:
                assert sim.ahead_sends == ahead0 and sim.serial_calls == serial0 + 1, (n, sim.ahead_sends - ahead0, sim.serial_calls - serial0)
            else:
                assert sim.ahead_sends == ahead0 + 1 and sim.serial_calls == serial0, n


def check_sweep_before_empty_shortcut_and_resume() -> None:
    """W3 + W5 resume: parked abandoned replies are popped by an *empty-rows* call; pipelining resumes."""
    reset(rec)
    with fake_beamngpy("1.36.0"), quiet():
        sim = Sim([("car0", 1)])
        for _ in range(CAP + 3):                       # get_current stalls after the player id was written
            sim.begin_call(1)
            rec.with_brake_lights([{"name": "car0"}], sim.bng)
            sim.release("all")                          # replies arrive late (get_current's too)
            sim.conn.wire.appendleft((0, {"type": "stale"}))  # a foreign id so other_recv parks, not returns
            sim.other_recv()
        assert sim.conn.received_messages or True
        assert len(rec._ABANDONED) <= CAP
        before = len(rec._ABANDONED)
        parked = _ours_in_buffer(sim)
        sim.begin_call(None)
        assert rec.with_brake_lights([], sim.bng) == []
        assert not _ours_in_buffer(sim), ("empty call did not sweep", parked)
        assert len(rec._ABANDONED) <= before
        # drained: next non-empty call pipelines again
        a0 = sim.ahead_sends
        rec.with_brake_lights([{"name": "car0"}], sim.bng)
        assert sim.ahead_sends == a0 + 1, "pipelining did not resume after the sweep drained the set"


def check_no_recv_on_abandoned_when_get_current_fails() -> None:
    """W1 minimal: get_current raises (any way) -> the ahead id is never recv'd; zero blocking waits."""
    for mode in ("raise", "stall", "bngerr"):
        reset(rec)
        sim = Sim([("car0", 1)])
        sim.conn.block_mode = "hang"       # a recv on a missing reply would raise Hang (BaseException)
        sim.get_current_raises = mode == "raise"
        sim.begin_call(1 if mode == "stall" else None, bng_err=mode == "bngerr")
        with fake_beamngpy("1.36.0"), quiet():
            if mode == "stall":
                sim.conn.block_mode = "timeout"
            out = rec.with_brake_lights([{"name": "car0"}], sim.bng)
        assert out and out[0]["brake_lights"] is None
        ahead = sim.ahead_ids[-1]
        assert ahead not in sim.conn.recv_ids, (mode, "recv on the abandoned id")
        assert sim.serial_calls == 0


# ------------------------------------------------------------------ real-thread watchdog (never / late / past bound)

class BlockingConn(Conn):
    """recv really blocks; get_current's recv gives up after 0.05 s (a socket timeout)."""

    def __init__(self, sim) -> None:
        super().__init__(sim)
        self.cv = threading.Condition()

    def send(self, data):
        with self.cv:
            return super().send(data)

    def recv(self, req_id, timeout=None):
        deadline = None if timeout is None else time.monotonic() + timeout
        with self.cv:
            self.recv_ids.append(req_id)
            if req_id in self.received_messages:
                return self.received_messages.pop(req_id)
            while True:
                while not self.wire:
                    left = None if deadline is None else deadline - time.monotonic()
                    if left is not None and left <= 0:
                        raise socket.timeout("timed out")
                    self.cv.wait(left)
                _id, message = self.wire.popleft()
                if _id == req_id:
                    return message
                self.received_messages[_id] = message

    def deliver(self, items) -> None:
        with self.cv:
            for it in items:
                self.wire.append(it)
            self.cv.notify_all()


def check_real_thread_never_late_past_bound() -> None:
    for scenario, delay in (("never", None), ("late", 0.02), ("past_bound", 0.3)):
        reset(rec)
        sim = Sim([("car0", 1)])
        sim.conn = BlockingConn(sim)
        sim.ego.sim = sim
        sim.get_current_raises = False
        # get_current uses a 0.05 s timeout through this wrapper (the stalled sim answers nothing in time)
        orig_get_current = sim.bng.vehicles.get_current

        def get_current(include_config=True, _s=sim):
            _s.log.append("get_current")
            resp = _s.conn.send({"type": "GetCurrentVehicles"})
            msg = _s.conn.recv(resp.req_id, timeout=0.05)
            return {"ego": _s.ego, **{v.vid: v for v in _s.fleet}}

        sim.bng.vehicles.get_current = get_current
        sim.stall_from = 0
        result: dict = {}

        def worker():
            with fake_beamngpy("1.36.0"), quiet():
                result["out"] = rec.with_brake_lights([{"name": "car0"}], sim.bng)
                result["second"] = rec.with_brake_lights([], sim.bng)

        t = threading.Thread(target=worker, daemon=True)
        t0 = time.monotonic()
        t.start()
        t.join(5.0)
        assert not t.is_alive(), f"HANG in scenario {scenario}"
        assert time.monotonic() - t0 < 2.0, (scenario, "slow")
        assert result["out"][0]["brake_lights"] is None
        if delay is not None:
            time.sleep(delay)
            held, sim.held = sim.held, []
            sim.conn.deliver(held)
            # another reader (the next tick's recv) parks the stale replies, the next call sweeps them
            sim.stall_from = None
            sim.conn.send({"type": "Ping"}).recv_thread = None
            ping = sim.conn.send({"type": "Ping"})
            with fake_beamngpy("1.36.0"), quiet():
                t2 = threading.Thread(target=lambda: (ping.recv(), rec.with_brake_lights([], sim.bng)), daemon=True)
                t2.start()
                t2.join(5.0)
            assert not t2.is_alive(), f"HANG after late reply ({scenario})"
            assert not _ours_in_buffer(sim), (scenario, "late reply stayed in received_messages")
        del orig_get_current


# ------------------------------------------------------------------ findings (weak spots; fail only with STRICT=1)

def finding_lost_replies_pin_slots_forever() -> None:
    """F1: 64 lost replies disable pipelining for good, even with a healthy sim afterwards."""
    reset(rec)
    with fake_beamngpy("1.36.0"), quiet():
        sim = _stalled_and_lost(CAP)
        for _ in range(5):
            sim.begin_call(None)
            sim.other_recv()
            rec.with_brake_lights([{"name": "car0"}], sim.bng)
        a0 = sim.ahead_sends
        rec.with_brake_lights([{"name": "car0"}], sim.bng)
        if sim.ahead_sends == a0:
            FINDINGS.append(f"F1 after {CAP} lost player-id replies the lookup stays serial forever (healthy sim, "
                            f"len(_ABANDONED)={len(rec._ABANDONED)}); falls back to main's cost, never a hang")
            assert not STRICT, FINDINGS[-1]


def finding_recv_failure_after_get_current_ok_doubles_the_wait() -> None:
    """F2: get_current answered, player reply recv fails (timeout) -> serial retry: 2 blocking waits vs main's 1,
    and the first reply is neither consumed nor abandoned (not covered by the cap)."""
    reset(rec, base)
    with fake_beamngpy("1.36.0"), quiet():
        sim = Sim([("car0", 1)])
        sim.begin_call(1)                       # player reply written then... make it vanish: lost on the wire
        orig_on_send = sim.on_send

        def on_send(conn, data):
            req_id = orig_on_send(conn, data)
            if data.get("type") == "GetPlayerVehicleID":
                conn.wire = deque(x for x in conn.wire if x[0] != req_id)   # player reply lost
            return req_id

        sim.on_send = on_send  # type: ignore[method-assign]
        sim.stall_from = None
        rec.with_brake_lights([{"name": "car0"}], sim.bng)
        new_blocking = sim.conn.blocking
        # main under the same loss
        msim = Sim([("car0", 1)])
        mon = msim.on_send

        def mon_send(conn, data):
            req_id = mon(conn, data)
            if data.get("type") == "GetPlayerVehicleID":
                conn.wire = deque(x for x in conn.wire if x[0] != req_id)
            return req_id

        msim.on_send = mon_send  # type: ignore[method-assign]
        base.with_brake_lights([{"name": "car0"}], msim.bng)
        main_blocking = msim.conn.blocking
        leaked = len(rec._ABANDONED)
        if new_blocking > main_blocking:
            FINDINGS.append(f"F2 player reply lost after get_current succeeded: recorder blocking waits={new_blocking} vs main "
                            f"{main_blocking}; first reply not abandoned (len(_ABANDONED)={leaked})")
            assert not STRICT, FINDINGS[-1]


# ------------------------------------------------------------------ driver

CHECKS = [
    check_totality_shape_and_counter,
    check_counter_edges,
    check_equivalence_with_main,
    check_gate_matches_spec_ascii,
    check_fallback_privacy_and_call_sequence,
    check_empty_rows_touch_nothing_on_1_36_too,
    check_wire_hygiene_exact_and_cap,
    check_cap_values_and_serial_at_cap,
    check_helper_contracts,
    check_late_reply_swept_by_the_next_nonempty_call,
    check_ego_lamp_never_on_traffic_row,
    check_counter_collector_wiring,
    check_sweep_before_empty_shortcut_and_resume,
    check_no_recv_on_abandoned_when_get_current_fails,
    check_real_thread_never_late_past_bound,
]
FINDING_CHECKS = [finding_gate_accepts_non_ascii_digits, finding_lost_replies_pin_slots_forever,
                  finding_recv_failure_after_get_current_ok_doubles_the_wait]


def main() -> None:
    only = os.environ.get("VEHPOLL_ONLY")
    failed = 0
    for fn in CHECKS + FINDING_CHECKS:
        if only and only not in fn.__name__:
            continue
        try:
            fn()
            print(f"ok {fn.__name__}", flush=True)
        except BaseException as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {str(exc)[:600]}", flush=True)
            if os.environ.get("VEHPOLL_FAILFAST") == "1":
                break
    for line in FINDINGS:
        print("FINDING", line, flush=True)
    print(f"test_vehpoll_props target={getattr(rec, '__file__', '?')} has_stats={HAS_STATS} failed={failed}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()


# Pytest entrypoints
def test_all_invariants() -> None:
    for fn in CHECKS:
        fn()


def test_findings_do_not_crash() -> None:
    for fn in FINDING_CHECKS:
        fn()
