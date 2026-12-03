#!/usr/bin/env python3
"""Recorder vehicle/traffic poll cost: GE round-trips per tick stay bounded.

IQU45 bench 2026-12-02 (all8 @10 Hz, NTFS 64K): ``veh_s`` spiked every traffic read
(~0.5 s) and made 226/232 of the slowest 5% ticks. The traffic list was always ``[]``,
yet ``with_brake_lights`` still ran ``_connected_by_name``: ``get_current`` then
``get_player_vehicle_id``, two serial GE frame waits for no lamp.

A fake beamngpy with a virtual frame clock: the game answers each request on the frame
after it was written, a request written before a wait is answered on that wait's frame,
and every recv that has to wait for a new frame is one round-trip. No sleeps, no timing.
Handles from beamngpy 1.36 ``vehicles.get_current()`` are ``Vehicle.from_dict`` objects
with no connection, so ``poll_sensors`` raises before any wait ("unconnected").
"""
from __future__ import annotations

import json
import re
import socket
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_scene_lanes as collect  # noqa: E402
from python.collect import control_log  # noqa: E402
from python.collect import recorder_v4 as rec  # noqa: E402


class Frames:
    def __init__(self) -> None:
        self.frame = 0
        self.rt = 0
        self.kinds: list[str] = []

    def wait(self, due: int, kind: str) -> None:
        if due > self.frame:
            self.frame = due
            self.rt += 1
            self.kinds.append(kind)


class Pending:
    def __init__(self, clock: Frames, kind: str, reply: dict, reply_type: str | None = None) -> None:
        self.clock, self.kind, self.reply, self.reply_type = clock, kind, reply, reply_type
        self.due = clock.frame + 1

    def recv(self, reply_type: str | None = None) -> dict:
        if self.reply_type is not None and reply_type != self.reply_type:
            raise AssertionError(f"recv({reply_type!r}) for {self.reply_type!r}")
        self.clock.wait(self.due, self.kind)
        return self.reply


class BNGError(Exception):
    pass


class Sensors(dict):
    def attach(self, name, sensor) -> None:
        self[name] = types.SimpleNamespace(data={})


class TrafficVeh:
    def __init__(self, clock: Frames, name: str, lamp: int, connected: bool) -> None:
        self.clock, self.vid, self.name, self.lamp, self.connected = clock, name, name, lamp, connected
        self.sensors = Sensors()
        self.polls = 0

    def poll_sensors(self) -> None:
        self.polls += 1
        if not self.connected:
            raise BNGError("Not connected to the vehicle!")
        Pending(self.clock, "car_poll", {}).recv()
        self.sensors["electrics"].data["brake_lights"] = self.lamp


class Ego:
    def __init__(self, clock: Frames) -> None:
        self.clock, self.vid, self.state = clock, "ego", {}
        self.lamp = 1  # differs from every traffic lamp so a copied ego lamp fails

    def _send(self, msg: dict) -> Pending:
        return Pending(self.clock, "ve_probe", {"resp": json.dumps({})})

    def poll_sensors(self) -> None:
        Pending(self.clock, "ego_poll", {}).recv()
        self.state = {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "vel": [0.0, 5.0, 0.0],
                      "time": float(self.clock.frame)}


class Api:
    def __init__(self, bng: "Bng") -> None:
        self.bng = bng
        self.current_calls = 0
        self.player_calls = 0

    def get_current(self, include_config: bool = True) -> dict:
        self.current_calls += 1
        Pending(self.bng.clock, "get_current", {}).recv()
        out: dict = {"ego": self.bng.ego}
        out.update({car.vid: car for car in self.bng.cars})
        return out

    def get_player_vehicle_id(self) -> dict:
        self.player_calls += 1
        Pending(self.bng.clock, "get_player_id", {}).recv()
        return {"id": 0, "vid": "ego"}


class Bng:
    def __init__(self, n: int, connected: bool, *, send: bool = True) -> None:
        self.clock = Frames()
        self.ego = Ego(self.clock)
        self.cars = [TrafficVeh(self.clock, f"gvd_traffic_{i}", i % 2 * 2, connected) for i in range(n)]
        self.vehicles = Api(self)
        self.sent: list[str] = []
        if not send:
            self._send = None  # type: ignore[assignment]

    def _send(self, msg: dict) -> Pending:  # noqa: F811
        self.sent.append(msg["type"])
        if msg["type"] == "GetPlayerVehicleID":
            return Pending(self.clock, "get_player_id", {"id": "0", "vid": "ego"}, "getPlayerVehicleID")
        blob = [{"name": c.name, "pos": [1.0, 10.0 + i, 0.5], "vel": [0.0, 1.0, 0.0], "dir": [0.0, 1.0, 0.0]}
                for i, c in enumerate(self.cars)]
        return Pending(self.clock, "ge_traffic", {"resp": json.dumps(blob)})


class _beamngpy:
    """Installs a stand-in ``beamngpy`` module (version, Electrics) for the lazy imports."""

    def __init__(self, version: str = "1.36.0") -> None:
        self.version = version

    def __enter__(self):
        mod = types.ModuleType("beamngpy")
        mod.__version__ = self.version
        sens = types.ModuleType("beamngpy.sensors")
        sens.Electrics = lambda: object()
        mod.sensors = sens
        self.old = {k: sys.modules.get(k) for k in ("beamngpy", "beamngpy.sensors")}
        sys.modules["beamngpy"], sys.modules["beamngpy.sensors"] = mod, sens
        return self

    def __exit__(self, *exc) -> None:
        for key, value in self.old.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def tick(bng: Bng, want_traffic: bool) -> tuple[int, list[str], list | None]:
    """The recorder's poll block (collect_scene_lanes.py, after ``want_traffic``), same calls and order."""
    rt0, k0 = bng.clock.rt, len(bng.clock.kinds)
    _sample, _probe, reply = collect._read_vehicle_ctl(
        bng.ego, bng, control_log.VE_PROBE,
        control_log.TRAFFIC_CHUNK if want_traffic else None, pipelined=True,
    )
    traffic = None
    if want_traffic:
        traffic = control_log.parse_traffic(reply)
        if traffic is not None:
            traffic = rec.with_brake_lights(traffic, bng)
    return bng.clock.rt - rt0, bng.clock.kinds[k0:], traffic


def check_empty_traffic_read_costs_no_extra_frame() -> None:
    with _beamngpy():
        bng = Bng(0, connected=False)
        plain, _, _ = tick(bng, False)
        read, kinds, traffic = tick(bng, True)
    assert traffic == [], traffic
    assert plain == 1, plain
    assert read == plain, f"traffic read with no cars cost {read} round-trips vs {plain} ({kinds})"
    assert bng.vehicles.current_calls == 0 and bng.vehicles.player_calls == 0
    assert "GetPlayerVehicleID" not in bng.sent
    print(f"empty traffic read: {read} round-trip, same as a plain tick; no vehicle lookup")


def check_traffic_read_bounded_by_count() -> None:
    seen = {}
    for n in (1, 4, 8, 12):
        with _beamngpy():
            bng = Bng(n, connected=False)
            read, kinds, traffic = tick(bng, True)
        assert [c["name"] for c in traffic] == [f"gvd_traffic_{i}" for i in range(n)]
        assert all(c["brake_lights"] is None for c in traffic)  # 1.36 handles never connect
        assert read <= 2, f"N={n}: {read} round-trips ({kinds})"
        seen[n] = read
    assert len(set(seen.values())) == 1, seen
    print(f"traffic read round-trips by car count (unconnected 1.36 handles): {seen}")


def check_lamps_same_on_both_paths() -> None:
    """Connected handles: each car keeps its own lamp, row fields ride along, player excluded."""
    results = []
    for send, version in ((True, "1.36.0"), (False, "1.36.0"), (True, "1.35.0")):
        with _beamngpy(version):
            bng = Bng(4, connected=True, send=send)
            cars = [{"name": c.name, "id": 10 + i, "pos": [0.0, float(i), 0.0], "length_m": 4.5}
                    for i, c in enumerate(bng.cars)] + [{"name": "ego", "id": 99}]
            got = rec.with_brake_lights(cars, bng)
        lamps = {row["name"]: row["brake_lights"] for row in got}
        assert lamps == {"gvd_traffic_0": 0, "gvd_traffic_1": 2, "gvd_traffic_2": 0, "gvd_traffic_3": 2,
                         "ego": None}, lamps
        assert [r["id"] for r in got] == [10, 11, 12, 13, 99] and all(r["length_m"] == 4.5 for r in got[:4])
        ahead = "GetPlayerVehicleID" in bng.sent
        assert ahead == (send and version == "1.36.0"), (send, version, bng.sent)
        assert bng.vehicles.player_calls == (0 if ahead else 1)
        results.append(got)
    assert results[0] == results[1] == results[2]
    print("lamps per car identical with and without the sent-ahead player id; ego lamp never copied")


def check_player_id_reply_failure_falls_back() -> None:
    with _beamngpy():
        bng = Bng(2, connected=True)

        def bad_send(msg):
            raise OSError("socket closed")

        bng._send = bad_send  # type: ignore[assignment]
        got = rec.with_brake_lights([{"name": "gvd_traffic_0"}, {"name": "gvd_traffic_1"}], bng)
    assert [r["brake_lights"] for r in got] == [0, 2]
    assert bng.vehicles.player_calls == 1
    with _beamngpy():
        bng = Bng(1, connected=True)
        real = bng._send

        def wrong_reply(msg):
            p = real(msg)
            if msg["type"] == "GetPlayerVehicleID":
                p.reply = {"oops": True}
            return p

        bng._send = wrong_reply  # type: ignore[assignment]
        got = rec.with_brake_lights([{"name": "gvd_traffic_0"}, {"name": "ego"}], bng)
    assert [r["brake_lights"] for r in got] == [0, None]
    assert bng.vehicles.player_calls == 1
    print("bad or failed sent-ahead player id falls back to get_player_vehicle_id")


def check_non_dict_rows_dropped_without_lookup() -> None:
    with _beamngpy():
        bng = Bng(2, connected=True)
        assert rec.with_brake_lights(None, bng) == []
        assert rec.with_brake_lights(["x", 3, None], bng) == []
    assert bng.vehicles.current_calls == 0 and bng.clock.rt == 0
    print("None / non-dict traffic: [] and no lookup")


WATCHDOG_S = 5.0  # per case; a hang fails the case instead of stalling the suite
TICK_BOUND_S = 0.5  # one recorder tick incl. a failed lookup must finish within this


def watchdog(fn=None, *, limit_s: float = WATCHDOG_S):
    """Run one case on a daemon thread; fail if it does not finish within ``limit_s``."""
    if fn is None:
        return lambda f: watchdog(f, limit_s=limit_s)

    def run() -> None:
        box: dict = {}

        def body() -> None:
            try:
                fn()
            except BaseException as exc:  # noqa: BLE001
                box["exc"] = exc

        th = threading.Thread(target=body, name=fn.__name__, daemon=True)
        th.start()
        th.join(limit_s)
        if th.is_alive():
            raise AssertionError(f"{fn.__name__}: hung > {limit_s}s (blocking recv?)")
        if "exc" in box:
            raise box["exc"]
    run.__name__ = fn.__name__
    run.__doc__ = fn.__doc__
    return run


class Conn:
    """beamngpy 1.36 ``Connection`` reduced to its wire: ``send`` stamps an id; the game writes
    replies onto the socket in the order it answers; ``recv(req_id)`` returns a buffered reply
    for that id, else BLOCKS reading the socket, returns its own id and parks every other id in
    ``received_messages`` (connection.py:237-259; Response.recv :305-313). No timeout: a reply
    that never comes blocks forever, as on a stalled sim."""

    def __init__(self, handler) -> None:
        self.handler = handler
        self.req_id = 0
        self.wire: list[tuple[int, object]] = []
        self.held: list[tuple[int, object, int]] = []  # written late: (rid, msg, sends to skip)
        self.received_messages: dict[int, object] = {}
        self.cond = threading.Condition()
        self.timeout_s: float | None = None  # socket timeout: a wait that expires raises socket.timeout
        self.blocking = 0  # recv calls that found the wire empty (a real wait)

    def deliver(self, rid: int, msg: object) -> None:
        with self.cond:
            self.wire.append((rid, msg))
            self.cond.notify_all()

    def send(self, data: dict) -> "Resp":
        rid = self.req_id
        self.req_id += 1
        with self.cond:
            late = [(r, m) for r, m, skip in self.held if skip <= 0]
            self.held = [(r, m, skip - 1) for r, m, skip in self.held if skip > 0]
        for item in late:  # a held reply reaches the socket before this request's reply
            self.deliver(*item)
        how, msg = self.handler(dict(data), rid)
        if how == "now":
            self.deliver(rid, msg)
        elif how == "next":  # skip the failing get_current; lands after the NEXT TICK's first request
            with self.cond:
                self.held.append((rid, msg, 1))
        # "never" / "timer": the handler delivers (or not) itself
        return Resp(self, rid)

    def recv(self, req_id: int):
        if req_id in self.received_messages:
            return self.received_messages.pop(req_id)
        while True:
            with self.cond:
                if not self.wire:
                    self.blocking += 1
                    if self.timeout_s is not None and not self.cond.wait_for(lambda: bool(self.wire), self.timeout_s):
                        raise socket.timeout("timed out")
                while not self.wire:
                    self.cond.wait()
                rid, msg = self.wire.pop(0)
            if rid == req_id:
                return msg
            self.received_messages[rid] = msg


class Resp:
    """beamngpy 1.36 ``Response``: same attribute names (``connection``, ``req_id``)."""

    def __init__(self, connection: Conn, req_id: int) -> None:
        self.connection, self.req_id = connection, req_id

    def recv(self, type: str | None = None) -> dict:  # noqa: A002 - beamngpy's name
        msg = self.connection.recv(self.req_id)
        if isinstance(msg, Exception):
            raise msg
        if type and msg["type"] != type:
            raise ValueError(f"Got {msg['type']} but expected {type}")
        return msg


class WireBng:
    """GE socket shared by the traffic Lua read, GetCurrentVehicles and GetPlayerVehicleID.
    ``player`` = how the player-id reply comes: now | next (after the next request) | never | timer."""

    def __init__(self, player: str, delay_s: float = 0.0) -> None:
        self.player, self.delay_s = player, delay_s
        self.fail_current = True
        self.tick = 0
        self.conn = Conn(self._answer)
        self.vehicles = types.SimpleNamespace(get_current=self._get_current,
                                              get_player_vehicle_id=self._player)
        self.ego = WireEgo()
        self.player_ids: list[int] = []
        self.parked: list[tuple[int, object]] = []  # "hold": replies the game has not written yet
        self.sent_types: list[str] = []

    def release(self) -> None:
        """The stalled sim catches up: every held player-id reply reaches the socket."""
        parked, self.parked = self.parked, []
        for rid, msg in parked:
            self.conn.deliver(rid, msg)

    def _answer(self, data: dict, rid: int):
        kind = data["type"]
        self.sent_types.append(kind)
        if kind == "GetPlayerVehicleID":
            msg = {"type": "getPlayerVehicleID", "id": "0", "vid": "ego"}
            self.player_ids.append(rid)
            if self.player == "timer":
                threading.Timer(self.delay_s, self.conn.deliver, (rid, msg)).start()
            if self.player == "hold":
                self.parked.append((rid, msg))
            return self.player, msg
        if kind == "GetCurrentVehicles":
            if self.fail_current:
                return "now", BNGError("GetCurrentVehicles failed (sim stalled)")
            return "now", {"type": "GetCurrentVehicles", "result": {"ego": {}, "gvd_traffic_0": {}}}
        if kind == "QueueLuaCommandGE":
            blob = [{"name": "gvd_traffic_0", "pos": [1.0, float(self.tick), 0.5],
                     "vel": [0.0, 1.0, 0.0], "dir": [0.0, 1.0, 0.0]}]
            return "now", {"type": "ExecutedLuaChunkGE", "resp": json.dumps(blob)}
        raise AssertionError(kind)

    def _send(self, data: dict) -> Resp:
        return self.conn.send(data)

    def _get_current(self, include_config: bool = True) -> dict:
        resp = self.conn.send({"type": "GetCurrentVehicles"}).recv("GetCurrentVehicles")
        return {vid: TrafficVeh(Frames(), vid, 0, False) for vid in resp["result"]}

    def _player(self) -> dict:
        resp = self.conn.send({"type": "GetPlayerVehicleID"}).recv("getPlayerVehicleID")
        return {"id": int(resp["id"]), "vid": resp["vid"]}


class WireEgo:
    def __init__(self) -> None:
        self.vid = "ego"
        self.state: dict = {}
        self.n = 0
        self.conn = Conn(lambda d, rid: ("now", {"type": "ExecutedLuaChunkVE", "resp": json.dumps({"n": self.n})}))

    def _send(self, data: dict) -> Resp:
        return self.conn.send(data)

    def poll_sensors(self) -> None:
        self.n += 1
        self.state = {"pos": [0.0, float(self.n), 0.0], "dir": [0.0, 1.0, 0.0], "vel": [0.0, 1.0, 0.0],
                      "time": float(self.n)}


def _wire_tick(bng: WireBng, tick_no: int) -> float:
    """One recorder poll block on the wire fake; returns its wall time. Replies must match their ids."""
    bng.tick = tick_no
    t0 = time.perf_counter()
    sample, probe, reply = collect._read_vehicle_ctl(
        bng.ego, bng, control_log.VE_PROBE, control_log.TRAFFIC_CHUNK, pipelined=True,
    )
    traffic = control_log.parse_traffic(reply)
    assert traffic is not None and traffic[0]["pos"][1] == float(tick_no), (tick_no, reply)
    assert sample.get("sim_t") == float(bng.ego.n), sample
    assert json.loads(probe) == {"n": bng.ego.n - 1}, probe  # answered for this tick's request
    rows = rec.with_brake_lights(traffic, bng)
    assert [r["brake_lights"] for r in rows] == [None]
    return time.perf_counter() - t0


def _no_player_reply_left(bng: WireBng) -> None:
    left = {rid for rid in bng.conn.received_messages if rid in bng.player_ids}
    assert not left, f"abandoned player-id reply still buffered: {left}"
    assert not any(isinstance(m, dict) and m.get("type") == "getPlayerVehicleID"
                   for m in bng.conn.received_messages.values()), bng.conn.received_messages


def _recovers(bng: WireBng, tick_no: int) -> None:
    """Lookup works again; its own player id is read, nothing stale is used."""
    bng.fail_current = False
    bng.player = "now"
    _wire_tick(bng, tick_no)
    handles = rec._connected_by_name(bng)
    assert set(handles) == {"gvd_traffic_0"}, handles


@watchdog
def check_lost_player_reply_does_not_block() -> None:
    """(a) get_current fails and the sent-ahead player-id reply never arrives."""
    getattr(rec, "_ABANDONED", []).clear()  # module state from earlier cases (absent on main)
    with _beamngpy():
        bng = WireBng("never")
        for tick_no in range(4):
            dt = _wire_tick(bng, tick_no)
            assert dt < TICK_BOUND_S, f"tick {tick_no} took {dt:.3f}s"
        assert bng.conn.received_messages == {}, bng.conn.received_messages  # nothing parked meanwhile
        _recovers(bng, 10)
        _no_player_reply_left(bng)
    print("lost player-id reply: every tick within bound, next ego/probe/traffic replies match their ids")


@watchdog
def check_late_player_reply_dropped() -> None:
    """(b) the player-id reply reaches the socket only after the next tick's traffic request,
    i.e. after the lookup gave up on it; it must be dropped, never read as another reply."""
    getattr(rec, "_ABANDONED", []).clear()  # module state from earlier cases (absent on main)
    with _beamngpy():
        bng = WireBng("next")
        for tick_no in range(3):
            assert _wire_tick(bng, tick_no) < TICK_BOUND_S
            _no_player_reply_left(bng)
        _recovers(bng, 10)
        _no_player_reply_left(bng)
    print("late player-id reply: parked by id, then dropped; never read as another reply")


@watchdog
def check_player_reply_past_bound_dropped() -> None:
    """(c) the player-id reply turns up 0.3 s later, after the tick has moved on."""
    getattr(rec, "_ABANDONED", []).clear()  # module state from earlier cases (absent on main)
    with _beamngpy():
        bng = WireBng("timer", delay_s=0.3)
        dt = _wire_tick(bng, 0)
        assert dt < 0.3 * 0.5, f"tick waited for the delayed reply: {dt:.3f}s"
        time.sleep(0.45)  # now it is on the socket
        assert _wire_tick(bng, 1) < TICK_BOUND_S
        _no_player_reply_left(bng)
        _recovers(bng, 10)
        _no_player_reply_left(bng)
    print("player-id reply past the bound: tick did not wait; reply dropped when it arrived")


CAP = 64


def _stale(bng: WireBng) -> int:
    return sum(1 for m in bng.conn.received_messages.values()
               if isinstance(m, dict) and m.get("type") == "getPlayerVehicleID")


def _lookup_once(bng: WireBng) -> bool:
    """One traffic lookup; True when the player id was sent ahead of get_current."""
    k = len(bng.sent_types)
    rec.with_brake_lights([{"name": "gvd_traffic_0", "pos": [0.0, 1.0, 0.0]}], bng)
    sent = bng.sent_types[k:]
    return "GetPlayerVehicleID" in sent and "GetCurrentVehicles" in sent and \
        sent.index("GetPlayerVehicleID") < sent.index("GetCurrentVehicles")


@watchdog(limit_s=120.0)
def check_abandoned_cap_goes_serial_then_resumes() -> None:
    """N faults (replies held by a stalled sim, released every 97): stale + abandoned <= 64 after
    every call; serial while at the cap; pipelined again once the set drains."""
    summary = {}
    for n in (63, 64, 65, 200, 10000):
        abandoned = getattr(rec, "_ABANDONED", [])
        abandoned.clear()
        with _beamngpy():
            bng = WireBng("hold")
            worst = serial_calls = 0
            for i in range(n):
                if i and i % 97 == 0:
                    bng.release()
                at_cap = len(getattr(rec, "_ABANDONED", [])) >= CAP
                ahead = _lookup_once(bng)
                total = _stale(bng) + len(getattr(rec, "_ABANDONED", []))
                worst = max(worst, total)
                assert total <= CAP, f"N={n} fault {i}: stale+abandoned={total} > {CAP}"
                if at_cap:
                    assert not ahead, f"N={n} fault {i}: sent ahead while at the cap"
                    serial_calls += 1
                else:
                    assert ahead, f"N={n} fault {i}: below the cap but not pipelined"
            bng.release()
            bng.fail_current = False
            bng.player = "now"
            first = _lookup_once(bng)  # parks the released replies, sweeps them
            resumed = _lookup_once(bng)
            assert _stale(bng) == 0 and len(getattr(rec, "_ABANDONED", [])) == 0, (n, _stale(bng))
            assert resumed, f"N={n}: pipelining did not resume after the set drained"
            assert set(rec._connected_by_name(bng)) == {"gvd_traffic_0"}
        summary[n] = (worst, serial_calls, first)
    print("abandoned cap: N -> (max stale+abandoned, serial calls at cap, sent-ahead on recovery):", summary)


def _clear_module_state() -> None:
    for name in ("_ABANDONED", "_RETIRED"):
        getattr(rec, name, []).clear()  # module state from earlier cases (absent on main)


def _healthy(bng: WireBng) -> None:
    bng.fail_current = False
    bng.player = "now"


@watchdog
def check_lost_replies_free_their_slots() -> None:
    """F1 (Breaker: _stalled_and_lost(64)). 64 player-id replies are lost for good (socket reset),
    then the sim is healthy. The set must not stay full: one serial round trip retires the lost
    ids, the next lookup sends ahead again; nothing stale is ever matched or left parked."""
    _clear_module_state()
    with _beamngpy():
        bng = WireBng("never")
        for tick_no in range(CAP):
            assert _wire_tick(bng, tick_no) < TICK_BOUND_S
        assert len(rec._ABANDONED) == CAP, len(rec._ABANDONED)
        _healthy(bng)
        _wire_tick(bng, 100)  # at the cap: serial lookup, replies match their own ids
        assert len(rec._ABANDONED) <= CAP and len(getattr(rec, "_RETIRED", [])) <= CAP
        resumed = _lookup_once(bng)
        assert resumed, f"still serial after a good round trip, len(_ABANDONED)={len(rec._ABANDONED)}"
        assert len(rec._ABANDONED) == 0, len(rec._ABANDONED)
        _wire_tick(bng, 101)  # ego/probe/traffic replies still match their ids on the next ticks
        _no_player_reply_left(bng)
        # a retired id whose reply does turn up after all is swept, not parked for good
        late = bng.player_ids[0]
        bng.conn.deliver(late, {"type": "getPlayerVehicleID", "id": "0", "vid": "ego"})
        bng.conn.send({"type": "QueueLuaCommandGE"}).recv()  # another reader parks it
        rec.with_brake_lights([{"name": "gvd_traffic_0", "pos": [0.0, 1.0, 0.0]}], bng)
        assert late not in bng.conn.received_messages, "late reply of a retired id left parked"
    print("lost replies: set full at 64, one serial round trip frees it, pipelining resumes, no stale match")


@watchdog
def check_player_wait_timeout_is_not_waited_twice() -> None:
    """F2 (Breaker). get_current answers, the sent-ahead player-id wait times out. Main waits once
    for the player id; so must we: no second (serial) blocking wait, reply abandoned not read."""
    _clear_module_state()
    with _beamngpy():
        bng = WireBng("never")
        bng.fail_current = False
        bng.conn.timeout_s = 0.05
        handles = rec._connected_by_name(bng)
        assert bng.conn.blocking <= 1, f"{bng.conn.blocking} blocking waits for the player id (main: 1)"
        assert bng.sent_types.count("GetPlayerVehicleID") == 1, bng.sent_types  # no serial retry sent
        assert len(rec._ABANDONED) == 1, rec._ABANDONED  # the lost reply is tracked, not leaked
        # player unknown, as when main's own ask fails: the ego is not excluded, but a traffic row
        # only ever looks up its own name
        assert "gvd_traffic_0" in handles, handles
        # a reply that turns up later is parked by id and swept; never read as another reply
        bng.conn.deliver(bng.player_ids[0], {"type": "getPlayerVehicleID", "id": "0", "vid": "ego"})
        _healthy(bng)
        _wire_tick(bng, 5)
        _no_player_reply_left(bng)
    print("player-id wait timeout: one blocking wait (as main), reply abandoned, next ticks match their ids")


@watchdog(limit_s=60.0)
def check_reclaim_keeps_older_lost_ids_tracked() -> None:
    """Breaker mutant m016. A reclaim first sweeps the abandoned replies that did arrive, then retires
    only what is still missing. Arrived replies must not take ``_RETIRED`` slots (newest 64 kept)
    from older ids still unanswered, or those ids are forgotten and their late reply stays parked."""
    _clear_module_state()
    with _beamngpy():
        bng = WireBng("never")
        for tick_no in range(CAP):  # batch A: 64 replies lost for good
            _wire_tick(bng, tick_no)
        lost = list(bng.player_ids)
        _healthy(bng)
        _wire_tick(bng, 100)  # serial round trip at the cap: A retired
        assert sorted(r for _c, r in rec._RETIRED) == sorted(lost), rec._RETIRED
        bng.fail_current, bng.player = True, "hold"
        for tick_no in range(CAP):  # batch B: 64 more faults, replies held by a stalled sim
            _wire_tick(bng, 200 + tick_no)
        assert len(rec._ABANDONED) == CAP, len(rec._ABANDONED)
        held = bng.player_ids[-CAP:]
        bng.release()  # B replies reach the socket, behind nothing
        _healthy(bng)
        assert not _lookup_once(bng)  # at the cap: serial; get_current parks every B reply, then reclaim
        retired = sorted(r for _c, r in rec._RETIRED)
        assert retired == sorted(lost), f"older lost ids dropped from _RETIRED: {len(set(lost) - set(retired))}"
        assert len(rec._ABANDONED) == 0 and not set(held) & set(bng.conn.received_messages)
        late = lost[0]  # a batch-A reply turns up after all: still swept, not parked for good
        bng.conn.deliver(late, {"type": "getPlayerVehicleID", "id": "0", "vid": "ego"})
        bng.conn.send({"type": "QueueLuaCommandGE"}).recv()  # another reader parks it
        rec.with_brake_lights([{"name": "gvd_traffic_0", "pos": [0.0, 1.0, 0.0]}], bng)
        assert late not in bng.conn.received_messages, "late reply of an older retired id left parked"
        _no_player_reply_left(bng)
    print("reclaim: arrived replies swept first; all 64 older lost ids stay retired and their late reply is swept")


@watchdog
def check_failed_serial_ask_frees_no_slot() -> None:
    """Breaker mutant m089. Only a serial player-id round trip that WORKED proves the missing replies
    lost. At the cap with no player-id reply (API without ``get_player_vehicle_id``) nothing is
    retired: the set stays full and lookups stay serial until a real round trip succeeds."""
    _clear_module_state()
    with _beamngpy():
        bng = WireBng("never")
        for tick_no in range(CAP):
            _wire_tick(bng, tick_no)
        _healthy(bng)
        bng.vehicles = types.SimpleNamespace(get_current=bng._get_current)  # no player-id call at all
        for _ in range(2):
            assert not _lookup_once(bng), "sent ahead while at the cap"
            assert len(rec._ABANDONED) == CAP and rec._RETIRED == [], (len(rec._ABANDONED), len(rec._RETIRED))
        bng.vehicles.get_player_vehicle_id = bng._player  # a real serial round trip works
        assert not _lookup_once(bng)
        assert len(rec._ABANDONED) == 0 and len(rec._RETIRED) == CAP, (len(rec._ABANDONED), len(rec._RETIRED))
        assert _lookup_once(bng), "pipelining did not resume after a working round trip"
    print("failed serial ask: no slot freed (64 stay abandoned, serial); a working round trip frees them")


def check_version_gate_is_ascii_only() -> None:
    """F3 (Breaker): ``\\d`` accepts non-ASCII digits, so '1.36.\u0663' passed as 1.36.x."""
    for version, ok in (("1.36", True), ("1.36.0", True), (" 1.36.12 ", True), ("1.36.\u0663", False),
                        ("1.36.\u0661\u0662", False), ("1.35.1", False), ("1.360", False)):
        with _beamngpy(version):
            assert rec._beamngpy_136() is ok, (version, "recorder")
        assert collect._beamngpy_pipeline_ok(version) is ok, (version, "collect")
    with _NoBeamngpy():  # Breaker mutant m070: the gate is a real bool, also with no BeamNGpy installed
        assert rec._beamngpy_136() is False
    print("version gate: ASCII digits only (recorder and collect agree)")


class Spy:
    """Public attributes only. ANY get or set of an underscore name (other than dunders) or of
    ``received_messages`` is logged in ``touched`` and raises: on a non-1.36 BeamNGpy the
    recorder must not reach into private connection state."""

    def __init__(self, label: str, touched: list, **public) -> None:
        object.__setattr__(self, "__dict__", {"label__": label, "touched__": touched, **public})

    def __getattribute__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            return object.__getattribute__(self, name)
        d = object.__getattribute__(self, "__dict__")
        if name.startswith("_") or name == "received_messages":
            d["touched__"].append(f"get {d['label__']}.{name}")
            raise AssertionError(f"private access {d['label__']}.{name}")
        if name in d:
            return d[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value) -> None:
        d = object.__getattribute__(self, "__dict__")
        if name.startswith("_") or name == "received_messages":
            d["touched__"].append(f"set {d['label__']}.{name}")
            raise AssertionError(f"private write {d['label__']}.{name}")
        d[name] = value


def _spy_world(touched: list, n_cars: int, fail_current: bool):
    state = {"fail": fail_current, "player_calls": 0}

    def traffic_veh(i: int) -> Spy:
        sensors = Sensors()
        sensors["electrics"] = types.SimpleNamespace(data={})
        veh = Spy(f"traffic{i}", touched, name=f"gvd_traffic_{i}", vid=f"gvd_traffic_{i}", sensors=sensors)
        def poll() -> None:
            sensors["electrics"].data["brake_lights"] = i % 2 * 2
        veh.poll_sensors = poll
        return veh

    cars = {f"gvd_traffic_{i}": traffic_veh(i) for i in range(n_cars)}

    def get_current(include_config: bool = True) -> dict:
        if state["fail"]:
            raise BNGError("GetCurrentVehicles failed")
        return {"ego": object(), **cars}

    def player() -> dict:
        state["player_calls"] += 1
        return {"id": 0, "vid": "ego"}

    blob = json.dumps([{"name": n, "pos": [1.0, 2.0, 0.5], "vel": [0.0, 1.0, 0.0], "dir": [0.0, 1.0, 0.0]}
                       for n in cars])
    bng = Spy("bng", touched,
              vehicles=Spy("bng.vehicles", touched, get_current=get_current, get_player_vehicle_id=player),
              queue_lua_command=lambda cmd, resp=False: blob if "getObjectCount" in cmd else None)
    ego_state: dict = {}
    ego = Spy("ego", touched, vid="ego", state=ego_state,
              queue_lua_command=lambda cmd, resp=False: json.dumps({}))
    ego.poll_sensors = lambda: ego_state.update({"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0],
                                                 "vel": [0.0, 1.0, 0.0], "time": 1.0})
    return bng, ego, state


class _NoBeamngpy:
    """``import beamngpy`` raises ImportError (no BeamNGpy installed)."""

    def __enter__(self):
        self.old = {k: sys.modules.get(k) for k in ("beamngpy", "beamngpy.sensors")}
        sys.modules["beamngpy"] = None  # type: ignore[assignment]
        sys.modules["beamngpy.sensors"] = None  # type: ignore[assignment]
        return self

    def __exit__(self, *exc) -> None:
        for key, value in self.old.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def check_fallback_never_touches_private_connection() -> None:
    """Non-1.36 BeamNGpy (1.35.1, None, garbage, not installed): traffic reads with 0 and 2 cars and a
    failing get_current never get/set an underscore attribute or ``received_messages``; a pre-seeded
    abandoned entry (as after a version flip) is left alone."""
    abandoned = getattr(rec, "_ABANDONED", None)
    seen = []
    try:
        for version in ("1.35.1", None, "garbage", "1.36x", "", "missing"):
            touched: list[str] = []
            seed_conn = Spy("seeded_connection", touched)
            if abandoned is not None:
                abandoned[:] = [(seed_conn, 5)]
            ctx = _NoBeamngpy() if version == "missing" else _beamngpy(version)  # type: ignore[arg-type]
            with ctx:
                pipelined = collect._beamngpy_pipeline_ok(None if version == "missing" else version)
                assert pipelined is False
                for n_cars, fail in ((0, False), (2, False), (2, True), (2, False)):
                    bng, ego, state = _spy_world(touched, n_cars, fail)
                    sample, _probe, reply = collect._read_vehicle_ctl(
                        ego, bng, control_log.VE_PROBE, control_log.TRAFFIC_CHUNK, pipelined=pipelined)
                    traffic = control_log.parse_traffic(reply)
                    assert traffic is not None and len(traffic) == n_cars, (version, n_cars, reply)
                    rows = rec.with_brake_lights(traffic, bng)
                    lamps = [r["brake_lights"] for r in rows]
                    want = [None] * n_cars if fail else [i % 2 * 2 for i in range(n_cars)]
                    assert lamps == want, (version, n_cars, fail, lamps)
                    assert state["player_calls"] == (1 if n_cars and not fail else 0), (version, state)
                assert rec.with_brake_lights(None, bng) == [] and rec.with_brake_lights([], bng) == []
            assert touched == [], f"version {version!r}: private access {touched}"
            if abandoned is not None:
                assert abandoned == [(seed_conn, 5)], (version, abandoned)
            seen.append(version)
    finally:
        if abandoned is not None:
            abandoned.clear()  # never leak the seeded entry into later cases
    print(f"fallback (beamngpy {seen}): no private attribute or received_messages touched; seeded entry untouched")


def check_lamps_skipped_counted() -> None:
    """Each empty-traffic skip (no dict rows -> no lookup) adds 1 to stats["lamps_skipped"]."""
    with _beamngpy():
        bng = Bng(2, connected=True)
        stats: dict = {"traffic_reads": 0, "lamps_skipped": 0}
        assert rec.with_brake_lights([], bng, stats) == []
        assert rec.with_brake_lights(None, bng, stats=stats) == []
        assert rec.with_brake_lights(["junk", 3], bng, stats) == []
        assert stats["lamps_skipped"] == 3, stats
        rows = rec.with_brake_lights([{"name": "gvd_traffic_0"}], bng, stats)
        assert [r["brake_lights"] for r in rows] == [0]
        assert stats["lamps_skipped"] == 3, stats  # a real lookup is not a skip
        fresh: dict = {}
        rec.with_brake_lights([], bng, fresh)
        assert fresh == {"lamps_skipped": 1}, fresh
        assert rec.with_brake_lights([], bng) == []  # stats stays optional
    print("lamps_skipped counts empty-traffic skips only")


# Rows from main 6bbddf0 recorder_v4.with_brake_lights for fallback_rows() (beamngpy 1.35.1, no
# send-ahead). Regenerate only with /workspace/swarm/swarm-2/probes/vehpoll_fallback_golden.py.
MAIN_6BBDDF0_FALLBACK = (
    '{"calls": ["get_current", "get_player_vehicle_id"], "rows": [{"brake_lights": 0, "dims_source": "oobb", "heading_rad": 0.0, "height_m": 1.5, "id": 10, "length_m": 4.5, "name": "gvd_traffic_0", "pos": [0.5, 0.0, 0.25], "vel": [0.0, 2.0, 0.0], "width_m": 1.9}, {"brake_lights": 2, "dims_source": "oobb", "heading_rad": 0.1, "height_m": 1.5, "id": 11, "length_m": 4.5, "name": "gvd_traffic_1", "pos": [0.5, 1.0, 0.25], "vel": [0.0, 2.0, 0.0], "width_m": 1.9}, {"brake_lights": 0, "dims_source": "oobb", "heading_rad": 0.2, "height_m": 1.5, "id": 12, "length_m": 4.5, "name": "gvd_traffic_2", "pos": [0.5, 2.0, 0.25], "vel": [0.0, 2.0, 0.0], "width_m": 1.9}, {"brake_lights": 2, "dims_source": "oobb", "heading_rad": 0.30000000000000004, "height_m": 1.5, "id": 13, "length_m": 4.5, "name": "gvd_traffic_3", "pos": [0.5, 3.0, 0.25], "vel": [0.0, 2.0, 0.0], "width_m": 1.9}, {"brake_lights": null, "id": 99, "name": "ego"}, {"brake_lights": null, "id": 100, "name": ""}, {"brake_lights": null, "id": 101, "name": "ghost"}], "sent": []}'
)


def fallback_rows(module) -> str:
    """Serialized traffic rows and the lookup call order with a non-1.36 beamngpy."""
    bng = Bng(4, connected=True)
    api = bng.vehicles
    calls: list[str] = []
    real_current, real_player = api.get_current, api.get_player_vehicle_id
    api.get_current = lambda **kw: (calls.append("get_current"), real_current(**kw))[1]
    api.get_player_vehicle_id = lambda: (calls.append("get_player_vehicle_id"), real_player())[1]
    cars = [{"name": c.name, "id": 10 + i, "pos": [0.5, float(i), 0.25], "vel": [0.0, 2.0, 0.0],
             "heading_rad": 0.1 * i, "length_m": 4.5, "width_m": 1.9, "height_m": 1.5, "dims_source": "oobb"}
            for i, c in enumerate(bng.cars)]
    cars += [{"name": "ego", "id": 99}, {"name": "", "id": 100}, "junk", {"name": "ghost", "id": 101}]
    rows = module.with_brake_lights(cars, bng)
    return json.dumps({"rows": rows, "calls": calls, "sent": bng.sent}, sort_keys=True)


def check_fallback_is_byte_identical_to_main() -> None:
    with _beamngpy("1.35.1"):
        got = fallback_rows(rec)
    assert got == MAIN_6BBDDF0_FALLBACK, f"\n got: {got}\nmain: {MAIN_6BBDDF0_FALLBACK}"
    print("beamngpy 1.35.1: rows and lookup calls byte-identical to main 6bbddf0")


def main() -> None:
    check_empty_traffic_read_costs_no_extra_frame()
    check_traffic_read_bounded_by_count()
    check_lamps_same_on_both_paths()
    check_player_id_reply_failure_falls_back()
    check_non_dict_rows_dropped_without_lookup()
    check_lost_player_reply_does_not_block()
    check_late_player_reply_dropped()
    check_player_reply_past_bound_dropped()
    check_abandoned_cap_goes_serial_then_resumes()
    check_lost_replies_free_their_slots()
    check_player_wait_timeout_is_not_waited_twice()
    check_reclaim_keeps_older_lost_ids_tracked()
    check_failed_serial_ask_frees_no_slot()
    check_version_gate_is_ascii_only()
    check_fallback_is_byte_identical_to_main()
    check_fallback_never_touches_private_connection()
    check_lamps_skipped_counted()
    print("test_recorder_veh_poll: OK")


if __name__ == "__main__":
    main()
