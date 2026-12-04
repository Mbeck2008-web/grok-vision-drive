#!/usr/bin/env python3
"""Traffic brake-light lookups: round-trip counts and lamp stamps (gvd/recorder-veh-fast).

Fakes count BeamNG round-trips (one wait for a game frame each). On main
every 0.5 s traffic read paid ``vehicles.get_current`` + ``get_player_vehicle_id``
(2 waits) even with no cars, and on beamngpy 1.36 each handle it returns is
unconnected, so the lamp read raised ``Not connected`` and was null anyway.

Pins:
* empty traffic -> 0 lookup round-trips;
* an unconnected / missing car is not looked up again on every read
  (once per ``LAMP_RETRY_S``);
* connected cars: one lookup per ``HANDLE_TTL_S`` plus exactly N lamp reads
  per traffic read;
* each lamp value is read in the call that writes it and carries that
  call's stamp; a lamp not read now is null with a null stamp, never an
  older value relabelled.
The collector check runs ``collect.main`` on the BeamNGpy 1.36 wire fake from
``test_collect_tick`` and counts waits per tick.
"""
from __future__ import annotations

import contextlib
import io
import json
import socket
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import python.collect.recorder_v4 as rec  # noqa: E402


class BNGError(Exception):
    pass


class _Electrics:
    def __init__(self) -> None:
        self.data: dict = {}


class _Sensors:
    """beamngpy-like: ``__getitem__`` raises KeyError, no ``__contains__`` reliance."""

    def __init__(self) -> None:
        self._data: dict = {}

    def __getitem__(self, key: str):
        return self._data[key]

    def attach(self, name: str, sensor: object) -> None:
        self._data[name] = sensor


@contextlib.contextmanager
def _fake_beamngpy():
    sensors = types.ModuleType("beamngpy.sensors")
    sensors.Electrics = _Electrics
    sensors.Damage = type("Damage", (), {})
    beamngpy = types.ModuleType("beamngpy")
    beamngpy.sensors = sensors
    old = {key: sys.modules.get(key) for key in ("beamngpy", "beamngpy.sensors")}
    sys.modules["beamngpy"] = beamngpy
    sys.modules["beamngpy.sensors"] = sensors
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


def _lamp(sim_t: float) -> int:
    """Flips every 0.5 s of sim time, so a value from another read cannot match."""
    return int(round(sim_t / 0.5)) % 2


class _Car:
    """A handle as ``get_current`` returns it: fresh object on every lookup."""

    def __init__(self, bng: "_RtBng", name: str, connected: bool) -> None:
        self.bng, self.name, self.connected = bng, name, connected
        self.epoch = bng.epoch
        self.sensors = _Sensors()

    def is_connected(self) -> bool:
        return self.connected  # a stale handle still says True (its socket object exists)

    def poll_sensors(self) -> None:
        if not self.connected or self.epoch != self.bng.epoch:  # 1.36: raises before sending
            raise BNGError("Not connected to the vehicle!")
        self.bng.rt += 1
        self.bng.calls.append(f"car:{self.name}")
        if self.name in self.bng.fail_poll:
            raise RuntimeError("socket dropped")
        el = self.sensors["electrics"]
        el.data["brake_lights"] = _lamp(self.bng.sim_t)
        self.state = {"time": self.bng.sim_t}  # beamngpy State: same request as Electrics


class _Api:
    def __init__(self, bng: "_RtBng") -> None:
        self.bng = bng

    def get_current(self, include_config: bool = True):
        assert include_config is False
        self.bng.rt += 1
        self.bng.calls.append("get_current")
        if self.bng.down:
            raise ConnectionResetError("GE socket closed")  # fails at once, no wait
        if self.bng.lose_lookup:
            sock = self.bng.connection.skt.skt
            if sock.timeout is None or sock.timeout > HANG_BOUND_S:
                self.bng.hangs += 1  # a real socket would block here (main: forever / widened timeout)
                raise _Hang("lookup reply lost and the wait is not bounded")
            raise socket.timeout("timed out")
        out = {"ego": _Car(self.bng, "ego", True)}
        for name, kind in self.bng.cars.items():
            if kind != "missing":
                out[name] = _Car(self.bng, name, kind == "connected")
                if kind == "noflag":  # no usable is_connected(): only the poll says "Not connected"
                    out[name].is_connected = None
        return out

    def get_player_vehicle_id(self):
        self.bng.rt += 1
        self.bng.calls.append("player_id")
        return {"id": 1, "vid": "ego"}


class _Hang(Exception):
    pass


# A lookup wait longer than this counts as a hang (main: the widened socket timeout, or none).
HANG_BOUND_S = 5.0


class _Sock:
    """socket.socket's timeout API only (beamngpy 1.36: bng.connection.skt.skt)."""

    def __init__(self, timeout) -> None:
        self.timeout = timeout
        self.sets: list = []

    def gettimeout(self):
        return self.timeout

    def settimeout(self, value) -> None:
        self.sets.append(value)
        self.timeout = value


class _RtBng:
    def __init__(self, cars: dict[str, str], socket_timeout=300.0) -> None:
        self.cars = dict(cars)  # name -> connected | unconnected | missing
        self.lose_lookup = False
        self.down = False
        self.hangs = 0
        self.epoch = 0  # bumped on a GE reconnect: older handles are dead
        sock = _Sock(socket_timeout)
        self.connection = types.SimpleNamespace(skt=types.SimpleNamespace(skt=sock))
        self.rt = 0
        self.calls: list[str] = []
        self.sim_t = 0.0
        self.fail_poll: set[str] = set()
        self.vehicles = _Api(self)


def _rows(names) -> list[dict]:
    return [{"name": n, "pos": [0.0, 1.0, 0.0], "vel": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0]} for n in names]


def _reads(bng: _RtBng, names, times, log: list | None = None):
    out = []
    buf = io.StringIO()
    with _fake_beamngpy(), contextlib.redirect_stdout(buf):
        for t in times:
            bng.sim_t = t
            out.append(rec.with_brake_lights(_rows(names), bng, now=t))
    if log is not None:
        log.extend(buf.getvalue().splitlines())
    return out


TIMES_30S = [k * 0.5 for k in range(60)]  # 60 traffic reads, 0 .. 29.5 s


def check_empty_traffic_no_lookup() -> None:
    rec.reset_lamp_cache()
    bng = _RtBng({"gvd_traffic_0": "connected"})
    with _fake_beamngpy():
        for k in range(20):
            assert rec.with_brake_lights([], bng, now=k * 0.5) == []
            assert rec.with_brake_lights(None, bng, now=k * 0.5) == []
    assert bng.rt == 0, bng.calls
    print(f"empty traffic: 40 reads, round-trips={bng.rt}")


def check_unconnected_not_requeried() -> None:
    rec.reset_lamp_cache()
    names = [f"gvd_traffic_{i}" for i in range(4)]
    bng = _RtBng({n: "unconnected" for n in names})
    rec._ELECTRICS_LOGGED.clear()
    log: list = []
    got = _reads(bng, names, TIMES_30S, log)
    # Caught from is_connected() before any attach/poll: one clear line, no poll failure.
    assert [x for x in log if "is not connected" in x] and not [x for x in log if "poll failed" in x], log
    assert bng.rt == 2, (bng.rt, bng.calls)  # one lookup for 60 reads
    for rows in got:
        assert [r["name"] for r in rows] == names
        assert all(r["brake_lights"] is None and r["brake_lights_t"] is None for r in rows), rows
    _reads(bng, names, [rec.LAMP_RETRY_S])  # retry is due: one more lookup
    assert bng.rt == 4, bng.calls
    print(f"4 unconnected cars: 60 reads in 30 s, round-trips=2 (main: 120)")


def check_noflag_unconnected_not_requeried() -> None:
    """A handle with no is_connected() whose poll raises Not connected is backed off too."""
    rec.reset_lamp_cache()
    bng = _RtBng({"gvd_traffic_0": "noflag"})
    got = _reads(bng, ["gvd_traffic_0"], TIMES_30S)
    assert bng.rt == 2, bng.calls
    assert all(r[0]["brake_lights"] is None and r[0]["brake_lights_t"] is None for r in got)
    print("unconnected handle without is_connected: 60 reads, round-trips=2")


def check_missing_handle_not_requeried() -> None:
    rec.reset_lamp_cache()
    bng = _RtBng({"gvd_traffic_0": "missing"})
    got = _reads(bng, ["gvd_traffic_0"], TIMES_30S)
    assert bng.rt == 2, bng.calls
    assert all(r[0]["brake_lights"] is None and r[0]["brake_lights_t"] is None for r in got)
    print("scenetree car with no handle: 60 reads, round-trips=2")


def check_connected_counts() -> None:
    rec.reset_lamp_cache()
    names = ["a", "b", "c"]
    bng = _RtBng({n: "connected" for n in names})
    times = [k * 0.5 for k in range(10)]  # 0 .. 4.5 s, inside HANDLE_TTL_S
    got = _reads(bng, names, times)
    assert bng.calls.count("get_current") == 1 and bng.calls.count("player_id") == 1, bng.calls
    assert sum(c.startswith("car:") for c in bng.calls) == 3 * 10, bng.calls
    assert bng.rt == 2 + 30, bng.rt
    for t, rows in zip(times, got):
        assert all(r["brake_lights"] == _lamp(t) and r["brake_lights_t"] == t for r in rows), (t, rows)
    _reads(bng, names, [rec.HANDLE_TTL_S])
    assert bng.calls.count("get_current") == 2, bng.calls  # handle map refreshed after the TTL
    print("3 connected cars: 10 reads, round-trips=32 (main: 50)")


def check_new_car_looks_up_now() -> None:
    rec.reset_lamp_cache()
    bng = _RtBng({"a": "connected"})
    _reads(bng, ["a"], [0.0, 0.5])
    bng.cars["b"] = "connected"  # spawned after the first lookup
    got = _reads(bng, ["a", "b"], [1.0])[0]
    assert bng.calls.count("get_current") == 2, bng.calls
    assert [r["brake_lights_t"] for r in got] == [1.0, 1.0], got
    print("a new traffic name triggers a lookup on that read")


def check_lamp_stamp_is_the_reads_frame() -> None:
    """Every lamp value carries the sim time of the poll that read it; a failed read is null/null."""
    rec.reset_lamp_cache()
    bng = _RtBng({"lead": "connected", "cone": "unconnected"})
    times = [k * 0.5 for k in range(10)]
    got = []
    with _fake_beamngpy(), contextlib.redirect_stdout(io.StringIO()):
        for k, t in enumerate(times):
            bng.sim_t = t
            bng.fail_poll = {"lead"} if k == 4 else set()
            got.append(rec.with_brake_lights(_rows(["lead", "cone"]), bng, now=t))
    for k, (t, rows) in enumerate(zip(times, got)):
        lead, cone = rows
        assert cone["brake_lights"] is None and cone["brake_lights_t"] is None, cone
        if k == 4:  # failed read: null, never read 3's value relabelled to this frame
            assert lead["brake_lights"] is None and lead["brake_lights_t"] is None, lead
            continue
        assert lead["brake_lights_t"] == t, (k, lead)
        assert lead["brake_lights"] == _lamp(lead["brake_lights_t"]), (k, lead)
    # The lamp flips every read, so a cached value would have failed above.
    assert len({rows[0]["brake_lights"] for rows in got if rows[0]["brake_lights"] is not None}) == 2
    assert bng.calls.count("get_current") == 2, bng.calls  # failed read -> fresh handles next read
    print("lamp values carry their own read's stamp; a failed read is null/null")


def check_stale_handle_after_reconnect_recovers() -> None:
    """Cached handles die on a GE reconnect: that read looks up once more and every car's lamp is read."""
    rec.reset_lamp_cache()
    names = ["a", "b", "c"]
    bng = _RtBng({n: "connected" for n in names})
    _reads(bng, names, [0.0, 0.5])
    bng.epoch += 1  # reconnect: every cached handle now raises Not connected
    now = _reads(bng, names, [1.0])[0]
    assert [r["brake_lights_t"] for r in now] == [1.0] * 3, now  # no car blamed or left null
    assert all(r["brake_lights"] == _lamp(1.0) for r in now), now
    assert bng.calls.count("get_current") == 2, bng.calls
    later = _reads(bng, names, [1.5, 2.0])
    assert all(r["brake_lights_t"] == t for t, rows in zip([1.5, 2.0], later) for r in rows), later
    assert bng.calls.count("get_current") == 2, bng.calls  # the new handles are reused
    print("stale handles after a reconnect: one extra lookup on that read, all lamps read")


def check_outage_then_reconnect_recovers_next_read() -> None:
    """A lookup that fails at once (GE down) is not backed off: lamps return on the first read after."""
    rec.reset_lamp_cache()
    bng = _RtBng({"lead": "connected"})
    _reads(bng, ["lead"], [0.0])
    bng.epoch += 1
    bng.down = True  # outage: cached handle dead, lookup raises ConnectionResetError
    out = _reads(bng, ["lead"], [0.5, 1.0, 1.5])
    assert all(r[0]["brake_lights"] is None and r[0]["brake_lights_t"] is None for r in out), out
    bng.down = False
    back = _reads(bng, ["lead"], [2.0])[0][0]
    assert back["brake_lights_t"] == 2.0 and back["brake_lights"] == _lamp(2.0), back
    assert bng.hangs == 0
    print("GE outage then reconnect: lamps back on the first read after")


def check_new_bng_starts_fresh() -> None:
    rec.reset_lamp_cache()
    one = _RtBng({"x": "unconnected"})
    _reads(one, ["x"], [0.0, 0.5])
    two = _RtBng({"x": "unconnected"})
    _reads(two, ["x"], [1.0])
    assert one.rt == 2 and two.rt == 2, (one.calls, two.calls)
    print("a new bng session does not inherit cached state")


def check_lost_lookup_reply_is_bounded() -> None:
    """A lookup whose reply never comes waits LOOKUP_TIMEOUT_S, not the widened socket timeout."""
    assert 0 < rec.LOOKUP_TIMEOUT_S <= HANG_BOUND_S
    for start in (300.0, None):  # the collector's widened timeout, and a socket with none
        rec.reset_lamp_cache()
        bng = _RtBng({"lead": "connected"}, socket_timeout=start)
        bng.lose_lookup = True
        got = _reads(bng, ["lead"], [0.0])
        assert bng.hangs == 0, "lookup wait was not bounded"
        assert bng.connection.skt.skt.timeout == start, bng.connection.skt.skt.sets  # restored
        assert bng.connection.skt.skt.sets == [rec.LOOKUP_TIMEOUT_S, start], bng.connection.skt.skt.sets
        assert got[0][0]["brake_lights"] is None and got[0][0]["brake_lights_t"] is None
        # Backed off: no lookup (and no wait) until LOOKUP_BACKOFF_S; the car is not blamed.
        before = bng.calls.count("get_current")
        _reads(bng, ["lead"], [0.5, 1.0, 1.5, 2.0])
        assert bng.calls.count("get_current") == before, bng.calls
        # Replies flow again: the next lookup after the backoff gives lamps.
        bng.lose_lookup = False
        back = _reads(bng, ["lead"], [rec.LOOKUP_BACKOFF_S])[0][0]
        assert back["brake_lights_t"] == rec.LOOKUP_BACKOFF_S and back["brake_lights"] == _lamp(rec.LOOKUP_BACKOFF_S), back
    # Failures in a row double the backoff up to LAMP_RETRY_S.
    rec.reset_lamp_cache()
    bng = _RtBng({"lead": "connected"})
    bng.lose_lookup = True
    times = [k * 0.5 for k in range(200)]  # 100 s
    _reads(bng, ["lead"], times)
    tries = bng.calls.count("get_current")
    assert 4 <= tries <= 8, tries  # 0, 2.5, 7.5, 17.5, 37.5, 67.5, 97.5 s
    assert bng.connection.skt.skt.timeout == 300.0
    print(f"lost lookup reply: bounded at {rec.LOOKUP_TIMEOUT_S} s, socket timeout restored, "
          f"{tries} lookups in 100 s of lost replies (main: 1 unbounded hang)")


def check_tight_socket_timeout_left_alone() -> None:
    rec.reset_lamp_cache()
    bng = _RtBng({"lead": "connected"}, socket_timeout=0.5)
    _reads(bng, ["lead"], [0.0])
    assert bng.connection.skt.skt.sets == [], bng.connection.skt.skt.sets
    print("a socket timeout already under LOOKUP_TIMEOUT_S is not touched")


# ---- real sockets: beamngpy 1.36 recv/reconnect path (Skeptic F1-F3 on 8ded236) ----
#
# A loopback TCP server plays the engine. Two clients run the same scenarios:
# * "beamngpy": the installed beamngpy 1.36 Connection (skipped, visibly, when
#   beamngpy is not importable, as on Linux CI; GVD_REQUIRE_REAL_BEAMNGPY=1 fails instead);
# * "replica": _Replica* below, beamngpy 1.36's PrefixedLengthSocket
#   (_recv_exactly / recv / reconnect) and Connection.send / recv copied line for
#   line (MIT, beamngpy/connection/*.py), with JSON instead of msgpack, so CI runs
#   the same swallow-and-reconnect path without beamngpy.

import os  # noqa: E402
import struct  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

REAL_T0 = 10.0       # BeamNGpy(socket_timeout=...) default: the Connection timeout
REAL_WIDE = 120.0    # widen_socket_timeout in the collector
REAL_SLACK_S = 0.75  # scheduling slack on top of a bound


class _ReplicaDisconnected(Exception):
    pass


class _ReplicaPLS:
    """beamngpy 1.36 PrefixedLengthSocket: same _recv_exactly / recv / reconnect logic."""

    HEADER_BYTES = 4

    @staticmethod
    def _initialize_socket(timeout=None):
        skt = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        skt.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        skt.settimeout(timeout)
        return skt

    def _recv_exactly(self, length):
        recv_buffer = self.recv_buffer
        recv_buffer.clear()
        while length > 0:
            try:
                received = self.skt.recv(min(196608, length))
            except socket.error:
                self.reconnect()
                received = self.skt.recv(min(196608, length))
            if not received:
                raise _ReplicaDisconnected("The simulator ended the connection.")
            recv_buffer.append(received)
            length -= len(received)
        return b"".join(recv_buffer)

    def __init__(self, host, port, reconnect_tries=5, timeout=None):
        self.host, self.port, self.reconnect_tries, self.timeout = host, port, reconnect_tries, timeout
        self.SEND_LOCK = threading.Lock()
        self.RECV_LOCK = threading.Lock()
        self.recv_buffer = []
        self.skt = self._initialize_socket(timeout)
        self.skt.connect((host, port))

    def send(self, data):
        with self.SEND_LOCK:
            self.skt.sendall(struct.pack("!I", len(data)) + data)

    def recv(self):
        with self.RECV_LOCK:
            length = struct.unpack("!I", self._recv_exactly(self.HEADER_BYTES))[0]
            return self._recv_exactly(length)

    def close(self):
        self.skt.close()

    def reconnect(self):
        self.skt = self._initialize_socket(self.timeout)
        sleep_time, tries = 0, self.reconnect_tries
        while tries > 0:
            try:
                self.skt.connect((self.host, self.port))
                return
            except (ConnectionRefusedError, ConnectionAbortedError):
                time.sleep(sleep_time)
                sleep_time, tries = 0.5, tries - 1
        raise _ReplicaDisconnected("Connecting to the simulator failed.")


class _ReplicaConnection:
    """beamngpy 1.36 Connection.send / recv (replies matched by _id, others stashed)."""

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.timeout = host, port, timeout
        self.req_id = 0
        self.received_messages: dict = {}
        self.skt = _ReplicaPLS(host, port, timeout=timeout)

    def send(self, data):
        self.req_id += 1
        req_id = self.req_id
        packed = json.dumps({**data, "_id": req_id}).encode()
        try:
            self.skt.send(packed)
        except socket.error:
            self.skt.reconnect()
            self.skt.send(packed)
        return types.SimpleNamespace(recv=lambda type=None, _i=req_id: self.recv(_i))

    def recv(self, req_id):
        if req_id in self.received_messages:
            return self.received_messages.pop(req_id)
        while True:
            message = json.loads(self.skt.recv())
            _id = int(message.pop("_id"))
            if _id == req_id:
                return message
            self.received_messages[_id] = message

    def message(self, req, **kwargs):
        kwargs["type"] = req
        return self.send(kwargs).recv(type=req).get("result")


class _Engine:
    """Loopback engine. Per-request behaviour by message type; counts TCP connections."""

    def __init__(self, codec: str) -> None:
        self.codec = codec
        self.srv = socket.socket()
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(8)
        self.port = self.srv.getsockname()[1]
        self.accepts = 0
        self.plan: dict = {}  # type -> ("reply", delay) | ("silent",) | ("partial",) | ("reset",)
        self.reply_current: dict = {}
        self.conns: list = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _pack(self, d: dict) -> bytes:
        if self.codec == "msgpack":
            import msgpack
            b = msgpack.packb(d, use_bin_type=True)
        else:
            b = json.dumps(d).encode()
        return struct.pack("!I", len(b)) + b

    def _unpack(self, b: bytes) -> dict:
        if self.codec == "msgpack":
            import msgpack
            return msgpack.unpackb(b, raw=False)
        return json.loads(b)

    @staticmethod
    def _rd(c, n):
        b = b""
        while len(b) < n:
            x = c.recv(n - len(b))
            if not x:
                raise EOFError
            b += x
        return b

    def _serve(self) -> None:
        while True:
            try:
                c, _ = self.srv.accept()
            except OSError:
                return
            self.accepts += 1
            self.conns.append(c)
            threading.Thread(target=self._handle, args=(c,), daemon=True).start()

    def _handle(self, c) -> None:
        try:
            while True:
                n = struct.unpack("!I", self._rd(c, 4))[0]
                m = self._unpack(self._rd(c, n))
                kind = m.get("type")
                if kind == "Hello":
                    from beamngpy.connection.connection import Connection
                    c.sendall(self._pack({"type": "Hello", "protocolVersion": Connection.PROTOCOL_VERSION, "_id": m["_id"]}))
                    continue
                if kind == "GetCurrentVehicles":
                    body = {"type": kind, "result": dict(self.reply_current), "_id": m["_id"]}
                else:  # GetPlayerVehicleID
                    body = {"type": "getPlayerVehicleID", "vid": "ego", "id": 1, "_id": m["_id"]}
                how = self.plan.get(kind, ("reply", 0.0))
                if how[0] == "reply":
                    if how[1]:
                        time.sleep(how[1])
                    c.sendall(self._pack(body))
                elif how[0] == "partial":
                    c.sendall(self._pack(body)[:2])  # 2 header bytes, then nothing
                elif how[0] == "header_only":
                    c.sendall(self._pack(body)[:4])  # the whole header, no body
                elif how[0] == "reset":
                    c.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    c.close()  # RST: the client's recv raises ConnectionResetError
                    return
                # "silent": swallow it
        except Exception:  # noqa: BLE001
            pass

    def close(self) -> None:
        self.srv.close()
        for c in self.conns:
            try:
                c.close()
            except OSError:
                pass


class _RealVehicles:
    """bng.vehicles over a Connection, as beamngpy 1.36 Vehicles does it."""

    def __init__(self, conn) -> None:
        self.conn = conn

    def get_current(self, include_config=False):
        return self.conn.message("GetCurrentVehicles", include_config=include_config) or {}

    def get_player_vehicle_id(self):
        return self.conn.send({"type": "GetPlayerVehicleID"}).recv("getPlayerVehicleID")


def _real_client(backend: str, engine: _Engine):
    if backend == "beamngpy":
        from beamngpy.connection.connection import Connection
        conn = Connection("127.0.0.1", engine.port, timeout=REAL_T0)
        assert conn.connect_to_beamng(tries=1, log_tries=False)
    else:
        conn = _ReplicaConnection("127.0.0.1", engine.port, timeout=REAL_T0)
    conn.skt.skt.settimeout(REAL_WIDE)  # what widen_socket_timeout does
    return types.SimpleNamespace(connection=conn, vehicles=_RealVehicles(conn))


def _timed_lookup(bng):
    t = time.monotonic()
    try:
        out, err = rec._bounded_lookup(bng), None
    except BaseException as exc:  # noqa: BLE001
        out, err = None, exc
    return out, err, time.monotonic() - t


def _assert_restored(bng, label: str) -> None:
    wrapped = bng.connection.skt
    assert wrapped.skt.gettimeout() == REAL_WIDE, (label, wrapped.skt.gettimeout())  # live socket
    assert wrapped.timeout == REAL_T0, (label, wrapped.timeout)  # beamngpy's reconnect timeout
    assert "reconnect" not in vars(wrapped) and "_recv_exactly" not in vars(wrapped), label


def _real_socket_scenarios(backend: str) -> dict:
    """Return measured elapsed seconds per scenario; asserts the bounds."""
    L = rec.LOOKUP_TIMEOUT_S
    codec = "msgpack" if backend == "beamngpy" else "json"
    got: dict = {}
    disconnected = (TimeoutError, OSError, _ReplicaDisconnected)
    if backend == "beamngpy":
        from beamngpy.logging import BNGDisconnectedError
        disconnected = disconnected + (BNGDisconnectedError,)

    # 1. Engine replies: the lookup works and nothing is left changed.
    eng = _Engine(codec)
    try:
        bng = _real_client(backend, eng)
        eng.reply_current = {"ego": {"name": "ego"}, "lead": {"name": "lead"}}
        out, err, dt = _timed_lookup(bng)
        assert err is None and set(out) == {"lead"}, (backend, out, err)
        _assert_restored(bng, "ok")
        got["reply"] = dt

        # 2. Engine goes silent: raises after L on the SAME socket, one TCP connection.
        sock_before = bng.connection.skt.skt
        eng.plan = {"GetCurrentVehicles": ("silent",)}
        out, err, dt = _timed_lookup(bng)
        assert isinstance(err, TimeoutError), (backend, err)
        assert L - 0.1 <= dt <= L + REAL_SLACK_S, (backend, "silent", dt)
        assert eng.accepts == 1, (backend, "silent: a second TCP connection", eng.accepts)
        assert bng.connection.skt.skt is sock_before, backend
        _assert_restored(bng, "silent")
        got["silent"] = dt

        # 3. A reply that comes after the timeout lands on the same socket later. It is
        #    stashed by its _id and never answers a later request (no desync).
        eng.plan = {}
        out, err, dt = _timed_lookup(bng)
        assert err is None and set(out) == {"lead"}, (backend, "after silent", out, err)
        eng.reply_current = {"ego": {"name": "ego"}, "stale": {"name": "stale"}}
        eng.plan = {"GetCurrentVehicles": ("reply", L + 1.0)}
        out, err, dt = _timed_lookup(bng)
        assert isinstance(err, TimeoutError) and dt <= L + REAL_SLACK_S, (backend, "late", err, dt)
        got["late_reply"] = dt
        time.sleep(1.5)  # the late reply is now in the socket buffer
        eng.plan = {}
        eng.reply_current = {"ego": {"name": "ego"}, "lead": {"name": "lead"}}
        out, err, dt = _timed_lookup(bng)
        assert err is None and set(out) == {"lead"}, (backend, "after late", out, err)
        assert eng.accepts == 1, (backend, "late: a second TCP connection", eng.accepts)
        _assert_restored(bng, "late")
        got["after_late"] = dt

        # 4. get_current replies just inside L, the player id never: < 2 x L in total.
        eng.plan = {"GetCurrentVehicles": ("reply", L - 0.5), "GetPlayerVehicleID": ("silent",)}
        out, err, dt = _timed_lookup(bng)
        assert isinstance(err, TimeoutError), (backend, err)
        assert 2 * L - 0.6 <= dt <= 2 * L + REAL_SLACK_S, (backend, "late+silent", dt)
        assert eng.accepts == 1, (backend, "late+silent: a second TCP connection", eng.accepts)
        _assert_restored(bng, "late+silent")
        got["late_then_silent"] = dt
    finally:
        eng.close()

    # 5. Half a frame, then silence: beamngpy's own reconnect is kept (no desync), its new
    #    socket is bounded too, the live (new) socket gets the widened timeout back and the
    #    orphan is closed.
    eng = _Engine(codec)
    try:
        bng = _real_client(backend, eng)
        old_sock = bng.connection.skt.skt
        eng.plan = {"GetCurrentVehicles": ("partial",)}
        out, err, dt = _timed_lookup(bng)
        assert isinstance(err, disconnected), (backend, err)
        assert dt <= 2 * L + REAL_SLACK_S, (backend, "partial", dt)
        assert eng.accepts == 2, (backend, "partial: beamngpy reconnect expected", eng.accepts)
        assert bng.connection.skt.skt is not old_sock and old_sock.fileno() == -1, backend
        _assert_restored(bng, "partial")
        got["partial_frame"] = dt
    finally:
        eng.close()

    # 5b. Whole header, no body: the frame has started, so the same (beamngpy reconnect).
    eng = _Engine(codec)
    try:
        bng = _real_client(backend, eng)
        old_sock = bng.connection.skt.skt
        eng.plan = {"GetCurrentVehicles": ("header_only",)}
        out, err, dt = _timed_lookup(bng)
        assert isinstance(err, disconnected), (backend, err)
        assert dt <= 2 * L + REAL_SLACK_S, (backend, "header_only", dt)
        assert eng.accepts == 2, (backend, "header_only: beamngpy reconnect expected", eng.accepts)
        assert bng.connection.skt.skt is not old_sock and old_sock.fileno() == -1, backend
        _assert_restored(bng, "header_only")
        got["header_only"] = dt
    finally:
        eng.close()

    # 6. Connection reset (not a timeout): still beamngpy's reconnect, bounded by L on the
    #    new socket; the live socket gets the widened timeout back.
    eng = _Engine(codec)
    try:
        bng = _real_client(backend, eng)
        eng.plan = {"GetCurrentVehicles": ("reset",)}
        out, err, dt = _timed_lookup(bng)
        assert err is not None, backend
        assert dt <= L + REAL_SLACK_S, (backend, "reset", dt)
        assert eng.accepts == 2, (backend, "reset: beamngpy reconnect expected", eng.accepts)
        _assert_restored(bng, "reset")
        got["reset"] = dt
    finally:
        eng.close()
    return got


def check_real_socket_lookup_bound() -> None:
    """Real recv/reconnect path: a silent engine costs LOOKUP_TIMEOUT_S, not 2 s + 10 s."""
    try:
        import beamngpy  # noqa: F401
        import msgpack  # noqa: F401
        have_real = True
    except Exception:  # noqa: BLE001
        have_real = False
    backends = ["replica"]
    if have_real:
        backends.append("beamngpy")
    elif os.environ.get("GVD_REQUIRE_REAL_BEAMNGPY") == "1":
        raise AssertionError("GVD_REQUIRE_REAL_BEAMNGPY=1 but beamngpy/msgpack is not importable")
    else:
        from gvd_test_env import skip_check
        skip_check("check_real_socket_lookup_bound[beamngpy]", "beamngpy not installed (replica ran)")
    for backend in backends:
        got = _real_socket_scenarios(backend)
        print(f"real-socket lookup [{backend}] LOOKUP_TIMEOUT_S={rec.LOOKUP_TIMEOUT_S}: "
              + ", ".join(f"{k}={v:.2f}s" for k, v in got.items()))


# ---- collector level: collect.main on the BeamNGpy 1.36 wire fake ----

FRAME_S = 0.033


def _frame_t(game) -> float:
    """Sim time of the frame now answering (frames are appended after they answer)."""
    return round(len(game.frames) * FRAME_S, 6)


def _lamp_at(t: float) -> int:
    return int(round(t / FRAME_S)) % 2  # flips every frame


def _wire_counts(cars: str, ticks: int, n: int = 1) -> dict:
    import test_collect_tick as tick
    import scripts.collect_scene_lanes as collect
    from gvd_test_env import collect_root
    from python.collect.auto_mode import stop_file

    names = [f"gvd_traffic_{i}" for i in range(n)]
    many = [{**tick.TRAFFIC_CAR, "name": name} for name in names]
    traffic = {"none": [], "unconnected": many, "connected": many}[cars]

    class _Veh(tick._WireVehicle):
        def _answer(self, data: dict) -> object:
            got = super()._answer(data)
            if data["type"] == "SensorRequest":
                self.state["time"] = _frame_t(self.game)  # ego.sim_t: the frame that answered
            return got

    class _TrafficCar:
        """A traffic handle behind the same game. Unconnected: beamngpy 1.36 get_current."""

        def __init__(self, game, ego, name: str = "gvd_traffic_0") -> None:
            self.name, self.ego, self.game = name, ego, game
            self.sensors = _Sensors()
            self.connection = tick._Conn(game, self._answer) if cars == "connected" else None

        def is_connected(self) -> bool:
            return self.connection is not None

        def _answer(self, data: dict) -> object:
            assert data["type"] == "SensorRequest", data
            t = _frame_t(self.game)  # the frame answering this lamp read
            return {"type": "SensorData", "data": {"lamp": _lamp_at(t), "time": t}}

        def poll_sensors(self) -> None:
            if self.connection is None:
                raise BNGError("Not connected to the vehicle!")
            msg = self.connection.send({"type": "SensorRequest", "sensors": {"electrics": {}}}).recv("SensorData")
            self.sensors["electrics"].data["brake_lights"] = msg["data"]["lamp"]
            self.state = {"time": msg["data"]["time"]}

    class _Vehicles:
        def __init__(self, bng) -> None:
            self.bng = bng

        def get_current(self, include_config: bool = True):
            self.bng._send({"type": "GetCurrentVehicles"}).recv("GetCurrentVehicles")
            out = {"ego": self.bng.ego}
            out.update({name: _TrafficCar(self.bng.game, self.bng.ego, name) for name in names})
            return out

        def get_player_vehicle_id(self):
            self.bng._send({"type": "GetPlayerVehicleID"}).recv("getPlayerVehicleID")
            return {"id": 1, "vid": "ego"}

    class _Bng(tick._WireBng):
        def __init__(self, vehicle, game) -> None:
            super().__init__(vehicle, game)
            self.ego, self.game = vehicle, game
            self.vehicles = _Vehicles(self)

        def _answer(self, data: dict) -> object:
            if data["type"] == "GetCurrentVehicles":
                return {"type": "GetCurrentVehicles"}
            if data["type"] == "GetPlayerVehicleID":
                return {"type": "getPlayerVehicleID", "id": 1, "vid": "ego"}
            assert data["type"] == "QueueLuaCommandGE", data
            return self._ge(data)

        def queue_lua_command(self, command: str, response: bool = False) -> object:
            data = {"type": "QueueLuaCommandGE", "chunk": command, "resp": response}
            return self._send(data).recv("ExecutedLuaChunkGE").get("resp", None)

        def _ge(self, data: dict) -> object:
            if "getObjectCount" in str(data.get("chunk")) and data.get("resp"):
                self.traffic_calls += 1
                return {"type": "ExecutedLuaChunkGE", "resp": json.dumps(traffic)}
            return {"type": "ExecutedLuaChunkGE", "resp": None}

    real_version = collect._beamngpy_version
    collect._beamngpy_version = lambda: "1.36"  # type: ignore[assignment]
    getattr(rec, "reset_lamp_cache", lambda: None)()
    try:
        with _fake_beamngpy(), collect_root() as root:
            out = root / "scene"
            game = tick._Game()
            vehicle = _Veh(stop_file(out), game, stop_after=ticks)
            vehicle.game = game
            bng = _Bng(vehicle, game)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = tick._collect(root, out, bng, [])
            assert code == 0, (code, buf.getvalue()[-1500:])
            rows = [json.loads(x) for x in (out / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    finally:
        collect._beamngpy_version = real_version  # type: ignore[assignment]

    def kind(d: dict) -> str:
        if d["type"] in ("GetCurrentVehicles", "GetPlayerVehicleID"):
            return "lookup"
        if d["type"] == "SensorRequest" and "electrics" in d.get("sensors", {}):
            return "car"
        return tick._kind(d)

    every = [[kind(d) for d in f] for f in game.frames]
    # The loop starts at the first tick's poll (its traffic read rides that frame);
    # earlier waits are level setup (begin_level's own player lookup, veh_meta, ...).
    start = next(i for i, f in enumerate(every) if "traffic" in f and "poll" in f)
    frames = every[start:]
    per_tick: list[list[list[str]]] = []
    for f in frames:
        if "poll" in f:
            per_tick.append([])
        per_tick[-1].append(f)
    loop = per_tick
    traffic_ticks = [t for t in loop if any("traffic" in f for f in t)]
    other_ticks = [t for t in loop if not any("traffic" in f for f in t)]
    return {
        "rows": rows,
        "ticks": len(per_tick),
        "traffic_reads": sum(f.count("traffic") for f in frames),
        "waits_traffic_tick": [len(t) for t in traffic_ticks],
        "waits_other_tick": sorted({len(t) for t in other_ticks}),
        "lookup_waits": sum(f.count("lookup") > 0 for f in frames),
        "car_waits": sum(f.count("car") > 0 for f in frames),
    }


def _brief(r: dict) -> dict:
    return {k: v for k, v in r.items() if k != "rows"}


def check_collector_round_trips() -> None:
    """Waits per traffic read in ``collect.main``: the lookup is no longer paid every read."""
    for cars in ("none", "unconnected"):
        r = _wire_counts(cars, 40)
        assert r["traffic_reads"] >= 5, _brief(r)
        assert r["car_waits"] == 0, _brief(r)
        # The first loop tick also sends the one-off veh_meta probe etc.; later traffic ticks
        # wait only for the ego poll.
        assert set(r["waits_traffic_tick"][1:]) == {1}, _brief(r)
        if cars == "none":
            assert r["lookup_waits"] == 0, _brief(r)
        else:  # one lookup (2 waits) on the first read, then none inside LAMP_RETRY_S
            assert r["lookup_waits"] == 2, _brief(r)
        print(f"collector traffic={cars}: {_brief(r)}")


def check_collector_lamp_stamp() -> None:
    """In ``state.jsonl`` a lamp carries the sim time of the frame it was read on, this tick."""
    r = _wire_counts("connected", 40)
    filled = [row for row in r["rows"] if row.get("traffic")]
    assert len(filled) == r["traffic_reads"] >= 5, _brief(r)
    for row in filled:
        car = row["traffic"][0]
        sim_t = row["ego"]["sim_t"]
        # The stamp is the frame the lamp came from: never older than this row's pose,
        # and the value is that frame's (a cached or other-tick lamp would not match).
        assert sim_t is not None and car["brake_lights_t"] is not None, (car, sim_t)
        assert sim_t < car["brake_lights_t"] <= sim_t + 3 * FRAME_S + 1e-9, (car, sim_t)
        assert car["brake_lights"] == _lamp_at(car["brake_lights_t"]), (car, sim_t)
    assert all(row.get("traffic") is None for row in r["rows"] if row not in filled)
    # One lamp wait per traffic read; the lookup (2 waits) only once per HANDLE_TTL_S.
    assert r["car_waits"] == r["traffic_reads"], _brief(r)
    span = filled[-1]["ego"]["sim_t"] - filled[0]["ego"]["sim_t"]
    assert r["lookup_waits"] <= 2 * (2 + int(span // rec.HANDLE_TTL_S)), (_brief(r), span)
    assert r["lookup_waits"] < 2 * r["traffic_reads"], _brief(r)
    lags = sorted({round((row["traffic"][0]["brake_lights_t"] - row["ego"]["sim_t"]) / FRAME_S) for row in filled})
    print(f"collector connected car: {len(filled)} lamp rows stamped with their own read frame; "
          f"lamp-minus-pose frames={lags}; {_brief(r)}")


def check_collector_lamp_skew_bounded() -> None:
    """Lamp-minus-pose skew with 6 connected cars is never worse than main's +3..+8 frames.

    Not frame-synced: lamps are read after the ego/traffic pose frame, one serial wait
    per car (a known label skew, stamped per car in brake_lights_t). Main paid the
    2-wait lookup on every read before the lamps (skew 2+1 .. 2+N). Here the lookup
    only runs on the first read / handle refresh, so steady reads are 1 .. N.
    """
    n = 6
    r = _wire_counts("connected", 60, n=n)
    filled = [row for row in r["rows"] if row.get("traffic")]
    assert len(filled) >= 8, _brief(r)
    worst, steady_worst, lookup_reads = 0, 0, 0
    for row in filled:
        sim_t = row["ego"]["sim_t"]
        lags = []
        for car in row["traffic"]:
            assert car["brake_lights_t"] is not None and car["brake_lights"] == _lamp_at(car["brake_lights_t"]), car
            lags.append(round((car["brake_lights_t"] - sim_t) / FRAME_S))
        assert min(lags) >= 1, lags  # never older than the pose
        worst = max(worst, max(lags))
        if min(lags) == 1:  # no lookup before the lamps on this read
            steady_worst = max(steady_worst, max(lags))
        else:  # a lookup ran first (first read, HANDLE_TTL_S refresh): 2 more waits
            assert min(lags) == 3, lags
            lookup_reads += 1
    span = filled[-1]["ego"]["sim_t"] - filled[0]["ego"]["sim_t"]
    assert worst <= 2 + n, worst  # main's max (+8 for 6 cars)
    assert steady_worst <= n, steady_worst
    assert 1 <= lookup_reads <= 2 + int(span // rec.HANDLE_TTL_S) < len(filled), (lookup_reads, len(filled))
    print(f"collector 6 connected cars: lamp-minus-pose max {worst} frames (main 8), steady max {steady_worst}; "
          f"{lookup_reads}/{len(filled)} reads paid the lookup (main: all)")


def main() -> None:
    check_empty_traffic_no_lookup()
    check_unconnected_not_requeried()
    check_missing_handle_not_requeried()
    check_noflag_unconnected_not_requeried()
    check_connected_counts()
    check_new_car_looks_up_now()
    check_lamp_stamp_is_the_reads_frame()
    check_stale_handle_after_reconnect_recovers()
    check_outage_then_reconnect_recovers_next_read()
    check_new_bng_starts_fresh()
    check_lost_lookup_reply_is_bounded()
    check_tight_socket_timeout_left_alone()
    check_real_socket_lookup_bound()
    check_collector_round_trips()
    check_collector_lamp_stamp()
    check_collector_lamp_skew_bounded()
    print("recorder veh-fast ok")


if __name__ == "__main__":
    main()
