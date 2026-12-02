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
import sys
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


def main() -> None:
    check_empty_traffic_read_costs_no_extra_frame()
    check_traffic_read_bounded_by_count()
    check_lamps_same_on_both_paths()
    check_player_id_reply_failure_falls_back()
    check_non_dict_rows_dropped_without_lookup()
    print("test_recorder_veh_poll: OK")


if __name__ == "__main__":
    main()
