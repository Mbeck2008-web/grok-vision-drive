#!/usr/bin/env python3
"""Recorder traffic pose labels: every traffic car's id, pose and size on each row, at the frame's cap_est.

Runs the collector on test_collect_tick's fake BeamNGpy 1.36 wire (one game frame answers every
request already written; a recv that has to wait is one round-trip). The traffic read must ride the
sensor poll's frame (send-ahead), so a label on every row costs no wait of its own; the brake-lamp
lookup keeps its 2 Hz cadence; 0 cars is ``[]`` with no vehicle lookup. A BeamNGpy without the
pipelined wire keeps the 2 Hz read (a per-tick read there would be a serial round-trip) and its other
rows say ``null`` (unknown), never ``[]``.
"""
from __future__ import annotations

import contextlib
import io
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import collect_root  # noqa: E402
import scripts.collect_scene_lanes as collect  # noqa: E402
import test_collect_tick as tick  # noqa: E402
from python.collect import control_log as cl  # noqa: E402
from python.collect.auto_mode import stop_file  # noqa: E402

AXES = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
CARS = [
    {"name": "gvd_traffic_0", "id": 7, "pos": [0.4, 40.0, 0.5], "vel": [0.0, 9.0, 0.0], "dir": [0.0, 1.0, 0.0],
     "up": [0.0, 0.0, 1.0], "box": {"half": [2.35, 0.95, 0.72], "ax": AXES}},
    {"name": "gvd_traffic_1", "id": 8, "pos": [-3.1, 70.0, 0.6], "vel": [0.0, 7.0, 0.0], "dir": [0.6, 0.8, 0.0],
     "up": [0.0, 0.05, 0.99875], "box": {"half": [2.5, 1.0, 0.8], "ax": AXES}},
]
POSE_KEYS = {"id", "name", "pos", "dir", "up", "heading_rad", "length_m", "width_m", "height_m", "dims_source"}


class _CarsBng(tick._WireBng):
    """The fake engine socket, answering the traffic chunk with ``cars``."""

    def __init__(self, vehicle, game, cars) -> None:
        super().__init__(vehicle, game)
        self.cars = cars

    def _answer(self, data: dict) -> object:  # what the game sends back on the frame
        assert data["type"] == "QueueLuaCommandGE", data
        resp = None
        if "getObjectCount" in str(data.get("chunk")) and data.get("resp"):
            self.traffic_calls += 1
            resp = self.cars if isinstance(self.cars, str) else json.dumps(self.cars)
        return {"type": "ExecutedLuaChunkGE", "resp": resp}


def _run(cars, version, ticks=6, extra=None) -> dict:
    """Collector on the fake wire. ``lookups``: traffic vehicle lookups (the brake-lamp handles),
    not the session setup's own ``get_current``."""
    from python.collect import recorder_v4 as rec

    real_version, real_lookup = collect._beamngpy_version, rec._connected_by_name
    lookups = [0]

    def lookup(bng):
        lookups[0] += 1
        return real_lookup(bng)

    collect._beamngpy_version = lambda: version  # type: ignore[assignment]
    rec._connected_by_name = lookup  # type: ignore[assignment]
    try:
        with collect_root() as root:
            out = root / "scene"
            game = tick._Game()
            vehicle = tick._WireVehicle(stop_file(out), game, stop_after=ticks)
            bng = _CarsBng(vehicle, game, cars)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = tick._collect(root, out, bng, list(extra or []))
            assert code == 0, (code, buf.getvalue()[-1500:])
            rows = [json.loads(x) for x in (out / "state.jsonl").read_text(encoding="utf-8").splitlines()]
    finally:
        collect._beamngpy_version = real_version  # type: ignore[assignment]
        rec._connected_by_name = real_lookup  # type: ignore[assignment]
    kinds = [[tick._kind(d) for d in frame] for frame in game.frames]
    tick_frames = [k for k in kinds if {"poll", "probe", "traffic"} & set(k)]
    return {
        "rows": rows, "kinds": kinds, "polls": sum(k.count("poll") for k in kinds),
        "tick_waits": len(tick_frames), "own_waits": sum(1 for k in tick_frames if "poll" not in k),
        "traffic_calls": bng.traffic_calls, "lookups": lookups[0],
    }


def _pose(row) -> dict:
    got = row.get("traffic_pose")
    assert isinstance(got, dict), ("every row carries traffic_pose", sorted(row))
    return got


def check_labels_every_row_at_frame_cap_est() -> None:
    """Every row: each car's id, pos/dir/up/heading and OOBB size, ts == that row's cams.main.cap_est."""
    r = _run(CARS, "1.36")
    rows = r["rows"]
    assert len(rows) >= 4, len(rows)
    stamped = 0
    for row in rows:
        pose = _pose(row)
        cap = row["cams"]["main"]
        # A camera's first read has no bracket start (cap_est null): the label says so too.
        assert pose["ts"] == cap.get("cap_est"), (pose["ts"], cap.get("cap_est"))
        if cap.get("cap_est") is not None:
            stamped += 1
            assert pose["ts_cam"] == "main" and pose["ts_clock"] == cap["cap_clock"], pose
        assert pose["read_pc"] is not None and pose["read_pc"][0] <= pose["read_pc"][1], pose["read_pc"]
        # poll_t is the poll's own time on ts_clock, not a copy of cap_est.
        assert "poll_t" in pose and "dt_pose_cam" in pose, sorted(pose)
        if cap.get("cap_est") is not None:
            assert pose["poll_t"] is not None, pose
            assert pose["dt_pose_cam"] == round(pose["poll_t"] - pose["ts"], 6)
            # Same tick on the batched 1.36 path: |dt| stays inside one collector period.
            assert abs(pose["dt_pose_cam"]) < 0.1, pose
        cars = pose["cars"]
        assert [c["id"] for c in cars] == [7, 8], cars
        for car, src in zip(cars, CARS):
            assert set(car) == POSE_KEYS, sorted(car)
            assert car["name"] == src["name"] and car["pos"] == src["pos"] and car["dir"] == src["dir"]
            assert car["up"] == src["up"], car
            assert abs(car["heading_rad"] - math.atan2(src["dir"][1], src["dir"][0])) < 1e-12
            assert car["length_m"] == round(2 * src["box"]["half"][0], 6)
            assert car["width_m"] == round(2 * src["box"]["half"][1], 6)
            assert car["height_m"] == round(2 * src["box"]["half"][2], 6)
            assert car["dims_source"] == "oobb_half_extents"
    assert stamped >= len(rows) - 1, (stamped, len(rows))
    print(f"traffic pose on {len(rows)}/{len(rows)} rows, ts == cams.main.cap_est ({stamped} stamped)")


def check_zero_cars_empty_list_no_lookup() -> None:
    r = _run([], "1.36")
    assert all(_pose(row)["cars"] == [] for row in r["rows"]), [row.get("traffic_pose") for row in r["rows"]]
    assert r["lookups"] == 0, r["lookups"]  # no vehicle lookup (get_current + player id) for an empty read
    print(f"0 cars: [] on {len(r['rows'])} rows, vehicle lookups=0")


def check_no_extra_serial_waits() -> None:
    """Traffic rides every tick's poll frame: one wait per tick, none of its own; lamps stay 2 Hz."""
    # The fake collector clock advances 0.1 s per tick (the 10 Hz period). Five ticks
    # stay inside one TRAFFIC_EVERY_S (0.5 s) lamp period. Six ticks land on the 0.5 s
    # float edge (IQU45: a second lamp sample; this host's uptime rounded the other way).
    for cars in ([], CARS):
        r = _run(cars, "1.36", ticks=5)
        assert r["own_waits"] == 0 and r["tick_waits"] == r["polls"], r["kinds"]
        assert r["traffic_calls"] == r["polls"], (r["traffic_calls"], r["polls"])
        lamp_rows = [row for row in r["rows"] if row.get("traffic") is not None]
        assert len(lamp_rows) == 1, [row.get("traffic") for row in r["rows"]]
        # The lamp lookup (get_current + player id) runs on the 2 Hz rows only, never per tick.
        assert r["lookups"] == (1 if cars else 0), r["lookups"]
    # A later tick past 0.5 s takes a second lamp sample (index 5 or 6: 5*0.1 is
    # the same float edge), still no extra serial wait.
    r = _run(CARS, "1.36", ticks=7)
    assert r["own_waits"] == 0 and r["tick_waits"] == r["polls"], r["kinds"]
    lamps = [i for i, row in enumerate(r["rows"]) if row.get("traffic") is not None]
    assert lamps[0] == 0 and lamps[1] in (5, 6) and len(lamps) == 2, lamps
    assert r["lookups"] == 2, r["lookups"]
    print("traffic read every tick in the poll frame: own_waits=0, lamp lookup 2 Hz only")


def check_sequential_wire_keeps_cadence() -> None:
    """No pipelined wire: no per-tick read (it would wait its own frame); other rows are null, not []."""
    r = _run(CARS, None, ticks=5)
    rows = r["rows"]
    traffic_frames = sum(1 for k in r["kinds"] if "traffic" in k)
    assert r["traffic_calls"] == 1 and traffic_frames == 1, (r["traffic_calls"], r["kinds"])
    assert _pose(rows[0])["cars"] and rows[0]["traffic_pose"]["ts"] == rows[0]["cams"]["main"]["cap_est"]
    assert all(row.get("traffic_pose", "missing") is None for row in rows[1:]), [row.get("traffic_pose") for row in rows]
    # A later tick past 0.5 s takes a second sample (index 5 or 6: 5*0.1 is the
    # same float edge); the gap rows stay null, not forward-filled or [].
    r2 = _run(CARS, None, ticks=7)
    poses = [row.get("traffic_pose") for row in r2["rows"]]
    on = [i for i, p in enumerate(poses) if p is not None]
    assert r2["traffic_calls"] == 2, (r2["traffic_calls"], r2["kinds"])
    assert on[0] == 0 and on[1] in (5, 6) and len(on) == 2, on
    print("sequential wire: 2 Hz read kept, other rows traffic_pose=null")


def check_failed_read_is_null() -> None:
    r_bad = _run("not json", "1.36")
    assert all(row.get("traffic_pose", "missing") is None for row in r_bad["rows"]), r_bad["rows"][0].get("traffic_pose")
    print("unparseable traffic reply: traffic_pose=null")


def check_stepped_ts_is_sim_t() -> None:
    """--stepped: the label stamp is the stepped frame stamp, cap_est == ego.sim_t (cap_clock sim_state)."""
    import test_collect_stepped as stepped

    _sim, rows, _status, error, _text = stepped._collect_with_sim_cam(["--stepped"], stop_after=6)
    assert error is None, error
    labelled = [row for row in rows if row.get("traffic_pose") is not None]
    assert labelled, [sorted(row) for row in rows]
    for row in labelled:
        pose = row["traffic_pose"]
        assert pose["ts"] == row["cams"]["main"]["cap_est"] == row["ego"]["sim_t"], (pose, row["ego"]["sim_t"])
        assert pose["ts_clock"] == "sim_state", pose
        # Paused tick: the poll is State.time, the same clock and value as cap_est.
        assert pose["poll_t"] == pose["ts"] == row["ego"]["sim_t"], pose
        assert pose["ts_clock"] == pose["poll_clock"] == "sim_state", pose
        assert pose["dt_pose_cam"] == 0.0 and pose["clock_mismatch"] is False, pose
    print(f"--stepped: poll_t == ts == ego.sim_t, dt_pose_cam=0 on {len(labelled)} rows")


def check_stamp_pick() -> None:
    """The label stamp is the row's frame cap_est: main first, else the first due camera with one."""
    from python.collect import recorder_v4 as rec

    cars = cl.parse_traffic(json.dumps(CARS))
    st = {"main": {"cap_est": 5.0, "cap_clock": "sim_state"}, "wide": {"cap_est": 4.0, "cap_clock": "perf_counter"}}
    got = rec.traffic_pose_labels(cars, st, ["wide", "main"], (1.0, 2.0))
    assert (got["ts"], got["ts_cam"], got["ts_clock"], got["read_pc"]) == (5.0, "main", "sim_state", [1.0, 2.0]), got
    got = rec.traffic_pose_labels(cars, {"main": {"cap_est": None}, **{"wide": st["wide"]}}, ["main", "wide"])
    assert (got["ts"], got["ts_cam"]) == (4.0, "wide") and got["read_pc"] is None, got
    got = rec.traffic_pose_labels([], {}, [])
    assert got == {"ts": None, "ts_cam": None, "ts_clock": None, "poll_t": None, "poll_clock": None,
                    "dt_pose_cam": None, "clock_mismatch": False, "read_pc": None, "cars": []}, got
    assert rec.traffic_pose_labels(None, st, ["main"]) is None
    print("stamp pick: main, then first due cam; no stamp -> ts null")


def check_poll_t_not_silently_relabeled() -> None:
    """poll_t is the poll's time, never rewritten as the camera's cap_est; a stale poll has nonzero dt."""
    from python.collect import recorder_v4 as rec

    cars = cl.parse_traffic(json.dumps(CARS))
    st = {"main": {"cap_est": 10.0, "cap_clock": "sim_state"}}
    # Same-tick poll (stepped): poll_t == ts, dt 0.
    same = rec.traffic_pose_labels(cars, st, ["main"], poll_t=10.0, poll_clock="sim_state")
    assert same["poll_t"] == same["ts"] == 10.0 and same["dt_pose_cam"] == 0.0, same
    assert same["poll_clock"] == same["ts_clock"] == "sim_state" and same["clock_mismatch"] is False, same
    # Older/stale poll: dt is negative and poll_t stays the older time (not relabeled to 10.0).
    stale = rec.traffic_pose_labels(cars, st, ["main"], read_pc=(1.0, 2.0), poll_t=9.7, poll_clock="sim_state")
    assert stale["ts"] == 10.0 and stale["poll_t"] == 9.7, stale
    assert stale["dt_pose_cam"] == round(9.7 - 10.0, 6) and stale["dt_pose_cam"] != 0.0, stale
    assert stale["clock_mismatch"] is False and stale["read_pc"] == [1.0, 2.0], stale
    # Unstepped, no explicit poll_t: mid(read_pc) tagged perf, dt = mid - cap_est.
    perf = {"main": {"cap_est": 4.0, "cap_clock": "perf"}}
    mid = rec.traffic_pose_labels(cars, perf, ["main"], read_pc=(5.0, 5.2))
    assert mid["poll_t"] == 5.1 and mid["poll_clock"] == "perf" and mid["dt_pose_cam"] == round(5.1 - 4.0, 6), mid
    assert mid["clock_mismatch"] is False, mid
    # read_pc-derived poll is tagged perf: vs a sim_state cam stamp, dt is null (not 1.5-10).
    mixed = rec.traffic_pose_labels(cars, st, ["main"], (1.0, 2.0))
    assert mixed["poll_t"] == 1.5 and mixed["poll_clock"] == "perf", mixed
    assert mixed["dt_pose_cam"] is None and mixed["clock_mismatch"] is True, mixed
    print("poll_t kept distinct from ts; stale poll -> nonzero dt_pose_cam, never relabeled")


def check_reader_never_forward_fills_null() -> None:
    """A consumer must not copy a previous traffic_pose onto a null/missing row (non-1.36 2 Hz gaps)."""
    from python.collect import recorder_v4 as rec

    rows = [
        {"i": 0, "traffic_pose": {"ts": 1.0, "poll_t": 1.0, "cars": [{"id": 7, "pos": [1, 2, 3]}]}},
        {"i": 1, "traffic_pose": None},
        {"i": 2},  # field missing
        {"i": 3, "tags": {"traffic_pose": None}},
        {"i": 4, "traffic_pose": {"ts": 2.0, "poll_t": 2.0, "cars": [{"id": 8, "pos": [4, 5, 6]}]}},
    ]
    got = [rec.traffic_pose_of(row) for row in rows]
    assert got[0]["cars"][0]["id"] == 7 and got[4]["cars"][0]["id"] == 8
    assert got[1] is None and got[2] is None and got[3] is None, got
    # The sequential (non-1.36) collector path already writes null on off-cadence rows.
    # ticks=5 stays inside one 0.5 s period (see check_no_extra_serial_waits).
    r = _run(CARS, None, ticks=5)
    poses = [rec.traffic_pose_of(row) for row in r["rows"]]
    assert poses[0] is not None and poses[0]["cars"], poses
    assert all(p is None for p in poses[1:]), poses
    r2 = _run(CARS, None, ticks=7)
    poses2 = [rec.traffic_pose_of(row) for row in r2["rows"]]
    on = [i for i, p in enumerate(poses2) if p is not None]
    assert on[0] == 0 and on[1] in (5, 6) and len(on) == 2, on
    assert poses2[on[0]]["cars"] and poses2[on[1]]["cars"], poses2
    print(f"traffic_pose_of never forward-fills: 3 nulls stay None, sequential clip nulls={sum(p is None for p in poses)}")


def check_2hz_flag_keeps_cadence_on_136() -> None:
    """GVD_TRAFFIC_POSE_2HZ / --traffic-pose-2hz force the 2 Hz read on a pipelined 1.36 wire."""
    import os

    try:
        r = _run(CARS, "1.36", ticks=5, extra=["--traffic-pose-2hz"])
    except SystemExit as exc:
        raise AssertionError("--traffic-pose-2hz was not accepted") from exc
    assert r["traffic_calls"] == 1 and r["own_waits"] == 0, (r["traffic_calls"], r["kinds"])
    assert _pose(r["rows"][0])["cars"]
    assert all(row.get("traffic_pose") is None for row in r["rows"][1:]), [row.get("traffic_pose") for row in r["rows"]]
    old = os.environ.get("GVD_TRAFFIC_POSE_2HZ")
    os.environ["GVD_TRAFFIC_POSE_2HZ"] = "1"
    try:
        env_r = _run(CARS, "1.36", ticks=5)
    finally:
        if old is None:
            os.environ.pop("GVD_TRAFFIC_POSE_2HZ", None)
        else:
            os.environ["GVD_TRAFFIC_POSE_2HZ"] = old
    assert env_r["traffic_calls"] == 1, env_r["traffic_calls"]
    assert all(row.get("traffic_pose") is None for row in env_r["rows"][1:])
    r7 = _run(CARS, "1.36", ticks=7, extra=["--traffic-pose-2hz"])
    poses = [row.get("traffic_pose") for row in r7["rows"]]
    on = [i for i, p in enumerate(poses) if p is not None]
    assert r7["traffic_calls"] == 2 and r7["own_waits"] == 0, (r7["traffic_calls"], r7["kinds"])
    assert on[0] == 0 and on[1] in (5, 6) and len(on) == 2, on
    print("2 Hz flag/env: 1 traffic read on 1.36, later rows traffic_pose=null")


def check_clock_mismatch_nulls_dt() -> None:
    """A cam stamp on sim_state and a poll on perf must not emit a cross-clock dt."""
    from python.collect import recorder_v4 as rec

    cars = cl.parse_traffic(json.dumps(CARS))
    st = {"main": {"cap_est": 10.0, "cap_clock": "sim_state"}}
    got = rec.traffic_pose_labels(cars, st, ["main"], read_pc=(5.0, 5.2), poll_t=5.1, poll_clock="perf")
    assert got["ts"] == 10.0 and got["ts_clock"] == "sim_state", got
    assert got["poll_t"] == 5.1 and got["poll_clock"] == "perf", got
    assert got["dt_pose_cam"] is None, ("cross-clock dt must be null, not a number", got["dt_pose_cam"])
    assert got["clock_mismatch"] is True, got
    # Same values, matching tags: a number is allowed (and required).
    ok = rec.traffic_pose_labels(cars, st, ["main"], poll_t=10.0, poll_clock="sim_state")
    assert ok["dt_pose_cam"] == 0.0 and ok["clock_mismatch"] is False, ok
    print("clock mismatch: dt_pose_cam=null, clock_mismatch=true (matched clocks still compute dt)")


def check_unstepped_cap_est_and_poll_t_are_perf() -> None:
    """Unstepped 1.36 path: cams.main.cap_est and poll_t are both on the perf clock."""
    r = _run(CARS, "1.36")
    stamped = 0
    for row in r["rows"]:
        pose = _pose(row)
        cap = row["cams"]["main"]
        if cap.get("cap_est") is None:
            continue
        stamped += 1
        assert cap.get("cap_clock") == "perf", cap
        assert pose["ts_clock"] == "perf" and pose["poll_clock"] == "perf", pose
        assert pose["ts"] == cap["cap_est"]
        assert pose["poll_t"] is not None and pose["dt_pose_cam"] is not None, pose
        assert pose["clock_mismatch"] is False, pose
    assert stamped >= 1, [row.get("traffic_pose") for row in r["rows"]]
    print(f"unstepped: cap_est and poll_t both cap_clock/ts_clock/poll_clock=perf on {stamped} rows")


def check_ts_clock_present_on_every_row() -> None:
    """Every traffic_pose object carries ts_clock, including cars=[] and an unstamped first frame."""
    for cars in (CARS, []):
        r = _run(cars, "1.36")
        assert r["rows"], cars
        for row in r["rows"]:
            pose = _pose(row)  # 1.36 every-tick: a dict on every row
            assert "ts_clock" in pose, ("ts_clock missing", sorted(pose), row["i"])
            # The key is present even when the value is null (first frame has no cap_est).
    print("ts_clock present on every traffic_pose object (1.36, cars and empty)")


def check_chunk_reports_up_in_lua() -> None:
    """TRAFFIC_CHUNK under lua5.1: ``up`` from getDirectionVectorUp; an object without it still reports."""
    lua = shutil.which("lua5.1") or shutil.which("lua")
    assert lua, "lua5.1 is required by the offline suite"
    prelude = r"""
local function vec(x,y,z) return {x=x,y=y,z=z} end
local function enc(v)
  local t = type(v)
  if t == 'number' then return string.format('%.6f', v) end
  if t == 'string' then return '"'..v..'"' end
  if t == 'table' then
    if #v > 0 then local o={} for i=1,#v do o[#o+1]=enc(v[i]) end return '['..table.concat(o,',')..']' end
    local o={} for k,x in pairs(v) do o[#o+1]='"'..k..'":'..enc(x) end table.sort(o) return '{'..table.concat(o,',')..'}'
  end
  return 'null'
end
jsonEncode = enc
local function car(name, id, up)
  local o = {}
  function o:getField(_, _) return name end
  function o:getID() return id end
  function o:getPosition() return vec(1,2,3) end
  function o:getVelocity() return vec(0,9,0) end
  function o:getDirectionVector() return vec(0,1,0) end
  if up then function o:getDirectionVectorUp() return vec(0,0.1,0.995) end end
  return o
end
local player = {}
local objs = {player, car('gvd_traffic_0', 7, true), car('old', 8, false)}
be = {}
function be:getPlayerVehicle(_) return player end
function be:getObjectCount() return #objs end
function be:getObject(i) return objs[i+1] end
"""
    script = prelude + "\nlocal function chunk() " + cl.TRAFFIC_CHUNK + " end\nio.write(chunk())\n"
    out = subprocess.run([lua, "-"], input=script, capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    by = {c["name"]: c for c in cl.parse_traffic(out.stdout)}
    assert by["gvd_traffic_0"].get("up") == [0.0, 0.1, 0.995], out.stdout
    assert by["old"].get("up", "missing") is None and by["old"]["pos"] == [1.0, 2.0, 3.0], out.stdout
    print("TRAFFIC_CHUNK reports up in lua5.1; missing getDirectionVectorUp -> up null")


def main() -> None:
    checks = [
        check_labels_every_row_at_frame_cap_est,
        check_zero_cars_empty_list_no_lookup,
        check_no_extra_serial_waits,
        check_sequential_wire_keeps_cadence,
        check_failed_read_is_null,
        check_stepped_ts_is_sim_t,
        check_stamp_pick,
        check_poll_t_not_silently_relabeled,
        check_reader_never_forward_fills_null,
        check_2hz_flag_keeps_cadence_on_136,
        check_clock_mismatch_nulls_dt,
        check_unstepped_cap_est_and_poll_t_are_perf,
        check_ts_clock_present_on_every_row,
        check_chunk_reports_up_in_lua,
    ]
    failed = []
    for check in checks:
        try:
            check()
        except Exception as exc:  # noqa: BLE001 - report every check, then fail
            failed.append(check.__name__)
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {str(exc)[:300]}")
    print(f"checks passed {len(checks) - len(failed)}/{len(checks)}")
    if failed:
        raise SystemExit(1)
    print("test_recorder_traffic_pose: OK")


if __name__ == "__main__":
    main()
