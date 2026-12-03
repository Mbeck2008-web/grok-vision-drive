#!/usr/bin/env python3
"""Spec C: the per-tick whole-map signal request rides the vehicle poll's game frame.

Main sends ``GetTrafficSignalMapNodes`` AFTER the row is submitted and blocks one game frame for the
reply (``append_signal_tick``: signals_s ~25.8 ms of other_s at 8 cams on IQU45). With
``--signals-prefetch on`` (default, BeamNGpy 1.36.x only, same gate as the control probe) the request is
written right before the vehicle poll (``python/collect/signals_prefetch.py``), the game answers it on the
poll's frame, and the reply is read (and written to ``signals.jsonl``) at the old place, after submit.

Pinned here, one fail-first check per Skeptic AC item:

(a) parity      ``signals.jsonl`` lines are byte-identical to the serial path (same code writes them), ok and error rows.
(b) stamp       the shift is STATED and pinned: the snapshot is sampled in the SAME game frame as the tick's vehicle
                poll / ego pose (prefetch) instead of one frame AFTER it (main). ``t`` (the join key), the camera
                stamps and the payload are unchanged; each new row carries ``sig = {mode, pc_send}``.
(c) wire        socket calls on a fake BeamNGpy wire: no wait of its own per tick, one request and one reply per row,
                replies matched by request id whatever order the game answers (no cross-talk with probe, traffic or poll).
(d) failure     an error reply writes the same ``{t, err}`` row as main; a hang is a bounded wait (no socket-timeout
                change) that marks ``sig.mode == "timeout"``, never retries, leaves no stale reply behind, and the
                next tick pairs its own reply.
(h) light-flip  a lamp changes at game frame k (a boundary). After warmup, head's label is 1 game frame newer than
                the shmem/stub image (main: 2). Head is closer; the residual 1-frame offset is reported, not hidden.
(e) consumers   every reader that pairs signal state with a state row/cam frame still gets its row (labels, QC world
                signals, intersection signs); the reader inventory is pinned so a new reader needs a review.
(f) version     rows written by this change are told from older ones by ``sig`` (``row_signals_mode``).
"""
from __future__ import annotations

import contextlib
import io
import numpy as np
import itertools
import json
import os
import re
import socket
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import test_collect_tick as T  # noqa: E402  (its fake BeamNGpy wire: _Game/_Conn/_WireBng)
from gvd_test_env import collect_root  # noqa: E402
import scripts.collect_scene_lanes as collect  # noqa: E402
from python.collect.auto_mode import stop_file  # noqa: E402

STATES = ["red", "green", "amber"]
NORM = ["red", "green", "yellow"]  # signal_labels._LAMP_ALIASES
SIG_TYPE, SIG_REPLY = "GetTrafficSignalMapNodes", "TrafficSignalMapNodes"


def _entry(n: int, frame: int | None = None) -> dict:
    e = {"instance": "trafficLight 1", "pos": {"x": 0.4, "y": 20.0, "z": 0.5}, "state": STATES[n % 3], "action": 1.0}
    if frame is not None:
        e["frame"] = frame
    return e


class SigApi:
    """beamngpy ``TrafficSignalsApi``: ``_send`` is the engine connection's send; the call blocks on the reply."""

    def __init__(self, bng) -> None:
        self._send = bng._send

    def get_map_node_signals(self):
        return self._send({"type": SIG_TYPE}).recv(SIG_REPLY)["data"]


class SigBng(T._WireBng):
    """The fake engine wire plus a signals API. Payload = f(call number), plus the game frame when asked."""

    def __init__(self, vehicle, game, *, fail_on=(), frame_in_payload=False) -> None:
        super().__init__(vehicle, game)
        self.game, self.sig_calls, self.fail_on, self.frame_in_payload = game, 0, set(fail_on), frame_in_payload
        self.traffic_signals = SigApi(self)

    def _answer(self, data):
        if data["type"] != SIG_TYPE:
            return super()._answer(data)
        self.sig_calls += 1
        if self.sig_calls in self.fail_on:
            return RuntimeError("bngError: signals")
        frame = len(self.game.frames) if self.frame_in_payload else None
        return {"type": SIG_REPLY, "data": {"N1": {"N2": [_entry(self.sig_calls, frame)]}}}


def _kind(data: dict) -> str:
    return "signals" if data["type"] == SIG_TYPE else T._kind(data)


def run(mode: str, *, fail_on=(), frame_in_payload=False, version: object = "1.36", ticks: int = 6) -> dict:
    real_version = collect._beamngpy_version
    collect._beamngpy_version = lambda: version  # type: ignore[assignment]
    try:
        with collect_root() as root:
            out = root / "scene"
            game = T._Game()
            vehicle = T._WireVehicle(stop_file(out), game, stop_after=ticks)
            bng = SigBng(vehicle, game, fail_on=fail_on, frame_in_payload=frame_in_payload)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                flag = [] if os.environ.get("SIGPF_MAIN_BASELINE") else ["--signals-prefetch", mode]  # evidence only: run these checks on main's code
                code = T._collect(root, out, bng, ["--ctl-probe-every", "1"] + flag)
            text = buf.getvalue()
            assert code == 0, (code, text[-1500:])
            state_lines = (out / "state.jsonl").read_text(encoding="utf-8").splitlines()
            sig_lines = (out / "signals.jsonl").read_text(encoding="utf-8").splitlines()
            res = {"rows": [json.loads(x) for x in state_lines], "sig_lines": sig_lines, "sig": [json.loads(x) for x in sig_lines],
                   "kinds": [[_kind(d) for d in fr] for fr in game.frames], "bng": bng, "vehicle": vehicle, "text": text,
                   "ticks_jsonl": [json.loads(x) for x in (out / "ticks.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]}
            res["wc_dir"] = out
            res["clip_points"] = _clip_points(out)
    finally:
        collect._beamngpy_version = real_version  # type: ignore[assignment]
    assert len(res["rows"]) >= ticks - 1 and len(res["sig"]) == len(res["rows"]), (len(res["rows"]), len(res["sig"]))
    return res


def _clip_points(out: Path):
    from python.train.clip_qc import _extract_world_signals

    return _extract_world_signals(out)


def _strip_t(line: str) -> str:
    """The line without its trailing ``"t": <wall time>`` (sort_keys puts t last): the rest must be byte-equal."""
    m = re.search(r', "t": [0-9.]+\}$', line)
    assert m, line[-120:]
    return line[: m.start()]


# ---------------------------------------------------------------- (a) parity
def check_a_parity_lines_and_payload() -> None:
    off, on = run("off"), run("on")
    assert len(off["sig_lines"]) == len(on["sig_lines"]) >= 4
    for a, b in zip(off["sig_lines"], on["sig_lines"]):
        assert _strip_t(a) == _strip_t(b), (a[:200], b[:200])
    # the join key: each signals row's t is its state row's t, to the digit, in both modes
    for res in (off, on):
        assert [s["t"] for s in res["sig"]] == [r["t"] for r in res["rows"]], "signals t != state t"
    assert off["clip_points"] == on["clip_points"]


class _Fake:
    """A bng whose signals API is a real send-then-recv pair over ``_BufConn``."""

    def __init__(self, conn, *, no_send=False) -> None:
        self.conn = conn
        self.traffic_signals = _FakeApi(conn, no_send)


class _FakeApi:
    def __init__(self, conn, no_send) -> None:
        if not no_send:
            self._send = conn.send
        self.conn = conn

    def get_map_node_signals(self):
        return self.conn.send({"type": SIG_TYPE}).recv(SIG_REPLY)["data"]


class _Pending:
    def __init__(self, conn, rid) -> None:
        self.connection, self.req_id = conn, rid

    def recv(self, type=None):  # noqa: A002
        msg = self.connection.recv(self.req_id)
        if isinstance(msg, Exception):
            raise msg
        if type and msg["type"] != type:
            raise ValueError(f"got {msg['type']} expected {type}")
        return msg


class _BufConn:
    """beamngpy 1.36 ``Connection``: ``send`` writes, ``recv(req_id)`` reads the socket until its id, buffering the others;
    an empty socket is the socket timeout. ``inbox`` is what the game has sent back (each with ``_id``)."""

    def __init__(self) -> None:
        self.req_id, self.sent, self.inbox, self.received_messages, self.skt_recvs = 0, [], [], {}, 0

    def send(self, data):
        self.req_id += 1
        self.sent.append((self.req_id, dict(data)))
        return _Pending(self, self.req_id)

    def recv(self, req_id):
        if req_id in self.received_messages:
            return self.received_messages.pop(req_id)
        while True:
            if not self.inbox:
                raise socket.timeout("timed out")
            self.skt_recvs += 1
            msg = dict(self.inbox.pop(0))
            rid = msg.pop("_id")
            if "bngError" in msg:
                msg = RuntimeError(msg["bngError"])
            if rid == req_id:
                return msg
            self.received_messages[rid] = msg


def _reply(rid, payload=None, err=None):
    return {"_id": rid, "bngError": err} if err else {"_id": rid, "type": SIG_REPLY, "data": payload}


def check_a_parity_unit_ok_and_error_rows() -> None:
    from python.collect.recorder_v4 import append_signal_tick
    from python.collect.signals_prefetch import SignalsPrefetch

    payload = {"N1": {"N2": [_entry(1)]}}
    cases = {"ok": _reply(1, payload), "error": _reply(1, err="boom"), "timeout": None}
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        for name, reply in cases.items():
            a, b = Path(d) / f"a_{name}.jsonl", Path(d) / f"b_{name}.jsonl"
            serial = _BufConn()
            if reply:
                serial.inbox = [dict(reply)]
            append_signal_tick(a, _Fake(serial), 1.5)
            pre = _BufConn()
            sp = SignalsPrefetch(True)
            assert sp.send(_Fake(pre)) is True
            if reply:
                pre.inbox = [dict(reply)]
            sp.finish(b, _Fake(pre), 1.5, True)
            assert a.read_bytes() == b.read_bytes() and a.read_bytes(), (name, a.read_bytes()[:160], b.read_bytes()[:160])
        # no API at all: same {t, err} row, and nothing sent
        a, b = Path(d) / "a_none.jsonl", Path(d) / "b_none.jsonl"
        append_signal_tick(a, object(), 2.5)
        sp = SignalsPrefetch(True)
        assert sp.send(object()) is False
        sp.finish(b, object(), 2.5, True)
        assert a.read_bytes() == b.read_bytes() and b"missing traffic_signals" in b.read_bytes()


# ---------------------------------------------------------------- (b) stamp relation
def check_b_stamp_relation_pinned() -> None:
    on = run("on", frame_in_payload=True)
    off = run("off", frame_in_payload=True)
    polls = lambda r: [i for i, k in enumerate(r["kinds"]) if "poll" in k]  # noqa: E731
    for res, shift in ((on, 0), (off, 1)):
        p = polls(res)
        assert len(p) == len(res["rows"]), (len(p), len(res["rows"]))
        for k, (row, sig) in enumerate(zip(res["rows"], res["sig"])):
            frame = sig["signals"]["N1"]["N2"][0]["frame"]
            mode = (row.get("sig") or {}).get("mode")
            if mode == "veh_frame":
                assert frame == p[k], (k, mode, frame, p[k])  # sampled on the vehicle poll's own frame
            else:  # main's order: a frame of its own AFTER the poll (tick 0 also waits for the veh_meta ask first)
                assert frame > p[k] and (k == 0 or frame == p[k] + 1), (k, mode, frame, p[k])
    assert all((r["sig"] or {}).get("mode") == "veh_frame" for r in on["rows"]), [r.get("sig") for r in on["rows"]]
    assert all((r["sig"] or {}).get("mode") == "serial" for r in off["rows"]), [r.get("sig") for r in off["rows"]]
    for row in on["rows"]:
        ego, sig = row["ego"], row["sig"]
        # the request is written inside the ego pose-read bracket, after every camera's capture bracket closed
        assert ego["pc_before"] <= sig["pc_send"] <= ego["pc_after"], (ego["pc_before"], sig["pc_send"], ego["pc_after"])
        for cid, cam in row["cams"].items():
            if cam.get("cap_hi") is not None:
                assert cam["cap_hi"] <= sig["pc_send"], (cid, cam["cap_hi"], sig["pc_send"])
    # unchanged by the move: t, the camera stamps' fields and the payload shape
    for a, b in zip(off["rows"], on["rows"]):
        assert set(a["cams"]) == set(b["cams"]) and list(a["ego"]) == list(b["ego"])
        for cid in a["cams"]:
            assert set(a["cams"][cid]) == set(b["cams"][cid]), cid
    for k, (row, sig) in enumerate(zip(on["rows"], on["sig"])):
        assert sig["t"] == row["t"]


# ---------------------------------------------------------------- (c) wire / socket calls
def check_c_wire_round_trips() -> None:
    on, off = run("on"), run("off")
    rows = len(on["rows"])
    for res, own in ((on, 0), (off, rows)):
        sig_n = sum(k.count("signals") for k in res["kinds"])
        assert sig_n == rows == res["bng"].sig_calls, (sig_n, rows, res["bng"].sig_calls)
        # waits that carried a signals request but no sensor poll = the extra game frame this tick paid for it
        own_waits = sum(1 for k in res["kinds"] if "signals" in k and "poll" not in k)
        assert own_waits == own, (own_waits, own, res["kinds"])
        assert not res["bng"].connection.replies and not res["vehicle"].connection.replies, "unread replies left on the wire"
    tick_waits = lambda r: sum(1 for k in r["kinds"] if {"poll", "signals", "probe", "traffic"} & set(k))  # noqa: E731
    assert tick_waits(on) == len(on["rows"]) and tick_waits(off) == 2 * len(off["rows"]), (tick_waits(on), tick_waits(off))
    # signals sent before the poll's wait, in the same frame as probe/traffic/poll
    for k in on["kinds"]:
        if "signals" in k:
            assert "poll" in k and "probe" in k, k


def check_c_no_cross_talk_any_reply_order() -> None:
    """sig, probe, traffic and poll replies arrive in every possible order on one connection: each caller gets its own."""
    from python.collect.signals_prefetch import SignalsPrefetch

    sent_types = [SIG_TYPE, "QueueLuaCommandVE", "QueueLuaCommandGE", "SensorRequest"]
    reply_types = [SIG_REPLY, "ExecutedLuaChunkVE", "ExecutedLuaChunkGE", "SensorData"]
    import tempfile

    for order in itertools.permutations(range(4)):
        conn = _BufConn()
        bng = _Fake(conn)
        sp = SignalsPrefetch(True)
        assert sp.send(bng)  # id 1
        others = [conn.send({"type": t}) for t in sent_types[1:]]  # ids 2, 3, 4
        assert [r.req_id for r in others] == [2, 3, 4]
        data = {1: {"N1": {"N2": [_entry(7)]}}}
        conn.inbox = [{"_id": i + 1, "type": reply_types[i], "data": data.get(i + 1, {"who": i + 1}), "resp": f"r{i + 1}"} for i in order]
        got = [o.recv(reply_types[i + 1]) for i, o in enumerate(others)]  # poll waits; others buffered
        assert [g["resp"] for g in got] == ["r2", "r3", "r4"], (order, got)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "s.jsonl"
            sp.finish(p, bng, 3.5, True)
            row = json.loads(p.read_text(encoding="utf-8"))
        assert row == {"signals": data[1], "t": 3.5}, (order, row)
        assert not conn.received_messages and not conn.inbox, (order, conn.received_messages)
        assert conn.skt_recvs == 4 and len(conn.sent) == 4, (conn.skt_recvs, len(conn.sent))  # one request, one reply, each


# ---------------------------------------------------------------- (d) failure path
def check_d_failure_in_loop_next_tick_pairs() -> None:
    fail = {2, 4}
    off, on = run("off", fail_on=fail, frame_in_payload=False), run("on", fail_on=fail, frame_in_payload=False)
    assert len(on["sig"]) == len(on["rows"]) >= 5  # the tick loop kept writing rows
    for a, b in zip(off["sig_lines"], on["sig_lines"]):
        assert _strip_t(a) == _strip_t(b), (a[:160], b[:160])
    errs = [s for s in on["sig"] if "err" in s]
    assert [s["err"] for s in errs] == ["get_map_node_signals failed: bngError: signals"] * 2, errs
    ok_n = [s["signals"]["N1"]["N2"][0]["state"] for s in on["sig"] if "signals" in s]
    assert ok_n == [STATES[n % 3] for n in range(1, len(on["sig"]) + 1) if n not in fail], ok_n  # each ok tick got its OWN reply
    assert on["bng"].sig_calls == len(on["rows"]), (on["bng"].sig_calls, len(on["rows"]))  # no retry, no extra request
    assert not on["bng"].connection.replies, on["bng"].connection.replies


def check_d_timeout_and_send_failure_unit() -> None:
    from python.collect.recorder_v4 import append_signal_tick
    from python.collect.signals_prefetch import SignalsPrefetch
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        # timeout: the game never answers. Bounded wait, no recv, mode timeout, {t, err}, one request only.
        conn = _BufConn()
        bng = _Fake(conn)
        sp = SignalsPrefetch(True, wait_s=0.0)
        assert sp.send(bng)
        assert sp.settle() == "timeout" and conn.skt_recvs == 0  # never called recv (would be BeamNGpy's unbounded wait)
        p = Path(d) / "t.jsonl"
        assert sp.finish(p, bng, 1.0, True) == "timeout"
        row = json.loads(p.read_text(encoding="utf-8"))
        assert row == {"err": "get_map_node_signals failed: timed out", "t": 1.0}, row
        assert len(conn.sent) == 1 and sp.pending is None and not conn.received_messages and conn.skt_recvs == 0
        tagged = SignalsPrefetch(True, wait_s=0.0)
        tagged.send(_Fake(_BufConn()))
        tagged.settle()
        assert tagged.tag()["mode"] == "timeout"
        conn.inbox = [_reply(1, {"stale": True})]  # the dead tick's reply finally shows up...
        assert sp.send(bng)
        conn.inbox.append(_reply(2, {"N1": {"N2": [_entry(2)]}}))
        sp.finish(p, bng, 2.0, True)  # ...and must not be taken for tick 2's
        last = json.loads(p.read_text(encoding="utf-8").splitlines()[-1])
        assert last == {"signals": {"N1": {"N2": [_entry(2)]}}, "t": 2.0}, last
        assert not conn.received_messages, conn.received_messages  # the stale one was dropped, not kept forever
        # not writing (queue full): the reply is still consumed, nothing is written
        conn.inbox = [_reply(3, {"x": 1})]
        sp.send(bng)
        n_lines = len(p.read_text(encoding="utf-8").splitlines())
        assert sp.finish(p, bng, 3.0, False) == "discarded" and len(p.read_text(encoding="utf-8").splitlines()) == n_lines
        assert not conn.inbox and not conn.received_messages
        # a send that raises: no pending, finish falls back to the serial call (one blocking request, as main)
        class Boom(_Fake):
            def __init__(self, conn):
                super().__init__(conn)

                def bad_send(data):
                    raise OSError("socket gone")

                self.traffic_signals._send = bad_send

        c2 = _BufConn()
        c2.inbox = [_reply(1, {"N1": {"N2": [_entry(9)]}})]
        sp2 = SignalsPrefetch(True)
        assert sp2.send(Boom(c2)) is False and sp2.pending is None and not c2.sent
        q = Path(d) / "fb.jsonl"
        sp2.finish(q, Boom(c2), 4.0, True)
        assert json.loads(q.read_text(encoding="utf-8")) == {"signals": {"N1": {"N2": [_entry(9)]}}, "t": 4.0}
        # disabled / unsupported wire: never sends ahead
        c3 = _BufConn()
        assert SignalsPrefetch(False).send(_Fake(c3)) is False and not c3.sent
        assert SignalsPrefetch(True).send(_Fake(c3, no_send=True)) is False and not c3.sent


def check_d_version_gate_no_prefetch() -> None:
    for bad in ("1.37.0", None):
        r = run("on", version=bad)
        assert all((x.get("sig") or {}).get("mode") == "serial" for x in r["rows"]), bad
        assert sum(1 for k in r["kinds"] if "signals" in k and "poll" not in k) == len(r["rows"]), bad


# ---------------------------------------------------------------- (e) consumers
def check_e_consumers_pair_what_they_expect() -> None:
    from python.collect.signal_labels import label_signs
    from python.train import intersection_labels

    on = run("on")
    off = run("off")
    for res in (on, off):
        flat = [{**r, "pos": r["ego"]["pos"], "dir": r["ego"]["dir"]} for r in res["rows"]]
        signs = label_signs(flat, res["sig"])  # export_signal_labels.py ticks mode: join by t, ego pose from the state row
        assert len(signs) == len(flat)
        for k, (s, row) in enumerate(zip(signs, flat)):
            assert "err" not in s and s["t"] == row["t"], s
            states = [x.get("state") for x in s["signs"]]
            want = NORM[(k + 1) % 3]
            assert states and all(x == want for x in states), (k, s)
        res["signs"] = signs
    assert on["signs"] == [{**s, "t": s["t"]} for s in on["signs"]]
    assert [x["signs"] for x in on["signs"]] == [x["signs"] for x in off["signs"]]
    # intersection_labels.attach_sign_labels: signs.jsonl joined onto trainer rows by t
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "signs.jsonl").write_text("\n".join(json.dumps(s, sort_keys=True) for s in on["signs"]) + "\n", encoding="utf-8")
        rows = [{"t": r["t"]} for r in on["rows"]]
        counts = intersection_labels.attach_sign_labels(rows, default_root=d)
        assert counts["parsed"] == len(rows) and counts["masked"] == 0, counts
    # clip_qc world signals: time-independent static points, same set whichever frame sampled them
    assert on["clip_points"] and on["clip_points"] == off["clip_points"], (on["clip_points"], off["clip_points"])


def check_e_reader_inventory_pinned() -> None:
    """Every non-test file that reads signals.jsonl or calls get_map_node_signals. A new one must be reviewed for how it pairs
    signal state with a cam frame (see notes/signals-prefetch/consumers.md), then added here."""
    known = {
        "python/collect/recorder_v4.py", "python/collect/signals_prefetch.py", "python/collect/signal_labels.py",
        "python/train/clip_qc.py", "scripts/collect_scene_lanes.py", "scripts/export_signal_labels.py",
        "python/train/stop_pred.py", "python/train/train_scene.py", "scripts/stamp_reproj_check.py",
        "python/collect/static_signs.py", "python/train/intersection_labels.py", "python/train/vehicle_labels.py",
        "scripts/stage2b_fixture.py", "scripts/test_occ_runtime_imports.py",
    }
    pat = re.compile(r"signals\.jsonl|SIGNALS_FILE|get_map_node_signals|read_map_node_signals|label_signs|signal_payload|append_signal_tick")
    found = set()
    for sub in ("python", "scripts"):
        for p in (ROOT / sub).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if p.name.startswith("test_") or "/tests/" in rel:
                continue
            if pat.search(p.read_text(encoding="utf-8", errors="replace")):
                found.add(rel)
    new = sorted(found - known)
    assert not new, f"new reader of signal state, review its pairing and add it to consumers.md and this list: {new}"


# ---------------------------------------------------------------- (f) old vs new data
def check_f_version_marker_tells_old_from_new() -> None:
    from python.collect.signals_prefetch import row_signals_mode

    on, off = run("on"), run("off")
    assert {row_signals_mode(r) for r in on["rows"]} == {"veh_frame"}
    assert {row_signals_mode(r) for r in off["rows"]} == {"serial"}
    legacy = {k: v for k, v in on["rows"][0].items() if k != "sig"}
    assert row_signals_mode(legacy) == "legacy_after_submit"  # recorded before this change: sampled one frame after the poll
    assert row_signals_mode({"sig": {"mode": "timeout"}}) == "timeout"
    assert row_signals_mode({"sig": "junk"}) == "legacy_after_submit" and row_signals_mode({}) == "legacy_after_submit"
    # also on the tick log, to read a run without opening state.jsonl
    assert {t.get("sig_mode") for t in on["ticks_jsonl"] if "sig_mode" in t} == {"veh_frame"}
    assert all(isinstance(t.get("sig_s"), float) for t in on["ticks_jsonl"] if "sig_mode" in t)


def check_g_safety_files_untouched() -> None:
    """The change set must not reach heartbeat / AEB / engage code (same file list as safety_zero_diff.log)."""
    import subprocess

    pat = re.compile(r"heartbeat|aeb|engage|safety|supervisor|actuat", re.I)
    files = subprocess.run(["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True).stdout.split()
    safety = [f for f in files if pat.search(f) and not Path(f).name.startswith("test_")]
    changed = subprocess.run(["git", "diff", "--name-only", "origin/main", "--"] + safety, cwd=str(ROOT), capture_output=True, text=True)
    if changed.returncode != 0:
        print("  (no origin/main ref here: safety diff check skipped)")
        return
    assert changed.stdout.split() == [], changed.stdout


def check_d_bounded_timeout_does_not_touch_normal_bytes() -> None:
    """A ready reply is still the same signals.jsonl bytes as the serial path."""
    from python.collect.recorder_v4 import append_signal_tick
    from python.collect.signals_prefetch import SignalsPrefetch
    import tempfile

    payload = {"N1": {"N2": [_entry(1)]}}
    with tempfile.TemporaryDirectory() as d:
        conn = _BufConn()
        conn.inbox = [_reply(1, payload)]
        sp = SignalsPrefetch(True, wait_s=0.0)
        sp.send(_Fake(conn))
        assert sp.settle() == "veh_frame"
        p = Path(d) / "on.jsonl"
        assert sp.finish(p, _Fake(conn), 1.0, True) == "veh_frame"
        main_p = Path(d) / "main.jsonl"
        c2 = _BufConn()
        c2.inbox = [_reply(1, payload)]
        append_signal_tick(main_p, _Fake(c2), 1.0)
        assert p.read_bytes() == main_p.read_bytes(), (p.read_bytes(), main_p.read_bytes())


def _entry_state(state: str, frame: int) -> dict:
    return {"instance": "trafficLight 1", "pos": {"x": 0.4, "y": 20.0, "z": 0.5},
            "state": state, "action": 1.0, "frame": frame}


def _run_with_cam_frames(mode: str, *, flip_at: int, ticks: int = 8) -> dict:
    """Like run(), but cameras record the last completed game frame at capture, and the lamp flips at flip_at."""
    cam_frames: list[int] = []

    class FrameCam:
        resolution = (8, 8)

        def __init__(self, game) -> None:
            self.game = game

        def stream_raw(self):
            # shmem / stub: the picture is whatever the last completed wait already rendered. This path does not wait.
            fr = len(self.game.frames) - 1
            cam_frames.append(fr)
            image = np.zeros((8, 8, 3), dtype=np.uint8)
            image[0, 0] = (8, 16, 24)
            return {"colour": image, "game_frame": fr}

    class FlipBng(SigBng):
        def _answer(self, data):
            if data["type"] != SIG_TYPE:
                return super(SigBng, self)._answer(data)
            self.sig_calls += 1
            frame = len(self.game.frames)
            state = "red" if frame < flip_at else "green"
            return {"type": SIG_REPLY, "data": {"N1": {"N2": [_entry_state(state, frame)]}}}

    real_version = collect._beamngpy_version
    orig_main = collect.main
    collect._beamngpy_version = lambda: "1.36"  # type: ignore[assignment]
    game_holder: list = [None]

    def main_hook(argv):
        collect._attach_cameras = lambda session, veh, cfg: {"main": FrameCam(game_holder[0])}
        return orig_main(argv)

    try:
        collect.main = main_hook  # type: ignore[assignment]
        with collect_root() as root:
            out = root / "scene"
            game = T._Game()
            game_holder[0] = game
            vehicle = T._WireVehicle(stop_file(out), game, stop_after=ticks)
            bng = FlipBng(vehicle, game, frame_in_payload=True)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                flag = [] if os.environ.get("SIGPF_MAIN_BASELINE") else ["--signals-prefetch", mode]
                code = T._collect(root, out, bng, ["--ctl-probe-every", "1"] + flag)
            text = buf.getvalue()
            assert code == 0, (code, text[-1500:])
            rows = [json.loads(x) for x in (out / "state.jsonl").read_text(encoding="utf-8").splitlines()]
            sig = [json.loads(x) for x in (out / "signals.jsonl").read_text(encoding="utf-8").splitlines()]
            kinds = [[_kind(d) for d in fr] for fr in game.frames]
    finally:
        collect._beamngpy_version = real_version  # type: ignore[assignment]
        collect.main = orig_main  # type: ignore[assignment]
    assert len(cam_frames) == len(rows) == len(sig), (cam_frames, len(rows), len(sig))
    from python.collect.signal_labels import label_signs
    flat = [{**r, "pos": r["ego"]["pos"], "dir": r["ego"]["dir"]} for r in rows]
    signs = label_signs(flat, sig)
    return {"rows": rows, "sig": sig, "kinds": kinds, "cam_frames": cam_frames, "signs": signs,
            "polls": [i for i, k in enumerate(kinds) if "poll" in k]}


def _lamp(sig_row: dict) -> str:
    return sig_row["signals"]["N1"]["N2"][0]["state"]


def _sig_frame(sig_row: dict) -> int:
    return sig_row["signals"]["N1"]["N2"][0]["frame"]


def check_h_light_flip_pairing() -> None:
    """A lamp flips at game frame k. Head is closer to the image than main, but not the same frame: report both."""
    # Mid-run after the warmup 'other' frames: probe showed head offset 1, main offset 2, stable from row 2.
    # Flip at a head sig/poll frame in that region (frame 10 in the 8-tick stub).
    FLIP = 10
    on = _run_with_cam_frames("on", flip_at=FLIP, ticks=8)
    off = _run_with_cam_frames("off", flip_at=FLIP, ticks=8)

    def shown(cam_frame: int) -> str:
        # The shmem image is the last completed frame; a flip at k is first visible in an image with cam_frame >= k.
        return "red" if cam_frame < FLIP else "green"

    def pairs(res, expect_offset):
        out = []
        for i, (row, s, cam_fr) in enumerate(zip(res["rows"], res["sig"], res["cam_frames"])):
            sig_fr = _sig_frame(s)
            label = _lamp(s)
            image = shown(cam_fr)
            rec = {"i": i, "t": row["t"], "cam_frame": cam_fr, "sig_frame": sig_fr,
                   "poll_frame": res["polls"][i], "image_state": image, "label_state": label,
                   "match": image == label, "mode": (row.get("sig") or {}).get("mode"),
                   "signs_state": (res["signs"][i]["signs"][0]["state"] if res["signs"][i].get("signs") else None)}
            out.append(rec)
        stable = out[2:]
        assert stable, out
        for rec in stable:
            assert rec["sig_frame"] - rec["cam_frame"] == expect_offset, rec
            assert rec["sig_frame"] == rec["poll_frame"] + (0 if expect_offset == 1 else 1), rec
            want_norm = "red" if rec["label_state"] == "red" else "green"
            assert rec["signs_state"] == want_norm, rec
        return out

    on_rows = pairs(on, 1)
    off_rows = pairs(off, 2)
    # Residual: head's row whose sig_frame == FLIP has cam_frame == FLIP-1,
    # so the image still showed red and the label (and signs.jsonl, by t) is green.
    boundary = [r for r in on_rows if r["sig_frame"] == FLIP]
    assert len(boundary) == 1, (on_rows, FLIP)
    b = boundary[0]
    assert b["cam_frame"] == FLIP - 1 and b["image_state"] == "red" and b["label_state"] == "green" and not b["match"], b
    after = [r for r in on_rows if r["cam_frame"] >= FLIP]
    assert after and all(r["image_state"] == r["label_state"] == "green" and r["match"] for r in after), after
    main_b = [r for r in off_rows if r["sig_frame"] == FLIP]
    assert len(main_b) == 1 and main_b[0]["cam_frame"] == FLIP - 2 and not main_b[0]["match"], main_b
    assert all(r["sig_frame"] - r["cam_frame"] == 1 for r in on_rows[2:])
    assert all(r["sig_frame"] - r["cam_frame"] == 2 for r in off_rows[2:])



def check_h_nonstepped_has_no_game_frame_id() -> None:
    """Hard gate: non-stepped rows must not invent a game frame id on the image or the lamp sample."""
    on = run("on")
    off = run("off")
    for res in (on, off):
        for row, sig in zip(res["rows"], res["sig"]):
            assert "frame" not in sig and "game_frame" not in sig and "sim_t" not in sig, sig
            if "signals" in sig:
                # payload entries also have no game frame (API: instance/pos/state/action)
                def walk(obj):
                    if isinstance(obj, dict):
                        assert "frame" not in obj and "game_frame" not in obj, obj
                        for v in obj.values():
                            walk(v)
                    elif isinstance(obj, list):
                        for v in obj:
                            walk(v)
                walk(sig["signals"])
            for cid, cam in (row.get("cams") or {}).items():
                assert cam.get("sensor_t") is None, (cid, cam)
                assert "game_frame" not in cam and "frame" not in cam, (cid, cam)
            # state row has no invented pair of ids
            assert "sig_frame" not in row and (row.get("sig") or {}).get("frame") is None



CHECKS = [v for k, v in sorted(globals().items()) if k.startswith("check_")]


def main() -> int:
    failed = []
    for fn in CHECKS:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except (Exception, SystemExit):  # noqa: BLE001  (argparse exits on an unknown flag)
            failed.append(fn.__name__)
            print(f"FAIL {fn.__name__}\n{traceback.format_exc(limit=4)}")
    print(f"signals prefetch: {len(CHECKS) - len(failed)}/{len(CHECKS)} passed" + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
