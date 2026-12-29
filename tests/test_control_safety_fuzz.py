"""Adversarial / property / fuzz safety tests for python/control/.

Covers actuate, e2e, echo_link, ego_speed, engage_io, gt_lane_loop, launch_guard, override.
Pins the fail-closed fixes for non-finite inputs (NaN / +-inf) found by runtime probing:
ego_speed.resolve_ego (+inf speed was "known"), launch_guard (NaN speed / NaN-inf dt /
bigint dt), e2e (NaN speed or steer_deg gave NaN steer and throttle 1.0).

Runs under pytest, or via scripts/test_control_safety_fuzz.py without pytest.
All bus files go to a private temp GVD_DOCS_DIR; nothing touches a live BeamNG bus.
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_DOCS = tempfile.mkdtemp(prefix="csf_docs_")
os.environ["GVD_DOCS_DIR"] = _DOCS

import numpy as np  # noqa: E402

from python.control import actuate as A  # noqa: E402
from python.control import e2e as E2  # noqa: E402
from python.control import echo_link as EL  # noqa: E402
from python.control import ego_speed as ES  # noqa: E402
from python.control import engage_io as EIO  # noqa: E402
from python.control import gt_lane_loop as GT  # noqa: E402
from python.control import launch_guard as LG  # noqa: E402
from python.control import override as OV  # noqa: E402

NAN, INF, NINF = float("nan"), float("inf"), float("-inf")
HUGE = 10 ** 400
DOCS = Path(_DOCS)


class FB:
    def __init__(self, seq, fresh=True, mv="1.7.13", spd=5.0):
        self.echo_seq = seq
        self.fresh = fresh
        self.mod_version = mv
        self.speed_mps = spd


def _finite_in(v, lo, hi):
    f = float(v)
    return math.isfinite(f) and lo <= f <= hi


def _raises(fn, *exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# ---------------------------------------------------------------- actuate: gates

def test_heartbeat_fresh_boundaries():
    now = 1000.0
    assert A.heartbeat_fresh(None, now) is False
    assert A.heartbeat_fresh(now, now) is True
    assert A.heartbeat_fresh(now - A.HEARTBEAT_STALE_S, now) is True
    assert A.heartbeat_fresh(now - A.HEARTBEAT_STALE_S - 1e-6, now) is False
    assert A.heartbeat_fresh(NAN, now) is False
    assert A.heartbeat_fresh(NINF, now) is False


def test_may_drive_gate_order():
    kw = dict(path_debug_preview=False, allow_preview_drive=False)
    assert A.may_drive(engaged=False, heartbeat_ok=False, **kw) == (False, "not_engaged")
    assert A.may_drive(engaged=True, heartbeat_ok=False, **kw) == (False, "heartbeat_stale")
    assert A.may_drive(engaged=True, heartbeat_ok=True, **kw) == (True, "ok")
    assert A.may_drive(engaged=True, heartbeat_ok=True, path_debug_preview=True, allow_preview_drive=False) == (False, "preview_blocked")
    assert A.may_drive(engaged=True, heartbeat_ok=True, path_debug_preview=False, allow_preview_drive=False, policy="stub") == (False, "stub_policy")


def test_safe_command_fail_closed():
    base = dict(path_debug_preview=False, allow_preview_drive=False, ego_speed_mps=5.0, planner={"target_v": 10.0})
    c = A.safe_command(engaged=False, heartbeat_ok=True, **base)
    assert (c.throttle, c.brake, c.reason) == (0.0, 1.0, "not_engaged")
    c = A.safe_command(engaged=True, heartbeat_ok=False, **base)
    assert (c.throttle, c.brake, c.reason) == (0.0, 1.0, "heartbeat_stale")
    c = A.safe_command(engaged=True, heartbeat_ok=True, path_debug_preview=False, allow_preview_drive=False,
                       ego_speed_mps=None, planner={"target_v": 10.0, "aeb": "brake"})
    assert (c.throttle, c.brake, c.reason) == (0.0, 0.0, "ego_unknown")


def test_plan_command_aeb_priority_and_bounds():
    path = [{"x": 0.3, "y": float(i)} for i in range(0, 12)]
    for spd in (0.0, 5.0, 30.0, INF):
        c = A.plan_command(path_ego=path, planner={"aeb": "brake", "target_v": 30.0}, ego_speed_mps=spd, seq=1)
        assert (c.throttle, c.brake) == (0.0, 1.0)
        c = A.plan_command(path_ego=path, planner={"aeb": "off", "target_v": 30.0, "ttc_lead": A.AEB_BRAKE_TTC - 1e-9}, ego_speed_mps=spd, seq=1)
        assert (c.throttle, c.brake) == (0.0, 1.0)
        c = A.plan_command(path_ego=path, planner={"aeb": "warn", "target_v": 30.0}, ego_speed_mps=spd, seq=1)
        assert c.throttle == 0.0 and c.brake == 0.35
    # ttc exactly at the threshold is not a full brake
    c = A.plan_command(path_ego=path, planner={"aeb": "off", "target_v": 30.0, "ttc_lead": A.AEB_BRAKE_TTC}, ego_speed_mps=5.0, seq=1)
    assert c.brake < 1.0
    rng = random.Random(7)
    for _ in range(300):
        spd = rng.uniform(-5, 40)
        tv = rng.choice([0.0, rng.uniform(-5, 50), INF, NAN])
        pl = {"target_v": tv, "aeb": rng.choice(["off", "warn", "brake", "x"]),
              "ttc_lead": rng.choice([None, rng.uniform(-1, 5), NINF, NAN])}
        c = A.plan_command(path_ego=path, planner=pl, ego_speed_mps=spd, seq=1)
        assert _finite_in(c.steer, -1, 1) and _finite_in(c.throttle, 0, 1) and _finite_in(c.brake, 0, 1), c
        if pl["aeb"] == "brake" or (pl["ttc_lead"] is not None and pl["ttc_lead"] < A.AEB_BRAKE_TTC):
            assert (c.throttle, c.brake) == (0.0, 1.0), c


def test_plan_command_nan_speed_documented_gap_in_pinned_actuate():
    # actuate.py is sha-pinned (hand-rule guard, scripts/test_trainer2_stop_events.py), so the
    # NaN-speed path is pinned as-is rather than changed here: NaN is not None, so the plan
    # runs; the result stays finite and bounded, and AEB still wins.
    c = A.plan_command(path_ego=None, planner={"target_v": 10.0}, ego_speed_mps=NAN, seq=1)
    assert _finite_in(c.throttle, 0, 1) and _finite_in(c.brake, 0, 1)
    c = A.plan_command(path_ego=None, planner={"target_v": 10.0, "ttc_lead": 0.5}, ego_speed_mps=NAN, seq=1)
    assert (c.throttle, c.brake) == (0.0, 1.0)


def test_tech_control_kwargs_never_reverse_and_bounded():
    rng = random.Random(3)
    vals = [-5.0, -1.0, -0.0, 0.0, 0.005, 0.01, 0.011, 0.5, 0.98, 0.99, 1.0, 3.0, INF, NINF, NAN]
    for _ in range(400):
        s, t, b = rng.choice(vals), rng.choice(vals), rng.choice(vals)
        spd = rng.choice([None, 0.0, 0.5, 0.51, 5.0, NAN])
        kw = A.tech_control_kwargs(s, t, b, speed_mps=spd)
        assert "gear" not in kw
        for k in ("steering", "throttle", "brake", "parkingbrake"):
            assert math.isfinite(float(kw[k]))
        assert -1.0 <= kw["steering"] <= 1.0
        assert 0.0 <= kw["throttle"] <= 1.0 and 0.0 <= kw["brake"] <= 1.0
        assert not (kw["throttle"] > 0.0 and (kw["brake"] > 0.0 or kw["parkingbrake"] > 0.0))
        if not math.isnan(b) and b >= A.TECH_HOLD_BRAKE:
            assert kw["parkingbrake"] == 1.0 and kw["brake"] == 0.0 and kw["throttle"] == 0.0
    rel = A.tech_control_kwargs(0.5, 0.5, 0.5, release=True)
    assert rel == {"steering": 0.0, "throttle": 0.0, "brake": 0.0, "parkingbrake": 0.0}
    # NaN brake maps to the full hold (fail-closed), pinned behaviour of the clip
    assert A.tech_control_kwargs(0.0, 0.0, NAN)["parkingbrake"] == 1.0


def test_gear_classification():
    for g in ("D", "s", " M ", "L", "M2", "1", 1, 2.0):
        assert A.gear_is_forward(g) is True, g
    for g in (None, True, False, "N", "P", "R", "0", 0, "M0", NAN, [], {}):
        assert A.gear_is_forward(g) is False, g
    for g in ("R", "reverse", -1, -2.0):
        assert A.gear_is_reverse(g) is True, g
    for g in (None, True, "D", 0, 1, NAN):
        assert A.gear_is_reverse(g) is False, g
    for g in (INF, NINF):
        assert _raises(lambda: A.gear_is_forward(g), OverflowError)
        assert _raises(lambda: A.gear_is_reverse(g), OverflowError)


def test_aeb_hold_reason_and_null_actuator():
    assert A.is_aeb_hold_reason("aeb_brake") and A.is_aeb_hold_reason("gate:aeb_brake")
    assert not A.is_aeb_hold_reason(None) and not A.is_aeb_hold_reason("aeb_brake ")
    n = A.NullActuator()
    for r in sorted(ES.UNKNOWN_EGO_REASONS):
        c = n.stop(1, r)
        assert (c.throttle, c.brake) == (0.0, 0.0)
    c = n.stop(1, "stop")
    assert (c.throttle, c.brake) == (0.0, 1.0)


# ---------------------------------------------------------------- actuate: bus files

def _write(name, content):
    p = DOCS / name
    if isinstance(content, bytes):
        p.write_bytes(content)
    else:
        p.write_text(content, encoding="utf-8")
    return p


def test_engage_readers_fail_closed_on_corrupt_files():
    now = 2_000_000.0
    good = json.dumps({"engaged": True, "mtime": now})
    bad = [
        json.dumps({"engaged": True, "mtime": now + 100}),   # far future
        '{"engaged": true, "mtime": NaN}',
        '{"engaged": true, "mtime": Infinity}',
        '{"engaged": true}',
        '{"engaged": true, "mtime": "x"}',
        '{"engaged": false, "mtime": %r}' % now,
        "[1,2]", "{torn", b"\xff\xfe{}", "", "null",
    ]
    for reader in (A.read_engage_flag, EIO.read_engage_flag, A.bot_engage_fresh):
        fname = "gvd_bot_engage.json" if reader is A.bot_engage_fresh else "gvd_engage.json"
        _write(fname, good)
        assert reader(now=now) is True, reader
        _write(fname, json.dumps({"engaged": True, "mtime": now - A.ENGAGE_FRESH_S}))
        assert reader(now=now) is True
        _write(fname, json.dumps({"engaged": True, "mtime": now - A.ENGAGE_FRESH_S - 0.01}))
        assert reader(now=now) is False
        _write(fname, json.dumps({"engaged": True, "mtime": now + 1.0}))
        assert reader(now=now) is True  # os.time() whole-second slack
        _write(fname, json.dumps({"engaged": True, "mtime": now + 1.01}))
        assert reader(now=now) is False
        for content in bad:
            _write(fname, content)
            assert reader(now=now) is False, (reader, content)
        (DOCS / fname).unlink()
        assert reader(now=now) is False


def test_bot_engage_latch_and_clear():
    now = 3_000_000.0
    b = EIO.BotEngage()
    _write("gvd_bot_engage.json", json.dumps({"engaged": True, "mtime": now - 100}))
    assert b.poll(now) is False  # leftover from a crashed session
    _write("gvd_bot_engage.json", json.dumps({"engaged": True, "mtime": now}))
    assert b.poll(now) is True
    _write("gvd_bot_engage.json", "{torn")
    assert b.poll(now) is True  # latched; corrupt file does not drop a live latch
    b.clear()
    assert b.poll(now + 0.1) is False
    _write("gvd_bot_engage.json", json.dumps({"engaged": True, "mtime": now + 50}))
    assert b.poll(now + 50) is True  # a new fresh command re-engages after clear
    b2 = EIO.BotEngage()
    _write("gvd_bot_engage.json", json.dumps({"engaged": True, "mtime": now + 60}))
    assert b2.poll(now + 50) is False  # stamp > 1 s in the future is not a live engage


def test_read_ego_feedback_malformed():
    for content in ("[1]", "{torn", b"\xff\xfe", "", '"str"'):
        _write("gvd_ego.json", content)
        assert A.read_ego_feedback() is None, content
    _write("gvd_ego.json", '{"speed_mps": NaN, "steering_input": 1e999, "brake_input": -1e999,'
                           ' "echo_seq": true, "applied_seq": "x", "mod_version": 5,'
                           ' "pos": {"x": 1, "y": 2}}')
    fb = A.read_ego_feedback()
    assert fb is not None
    assert fb.speed_mps is None and fb.steering_input is None and fb.brake_input is None
    assert fb.echo_seq is None and fb.applied_seq == -1 and fb.mod_version is None and fb.pos is None
    _write("gvd_ego.json", '{"speed_mps": 3.5, "echo_seq": 4.0, "mod_version": "1.7.13", "applied_seq": 9}')
    fb = A.read_ego_feedback()
    assert fb.speed_mps == 3.5 and fb.echo_seq == 4 and fb.applied_seq == 9 and fb.fresh
    (DOCS / "gvd_ego.json").unlink()
    assert A.read_ego_feedback() is None


def test_cmd_json_payload_bounds_and_finite_json():
    for s, t, b in ((5, 5, 5), (-5, -5, -5), (INF, INF, INF), (NINF, NINF, NINF)):
        p = A.cmd_json_payload(A.DriveCommand(steer=s, throttle=t, brake=b, seq=2), True)
        assert _finite_in(p["steer"], -1, 1) and _finite_in(p["throttle"], 0, 1) and _finite_in(p["brake"], 0, 1)
        json.dumps(p, allow_nan=False)


def test_cmd_json_actuator_ack_and_unknown_release():
    a = A.CmdJsonActuator()
    a.note_engaged(True)
    a.note_ack(None)
    assert a.acked(5) is False
    fb = A.EgoFeedback(applied_seq=5, applying=True, age_s=0.0)
    a.note_ack(fb)
    assert a.acked(5) is True
    assert a.acked(5 + A.CMD_ACK_SLACK) is True
    assert a.acked(5 + A.CMD_ACK_SLACK + 1) is False
    assert a.acked(4) is False  # ack ahead of seq: previous supervisor
    a.note_ack(A.EgoFeedback(applied_seq=5, applying=True, age_s=A.EGO_FRESH_S + 0.1))
    assert a.acked(5) is False
    a.note_ack(A.EgoFeedback(applied_seq=5, applying=False, age_s=0.0))
    assert a.acked(5) is False
    a.note_engaged(False)
    c = a.stop(3, "ego_unknown")
    assert (c.throttle, c.brake) == (0.0, 0.0)


# ---------------------------------------------------------------- echo_link

def test_echo_gate_sequence_and_staleness():
    g = EL.EchoGate()
    assert g.observe(engaged=False, ego_fb=FB(1), now=0.0).status == EL.STATUS_OFF
    assert g.observe(engaged=True, ego_fb=None, now=0.0).status == EL.STATUS_WAITING
    assert g.observe(engaged=True, ego_fb=FB(1), now=0.0).status == EL.STATUS_FRESH
    assert g.observe(engaged=True, ego_fb=FB(1), now=0.1).status == EL.STATUS_REPEAT
    r = g.observe(engaged=True, ego_fb=FB(1), now=EL.ECHO_STALE_MS / 1000.0)
    assert r.status == EL.STATUS_STALE and r.fault == EL.REASON_ECHO_STALE
    r = g.observe(engaged=True, ego_fb=FB(3), now=0.4)
    assert r.status == EL.STATUS_FRESH and r.gap and r.skipped == 1
    # missing / torn reads age out on the timer
    assert g.observe(engaged=True, ego_fb=None, now=0.5).status == EL.STATUS_REPEAT
    assert g.observe(engaged=True, ego_fb=None, now=0.71).status == EL.STATUS_STALE
    # not-fresh echo (file too old) is not live
    g2 = EL.EchoGate()
    g2.observe(engaged=True, ego_fb=FB(1), now=0.0)
    assert g2.observe(engaged=True, ego_fb=FB(2, fresh=False), now=0.4).status == EL.STATUS_STALE
    # outdated mod
    assert EL.EchoGate().observe(engaged=True, ego_fb=FB(1, mv="1.7.12"), now=0.0).status == EL.STATUS_OUTDATED
    assert EL.EchoGate().observe(engaged=True, ego_fb=FB(None), now=0.0).status == EL.STATUS_OUTDATED
    # gap run
    g3 = EL.EchoGate()
    g3.observe(engaged=True, ego_fb=FB(1), now=0.0)
    seqs = [3, 5, 7]
    out = [g3.observe(engaged=True, ego_fb=FB(s), now=0.1 * i).status for i, s in enumerate(seqs, 1)]
    assert out[-1] == EL.STATUS_STALE and out[0] == EL.STATUS_FRESH
    # counter step back (mod reload) counts as a gap, not a repeat
    g4 = EL.EchoGate()
    g4.observe(engaged=True, ego_fb=FB(10), now=0.0)
    r = g4.observe(engaged=True, ego_fb=FB(1), now=0.1)
    assert r.status == EL.STATUS_FRESH and r.skipped == -1
    # disengage forgets
    assert g4.observe(engaged=False, ego_fb=FB(1), now=0.2).status == EL.STATUS_OFF
    assert g4.observe(engaged=True, ego_fb=FB(1), now=0.3).status == EL.STATUS_FRESH


def test_echo_gate_backwards_clock_is_documented():
    # monotonic clock never goes back; if it did, since is clamped to 0 (repeat). Pinned as-is.
    g = EL.EchoGate()
    g.observe(engaged=True, ego_fb=FB(1), now=100.0)
    r = g.observe(engaged=True, ego_fb=FB(1), now=50.0)
    assert r.status == EL.STATUS_REPEAT and r.since_ms == 0.0
    assert g.observe(engaged=True, ego_fb=FB(1), now=100.3).status == EL.STATUS_REPEAT
    assert g.observe(engaged=True, ego_fb=FB(1), now=100.31).status == EL.STATUS_STALE


def test_echo_versions_and_telemetry():
    assert EL.parse_version("1.7.13") == (1, 7, 13)
    assert EL.parse_version("1.7.13-alpha-abc") == (1, 7, 13)
    for v in (None, 5, "x", "1..2", "", "1.a"):
        assert EL.parse_version(v) is None
    assert EL.mod_outdated(FB(1, mv=None)) is True
    assert EL.mod_outdated(FB(1, mv="1.8.0")) is False
    assert "1.7.13" in EL.outdated_message(FB(None, mv=None))
    assert "no echo_seq" in EL.outdated_message(FB(None))
    t = EL.EchoRead(status=EL.STATUS_FRESH, seq=2, skipped=1, since_ms=12.34).telemetry()
    assert t == {"status": "fresh", "seq": 2, "skipped": 1, "since_ms": 12.3}
    assert EL.EchoRead(status=EL.STATUS_OUTDATED).fault == EL.REASON_ECHO_OUTDATED


def test_session_echo_baseline_and_speed():
    s = EL.SessionEcho()
    assert s.observe(ego_fb=FB(5), now=0.0).status == EL.STATUS_WAITING  # baseline only
    assert s.speed_mps is None
    assert s.observe(ego_fb=FB(5), now=0.1).status == EL.STATUS_WAITING
    r = s.observe(ego_fb=FB(6, spd=7.0), now=0.2)
    assert r.status == EL.STATUS_FRESH and s.speed_mps == 7.0
    assert s.observe(ego_fb=FB(6), now=0.3).status == EL.STATUS_REPEAT and s.speed_mps == 7.0
    assert s.observe(ego_fb=FB(6), now=0.7).status == EL.STATUS_STALE and s.speed_mps is None
    tel = s.telemetry()
    assert tel["baseline_seq"] == 5 and tel["advanced"] is True
    s2 = EL.SessionEcho()
    s2.observe(ego_fb=None, now=0.0)
    assert s2.observe(ego_fb=FB(9), now=0.1).status == EL.STATUS_WAITING  # first seq is baseline
    assert s2.observe(ego_fb=FB(10), now=0.2).status == EL.STATUS_FRESH
    s3 = EL.SessionEcho()
    s3.observe(ego_fb=FB(1, mv="1.0.0"), now=0.0)
    assert s3.observe(ego_fb=FB(2, mv="1.0.0"), now=0.1).status == EL.STATUS_OUTDATED


def test_echo_rate_meter_summary():
    m = EL.EchoRateMeter()
    assert m.step(EL.EchoRead(), 0.0, False) is None
    t = 0.0
    for i in range(10):
        t += 0.05
        assert m.step(EL.EchoRead(status=EL.STATUS_FRESH, seq=i), t, True) is None
    out = m.step(EL.EchoRead(status=EL.STATUS_OFF), t + 0.05, False)
    assert out is not None and out["engagements"] == 1 and out["ticks"] == 9
    assert out["fresh"] == 10 and out["echo_hz"] is not None
    assert m.finish() is not None
    m2 = EL.EchoRateMeter()
    assert m2.finish() is None


# ---------------------------------------------------------------- ego_speed

def test_resolve_ego_contract():
    e = ES.resolve_ego(echo_status=None, echo_speed_mps=None, tech_speed_mps=None, tech_stale=None)
    assert e.mps is None and not e.known and e.reason == ES.REASON_EGO_UNKNOWN
    e = ES.resolve_ego(echo_status=None, echo_speed_mps=None, tech_speed_mps=-3.0, tech_stale=False)
    assert e.mps == 0.0 and e.known and e.reason == "none"
    e = ES.resolve_ego(echo_status=None, echo_speed_mps=None, tech_speed_mps=3.0, tech_stale=True)
    assert e.mps is None and e.reason == ES.REASON_HEARTBEAT_STALE
    e = ES.resolve_ego(echo_status="fresh", echo_speed_mps=4.0, tech_speed_mps=None, tech_stale=None)
    assert e.mps == 4.0 and e.source == "lua"
    e = ES.resolve_ego(echo_status="stale", echo_speed_mps=4.0, tech_speed_mps=None, tech_stale=None)
    assert e.mps is None and e.reason == EL.REASON_ECHO_STALE
    e = ES.resolve_ego(echo_status="outdated", echo_speed_mps=4.0, tech_speed_mps=None, tech_stale=None)
    assert e.mps is None and e.reason == EL.REASON_ECHO_OUTDATED
    e = ES.resolve_ego(echo_status="waiting", echo_speed_mps=4.0, tech_speed_mps=None, tech_stale=None)
    assert e.mps is None and e.reason == ES.REASON_EGO_UNKNOWN
    e = ES.resolve_ego(echo_status="fresh", echo_speed_mps=None, tech_speed_mps=None, tech_stale=None)
    assert e.mps is None


def test_resolve_ego_nonfinite_is_unknown():
    for bad in (INF, NINF, NAN, "nan", "inf"):
        for st in ("fresh", "repeat"):
            e = ES.resolve_ego(echo_status=st, echo_speed_mps=bad, tech_speed_mps=None, tech_stale=None)
            assert e.mps is None and e.reason == ES.REASON_EGO_UNKNOWN, (bad, st, e)
            assert ES.engage_gate(True, True, e) == (False, ES.REASON_EGO_UNKNOWN)
        e = ES.resolve_ego(echo_status="fresh", echo_speed_mps=3.0, tech_speed_mps=bad, tech_stale=False)
        assert e.mps is None and e.reason == ES.REASON_EGO_UNKNOWN, (bad, e)
        assert ES.engage_gate(True, True, e)[0] is False
    # stale tech still reports heartbeat_stale first
    e = ES.resolve_ego(echo_status=None, echo_speed_mps=None, tech_speed_mps=INF, tech_stale=True)
    assert e.reason == ES.REASON_HEARTBEAT_STALE
    # negative readings clamp to 0 (stopped), unchanged
    assert ES.resolve_ego(echo_status="fresh", echo_speed_mps=-2.0, tech_speed_mps=None, tech_stale=None).mps == 0.0
    assert ES.resolve_ego(echo_status=None, echo_speed_mps=None, tech_speed_mps=-2.0, tech_stale=False).mps == 0.0
    # finite values unchanged
    assert ES.resolve_ego(echo_status=None, echo_speed_mps=None, tech_speed_mps=HUGE // HUGE * 2, tech_stale=False).mps == 2.0


def test_engage_gate():
    ok = ES.EgoSpeed(1.0, "lua", "fresh")
    unk = ES.EgoSpeed(None, "lua", "echo_stale")
    assert ES.engage_gate(False, True, ok) == (False, "not_engaged")
    assert ES.engage_gate(True, False, ok) == (False, ES.REASON_LATCHED_BEFORE_START)
    assert ES.engage_gate(True, True, unk) == (False, "echo_stale")
    assert ES.engage_gate(True, True, ES.EgoSpeed(None, "lua", "weird")) == (False, ES.REASON_EGO_UNKNOWN)
    assert ES.engage_gate(True, True, ok) == (True, "ok")
    assert ES.engage_gate(True, True, object()) == (False, ES.REASON_EGO_UNKNOWN)


# ---------------------------------------------------------------- launch_guard

def _lg_tick(g, throttle=0.5, **kw):
    c = A.DriveCommand(steer=0.1, throttle=throttle, brake=0.0)
    args = dict(engaged=True, dt_s=0.1, heading_rad=0.0, speed_mps=2.0, damage=0.0, pos_xy=(0.0, 0.0))
    args.update(kw)
    r = g.update(c, **args)
    return c, r


def test_launch_window_caps():
    g = LG.LaunchGuard()
    c, r = _lg_tick(g)
    assert r is None and c.throttle == LG.LAUNCH_THROTTLE
    c, r = _lg_tick(g, speed_mps=LG.LAUNCH_SPEED_MPS + 0.1)
    assert c.throttle == 0.0 and c.brake == 0.2
    c, r = _lg_tick(g, speed_mps=None)
    assert c.throttle == 0.0
    c, r = _lg_tick(g, heading_rad=LG.LAUNCH_YAW_RAD + 0.05)
    assert c.throttle == 0.0
    c, r = _lg_tick(g, engaged=False)
    assert r is None and not g.active


def test_launch_nan_speed_is_unknown():
    for bad in (NAN, "nan"):
        g = LG.LaunchGuard()
        c, _ = _lg_tick(g, speed_mps=bad)
        assert c.throttle == 0.0, (bad, c)
    g = LG.LaunchGuard()
    c, _ = _lg_tick(g, speed_mps=INF)
    assert c.throttle == 0.0 and c.brake == 0.2


def test_launch_nonfinite_dt_keeps_window():
    for bad in (NAN, INF, HUGE):
        g = LG.LaunchGuard()
        _lg_tick(g)
        c, _ = _lg_tick(g, dt_s=bad)
        assert math.isfinite(g.age_s) and g.age_s < LG.LAUNCH_S
        assert c.throttle <= LG.LAUNCH_THROTTLE, (bad, c, g.age_s)
        # later normal ticks still age inside the window
        c, _ = _lg_tick(g)
        assert c.throttle <= LG.LAUNCH_THROTTLE


def test_launch_repeated_nonfinite_dt_never_ages_window():
    # G17: sustained bad dt must not age the launch window (a 1.0 fallback would lift the cap after 6 ticks)
    for bad in (NAN, INF, NINF, HUGE, -HUGE):
        g = LG.LaunchGuard()
        for i in range(10):
            c, _ = _lg_tick(g, dt_s=bad)
            assert g.age_s == 0.0, (bad, i, g.age_s)
            assert c.throttle <= LG.LAUNCH_THROTTLE, (bad, i, c)
        # real time still ages the window normally afterwards
        for _ in range(70):
            c, _ = _lg_tick(g, dt_s=0.1)
        assert g.age_s > LG.LAUNCH_S


def test_launch_negative_or_zero_dt_does_not_advance_age():
    g = LG.LaunchGuard()
    for dt in (0.1, 0.0, -0.5, -0.0, None):
        _lg_tick(g, dt_s=dt)
    assert abs(g.age_s - 0.1) < 1e-12, g.age_s


def test_launch_crash_and_stuck():
    g = LG.LaunchGuard()
    _lg_tick(g)
    _, r = _lg_tick(g, damage=LG.CRASH_DELTA)
    assert r == "crash"
    g = LG.LaunchGuard()
    _lg_tick(g)
    _, r = _lg_tick(g, damage=LG.CRASH_TOTAL)
    assert r == "crash"
    g = LG.LaunchGuard()
    res = []
    for i in range(20):
        _, r = _lg_tick(g, damage=LG.STUCK_DAMAGE, pos_xy=(0.0, 0.0))
        res.append(r)
    assert "stuck" in res
    g = LG.LaunchGuard()
    res = [_lg_tick(g, damage=0.0)[1] for _ in range(20)]
    assert "stuck" not in res  # not moving but no damage: not stuck


def test_stale_speed_cap():
    c = A.DriveCommand(throttle=0.5)
    assert LG.apply_stale_speed_cap(c, speed_mps=1.0, lane_age_s=0.1, lane_src="take") is False
    assert c.throttle == 0.5
    c = A.DriveCommand(throttle=0.5)
    assert LG.apply_stale_speed_cap(c, speed_mps=1.0, lane_age_s=LG.STALE_LANE_S, lane_src="take") is False
    c = A.DriveCommand(throttle=0.5)
    assert LG.apply_stale_speed_cap(c, speed_mps=1.0, lane_age_s=LG.STALE_LANE_S + 0.01, lane_src="take") is True
    assert c.throttle == 0.25
    c = A.DriveCommand(throttle=0.5)
    LG.apply_stale_speed_cap(c, speed_mps=None, lane_age_s=None, lane_src="lane_hold")
    assert c.throttle == 0.0
    c = A.DriveCommand(throttle=0.5)
    LG.apply_stale_speed_cap(c, speed_mps=LG.STALE_SPEED_MPS, lane_age_s=None, lane_src="hold")
    assert c.throttle == 0.25 and c.brake == 0.0  # exactly 6 m/s is not "over 6"
    c = A.DriveCommand(throttle=0.5)
    LG.apply_stale_speed_cap(c, speed_mps=LG.STALE_SPEED_MPS + 0.1, lane_age_s=None, lane_src="hold")
    assert c.throttle == 0.0 and c.brake == 0.3
    for bad in (NAN, "nan"):
        c = A.DriveCommand(throttle=0.5)
        LG.apply_stale_speed_cap(c, speed_mps=bad, lane_age_s=None, lane_src="hold")
        assert c.throttle == 0.0, bad
    for fast in (INF, HUGE, -HUGE and 0 or 7.0):
        c = A.DriveCommand(throttle=0.5)
        LG.apply_stale_speed_cap(c, speed_mps=fast, lane_age_s=None, lane_src="hold")
        assert c.throttle == 0.0 and c.brake >= 0.3, fast


def test_lane_exit_reverse_longitudinal():
    c = A.DriveCommand(throttle=0.5)
    assert LG.apply_lane_exit_brake(c, lane_x=LG.EXIT_LANE_X_M, heading_err_rad=None) is False
    assert LG.apply_lane_exit_brake(c, lane_x=None, heading_err_rad=None) is False
    for x in (NAN, "bad", INF * 0):
        assert LG.apply_lane_exit_brake(c, lane_x=x, heading_err_rad=None) is False
    assert LG.apply_lane_exit_brake(c, lane_x=-(LG.EXIT_LANE_X_M + 0.01), heading_err_rad=None) is True
    assert c.throttle == 0.0 and c.brake == LG.EXIT_BRAKE
    assert LG.longitudinal_mps(None, (1, 0)) is None
    assert LG.longitudinal_mps((1,), (1, 0)) is None
    assert LG.longitudinal_mps(("a", 0), (1, 0)) is None
    assert LG.longitudinal_mps((NAN, 0), (1, 0)) is None
    assert LG.longitudinal_mps((1, 0), (0, 0)) is None
    assert LG.longitudinal_mps((-2, 0), (1, 0)) == -2.0
    assert LG.moving_backward(-0.31) is True
    assert LG.moving_backward(-0.3) is False
    assert LG.moving_backward(None) is False and LG.moving_backward(NAN) is False and LG.moving_backward("x") is False


# ---------------------------------------------------------------- override

def _armed_detector(**kw):
    d = OV.OverrideDetector(OV.OverrideConfig(**kw) if kw else None)
    d.note_command(seq=1, steer=0.0, throttle=0.0, brake=0.0, now=0.0)
    return d


def test_override_pedals_win_immediately():
    d = _armed_detector()
    v = d.update(engaged=True, brake_input=0.5, now=0.3)
    assert v.active and v.channel == "brake" and v.reason == "player_brake"
    d = _armed_detector()
    v = d.update(engaged=True, throttle_input=0.5, now=0.3)
    assert v.active and v.channel == "throttle"
    d = _armed_detector()
    v = d.update(engaged=True, brake_input=0.5, throttle_input=0.5, now=0.3)
    assert v.channel == "brake"  # brake wins a tie
    d = _armed_detector()
    v = d.update(engaged=True, brake_input=0.5, now=0.1)  # warm-up: not armed
    assert not v.active and not v.armed


def test_override_steer_needs_dwell_and_repeats_do_nothing():
    d = _armed_detector()
    fired = None
    t = 0.3
    for i in range(12):
        v = d.update(engaged=True, steering_input=0.5, now=t)
        if v.active and fired is None:
            fired = t
        t += 0.1
    assert fired is not None and v.channel == "steer" and v.reason == "player_steer"
    before = d.verdict
    v = d.update(engaged=True, steering_input=-0.9, now=t, fresh=False)
    assert v.fresh is False and v.active == before.active
    v = d.update(engaged=False, now=t)
    assert not v.active


def test_override_nonfinite_inputs_never_crash():
    for bad in (NAN, INF, NINF, "x", HUGE, [], None):
        d = _armed_detector()
        try:
            for t in (0.3, 0.4, 0.5, 0.6):
                v = d.update(engaged=True, steering_input=bad, brake_input=bad, throttle_input=bad, now=t)
            assert isinstance(v.active, bool)
            if isinstance(bad, float) and math.isnan(bad) or bad is None or bad == "x" or bad == []:
                assert not v.active, (bad, v)
        except (TypeError, ValueError, OverflowError):
            assert bad in ("x", [], HUGE), bad  # documented: non-numeric types are rejected
    cfg = OV.load_override_config({"override": {"steer_enter": NAN, "brake_enter": INF, "steer_hold_ms": NINF}})
    assert cfg.steer_enter == OV.STEER_ENTER and cfg.brake_enter == 1.0 and cfg.steer_hold_ms == 0.0
    assert OV.load_override_config({"override": "x"}) == OV.OverrideConfig()
    assert OV.load_override_config(None) == OV.OverrideConfig()
    m = OV.config_mirror(OV.OverrideConfig())
    assert set(m) >= {"steer_enter", "steer_exit", "brake_enter"}
    assert OV.ema_alpha(0.0, 0.1) == 1.0 and 0.0 < OV.ema_alpha(0.1, 0.1) < 1.0
    assert OV.opposition(0.5, -0.5) > 0.0 and OV.opposition(0.5, 0.5) == 0.0
    assert OV.own_steer_residual(0.0, 0.0, 0.0, 0.0) == 0.0
    assert OV.own_steer_residual(0.5, 0.0, 0.0, 0.0) == 0.5


def test_override_reference_alignment():
    d = OV.OverrideDetector()
    assert d.reference(3).seq == -1
    d.note_command(seq=1, steer=0.1, throttle=0, brake=0, now=0.0)
    d.note_command(seq=2, steer=0.2, throttle=0, brake=0, now=0.1)
    assert d.reference(1).steer == 0.1
    assert d.reference(99).seq == 2
    assert d.reference(None).seq == 2
    d.note_command(seq=3, steer=NAN, throttle=5.0, brake=-1.0, now=0.2)
    c = d.reference(3)
    assert c.steer == 0.0 and c.throttle == 1.0 and c.brake == 0.0


# ---------------------------------------------------------------- e2e

def _policy():
    return E2.make_e2e(model_path=Path("/nonexistent/csf_none.onnx"))


def test_e2e_normal_outputs_bounded():
    p = _policy()
    img = np.random.default_rng(1).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    for spd in (0.0, 5.0, 30.0, INF, -INF):
        it = p.forward(img, None, speed_mps=spd)
        assert it.ok
        assert _finite_in(it.steer, -1, 1) and _finite_in(it.throttle, 0, 1) and _finite_in(it.brake, 0, 1)
        assert not (it.throttle > 0 and it.brake > 0)
    it = p.forward(img, img, stitch_bgr=img, speed_mps=3.0)
    assert it.ok and p.last_source == "stitch"
    it = p.forward(None, None, speed_mps=None)
    assert not it.ok and it.reason == "ego_unknown" and (it.throttle, it.brake) == (0.0, 0.0)


def test_e2e_nan_inputs_refuse():
    p = _policy()
    img = np.zeros((90, 160, 3), np.uint8)
    for kw in (dict(speed_mps=NAN), dict(speed_mps="nan"), dict(speed_mps=5.0, steer_deg=NAN),
               dict(speed_mps="abc"), dict(speed_mps=[])):
        it = p.forward(img, img, **kw)
        assert not it.ok and it.reason == "ego_unknown", (kw, it)
        assert (it.steer, it.throttle, it.brake) == (0.0, 0.0, 0.0)
    assert E2._accel_to_pedals(NAN) == (0.0, 0.0)
    assert E2._accel_to_pedals(-0.5) == (0.0, 0.5)
    assert E2._accel_to_pedals(INF) == (1.0, 0.0)


def test_e2e_stub_single_nan_output_refused():
    # one output NaN, the other finite: still refused (stub path)
    for col in (0, 1):
        p2 = _policy()
        p2._w2 = p2._w2.copy()
        p2._w2[:, col] = NAN
        it = p2.forward(np.zeros((90, 160, 3), np.uint8), None, speed_mps=5.0)
        assert not it.ok and it.reason == "nonfinite_output", (col, it)
    # onnx: one NaN output, the other finite
    class Sess:
        def __init__(self, out):
            self.out = out
        def get_inputs(self):
            return []
        def get_outputs(self):
            return []
        def run(self, _n, _f):
            return [np.asarray(self.out)]
    for out in ([NAN, 0.2], [0.1, NAN]):
        p3 = _policy()
        p3._session = Sess(out)
        p3.backend = "onnx"
        it = p3.forward(np.zeros((90, 160, 3), np.uint8), None, speed_mps=5.0)
        assert not it.ok and it.reason == "nonfinite_output", (out, it)


def test_e2e_bigint_inputs_refuse():
    # E03: bigint speed / steer_deg overflow float(); must refuse, not raise
    p = _policy()
    img = np.zeros((90, 160, 3), np.uint8)
    for kw in (dict(speed_mps=HUGE), dict(speed_mps=-HUGE),
               dict(speed_mps=5.0, steer_deg=HUGE), dict(speed_mps=5.0, steer_deg=-HUGE)):
        it = p.forward(img, img, **kw)
        assert not it.ok and it.reason == "ego_unknown", (kw, it)
        assert (it.steer, it.throttle, it.brake) == (0.0, 0.0, 0.0), (kw, it)


def test_e2e_nonfinite_model_output_refused():
    p = _policy()
    img = np.zeros((90, 160, 3), np.uint8)
    p._w2 = np.full_like(p._w2, NAN)
    it = p.forward(img, img, speed_mps=5.0)
    assert not it.ok and it.reason == "nonfinite_output" and (it.throttle, it.brake) == (0.0, 0.0)

    class Sess:
        def __init__(self, out):
            self.out = out

        def get_inputs(self):
            return []

        def get_outputs(self):
            return []

        def run(self, _n, _f):
            return [np.asarray(self.out)]

    for out in ([NAN, 0.2], [0.1, NAN]):
        p2 = _policy()
        p2._session = Sess(out)
        p2.backend = "onnx"
        it = p2.forward(img, img, speed_mps=5.0)
        assert not it.ok and it.reason == "nonfinite_output", (out, it)
    p3 = _policy()
    p3._session = Sess([0.3, -0.4])
    p3.backend = "onnx"
    it = p3.forward(img, img, speed_mps=5.0)
    assert it.ok and it.steer == 0.3 and it.brake > 0.39


def test_e2e_polyline_parsing():
    assert E2._polyline_from_array([[0, 0, 0], [1, 1, 2]]) == [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 1.0, "y": 1.0, "z": 2.0}]
    assert len(E2._polyline_from_array([0, 0, 1, 1])) == 2
    assert E2._polyline_from_array([0, 0]) is None

    class M:
        name = "path"

    assert E2._path_from_onnx([M()], [np.array([[0, 0], [1, 1]])]) is not None
    assert E2._path_from_onnx(None, None) is None


# ---------------------------------------------------------------- gt_lane_loop

def test_gt_lane_loop_outputs_bounded_and_deterministic():
    a = GT.run_gt_lane(seconds=3.0)
    b = GT.run_gt_lane(seconds=3.0)
    assert a == b
    for k in ("driven_m", "mean_speed_mps", "in_lane_pct", "max_abs_offset_m"):
        assert math.isfinite(a[k])
    assert 0.0 <= a["saturated_share"] <= 1.0
    legacy = GT.run_gt_lane(seconds=3.0, law="legacy", gap_at_s=1.0, gap_s=0.5)
    curve_gap = GT.run_gt_lane(seconds=3.0, gap_at_s=1.0, gap_s=0.5, skip_launch=True)
    assert math.isfinite(legacy["driven_m"]) and math.isfinite(curve_gap["driven_m"])
    assert _raises(lambda: GT.run_gt_lane(law="nope"), ValueError)
    rows = [{"engaged": True, "t": i * 0.1, "heading_rad": 0.0, "steer": 0.0, "speed_mps": 8.0} for i in range(20)]
    r = GT.replay_steer_heading(rows)
    assert r["n"] > 0 and math.isfinite(r["rms"])
    assert GT.replay_steer_heading([])["n"] == 0.0


# ---------------------------------------------------------------- lane steer helpers (actuate)

def test_follow_lane_steer_bounded_under_fuzz():
    rng = random.Random(11)
    st = A.LaneSteerState()
    vals = [None, NAN, INF, NINF, -3.0, 0.0, 0.4, 2.0]
    for _ in range(300):
        g = rng.choice(vals + [rng.uniform(-2, 2)])
        lat = rng.choice(vals + [rng.uniform(-3, 3)])
        dt = rng.choice([None, 0.0, 0.1, NAN, INF, -1.0])
        out = A.follow_lane_steer(g, lat, st, dt)
        assert math.isfinite(out) and -1.0 <= out <= 1.0, (g, lat, dt, out)
    assert A.steer_lookahead_m(None) is None and A.steer_lookahead_m(NAN) is None
    assert A.steer_lookahead_m(INF) == 14.0
    assert A.curve_steer(0.1, 0.0, 0.0, None) is None
    assert A.curve_steer(NAN, 0.0, 0.0, 5.0) == 0.0
    assert A.steer_for_heading_error(NAN) == 0.0
    assert A.lane_sample_hold_reason(NAN, 8.0) == "lane_hold"
    assert A.path_steer_from_ego(None) == 0.0
