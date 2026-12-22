"""Adversarial / property / fuzz safety tests for python/runtime/.

Covers conf_gate, frame_gate, shadow, state_io, paths, debug_opts.
Pins the fail-closed fixes found by runtime probing on origin/main:
- shadow: NaN / +-inf lane_conf, path_conf or their floors skipped the confidence veto
  (NaN < floor is False); None / str / bigint conf crashed the tick.
- shadow: NaN e2e steer or NaN steer_disagree_max skipped the disagreement veto, and the
  e2e policy applied a NaN steer (the actuator clip turns NaN into full lock 1.0).
- debug_opts.apply_to_perception: NaN ttc_lead or NaN aeb_ttc downgraded AEB to "off".
- debug_opts.apply_to_command: NaN/inf channels or knobs leaked (NaN throttle -> wire 1.0).
- frame_gate: bigint age raised OverflowError instead of stale; NaN/inf cmd.seq crashed
  the stale-frame stop.
- state_io.load_paint_state / paths handshake: deeply nested JSON raised RecursionError.
- paths.read_live_lua_bus: NaN / -inf clock made any handshake look fresh (bus matched).

Runs under pytest, or via scripts/test_runtime_safety_fuzz.py without pytest.
All bus files go to private temp dirs; nothing touches a live BeamNG bus.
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
_DOCS = tempfile.mkdtemp(prefix="rsf_docs_")
os.environ["GVD_DOCS_DIR"] = _DOCS

from python.control.actuate import DriveCommand  # noqa: E402
from python.control.e2e import E2EIntent, E2EPolicy  # noqa: E402
from python.runtime import conf_gate, debug_opts, frame_gate, paths, shadow, state_io  # noqa: E402

NAN, INF, NINF = float("nan"), float("inf"), float("-inf")
HUGE = 10 ** 400
BAD_NUMS = (NAN, INF, NINF)
PATH = [{"x": 0.0, "y": float(i), "z": 0.0} for i in range(16)]


class _OnnxE2E:
    """Trained-backend stand-in (stub backend is exempt from the disagreement veto)."""

    backend = "onnx"

    def __init__(self, steer=0.0, throttle=0.3, brake=0.0, ok=True):
        self.steer, self.throttle, self.brake, self.ok = steer, throttle, brake, ok

    def forward(self, *a, **k):
        return E2EIntent(steer=self.steer, throttle=self.throttle, brake=self.brake, accel=0.0,
                         ok=self.ok, backend="onnx")


def _tick(**kw):
    base = dict(policy="modular", engaged=True, heartbeat_ok=True, path_debug_preview=False,
                allow_preview_drive=False, path_ego=PATH, planner={"aeb": "off"}, ego_speed_mps=8.0,
                lane_conf=0.9, path_conf=0.9, seq=1, e2e_policy=_OnnxE2E())
    base.update(kw)
    return shadow.shadow_tick(**base)


def _stopped(t) -> bool:
    a = t.applied
    return a.reason != "ok" and float(a.throttle) == 0.0 and float(a.brake) >= 1.0


class _Pout:
    def __init__(self, planner):
        self.planner = planner
        self.tracks, self.tracks_n, self.objects_n, self.signs = [], 0, 0, []
        self.path_debug_preview = False
        self.lane_conf = 0.9
        self.path_conf = 0.9
        self.path_width = 2.0


# ---------------------------------------------------------------- conf_gate
def test_conf_gate_truth_table_and_hud():
    for trig in (True, False, 1, 0, NAN, None, "x"):
        assert conf_gate.conf_veto_blocks(no_conf_gate=True, triggered=trig) is False
        assert conf_gate.conf_veto_blocks(no_conf_gate=False, triggered=trig) is bool(trig)
    assert conf_gate.hud_tag(True) == conf_gate.HUD_TAG
    assert conf_gate.hud_tag(False) == ""
    assert "AEB" in conf_gate.STARTUP_WARNING and "heartbeat" in conf_gate.STARTUP_WARNING


# ---------------------------------------------------------------- frame_gate
def test_frame_is_stale_fail_closed_inputs():
    for bad in (NAN, INF, NINF, -0.001, -5.0, None, "x", [], {}, HUGE, -HUGE):
        assert frame_gate.frame_is_stale(bad, 300.0) is True, bad
    for bad_cap in (NAN, INF, NINF, 0.0, -1.0, -0.0, None, "x", HUGE, -HUGE):
        assert frame_gate.frame_is_stale(0.0, bad_cap) is True, bad_cap
    assert frame_gate.frame_is_stale(0.0, 300.0) is False
    assert frame_gate.frame_is_stale(-0.0, 300.0) is False
    assert frame_gate.frame_is_stale(0.3, 300.0) is False  # exactly at the cap is fresh
    assert frame_gate.frame_is_stale(0.3000001, 300.0) is True
    assert frame_gate.frame_is_stale("0.1", 300.0) is False


def test_require_max_frame_age_rejects_bad_caps():
    for bad in (NAN, INF, NINF, 0.0, -0.0, -1, None, "x", [], HUGE, -HUGE):
        try:
            frame_gate.require_max_frame_age_ms(bad)
        except SystemExit as e:
            assert e.code == 2
        else:
            raise AssertionError(f"accepted {bad!r}")
    assert frame_gate.require_max_frame_age_ms(300) == 300.0
    assert frame_gate.require_max_frame_age_ms("250.5") == 250.5


def test_gate_drive_command_contract():
    ok = DriveCommand(steer=0.2, throttle=0.3, brake=0.0, seq=7, reason="ok")
    out, rep = frame_gate.gate_drive_command(ok, engaged=True, stale=True)
    assert rep is True and out.reason == "frame_stale" and out.brake == 1.0 and out.throttle == 0.0
    assert out.seq == 7
    for seq in (NAN, INF, NINF, "abc", [1]):
        c = DriveCommand(steer=0.2, throttle=0.3, brake=0.0, seq=seq, reason="ok")
        out, rep = frame_gate.gate_drive_command(c, engaged=True, stale=True)
        assert rep is True and out.reason == "frame_stale" and out.brake == 1.0, seq
        assert out.seq == 0
    # existing safety stops keep their reason
    for reason in ("aeb", "heartbeat_stale", "veto:low_lane_conf", "preview_blocked"):
        c = DriveCommand(steer=0.0, throttle=0.0, brake=1.0, seq=3, reason=reason)
        out, rep = frame_gate.gate_drive_command(c, engaged=True, stale=True)
        assert rep is False and out is c, reason
    hold = DriveCommand(steer=0.2, throttle=0.0, brake=1.0, seq=3, reason="preview_blocked")
    out, rep = frame_gate.gate_drive_command(hold, engaged=True, stale=True, holding=True)
    assert rep is True and out.reason == "frame_stale"
    # disengaged or fresh: unchanged
    assert frame_gate.gate_drive_command(ok, engaged=False, stale=True) == (ok, False)
    assert frame_gate.gate_drive_command(ok, engaged=True, stale=False) == (ok, False)
    assert frame_gate.gate_drive_command(None, engaged=True, stale=True) == (None, False)


def test_frame_gate_fuzz_monotone_in_age():
    rng = random.Random(1234)
    for _ in range(400):
        cap = rng.uniform(1.0, 1000.0)
        a = rng.uniform(0.0, 2.0)
        b = a + rng.uniform(0.0, 2.0)
        sa = frame_gate.frame_is_stale(a, cap)
        sb = frame_gate.frame_is_stale(b, cap)
        assert not (sa and not sb), (a, b, cap)
        assert sa == (a * 1000.0 > cap)


# ---------------------------------------------------------------- shadow
def test_shadow_baseline_drives_when_confident():
    for p in ("modular", "shadow", "e2e"):
        t = _tick(policy=p)
        assert t.applied.reason == "ok", (p, t.applied)
        assert t.veto_reason == "none"


def test_shadow_nonfinite_confidence_vetoes():
    for p in ("modular", "shadow", "e2e"):
        for bad in (NAN, INF, NINF, None, "x", HUGE, -HUGE, [0.9]):
            t = _tick(policy=p, lane_conf=bad)
            assert t.veto_reason == "low_lane_conf", (p, bad, t.veto_reason)
            assert _stopped(t), (p, bad, t.applied)
            t = _tick(policy=p, path_conf=bad)
            assert t.veto_reason == "low_path_conf", (p, bad, t.veto_reason)
            assert _stopped(t), (p, bad, t.applied)


def test_shadow_nonfinite_floor_vetoes():
    for p in ("modular", "shadow", "e2e"):
        for bad in (NAN, NINF, None, "x"):
            t = _tick(policy=p, lane_conf=0.0, cfg=shadow.ShadowConfig(lane_conf_min=bad))
            assert t.veto_reason == "low_lane_conf" and _stopped(t), (p, bad, t.veto_reason)
            t = _tick(policy=p, path_conf=0.0, cfg=shadow.ShadowConfig(path_conf_min=bad))
            assert t.veto_reason == "low_path_conf" and _stopped(t), (p, bad, t.veto_reason)
    # +inf floor already vetoed every finite confidence
    assert _tick(lane_conf=0.99, cfg=shadow.ShadowConfig(lane_conf_min=INF)).veto_reason == "low_lane_conf"


def test_shadow_no_conf_gate_opt_in_still_bypasses_confidence_only():
    cfg = shadow.ShadowConfig(no_conf_gate=True)
    for p in ("modular", "shadow"):
        t = _tick(policy=p, lane_conf=NAN, cfg=cfg)
        assert t.applied.reason == "ok", (p, t.applied)
    # heartbeat still wins with --no-conf-gate
    t = _tick(policy="modular", lane_conf=NAN, cfg=cfg, heartbeat_ok=False)
    assert t.applied.reason == "heartbeat_stale" and t.should_disengage is True


def test_shadow_confidence_boundaries_unchanged():
    assert _tick(lane_conf=0.25).applied.reason == "ok"
    assert _tick(lane_conf=0.2499).veto_reason == "low_lane_conf"
    assert _tick(path_conf=0.15).applied.reason == "ok"
    assert _tick(path_conf=0.1499).veto_reason == "low_path_conf"
    assert _tick(lane_conf=-1.0).veto_reason == "low_lane_conf"


def test_shadow_disagreement_nonfinite_vetoes():
    for p in ("shadow", "e2e"):
        for bad in (NAN, INF, NINF):
            t = _tick(policy=p, e2e_policy=_OnnxE2E(steer=bad))
            assert t.veto_reason == "disagreement" and _stopped(t), (p, bad, t.applied)
            t = _tick(policy=p, e2e_policy=_OnnxE2E(steer=0.9), cfg=shadow.ShadowConfig(steer_disagree_max=bad))
            assert t.veto_reason == "disagreement" and _stopped(t), (p, bad, t.applied)
    assert _tick(policy="e2e", e2e_policy=_OnnxE2E(steer=0.9)).veto_reason == "disagreement"
    t = _tick(policy="e2e", e2e_policy=_OnnxE2E(steer=0.3))
    assert t.applied.reason == "ok" and abs(t.applied.steer - 0.3) < 1e-9


def test_shadow_disengaged_never_actuates_fuzz():
    rng = random.Random(7)
    pool = [NAN, INF, NINF, None, 0.0, 0.5, 1.0, -1.0, "x"]
    for _ in range(300):
        p = rng.choice(("modular", "shadow", "e2e"))
        kw = dict(policy=p, engaged=rng.choice((False, None, 0)), heartbeat_ok=rng.choice((True, False)),
                  lane_conf=rng.choice(pool), path_conf=rng.choice(pool),
                  e2e_policy=_OnnxE2E(steer=rng.choice((0.0, 0.9, NAN))))
        try:
            t = _tick(**kw)
        except (TypeError, ValueError):
            continue
        a = t.applied
        assert a.reason == "not_engaged" and a.throttle == 0.0 and a.brake == 1.0, (kw, a)
        assert t.should_disengage is False


def test_shadow_heartbeat_and_unknown_ego_precede_confidence():
    for p in ("modular", "shadow", "e2e"):
        t = _tick(policy=p, heartbeat_ok=False, lane_conf=NAN)
        assert t.applied.reason == "heartbeat_stale" and t.should_disengage is True
        assert t.applied.throttle == 0.0 and t.applied.brake == 0.0
        t = _tick(policy=p, ego_speed_mps=None, lane_conf=NAN)
        assert t.applied.reason == "ego_unknown" and t.should_disengage is True


def test_shadow_aeb_brake_vetoes_e2e_and_shadow():
    for p in ("shadow", "e2e"):
        t = _tick(policy=p, planner={"aeb": "brake"})
        assert t.veto_reason == "aeb_brake" and _stopped(t) and t.should_disengage is True
        t = _tick(policy=p, planner={"aeb": "BRAKE"})
        assert t.veto_reason == "aeb_brake"


def test_shadow_fuzz_finite_matches_plain_compare():
    rng = random.Random(99)
    for _ in range(500):
        lc, pc = rng.uniform(-0.2, 1.2), rng.uniform(-0.2, 1.2)
        fl, fp = rng.uniform(0.0, 0.95), rng.uniform(0.0, 0.5)
        p = rng.choice(("modular", "shadow", "e2e"))
        t = _tick(policy=p, lane_conf=lc, path_conf=pc, cfg=shadow.ShadowConfig(lane_conf_min=fl, path_conf_min=fp))
        if lc < fl:
            assert t.veto_reason == "low_lane_conf"
        elif pc < fp:
            assert t.veto_reason == "low_path_conf"
        elif p == "modular" or p == "shadow":
            assert t.applied.reason == "ok", (p, lc, pc, t.veto_reason)


def test_load_shadow_config_defaults_and_strings():
    c = shadow.load_shadow_config(None)
    assert (c.lane_conf_min, c.path_conf_min, c.steer_disagree_max) == (0.25, 0.15, 0.55)
    c = shadow.load_shadow_config({"veto": {"lane_conf_min": "nan"}})
    assert math.isnan(c.lane_conf_min)
    assert _tick(cfg=c).veto_reason == "low_lane_conf"


# ---------------------------------------------------------------- state_io
def _bus_dir():
    d = Path(tempfile.mkdtemp(prefix="rsf_bus_"))
    os.environ["GVD_DOCS_DIR"] = str(d)
    return d


def test_default_state_is_disengaged():
    st = state_io.default_state()
    assert st["engaged"] is False and st["planner"]["aeb"] == "off"


def test_load_paint_state_corrupt_files_mismatch_disengaged():
    d = _bus_dir()
    p = d / "gvd_state.json"
    bad = [b"", b"{", b'{"engaged": true', bytes([255, 254]), b"[1]", b"null", b'"x"', bytes([239, 187, 191]) + b"{}",
           b"[" * 20000 + b"]" * 20000]
    for content in bad:
        p.write_bytes(content)
        st = state_io.load_paint_state(p)
        assert st["engaged"] is False and st["bus_link"] == "MISMATCH", content[:20]
    assert state_io.load_paint_state(d / "missing.json")["engaged"] is False
    p.unlink()
    p.mkdir()
    assert state_io.load_paint_state(p)["bus_link"] == "MISMATCH"
    p.rmdir()


def test_load_paint_state_without_live_handshake_is_mismatch():
    d = _bus_dir()
    p = d / "gvd_state.json"
    p.write_text(json.dumps({"engaged": True}))
    st = state_io.load_paint_state(p)
    assert st["bus_link"] == "MISMATCH" and st["engaged"] is False


def test_read_state_roundtrip_and_missing():
    d = _bus_dir()
    p = d / "gvd_state.json"
    assert state_io.read_state(p) is None
    st = state_io.default_state()
    state_io.write_state(st, p)
    back = state_io.read_state(p)
    assert back["engaged"] is False and "heartbeat_mtime" in back and back["python_bus"] == str(d)
    assert not list(d.glob("*.tmp"))


def test_atomic_write_json_missing_parent_and_failure_cleans_tmp():
    d = _bus_dir()
    p = d / "sub" / "deep" / "x.json"
    assert state_io.atomic_write_json(p, {"a": 1}) is True
    assert json.loads(p.read_text()) == {"a": 1}
    target = d / "isdir.json"
    target.mkdir()
    assert state_io.atomic_write_json(target, {"a": 1}, budget_s=0.0) is False
    assert not list(d.glob("isdir.json.*.tmp"))


def test_failed_disengage_write_stays_pending_until_landed():
    d = _bus_dir()
    state_io.reset_pending_disengage()
    ep = d / "gvd_engage.json"
    ep.mkdir()
    assert state_io.atomic_write_json(ep, {"engaged": False}, budget_s=0.0) is False
    assert state_io.disengage_pending("gvd_engage.json") is True
    assert state_io.flush_pending_disengage("gvd_engage.json") is True
    ep.rmdir()
    assert state_io.flush_pending_disengage("gvd_engage.json") is False
    assert state_io.disengage_pending("gvd_engage.json") is False
    assert json.loads(ep.read_text())["engaged"] is False
    # a failed engage (on) write is not queued as a disengage
    state_io.reset_pending_disengage()
    ep.unlink()
    ep.mkdir()
    assert state_io.atomic_write_json(ep, {"engaged": True}, budget_s=0.0) is False
    assert state_io.disengage_pending("gvd_engage.json") is False
    ep.rmdir()
    state_io.reset_pending_disengage()


def test_mismatch_paint_state_has_no_path():
    st = state_io.mismatch_paint_state("x")
    assert st["engaged"] is False and st["path_ego"] == [] and st["bus_link"] == "MISMATCH"


# ---------------------------------------------------------------- paths
def _paths_env():
    home = Path(tempfile.mkdtemp(prefix="rsf_home_"))
    bus = home / "uf" / "Documents" / "GVD"
    bus.mkdir(parents=True)
    for k in ("GVD_PRODUCT", "GVD_BEAMNG", "GVD_BACKEND", "USERPROFILE"):
        os.environ.pop(k, None)
    os.environ["HOME"] = str(home)
    os.environ["LOCALAPPDATA"] = str(home / "la")
    os.environ["GVD_DOCS_DIR"] = str(bus)
    return home, bus


def _put(bus, name, content, age, now):
    p = bus / name
    p.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    os.utime(p, (now - age, now - age))


def test_paths_live_handshake_fresh_stale_future():
    home, bus = _paths_env()
    now = time.time()
    ok = {"lua_bus": str(bus)}
    _put(bus, "gvd_link.json", ok, 0.0, now)
    live, note = paths.read_live_lua_bus(now=now)
    assert live == bus and note == "ok"
    assert paths.bus_identity(now=now).matched is True
    _put(bus, "gvd_link.json", ok, 5.0, now)
    assert paths.read_live_lua_bus(now=now)[0] is None
    assert paths.bus_identity(now=now).matched is False
    _put(bus, "gvd_link.json", ok, paths.LUA_BUS_FRESH_S, now)
    assert paths.read_live_lua_bus(now=now)[0] is None  # exactly 1 s is stale
    _put(bus, "gvd_link.json", ok, -50.0, now)  # mtime ahead of the clock: documented fresh
    assert paths.read_live_lua_bus(now=now)[0] == bus


def test_paths_nonfinite_clock_is_not_fresh():
    home, bus = _paths_env()
    now = time.time()
    _put(bus, "gvd_link.json", {"lua_bus": str(bus)}, 0.0, now)
    for bad in (NAN, NINF, INF):
        assert paths.read_live_lua_bus(now=bad) == (None, "lua_bus missing or stale"), bad
        assert paths.bus_identity(now=bad).matched is False, bad
    try:
        r = paths.read_live_lua_bus(now="x")
        assert r[0] is None
    except (TypeError, ValueError):
        pass


def test_paths_corrupt_handshake_files_rejected():
    home, bus = _paths_env()
    now = time.time()
    for content in (b"", b"{", b'{"lua_bus": "', bytes([255, 254]), b"[]", b"null", b'{"lua_bus": null}',
                    b'{"lua_bus": 5}', b"[" * 20000 + b"]" * 20000,
                    json.dumps({"lua_bus": "Documents/GVD"}).encode(),
                    json.dumps({"lua_bus": str(home / "OneDrive" / "Documents" / "GVD")}).encode(),
                    json.dumps({"lua_bus": str(home / "missing" / "Documents" / "GVD")}).encode(),
                    json.dumps({"lua_bus": str(home / "Documents" / "GVD")}).encode()):
        for n in ("gvd_link.json", "gvd_ego.json"):
            if (bus / n).exists():
                (bus / n).unlink()
        _put(bus, "gvd_link.json", content, 0.0, now)
        live, _ = paths.read_live_lua_bus(now=now)
        assert live is None, content[:30]
        assert paths.bus_identity(now=now).matched is False


def test_paths_folder_identity_helpers():
    bs = chr(92)
    assert paths.buses_same_folder("C:" + bs + "A" + bs + "Documents" + bs + "GVD" + bs, "c:/a//documents/gvd") is True
    assert paths.buses_same_folder("", "c:/a") is False
    assert paths.buses_same_folder(None, None) is False
    assert paths.buses_same_folder("/x/OneDrive/Documents/GVD", "/x/OneDrive/Documents/GVD") is False
    assert paths.is_onedrive_path(None) is False
    assert paths.is_abs_disk_path("Documents/GVD") is False
    assert paths.is_abs_disk_path("/a") is True and paths.is_abs_disk_path("C:/a") is True
    for raw in (None, "", "Documents/GVD", 5, NAN, ["/a"], {}):
        assert paths.accepted_lua_bus_folder(raw) is None
    assert paths.gvd_product() in ("tech", "drive")
    os.environ["GVD_PRODUCT"] = "tech"
    assert paths.gvd_product() == "tech"
    os.environ.pop("GVD_PRODUCT")


def test_paths_fuzz_age_threshold():
    home, bus = _paths_env()
    now = time.time()
    rng = random.Random(5)
    for _ in range(60):
        age = rng.uniform(-2.0, 3.0)
        _put(bus, "gvd_ego.json", {"lua_bus": str(bus)}, age, now)
        live, _ = paths.read_live_lua_bus(now=now)
        assert (live is None) == (age >= paths.LUA_BUS_FRESH_S - 1e-3) or abs(age - 1.0) < 1e-3, age


# ---------------------------------------------------------------- debug_opts
def test_debug_apply_to_command_defaults_passthrough():
    out = debug_opts.apply_to_command(debug_opts.DebugOpts(), DriveCommand(steer=0.5, throttle=0.4, brake=0.0, seq=3))
    assert (out.steer, out.throttle, out.brake, out.seq) == (0.5, 0.4, 0.0, 3)


def test_debug_apply_to_command_nonfinite_holds():
    for s, t, b in ((NAN, 0.5, 0.0), (0.2, NAN, 0.0), (0.2, 0.5, NAN), (INF, 0, 0), (-INF, 0, 0),
                    (0, INF, 0), (0, 0, NINF)):
        out = debug_opts.apply_to_command(debug_opts.DebugOpts(), DriveCommand(steer=s, throttle=t, brake=b, seq=1))
        assert (out.steer, out.throttle, out.brake) == (0.0, 0.0, 1.0), (s, t, b, out)
        assert out.reason == "ok" and out.seq == 1, out
    for attr in ("steer_gain", "max_steer"):
        for bad in (NAN, INF, NINF):
            o = debug_opts.DebugOpts()
            setattr(o, attr, bad)
            out = debug_opts.apply_to_command(o, DriveCommand(steer=0.5, throttle=0.5, brake=0.0, seq=1))
            assert (out.steer, out.throttle, out.brake) == (0.0, 0.0, 1.0), (attr, bad, out)


def test_debug_apply_to_command_nonfinite_with_brake_channel_off_documents_knob():
    # brake_on is an explicit debug knob that owns the brake channel; the hold still zeroes throttle.
    o = debug_opts.DebugOpts(brake_on=False)
    out = debug_opts.apply_to_command(o, DriveCommand(steer=0.5, throttle=NAN, brake=0.0, seq=1))
    assert out.throttle == 0.0 and out.steer == 0.0
    # the hold keeps the incoming reason; downstream gates key on it
    o2 = debug_opts.DebugOpts(brake_on=False)
    out2 = debug_opts.apply_to_command(o2, DriveCommand(steer=0.5, throttle=NAN, brake=0.0, seq=1, reason="frame_stale"))
    assert out2.reason == "frame_stale"
    out3 = debug_opts.apply_to_command(debug_opts.DebugOpts(), DriveCommand(steer=NAN, throttle=0.0, brake=0.0, seq=4, reason="aeb"))
    assert out3.reason == "aeb" and out3.seq == 4 and out3.brake == 1.0


def test_debug_apply_to_perception_aeb_nonfinite_brakes():
    o = debug_opts.DebugOpts()
    pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": NAN, "aeb": "off", "target_v": 8.0})).planner
    assert pl["aeb"] == "brake" and pl["target_v"] == 0.0
    pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": NAN, "aeb": "brake", "target_v": 8.0})).planner
    assert pl["aeb"] == "brake"
    for bad in (NAN, INF, NINF):
        o2 = debug_opts.DebugOpts()
        o2.aeb_ttc = bad
        pl = debug_opts.apply_to_perception(o2, _Pout({"ttc_lead": 0.5, "aeb": "off", "target_v": 8.0})).planner
        assert pl["aeb"] == "brake", bad
    o3 = debug_opts.DebugOpts()
    o3.aeb_ttc = "x"
    pl = debug_opts.apply_to_perception(o3, _Pout({"ttc_lead": 0.5, "aeb": "off", "target_v": 8.0})).planner
    assert pl["aeb"] == "brake"


def test_debug_apply_to_perception_aeb_finite_unchanged():
    o = debug_opts.DebugOpts()
    cases = ((0.5, "brake"), (1.2, "warn"), (2.0, "warn"), (2.5, "off"), (INF, "off"), (NINF, "brake"), (-1, "brake"))
    for ttc, want in cases:
        pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": ttc, "aeb": "off", "target_v": 8.0})).planner
        assert pl["aeb"] == want, (ttc, pl)
    pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": "x", "aeb": "brake", "target_v": 8.0})).planner
    assert pl["aeb"] == "brake"
    pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": None, "aeb": "off", "target_v": 8.0})).planner
    assert pl["aeb"] == "off"
    off = debug_opts.DebugOpts(aeb_on=False)
    pl = debug_opts.apply_to_perception(off, _Pout({"ttc_lead": NAN, "aeb": "brake", "target_v": 8.0})).planner
    assert pl["aeb"] == "off"  # explicit debug AEB-off knob unchanged


def test_debug_apply_to_perception_speed_cap_and_detector_off():
    o = debug_opts.DebugOpts()
    pl = debug_opts.apply_to_perception(o, _Pout({"target_v": INF})).planner
    assert pl["target_v"] == o.speed_cap
    pl = debug_opts.apply_to_perception(o, _Pout({"target_v": "x"})).planner
    assert pl["target_v"] == 0.0
    d = debug_opts.DebugOpts(detector_on=False)
    pl = debug_opts.apply_to_perception(d, _Pout({"ttc_lead": 0.1, "aeb": "brake", "target_v": 8.0})).planner
    assert pl["aeb"] == "off"  # explicit debug knob: detector off disables CIPV/AEB


def test_debug_nudge_clips_and_nan_recovers():
    row = next(r for r in debug_opts.DEBUG_ROWS if r.get("attr") == "aeb_ttc")
    o = debug_opts.DebugOpts()
    for _ in range(50):
        o.nudge(row, +1)
    assert o.aeb_ttc == row["hi"]
    for _ in range(50):
        o.nudge(row, -1)
    assert o.aeb_ttc == row["lo"]
    o.aeb_ttc = NAN
    o.nudge(row, +1)
    assert row["lo"] <= o.aeb_ttc <= row["hi"]
    assert debug_opts.control_index(-1) == len(debug_opts.CONTROL_ROWS) - 1


def test_shadow_disagreement_boundary_and_unreadable_steers():
    # exactly at the limit is agreement (strict >)
    t = _tick(policy="e2e", e2e_policy=_OnnxE2E(steer=0.55))
    assert t.applied.reason == "ok", t.applied
    t = _tick(policy="e2e", e2e_policy=_OnnxE2E(steer=0.5501))
    assert t.veto_reason == "disagreement"
    # modular steer 0.2 vs e2e 0.3: |diff| 0.1 agree, |sum| 0.5 agree; 0.2 vs -0.5: |diff| 0.7 disagree
    t = _tick(policy="shadow", e2e_policy=_OnnxE2E(steer=-0.5), path_ego=[{"x": 3.0, "y": float(i), "z": 0.0} for i in range(16)])
    m = t.modular.steer
    e = -0.5
    want = abs(m - e) > 0.55
    assert (t.veto_reason == "disagreement") == want, (m, t.veto_reason)
    # evaluate_veto is public: unreadable steers / limits disagree (fail-closed)
    mod = DriveCommand(steer=0.0, throttle=0.2, brake=0.0, seq=1, reason="ok")
    for bad in ("x", None, [1], HUGE, -HUGE):
        for kw in (dict(e2e_steer=bad, lim=0.55), dict(e2e_steer=0.0, lim=bad), dict(e2e_steer=0.0, lim=0.55, mod=bad)):
            m = DriveCommand(steer=kw.get("mod", 0.0), throttle=0.2, brake=0.0, seq=1, reason="ok")
            e = E2EIntent(steer=kw["e2e_steer"], throttle=0.3, brake=0.0, accel=0.0, ok=True, backend="onnx")
            v = shadow.evaluate_veto(modular=m, e2e=e, lane_conf=0.9, path_conf=0.9, heartbeat_ok=True,
                                     path_debug_preview=False, allow_preview_drive=False,
                                     cfg=shadow.ShadowConfig(steer_disagree_max=kw["lim"]), policy="shadow")
            assert v == "disagreement", (bad, kw, v)
    v = shadow.evaluate_veto(modular=mod, e2e=E2EIntent(steer=0.55, throttle=0.3, brake=0.0, accel=0.0, ok=True, backend="onnx"),
                             lane_conf=0.9, path_conf=0.9, heartbeat_ok=True, path_debug_preview=False,
                             allow_preview_drive=False, cfg=shadow.ShadowConfig(), policy="shadow")
    assert v == "none"


def test_debug_unreadable_channels_and_thresholds_fail_closed():
    for bad in ("x", None, [1], HUGE, -HUGE):
        out = debug_opts.apply_to_command(debug_opts.DebugOpts(), DriveCommand(steer=bad, throttle=0.5, brake=0.0, seq=1))
        assert (out.steer, out.throttle, out.brake) == (0.0, 0.0, 1.0), (bad, out)
        o = debug_opts.DebugOpts()
        o.steer_gain = bad
        out = debug_opts.apply_to_command(o, DriveCommand(steer=0.5, throttle=0.5, brake=0.0, seq=1))
        assert (out.steer, out.throttle, out.brake) == (0.0, 0.0, 1.0), (bad, out)
    # None / list raise TypeError in float(aeb_ttc) (pins the TypeError arm of the except);
    # HUGE raises OverflowError. All are unusable thresholds -> brake, target_v 0.
    for bad in (HUGE, -HUGE, None, [], {}, "x"):
        o = debug_opts.DebugOpts()
        o.aeb_ttc = bad
        pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": 0.5, "aeb": "off", "target_v": 8.0})).planner
        assert pl["aeb"] == "brake", (bad, pl)
        assert pl["target_v"] == 0.0, (bad, pl)
        pl = debug_opts.apply_to_perception(o, _Pout({"ttc_lead": 5.0, "aeb": "brake", "target_v": 8.0})).planner
        assert pl["aeb"] == "brake", (bad, pl)


def test_paths_unreadable_clock_is_not_fresh():
    home, bus = _paths_env()
    now = time.time()
    _put(bus, "gvd_link.json", {"lua_bus": str(bus)}, 0.0, now)
    for bad in ("x", [1], HUGE, -HUGE, None.__class__):
        assert paths.read_live_lua_bus(now=bad) == (None, "lua_bus missing or stale"), bad
