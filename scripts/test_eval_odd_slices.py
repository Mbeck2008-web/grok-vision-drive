#!/usr/bin/env python3
"""``eval_odd_slices.py``: the shadow 8 m lane score split by ODD slice, with the frame-age gate.

Report-only, offline, CPU. Built on ``shadow_summary`` (load, refusals, masks) and
``lane_targets.score_centers``; the frame-age gate is ``frame_gate.frame_is_stale`` with
``DEFAULT_MAX_FRAME_AGE_MS``. Invariants: /workspace/swarm/swarm-4/odd-slices/INVARIANTS.md
(I1..I13), restated where they are tested below. Hypothesis is a dev-only dep.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import sys
import tempfile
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

import eval_odd_slices as ev  # noqa: E402

ORIGIN = "body_centreline"
SHA = "a" * 40
COUNT_KEYS = ("excluded_age", "masked", "no_pred", "no_gt", "scored")


def _desc(sha):
    return True if sha == SHA else None


def _header(**over):
    h = {
        "header": True, "kind": "gvd_shadow_drive_log", "map": "west_coast_usa", "model_path": "m.onnx",
        "model_sha256": "f" * 64, "model_cams": ["main"],
        "onnx_meta": {"gvd_gt_origin": ORIGIN, "gvd_gt_labeler": "v103", "gvd_cams": "main"},
        "commit": SHA, "gvd_live_tone": None, "no_engage": True, "declared_driver": "beamng_ai",
    }
    h.update(over)
    return h


def _tick(i, **over):
    r = {
        "wall": 100.0 + 0.1 * i, "frame_id": i, "frame_age_s": 0.1, "pos": [1.5 * i, 0.0, 0.0],
        "speed_mps": 15.0, "yaw_rad": 0.0, "model_lane_x": 0.2, "gt_lane_x": 0.2, "gt_origin": ORIGIN,
        "engaged": False, "steer_cmd": 0.0, "throttle": 0.0, "brake": 0.0, "cmd_reason": "not_engaged",
        "cmd_applied": False, "model_conf": 0.9, "scene_state": None, "odd_tunnel_deck": False, "traffic": [],
    }
    r.update(over)
    return r


def _eval(rows, **kw):
    return ev.evaluate(rows, is_descendant=_desc, **kw)


def _fixture():
    """40 ticks with hand-known slices, exclusions and errors (gt 0.2 everywhere)."""
    t = []
    for i in range(40):
        r = _tick(i)
        if 1 <= i <= 9:
            r["model_lane_x"] = 0.3  # straight, err +0.1
        elif 10 <= i <= 19:
            r["yaw_rad"] = 0.01 * (i - 9)  # 0.1 rad/s at 15 m/s: kappa 1/150 -> curve
            r["model_lane_x"] = 0.6  # err +0.4
        elif i >= 20:
            r["yaw_rad"] = 0.1
        if 20 <= i <= 29:
            r["traffic"] = [{"name": "car", "pos": [1.5 * i + 20.0, 0.0, 0.0]}]  # 20 m ahead in lane
            r["dir"] = [1.0, 0.0, 0.0]
            r["model_lane_x"] = 0.0  # err -0.2
        if 30 <= i <= 34:
            r["odd_tunnel_deck"] = True
            r["model_lane_x"] = 1.2  # err +1.0
        if 35 <= i <= 39:
            r["traffic"] = None  # traffic not read -> unknown
        if 20 <= i <= 29 or i >= 30:
            r.setdefault("dir", [1.0, 0.0, 0.0])
        t.append(r)
    for r in t:
        r.setdefault("dir", [1.0, 0.0, 0.0])
    t[2]["frame_age_s"] = 0.5            # stale
    t[3]["frame_age_s"] = float("nan")   # non_finite
    del t[4]["frame_age_s"]              # missing
    t[5]["gt_lane_x"] = None             # no_gt
    t[6]["model_lane_x"] = None          # no_pred
    t[7]["mask"] = "junction"            # masked
    t[11]["frame_age_s"] = 0.3           # exactly the cap: valid
    t[12]["frame_age_s"] = -0.01         # negative: excluded
    return [_header()] + t


EXPECT = {  # slice: (n_frames, excluded_age, masked, no_pred, no_gt, scored, rms, bias)
    "straight": (9, 3, 1, 1, 1, 3, 0.1, 0.1),
    "curve": (10, 1, 0, 0, 0, 9, 0.4, 0.4),
    "traffic_cut_in": (10, 0, 0, 0, 0, 10, 0.2, -0.2),
    "tunnel_deck": (5, 0, 0, 0, 0, 5, 1.0, 1.0),
    "unknown": (6, 0, 0, 0, 0, 6, 0.0, 0.0),
}


def _walk_numbers(obj):
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk_numbers(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk_numbers(v)


def _accounting_ok(rep):
    """I1 + I2."""
    total = rep["ticks"]
    sl = rep["slices"]
    assert set(sl) == set(ev.SLICES), sorted(sl)
    assert sum(s["n_frames"] for s in sl.values()) == total, (total, {k: v["n_frames"] for k, v in sl.items()})
    for name, s in list(sl.items()) + [("overall", rep["overall"])]:
        assert s["n_frames"] == sum(s[k] for k in COUNT_KEYS), (name, s)
        assert s["excluded_age"] == sum(s["excluded_age_by_reason"].values()), (name, s)
    for k in COUNT_KEYS:
        assert rep["overall"][k] == sum(s[k] for s in sl.values()), k
    assert rep["overall"]["n_frames"] == total


def _metrics_null(rep):
    for s in [rep["overall"]] + list(rep["slices"].values()):
        assert s["metrics"] is None, s
        assert s["metrics_reason"], s


# ---------------------------------------------------------------- checks


def check_constants() -> None:
    """I3: the cap is frame_gate's, not a copy."""
    from python.runtime import frame_gate

    assert ev.MAX_FRAME_AGE_MS == frame_gate.DEFAULT_MAX_FRAME_AGE_MS == 300.0
    assert ev.frame_is_stale is frame_gate.frame_is_stale
    assert ev.MIN_N == 30
    # (proposed) thresholds pinned: a change must be deliberate and show up here
    assert ev.CURVE_KAPPA == 1.0 / 250.0 and ev.MIN_SPEED_MPS == 3.0 and ev.MAX_DT_S == 0.5
    assert ev.OVERHEAD_MAX_M == 10.0 and ev.TRAFFIC_AHEAD_M == 40.0 and ev.TRAFFIC_LAT_M == 5.5
    assert ev.SLICES == ("tunnel_deck", "traffic_cut_in", "curve", "straight", "unknown")


def check_fixture() -> None:
    """I11: hand-known counts and errors."""
    rep = _eval(_fixture())
    assert rep["status"] == "scored", rep["reasons"]
    _accounting_ok(rep)
    for name, (n, ex, m, npred, ngt, sc, rms, bias) in EXPECT.items():
        s = rep["slices"][name]
        got = (s["n_frames"], s["excluded_age"], s["masked"], s["no_pred"], s["no_gt"], s["scored"])
        assert got == (n, ex, m, npred, ngt, sc), (name, got)
        assert abs(s["metrics"]["rms"] - rms) < 1e-9, (name, s["metrics"])
        assert abs(s["metrics"]["bias"] - bias) < 1e-9, (name, s["metrics"])
        assert s["too_few"] is True, name
    st_ = rep["slices"]["straight"]["excluded_age_by_reason"]
    assert st_ == {"stale": 1, "non_finite": 1, "missing": 1}, st_
    assert rep["slices"]["curve"]["excluded_age_by_reason"] == {"negative": 1}
    o = rep["overall"]
    assert (o["n_frames"], o["excluded_age"], o["scored"]) == (40, 4, 33), o
    assert o["too_few"] is False
    assert rep["slices"]["unknown"]["metrics"]["abs_err_median"] == 0.0
    assert abs(rep["slices"]["traffic_cut_in"]["metrics"]["abs_err_median"] - 0.2) < 1e-9
    om = o["metrics"]  # sorted |err|: 6x0, 3x0.1, 10x0.2, 9x0.4, 5x1.0 (nearest rank, as shadow_report)
    assert abs(om["abs_err_median"] - 0.2) < 1e-9 and abs(om["abs_err_p90"] - 1.0) < 1e-9, om
    assert abs(om["abs_err_max"] - 1.0) < 1e-9 and om["n"] == 33, om
    cm = rep["slices"]["curve"]["metrics"]
    assert cm["frame_age_s_max"] == 0.3 and cm["frame_age_s_median"] == 0.1, cm
    assert rep["axes"]["curve"]["scored"] == {"yes": 9, "no": 23}, rep["axes"]["curve"]
    assert abs(rep["axes"]["curve"]["metrics"]["yes"]["rms"] - 0.4) < 1e-9
    # the ungated shadow_report number still counts the stale frame (that is the bug this tool removes)
    assert rep["shadow_report_ungated"]["scored"] == 37, rep["shadow_report_ungated"]
    ax = rep["axes"]
    assert ax["tunnel_deck"]["counts"] == {"yes": 5, "no": 35, "unknown": 0}, ax["tunnel_deck"]
    assert ax["traffic_cut_in"]["counts"] == {"yes": 10, "no": 25, "unknown": 5}, ax["traffic_cut_in"]
    assert ax["curve"]["counts"] == {"yes": 10, "no": 29, "unknown": 1}, ax["curve"]


def check_age_boundary() -> None:
    """I3 + I4 on a one-tick log."""
    cases = [(0.3, True), (0.0, True), (math.nextafter(0.3, 1.0), False), (0.30000001, False), (0.5, False),
             (float("nan"), False), (float("inf"), False), (float("-inf"), False), (-1e-9, False),
             (None, False), (True, False), (False, False), ("0.1", False), ([0.1], False)]
    for age, ok in cases:
        rep = _eval([_header(), _tick(1, frame_age_s=age)])
        o = rep["overall"]
        assert (o["excluded_age"] == 0) is ok, (age, o)
        assert o["n_frames"] == 1
        if not ok:
            assert rep["status"] == "no_valid_frames", (age, rep["status"])
            _metrics_null(rep)
    rep = _eval([_header(), {k: v for k, v in _tick(1).items() if k != "frame_age_s"}])
    assert rep["overall"]["excluded_age_by_reason"] == {"missing": 1}, rep["overall"]
    rep = _eval([_header(), _tick(1, frame_age_s=None)])
    assert rep["overall"]["excluded_age_by_reason"] == {"missing": 1} and rep["signal_coverage"]["frame_age_s"] == 0
    # too_few exactly at MIN_N
    for k, want in ((ev.MIN_N - 1, True), (ev.MIN_N, False)):
        rows = [_header()] + [_tick(i) for i in range(k + 1)]
        s = _eval(rows)["slices"]["straight"]
        assert s["scored"] == k and s["too_few"] is want, (k, s["too_few"])


def check_empty_and_no_valid() -> None:
    """I5: never a number for a log nothing can be scored from."""
    for rows in ([], [_header()], [_header()] + [_tick(i, frame_age_s=0.9) for i in range(50)]):
        rep = _eval(rows)
        assert rep["status"] == "no_valid_frames", rep["status"]
        _metrics_null(rep)
        assert any("frame" in r or "tick" in r for r in rep["reasons"]), rep["reasons"]
        text = ev.render_md(rep)
        assert "no_valid_frames" in text and "nan" not in text.lower()
        _accounting_ok(rep)


def check_empty_slice_metrics_none() -> None:
    """On a scored log, an empty slice or empty axis yes/no bucket has metrics None, never a 0.0 rms.

    I5/_metrics_null only cover the whole-log invalid path (ok is False, so _metrics is
    not called). A mutant that fills zeros for an empty bucket on an otherwise scored
    log must not look like a perfect score.
    """
    def assert_none(m, label):
        assert m is None, (label, m)
        if isinstance(m, dict) and m.get("rms") == 0.0:
            raise AssertionError(f"{label}: invented 0.0 rms {m}")

    # scored log, exclusive slice with n_frames == 0 (missing traffic -> all unknown)
    rows = [_header()] + [{k: v for k, v in _tick(i).items() if k not in ("traffic",)} for i in range(40)]
    rep = _eval(rows)
    assert rep["status"] == "scored", rep["reasons"]
    assert rep["overall"]["scored"] > 0 and rep["overall"]["metrics"] is not None
    assert rep["slices"]["straight"]["n_frames"] == 0
    assert_none(rep["slices"]["straight"]["metrics"], "straight n_frames==0")
    assert rep["slices"]["straight"]["metrics_reason"] == "no scored frames in this slice"
    for name, s in rep["slices"].items():
        if s["scored"] == 0:
            assert_none(s["metrics"], name)
            assert s["metrics_reason"] == "no scored frames in this slice", (name, s["metrics_reason"])

    # scored log, slice with ticks but zero scored frames (tunnel ticks all stale)
    rows = [_header()]
    rows += [_tick(i) for i in range(10)]  # straight, scored
    rows += [_tick(i, odd_tunnel_deck=True, frame_age_s=0.9) for i in range(10, 15)]
    rep = _eval(rows)
    assert rep["status"] == "scored", rep["reasons"]
    tun = rep["slices"]["tunnel_deck"]
    assert tun["n_frames"] == 5 and tun["scored"] == 0, tun
    assert_none(tun["metrics"], "tunnel_deck unscored")
    assert tun["metrics_reason"] == "no scored frames in this slice"
    assert rep["slices"]["straight"]["metrics"] is not None

    # scored log, every axis yes-bucket empty (all axes are 'no' -> exclusive straight)
    rows = [_header()] + [
        _tick(i, yaw_rate=0.0, traffic=[], odd_tunnel_deck=False, dir=[1.0, 0.0, 0.0])
        for i in range(10)
    ]
    rep = _eval(rows)
    assert rep["status"] == "scored", rep["reasons"]
    for axis in ev.AXES:
        ax = rep["axes"][axis]
        assert ax["counts"]["yes"] == 0 and ax["scored"]["yes"] == 0, (axis, ax)
        assert_none(ax["metrics"]["yes"], f"{axis}.yes")
        assert ax["metrics"]["no"] is not None, (axis, ax)
    for name in ("tunnel_deck", "traffic_cut_in", "curve"):
        assert rep["slices"][name]["n_frames"] == 0, name
        assert_none(rep["slices"][name]["metrics"], name)


def check_refused() -> None:
    """I9: shadow_summary refusals null every metric, counts stay."""
    rows = _fixture()
    rows[0] = _header(no_engage=False)
    rep = _eval(rows)
    assert rep["status"] == "refused", rep["status"]
    assert any("no_engage" in r for r in rep["reasons"]), rep["reasons"]
    _metrics_null(rep)
    _accounting_ok(rep)
    assert rep["shadow_report_ungated"] is None
    rows = _fixture()
    rep = _eval(rows, bad_lines=[3, 41], last_line=41)  # a torn line mid-file hides a tick
    assert rep["status"] == "refused" and any("unreadable" in r for r in rep["reasons"]), rep["reasons"]
    rep = _eval(rows, bad_lines=[41], last_line=41)  # torn last line (crash tail): still scored
    assert rep["status"] == "scored", rep["reasons"]
    rep = _eval(_fixture()[1:])  # no header
    assert rep["status"] == "refused" and any("header" in r for r in rep["reasons"])


def check_missing_signal_unknown() -> None:
    """I10: a missing signal is unknown, never straight."""
    rows = [_header()] + [{k: v for k, v in _tick(i).items() if k not in ("traffic",)} for i in range(40)]
    rep = _eval(rows)
    assert rep["slices"]["straight"]["n_frames"] == 0
    assert rep["slices"]["unknown"]["n_frames"] == 40
    rows = [_header()] + [{k: v for k, v in _tick(i).items() if k != "odd_tunnel_deck"} for i in range(10)]
    assert _eval(rows)["slices"]["unknown"]["n_frames"] == 10
    # slow: curvature undefined below MIN_SPEED -> unknown, even with tunnel/traffic known no
    rows = [_header()] + [_tick(i, speed_mps=1.0, pos=[0.1 * i, 0.0, 0.0]) for i in range(10)]
    assert _eval(rows)["slices"]["unknown"]["n_frames"] == 10
    # higher-priority axis unknown blocks a lower 'yes'
    rows = [_header()] + [_tick(i, yaw_rad=0.02 * i, odd_tunnel_deck=None) for i in range(10)]
    rep = _eval(rows)
    assert rep["slices"]["curve"]["n_frames"] == 0 and rep["slices"]["unknown"]["n_frames"] == 10
    # traffic car beyond range / beside: no; malformed car: unknown
    far = [{"name": "c", "pos": [1.5 * 5 + 41.0, 0.0, 0.0]}]
    side = [{"name": "c", "pos": [1.5 * 5 + 10.0, 6.0, 0.0]}]
    behind = [{"name": "c", "pos": [1.5 * 5 - 5.0, 0.0, 0.0]}]
    edge = [{"name": "c", "pos": [1.5 * 5 + 40.0, 5.5, 0.0]}]
    for traffic, want in ((far, "no"), (side, "no"), (behind, "no"), (edge, "yes"),
                          ([{"name": "c", "pos": None}], "unknown"), ([], "no")):
        rows = [_header()] + [_tick(i, dir=[1.0, 0.0, 0.0]) for i in range(5)] + [_tick(5, dir=[1.0, 0.0, 0.0], traffic=traffic)]
        lab = ev.axis_labels(rows[1:])[-1]
        assert lab["traffic_cut_in"] == want, (traffic, lab)
    right = [{"name": "c", "pos": [1.5 * 5 + 10.0, -6.0, 0.0]}]
    level = [{"name": "c", "pos": [1.5 * 5, 0.5, 0.0]}]  # ahead exactly 0: beside, not ahead
    for traffic, want in ((right, "no"), (level, "no")):
        rows = [_tick(i, dir=[1.0, 0.0, 0.0]) for i in range(5)] + [_tick(5, dir=[1.0, 0.0, 0.0], traffic=traffic)]
        assert ev.axis_labels(rows)[-1]["traffic_cut_in"] == want, (traffic,)
    # rotated ego: dir +y, car 20 m along +y is ahead
    rows = [_tick(0, pos=[0.0, 0.0, 0.0], dir=[0.0, 2.0, 0.0], traffic=[{"name": "c", "pos": [0.0, 20.0, 0.0]}])]
    assert ev.axis_labels(rows)[0]["traffic_cut_in"] == "yes"
    rows = [_tick(0, pos=[0.0, 0.0, 0.0], dir=[0.0, 2.0, 0.0], traffic=[{"name": "c", "pos": [20.0, 0.0, 0.0]}])]
    assert ev.axis_labels(rows)[0]["traffic_cut_in"] == "no"
    rows = [_tick(i, dir=None) for i in range(3)]
    rows[2]["traffic"] = edge
    assert ev.axis_labels(rows)[-1]["traffic_cut_in"] == "unknown"
    # overhead_m rule
    for oh, want in ((10.0, "yes"), (10.01, "no"), (0.0, "yes"), (-1.0, "unknown"), (float("nan"), "unknown")):
        r = _tick(1, overhead_m=oh)
        del r["odd_tunnel_deck"]
        assert ev.axis_labels([_tick(0), r])[-1]["tunnel_deck"] == want, (oh,)


def check_priority() -> None:
    """Exclusive slice: tunnel_deck > traffic_cut_in > curve > straight."""
    car = [{"name": "c", "pos": [1.5 * 1 + 20.0, 0.0, 0.0]}]
    for tun, traf, yaw, want in ((True, car, 0.05, "tunnel_deck"), (False, car, 0.05, "traffic_cut_in"),
                                 (False, [], 0.05, "curve"), (False, [], 0.0, "straight"),
                                 (None, car, 0.05, "unknown"), (False, None, 0.05, "unknown"),
                                 (True, None, None, "tunnel_deck"), (False, car, None, "traffic_cut_in")):
        r = _tick(1, odd_tunnel_deck=tun, traffic=traf, yaw_rad=yaw, dir=[1.0, 0.0, 0.0])
        lab = ev.axis_labels([_tick(0, yaw_rad=0.0), r])[-1]
        assert ev.slice_of(lab) == want, (tun, traf, yaw, lab, want)
        rep = _eval([_header(), _tick(0, yaw_rad=0.0, odd_tunnel_deck=None), r])
        assert rep["slices"][want]["n_frames"] == 1 + (want == "unknown"), (want, rep["slices"])


def check_curve_rule() -> None:
    """Curvature from yaw_rad deltas (wrapped) or logged yaw_rate; dt and speed gates."""
    k = ev.CURVE_KAPPA
    v = 15.0
    yr = k * v
    for rate, want in ((yr * 1.01, "yes"), (yr * 0.99, "no"), (-yr * 1.01, "yes")):
        rows = [_tick(0, yaw_rad=0.0), _tick(1, yaw_rad=rate * 0.1)]
        assert ev.axis_labels(rows)[-1]["curve"] == want, (rate, want)
        r = _tick(1, yaw_rate=rate)
        assert ev.axis_labels([r])[-1]["curve"] == want, ("logged", rate)
    # exact boundary: kappa == CURVE_KAPPA is a curve (v = 16, a power of two, keeps k*v/v exact)
    assert ev.axis_labels([_tick(0, yaw_rate=k * 16.0, speed_mps=16.0)])[0]["curve"] == "yes"
    assert ev.axis_labels([_tick(0, yaw_rate=math.nextafter(k * 16.0, 0.0), speed_mps=16.0)])[0]["curve"] == "no"
    # wrap across +-pi: a 0.01 rad step is not a 2 pi turn
    rows = [_tick(0, yaw_rad=math.pi - 0.0005), _tick(1, yaw_rad=-math.pi + 0.0005)]
    assert ev.axis_labels(rows)[-1]["curve"] == "no"
    # dt gate
    rows = [_tick(0), _tick(1, wall=100.0 + ev.MAX_DT_S + 0.01, yaw_rad=0.0)]
    assert ev.axis_labels(rows)[-1]["curve"] == "unknown"
    rows = [_tick(0), _tick(1, wall=100.0 + ev.MAX_DT_S, yaw_rad=0.0)]
    assert ev.axis_labels(rows)[-1]["curve"] == "no"
    rows = [_tick(0), _tick(1, wall=100.0)]
    assert ev.axis_labels(rows)[-1]["curve"] == "unknown"
    # speed gate exact
    assert ev.axis_labels([_tick(0, yaw_rate=0.0, speed_mps=ev.MIN_SPEED_MPS)])[0]["curve"] == "no"
    assert ev.axis_labels([_tick(0, yaw_rate=0.0, speed_mps=ev.MIN_SPEED_MPS - 1e-6)])[0]["curve"] == "unknown"
    assert ev.axis_labels([_tick(0)])[0]["curve"] == "unknown"  # first tick: no previous yaw


def check_recording_dir() -> None:
    """A collector clip (state.jsonl, no header, no predictions, no frame age): refused + no_valid_frames."""
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        rows = []
        for i in range(5):
            rows.append({"i": i, "t": 10.0 + 0.2 * i, "ego": {"speed_mps": 10.0, "yaw_rate": 0.0,
                         "pos": [2.0 * i, 0.0, 0.0], "dir": [1.0, 0.0, 0.0]}, "traffic": []})
        (d / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        loaded = ev.load(d)
        rep = ev.evaluate(loaded["rows"], is_descendant=_desc, source_kind=loaded["kind"])
        assert loaded["kind"] == "recording"
        assert rep["status"] == "no_valid_frames", rep["status"]
        assert rep["overall"]["excluded_age_by_reason"] == {"missing": 5}
        assert rep["signal_coverage"]["model_lane_x"] == 0 and rep["signal_coverage"]["frame_age_s"] == 0
        assert any("header" in r for r in rep["reasons"])
        assert rep["axes"]["curve"]["counts"] == {"yes": 0, "no": 5, "unknown": 0}
        assert rep["axes"]["traffic_cut_in"]["counts"] == {"yes": 0, "no": 5, "unknown": 0}
        assert rep["signal_coverage"]["yaw_rate"] == 5 and rep["signal_coverage"]["dir"] == 5
        _metrics_null(rep)


def check_tie_order() -> None:
    """I6 with equal wall and frame_id: the tiebreak is the row content, not the file order."""
    a = _tick(0, yaw_rad=0.0)
    b = _tick(0, yaw_rad=0.05)
    c = _tick(1, yaw_rad=0.0)
    x = ev.dumps(_eval([_header(), a, b, c]))
    y = ev.dumps(_eval([_header(), b, a, c]))
    assert x == y


def check_cli_deterministic() -> None:
    """I7 + I12: main() writes the same bytes twice; allow_nan off; exit codes. Ancestry is injected
    (a CI checkout may be shallow); the subprocess run only proves the CLI starts and writes JSON."""
    import contextlib
    import io

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        log = d / "log.jsonl"
        log.write_text("".join(json.dumps(r) + "\n" for r in _fixture()), encoding="utf-8")
        outs = []
        for k in range(2):
            j, m = d / f"r{k}.json", d / f"r{k}.md"
            with contextlib.redirect_stdout(io.StringIO()):
                code = ev.main([str(log), "--json", str(j), "--md", str(m)], is_descendant=_desc)
            assert code == 0, code
            outs.append((j.read_bytes(), m.read_bytes()))
        assert outs[0] == outs[1]
        text = outs[0][0].decode()
        assert "NaN" not in text and "Infinity" not in text
        assert "(proposed)" in outs[0][1].decode()
        assert json.loads(text)["status"] == "scored"
        (d / "e.jsonl").write_text("", encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()):
            code = ev.main([str(d / "e.jsonl"), "--json", str(d / "e.json")], is_descendant=_desc)
        assert code == 2
        assert json.loads((d / "e.json").read_text())["status"] == "no_valid_frames"
        got = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval_odd_slices.py"), str(log), "--json",
                              str(d / "s.json")], capture_output=True, text=True, timeout=120)
        assert got.returncode in (0, 2), got.stdout + got.stderr
        assert json.loads((d / "s.json").read_text())["ticks"] == 40
    try:
        ev.dumps({"x": float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("dumps accepted NaN")


def check_live_path_untouched() -> None:
    """I13."""
    hits = [p for p in (ROOT / "python").rglob("*.py") if "eval_odd_slices" in p.read_text(encoding="utf-8", errors="replace")]
    assert hits == [], hits
    code = "import sys; sys.path[:0]=[%r,%r]; import eval_odd_slices; bad=[m for m in ('beamngpy','cv2','torch','onnxruntime') if m in sys.modules]; print(bad); sys.exit(1 if bad else 0)" % (str(ROOT), str(ROOT / "scripts"))
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stdout + got.stderr


CHECKS = [check_constants, check_fixture, check_age_boundary, check_empty_and_no_valid,
          check_empty_slice_metrics_none, check_refused,
          check_missing_signal_unknown, check_priority, check_curve_rule, check_recording_dir, check_tie_order, check_cli_deterministic,
          check_live_path_untouched]

# ---------------------------------------------------------------- properties

PROPS = []
if given is not None:
    SET = settings(max_examples=120, deadline=None, derandomize=True,
                   suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
    _MISSING = object()
    ages = st.one_of(st.just(_MISSING), st.none(), st.floats(allow_nan=True, allow_infinity=True),
                     st.floats(0.0, 0.6), st.sampled_from([0.3, 0.0, -0.0, math.nextafter(0.3, 1.0)]), st.booleans())
    opt_x = st.one_of(st.none(), st.just(_MISSING), st.floats(-3.0, 3.0), st.just(float("nan")))
    traffic = st.one_of(st.just(_MISSING), st.none(), st.just([]),
                        st.lists(st.fixed_dictionaries({"name": st.just("c"),
                                                        "pos": st.one_of(st.none(), st.tuples(st.floats(-60, 60), st.floats(-10, 10), st.just(0.0)).map(list))}),
                                 max_size=3))
    row_st = st.fixed_dictionaries({
        "step": st.integers(0, 3), "age": ages, "pred": opt_x, "gt": opt_x,
        "yaw": st.one_of(st.just(_MISSING), st.none(), st.floats(-4.0, 4.0)),
        "speed": st.one_of(st.just(_MISSING), st.floats(0.0, 40.0)),
        "traffic": traffic, "tunnel": st.one_of(st.just(_MISSING), st.none(), st.booleans()),
        "mask": st.one_of(st.none(), st.just("junction")),
    })

    def _build(specs):
        rows, wall = [], 100.0
        for i, s in enumerate(specs):
            wall += 0.1 * s["step"]
            r = _tick(i, wall=round(wall, 6), pos=[15.0 * (wall - 100.0), 0.0, 0.0], dir=[1.0, 0.0, 0.0])
            for key, val in (("frame_age_s", s["age"]), ("model_lane_x", s["pred"]), ("gt_lane_x", s["gt"]),
                             ("yaw_rad", s["yaw"]), ("speed_mps", s["speed"]), ("traffic", s["traffic"]),
                             ("odd_tunnel_deck", s["tunnel"])):
                if val is _MISSING:
                    r.pop(key, None)
                else:
                    r[key] = val
            if s["mask"]:
                r["mask"] = s["mask"]
            rows.append(r)
        return rows

    @SET
    @given(specs=st.lists(row_st, max_size=40))
    def prop_accounting_exact(specs):
        """I1, I2, I7."""
        rep = _eval([_header()] + _build(specs))
        assert rep["ticks"] == len(specs)
        _accounting_ok(rep)
        for x in _walk_numbers(rep):
            assert math.isfinite(x), x
        ev.dumps(rep)  # allow_nan=False raises on any NaN/inf
        assert "nan" not in ev.render_md(rep).lower()

    @SET
    @given(specs=st.lists(row_st, min_size=1, max_size=30), seed=st.integers(0, 2**31 - 1))
    def prop_order_invariant(specs, seed):
        """I6: same bytes after a shuffle of the tick rows."""
        ticks = _build(specs)
        a = ev.dumps(_eval([_header()] + ticks))
        shuf = list(ticks)
        random.Random(seed).shuffle(shuf)
        b = ev.dumps(_eval([_header()] + shuf))
        assert a == b

    @SET
    @given(age=st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.none(), st.booleans(), st.text(max_size=3)))
    def prop_age_gate(age):
        """I3, I4: excluded iff not a finite number in [0, 0.300] s; an excluded frame is never scored."""
        rep = _eval([_header(), _tick(1, frame_age_s=age)])
        o = rep["overall"]
        valid = isinstance(age, float) and math.isfinite(age) and 0.0 <= age and age * 1000.0 <= 300.0
        assert o["excluded_age"] == (0 if valid else 1), (age, o)
        assert o["scored"] == (1 if valid else 0), (age, o)
        if not valid:
            assert rep["status"] == "no_valid_frames"
            _metrics_null(rep)

    @SET
    @given(n=st.integers(0, 70), extra=st.integers(0, 10))
    def prop_too_few_monotone(n, extra):
        """I8: too_few == scored < MIN_N, and more scored frames never set it."""
        def run(k):
            rows = [_header()] + [_tick(i, yaw_rad=0.0) for i in range(k + 1)]  # tick 0 is curve-unknown
            return _eval(rows)["slices"]["straight"]
        a, b = run(n), run(n + extra)
        assert a["scored"] == n and b["scored"] == n + extra
        assert a["too_few"] == (n < ev.MIN_N)
        assert not (a["too_few"] is False and b["too_few"] is True)

    @SET
    @given(specs=st.lists(row_st, max_size=25))
    def prop_no_signal_no_slice(specs):
        """I10: with traffic and tunnel fields removed, only 'unknown' can hold frames."""
        ticks = _build(specs)
        for r in ticks:
            r.pop("traffic", None)
            r.pop("odd_tunnel_deck", None)
        rep = _eval([_header()] + ticks)
        assert rep["slices"]["unknown"]["n_frames"] == len(ticks)

    @SET
    @given(specs=st.lists(row_st, max_size=25))
    def prop_all_stale_no_number(specs):
        """I5: every frame stale -> no_valid_frames and no metric number anywhere."""
        ticks = _build(specs)
        for r in ticks:
            r["frame_age_s"] = 0.31
        rep = _eval([_header()] + ticks)
        assert rep["status"] == "no_valid_frames"
        _metrics_null(rep)
        for ax in rep["axes"].values():
            assert all(v is None for v in ax["metrics"].values()), ax

    PROPS = [prop_accounting_exact, prop_order_invariant, prop_age_gate, prop_too_few_monotone,
             prop_no_signal_no_slice, prop_all_stale_no_number]


def main() -> None:
    for check in CHECKS:
        check()
        print(f"{check.__name__}: OK")
    if given is None:
        skip_check("hypothesis_properties", "hypothesis not installed (dev-only dep; CI installs it)")
    for prop in PROPS:
        prop()
        print(f"{prop.__name__}: holds OK")
    print("test_eval_odd_slices: OK")


def test_checks() -> None:
    for check in CHECKS:
        check()


def test_props() -> None:
    for prop in PROPS:
        prop()


if __name__ == "__main__":
    main()
