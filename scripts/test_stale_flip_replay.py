#!/usr/bin/env python3
"""Stale-frame regime-flip replay harness (python/data/stale_flip.py, scripts/stale_flip_replay.py).

Offline only. Each check runs on its own. What is asserted, and what is NOT:

* the stale rule is capture_stamp's (repeat while moving or speed unknown; a repeat while stopped is
  not stale; unknown rows are excluded) and ``cap_how == 'repeat'`` agrees with the digest rule;
* a synthetic bistable source (period 0.19 s, then 0.067 s) read every ~0.1 s is detected as ONE
  boundary near the true time with the right before/after rates, in both directions;
* constant-period sources (including the aliasing-prone 0.133 s) give NO boundary;
* the synthetic generator shows the SHAPE can come from a source-period change. It says nothing
  about why a real sensor would change period; that is not claimed anywhere.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.data import stale_flip as sf  # noqa: E402
from python.data.capture_stamp import STILL_MPS  # noqa: E402
import stale_flip_replay as _cli  # noqa: E402


class cli:  # the CLI prints a report; keep the suite log quiet
    @staticmethod
    def main(argv):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return _cli.main(argv)


def _fs(how, speed=12.0, sig=None, i=0):
    return sf.FrameStamp(idx=i, wall_s=float(i) * 0.1, sim_t=10.0 + 0.1 * i, speed_mps=speed, how=how, sig=sig, epoch_s=1000.0 + 0.1 * i)


def check_stale_rule():
    st = [_fs("first", i=0), _fs("repeat", i=1), _fs("repeat", speed=0.0, i=2), _fs("repeat", speed=None, i=3),
          _fs("changed", i=4), _fs(None, i=5), _fs("repeat", speed=STILL_MPS, i=6), _fs("repeat", speed=STILL_MPS + 0.001, i=7)]
    assert sf.classify(st) == [sf.FRESH, sf.STALE, sf.STILL_REPEAT, sf.STALE, sf.FRESH, sf.UNKNOWN, sf.STILL_REPEAT, sf.STALE], sf.classify(st)
    assert sf.stale_flags(sf.classify(st)) == [0, 1, 0, 1, 0, None, 0, 1]
    # a first frame is never a repeat, even if the recorder says so
    assert sf.classify([_fs("repeat", i=0)]) == [sf.FRESH]


def check_digest_and_cap_how_agree():
    sigs = ["a", "a", "b", "b", "b", "c", "a"]
    by_sig = [_fs(None, sig=g, i=i) for i, g in enumerate(sigs)]
    by_how = [_fs("first" if i == 0 else ("repeat" if sigs[i] == sigs[i - 1] else "changed"), i=i) for i in range(len(sigs))]
    both = [_fs("changed" if i == 0 else ("repeat" if sigs[i] == sigs[i - 1] else "changed"), sig=g, i=i) for i, g in enumerate(sigs)]
    assert sf.classify(by_sig) == sf.classify(by_how) == sf.classify(both)
    # a digest, when present, wins over a wrong cap_how
    liar = [_fs("repeat", sig="x", i=0), _fs("repeat", sig="y", i=1)]
    assert sf.classify(liar) == [sf.FRESH, sf.FRESH]


def check_rolling_window():
    fl = [1, 0, 1, 1, None, 0, 0, 1]
    r = sf.rolling_rate(fl, 3)
    assert r[:2] == [None, None] and r[2] == 2 / 3 and r[3] == 2 / 3 and r[4] == 2 / 3  # unknown row carries the last value
    assert r[5] == 2 / 3 and r[6] == 1 / 3 and r[7] == 1 / 3
    try:
        sf.rolling_rate(fl, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("window 0 must raise")


def _boundary(rep):
    assert len(rep.boundaries) == 1, rep.boundaries
    return rep.boundaries[0]


def check_synthetic_flip_detected():
    for seed in range(5):
        st = sf.synth_stamps(sf.SynthSpec(seed=seed))
        rep = sf.analyze(st)
        b = _boundary(rep)
        assert abs(b["wall_s"] - 240.0) < 6.0, (seed, b["wall_s"])
        assert 0.35 < b["rate_before"] < 0.55, b["rate_before"]
        assert b["rate_after"] < 0.03, b["rate_after"]
        assert b["llr"] > 100


def check_flip_in_other_direction():
    st = sf.synth_stamps(sf.SynthSpec(period_before_s=0.067, period_after_s=0.19, seed=3))
    b = _boundary(sf.analyze(st))
    assert abs(b["wall_s"] - 240.0) < 6.0 and b["rate_before"] < 0.03 and b["rate_after"] > 0.35


def check_constant_sources_have_no_boundary():
    for period in (0.067, 0.133, 0.19):
        for seed in range(4):
            st = sf.synth_stamps(sf.SynthSpec(boundary_wall_s=None, period_before_s=period, seed=seed))
            rep = sf.analyze(st)
            assert rep.boundaries == [], (period, seed, rep.boundaries)
            assert len(rep.segments) == 1


def check_boundary_position_is_not_hardcoded():
    for t in (120.0, 330.0):
        st = sf.synth_stamps(sf.SynthSpec(boundary_wall_s=t, seed=1))
        b = _boundary(sf.analyze(st))
        assert abs(b["wall_s"] - t) < 6.0, (t, b["wall_s"])


def check_min_llr_and_min_seg_guards():
    assert sf.best_split([0, 1] * 20, min_seg=100) is None  # too short for two segments
    st = sf.synth_stamps(sf.SynthSpec(n=400, boundary_wall_s=20.0, seed=0))
    assert sf.analyze(st, min_llr=1e9).boundaries == []  # an impossible threshold never fires


def check_period_fit_prefers_two_periods():
    st = sf.synth_stamps(sf.SynthSpec(seed=2))
    gaps = sf._gaps([s.sim_t for s in st])
    fl = sf.stale_flags(sf.classify(st))
    split = _boundary(sf.analyze(st))["stamp_index"]
    fb = sf.fit_period(gaps[:split], fl[:split])
    assert 0.16 <= fb["best_period_s"] <= 0.22, fb
    two = fb["best_ll"] + sf.fit_period(gaps[split:], fl[split:])["best_ll"]
    assert two - sf.fit_period(gaps, fl)["best_ll"] > 100  # one fixed period cannot be the whole run
    # same fit on a constant source: splitting buys (almost) nothing
    c = sf.synth_stamps(sf.SynthSpec(boundary_wall_s=None, period_before_s=0.19, seed=2))
    g2, f2 = sf._gaps([s.sim_t for s in c]), sf.stale_flags(sf.classify(c))
    h = len(c) // 2
    gain = sf.fit_period(g2[:h], f2[:h])["best_ll"] + sf.fit_period(g2[h:], f2[h:])["best_ll"] - sf.fit_period(g2, f2)["best_ll"]
    assert gain < 10, gain


def check_synth_on_real_read_times_reproduces_rate_and_structure():
    st = sf.synth_stamps(sf.SynthSpec(boundary_wall_s=None, period_before_s=0.19, seed=0, n=3000))
    times = [s.sim_t for s in st]
    fl = sf.stale_flags(sf.classify(sf.synth_on_times(times, 0.19, seed=4)))
    alt = sf.alternation(fl)
    assert 0.38 < sum(fl) / len(fl) < 0.50
    assert alt["p_stale_after_fresh"] > 0.6 and alt["p_stale_after_stale"] < 0.1  # c,r,c,r: isolated repeats


def check_loader_roundtrip_and_tolerates_junk():
    st = sf.synth_stamps(sf.SynthSpec(n=300, boundary_wall_s=15.0, seed=0))
    rows = sf.synth_state_rows(st)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "state.jsonl"
        lines = [json.dumps(r) for r in rows]
        lines.insert(10, "{torn")  # torn line
        lines.insert(20, "[1, 2]")  # not a dict
        lines.insert(30, json.dumps({"i": 999, "cams": {"other": {"cap_how": "repeat"}}}))  # other camera only
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        got = sf.load_stamps(p, "main")
    assert len(got) == 300
    assert sf.classify(got) == sf.classify(st)


def check_effect_table_flags_stepped_field():
    rows = [{"a": 1.0 + 0.01 * (i % 3), "b": float(i % 5), "nest": {"x": 10.0 if i < 100 else 50.0}, "flag": i >= 100} for i in range(200)]
    tab = {e["field"]: e for e in sf.effect_table(rows, 100)}
    assert abs(tab["nest.x"]["mean_after"] - 50.0) < 1e-9 and tab["nest.x"]["sd"] == 0.0
    assert abs(tab["a"]["d"]) < 0.2 and abs(tab["b"]["d"]) < 0.2
    assert tab["flag"]["mean_after"] == 1.0 and tab["flag"]["mean_before"] == 0.0


def check_join_ticks_by_sim_t():
    ticks = [{"sim_t": 10.0 + 0.1 * k} for k in range(50)]
    j = sf.join_ticks_by_sim_t([10.0, 10.31, 12.5, 99.0, None], ticks)
    assert j == [0, 3, 25, None, None], j


def _cam_rate_rows(stamps, cam="main", prio_change_at=None, rut=0.067):
    """cam_rate.jsonl rows in the documented schema, computed independently of the harness."""
    rows = [{"kind": "cam_rate", "ev": "render", "render_fps": "unmeasured", "reason": "x", "t_wall": stamps[0].epoch_s - 1}]
    rows.append({"kind": "cam_rate", "ev": "attach", "cam": cam, "requested_update_s": rut, "update_priority": 0.0, "getters": {"rut": True, "prio": True}, "t_wall": stamps[0].epoch_s})
    win = []
    last_g = None
    for k, fs in enumerate(stamps):
        win.append(1 if fs.how == "repeat" else 0)
        win = win[-100:]
        t = fs.epoch_s
        if k % 10 == 0:
            rows.append({"kind": "cam_rate", "ev": "regime", "cams": {cam: {"repeat_pct": 100.0 * sum(win) / len(win), "n": len(win), "n_repeat": sum(win)}}, "t_wall": t})
        if last_g is None or t - last_g >= 30:
            last_g = t
            prio = 0.0 if prio_change_at is None or t < prio_change_at else 1.0
            rows.append({"kind": "cam_rate", "ev": "getters", "cams": {cam: {"requested_update_s": rut, "update_priority": prio, "repeat_pct": 0.0}}, "t_wall": t})
    rows.append({"kind": "cam_rate", "ev": "someday", "t_wall": 1.0})
    return rows


def check_cam_rate_schema_and_parity():
    st = sf.synth_stamps(sf.SynthSpec(n=1500, boundary_wall_s=80.0, seed=0))
    # epoch for stamps: synth_stamps leaves epoch None; give them one
    st = [sf.FrameStamp(**{**s.__dict__, "epoch_s": 5000.0 + s.wall_s}) for s in st]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "cam_rate.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in _cam_rate_rows(st)) + "\n{torn\n", encoding="utf-8")
        cr = sf.load_cam_rate(p)
    assert cr.attach["main"][0]["requested_update_s"] == 0.067 and cr.render and not cr.render_measured
    assert len(cr.regime) == 150 and cr.getters
    assert [v for _, v in sf.getter_series(cr, "main", "update_priority")][0] == 0.0
    only_attach = sf.CamRate(attach=cr.attach)
    assert sf.getter_series(only_attach, "main", "requested_update_s") == [(st[0].epoch_s, 0.067)]  # attach rows count as readings
    par = sf.regime_parity(st, cr, "main", 100)
    # same frames, same window, speed 12.5 so stale == repeat: they must agree (to float rounding)
    assert par["n"] > 100 and par["max_abs_diff_pct"] < 1e-6, par


def check_cli_end_to_end_with_cam_rate():
    st = sf.synth_stamps(sf.SynthSpec(n=3000, boundary_wall_s=120.0, seed=1))
    st = [sf.FrameStamp(**{**s.__dict__, "epoch_s": 5000.0 + s.wall_s}) for s in st]
    rows = sf.synth_state_rows(st)
    for r, s in zip(rows, st):
        r["t"] = s.epoch_s
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        out = d / "o.json"
        assert cli.main(["--state", str(d / "state.jsonl"), "--json", str(out)]) == 0
        res = json.loads(out.read_text())
        assert abs(res["report"]["boundaries"][0]["wall_s"] - 120.0) < 6.0
        assert "cam_rate" not in res and res["hypotheses"]["H5_requested_update_or_priority_drift"]["label"] == "UNTESTABLE"
        # constant getters on both sides of the boundary -> the request did not change
        (d / "cam_rate.jsonl").write_text("\n".join(json.dumps(r) for r in _cam_rate_rows(st)) + "\n", encoding="utf-8")
        assert cli.main(["--state", str(d / "state.jsonl"), "--json", str(out)]) == 0
        res = json.loads(out.read_text())
        assert res["hypotheses"]["H5_requested_update_or_priority_drift"]["label"] == "CONTRADICTS"
        assert res["cam_rate"]["render_fps_measured"] is False and res["cam_rate"]["regime_parity"]["max_abs_diff_pct"] < 1e-6
        before, after = res["cam_rate"]["repeat_pct_60s_before"]["mean"], res["cam_rate"]["repeat_pct_60s_after"]["mean"]
        assert before > 25 and after < 10, (before, after)
        # a priority change at the boundary is not ruled out
        (d / "cam_rate.jsonl").write_text("\n".join(json.dumps(r) for r in _cam_rate_rows(st, prio_change_at=5000.0 + 120.0)) + "\n", encoding="utf-8")
        assert cli.main(["--state", str(d / "state.jsonl"), "--json", str(out)]) == 0
        assert json.loads(out.read_text())["hypotheses"]["H5_requested_update_or_priority_drift"]["label"] == "NOT_CONTRADICTED"


def check_cli_reports_no_regime_when_there_is_none():
    st = sf.synth_stamps(sf.SynthSpec(n=3000, boundary_wall_s=None, period_before_s=0.133, seed=2))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "state.jsonl").write_text("\n".join(json.dumps(r) for r in sf.synth_state_rows(st)) + "\n", encoding="utf-8")
        out = d / "o.json"
        assert cli.main(["--state", str(d / "state.jsonl"), "--json", str(out)]) == 0
        res = json.loads(out.read_text())
        assert res["report"]["boundaries"] == [] and "hypotheses" not in res
        assert cli.main(["--state", str(d / "state.jsonl"), "--cam", "nope"]) == 2


def check_live_path_does_not_import_the_harness():
    bad = []
    for sub in ("runtime", "perception", "planning", "control"):
        for p in (ROOT / "python" / sub).rglob("*.py"):
            if "stale_flip" in p.read_text(encoding="utf-8", errors="replace"):
                bad.append(str(p.relative_to(ROOT)))
    assert not bad, bad
    import ast

    tree = ast.parse((ROOT / "python" / "data" / "stale_flip.py").read_text(encoding="utf-8"))
    allowed = ("json", "math", "random", "dataclasses", "pathlib", "typing", "__future__", "python.data.capture_stamp")
    for node in ast.walk(tree):
        mods = [n.name for n in node.names] if isinstance(node, ast.Import) else ([node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for m in mods:
            assert m.startswith(allowed), m


def main() -> int:
    failed = 0
    for check in (check_stale_rule, check_digest_and_cap_how_agree, check_rolling_window, check_synthetic_flip_detected,
                  check_flip_in_other_direction, check_constant_sources_have_no_boundary, check_boundary_position_is_not_hardcoded,
                  check_min_llr_and_min_seg_guards, check_period_fit_prefers_two_periods,
                  check_synth_on_real_read_times_reproduces_rate_and_structure, check_loader_roundtrip_and_tolerates_junk,
                  check_effect_table_flags_stepped_field, check_join_ticks_by_sim_t, check_cam_rate_schema_and_parity,
                  check_cli_end_to_end_with_cam_rate, check_cli_reports_no_regime_when_there_is_none,
                  check_live_path_does_not_import_the_harness):
        try:
            check()
            print(f"ok   {check.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc(limit=3, file=sys.stdout)
    print("test_stale_flip_replay:", "OK" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
