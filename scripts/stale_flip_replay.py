#!/usr/bin/env python3
"""Replay a recorded run's camera stamps offline: where does the stale-frame rate change regime, and what changed there?

    python scripts/stale_flip_replay.py --state RUN/state.jsonl [--ticks RUN/ticks.jsonl]
        [--cam main] [--bng-log RUN/beamng_*.log] [--resources RUN/resources_*.csv]
        [--requested-s 0.067] [--json OUT.json]

Offline only: reads files, writes nothing but the optional --json. No BeamNG, no network.
It never says a regime was "fixed" or "caused": it prints the boundary, the evidence per
hypothesis, and a mechanical label (CONTRADICTS / NOT_SEPARATING / UNTESTABLE) with the rule
that produced it. A hypothesis that survives is "not contradicted", not "confirmed".
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data import stale_flip as sf  # noqa: E402

EFFECT_MIN = 0.5  # |standardized difference| across the boundary that counts as "this field changed"
MIN_ABS_S = 0.005  # a timing field must also move by this many seconds; sub-ms shifts with tiny sd are not a mechanism
RES_WIN_S = 90.0
RES_GATE_MIN_ABS = {"gpu_util_pct": 10.0, "gpu_power_w": 20.0, "gpu_temp_c": 5.0, "cpu_total_pct": 10.0, "diskE_write_mbps": 5.0, "diskE_queue": 1.0}
HB_WIN_S = 90.0
HB_GUARD_S = 5.0
UPTIME_FROM_RESOURCES_BIAS_S = 3.0  # BeamNG log t=0 ~3 s after the first resource sample (1cam run: 14:03:38 vs 14:03:35)
LL_MARGIN = 10.0  # log-likelihood gap that counts as a clear model preference


def _num_list(vs):
    return [v for v in vs if v is not None]


def _gap_list(stamps, clock):
    return sf._gaps([getattr(s, clock) for s in stamps])


def hypotheses(stamps, flags, split_si, ticks, requested_s, log_lines, res_rows, boundary_wall_s, uptime_at_boundary_s=None, cam_rate=None, cam="main"):
    """Evidence per candidate trigger. Every entry: {'label','rule','evidence'}."""
    out = {}
    before, after = slice(0, split_si), slice(split_si, len(stamps))

    # H1 aliasing / beat between camera update period and read rate
    res = {}
    for clock in ("sim_t", "wall_s"):
        gaps = _gap_list(stamps, clock)
        fb = sf.fit_period(gaps[before], flags[before])
        fa = sf.fit_period(gaps[after], flags[after])
        fall = sf.fit_period(gaps, flags)
        ll_req = sf.period_loglik(gaps, flags, requested_s) if requested_s else None
        mult = {}
        if requested_s:
            for k in (1, 2, 3, 4, 5):
                mult[f"{k}x{requested_s}"] = {"before": sf.period_loglik(gaps[before], flags[before], k * requested_s),
                                              "after": sf.period_loglik(gaps[after], flags[after], k * requested_s)}
        res[clock] = {
            "best_period_before_s": fb["best_period_s"], "ll_before": fb["best_ll"],
            "best_period_after_s": fa["best_period_s"], "ll_after": fa["best_ll"],
            "best_period_single_s": fall["best_period_s"], "ll_single": fall["best_ll"],
            "ll_at_requested_whole_run": ll_req,
            "ll_at_multiples_of_requested": mult,
            "ll_gain_two_periods_vs_one": fb["best_ll"] + fa["best_ll"] - fall["best_ll"],
        }
    gain = res["sim_t"]["ll_gain_two_periods_vs_one"]
    out["H1_beat_aliasing_fixed_period"] = {
        "label": "CONTRADICTS" if gain > LL_MARGIN else "NOT_SEPARATING",
        "rule": f"a single fixed source period (constant rate for given read gaps) is contradicted when two periods fit better by > {LL_MARGIN} LL",
        "evidence": res,
        "note": "A fixed period aliases to a CONSTANT repeat rate. It can describe each regime but cannot explain why the rate changes; the source period itself must change.",
    }

    # H2 sim warmup / physics step changing
    if ticks:
        s0 = stamps[0].sim_t if stamps and stamps[0].sim_t is not None else None
        sb = stamps[split_si].sim_t if split_si < len(stamps) else None
        tb = [t for t in ticks if sf._num(t.get("sim_dt")) is not None and s0 is not None and sb is not None and s0 <= (sf._num(t.get("sim_t")) or -1) < sb]
        ta = [t for t in ticks if sf._num(t.get("sim_dt")) is not None and sb is not None and (sf._num(t.get("sim_t")) or -1) >= sb]
        db, da = sf.dist_summary([t["sim_dt"] for t in tb]), sf.dist_summary([t["sim_dt"] for t in ta])
        ratio = lambda a: None  # noqa: E731
        wall = sf._gaps([s.wall_s for s in stamps])
        sim = sf._gaps([s.sim_t for s in stamps])
        def sim_over_wall(sl):
            w = sum(g for g in wall[sl] if g); s_ = sum(g for g in sim[sl] if g)
            return s_ / w if w else None
        rel = abs(da.get("p50", 0) - db.get("p50", 0)) / db["p50"] if db.get("p50") else None
        out["H2_sim_step_or_warmup"] = {
            "label": "CONTRADICTS" if rel is not None and rel < 0.05 else ("NOT_SEPARATING" if rel is None else "NOT_CONTRADICTED"),
            "rule": "contradicted when the median sim_dt before/after differs < 5% (and sim/wall ratio is unchanged)",
            "evidence": {"sim_dt_before": db, "sim_dt_after": da, "sim_over_wall_before": sim_over_wall(before), "sim_over_wall_after": sim_over_wall(after)},
        }
    else:
        out["H2_sim_step_or_warmup"] = {"label": "UNTESTABLE", "rule": "needs ticks.jsonl", "evidence": {}}

    # H3 speed threshold
    speeds = [s.speed_mps for s in stamps]
    still_b = sum(1 for v in speeds[before] if v is not None and abs(v) <= sf.STILL_MPS)
    still_a = sum(1 for v in speeds[after] if v is not None and abs(v) <= sf.STILL_MPS)
    edges = [0.0, 5.0, 10.0, 12.0, 13.0]
    bins_b = sf.rate_by_bin(speeds[before], flags[before], edges)
    bins_a = sf.rate_by_bin(speeds[after], flags[after], edges)
    # same-speed bins with enough data on both sides and a rate gap -> speed does not explain the flip
    sep = [(b, a) for b, a in zip(bins_b, bins_a) if b["n"] >= 50 and a["n"] >= 50 and b["rate"] is not None and a["rate"] is not None and abs(b["rate"] - a["rate"]) > 0.2]
    out["H3_speed_threshold_STILL_MPS"] = {
        "label": "CONTRADICTS" if sep and still_b <= 0.05 * max(1, split_si) and still_a <= 0.05 * max(1, len(stamps) - split_si) else "NOT_SEPARATING",
        "rule": "contradicted when rows at/below STILL_MPS are <= 5% on each side AND a speed bin with n>=50 on both sides shows a > 0.2 stale-rate gap (same speed, different regime)",
        "evidence": {"rows_at_or_below_still_before": still_b, "rows_at_or_below_still_after": still_a, "speed_before": sf.dist_summary(speeds[before]), "speed_after": sf.dist_summary(speeds[after]),
                     "rate_by_speed_before": bins_b, "rate_by_speed_after": bins_a},
    }

    # H4 render fps settling: the ~1 Hz GVD heartbeat in the BeamNG log bounds GE frame time from above
    hb_uptime = None if uptime_at_boundary_s is None else float(uptime_at_boundary_s)
    if log_lines is not None and hb_uptime is not None:
        hb = sf.heartbeat_gaps(log_lines)
        pre = [g - 1.0 for u, g in hb if hb_uptime - HB_WIN_S <= u < hb_uptime - HB_GUARD_S]
        post = [g - 1.0 for u, g in hb if hb_uptime + HB_GUARD_S <= u < hb_uptime + HB_WIN_S]
        sb, sa = sf.dist_summary(pre), sf.dist_summary(post)
        flat = sb.get("n", 0) >= 20 and sa.get("n", 0) >= 20 and abs(sa["p50"] - sb["p50"]) < 0.005 and sb["p95"] < 0.1 and sa["p95"] < 0.1
        out["H4_render_fps_settling"] = {
            "label": "CONTRADICTS" if flat else "NOT_CONTRADICTED",
            "rule": f"contradicts only 'GE frame time stepped': heartbeat overshoot (gap-1 s) p50 moves < 5 ms and p95 < 100 ms on both sides (+-{HB_WIN_S:.0f} s, {HB_GUARD_S:.0f} s guard); uptime alignment is approximate",
            "evidence": {"uptime_at_boundary_s": hb_uptime, "overshoot_before_s": sb, "overshoot_after_s": sa},
        }
    else:
        out["H4_render_fps_settling"] = {"label": "UNTESTABLE", "rule": "no per-frame render time in the stamps; needs --bng-log and --uptime-at-boundary-s (or --resources to estimate it)", "evidence": {}}

    if cam_rate is not None and cam_rate.render_measured and stamps[split_si].epoch_s is not None:
        be = stamps[split_si].epoch_s
        rb = [v for r in cam_rate.regime if r["t_wall"] is not None and be - HB_WIN_S <= r["t_wall"] < be for v in [sf._num(r.get("render_fps"))] if v is not None]
        ra = [v for r in cam_rate.regime if r["t_wall"] is not None and be <= r["t_wall"] < be + HB_WIN_S for v in [sf._num(r.get("render_fps"))] if v is not None]
        if len(rb) >= 20 and len(ra) >= 20:
            mb, ma = sum(rb) / len(rb), sum(ra) / len(ra)
            out["H4_render_fps_settling"] = {
                "label": "NOT_CONTRADICTED" if mb > 0 and abs(ma - mb) / mb >= 0.2 else "CONTRADICTS",
                "rule": f"measured render_fps from cam_rate.jsonl: contradicted when the mean over +-{HB_WIN_S:.0f} s moves < 20%",
                "evidence": {"render_fps_before": mb, "render_fps_after": ma, "n_before": len(rb), "n_after": len(ra)},
            }

    # H5 requested_update_time / priority drift: testable only from cam_rate.jsonl getter rows
    b_epoch = stamps[split_si].epoch_s if split_si < len(stamps) else None
    if cam_rate is not None and (cam_rate.attach.get(cam) or cam_rate.getters) and b_epoch is not None:
        ev = {}
        moved = False
        for key in ("requested_update_s", "update_priority"):
            ser = sf.getter_series(cam_rate, cam, key)
            vals = [v for _, v in ser if v is not None]
            pre = [v for t, v in ser if v is not None and t < b_epoch]
            post = [v for t, v in ser if v is not None and t >= b_epoch]
            ev[key] = {"n": len(ser), "n_null": len(ser) - len(vals), "distinct": sorted(set(vals)), "n_before": len(pre), "n_after": len(post),
                       "last_before": pre[-1] if pre else None, "first_after": post[0] if post else None}
            if len(set(vals)) > 1:
                moved = True
        covered = all(ev[k]["n_before"] and ev[k]["n_after"] for k in ev)
        out["H5_requested_update_or_priority_drift"] = {
            "label": "NOT_CONTRADICTED" if moved else ("CONTRADICTS" if covered else "UNTESTABLE"),
            "rule": "contradicted when the getter values are constant across the whole run with readings on both sides of the boundary; null getter readings do not count as values",
            "evidence": ev,
            "note": "A constant requested value says the REQUEST did not change; it does not say the sensor honored it.",
        }
    else:
        out["H5_requested_update_or_priority_drift"] = {
            "label": "UNTESTABLE",
            "rule": "the state rows record no requested_update_time or priority; needs cam_rate.jsonl (gvd/recorder-cam-rate-log) with getter readings on both sides",
            "evidence": {"requested_s_config": requested_s},
        }

    # H6 backlog / GC / host load: any per-tick timing field that moved with the boundary
    if ticks:
        s0 = stamps[0].sim_t
        sb = stamps[split_si].sim_t
        tk = [t for t in ticks if sf._num(t.get("sim_t")) is not None and sf._num(t["sim_t"]) >= s0 - 0.1]
        k_b = sum(1 for t in tk if sf._num(t["sim_t"]) < sb)
        tab = sf.effect_table(tk, k_b)
        outcome = ("k", "t", "sim_t", "n_sig_changed", "n_sig_repeat", "n_sig_first", "n_cams_stamped")  # clock or the outcome itself
        tab = [e for e in tab if e["field"] not in outcome]
        timing = [e for e in tab if e["field"].endswith("_s") or e["field"] in ("dt",) or "_s." in e["field"]]
        moved = [e for e in timing if abs(e["d"]) >= EFFECT_MIN and abs(e["mean_after"] - e["mean_before"]) >= MIN_ABS_S]
        out["H6_backlog_gc_host_load"] = {
            "label": "CONTRADICTS" if not moved else "NOT_CONTRADICTED",
            "rule": f"contradicted when no per-tick timing field moves by |d| >= {EFFECT_MIN} AND >= {MIN_ABS_S*1000:.0f} ms across the boundary (outcome and clock fields excluded)",
            "evidence": {"top_fields_by_abs_d": tab[:10], "timing_fields_moved": moved, "n_ticks": len(tk), "ticks_before": k_b},
        }
    else:
        out["H6_backlog_gc_host_load"] = {"label": "UNTESTABLE", "rule": "needs ticks.jsonl", "evidence": {}}

    # H7 host resources (GPU/CPU/disk) from the 10 s resource csv, +-RES_WIN_S around the boundary
    if res_rows and boundary_wall_s is not None:
        pre = [r for r in res_rows if boundary_wall_s - RES_WIN_S <= r["_t_rel"] < boundary_wall_s]
        post = [r for r in res_rows if boundary_wall_s <= r["_t_rel"] < boundary_wall_s + RES_WIN_S]
        keys = [k for k in res_rows[0] if not k.startswith("_") and k != "time" and not k.endswith("_cpu_s")]  # *_cpu_s is cumulative
        tab = []
        for k in keys:
            a = _num_list([sf._num(_f(r.get(k))) for r in pre]); b = _num_list([sf._num(_f(r.get(k))) for r in post])
            if len(a) >= 5 and len(b) >= 5:
                ma, mb = sum(a) / len(a), sum(b) / len(b)
                sd = (sum((x - ma) ** 2 for x in a) / (len(a) - 1) + sum((x - mb) ** 2 for x in b) / (len(b) - 1)) ** 0.5 / 2 ** 0.5
                tab.append({"field": k, "mean_before": ma, "mean_after": mb, "d": 0.0 if sd == 0 else (mb - ma) / sd, "n_before": len(a), "n_after": len(b)})
        tab.sort(key=lambda e: -abs(e["d"]))
        gate = [e for e in tab if e["field"] in RES_GATE_MIN_ABS]
        moved = [e for e in gate if abs(e["d"]) >= EFFECT_MIN and abs(e["mean_after"] - e["mean_before"]) >= RES_GATE_MIN_ABS[e["field"]]]
        out["H7_host_resources"] = {
            "label": "CONTRADICTS" if gate and not moved else "NOT_CONTRADICTED",
            "rule": f"contradicted when none of {sorted(RES_GATE_MIN_ABS)} moves by |d| >= {EFFECT_MIN} AND by its own absolute floor {RES_GATE_MIN_ABS} (+-{RES_WIN_S:.0f} s windows, 10 s samples)",
            "evidence": {"gate_fields": gate, "moved": moved, "top_fields_by_abs_d": tab[:6]},
        }
    return out


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_resources(path, t0_epoch_wall, first_state_epoch):
    tz = dt.timezone(dt.timedelta(hours=-6))  # IQU45 resource csv is America/Chicago local, no zone in the file
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                ep = dt.datetime.fromisoformat(r["time"]).replace(tzinfo=tz).timestamp()
            except (ValueError, KeyError):
                continue
            r["_epoch"] = ep
            r["_t_rel"] = ep - first_state_epoch  # seconds relative to the first state row
            rows.append(r)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", required=True)
    ap.add_argument("--ticks")
    ap.add_argument("--cam", default="main")
    ap.add_argument("--bng-log")
    ap.add_argument("--resources")
    ap.add_argument("--requested-s", type=float, default=None, help="update period the collector asked of the sensor, for the LL comparison")
    ap.add_argument("--uptime-at-boundary-s", type=float, default=None, help="BeamNG log uptime at the boundary (default: estimated from --resources)")
    ap.add_argument("--cam-rate", help="cam_rate.jsonl (default: cam_rate.jsonl beside --state when present)")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--min-seg", type=int, default=sf.DEFAULT_MIN_SEG)
    ap.add_argument("--min-llr", type=float, default=sf.DEFAULT_MIN_LLR)
    ap.add_argument("--json")
    a = ap.parse_args(argv)

    stamps = sf.load_stamps(a.state, a.cam)
    if not stamps:
        print(f"no rows with camera {a.cam!r} in {a.state}", file=sys.stderr)
        return 2
    classes = sf.classify(stamps)
    flags = sf.stale_flags(classes)
    rep = sf.analyze(stamps, a.cam, a.min_seg, a.min_llr)
    roll = sf.rolling_rate(flags, a.window)
    lines = [f"cam={a.cam} rows={rep.n_rows} classes={rep.counts} stale_rate={rep.overall_rate:.4f}" if rep.overall_rate is not None else f"cam={a.cam}: no classifiable rows"]
    rv = [r for r in roll if r is not None]
    if rv:
        lines.append(f"rolling({a.window}) stale rate min={min(rv):.3f} max={max(rv):.3f}")
    if not rep.boundaries:
        lines.append(f"REGIME: single regime (no split with LLR >= {a.min_llr})")
    for seg in rep.segments:
        lines.append(f"  segment rows {seg['start']['row_i']}..<{seg['end_exclusive']['row_i']} wall {seg['start']['wall_s']:.1f}..{seg['end_exclusive']['wall_s']:.1f} s  n={seg['n']}  stale={seg['rate']:.3f}")
    for b in rep.boundaries:
        lines.append(f"  BOUNDARY row_i={b['row_i']} wall={b['wall_s']:.1f}s sim_t={b['sim_t']:.1f} LLR={b['llr']:.1f} rate {b['rate_before']:.3f}->{b['rate_after']:.3f} (95% rows {b['ci_first']['row_i']}..{b['ci_last']['row_i']})")
    result = {"report": rep.as_dict(), "alternation": sf.alternation(flags)}
    lines.append(f"  run structure: {result['alternation']}")
    kn = sf.known_to_stamp_index(flags)
    for n_seg, seg in enumerate(rep.segments):
        a0 = seg["start"]["stamp_index"]; a1 = seg["end_exclusive"]["stamp_index"]
        alt = sf.alternation(flags[a0:a1])
        result.setdefault("alternation_by_segment", []).append(alt)
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        lines.append(f"  segment {n_seg} structure: P(stale|prev fresh)={fmt(alt['p_stale_after_fresh'])} P(stale|prev stale)={fmt(alt['p_stale_after_stale'])} isolated share={fmt(alt['isolated_stale_share'])}")

    if rep.boundaries:
        main_b = max(rep.boundaries, key=lambda b: b["llr"])
        si = main_b["stamp_index"]
        ticks = list(sf.iter_jsonl(a.ticks)) if a.ticks else None
        log_lines = Path(a.bng_log).read_text(errors="replace").splitlines() if a.bng_log else None
        first_epoch = None
        res_rows = None
        if a.resources:
            with open(a.state, encoding="utf-8") as fh:
                first_epoch = json.loads(fh.readline())["t"]
            res_rows = load_resources(a.resources, None, first_epoch)
        upt = a.uptime_at_boundary_s
        if upt is None and res_rows:
            first_res = min(r["_epoch"] for r in res_rows)
            upt = first_epoch + main_b["wall_s"] - first_res + UPTIME_FROM_RESOURCES_BIAS_S
        cr_path = Path(a.cam_rate) if a.cam_rate else Path(a.state).with_name("cam_rate.jsonl")
        cr = sf.load_cam_rate(cr_path) if cr_path.is_file() else None
        hyp = hypotheses(stamps, flags, si, ticks, a.requested_s, log_lines, res_rows, main_b["wall_s"], upt, cr, a.cam)
        result["uptime_at_boundary_s"] = upt
        if cr is not None:
            par = sf.regime_parity(stamps, cr, a.cam, a.window)
            result["cam_rate"] = {"path": str(cr_path), "render_fps_measured": cr.render_measured, "n_regime_rows": len(cr.regime), "regime_parity": par}
            b_ep = stamps[si].epoch_s
            if b_ep is not None:
                result["cam_rate"]["repeat_pct_60s_before"] = sf.mean_in_window(cr.regime, a.cam, b_ep - 60, b_ep)
                result["cam_rate"]["repeat_pct_60s_after"] = sf.mean_in_window(cr.regime, a.cam, b_ep, b_ep + 60)
            lines.append(f"cam_rate: {result['cam_rate']}")
        result["hypotheses"] = hyp
        for name, h in hyp.items():
            lines.append(f"{name}: {h['label']}  [{h['rule']}]")
    print("\n".join(lines))
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
