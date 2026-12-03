#!/usr/bin/env python3
"""Cross-run study for the 1cam stale-frame regime flip (offline; reads bench dirs, writes one text report).

    python scripts/stale_flip_study.py --bench /workspace/gvd-bench/loopprof_2026-12-02/x --out study.txt

Sections: (1) regime scan of every run/camera with the estimated BeamNG uptime of each boundary,
(2) no-change null for the split threshold, (3) does a constant source period reproduce
regime B's rate AND run structure when read at the real read times, (4) are repeats whole-sensor
(color/depth/semantic repeat together).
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

CT = dt.timezone(dt.timedelta(hours=-6))  # IQU45 resource csv: America/Chicago local, no zone in the file
LOG_T0_AFTER_CSV_S = 3.0  # BeamNG log t=0 ~3 s after the first resource sample (1cam run)


def first_state_epoch(state: Path) -> float:
    with open(state, encoding="utf-8") as fh:
        return json.loads(fh.readline())["t"]


def csv_start_epoch(run: Path) -> float | None:
    files = sorted(run.glob("resources_*.csv"))
    if not files:
        return None
    with open(files[0], newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    return dt.datetime.fromisoformat(row["time"]).replace(tzinfo=CT).timestamp()


def scan(bench: Path, out: list[str]) -> list[dict]:
    out.append("== 1. regime scan (every run, every RGB camera) ==")
    rows = []
    for run in sorted(p for p in bench.iterdir() if (p / "state.jsonl").is_file()):
        st = run / "state.jsonl"
        cams = set()
        for r in sf.iter_jsonl(st):
            cams = {c for c in (r.get("cams") or {}) if not c.endswith(("_depth", "_sem"))}
            break
        e0 = first_state_epoch(st)
        c0 = csv_start_epoch(run)
        for cam in sorted(cams):
            stamps = sf.load_stamps(st, cam)
            rep = sf.analyze(stamps, cam)
            if rep.overall_rate is None:
                out.append(f"{run.name} {cam}: no cap_how in rows (not classifiable)")
                continue
            line = f"{run.name:14s} {cam:8s} rows={rep.n_rows} stale={rep.overall_rate:.3f}"
            if not rep.boundaries:
                out.append(line + "  single regime")
                continue
            for b in rep.boundaries:
                upt = None if c0 is None else (e0 + b["wall_s"] - c0 + LOG_T0_AFTER_CSV_S)
                out.append(f"{line}  BOUNDARY row_i={b['row_i']} wall={b['wall_s']:.0f}s uptime~{'?' if upt is None else format(upt, '.0f')}s LLR={b['llr']:.1f} {b['rate_before']:.3f}->{b['rate_after']:.3f}")
                rows.append({"run": run.name, "cam": cam, "llr": b["llr"], "wall_s": b["wall_s"], "uptime_s": upt, "before": b["rate_before"], "after": b["rate_after"]})
    out.append("-- boundary anchor spread across runs (median over the cameras that flipped; lower spread = tighter anchor) --")
    sensor_open = {}
    for run in sorted(p for p in bench.iterdir() if (p / "state.jsonl").is_file()):
        for lg in sorted(run.glob("beamng*.log")):
            for line in lg.read_text(errors="replace").splitlines():
                if "Opened camera sensor" in line:
                    sensor_open[run.name] = float(line.split("|", 1)[0]); break
            break
    big = [r for r in rows if r["llr"] >= 15 and r["uptime_s"] is not None]
    anchors = {"uptime_since_launch_s": {}, "since_sensor_open_s": {}, "since_first_row_s": {}}
    for run in sorted({r["run"] for r in big}):
        rs = [r for r in big if r["run"] == run]
        # the dominant boundary: strongest per camera, then the median over cameras
        best = {}
        for r in rs:
            if r["cam"] not in best or r["llr"] > best[r["cam"]]["llr"]:
                best[r["cam"]] = r
        sel = [r for r in best.values() if r["llr"] >= 40] or list(best.values())
        med = lambda v: sorted(v)[len(v) // 2]  # noqa: E731
        up = med([r["uptime_s"] for r in sel])
        anchors["uptime_since_launch_s"][run] = up
        anchors["since_first_row_s"][run] = med([r["wall_s"] for r in sel])
        if run in sensor_open:
            anchors["since_sensor_open_s"][run] = up - sensor_open[run]
    for name, d in anchors.items():
        if d:
            out.append(f"{name}: {', '.join(f'{k}={v:.0f}' for k, v in d.items())}  spread(max-min)={max(d.values()) - min(d.values()):.0f}")
    return rows


def null(out: list[str]) -> None:
    out.append("== 2. no-change null for the split threshold (iid Bernoulli, 200 trials each) ==")
    for n, p in ((5569, 0.174), (3014, 0.032), (5397, 0.079)):
        v = sorted(sf.null_max_llr(n, p, 200, seed=1))
        out.append(f"n={n} p={p}: max-LLR p50={v[100]:.1f} p99={v[198]:.1f} max={v[-1]:.1f}  (threshold {sf.DEFAULT_MIN_LLR})")


def synth_match(bench: Path, out: list[str]) -> None:
    out.append("== 3. constant source period vs regime B (1cam rows before the boundary), read at the real sim_t ==")
    st = bench / "1cam" / "state.jsonl"
    stamps = sf.load_stamps(st, "main")
    rep = sf.analyze(stamps, "main")
    if not rep.boundaries:
        out.append("no boundary found; skipped")
        return
    b = max(rep.boundaries, key=lambda x: x["llr"])
    seg = stamps[: b["stamp_index"]]
    times = [s.sim_t for s in seg]
    obs = sf.alternation(sf.stale_flags(sf.classify(seg)))
    n_stale = sum(1 for c in sf.classify(seg) if c == sf.STALE) / len(seg)
    out.append(f"observed B: rows={len(seg)} stale={n_stale:.3f} P(stale|fresh)={obs['p_stale_after_fresh']:.3f} P(stale|stale)={obs['p_stale_after_stale']:.3f} isolated={obs['isolated_stale_share']:.3f}")
    best = None
    for p in [0.12 + 0.01 * k for k in range(0, 17)]:
        rates, pf, ps = [], [], []
        for seed in range(20):
            fl = sf.stale_flags(sf.classify(sf.synth_on_times(times, p, seed)))
            alt = sf.alternation(fl)
            rates.append(sum(f for f in fl if f is not None) / len(fl))
            pf.append(alt["p_stale_after_fresh"]); ps.append(alt["p_stale_after_stale"])
        m = lambda v: sum(v) / len(v)  # noqa: E731
        dist = abs(m(rates) - n_stale) + abs(m(pf) - obs["p_stale_after_fresh"]) + abs(m(ps) - obs["p_stale_after_stale"])
        out.append(f"P={p:.2f}s synth(20 seeds): stale={m(rates):.3f} P(s|f)={m(pf):.3f} P(s|s)={m(ps):.3f}  L1 distance to observed={dist:.3f}")
        if best is None or dist < best[0]:
            best = (dist, p)
    out.append(f"closest constant period: {best[1]:.2f} s (L1 {best[0]:.3f}); a small distance means a constant period reproduces the regime's rate and run structure, nothing more")


def coherence(bench: Path, out: list[str]) -> None:
    out.append("== 4. do color/depth/semantic repeat together (1cam main vs main_depth/main_sem)? ==")
    st = bench / "1cam" / "state.jsonl"
    by_idx = {}
    for c in ("main", "main_depth", "main_sem"):
        stamps = sf.load_stamps(st, c)
        by_idx[c] = dict(zip((x.idx for x in stamps), sf.classify(stamps)))
    common = sorted(set.intersection(*(set(v) for v in by_idx.values())))
    out.append(f"rows with all three cameras: {len(common)} (main {len(by_idx['main'])}, depth {len(by_idx['main_depth'])}, sem {len(by_idx['main_sem'])})")
    for other in ("main_depth", "main_sem"):
        both = sum(1 for i in common if by_idx["main"][i] == sf.STALE and by_idx[other][i] == sf.STALE)
        only_c = sum(1 for i in common if by_idx["main"][i] == sf.STALE and by_idx[other][i] != sf.STALE)
        only_o = sum(1 for i in common if by_idx["main"][i] != sf.STALE and by_idx[other][i] == sf.STALE)
        out.append(f"main vs {other}: both stale={both} main-only={only_c} {other}-only={only_o}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="dir holding <run>/state.jsonl (+ resources_*.csv)")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    bench = Path(a.bench)
    out: list[str] = []
    scan(bench, out)
    null(out)
    if (bench / "1cam" / "state.jsonl").is_file():
        synth_match(bench, out)
        coherence(bench, out)
    print("\n".join(out))
    if a.out:
        Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
