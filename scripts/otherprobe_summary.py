#!/usr/bin/env python3
"""PROBE-ONLY (gvd/swarm2-otherprobe): per-block mean/p95/n of other_s sub-blocks, per cam count.

    otherprobe_summary.py [--json OUT.json] [--skip N] [--min-growth-ms 0.5] LABEL=ticks.jsonl [LABEL=ticks.jsonl ...]

LABELs are cam counts in ascending order, e.g. 1cam=... 4cam=... 8cam=.... Only ticks that carry ``ob_*``
fields (full ticks that reached the sleep) are used; the first --skip (default 3) are dropped as warm-up.
One tick whose other_s is >= 1 s (respawn / level load) is counted but also reported separately: "mean_x"
is the mean without ticks whose other_s >= 1 s.

Prints, per leg: n, loop dt, other_s, Historian's "unattributed" (other_s - signals_s - label_s, the
number RANKING.md item 3 chased), the sum check (other_s - sum of blocks = ob_resid_s), GC, CPU vs wall.
Then every block in execution order with mean/p95 per leg, and names the FIRST block (in execution order)
whose mean grows by >= --min-growth-ms from the smallest to the largest cam count.
"""
import argparse, json, statistics as S, sys
from pathlib import Path

SPECIAL = {"ob_sum_s", "ob_cpu_s", "ob_gc_s", "ob_gc_loop_s", "ob_gc_n", "ob_gc_g2", "ob_resid_s", "ob_tlstart_s",
           "ob_gil_n", "ob_gil_mean_s", "ob_gil_max_s"}


def pct(v, q):
    v = sorted(v)
    return v[int(q * (len(v) - 1))] if v else float("nan")


def load(path, skip):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "ob_sum_s" in r]
    return rows[skip:]


def stat(rows, key):
    v = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    return {"mean": S.mean(v) if v else float("nan"), "p50": S.median(v) if v else float("nan"),
            "p95": pct(v, 0.95), "max": max(v) if v else float("nan"), "n": len(v)}


def ms(x):
    return f"{1000.0 * x:8.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("legs", nargs="+")
    ap.add_argument("--json")
    ap.add_argument("--skip", type=int, default=3)
    ap.add_argument("--min-growth-ms", type=float, default=0.5)
    a = ap.parse_args()
    legs = {}
    for item in a.legs:
        label, _, path = item.partition("=")
        legs[label] = load(path, a.skip)
    out = {"legs": {}, "blocks": {}}
    order: list[str] = []
    for label, rows in legs.items():
        for r in rows[:50]:
            for k in r:
                if k.startswith("ob_") and k.endswith("_s") and k not in SPECIAL and k not in order:
                    order.append(k)
    for label, rows in legs.items():
        calm = [r for r in rows if r["other_s"] < 1.0]
        for r in rows:
            r["_unattr"] = r["other_s"] - float(r.get("ob_signals_s", 0.0)) - float(r.get("ob_label_s", 0.0))
            r["_wait"] = float(r["ob_sum_s"]) - float(r["ob_cpu_s"])
        d = {"n": len(rows), "n_other_ge_1s": len(rows) - len(calm)}
        for k in ("dt", "other_s", "_unattr", "ob_sum_s", "ob_resid_s", "ob_cpu_s", "_wait", "ob_gc_s", "ob_gc_loop_s",
                  "ob_gc_n", "ob_gc_g2", "ob_tlstart_s", "ob_gil_mean_s", "ob_gil_max_s"):
            if any(k in r for r in rows):
                d[k] = stat(rows, k)
                d[k + "_x"] = stat(calm, k)
        out["legs"][label] = d
    labels = list(legs)
    print("== legs (ms; _x = without ticks whose other_s >= 1 s)")
    print(f"{'leg':8} {'n':>6} {'dt':>9} {'other_s':>9} {'other_x':>9} {'unattr_x':>9} {'resid mean':>10} {'resid max':>9} {'cpu_x':>8} {'wait_x':>8} {'gc_x':>8}")
    for label in labels:
        d = out["legs"][label]
        if d["n"] == 0:
            print(f"{label:8} no ob_* ticks"); continue
        print(f"{label:8} {d['n']:6d} {ms(d['dt']['mean'])} {ms(d['other_s']['mean'])} {ms(d['other_s_x']['mean'])} {ms(d['_unattr_x']['mean'])}"
              f" {ms(d['ob_resid_s']['mean']):>10} {ms(d['ob_resid_s']['max']):>9} {ms(d['ob_cpu_s_x']['mean'])} {ms(d['_wait_x']['mean'])} {ms(d['ob_gc_s_x']['mean'])}")
    print("\n== per block, mean / p95 ms per leg (execution order; x = without other_s >= 1 s ticks); n = ticks with the block")
    head = "".join(f"{lab + ' mean_x':>13}{lab + ' p95_x':>12}{lab + ' n':>8}" for lab in labels)
    print(f"{'block':28}{head}  growth_ms")
    grows = []
    for k in order:
        cells = []
        means = []
        for label in labels:
            rows = [r for r in legs[label] if r["other_s"] < 1.0]
            st = stat(rows, k)
            out["blocks"].setdefault(k, {})[label] = st
            means.append(st["mean"] if st["n"] else 0.0)
            cells.append(f"{ms(st['mean']):>13}{ms(st['p95']):>12}{st['n']:8d}")
        growth = (means[-1] - means[0]) if len(means) > 1 else 0.0
        grows.append((k, growth))
        print(f"{k[3:-2]:28}{''.join(cells)}  {1000.0 * growth:8.3f}")
    first = next((k for k, g in grows if 1000.0 * g >= a.min_growth_ms), None)
    top = sorted(grows, key=lambda kg: -kg[1])[:5]
    out["first_growing_block"] = first
    out["top_growth"] = [(k, round(1000.0 * g, 3)) for k, g in top]
    print(f"\nFIRST block in execution order growing >= {a.min_growth_ms} ms from {labels[0]} to {labels[-1]}: "
          f"{first[3:-2] if first else 'NONE'}")
    print("top growers (ms):", ", ".join(f"{k[3:-2]}={1000.0 * g:.2f}" for k, g in top))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
