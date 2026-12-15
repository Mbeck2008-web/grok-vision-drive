import json,sys
def f(x,n=3): return "n/a" if x is None else f"{x:.{n}f}"
def ci(s,n=3): return f"{f(s['point'],n)} [{f(s['ci'][0],n)}, {f(s['ci'][1],n)}]"
def table(path):
    d=json.load(open(path)); out=[]
    out.append(f"path={d['path']} slots={d['boot']['B'] and len(d['slots'])} L={d['plan']['L']} eff_blocks={d['plan']['eff_blocks']} verdict={d['verdict']}")
    out.append("| row | scope | n slots | blocks | edge err (Sobel, per px) | SSIM | hole (share of G) | judged |")
    out.append("|---|---|---|---|---|---|---|---|")
    order=[k for k in ("gt_valid_drawn","gt_valid","gt_valid_x_baseline_observed") if k in d["rows"]]
    for rk in order:
        gl = "GATED" if d["rows"][rk]["gated"] else ("REPORT-ONLY (layer-1 image)" if (rk=="gt_valid" and d["path"]=="far") else "REPORTED, NOT gated")
        for sc in ("pooled","pillarL","main"):
            s=d["rows"][rk]["summary"][sc]
            out.append(f"| {rk} ({gl}) | {sc}{'' if sc=='pooled' else ' (secondary)'} | {s['n_slots']} | {s['eff_blocks']} (L={s['block_slots']}) | {ci(s['edge'],2)} | {ci(s['ssim'])} | {ci(s['hole'],4)} | {'yes' if s['judged'] else 'NOT JUDGED: '+str(s['not_judged_reason'])} |")
    for rk in order:
        out.append(f"diagnostic means over frames [{rk}]: "+", ".join(f"{k}={f(v,4)}" for k,v in sorted(d['rows'][rk]['diagnostic_frame_means'].items())))
    L=d["latency"]; out.append(f"latency (main, per-tick render wall): median {f(L.get('median_s'),2)} s, p90 {f(L.get('p90_s'),2)} s, load1 start/end {L.get('load_start')}/{L.get('load_end')}, quiet(<=6)={L.get('quiet')}")
    return "\n".join(out)
for p in sys.argv[1:]: print(table(p)); print()
