#!/usr/bin/env python3
"""rv-smear scorer CLI: score render dirs the same way for every candidate, or compare scored candidates to the baseline.

  score   --render pillarL=DIR --render main=DIR --path layer1|far --gt GTDIR --frozen FROZENDIR --out score.json [--clip clip015|clip000]
  compare --base base.json --cand NAME=cand.json [--cand ...] --order "A',B,B+A',C" --out cmp.json [--clip clip015|clip000]

--clip (default clip015) picks the preregistered frame lists: clip015 = the lists above; clip000 = Breaker C prereg s5 (pillarL 54,
main 54). clip000 score / compare JSONs carry "clip": "clip000"; clip015 output is unchanged. On clip000 compare accepts only the
judged C conditions C1, C2', C1+C2' (GVD ruling on the C amendment, condition 2) and refuses scores not made with --clip clip000.

Render dir = scripts/rv_smear_render.py output (render_meta.json + <cam>/t<tick>_{rgb,drawn,obs}.png). GT dir: <cam>/t<tick>_rgb.png + times.json.
Frozen dir: G_<cam>_t<tick>.png (GT-valid) and BO_<path>_<cam>_t<tick>.png (baseline layer-1 observed), sha256-verified.
Rows: gt_valid = GATED (every GT-valid px, empty = black); gt_valid_x_baseline_observed = REPORTED, NOT gated (GVD ruling 12/15 12:31).
Statistic: ratio of sums pooled over both views, paired circular moving-block bootstrap over time slots (3.0 s, B=2000, seed 20261215).
Exit codes: 0 judged, 2 bad arguments / wrong ticks / frozen-set integrity error, 3 NOT JUDGED (missing GT or render, <10 blocks, too few frames).
Prereg: docs/specs/rv_smear_score/prereg.md + amend1; Breaker's docs/prereg/rv_smear_prereg.md (gvd/rv-smear).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from python.viz import rv_smear_score as C  # noqa: E402

EXIT_OK, EXIT_ARGS, EXIT_NOT_JUDGED = 0, 2, 3
PATHS = ("layer1", "far")
DIAG = ("block8", "flat5", "ssim_all", "edge_all", "hole_any")
PREREG = "docs/specs/rv_smear_score/prereg.md"


def _rgb(p: Path):
    a = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if a is None else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def _mask(p: Path):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return None if a is None else a > 127


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")


def _pool_json(pool: dict, slots, times) -> dict:
    return {**{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in pool.items()}, "slots": list(slots), "times": list(times)}


def _pool_from_json(j: dict) -> dict:
    return {k: (np.asarray(v, np.float64) if k in ("edge_num", "ssim_num", "hole_num", "den_S", "den_G") else v) for k, v in j.items()}


def _scope_stats(pool: dict, plan: dict, views: tuple | None = None) -> dict:
    ok, why = C.judged(pool, plan, views)
    return {"edge": C.stat_ci(pool, "edge", plan), "ssim": C.stat_ci(pool, "ssim", plan), "hole": C.stat_ci(pool, "hole", plan),
            "n_slots": plan["n_slots"], "block_slots": plan["L"], "eff_blocks": plan["eff_blocks"], "judged": ok, "not_judged_reason": None if ok else why}


def cmd_score(a) -> int:
    clip = getattr(a, "clip", C.DEFAULT_CLIP)
    try:
        frames = C.frames_for(clip)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    renders = {}
    for spec in a.render:
        cam, _, d = spec.partition("=")
        if cam not in frames or not d:
            print(f"error: --render wants CAM=DIR with CAM in {sorted(C.FRAMES)}, got {spec!r}", file=sys.stderr)
            return EXIT_ARGS
        renders[cam] = Path(d)
    metas, ticks, smear_meta = {}, {}, {}
    for cam, d in renders.items():
        try:
            m = json.loads((d / "render_meta.json").read_text())
            if m["cam"] != cam or m.get("path") != a.path:
                raise ValueError(f"meta says cam={m['cam']} path={m.get('path')}, expected {cam} / {a.path}")
            ticks[cam] = [int(t) for t in m["ticks"]]
            C.check_ticks(cam, ticks[cam], clip=clip)
        except (OSError, KeyError, ValueError) as e:
            print(f"error: {cam}: {e}", file=sys.stderr)
            return EXIT_ARGS
        metas[cam] = m
        sf = d / "smear_flags.json"
        if sf.exists():
            try:
                smear_meta[cam] = json.loads(sf.read_text())
            except ValueError as e:
                print(f"error: {cam}: unreadable smear_flags.json: {e}", file=sys.stderr)
                return EXIT_ARGS
    try:
        G = {cam: C.load_frozen(a.frozen, cam, ticks[cam], kind="G") for cam in renders}
        BO = {cam: C.load_frozen(a.frozen, cam, ticks[cam], kind="BO_" + a.path) for cam in renders}
        times = {int(k): float(v) for k, v in json.loads((Path(a.gt) / "times.json").read_text()).items()}
    except (C.FrozenSetError, OSError, ValueError) as e:
        print(f"error: frozen set / gt times: {e}", file=sys.stderr)
        return EXIT_ARGS
    res = {"path": a.path, "prereg": PREREG, "boot": {"B": C.BOOT_B, "seed": C.BOOT_SEED, "block_s": C.BLOCK_S},
           "label": "EXPLORATORY: clip015 is the tuning clip; ONE clip, two held-out views, block-bootstrap CI",
           "rows_meta": {C.ROW_GATED: {"gated": True, "what": "every GT-valid px at the held-out view; a px the render leaves empty scores black"},
                         C.ROW_REPORTED: {"gated": False, "what": "GT-valid AND baseline layer-1 observed; reported, NOT gated"}},
           "cams": {c: {"head": m.get("head"), "flags": m.get("flags"), "baseline_sha": m.get("baseline_sha"), "ticks": ticks[c]} for c, m in metas.items()}}
    rows = C.rows_for(a.path)
    gated = C.gated_row(a.path)
    if smear_meta:
        res["smear_flags"] = {cam: {"head": j.get("head"), "smear_flags": j.get("smear_flags"), "preview_args": j.get("preview_args"),
                                   "ticks_checked": j.get("ticks_checked")} for cam, j in smear_meta.items()}
    if clip != C.DEFAULT_CLIP:
        res["clip"] = clip
        if clip == "clip000":
            res["label"] = "clip000 is the JUDGED clip for candidate C (GVD ratification; Breaker C prereg s5); clip015 is tuning-only for C"
    if getattr(a, "hole_bar_pt", None) is not None and float(a.hole_bar_pt) != 1.0:
        res["hole_bar_pt"] = float(a.hole_bar_pt)  # recorded only when it differs from the default 1.0, so default output is unchanged
    if a.path == "far":
        res["rows_meta"] = {
            C.ROW_DRAWN: {"gated": True, "what": "far path GATED (GVD 14:22): every GT-valid px scored on the DRAWN image; a px no layer drew scores black"},
            C.ROW_GATED: {"gated": False, "what": "every GT-valid px, layer-1 image (non-observed px black), layer-1 hole; REPORT-ONLY on the far path"},
            C.ROW_REPORTED: {"gated": False, "what": "GT-valid AND baseline layer-1 observed; reported, NOT gated"}}
    frames = {r: {c: {} for c in renders} for r in rows}
    problems = []
    for cam, d in renders.items():
        for t in ticks[cam]:
            base = f"t{t:06d}"
            r = _rgb(d / cam / f"{base}_rgb.png")
            dr, ob = _mask(d / cam / f"{base}_drawn.png"), _mask(d / cam / f"{base}_obs.png")
            g = _rgb(Path(a.gt) / cam / f"{base}_rgb.png")
            miss = [n for n, v in (("render", r), ("drawn", dr), ("obs", ob), ("gt_rgb", g)) if v is None] + ([] if t in times else ["time"])
            if miss:
                problems.append(f"{cam} tick {t}: missing {','.join(miss)}")
                continue
            for row in rows:
                try:
                    fm = C.frame_metrics(r, dr, ob, g, G[cam][t], C.scored_set(G[cam][t], BO[cam][t], C.ROW_GATED if row == C.ROW_DRAWN else row))
                    if row == C.ROW_DRAWN:
                        fm = C.drawn_view(fm)
                        S_d = C.scored_set(G[cam][t], BO[cam][t], C.ROW_GATED)
                        r_drawn = C._black(r, dr.astype(bool) | ob.astype(bool))  # drawn image: only px no layer drew are black
                        fm["block8"], fm["flat5"] = C.block8_score(r_drawn, g, S_d), C.flat5_share(r_drawn, g, S_d)
                    frames[row][cam][t] = fm
                except ValueError as e:
                    print(f"error: {cam} tick {t}: {e}", file=sys.stderr)
                    return EXIT_ARGS
    if problems:
        res["verdict"] = "NOT JUDGED: " + "; ".join(problems[:6]) + (f" (+{len(problems) - 6} more)" if len(problems) > 6 else "")
        _dump(Path(a.out), res)
        print(res["verdict"], file=sys.stderr)
        return EXIT_NOT_JUDGED
    slots = sorted({t for c in renders for t in ticks[c]})
    res["slots"] = slots
    res["times"] = [times[t] for t in slots]
    plan = C.make_plan(res["times"])
    res["plan"] = {k: v for k, v in plan.items() if k != "idx"}
    res["rows"] = {}
    for row in rows:
        scopes = {"pooled": (slots, list(renders))}
        scopes.update({c: (ticks[c], [c]) for c in renders})
        pools, summ = {}, {}
        for name, (sl, cams) in scopes.items():
            tm = [times[t] for t in sl]
            pool = C.build_pool(frames[row], sl, cams)
            pools[name] = _pool_json(pool, sl, tm)
            summ[name] = _scope_stats(pool, plan if name == "pooled" else C.make_plan(tm), None if name == "pooled" else (name,))
        diag = {}
        for k in DIAG:
            vals = [f[k] for c in renders for f in frames[row][c].values() if f.get(k) is not None]
            diag[k] = float(np.mean(vals)) if vals else None
        res["rows"][row] = {"gated": row == gated, "frames": {c: [{"tick": t, **frames[row][c][t]} for t in ticks[c]] for c in renders},
                            "pools": pools, "summary": summ, "diagnostic_frame_means": diag}
    lat_cam = "main" if "main" in metas else next(iter(metas))
    rs = metas[lat_cam].get("render_s") or {}
    vals = [float(rs[str(t)]) for t in ticks[lat_cam] if str(t) in rs]
    res["latency"] = {"cam": lat_cam, "median_s": float(np.median(vals)) if vals else None, "p90_s": float(np.percentile(vals, 90)) if vals else None,
                      "load_start": metas[lat_cam].get("load_start"), "load_end": metas[lat_cam].get("load_end"),
                      "quiet": None if not vals else bool(metas[lat_cam].get("load_start", 99) <= C.QUIET_LOAD1_MAX and metas[lat_cam].get("load_end", 99) <= C.QUIET_LOAD1_MAX)}
    pooled = res["rows"][gated]["summary"]["pooled"]
    res["verdict"] = "judged" if pooled["judged"] else "NOT JUDGED: " + pooled["not_judged_reason"] + " (numbers below are raw, no verdict)"
    _dump(Path(a.out), res)
    s = res["rows"][gated]["summary"]["pooled"]
    print(f"{a.path} gated[{gated}] pooled: edge={s['edge']['point']:.3f} ci={s['edge']['ci']} ssim={s['ssim']['point']:.4f} hole={s['hole']['point']:.4f} "
          f"eff_blocks={s['eff_blocks']} -> {res['verdict'].split(':')[0]}")
    return EXIT_OK if pooled["judged"] else EXIT_NOT_JUDGED


def _load_pools(j: dict, row: str) -> dict:
    return {k: _pool_from_json(v) for k, v in j["rows"][row]["pools"].items()}


# clip000 C arm label -> required (smear_ellipse, smear_softz); A'/B flags must be off on every C arm and on the baseline
ARM_FLAGS = {"C1": (True, False), "C2'": (False, True), "C1+C2'": (True, True)}


def check_arm_flags(label: str, score: dict, arm) -> None:
    """clip000: the render metadata recorded by score (smear_flags.json of each render dir) must match the arm label."""
    meta = score.get("smear_flags")
    if not meta:
        if arm is None:
            return  # baseline rendered before smear_flags.json existed (legacy): accepted, nothing to check
        raise ValueError(f"{label}: no render flag metadata (smear_flags.json) recorded in the score; clip000 C arms need it")
    want = (False, False) if arm is None else ARM_FLAGS[arm]
    missing = sorted(set(score.get("cams", {})) - set(meta))
    if missing:
        raise ValueError(f"{label}: render flag metadata missing for camera(s) {missing}")
    for cam, j in sorted(meta.items()):
        f = j.get("smear_flags") or {}
        got = (bool(f.get("smear_ellipse", False)), bool(f.get("smear_softz", False)))
        if got != want:
            raise ValueError(f"{label} {cam}: render flags ellipse/softz = {got}, label requires {want}")
        if f.get("smear_cap_px") is not None or f.get("smear_edge") is not None:
            raise ValueError(f"{label} {cam}: A'/B smear flags active in a clip000 C comparison: {f}")
        if not j.get("ticks_checked"):
            raise ValueError(f"{label} {cam}: render flag metadata has no checked ticks")


def cmd_compare(a) -> int:
    clip = getattr(a, "clip", C.DEFAULT_CLIP)
    hb = getattr(a, "hole_bar_pt", None)
    hole_bar_pt = 1.0 if hb is None else float(hb)
    order = [s.strip() for s in a.order.split(",")]
    if clip != C.DEFAULT_CLIP and a.order == ",".join(C.SIMPLICITY_ORDER) and C.CLIP_CONDITIONS.get(clip) is not None:
        # clip000: the judged C conditions are the candidates; no simplicity order among them is preregistered, so the default
        # --order lists them in ruling order and an exact E tie between two of them keeps the lowest-E one (see handoff risk)
        order = list(C.CLIP_CONDITIONS[clip])
    try:
        C.frames_for(clip)
        base = json.loads(Path(a.base).read_text())
        cands = {}
        for spec in a.cand:
            name, _, path = spec.partition("=")
            cands[name] = json.loads(Path(path).read_text())
        for what, j in [("baseline", base), *[(f"candidate {n}", c) for n, c in cands.items()]]:
            if j.get("clip", C.DEFAULT_CLIP) != clip:
                raise ValueError(f"{what} score was made for {j.get('clip', C.DEFAULT_CLIP)}, not {clip} (pass the matching --clip)")
        for what, j in [("baseline", base), *[(f"candidate {n}", c) for n, c in cands.items()]]:
            if "hole_bar_pt" in j and float(j["hole_bar_pt"]) != hole_bar_pt:
                raise ValueError(f"{what} score records --hole-bar-pt {j.get('hole_bar_pt')}, compare uses {hole_bar_pt}")
        sizes = {}
        for spec in getattr(a, "diff_lines", None) or []:
            nm, _, v = spec.partition("=")
            if not nm or not v.isdigit():
                raise ValueError(f"--diff-lines wants NAME=N (non-negative integer changed non-test lines), got {spec!r}")
            sizes[nm] = int(v)
        unknown = [n for n in sizes if n not in cands]
        if unknown:
            raise ValueError(f"--diff-lines names no compared candidate: {unknown}")
        allowed = C.CLIP_CONDITIONS.get(clip)
        if allowed is not None:
            bad = [n for n in cands if n not in allowed]
            if bad:
                raise ValueError(f"{clip} judged conditions are exactly {', '.join(allowed)}; not judged: {', '.join(bad)}")
        if clip == "clip000":
            check_arm_flags("baseline", base, None)
            for n, c in cands.items():
                check_arm_flags(n, c, n)
        if base.get("verdict") != "judged" or any(c.get("verdict") != "judged" for c in cands.values()):
            raise ValueError("a score file is NOT JUDGED")
        for n, c in cands.items():
            if c["slots"] != base["slots"] or c["times"] != base["times"] or c["path"] != base["path"]:
                raise ValueError(f"candidate {n}: path / slots differ from the baseline (not comparable)")
        plan = C.make_plan(base["times"])
        out_rows = {}
        decision = None
        rows = C.rows_for(base["path"])
        gated = C.gated_row(base["path"])
        for row in rows:
            bp = _load_pools(base, row)
            entries = {}
            for n, c in cands.items():
                cp = _load_pools(c, row)
                entries[n] = {"pool": cp["pooled"], "assessment": C.assess(bp["pooled"], cp["pooled"], plan, c.get("latency"),
                                                                            hole_bar=hole_bar_pt / 100.0)}
            views = {}
            for cam in (k for k in bp if k != "pooled"):
                vplan = C.make_plan(bp[cam]["times"])
                views[cam] = {n: {"edge_rel_improvement": C.rel_improvement(bp[cam], _load_pools(cands[n], row)[cam], "edge", vplan),
                                  "eff_blocks": vplan["eff_blocks"]} for n in cands}
                for n in cands:
                    r = views[cam][n]["edge_rel_improvement"]
                    views[cam][n]["contradicts"] = bool(r["point"] is not None and r["point"] < 0 and r["ci"][0] is not None and r["ci"][0] < 0)
            out_rows[row] = {"gated": row == gated, "candidates": {n: {"assessment": e["assessment"]} for n, e in entries.items()}, "views": views,
                             "baseline": {k: C.stat_ci(bp["pooled"], k, plan) for k in ("edge", "ssim", "hole")}}
            if row == gated:
                if clip == "clip000":
                    decision = C.pick_winner_smaller_diff(entries, plan, sizes)
                else:
                    if sizes:
                        raise ValueError("--diff-lines applies to the clip000 post-hoc tie rule only")
                    decision = C.pick_winner(entries, order, plan)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    out = {"path": base["path"], "base_heads": {c: v["head"] for c, v in base["cams"].items()}, "order": order, "prereg": PREREG,
           "boot": base["boot"], "plan": {k: v for k, v in plan.items() if k != "idx"}, "rows": out_rows,
           "decision": {**decision, "row": gated, "note": f"decided on the GATED row ({gated}) only; the other rows are reported, NOT gated"}}
    if clip != C.DEFAULT_CLIP:
        out["clip"] = clip
    if hb is not None and hole_bar_pt != 1.0:
        out["hole_bar_pt"] = hole_bar_pt
    if clip == "clip000":
        out["diff_lines"] = sizes
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"winner": decision["winner"], "provisional": decision.get("provisional"), "reason": decision["reason"],
                      "status": {n: out_rows[gated]["candidates"][n]["assessment"]["status"] for n in cands}}))
    return EXIT_OK


def _hole_bar(v: str) -> float:
    import math
    try:
        x = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"--hole-bar-pt wants a number, got {v!r}")
    if not math.isfinite(x) or x < 0:
        raise argparse.ArgumentTypeError(f"--hole-bar-pt must be a finite number >= 0, got {v!r}")
    return x


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--render", action="append", required=True, metavar="CAM=DIR")
    s.add_argument("--path", choices=PATHS, required=True)
    s.add_argument("--gt", required=True)
    s.add_argument("--frozen", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--clip", default=C.DEFAULT_CLIP, choices=sorted(C.CLIP_FRAMES), help="preregistered frame lists (default clip015)")
    s.add_argument("--hole-bar-pt", type=_hole_bar, default=None, help="hole-delta bar in percentage points, recorded on the score (default 1.0)")
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--cand", action="append", required=True, metavar="NAME=score.json")
    c.add_argument("--out", required=True)
    c.add_argument("--order", default=",".join(C.SIMPLICITY_ORDER))
    c.add_argument("--clip", default=C.DEFAULT_CLIP, choices=sorted(C.CLIP_FRAMES), help="clip the scores were made for (default clip015)")
    c.add_argument("--hole-bar-pt", type=_hole_bar, default=None,
                   help="hole-delta CI upper bound bar in percentage points (default 1.0; C judging on clip000 uses 0.0)")
    c.add_argument("--diff-lines", action="append", default=[], metavar="NAME=N",
                   help="clip000 post-hoc tie rule: changed non-test lines of candidate NAME (smaller wins a tie within noise)")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_ARGS if e.code else EXIT_OK
    return cmd_score(a) if a.cmd == "score" else cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
