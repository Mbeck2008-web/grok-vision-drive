#!/usr/bin/env python3
"""rv-smear scorer CLI: score a render dir the same way for every candidate, or compare scored candidates to the baseline.

  score   --renders DIR --gt DIR --frozen DIR --out score.json [--exploratory-ticks]
  compare --base base.json --cand NAME=cand.json [--cand ...] --out cmp.json [--order "A',B,B+A',C"] [--main-base m.json --main-cand NAME=m.json]

A render dir is what scripts/rv_smear_render.py writes: render_meta.json + <cam>/t<tick>_{rgb,drawn,obs}.png. GT dir: <cam>/t<tick>_{rgb,valid}.png
(scripts/rv_smear_render.py extract-gt). Frozen dir: docs/specs/rv_smear_score/frozen (sha256-verified). Prereg: docs/specs/rv_smear_score/prereg.md.
Exit codes: 0 judged, 2 bad arguments / wrong tick list / frozen-set integrity error, 3 NOT JUDGED (missing GT or render, empty S).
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
METRICS = ("ssim", "edge", "block8", "flat5", "ssim_l1", "edge_l1", "hole_l1", "hole_any")
PREREG = "docs/specs/rv_smear_score/prereg.md"


def _rgb(p: Path):
    a = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if a is None else cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def _mask(p: Path):
    a = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    return None if a is None else a > 127


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")


def cmd_score(a) -> int:
    rd, out = Path(a.renders), Path(a.out)
    try:
        meta = json.loads((rd / "render_meta.json").read_text())
        cam, ticks = meta["cam"], [int(t) for t in meta["ticks"]]
    except (OSError, KeyError, ValueError) as e:
        print(f"error: unreadable render_meta.json in {rd}: {e}", file=sys.stderr)
        return EXIT_ARGS
    if not a.exploratory_ticks:
        try:
            C.check_ticks(cam, ticks)
        except ValueError as e:
            print(f"error: {e} (pass --exploratory-ticks to score another list; the output is then stamped NOT AC)", file=sys.stderr)
            return EXIT_ARGS
    try:
        frozen = C.load_frozen(a.frozen, cam, ticks)
    except C.FrozenSetError as e:
        print(f"error: frozen set: {e}", file=sys.stderr)
        return EXIT_ARGS
    label = ("NOT AC (non-prereg tick list); " if a.exploratory_ticks else "") + "EXPLORATORY: clip015 is the tuning clip; ONE clip, frame-level CI"
    res = {"cam": cam, "ticks": ticks, "label": label, "prereg": PREREG, "boot": {"B": C.BOOT_B, "seed": C.BOOT_SEED},
           "head": meta.get("head"), "flags": meta.get("flags"), "baseline_sha": meta.get("baseline_sha")}
    frames, problems = [], []
    for t in ticks:
        base = f"t{t:06d}"
        r = _rgb(rd / cam / f"{base}_rgb.png")
        dr, ob = _mask(rd / cam / f"{base}_drawn.png"), _mask(rd / cam / f"{base}_obs.png")
        g, va = _rgb(Path(a.gt) / cam / f"{base}_rgb.png"), _mask(Path(a.gt) / cam / f"{base}_valid.png")
        miss = [n for n, v in (("render", r), ("drawn", dr), ("obs", ob), ("gt_rgb", g), ("gt_valid", va)) if v is None]
        if miss:
            problems.append(f"tick {t}: missing {','.join(miss)}")
            continue
        try:
            m = C.frame_metrics(r, dr, ob, g, va, frozen[t])
        except ValueError as e:
            print(f"error: tick {t}: {e}", file=sys.stderr)
            return EXIT_ARGS
        frames.append({"tick": t, **m})
    if problems or not frames or all(f["n_S"] == 0 for f in frames):
        res["verdict"] = "NOT JUDGED: " + ("; ".join(problems) if problems else "empty frozen set / zero frames")
        _dump(out, res)
        print(res["verdict"], file=sys.stderr)
        return EXIT_NOT_JUDGED
    res["verdict"] = "judged"
    res["frames"] = frames
    res["summary"] = {k: C.summarize_metric(frames, k) for k in METRICS}
    rs = meta.get("render_s") or {}
    vals = [float(rs[str(t)]) for t in ticks if str(t) in rs]
    res["latency"] = {"median_s": float(np.median(vals)) if vals else None, "load_start": meta.get("load_start"), "load_end": meta.get("load_end"),
                      "quiet": None if not vals else bool(meta.get("load_start", 99) <= C.QUIET_LOAD1_MAX and meta.get("load_end", 99) <= C.QUIET_LOAD1_MAX)}
    _dump(out, res)
    s = res["summary"]
    print(f"{cam} n={len(frames)} ssim={s['ssim']['mean']:.4f} edge={s['edge']['mean']:.3f} block8={s['block8']['mean']} "
          f"flat5={s['flat5']['mean']:.4f} hole_l1={s['hole_l1']['mean']:.4f}")
    return EXIT_OK


def _series(j: dict) -> dict:
    fr = j["frames"]
    if any(f[k] is None for f in fr for k in ("edge", "ssim", "hole_l1")):
        raise ValueError("a frame has a None metric (NOT JUDGED frame): cannot be compared")
    return {k: np.array([f[k] for f in fr], np.float64) for k in ("edge", "ssim", "hole_l1", "block8", "flat5") if all(f.get(k) is not None for f in fr)}


def cmd_compare(a) -> int:
    order = [s.strip() for s in a.order.split(",")]
    try:
        base = json.loads(Path(a.base).read_text())
        cands = {}
        for spec in a.cand:
            name, _, path = spec.partition("=")
            cands[name] = json.loads(Path(path).read_text())
        if base.get("verdict") != "judged" or any(c.get("verdict") != "judged" for c in cands.values()):
            raise ValueError("a score file is NOT JUDGED")
        for n, c in cands.items():
            if c["cam"] != base["cam"] or c["ticks"] != base["ticks"]:
                raise ValueError(f"candidate {n}: camera/ticks differ from the baseline (not comparable)")
        bs = _series(base)
        entries = {n: {"frames": _series(c), "latency": c.get("latency")} for n, c in cands.items()}
        for n, e in entries.items():
            e["assessment"] = C.assess(bs, e["frames"], e["latency"])
        row = base["cam"]
        decision = C.pick_winner(entries, order, bs)
    except (OSError, ValueError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    if row != "pillarL":
        decision = {"winner": None, "best_edge": None, "provisional": None, "row": row,
                    "reason": f"{row} is the secondary row: it never decides",
                    "note": f"{row} is the secondary row: it never makes a candidate eligible and never wins; numbers only"}
    else:
        decision = {**decision, "row": row, "note": "primary row (pillarL) decides; main is reported as a flag only"}
    flags = {}
    if a.main_base:
        mb = json.loads(Path(a.main_base).read_text())
        mbs = _series(mb)
        for spec in a.main_cand or []:
            name, _, path = spec.partition("=")
            ms = _series(json.loads(Path(path).read_text()))
            rel = C.rel_improvement_ci(mbs["edge"], ms["edge"])
            flags[name] = {"main_rel_improvement": rel, "main_contradicts": bool(rel["mean"] is not None and rel["mean"] < 0 and rel["ci"][0] < 0)}
    out = {"base_head": base.get("head"), "cam": row, "boot": {"B": C.BOOT_B, "seed": C.BOOT_SEED}, "order": order, "prereg": PREREG,
           "candidates": {n: {"head": cands[n].get("head"), "flags": cands[n].get("flags"), "assessment": e["assessment"],
                              "means": {k: float(v.mean()) for k, v in e["frames"].items()}} for n, e in entries.items()},
           "baseline_means": {k: float(v.mean()) for k, v in bs.items()}, "decision": decision, "main_flags": flags}
    _dump(Path(a.out), out)
    print(json.dumps({"winner": decision["winner"], "provisional": decision.get("provisional"), "reason": decision.get("reason"),
                      "status": {n: e["assessment"]["status"] for n, e in entries.items()}}))
    return EXIT_OK


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--renders", required=True)
    s.add_argument("--gt", required=True)
    s.add_argument("--frozen", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--exploratory-ticks", action="store_true", help="score a tick list other than the preregistered one; output stamped NOT AC")
    c = sub.add_parser("compare")
    c.add_argument("--base", required=True)
    c.add_argument("--cand", action="append", required=True, metavar="NAME=score.json")
    c.add_argument("--out", required=True)
    c.add_argument("--order", default=",".join(C.SIMPLICITY_ORDER))
    c.add_argument("--main-base")
    c.add_argument("--main-cand", action="append", metavar="NAME=score.json")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return EXIT_ARGS if e.code else EXIT_OK
    return cmd_score(a) if a.cmd == "score" else cmd_compare(a)


if __name__ == "__main__":
    raise SystemExit(main())
