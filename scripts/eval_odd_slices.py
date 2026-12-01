#!/usr/bin/env python3
"""ODD-sliced shadow report (report-only): the 8 m lane score per tunnel/deck, traffic, curve, straight.

    py -3 scripts/eval_odd_slices.py <GVD_DATA_DIR>/logs/shadow_<stamp>.jsonl --json odd.json --md odd.md
    py -3 scripts/eval_odd_slices.py <clip dir with state.jsonl>              --json odd.json

Built on ``python.debug.shadow_summary`` (log loading, refusals, the respawn / settle /
impact / scene masks) and ``lane_targets.score_centers`` (the same rms / bias / r as
``shadow_report.py``). Offline and CPU only; nothing on the live path imports it.

Frame-age gate: a tick whose ``frame_age_s`` is missing, not a number, NaN/inf, negative,
or stale by ``frame_gate.frame_is_stale`` at ``DEFAULT_MAX_FRAME_AGE_MS`` (300 ms; exactly
300 ms passes) is excluded and counted by reason, never scored. A log with no tick that
passes the gate reports ``no_valid_frames`` with null metrics, never a number.

Per tick, in order: excluded_age -> masked -> no_pred -> no_gt -> scored. Each tick also
gets exactly one slice (``SLICES``) from logged fields only; see ``SLICE_RULES``. A
missing signal makes the slice ``unknown``; it is counted, not guessed. Every threshold
here is (proposed). Exit 0 when scored, 2 otherwise. No pass bar: UNPROVEN.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.debug import shadow_summary  # noqa: E402
from python.debug.lane_targets import score_centers  # noqa: E402
from python.runtime.frame_gate import DEFAULT_MAX_FRAME_AGE_MS, frame_is_stale  # noqa: E402

MAX_FRAME_AGE_MS = DEFAULT_MAX_FRAME_AGE_MS
MIN_N = 30                    # (proposed) scored ticks below this: too_few, do not rank the slice
CURVE_KAPPA = 1.0 / 250.0     # (proposed) |yaw_rate| / speed at or above this (radius <= 250 m): curve
MIN_SPEED_MPS = 3.0           # (proposed) below this, curvature from yaw rate is not read: unknown
MAX_DT_S = 0.5                # (proposed) yaw_rad difference only across ticks this close
OVERHEAD_MAX_M = 10.0         # (proposed) structure this close overhead: tunnel / under a deck
TRAFFIC_AHEAD_M = 40.0        # (proposed) a car 0 < ahead <= this ...
TRAFFIC_LAT_M = 5.5           # (proposed) ... and |lateral| <= this (ego lane + one each side)

AXES = ("tunnel_deck", "traffic_cut_in", "curve")
SLICES = ("tunnel_deck", "traffic_cut_in", "curve", "straight", "unknown")
COUNTS = ("excluded_age", "masked", "no_pred", "no_gt", "scored")
SLICE_RULES = {
    "tunnel_deck": "row odd_tunnel_deck (bool), else overhead_m finite >= 0: <= 10 m yes, > 10 m no; else unknown (proposed)",
    "traffic_cut_in": "row traffic list (collector format) with ego pos+dir: a car 0 < ahead <= 40 m and |lat| <= 5.5 m yes; "
                      "[] or no such car no; traffic null/absent, no ego pos/dir, or an unreadable car pos unknown (proposed)",
    "curve": "kappa = |yaw_rate| / speed_mps with speed >= 3 m/s; yaw_rate logged, else wrapped d(yaw_rad)/d(wall) vs the "
             "previous tick with 0 < dt <= 0.5 s; kappa >= 1/250 m^-1 yes, else no; missing pieces unknown (proposed)",
    "straight": "all three axes no",
    "unknown": "an axis is unknown before any axis is yes (priority tunnel_deck > traffic_cut_in > curve)",
}
COVERAGE_FIELDS = ("frame_age_s", "model_lane_x", "gt_lane_x", "yaw_rad", "yaw_rate", "speed_mps", "pos", "dir",
                   "traffic", "odd_tunnel_deck", "overhead_m")
# Recording (collector clip) rows: state.jsonl, re-keyed to drive-log names; these pass through when present.
PASS_KEYS = ("frame_age_s", "model_lane_x", "gt_lane_x", "gt_origin", "mask", "scene_state", "odd_tunnel_deck",
             "overhead_m", "engaged", "cmd_reason", "cmd_applied", "steer_cmd", "throttle", "brake")


def _fin(v: Any) -> float | None:
    """A finite int/float; bools and strings are not numbers here (stricter than shadow_summary._num)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    out = float(v)
    return out if math.isfinite(out) else None


def _vec2(v: Any) -> tuple[float, float] | None:
    if not isinstance(v, (list, tuple)) or len(v) < 2:
        return None
    x, y = _fin(v[0]), _fin(v[1])
    return None if x is None or y is None else (x, y)


def age_exclusion(v: Any) -> str | None:
    """None when the frame may be scored, else the reason it is excluded."""
    if v is None:
        return "missing"
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return "not_a_number"
    if not frame_is_stale(float(v), MAX_FRAME_AGE_MS):
        return None
    if not math.isfinite(float(v)):
        return "non_finite"
    return "negative" if v < 0 else "stale"


def _tunnel(row: dict) -> str:
    flag = row.get("odd_tunnel_deck")
    if isinstance(flag, bool):
        return "yes" if flag else "no"
    oh = _fin(row.get("overhead_m"))
    if oh is None or oh < 0.0:
        return "unknown"
    return "yes" if oh <= OVERHEAD_MAX_M else "no"


def _traffic(row: dict) -> str:
    cars = row.get("traffic")
    if not isinstance(cars, list):
        return "unknown"
    if not cars:
        return "no"
    pos, d = _vec2(row.get("pos")), _vec2(row.get("dir"))
    norm = math.hypot(*d) if d is not None else 0.0
    if pos is None or norm <= 0.0:
        return "unknown"
    fx, fy = d[0] / norm, d[1] / norm
    unreadable = False
    for car in cars:
        cp = _vec2(car.get("pos")) if isinstance(car, dict) else None
        if cp is None:
            unreadable = True
            continue
        dx, dy = cp[0] - pos[0], cp[1] - pos[1]
        ahead = dx * fx + dy * fy
        lat = abs(-dx * fy + dy * fx)
        if 0.0 < ahead <= TRAFFIC_AHEAD_M and lat <= TRAFFIC_LAT_M:
            return "yes"
    return "unknown" if unreadable else "no"


def _yaw_rate(row: dict, prev: dict | None) -> float | None:
    logged = _fin(row.get("yaw_rate"))
    if logged is not None:
        return logged
    if prev is None:
        return None
    y1, y0 = _fin(row.get("yaw_rad")), _fin(prev.get("yaw_rad"))
    t1, t0 = _fin(row.get("wall")), _fin(prev.get("wall"))
    if None in (y1, y0, t1, t0):
        return None
    dt = t1 - t0
    if not 0.0 < dt <= MAX_DT_S:
        return None
    return ((y1 - y0 + math.pi) % (2.0 * math.pi) - math.pi) / dt


def _curve(row: dict, prev: dict | None) -> str:
    yr, v = _yaw_rate(row, prev), _fin(row.get("speed_mps"))
    if yr is None or v is None or v < MIN_SPEED_MPS:
        return "unknown"
    return "yes" if abs(yr) / v >= CURVE_KAPPA else "no"


def axis_labels(ticks: list[dict]) -> list[dict[str, str]]:
    """Per tick ``{axis: yes|no|unknown}``. ``ticks`` must be in time order (yaw_rad differences)."""
    out = []
    prev = None
    for row in ticks:
        out.append({"tunnel_deck": _tunnel(row), "traffic_cut_in": _traffic(row), "curve": _curve(row, prev)})
        prev = row
    return out


def slice_of(labels: dict[str, str]) -> str:
    for axis in AXES:
        if labels[axis] == "yes":
            return axis
        if labels[axis] != "no":
            return "unknown"
    return "straight"


def _sort_key(row: dict) -> tuple:
    w, f = _fin(row.get("wall")), _fin(row.get("frame_id"))
    return (w is None, w if w is not None else 0.0, f is None, f if f is not None else 0.0,
            json.dumps(row, sort_keys=True, default=repr))


def _bucket() -> dict:
    return {"counts": dict.fromkeys(COUNTS, 0), "age": {}, "pred": [], "truth": [], "ages": []}


def _metrics(b: dict) -> dict | None:
    if not b["pred"]:
        return None
    s = score_centers(b["pred"], b["truth"])
    err = sorted(abs(a - g) for a, g in zip(b["pred"], b["truth"]))
    ages = sorted(b["ages"])
    return {
        "n": s["n"], "rms": s["rms"], "bias": s["bias"], "r": s["r"], "rms_mean": s["rms_mean"],
        "abs_err_median": shadow_summary._q(err, 0.5), "abs_err_p90": shadow_summary._q(err, 0.9), "abs_err_max": err[-1],
        "frame_age_s_median": shadow_summary._median(ages), "frame_age_s_max": ages[-1],
    }


def _finish(b: dict, ok: bool, why: str) -> dict:
    c = b["counts"]
    m = _metrics(b) if ok else None
    return {
        "n_frames": sum(c.values()), **c,
        "excluded_age_by_reason": dict(sorted(b["age"].items())),
        "too_few": c["scored"] < MIN_N,
        "metrics": m,
        "metrics_reason": None if m is not None else (why if not ok else "no scored frames in this slice"),
    }


def evaluate(
    rows: Iterable[dict],
    *,
    is_descendant: Callable[[Any], bool | None] | None = None,
    bad_lines: Iterable[int] = (),
    last_line: int = 0,
    source_kind: str = "drive_log",
) -> dict:
    rows = [r for r in rows if isinstance(r, dict)]
    header = rows[0] if rows and rows[0].get("header") is True else None
    ticks = sorted(rows[1:] if header is not None else rows, key=_sort_key)
    check = is_descendant if is_descendant is not None else shadow_summary.git_is_descendant
    bad = sorted(int(n) for n in bad_lines)
    refused = shadow_summary.refusals(header, ticks, check)
    mid = [n for n in bad if n != int(last_line)]
    if mid:
        refused.append(f"unreadable line(s) mid-file: {', '.join(str(n) for n in mid[:10])}")

    masks = shadow_summary._row_masks(ticks)
    labels = axis_labels(ticks)
    overall = _bucket()
    per = {s: _bucket() for s in SLICES}
    axes = {a: {"counts": {"yes": 0, "no": 0, "unknown": 0}, "yes": _bucket(), "no": _bucket()} for a in AXES}
    for row, mask, lab in zip(ticks, masks, labels):
        why = age_exclusion(row.get("frame_age_s"))
        if why is not None:
            cat = "excluded_age"
        elif mask:
            cat = "masked"
        elif _fin(row.get("model_lane_x")) is None:
            cat = "no_pred"
        elif _fin(row.get("gt_lane_x")) is None:
            cat = "no_gt"
        else:
            cat = "scored"
        targets = [overall, per[slice_of(lab)]]
        for a in AXES:
            axes[a]["counts"][lab[a]] += 1
            if lab[a] in ("yes", "no"):
                targets.append(axes[a][lab[a]])
        for b in targets:
            b["counts"][cat] += 1
            if why is not None:
                b["age"][why] = b["age"].get(why, 0) + 1
            if cat == "scored":
                b["pred"].append(float(row["model_lane_x"]))
                b["truth"].append(float(row["gt_lane_x"]))
                b["ages"].append(float(row["frame_age_s"]))

    oc = overall["counts"]
    valid = len(ticks) - oc["excluded_age"]
    reasons: list[str] = []
    status = ""
    if not ticks:
        status = "no_valid_frames"
        reasons.append("no tick rows")
    elif valid == 0:
        status = "no_valid_frames"
        by = ", ".join(f"{k} {v}" for k, v in sorted(overall["age"].items()))
        reasons.append(f"no frame passed the {MAX_FRAME_AGE_MS:g} ms frame-age gate: {oc['excluded_age']} of "
                       f"{len(ticks)} excluded ({by})")
    reasons += [f"refused: {r}" for r in refused]
    if not status:
        if refused:
            status = "refused"
        elif oc["scored"] == 0:
            status = "no_scored_frames"
            reasons.append("no scored frames: every valid frame masked, or without prediction / paint GT")
        else:
            status = "scored"
    ok = status == "scored"
    why_null = "; ".join(reasons) or status

    ungated = None
    if not refused:
        g = shadow_summary.grade(([header] if header is not None else []) + ticks, is_descendant=check,
                                 bad_lines=bad, last_line=last_line)
        ungated = {"note": "shadow_report.py on the same rows: no frame-age gate, no slices",
                   "refused": g["refused"], "scored": g["scored"], "score": g["score"], "abs_err_m": g["abs_err_m"]}

    return {
        "tool": "eval_odd_slices",
        "label": "report-only, UNPROVEN; slice thresholds and MIN_N are (proposed)",
        "source_kind": source_kind,
        "status": status,
        "reasons": reasons,
        "refused": refused,
        "ticks": len(ticks),
        "max_frame_age_ms": MAX_FRAME_AGE_MS,
        "min_n_proposed": MIN_N,
        "thresholds_proposed": {
            "curve_kappa_per_m": CURVE_KAPPA, "min_speed_mps": MIN_SPEED_MPS, "max_dt_s": MAX_DT_S,
            "overhead_max_m": OVERHEAD_MAX_M, "traffic_ahead_m": TRAFFIC_AHEAD_M, "traffic_lat_m": TRAFFIC_LAT_M,
        },
        "slice_rules": dict(SLICE_RULES),
        "slice_priority": list(AXES),
        "overall": _finish(overall, ok, why_null),
        "slices": {s: _finish(per[s], ok, why_null) for s in SLICES},
        "axes": {a: {"counts": axes[a]["counts"],
                     "scored": {k: axes[a][k]["counts"]["scored"] for k in ("yes", "no")},
                     "metrics": {k: (_metrics(axes[a][k]) if ok else None) for k in ("yes", "no")}} for a in AXES},
        "signal_coverage": {f: sum(1 for r in ticks if r.get(f) is not None) for f in COVERAGE_FIELDS},
        "shadow_report_ungated": ungated,
        "caveats": list(shadow_summary.CAVEATS),
    }


def load(path: Path | str) -> dict:
    """A drive-log ``.jsonl`` file, or a collector clip directory (``state.jsonl``)."""
    p = Path(path)
    if p.is_dir():
        rows, bad, last = shadow_summary.load_log(p / "state.jsonl")
        out = []
        for r in rows:
            ego = r.get("ego") if isinstance(r.get("ego"), dict) else {}
            t = {"wall": r.get("t"), "frame_id": r.get("i"), "pos": ego.get("pos"), "dir": ego.get("dir"),
                 "speed_mps": ego.get("speed_mps"), "yaw_rate": ego.get("yaw_rate")}
            if "traffic" in r:
                t["traffic"] = r["traffic"]
            t.update({k: r[k] for k in PASS_KEYS if k in r})
            out.append(t)
        return {"kind": "recording", "rows": out, "bad_lines": bad, "last_line": last}
    rows, bad, last = shadow_summary.load_log(p)
    return {"kind": "drive_log", "rows": rows, "bad_lines": bad, "last_line": last}


def dumps(rep: dict) -> str:
    return json.dumps(rep, indent=1, sort_keys=True, allow_nan=False) + "\n"


def _f(v: Any) -> str:
    return "-" if v is None else (str(v) if isinstance(v, int) else f"{v:.4f}")


def render_md(rep: dict) -> str:
    L = [f"# ODD-sliced shadow report ({rep['label']})", "",
         f"- source: {rep['source_kind']}; status: **{rep['status']}**; ticks: {rep['ticks']}",
         f"- frame-age gate: > {rep['max_frame_age_ms']:g} ms (frame_gate.DEFAULT_MAX_FRAME_AGE_MS) excluded and counted",
         f"- too_few: scored < {rep['min_n_proposed']} (proposed)"]
    L += [f"- reason: {r}" for r in rep["reasons"]]
    L += ["", "| slice | frames | excluded_age | masked | no_pred | no_gt | scored | too_few | rms | bias | r | abs_err med | p90 | max |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in list(rep["slices"].items()) + [("**overall**", rep["overall"])]:
        m = s["metrics"] or {}
        L.append(f"| {name} | {s['n_frames']} | {s['excluded_age']} | {s['masked']} | {s['no_pred']} | {s['no_gt']} | "
                 f"{s['scored']} | {'yes' if s['too_few'] else 'no'} | {_f(m.get('rms'))} | {_f(m.get('bias'))} | "
                 f"{_f(m.get('r'))} | {_f(m.get('abs_err_median'))} | {_f(m.get('abs_err_p90'))} | {_f(m.get('abs_err_max'))} |")
    ex = rep["overall"]["excluded_age_by_reason"]
    L += ["", "excluded_age by reason: " + (", ".join(f"{k} {v}" for k, v in ex.items()) or "none")]
    if rep["overall"]["metrics"] is None:
        L.append(f"metrics: null ({rep['overall']['metrics_reason']})")
    L += ["", "## Axes (not exclusive)", "", "| axis | yes | no | unknown | scored yes | scored no | rms yes | rms no |",
          "|---|---|---|---|---|---|---|---|"]
    for a, v in rep["axes"].items():
        c, sc, m = v["counts"], v["scored"], v["metrics"]
        L.append(f"| {a} | {c['yes']} | {c['no']} | {c['unknown']} | {sc['yes']} | {sc['no']} | "
                 f"{_f((m['yes'] or {}).get('rms'))} | {_f((m['no'] or {}).get('rms'))} |")
    L += ["", "## Slice rules (proposed)", ""] + [f"- {k}: {v}" for k, v in rep["slice_rules"].items()]
    L += ["", "## Signal coverage (ticks with the field non-null)", ""]
    L += [f"- {k}: {v}" for k, v in rep["signal_coverage"].items()]
    u = rep["shadow_report_ungated"]
    if u is not None:
        sc = u["score"] or {}
        L += ["", f"Ungated shadow_report on the same rows: scored {u['scored']}, rms {_f(sc.get('rms'))} (no frame-age gate)"]
    L += ["", "UNPROVEN (report-only)", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None, *, is_descendant: Callable[[Any], bool | None] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("log", help="shadow drive log (.jsonl) or a collector clip directory (state.jsonl)")
    p.add_argument("--json", default="", help="Write the report JSON here.")
    p.add_argument("--md", default="", help="Write the markdown table here.")
    args = p.parse_args(argv)
    src = load(args.log)
    rep = evaluate(src["rows"], is_descendant=is_descendant, bad_lines=src["bad_lines"], last_line=src["last_line"],
                   source_kind=src["kind"])
    text = render_md(rep)
    print(text, flush=True)
    if args.json:
        Path(args.json).write_text(dumps(rep), encoding="utf-8")
    if args.md:
        Path(args.md).write_text(text, encoding="utf-8")
    return 0 if rep["status"] == "scored" else 2


if __name__ == "__main__":
    raise SystemExit(main())
