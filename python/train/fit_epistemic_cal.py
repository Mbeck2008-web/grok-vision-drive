"""P11A offline fitter: calibrated epistemic head, clip-disjoint cross-validation.

Reads recorded BeamNG clips (state.jsonl + raw/main frames), runs GVD's real
perception (estimate_lanes, predict_path, YOLOX-Nano) and builds the small
fused head from python/perception/epistemic_heads.py.

Label: EGO-PATH CONSISTENCY. 1 if |x_path(10 m) - x_future_ego(10 m)| <= tol,
where x_future_ego is interpolated from the ego vehicle's own FUTURE poses.
Per P12 section 0b this is ego-path consistency, not lane accuracy.

Protocol: fit on clip A, evaluate on clip B, then swap. With two clips this
is cross-validation only, not a generalization claim.

Also reports an independent progress evaluator (recorded ego speed only,
never an input to or output of the head) and a detection-confidence audit.

Advisory / offline only. No control output.

    python -m python.train.fit_epistemic_cal --clip A=DIR --clip B=DIR --out report.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.perception import epistemic_heads as eh  # noqa: E402

DEFAULT_CLIPS = {
    "clip015": "/workspace/rv-preview-run/clips/clip015",
    "clip000_ctrl": "/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa",
}
PROGRESS_MOVE_MPS = 0.5


def world_to_ego_xy(p0: Any, d0: Any, pj: Any) -> tuple[float, float]:
    """Ego frame: +y forward along d0, +x right. Same convention as P11."""
    fwd = np.array([float(d0[0]), float(d0[1])], dtype=np.float64)
    n = float(np.linalg.norm(fwd))
    fwd = fwd / n if n >= 1e-6 else np.array([0.0, 1.0])
    right = np.array([fwd[1], -fwd[0]], dtype=np.float64)
    d = np.array([float(pj[0]) - float(p0[0]), float(pj[1]) - float(p0[1])], dtype=np.float64)
    return float(d @ right), float(d @ fwd)


def future_ego_x_at(rows: list[dict], idx: int, lookahead_m: float = eh.LOOKAHEAD_M,
                    max_ahead: int = 60) -> float | None:
    """Lateral offset of the ego's own future path where it crosses y = lookahead.

    None when the clip ends before the ego travels lookahead_m ahead.
    """
    ego = rows[idx].get("ego") or {}
    p0, d0 = ego.get("pos"), ego.get("dir")
    if not p0 or not d0:
        return None
    prev_x, prev_y = 0.0, 0.0
    for j in range(idx + 1, min(len(rows), idx + max_ahead)):
        pj = (rows[j].get("ego") or {}).get("pos")
        if not pj:
            continue
        xj, yj = world_to_ego_xy(p0, d0, pj)
        if yj >= lookahead_m:
            if yj - prev_y > 1e-3:
                a = (lookahead_m - prev_y) / (yj - prev_y)
                return float(prev_x + a * (xj - prev_x))
            return float(xj)
        prev_x, prev_y = xj, yj
    return None


def read_state(clip_dir: str | Path) -> list[dict]:
    p = Path(clip_dir) / "state.jsonl"
    rows = []
    with open(p, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_clip(clip_dir: str | Path, name: str, detector: Any = None) -> list[dict]:
    """Per-frame causal signals + ego-path consistency reference for one clip."""
    import cv2
    from python.perception.lanes import estimate_lanes
    from python.planning.path_predictor import predict_path
    from python.perception.detect import make_detector

    if detector is None:
        detector, _missing = make_detector(allow_synthetic=False)
    rows = read_state(clip_dir)
    out: list[dict] = []
    for idx, row in enumerate(rows):
        f = ((row.get("cams") or {}).get("main") or {}).get("file")
        path = Path(clip_dir) / f if f else None
        bgr = cv2.imread(str(path)) if path is not None and path.is_file() else None
        if bgr is None:
            continue
        ego = row.get("ego") or {}
        speed = float(ego.get("speed_mps") or 0.0)
        lr = estimate_lanes(bgr)
        pp = predict_path(lanes_bev=lr.lanes_bev, lane_conf=lr.conf, curvature=lr.curvature,
                          tracks=[], ego_speed_mps=speed)
        x_pred = 0.0
        if pp.path_ego:
            pt = min(pp.path_ego, key=lambda q: abs(float(q.get("y", 0.0)) - eh.LOOKAHEAD_M))
            x_pred = float(pt.get("x", 0.0))
        dets = detector.detect(bgr)
        veh = [d for d in dets if d.cls == "vehicle"]
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        ego_pos = ego.get("pos")
        ego_dir = ego.get("dir")
        traffic = []
        for t in row.get("traffic") or []:
            if t.get("pos") and ego_pos and ego_dir:
                tx, ty = world_to_ego_xy(ego_pos, ego_dir, t["pos"])
                traffic.append({"x": tx, "y": ty, "id": t.get("id")})
        out.append({
            "clip": name,
            "frame": idx,
            "lane_conf": float(lr.conf),
            "path_conf": float(pp.path_conf),
            "path_drivable": bool(pp.drivable),
            "n_lane_polys": len(lr.lanes_bev),
            "lane_curv": float(lr.curvature),
            "max_det_conf": max((float(d.conf) for d in veh), default=0.0),
            "n_veh_dets": len(veh),
            "veh_dets": [[float(d.x), float(d.y), float(d.conf)] for d in veh],
            "ego_speed": speed,
            "ego_yaw_rate": float(ego.get("yaw_rate") or 0.0),
            "luma_mean": float(g.mean()),
            "bright_frac": float((g > 0.9).mean()),
            "luma_std": float(g.std()),
            "x_path_10m": x_pred,
            "x_future_ego_10m": future_ego_x_at(rows, idx),
            "traffic_logged": row.get("traffic") is not None,
            "traffic_ego": traffic,
        })
    return out


def records_to_xy(recs: list[dict], tol_m: float = eh.CONSISTENCY_TOL_M) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Features, ego-path-consistency labels, frame ids. Frames without a
    future-ego reference are dropped."""
    xs, ys, fr = [], [], []
    for r in recs:
        if r.get("x_future_ego_10m") is None:
            continue
        xs.append(eh.feature_vector(r))
        resid = abs(float(r["x_path_10m"]) - float(r["x_future_ego_10m"]))
        ys.append(1.0 if resid <= tol_m else 0.0)
        fr.append(int(r["frame"]))
    if not xs:
        return (np.zeros((0, eh.N_FEATURES), np.float32), np.zeros(0), np.zeros(0, int))
    return np.stack(xs).astype(np.float32), np.array(ys, dtype=np.float64), np.array(fr, dtype=int)


def save_head(head: eh.EpistemicFusedHead, path: str | Path) -> None:
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="ascii") as fh:
        json.dump(head.to_dict(), fh, indent=1, sort_keys=True)
    os.replace(tmp, path)


def _write_json_atomic(path: str | Path, obj: Any, **kw: Any) -> None:
    """Write strict JSON to a unique temp file beside path, fsync, then replace."""
    path = Path(path)
    # os.open applies the process umask, so a new file gets the same mode as a normal open().
    while True:
        tmp = str(path.parent / ("." + path.name + "." + uuid.uuid4().hex + ".tmp"))
        try:
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
            break
        except FileExistsError:
            continue
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, allow_nan=False, **kw)
            fh.flush()
            os.fsync(fh.fileno())
        if path.is_file():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def load_head(path: str | Path) -> eh.EpistemicFusedHead:
    with open(path, "r", encoding="ascii") as fh:
        return eh.EpistemicFusedHead.from_dict(json.load(fh))


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> list[dict]:
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        k = int(y[m].sum())
        lo, hi = eh.wilson_ci(k, n)
        out.append({"bin": [float(edges[b]), float(edges[b + 1])], "n": n,
                    "mean_p": float(p[m].mean()), "obs_rate": k / n,
                    "obs_wilson95": [lo, hi]})
    return out


def evaluate(head: eh.EpistemicFusedHead, x: np.ndarray, y: np.ndarray) -> dict:
    o = head.predict(x)
    p = o.p_consistent.astype(np.float64)
    pr = o.p_raw.astype(np.float64)
    n = int(len(y))
    k_true = int(y.sum())
    pred = (p >= 0.5).astype(np.float64)
    k_acc = int((pred == y).sum())
    base = float(head.base_rate)
    res = {
        "n_eval": n,
        "n_valid": int(o.valid.sum()),
        "label_kind": eh.LABEL_KIND,
        "eval_base_rate": k_true / n if n else float("nan"),
        "eval_base_rate_wilson95": list(eh.wilson_ci(k_true, n)),
        "ece_calibrated": eh.binary_ece(p, y),
        "ece_raw": eh.binary_ece(pr, y),
        "ece_fit_base_rate": eh.binary_ece(np.full(n, base), y),
        "brier_calibrated": eh.brier(p, y),
        "brier_raw": eh.brier(pr, y),
        "brier_fit_base_rate": eh.brier(np.full(n, base), y),
        "auroc_calibrated": eh.auroc(y, p),
        "auroc_inconsistency_vs_epistemic_std": eh.auroc(1.0 - y, o.epistemic_std.astype(np.float64)),
        "accuracy_at_0p5": k_acc / n if n else float("nan"),
        "accuracy_at_0p5_wilson95": list(eh.wilson_ci(k_acc, n)),
        "mean_p_calibrated": float(p.mean()) if n else float("nan"),
        "reliability_bins": reliability_bins(p, y),
        "dtypes": {"p_consistent": str(o.p_consistent.dtype), "epistemic_std": str(o.epistemic_std.dtype)},
        "all_finite": bool(np.all(np.isfinite(p)) and np.all(np.isfinite(o.epistemic_std))),
    }
    return res


def baseline_lane_conf(recs: list[dict], y: np.ndarray) -> dict:
    keep = [r for r in recs if r.get("x_future_ego_10m") is not None]
    lc = np.array([float(r["lane_conf"]) for r in keep], dtype=np.float64)
    return {
        "auroc_lane_conf": eh.auroc(y, lc),
        "ece_lane_conf_as_prob": eh.binary_ece(np.clip(lc, 0, 1), y),
        "frac_lane_conf_zero": float(np.mean(lc == 0.0)) if len(lc) else float("nan"),
    }


def progress_evaluator(recs: list[dict]) -> dict:
    """Independent progress evaluator: recorded ego speed only."""
    v = np.array([float(r["ego_speed"]) for r in recs], dtype=np.float64)
    v = v[np.isfinite(v)]
    n = int(len(v))
    k = int((v >= PROGRESS_MOVE_MPS).sum())
    return {
        "source": "recorded ego speed_mps (independent of the head)",
        "n_frames": n,
        "mean_speed_mps": float(v.mean()) if n else float("nan"),
        "moving_threshold_mps": PROGRESS_MOVE_MPS,
        "moving_frames": k,
        "moving_fraction": k / n if n else float("nan"),
        "moving_fraction_wilson95": list(eh.wilson_ci(k, n)),
    }


def detection_audit(recs: list[dict]) -> dict:
    """Does raw max vehicle detection confidence track lead localization?

    Lead = closest logged traffic vehicle with y in [4, 120] m and |x| <= 2.2 m.
    Hit = closest vehicle detection within max(6 m, 0.35 * lead_y) of the lead
    (P11 definition). Only frames with logged traffic and a lead count.
    """
    ys, conf_near, conf_max, rng = [], [], [], []
    n_lead = 0
    n_lead_nodet = 0
    for r in recs:
        if not r.get("traffic_logged"):
            continue
        fwd = [t for t in r["traffic_ego"] if 4.0 <= t["y"] <= 120.0 and abs(t["x"]) <= 2.2]
        if not fwd:
            continue
        lead = min(fwd, key=lambda t: t["y"])
        n_lead += 1
        dets = r["veh_dets"]
        if not dets:
            n_lead_nodet += 1
            continue
        closest = min(dets, key=lambda d: math.hypot(d[0] - lead["x"], d[1] - lead["y"]))
        dist = math.hypot(closest[0] - lead["x"], closest[1] - lead["y"])
        hit = dist < max(6.0, 0.35 * lead["y"])
        ys.append(1 if hit else 0)
        conf_near.append(closest[2])
        conf_max.append(max(d[2] for d in dets))
        rng.append(abs(closest[1] - lead["y"]))
    y = np.array(ys)
    hits = int(y.sum()) if len(y) else 0
    out = {
        "n_lead_frames": n_lead,
        "n_lead_frames_no_vehicle_det": n_lead_nodet,
        "n_scored": int(len(y)),
        "hits": hits,
        "hit_rate_wilson95": list(eh.wilson_ci(hits, len(y))) if len(y) else [float("nan")] * 2,
    }
    if len(y):
        out.update({
            "auroc_closest_det_conf_for_hit": eh.auroc(y, np.array(conf_near)),
            "auroc_max_det_conf_for_hit": eh.auroc(y, np.array(conf_max)),
            "mean_closest_conf_hit": float(np.mean(np.array(conf_near)[y == 1])) if hits else float("nan"),
            "mean_closest_conf_miss": float(np.mean(np.array(conf_near)[y == 0])) if hits < len(y) else float("nan"),
            "median_range_err_hit_m": float(np.median(np.array(rng)[y == 1])) if hits else float("nan"),
            "median_range_err_miss_m": float(np.median(np.array(rng)[y == 0])) if hits < len(y) else float("nan"),
            "spearman_closest_conf_vs_range_err": _spearman(np.array(conf_near), np.array(rng)),
        })
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra = _rank(a)
    rb = _rank(b)
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    s = a[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j)
        i = j + 1
    return ranks


def cross_validate(clips: dict[str, list[dict]], tol_m: float = eh.CONSISTENCY_TOL_M,
                   model_dir: str | Path | None = None) -> dict:
    names = list(clips)
    data = {c: records_to_xy(clips[c], tol_m) for c in names}
    directions = []
    for a in names:
        for b in names:
            if a == b:
                continue
            xa, ya, _ = data[a]
            xb, yb, _ = data[b]
            head = eh.fit_head(xa, ya, fit_clips=(a,), tol_m=tol_m)
            rt_ok = None
            if model_dir is not None:
                mp = Path(model_dir) / ("epistemic_head_fit_" + a + ".json")
                save_head(head, mp)
                again = load_head(mp)
                o1, o2 = head.predict(xb), again.predict(xb)
                rt_ok = bool(np.array_equal(o1.p_consistent, o2.p_consistent)
                             and np.array_equal(o1.epistemic_std, o2.epistemic_std)
                             and np.array_equal(o1.p_raw, o2.p_raw))
            ev = evaluate(head, xb, yb)
            ev.update(baseline_lane_conf(clips[b], yb))
            directions.append({
                "fit_clip": a, "eval_clip": b,
                "n_fit": int(len(ya)), "fit_base_rate": float(ya.mean()) if len(ya) else float("nan"),
                "save_load_roundtrip_identical": rt_ok,
                "eval": ev,
            })
    return {
        "label_kind": eh.LABEL_KIND,
        "calibration_note": ("Isotonic calibration is fitted on the same clip as the model. In the two-clip "
                             "cross-validation, cross-clip ECE worsened versus raw probabilities: clip015 -> "
                             "clip000_ctrl ECE 0.4024 (raw 0.3942); clip000_ctrl -> clip015 ECE 0.1923 "
                             "(raw 0.1833). Advisory only."),
        "label_note": ("ego-path consistency: lane-path x at 10 m vs the ego's own future path "
                       "at 10 m (future ego poses). NOT lane accuracy (P12 section 0b)."),
        "tol_m": tol_m,
        "protocol": "fit on one clip, evaluate on the other, both directions; two-clip result = cross-validation only",
        "clips": {c: {"frames_extracted": len(clips[c]), "frames_labeled": int(len(data[c][1])),
                      "ego_path_consistent": int(data[c][1].sum()),
                      "progress": progress_evaluator(clips[c]),
                      "detection_audit": detection_audit(clips[c])} for c in names},
        "directions": directions,
    }


def _json_safe(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clip", action="append", default=[], help="NAME=DIR (repeat)")
    ap.add_argument("--records", action="append", default=[], help="NAME=records.json from --dump-records")
    ap.add_argument("--dump-records", default=None, help="write extracted records here")
    ap.add_argument("--tol-m", type=float, default=eh.CONSISTENCY_TOL_M)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    clips: dict[str, list[dict]] = {}
    sources: dict[str, str] = {}
    for spec in a.records:
        name, path = spec.split("=", 1)
        with open(path, "r", encoding="utf-8") as fh:
            clips[name] = json.load(fh)
        sources[name] = path
    if a.clip or not clips:
        specs = a.clip or [k + "=" + v for k, v in DEFAULT_CLIPS.items()]
        det = None
        for spec in specs:
            name, path = spec.split("=", 1)
            if det is None:
                from python.perception.detect import make_detector
                det, _ = make_detector(allow_synthetic=False)
            clips[name] = extract_clip(path, name, det)
            sources[name] = path
    if a.dump_records:
        try:
            _write_json_atomic(a.dump_records, clips)
        except ValueError as exc:
            print("--dump-records: cannot write %s as strict JSON (non-finite or unsupported value): %s"
                  % (a.dump_records, exc), file=sys.stderr)
            return 2
    if a.model_dir:
        Path(a.model_dir).mkdir(parents=True, exist_ok=True)
    rep = cross_validate(clips, tol_m=a.tol_m, model_dir=a.model_dir)
    rep["sources"] = sources
    _write_json_atomic(a.out, _json_safe(rep), indent=1)
    for d in rep["directions"]:
        e = d["eval"]
        print("fit=%s eval=%s n=%d ECE_cal=%.4f ECE_raw=%.4f Brier_cal=%.4f AUROC=%.4f acc=%.4f" % (
            d["fit_clip"], d["eval_clip"], e["n_eval"], e["ece_calibrated"], e["ece_raw"],
            e["brier_calibrated"], e["auroc_calibrated"], e["accuracy_at_0p5"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
