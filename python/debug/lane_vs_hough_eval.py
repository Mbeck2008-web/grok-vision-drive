"""Offline held-out eval: learned lane head vs the Hough fallback, same frames, same mask.

CLI: ``scripts/eval_lane_vs_hough.py``. Report-only and offline. Nothing in the
live / supervisor path imports this module (``scripts/test_lane_vs_hough_eval.py``
guards that).

Where each method's output comes from
  The drive log has no Hough lane x in scene mode (only ``model_lane_x`` and
  ``gt_lane_x``), so Hough is run here, offline, on the recorded frame pixels:
  ``hough`` is ``python.perception.lanes.lanes_from_view(main, stitch)`` (the
  default live lane source) and ``hough_gated`` is the fallback a
  ``LearnedLaneSelector`` with no usable model runs (Hough + paint gate).
  ``learned`` is offline inference through the live ``LearnedLaneSelector``
  (paint gate included) on the sample's ``strip``; a tick where it falls back
  or is paint-gated is a learned *miss*, never Hough's answer. Predictors are
  injectable (``predictors=``): that is the seam the tests use for analytic
  numbers. The real Hough path is exercised on synthetic frames too.

Sample: one ``.npz`` per frame, the ``python/debug/lane_head_eval.py`` format
(``main``, optional ``stitch`` / ``strip``, ``lane_gt`` float[14],
``has_paint``) plus optional ``lane_gt_valid`` float[14], and the B4 grader's
row fields ``mask`` / ``scene_state`` / ``wall`` / ``pos`` / ``speed_mps`` and
an optional ``road_type`` label (``python.collect.spawn_mix``). Every sample is
fed to each predictor in file-name order (the learned runtime is stateful):
masked, no-paint, and no-GT samples still advance GRU state, and only the
frames that pass the shared mask are scored. A clip change — a name prefix
change (trailing frame index stripped) or a wall-clock jump of more than
``WALL_JUMP_S`` (or a non-positive delta) — resets the learned selector
before that sample. ``dt`` is the wall delta when two consecutive in-clip
walls are present and finite, else ``DEFAULT_DT_S`` (0.05). Predictors see
``_dt_s`` and ``_clip_reset`` on a shallow copy of the sample; a callable
``predictor.reset`` is invoked on a clip change when present.

One shared validity mask, computed from GT and the sample only, never from a
prediction, before any method runs:
  * masked: the B4 grader's mask reasons (``shadow_summary._row_masks``: own
    ``mask``, ``scene_state``, respawn / settle / impact from pose and speed),
    each counted by reason;
  * no_paint: ``has_paint`` false;
  * GT valid at 8 m: ``lane_center_is_valid`` (5 m and 10 m centre slots) and a
    finite ``lane_x_from_vector`` (the grader's GT path); at 20 m: the 20 m
    centre slot valid and finite.
Every method is scored on exactly that frame list. A method with no centre at
a GT-valid frame is a miss (``no_output``: no lanes; ``one_side``: no line on
one side of the car), counted in ``miss_rate``, never dropped.

Method centre at ``y``: midpoint of the nearest predicted line left and right of
the GT centre at that ``y`` (``lane_head_eval.ego_boundaries`` with the split at
the GT centre, not x = 0, so a curving lane stays one lane). A prediction more
than half a lane off has no line on one side and is a ``one_side`` miss.
err = pred - gt (x right, metres).

Metrics per method and lookahead: ``score_centers`` (rms, bias, r, rms_mean),
|err| median / p90, hit rate (|err| < HIT_M), miss rate. Calibration at 8 m
over frames with a centre: 10 equal bins of ``LaneResult.conf``, reliability
(hit rate vs mean conf), ECE, and mean |err| per bin. Hough's ``conf`` is a
fixed heuristic (0.4 per side seen, +0.15 for a pair), not a probability; it is
reported with ``conf_kind`` saying so.

Splits (each documented in the report's ``definitions``):
  curve     |kappa| >= CURVE_KAPPA_1PM, kappa = 2c of a quadratic fit
            x = a + b*y + c*y^2 over the valid GT centres (>= 3 lookaheads),
            else ``unknown``;
  tunnel    ``road_type == "tunnel"`` when the sample has a label, else the
            mean BT.601 luma of ``main`` < TUNNEL_LUMA (a brightness proxy),
            else ``unknown``;
  paint     share of the 8 GT boundary slots (left/right at 5/10/20/30 m)
            valid, binned.

Deterministic: fixed order, floats rounded to ROUND, sorted keys, no clock.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from python.debug.lane_head_eval import HIT_M, x_at
from python.debug.lane_targets import (
    LANE_GT_DIM,
    LOOKAHEADS_M,
    SLOT_CENTER,
    SLOT_LEFT,
    SLOT_RIGHT,
    lane_center_is_valid,
    lane_x_from_vector,
    lookahead_slot,
    score_centers,
)

EVAL_YS_M = (8.0, 20.0)
CALIB_Y_M = 8.0
CALIB_BINS = 10
# 1/250 m: a 250 m radius bends the centre 0.8 m off a straight line by 20 m.
CURVE_KAPPA_1PM = 0.004
# Mean luma (0..255) under this on a main frame without a road_type label: tunnel.
TUNNEL_LUMA = 50.0
PAINT_BINS = ((0.0, 0.5, "lt50"), (0.5, 0.75, "50_74"), (0.75, 1.0, "75_99"), (1.0, 1.0001, "full"))
ROUND = 4
DEFAULT_DT_S = 0.05
# A wall gap longer than this, or a non-positive delta, is a new clip / session.
WALL_JUMP_S = 1.0
METHODS = ("learned", "hough", "hough_gated")
CONF_KIND = {
    "learned": "model head confidence (lane_valid max, capped by the head conf)",
    "hough": "heuristic: 0.4 per side seen, +0.15 for a pair; not a probability",
    "hough_gated": "heuristic: 0.4 per side seen, +0.15 for a pair; not a probability",
}
Y_SLOT = {8.0: None, 20.0: LOOKAHEADS_M.index(20.0)}


def _finite(v: Any) -> float | None:
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _scalar(v: Any) -> Any:
    if isinstance(v, np.ndarray):
        if v.size == 0:
            return None
        if v.dtype.kind in "US":
            return [str(x) for x in v.reshape(-1)] if v.size > 1 else str(v.reshape(-1)[0])
        return v.reshape(-1).tolist() if v.size > 1 else v.reshape(-1)[0].item()
    return v


def _gt_arrays(sample: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    raw = sample.get("lane_gt")
    if raw is None:
        return None
    gt = np.asarray(raw, dtype=np.float64).reshape(-1)
    if gt.size < LANE_GT_DIM:
        return None
    valid_raw = sample.get("lane_gt_valid")
    if valid_raw is None:
        valid = np.isfinite(gt).astype(np.float64)
    else:
        valid = np.asarray(valid_raw, dtype=np.float64).reshape(-1)
        if valid.size < LANE_GT_DIM:
            return None
        valid = np.where(np.isfinite(gt), valid, 0.0)
    return gt, valid


def gt_center(gt: np.ndarray, valid: np.ndarray, y: float) -> float | None:
    """The grader's GT centre at 8 m; the stored slot at the other lookaheads."""
    if Y_SLOT[float(y)] is None:
        if not lane_center_is_valid(valid):
            return None
        return _finite(lane_x_from_vector(gt, float(y)))
    i = lookahead_slot(Y_SLOT[float(y)], SLOT_CENTER)
    return _finite(gt[i]) if valid[i] > 0.5 else None


def gt_curvature(gt: np.ndarray, valid: np.ndarray) -> float | None:
    ys, xs = [], []
    for k, y in enumerate(LOOKAHEADS_M):
        i = lookahead_slot(k, SLOT_CENTER)
        if valid[i] > 0.5 and math.isfinite(gt[i]):
            ys.append(float(y))
            xs.append(float(gt[i]))
    if len(ys) < 3:
        return None
    c = float(np.polyfit(np.asarray(ys), np.asarray(xs), 2)[0])
    return 2.0 * c


def paint_coverage(gt: np.ndarray, valid: np.ndarray) -> float:
    slots = [lookahead_slot(k, s) for k in range(len(LOOKAHEADS_M)) for s in (SLOT_LEFT, SLOT_RIGHT)]
    return sum(1 for i in slots if valid[i] > 0.5 and math.isfinite(gt[i])) / float(len(slots))


def paint_bin(cov: float) -> str:
    for lo, hi, name in PAINT_BINS:
        if lo <= cov < hi:
            return name
    return "full"


def tunnel_split(sample: Mapping[str, Any]) -> tuple[str, str]:
    """``(tunnel|open|unknown, label|luma|none)``."""
    rt = _scalar(sample.get("road_type"))
    if isinstance(rt, str) and rt.strip():
        return ("tunnel" if rt.strip() == "tunnel" else "open"), "label"
    img = sample.get("main")
    if img is None:
        return "unknown", "none"
    arr = np.asarray(img)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.size == 0:
        return "unknown", "none"
    a = arr.astype(np.float64)
    # BGR order (OpenCV frames).
    luma = float(np.mean(0.114 * a[..., 0] + 0.587 * a[..., 1] + 0.299 * a[..., 2]))
    return ("tunnel" if luma < TUNNEL_LUMA else "open"), "luma"


def build_frames(samples: list[Mapping[str, Any]]) -> dict[str, Any]:
    """The one shared frame list and mask. Uses GT and sample fields only."""
    from python.debug.shadow_summary import _row_masks

    rows = []
    for s in samples:
        rows.append({k: _scalar(s.get(k)) for k in ("mask", "scene_state", "wall", "pos", "speed_mps")})
    masks = _row_masks(rows)
    masked: dict[str, int] = {}
    frames: list[dict[str, Any]] = []
    counts = {"samples": len(samples), "masked": 0, "no_paint": 0, "no_gt_array": 0}
    for idx, (s, reasons) in enumerate(zip(samples, masks)):
        name = str(s.get("_name", idx))
        for r in reasons:
            masked[r] = masked.get(r, 0) + 1
        if reasons:
            counts["masked"] += 1
            continue
        if not bool(_scalar(s.get("has_paint", True))):
            counts["no_paint"] += 1
            continue
        arrs = _gt_arrays(s)
        if arrs is None:
            counts["no_gt_array"] += 1
            continue
        gt, valid = arrs
        centers = {y: gt_center(gt, valid, y) for y in EVAL_YS_M}
        if all(v is None for v in centers.values()):
            counts["no_gt_array"] += 1
            continue
        kappa = gt_curvature(gt, valid)
        tunnel, tsrc = tunnel_split(s)
        cov = paint_coverage(gt, valid)
        frames.append({
            "index": idx,
            "name": name,
            "gt": centers,
            "kappa": kappa,
            "curve": "unknown" if kappa is None else ("curve" if abs(kappa) >= CURVE_KAPPA_1PM else "straight"),
            "tunnel": tunnel,
            "tunnel_source": tsrc,
            "paint_cov": cov,
            "paint": paint_bin(cov),
        })
    ident = json.dumps(
        [[f["name"], [f["gt"][y] is not None for y in EVAL_YS_M]] for f in frames], separators=(",", ":")
    )
    return {
        "frames": frames,
        "counts": counts,
        "masked": dict(sorted(masked.items())),
        "frames_sha256": hashlib.sha256(ident.encode()).hexdigest(),
    }


def boundaries_around(lanes_bev: Iterable[Any], y: float, ref_x: float) -> tuple[float | None, float | None]:
    """Nearest line left of ``ref_x`` and right of it at ``y``.

    ``lane_head_eval.ego_boundaries`` with the split at the GT centre instead
    of x = 0, so a curve whose lane has moved past the car's axis at 20 m is
    still one lane, not a one-sided miss.
    """
    left = right = None
    for poly in lanes_bev or []:
        x = x_at(poly, y)
        if x is None or not math.isfinite(x):
            continue
        if x < ref_x and (left is None or x > left):
            left = x
        if x >= ref_x and (right is None or x < right):
            right = x
    return left, right


def predict_center(result: Any, y: float, ref_x: float = 0.0) -> tuple[float | None, str]:
    lanes = list(getattr(result, "lanes_bev", []) or []) if result is not None else []
    if not lanes:
        return None, "no_output"
    left, right = boundaries_around(lanes, float(y), float(ref_x))
    if left is None or right is None:
        return None, "one_side"
    return 0.5 * (left + right), ""


def _q(v: list[float], q: float) -> float | None:
    if not v:
        return None
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def offset_metrics(pairs: list[tuple[float, float]], n_valid: int, misses: Mapping[str, int]) -> dict[str, Any]:
    pred = [p for p, _g in pairs]
    truth = [g for _p, g in pairs]
    sc = score_centers(pred, truth) if pairs else {"n": 0, "r": None, "rms": None, "rms_mean": None, "bias": None}
    err = sorted(abs(p - g) for p, g in pairs)
    n_miss = sum(misses.values())
    return {
        "n_gt_valid": n_valid,
        "n_scored": len(pairs),
        "n_miss": n_miss,
        "miss": dict(sorted(misses.items())),
        "miss_rate": (n_miss / n_valid) if n_valid else None,
        "rms_m": sc["rms"],
        "bias_m": sc["bias"],
        "r": sc["r"],
        "rms_mean_m": sc["rms_mean"],
        "abs_err_median_m": _q(err, 0.5),
        "abs_err_p90_m": _q(err, 0.9),
        "hit_rate": (sum(1 for e in err if e < HIT_M) / len(err)) if err else None,
    }


def calibration(confs: list[float], errs: list[float]) -> dict[str, Any]:
    """Reliability over frames with a centre; hit = |err| < HIT_M."""
    bins = []
    n = len(confs)
    ece = 0.0
    for b in range(CALIB_BINS):
        lo, hi = b / CALIB_BINS, (b + 1) / CALIB_BINS
        idx = [i for i, c in enumerate(confs) if (lo <= c < hi) or (b == CALIB_BINS - 1 and c >= hi)]
        if idx:
            mc = sum(confs[i] for i in idx) / len(idx)
            acc = sum(1 for i in idx if errs[i] < HIT_M) / len(idx)
            ece += len(idx) / n * abs(acc - mc)
            mae = sum(errs[i] for i in idx) / len(idx)
        else:
            mc = acc = mae = None
        bins.append({"lo": lo, "hi": hi, "n": len(idx), "mean_conf": mc, "hit_rate": acc, "mean_abs_err_m": mae})
    corr = None
    if n >= 3:
        mc_ = sum(confs) / n
        me = sum(errs) / n
        vc = sum((c - mc_) ** 2 for c in confs)
        ve = sum((e - me) ** 2 for e in errs)
        if vc > 1e-12 and ve > 1e-12:
            corr = sum((c - mc_) * (e - me) for c, e in zip(confs, errs)) / math.sqrt(vc * ve)
    return {
        "y_m": CALIB_Y_M,
        "n": n,
        "ece": ece if n else None,
        "conf_abs_err_r": corr,
        "distinct_conf": len({round(c, ROUND) for c in confs}),
        "bins": bins,
    }


def _conf(result: Any) -> float | None:
    c = _finite(getattr(result, "conf", None)) if result is not None else None
    return None if c is None else min(1.0, max(0.0, c))


def score_method(frames: list[dict[str, Any]], outputs: list[tuple[Any, str]], subset: Iterable[int] | None = None,
                 *, with_calibration: bool = True) -> dict[str, Any]:
    idx = list(range(len(frames))) if subset is None else list(subset)
    out: dict[str, Any] = {}
    confs: list[float] = []
    cerrs: list[float] = []
    no_conf = 0
    for y in EVAL_YS_M:
        pairs: list[tuple[float, float]] = []
        misses: dict[str, int] = {}
        n_valid = 0
        for i in idx:
            g = frames[i]["gt"][y]
            if g is None:
                continue
            n_valid += 1
            res, why = outputs[i]
            p, miss = predict_center(res, y, g)
            if p is None:
                key = miss if not why or miss == "one_side" else f"{miss}:{why}"
                misses[key] = misses.get(key, 0) + 1
                continue
            pairs.append((p, g))
            if y == CALIB_Y_M:
                c = _conf(res)
                if c is None:
                    no_conf += 1
                else:
                    confs.append(c)
                    cerrs.append(abs(p - g))
        out[f"at_{int(y)}m"] = offset_metrics(pairs, n_valid, misses)
    if with_calibration:
        cal = calibration(confs, cerrs)
        cal["n_no_conf"] = no_conf
        out["calibration"] = cal
    return out


def _split_values(frames: list[dict[str, Any]], key: str) -> list[str]:
    return sorted({f[key] for f in frames})



def clip_prefix(name: str) -> str:
    """Clip id: filename stem with a trailing frame index stripped.

    ``f00``, ``s99.npz``, ``clip000_084.npz``, and ``clip_000_usa_000084``
    become ``f``, ``s``, ``clip000``, and ``clip_000_usa``.
    """
    stem = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    if stem.lower().endswith(".npz"):
        stem = stem[:-4]
    return re.sub(r"(?:[_-]f?\d+|\d+)$", "", stem, flags=re.IGNORECASE)


def _sample_wall(sample: Mapping[str, Any]) -> float | None:
    return _finite(_scalar(sample.get("wall")))


def feed_plan(samples: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per-sample feed record: ``dt_s`` and whether to reset before the call."""
    plan: list[dict[str, Any]] = []
    prev_prefix: str | None = None
    prev_wall: float | None = None
    for idx, s in enumerate(samples):
        name = str(s.get("_name", idx))
        prefix = clip_prefix(name)
        wall = _sample_wall(s)
        prefix_change = prev_prefix is not None and prefix != prev_prefix
        jump = False
        if prev_wall is not None and wall is not None:
            delta = wall - prev_wall
            jump = (not math.isfinite(delta)) or delta <= 0.0 or delta > WALL_JUMP_S
        reset = prev_prefix is None or prefix_change or jump
        if (not reset) and prev_wall is not None and wall is not None:
            dt = float(wall - prev_wall)
        else:
            dt = DEFAULT_DT_S
        plan.append({"index": idx, "name": name, "clip": prefix, "dt_s": dt, "reset": reset})
        prev_prefix = prefix
        prev_wall = wall if reset else (wall if wall is not None else prev_wall)
    return plan


def reset_selector_state(selector: Any) -> None:
    """Cold-start a ``LearnedLaneSelector`` runtime's GRU state (h / tokens / mask)."""
    rt = getattr(selector, "runtime", None)
    if rt is None:
        return
    if getattr(rt, "h", None) is not None:
        rt.h = np.zeros_like(rt.h)
    if getattr(rt, "tokens", None) is not None:
        rt.tokens = np.zeros_like(rt.tokens)
    if getattr(rt, "mask", None) is not None:
        fill = 1.0
        try:
            from python.train.scene_lane_runtime import RESIDUAL_S

            fill = float(RESIDUAL_S) + 1.0
        except Exception:
            pass
        rt.mask = np.full_like(rt.mask, fill)


def _call_predictor(pred: Callable[[Mapping[str, Any]], Any], sample: Mapping[str, Any],
                    *, dt_s: float, reset: bool) -> tuple[Any, str]:
    if reset:
        hook = getattr(pred, "reset", None)
        if callable(hook):
            hook()
    fed: dict[str, Any] = dict(sample)
    fed["_dt_s"] = dt_s
    fed["_clip_reset"] = reset
    r = pred(fed)
    return r if isinstance(r, tuple) else (r, "")


def evaluate(samples: list[Mapping[str, Any]], predictors: Mapping[str, Callable[[Mapping[str, Any]], Any]],
             *, model: str = "", include_lane_fit: bool | None = None) -> dict[str, Any]:
    """``predictors[name](sample)`` -> LaneResult-like, None, or ``(result, reason)``."""
    built = build_frames(samples)
    frames = built["frames"]
    plan = feed_plan(samples)
    scored_indices = [f["index"] for f in frames]
    fed_indices = [step["index"] for step in plan]
    outputs: dict[str, list[tuple[Any, str]]] = {}
    per_method_scored: dict[str, list[int]] = {}
    per_method_fed: dict[str, list[int]] = {}
    for name in sorted(predictors):
        pred = predictors[name]
        full = [_call_predictor(pred, samples[step["index"]], dt_s=step["dt_s"], reset=step["reset"])
                for step in plan]
        outputs[name] = [full[i] for i in scored_indices]
        per_method_scored[name] = list(scored_indices)
        per_method_fed[name] = list(fed_indices)
    if len({tuple(v) for v in per_method_scored.values()}) > 1 or len({tuple(v) for v in per_method_fed.values()}) > 1:
        raise AssertionError("methods were not fed or scored on identical frames")
    methods = {name: score_method(frames, outputs[name]) for name in sorted(outputs)}
    for name in methods:
        methods[name]["conf_kind"] = CONF_KIND.get(name, "unknown")
    from python.perception.lanes import lane_fit_metrics_enabled, lane_fit_path
    if lane_fit_metrics_enabled(include_lane_fit):
        for name in methods:
            methods[name]["lane_fit"] = [lane_fit_path(result) for result, _ in outputs[name]]
    splits: dict[str, Any] = {}
    for key in ("curve", "tunnel", "paint"):
        splits[key] = {}
        for val in _split_values(frames, key):
            sub = [i for i, f in enumerate(frames) if f[key] == val]
            splits[key][val] = {
                "n_frames": len(sub),
                "methods": {name: score_method(frames, outputs[name], sub, with_calibration=False)
                            for name in sorted(outputs)},
            }
    tsrc: dict[str, int] = {}
    for f in frames:
        tsrc[f["tunnel_source"]] = tsrc.get(f["tunnel_source"], 0) + 1
    return _round({
        "label": "offline held-out eval, report-only (no pass bar)",
        "model": model,
        "frames": {
            "n_scored_frames": len(frames),
            "counts": built["counts"],
            "masked": built["masked"],
            "frames_sha256": built["frames_sha256"],
            "identical_frames": True,
            "fed_indices": fed_indices,
            "scored_indices": scored_indices,
            "per_method_scored_indices": dict(sorted(per_method_scored.items())),
            "tunnel_source": dict(sorted(tsrc.items())),
            "names": [f["name"] for f in frames],
        },
        "methods": methods,
        "splits": splits,
        "definitions": {
            "err": "pred_center_x - gt_center_x (m, x right); centre = midpoint of the nearest predicted line left and right of the GT centre at that y",
            "hit": f"|err| < {HIT_M} m (lane_head_eval.HIT_M)",
            "lookaheads_m": list(EVAL_YS_M),
            "gt_8m": "lane_center_is_valid + lane_x_from_vector (B4 grader GT path)",
            "gt_20m": "20 m centre slot of lane_gt, valid and finite",
            "miss": "GT valid and no centre: no_output (no lanes) or one_side; never dropped",
            "mask": "B4 grader row masks (shadow_summary._row_masks), no_paint, GT invalid",
            "calibration": f"{CALIB_BINS} equal conf bins on [0,1], at {CALIB_Y_M} m, frames with a centre; ECE = sum n_b/N |hit_b - conf_b|",
            "curve": f"|kappa| >= {CURVE_KAPPA_1PM} 1/m, kappa = 2c of quadratic fit to valid GT centres (>=3)",
            "tunnel": f"road_type label if present, else mean BT.601 luma of main < {TUNNEL_LUMA}",
            "paint": "share of 8 GT boundary slots valid; bins " + ", ".join(n for _a, _b, n in PAINT_BINS),
            "learned_source": "offline inference through LearnedLaneSelector; fallback or paint-gated tick = miss",
            "hough_source": "offline lanes_from_view on recorded pixels (drive log has no Hough lane x in scene mode)",
            "feed": "every sample in file order is fed to each predictor; only mask-passing frames are scored",
            "clip_reset": f"name prefix change or wall jump (delta <= 0 or > {WALL_JUMP_S} s) resets the learned selector",
            "dt_s": f"wall delta for consecutive in-clip frames with a finite wall, else {DEFAULT_DT_S}",
        },
    })


def _round(v: Any) -> Any:
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        r = round(v, ROUND)
        return 0.0 if r == 0 else r
    if isinstance(v, dict):
        return {str(k): _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    if isinstance(v, np.generic):
        return _round(v.item())
    return v


def to_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _f(v: Any) -> str:
    return "-" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def to_md(report: Mapping[str, Any]) -> str:
    fr = report["frames"]
    lines = [
        "# Learned lane head vs Hough: offline held-out eval",
        "",
        f"{report['label']}. Model: {report['model'] or '-'}",
        "",
        f"Scored frames: {fr['n_scored_frames']} of {fr['counts']['samples']} samples "
        f"(masked {fr['counts']['masked']}, no paint {fr['counts']['no_paint']}, no GT {fr['counts']['no_gt_array']}). "
        f"Mask reasons: {fr['masked'] or 'none'}. Frame set sha256 `{fr['frames_sha256'][:16]}`; scored indices identical across methods. "
        f"Tunnel source: {fr['tunnel_source']}.",
        "",
        "| method | y | n GT | n scored | miss rate | rms m | bias m | abs err p50 | abs err p90 | hit rate |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in sorted(report["methods"].items()):
        for y in EVAL_YS_M:
            a = m[f"at_{int(y)}m"]
            lines.append(
                f"| {name} | {int(y)} m | {a['n_gt_valid']} | {a['n_scored']} | {_f(a['miss_rate'])} | {_f(a['rms_m'])} | "
                f"{_f(a['bias_m'])} | {_f(a['abs_err_median_m'])} | {_f(a['abs_err_p90_m'])} | {_f(a['hit_rate'])} |"
            )
    lines += ["", "## Calibration at 8 m", "", "| method | n | ECE | r(conf, abs err) | distinct conf | conf kind |", "|---|---|---|---|---|---|"]
    for name, m in sorted(report["methods"].items()):
        c = m["calibration"]
        lines.append(f"| {name} | {c['n']} | {_f(c['ece'])} | {_f(c['conf_abs_err_r'])} | {c['distinct_conf']} | {m['conf_kind']} |")
    lines += ["", "## Splits (rms / bias / miss rate at 8 m and 20 m)", ""]
    for key, vals in sorted(report["splits"].items()):
        lines += [f"### {key}", "", "| value | n | method | 8 m rms | 8 m bias | 8 m miss | 20 m rms | 20 m bias | 20 m miss |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for val, s in sorted(vals.items()):
            for name, m in sorted(s["methods"].items()):
                a, b = m["at_8m"], m["at_20m"]
                lines.append(f"| {val} | {s['n_frames']} | {name} | {_f(a['rms_m'])} | {_f(a['bias_m'])} | {_f(a['miss_rate'])} | "
                             f"{_f(b['rms_m'])} | {_f(b['bias_m'])} | {_f(b['miss_rate'])} |")
        lines.append("")
    lines += ["## Definitions", ""] + [f"- {k}: {v}" for k, v in sorted(report["definitions"].items())]
    lines += ["", "UNPROVEN (report-only): no pass bar; numbers on recorded data come from an IQU45 run."]
    return "\n".join(lines) + "\n"
