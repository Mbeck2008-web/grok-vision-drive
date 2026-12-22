"""B4 shadow grader, report-only: one ``--no-engage`` drive log against painted GT.

The log is ``run_vision --drive-log PATH --drive-log-gt``: a header row (map,
model sha256 and ONNX metadata, commit, ``GVD_LIVE_TONE``, ``--no-engage``,
declared driver, the GT frame), then one row per supervisor tick with the
scene net's ``model_lane_x`` and ``gt_lane_x``, the painted-lane center at 8 m
from the training-label path (``lane_at`` -> ``tech_from_painted`` ->
``lane_x_from_vector``). A tick with no paint has ``gt_lane_x`` null and is
never scored as a centered lane.

Labels are made live by the same labeler code, not offline (shadow_run_spec
B2b): live GT has no hop mask, so this baseline is not comparable to
hop-masked training metrics.

Masks, each counted by reason: the row's own ``mask`` (string or list),
``scene_state`` (``scene_stop`` / ``scene_hold`` / ``scene_refused``), and,
derived offline from the logged pose and speed with the existing live/collector
rules, ``respawn`` (``live_hold.RespawnWatch``), ``settle`` for
``liveness.SETTLE_FLAG_S`` after a respawn, and ``impact``
(``liveness.ImpactWatch``). Junction and near-black frames are not in the log
and are reported as not masked.

Refusals: see ``refusals``. No pass bar: a scored log prints
``UNPROVEN (report-only)``.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[2]

MAP = "west_coast_usa"
# Merge of PR #169 (A2): GVD_LIVE_TONE opt-in removed. Logs from older commits are refused.
A2_MERGE = "df4798de7878b04827a4eca3f548311c56348f80"
NOT_MASKED = ("junction", "near_black")
LABEL = "first look (live GT), not spec baseline"
CAVEATS = (
    "live paint labels, no hop mask: not comparable to hop-masked training metrics",
    "tick pose, not the pose at frame_t (B1): GT is labelled at the tick, so frame age adds a lateral "
    "error of about 8 m x yaw_rate x frame_age_s at the 8 m point (frame_age_s printed below)",
    "junction and near-black frames are not masked",
)


def load_log(path: Path | str) -> tuple[list[dict], list[int], int]:
    """``(rows, bad line numbers, last non-empty line number)``. A bad line is not JSON or not an object."""
    rows: list[dict] = []
    bad: list[int] = []
    last = 0
    import json

    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for n, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            last = n
            try:
                raw = json.loads(text)
            except json.JSONDecodeError:
                bad.append(n)
                continue
            if isinstance(raw, dict):
                rows.append(raw)
            else:
                bad.append(n)
    return rows, bad, last
CMD_KEYS = ("steer_cmd", "throttle", "brake")


def not_engaged_reasons() -> frozenset[str]:
    """Command reasons a disengaged tick may carry: all are releases (brake 0 on Tech).

    ``not_engaged`` (``may_drive``), the run_vision guard stops that a disengaged
    ``BeamNGPyActuator.stop`` turns into a release, and the unknown-ego releases.
    Anything else (``ok``, an AEB hold, ``reverse``, an override, missing) is refused:
    those are the reasons that drive, or park-hold the car with brake 1.
    """
    from python.control.ego_speed import UNKNOWN_EGO_REASONS
    from python.train.scene_live import SCENE_SHAPE_HOLD

    return frozenset(
        {"not_engaged", "scene_lane_low", SCENE_SHAPE_HOLD, "scene_ckpt_low", "gt_lane_missing", "bus_mismatch"}
        | set(UNKNOWN_EGO_REASONS)
    )


def git_is_descendant(sha: Any) -> bool | None:
    """True when ``sha`` contains the A2 merge; None when it cannot be checked."""
    text = str(sha or "").strip()
    if not text:
        return None
    try:
        for ref in (A2_MERGE, text):
            got = subprocess.run(
                ["git", "-C", str(ROOT), "cat-file", "-e", f"{ref}^{{commit}}"],
                capture_output=True, timeout=20,
            )
            if got.returncode != 0:
                return None
        got = subprocess.run(
            ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", A2_MERGE, text],
            capture_output=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if got.returncode == 0:
        return True
    if got.returncode == 1:
        return False
    return None


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _single(v: Any) -> str | None:
    text = str(v or "").strip()
    if not text or text == "unknown" or "," in text:
        return None
    return text


def refusals(header: dict | None, ticks: list[dict], is_descendant: Callable[[Any], bool | None]) -> list[str]:
    if header is None:
        return ["no header row (log is not a shadow drive log)"]
    out: list[str] = []
    if header.get("map") != MAP:
        out.append(f"map {header.get('map')!r} is not {MAP}")
    meta = header.get("onnx_meta") if isinstance(header.get("onnx_meta"), dict) else {}
    if list(header.get("model_cams") or []) != ["main"]:
        out.append(f"model cams {header.get('model_cams')!r} are not main-camera only")
    if meta.get("gvd_ctl_cond"):
        out.append("model carries gvd_ctl_cond")
    origin = _single(meta.get("gvd_gt_origin"))
    if origin is None:
        out.append(f"model label frame gvd_gt_origin={meta.get('gvd_gt_origin')!r} is missing, unknown or mixed (E0)")
    if header.get("no_engage") is not True:
        out.append(f"header no_engage={header.get('no_engage')!r}: the run was not --no-engage")
    if str(header.get("gvd_live_tone") or "").strip():
        out.append("GVD_LIVE_TONE was set")
    anc = is_descendant(header.get("commit"))
    if anc is None:
        out.append(f"commit {header.get('commit')!r}: ancestry of the A2 merge cannot be checked")
    elif anc is False:
        out.append(f"commit {header.get('commit')!r} is not a descendant of the A2 merge")
    engaged = sum(1 for r in ticks if r.get("engaged") is True)
    unknown = sum(1 for r in ticks if not isinstance(r.get("engaged"), bool))
    if engaged:
        out.append(f"{engaged} tick(s) engaged")
    if unknown:
        out.append(f"{unknown} tick(s) with no engaged field")
    no_frame = sum(1 for r in ticks if _num(r.get("gt_lane_x")) is not None and not r.get("gt_origin"))
    if no_frame:
        out.append(f"{no_frame} tick(s) with a GT value and no gt_origin")
    frames = sorted({str(r.get("gt_origin")) for r in ticks if r.get("gt_origin") is not None})
    bad = [f for f in frames if f != origin]
    if origin is not None and bad:
        out.append(f"GT frame {','.join(bad)} differs from the model frame {origin}")
    nonzero = sum(1 for r in ticks if any((_num(r.get(k)) or 0.0) != 0.0 for k in CMD_KEYS))
    if nonzero:
        out.append(f"{nonzero} tick(s) with a nonzero steer/throttle/brake command")
    applied = sum(1 for r in ticks if r.get("cmd_applied") is not False)
    if applied:
        out.append(f"{applied} tick(s) with cmd_applied not false (applied or not logged)")
    allowed = not_engaged_reasons()
    reasons = sorted({str(r.get("cmd_reason")) for r in ticks if r.get("cmd_reason") not in allowed})
    if reasons:
        out.append(f"cmd_reason not a not-engaged release: {', '.join(reasons)}")
    if not ticks:
        out.append("no tick rows")
    return out


def _row_masks(rows: list[dict]) -> list[list[str]]:
    from python.collect.liveness import SETTLE_FLAG_S, ImpactWatch
    from python.sensors.live_hold import RespawnWatch

    watch = RespawnWatch()
    impact = ImpactWatch()
    settle_until: float | None = None
    prev_t: float | None = None
    out: list[list[str]] = []
    for row in rows:
        reasons: list[str] = []
        own = row.get("mask")
        for m in own if isinstance(own, list) else [own]:
            if m:
                reasons.append(str(m))
        scene = row.get("scene_state")
        if scene:
            reasons.append(f"scene_{scene}")
        t = _num(row.get("wall"))
        pos = row.get("pos")
        speed = _num(row.get("speed_mps"))
        vdata = SimpleNamespace(connected=True, vid=None, pos=pos, vel=None, speed_mps=speed, note="")
        hit = watch.observe(vdata, None, mono=t)
        if hit is not None:
            reasons.append("respawn")
            settle_until = None if t is None else t + SETTLE_FLAG_S
        elif settle_until is not None and t is not None and t < settle_until:
            reasons.append("settle")
        settling = bool(reasons and reasons[-1] in ("respawn", "settle"))
        dt = 0.0 if (t is None or prev_t is None) else t - prev_t
        if impact.update(dt, speed, settling=settling) is not None:
            reasons.append("impact")
        prev_t = t if t is not None else prev_t
        out.append(reasons)
    return out


def grade(
    rows: Iterable[dict],
    *,
    is_descendant: Callable[[Any], bool | None] = None,
    bad_lines: Iterable[int] = (),
    last_line: int = 0,
) -> dict:
    from python.debug.lane_targets import score_centers

    rows = [r for r in rows if isinstance(r, dict)]
    header = rows[0] if rows and rows[0].get("header") is True else None
    ticks = rows[1:] if header is not None else rows
    check = is_descendant if is_descendant is not None else git_is_descendant
    refused = refusals(header, ticks, check)
    bad_lines = sorted(int(n) for n in bad_lines)
    # A crash can tear the final line; anything torn before it could hide an engaged or applied tick.
    mid = [n for n in bad_lines if n != int(last_line)]
    if mid:
        refused.append(f"unreadable line(s) mid-file: {', '.join(str(n) for n in mid[:10])}")
    masks = _row_masks(ticks)
    masked: dict[str, int] = {}
    unscored = {"no_pred": 0, "no_gt": 0}
    pred, truth, ages = [], [], []
    for row, reasons in zip(ticks, masks):
        for r in reasons:
            masked[r] = masked.get(r, 0) + 1
        if reasons:
            continue
        p, g = _num(row.get("model_lane_x")), _num(row.get("gt_lane_x"))
        if p is None:
            unscored["no_pred"] += 1
        elif g is None:
            unscored["no_gt"] += 1
        else:
            pred.append(p)
            truth.append(g)
            age = _num(row.get("frame_age_s"))
            if age is not None:
                ages.append(age)
    err = sorted(abs(a - b) for a, b in zip(pred, truth))
    if ticks and not pred and not refused:
        refused.append("no scored ticks (every tick masked, or no prediction / no paint GT)")

    def _pct(q: float) -> float | None:
        if not err:
            return None
        return err[min(len(err) - 1, int(round(q * (len(err) - 1))))]

    ages.sort()
    walls = [w for w in (_num(r.get("wall")) for r in ticks) if w is not None]
    span = walls[-1] - walls[0] if len(walls) > 1 else 0.0
    h = header or {}
    return {
        "label": LABEL,
        "refused": refused,
        "bad_lines": bad_lines,
        "torn_last_line": bool(bad_lines) and bad_lines[-1] == int(last_line),
        "ticks": len(ticks),
        "span_s": span,
        "hz": (len(walls) - 1) / span if span > 0 else None,
        "header": {k: h.get(k) for k in ("map", "model_path", "model_sha256", "model_cams", "commit",
                                         "declared_driver", "no_engage", "gt_origin")},
        "gvd_gt_origin": ((h.get("onnx_meta") or {}) if isinstance(h.get("onnx_meta"), dict) else {}).get("gvd_gt_origin"),
        "masked": masked,
        "masked_ticks": sum(1 for m in masks if m),
        "unscored": unscored,
        "not_masked": list(NOT_MASKED),
        "scored": len(pred),
        "score": None if refused else score_centers(pred, truth),
        "abs_err_m": None if refused else {"median": _pct(0.5), "p90": _pct(0.9), "max": err[-1] if err else None},
        "cmd_reasons": _count(str(r.get("cmd_reason")) for r in ticks),
        "frame_age_s": {"n": len(ages), "median": _median(ages), "p90": _q(ages, 0.9), "max": ages[-1] if ages else None},
        "caveats": list(CAVEATS),
    }


def _median(v: list[float]) -> float | None:
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2.0


def _q(v: list[float], q: float) -> float | None:
    """Nearest-rank on sorted ``v``."""
    if not v:
        return None
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def _count(items: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in items:
        out[k] = out.get(k, 0) + 1
    return out


def _f(v: Any) -> str:
    return "-" if v is None else f"{v:.4f}"


def render(rep: dict) -> str:
    h = rep["header"]
    lines = [
        f"[GVD] shadow report, {rep['label']}: {rep['ticks']} ticks over {rep['span_s']:.1f} s ({_f(rep['hz'])} Hz)",
        f"  map={h.get('map')} model={h.get('model_path')} sha256={h.get('model_sha256')} cams={h.get('model_cams')}",
        f"  gvd_gt_origin={rep['gvd_gt_origin']} gt_origin={h.get('gt_origin')} commit={h.get('commit')} "
        f"declared_driver={h.get('declared_driver')} no_engage={h.get('no_engage')}",
    ]
    if rep.get("torn_last_line"):
        lines.append(f"  torn last line {rep['bad_lines'][-1]} (crash tail): skipped")
    if rep["refused"]:
        lines += [f"  REFUSED: {why}" for why in rep["refused"]]
        lines.append("  no score")
        return "\n".join(lines)
    s, e = rep["score"], rep["abs_err_m"]
    lines.append(
        f"  scored {rep['scored']} / {rep['ticks']}; masked {rep['masked_ticks']}: "
        + (", ".join(f"{k} {v}" for k, v in sorted(rep["masked"].items(), key=lambda kv: -kv[1])) or "none")
        + f"; unscored no_pred {rep['unscored']['no_pred']}, no_gt (no paint) {rep['unscored']['no_gt']}"
    )
    lines.append(f"  not masked (not in log): {', '.join(rep['not_masked'])}")
    lines.append(
        f"  lane_x 8 m vs paint: n={s['n']} rms={_f(s['rms'])} bias={_f(s['bias'])} r={_f(s['r'])} "
        f"rms_mean={_f(s['rms_mean'])} |err| median={_f(e['median'])} p90={_f(e['p90'])} max={_f(e['max'])} m"
    )
    fa = rep["frame_age_s"]
    lines.append(f"  frame_age_s over scored ticks: n={fa['n']} median={_f(fa['median'])} p90={_f(fa['p90'])} max={_f(fa['max'])}")
    lines.append(f"  cmd reasons: {rep['cmd_reasons']}")
    lines += [f"  caveat: {c}" for c in rep["caveats"]]
    lines.append("  UNPROVEN (report-only)")
    return "\n".join(lines)
