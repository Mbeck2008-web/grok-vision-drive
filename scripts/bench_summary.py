#!/usr/bin/env python3
"""Recorder-bench summary.json: write it from the run dir, then fail closed if it is not valid.

The IQU45 loopprof runs finished ``collect_scene_lanes.py`` with exit 0 and never
wrote ``summary.json``, so the bench looked green and unique Hz could not be scored.
``collect_scene_lanes.py --bench-summary`` calls :func:`finalize_bench` after the
run (only when the run itself exited 0, so a failed collect keeps its own code).
A missing, unparseable, or incomplete summary prints one ``bench FAIL: ...`` line
and the run exits ``EXIT_BAD_SUMMARY`` (2).
"""
from __future__ import annotations

import hashlib
import json
import statistics as st
from collections import Counter
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_BAD_SUMMARY = 2

REQUIRED_TOP_KEYS = ("cams", "state_span_s", "active_s")
UNIQUE_HZ_KEYS = ("unique_hz", "unique_hz_span", "unique_hz_active")
CAMS = ["narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear"]
TARGET_HZ = 10.0


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def _stats(xs: list[float]) -> dict[str, float]:
    return {"mean": st.mean(xs), "p95": _pct(xs, 95), "max": max(xs)}  # type: ignore[dict-item]


def analyze_run(root: Path) -> dict[str, Any]:
    """Port of the IQU45 ``analyze.py``: per-cam unique Hz / dups / missing, loop and tick parts.

    Always emits the required top-level keys (values may be null) and a record for every camera.
    """
    root = Path(root)
    state = _jsonl(root / "state.jsonl")
    ticks = _jsonl(root / "ticks.jsonl")
    ts = [r["t"] for r in state if isinstance(r.get("t"), (int, float))]
    span = (max(ts) - min(ts)) if len(ts) > 1 else None
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    active = sum(g for g in gaps if g <= 1.0) if gaps else None
    res: dict[str, Any] = {
        "root": str(root),
        "state_rows": len(state),
        "tick_rows": len(ticks),
        "state_span_s": span,
        "active_s": active,
        "gaps_over_1s": sum(1 for g in gaps if g > 1.0),
    }

    dts = [r["dt"] for r in ticks if isinstance(r.get("dt"), (int, float)) and r["dt"] > 0]
    if dts:
        res["loop"] = {
            "n": len(dts),
            "hz_from_mean_dt": 1.0 / st.mean(dts),
            "dt_p95_s": _pct(dts, 95),
            "dt_max_s": max(dts),
            "frac_dt_over_0p2": sum(1 for d in dts if d > 0.2) / len(dts),
        }
        res["tick_parts"] = {
            k: _stats(xs)
            for k in ("poll_s", "veh_s", "submit_s", "sleep_s", "top_s", "other_s", "queue_depth")
            if (xs := [r[k] for r in ticks if isinstance(r.get(k), (int, float))])
        }
        res["tick_causes"] = dict(Counter(str(r["cause"]) for r in ticks if r.get("cause")).most_common(10))

    percam: dict[str, Any] = {}
    for cid in CAMS:
        d = root / "raw" / cid
        files = (
            sorted(
                (p for p in d.rglob("*") if p.is_file() and p.stem.isdigit() and p.suffix in (".png", ".npy")),
                key=lambda p: int(p.stem),
            )
            if d.is_dir()
            else []
        )
        prev, dup_prev = None, 0
        for p in files:
            h = hashlib.md5(p.read_bytes()).hexdigest()
            dup_prev += h == prev
            prev = h
        n = len(files)
        uniq = n - dup_prev
        exp = TARGET_HZ * active if active else None
        percam[cid] = {
            "target_hz": TARGET_HZ,
            "saved": n,
            "unique_consec": uniq,
            "unique_hz": uniq / active if active else None,
            "unique_hz_active": uniq / active if active else None,
            "unique_hz_span": uniq / span if span else None,
            "dup_consec": dup_prev,
            "dup_rate": dup_prev / n if n else None,
            "expected_at_target": exp,
            "missing_rate": ((exp - n) / exp) if exp else None,
        }
    res["cams"] = percam
    for key in ("span", "active"):
        vals = [v[f"unique_hz_{key}"] for v in percam.values() if v[f"unique_hz_{key}"] is not None]
        res[f"unique_hz_{key}_min"] = min(vals) if vals else None
    return res


def write_summary(root: Path) -> Path:
    """Analyze ``root`` and atomically write ``root/summary.json``."""
    dest = Path(root) / "summary.json"
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(json.dumps(analyze_run(root), indent=1, default=str), encoding="utf-8")
    tmp.replace(dest)
    return dest


def missing_keys(data: object) -> list[str]:
    if not isinstance(data, dict):
        return list(REQUIRED_TOP_KEYS)
    missing = [k for k in REQUIRED_TOP_KEYS if k not in data]
    cams = data.get("cams")
    if not isinstance(cams, dict) or not cams:
        return missing if "cams" in missing else [*missing, "cams"]
    for cid, rec in cams.items():
        if not isinstance(rec, dict):
            missing.append(f"cams.{cid}")
            continue
        if "saved" not in rec:
            missing.append(f"cams.{cid}.saved")
        if not any(k in rec for k in UNIQUE_HZ_KEYS):
            missing.append(f"cams.{cid}.unique_hz")
    return missing


def check_summary(path: Path) -> tuple[int, str]:
    """``(0, "")`` if valid, else ``(EXIT_BAD_SUMMARY, reason_line)``."""
    path = Path(path)
    if not path.is_file():
        return EXIT_BAD_SUMMARY, "bench FAIL: summary.json missing"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        data = None
    if not isinstance(data, dict):
        return EXIT_BAD_SUMMARY, "bench FAIL: summary.json unparseable"
    keys = missing_keys(data)
    if keys:
        return EXIT_BAD_SUMMARY, f"bench FAIL: summary.json missing keys={','.join(keys)}"
    return EXIT_OK, ""


def finalize_bench(run_dir: Path | None, *, write: bool = True) -> int:
    """End-of-bench hook: write ``summary.json`` (unless ``write`` is False), then require it.

    Prints one reason line on failure. Never raises: a bug here must not look like a green bench.
    """
    try:
        if run_dir is None:
            rc, reason = EXIT_BAD_SUMMARY, "bench FAIL: summary.json missing"
        else:
            if write:
                write_summary(run_dir)
            rc, reason = check_summary(Path(run_dir) / "summary.json")
    except Exception:
        rc, reason = EXIT_BAD_SUMMARY, "bench FAIL: summary.json unparseable"
    if rc != EXIT_OK:
        print(reason, flush=True)
    return rc
