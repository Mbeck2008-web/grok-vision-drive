#!/usr/bin/env python3
"""Recorder-bench summary gate and writer.

The IQU45 loopprof runs finished ``collect_scene_lanes.py`` with exit 0 and
never wrote ``summary.json``. The launch.bat / orch wrappers forwarded the
child's 0 and treated that as a successful bench, so unique Hz could not be
scored. This module is the last step of a recorder bench:

* ``python scripts/bench_summary.py --dir OUT`` analyzes the collect dir,
  writes ``OUT/summary.json``, then verifies it.
* ``python scripts/bench_summary.py --check --dir OUT`` only verifies.
* ``python scripts/bench_summary.py --dir OUT --wrap -- <cmd>`` runs the
  child first. A non-zero child rc is propagated unchanged (a leftover
  valid summary does not turn a failed collect into success). After a
  zero child, the summary is written (unless ``--check``) and verified.

Fail closed: no opt-in flag. A missing, unparseable, or incomplete
summary prints one reason line and exits 2.

Exit codes
----------
0   ``summary.json`` exists, parses as an object, and has the required keys.
2   ``EXIT_BAD_SUMMARY``: missing / unparseable / missing keys.
64  ``EXIT_USAGE``: bad invocation.
other  propagated child return code from ``--wrap``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics as st
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

EXIT_OK = 0
EXIT_BAD_SUMMARY = 2
EXIT_USAGE = 64

REQUIRED_TOP_KEYS = ("cams", "state_span_s", "active_s")
UNIQUE_HZ_KEYS = ("unique_hz", "unique_hz_span", "unique_hz_active")

CAMS = ["narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear"]

_REASON = "bench FAIL: summary.json"


def reason_missing() -> str:
    return f"{_REASON} missing"


def reason_unparseable() -> str:
    return f"{_REASON} unparseable"


def reason_missing_keys(keys: list[str]) -> str:
    return f"{_REASON} missing keys={','.join(keys)}"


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
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def parse_targets(target_json: str) -> dict[str, float]:
    presets = {
        "all10": {c: 10.0 for c in CAMS},
        "default": {
            "narrow": 10.0,
            "main": 10.0,
            "wide": 10.0,
            "pillarL": 2.0,
            "pillarR": 2.0,
            "repeatL": 1.0,
            "repeatR": 1.0,
            "rear": 1.0,
        },
    }
    if target_json in presets:
        return presets[target_json]
    raw = json.loads(target_json)
    if not isinstance(raw, dict):
        raise ValueError("targets must be a JSON object or all10|default")
    return {str(k): float(v) for k, v in raw.items()}


def analyze_run(root: Path, targets: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Port of the IQU45 ``analyze.py`` bench: per-cam unique/saved Hz, loop, ticks.

    Always emits the required top-level keys (values may be null) and a
    record for every camera in ``targets`` (default: all 8).
    """
    root = Path(root)
    targets = dict(targets) if targets is not None else parse_targets("all10")
    cam_ids = list(dict.fromkeys([*targets.keys(), *CAMS]))
    res: dict[str, Any] = {"root": str(root)}
    state = _jsonl(root / "state.jsonl")
    ticks = _jsonl(root / "ticks.jsonl")
    res["state_rows"] = len(state)
    res["tick_rows"] = len(ticks)
    ts = [r.get("t") for r in state if isinstance(r.get("t"), (int, float))]
    span = (max(ts) - min(ts)) if len(ts) > 1 else None
    res["state_span_s"] = span
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    active = sum(g for g in gaps if g <= 1.0) if gaps else None
    res["active_s"] = active
    res["gaps_over_1s"] = sum(1 for g in gaps if g > 1.0)
    res["row_hz_active"] = (len(ts) - 1) / active if active else None

    dts = [r.get("dt") for r in ticks if isinstance(r.get("dt"), (int, float)) and r.get("dt") > 0]
    if dts:
        hz = [1.0 / d for d in dts]
        res["loop"] = {
            "n": len(dts),
            "dt_mean_s": st.mean(dts),
            "hz_from_mean_dt": 1.0 / st.mean(dts),
            "hz_p5": _pct(hz, 5),
            "hz_p50": _pct(hz, 50),
            "dt_p95_s": _pct(dts, 95),
            "dt_p99_s": _pct(dts, 99),
            "dt_max_s": max(dts),
            "frac_dt_over_0p2": sum(1 for d in dts if d > 0.2) / len(dts),
        }
        parts: dict[str, Any] = {}
        for k in ("poll_s", "veh_s", "submit_s", "sleep_s", "top_s", "other_s"):
            xs = [r.get(k) for r in ticks if isinstance(r.get(k), (int, float))]
            if xs:
                parts[k] = {"mean": st.mean(xs), "p95": _pct(xs, 95), "max": max(xs)}
        res["tick_parts"] = parts
        res["tick_causes"] = dict(Counter(str(r.get("cause")) for r in ticks if r.get("cause")).most_common(10))
        for k in ("queue_depth", "queue_mb", "encode_s", "commit_s", "sim_dt"):
            xs = [r.get(k) for r in ticks if isinstance(r.get(k), (int, float))]
            if xs:
                res.setdefault("tick_other", {})[k] = {"mean": st.mean(xs), "p95": _pct(xs, 95), "max": max(xs)}
        res["tick_keys"] = sorted({k for r in ticks[:50] for k in r.keys()})

    cam_stamp: dict[str, dict[str, Any]] = defaultdict(lambda: {"rows": 0, "call_s": [], "sensor_t": []})
    for r in state:
        cams = r.get("cams") or r.get("cam_stamps") or {}
        if isinstance(cams, dict):
            for cid, s in cams.items():
                if isinstance(s, dict):
                    c = cam_stamp[cid]
                    c["rows"] += 1
                    if isinstance(s.get("call_s"), (int, float)):
                        c["call_s"].append(s["call_s"])
                    if isinstance(s.get("sensor_t"), (int, float)):
                        c["sensor_t"].append(s["sensor_t"])
    spreads: list[float] = []
    for r in state:
        cams = r.get("cams") or {}
        if not isinstance(cams, dict):
            continue
        mb = [
            s.get("mono_before")
            for k, s in cams.items()
            if k in CAMS and isinstance(s, dict) and isinstance(s.get("mono_before"), (int, float))
        ]
        ma = [
            s.get("mono_after")
            for k, s in cams.items()
            if k in CAMS and isinstance(s, dict) and isinstance(s.get("mono_after"), (int, float))
        ]
        if len(mb) >= 2 and ma:
            spreads.append(max(ma) - min(mb))
    res["read_window_s"] = {
        "n": len(spreads),
        "mean": st.mean(spreads) if spreads else None,
        "p95": _pct(spreads, 95),
        "max": max(spreads) if spreads else None,
        "note": "host-side read window across cams in one row (mono 15.6 ms resolution on Windows); NOT capture sync",
    }
    res["state_keys"] = sorted({k for r in state[:20] for k in r.keys()})

    raw = root / "raw"
    percam: dict[str, Any] = {}
    for cid in cam_ids:
        d = raw / cid
        files = (
            sorted(
                [p for p in d.rglob("*") if p.is_file() and p.stem.isdigit() and p.suffix in (".png", ".npy")],
                key=lambda p: int(p.stem),
            )
            if d.is_dir()
            else []
        )
        prev = None
        dup_prev = 0
        seen: set[str] = set()
        dup_any = 0
        nbytes = 0
        for p in files:
            b = p.read_bytes()
            nbytes += len(b)
            h = hashlib.md5(b).hexdigest()
            if h == prev:
                dup_prev += 1
            if h in seen:
                dup_any += 1
            seen.add(h)
            prev = h
        n = len(files)
        uniq_consec = n - dup_prev
        tgt = targets.get(cid)
        exp = tgt * active if (tgt is not None and active) else None
        cs = cam_stamp.get(cid, {})
        unique_hz_active = uniq_consec / active if active else None
        unique_hz_span = uniq_consec / span if span else None
        saved_hz_active = n / active if active else None
        saved_hz_span = n / span if span else None
        percam[cid] = {
            "target_hz": tgt,
            "saved": n,
            "saved_hz": saved_hz_active,
            "saved_hz_active": saved_hz_active,
            "saved_hz_span": saved_hz_span,
            "unique_consec": uniq_consec,
            "unique_hz": unique_hz_active,
            "unique_hz_active": unique_hz_active,
            "unique_hz_span": unique_hz_span,
            "dup_consec": dup_prev,
            "dup_rate": dup_prev / n if n else None,
            "dup_any_hash": dup_any,
            "expected_at_target": exp,
            "missing_vs_target": (exp - n) if exp is not None else None,
            "missing_rate": ((exp - n) / exp) if exp else None,
            "missing_rate_active": ((exp - n) / exp) if exp else None,
            "mb": nbytes / 1e6,
            "call_s_mean": st.mean(cs["call_s"]) if cs and cs["call_s"] else None,
            "call_s_p95": _pct(cs["call_s"], 95) if cs and cs["call_s"] else None,
            "sensor_t_n": len(cs["sensor_t"]) if cs else 0,
        }
    res["cams"] = percam
    uh_span = [v["unique_hz_span"] for v in percam.values() if v.get("unique_hz_span") is not None]
    uh_act = [v["unique_hz_active"] for v in percam.values() if v.get("unique_hz_active") is not None]
    res["unique_hz_span_min"] = min(uh_span) if uh_span else None
    res["unique_hz_span_max"] = max(uh_span) if uh_span else None
    res["unique_hz_active_min"] = min(uh_act) if uh_act else None
    res["unique_hz_active_max"] = max(uh_act) if uh_act else None
    res["total_mb"] = sum(v["mb"] for v in percam.values())
    collect = root / "collect.json"
    if collect.is_file():
        try:
            res["collect_progress"] = json.loads(collect.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
    return res


def write_summary(root: Path, dest: Path | None = None, targets: Mapping[str, float] | None = None) -> Path:
    """Analyze ``root`` and atomically write ``summary.json`` (or ``dest``)."""
    dest = Path(dest) if dest is not None else Path(root) / "summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = analyze_run(root, targets)
    text = json.dumps(payload, indent=1, default=str)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dest)
    return dest


def missing_keys(data: object) -> list[str]:
    if not isinstance(data, dict):
        return list(REQUIRED_TOP_KEYS)
    missing: list[str] = [k for k in REQUIRED_TOP_KEYS if k not in data]
    cams = data.get("cams")
    if not isinstance(cams, dict) or not cams:
        if "cams" not in missing:
            missing.append("cams")
        return missing
    for cid, rec in cams.items():
        label = f"cams.{cid}"
        if not isinstance(rec, dict):
            missing.append(label)
            continue
        if "saved" not in rec:
            missing.append(f"{label}.saved")
        if not any(k in rec for k in UNIQUE_HZ_KEYS):
            missing.append(f"{label}.unique_hz")
    return missing


def check_summary(path: Path) -> tuple[int, str]:
    """Return ``(0, "")`` if valid, else ``(EXIT_BAD_SUMMARY, reason_line)``."""
    path = Path(path)
    if not path.is_file():
        return EXIT_BAD_SUMMARY, reason_missing()
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return EXIT_BAD_SUMMARY, reason_unparseable()
    if not isinstance(data, dict):
        return EXIT_BAD_SUMMARY, reason_unparseable()
    keys = missing_keys(data)
    if keys:
        return EXIT_BAD_SUMMARY, reason_missing_keys(keys)
    return EXIT_OK, ""


def require_summary(path: Path) -> int:
    """Print one reason line on failure and return the exit code. Never raises."""
    try:
        rc, reason = check_summary(path)
    except Exception:
        # Fail closed: a bug in the checker must not look like a green bench.
        print(reason_unparseable(), flush=True)
        return EXIT_BAD_SUMMARY
    if rc != EXIT_OK:
        print(reason, flush=True)
    return rc


def summary_path(run_dir: Path | None, explicit: Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    if run_dir is not None:
        return Path(run_dir) / "summary.json"
    raise ValueError("need --dir or --summary")


def finalize_bench(
    run_dir: Path,
    *,
    summary: Path | None = None,
    targets: Mapping[str, float] | None = None,
    write: bool = True,
) -> int:
    """End-of-bench hook: optionally write ``summary.json``, then require it."""
    dest = summary_path(run_dir, summary)
    if write:
        try:
            write_summary(run_dir, dest, targets)
        except Exception:
            print(reason_unparseable(), flush=True)
            return EXIT_BAD_SUMMARY
    return require_summary(dest)


def wrap_and_finalize(
    cmd: list[str],
    run_dir: Path,
    *,
    summary: Path | None = None,
    targets: Mapping[str, float] | None = None,
    write: bool = True,
) -> int:
    """Run ``cmd``; propagate a non-zero child rc; otherwise finalize the bench."""
    if not cmd:
        print("bench FAIL: usage: --wrap requires a command after --", flush=True)
        return EXIT_USAGE
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        return int(proc.returncode)
    return finalize_bench(run_dir, summary=summary, targets=targets, write=write)


def _split_wrap(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1 :]
    return argv, []


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    head, child = _split_wrap(argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, help="collect output directory")
    p.add_argument("--summary", type=Path, help="summary.json path (default: DIR/summary.json)")
    p.add_argument("--targets", default="all10", help="all10, default, or a JSON object of cam:Hz")
    p.add_argument("--check", action="store_true", help="only verify an existing summary; do not write")
    p.add_argument("--wrap", action="store_true", help="run the command after --, then finalize")
    try:
        args = p.parse_args(head)
    except SystemExit as exc:
        code = exc.code
        return EXIT_USAGE if code not in (0, None) else EXIT_OK

    if args.dir is None and args.summary is None:
        print("bench FAIL: usage: need --dir or --summary", flush=True)
        return EXIT_USAGE
    if args.wrap and not child:
        print("bench FAIL: usage: --wrap requires a command after --", flush=True)
        return EXIT_USAGE

    run_dir = args.dir if args.dir is not None else (args.summary.parent if args.summary is not None else Path("."))
    try:
        targets = parse_targets(args.targets)
    except (ValueError, json.JSONDecodeError, TypeError) as exc:
        print(f"bench FAIL: usage: bad --targets ({exc})", flush=True)
        return EXIT_USAGE

    if args.wrap:
        return wrap_and_finalize(
            child,
            run_dir,
            summary=args.summary,
            targets=targets,
            write=not args.check,
        )
    return finalize_bench(run_dir, summary=args.summary, targets=targets, write=not args.check)


if __name__ == "__main__":
    raise SystemExit(main())
