#!/usr/bin/env python3
"""c017 warp AC W1 checker (docs/c017_sim_stamp_prereg.md, Amendment 1 A6; moved from #365 by GVD's 08:53 AM CST ruling).

    scripts/c017_warp_check.py <clip_dir> --summary <summary.json>

W1: the clip warp ratio (median warped/unwarped flicker residual over same-camera pairs, gvd/rv-diff-temporal
summary.json -> warp_validation.median_ratio_warped_over_unwarped) must be <= 0.50 on a FRESH IQU45 recording made with
--sim-stamp on, with the temporal eval's pose source set to each camera's sim stamp (python.data.sim_stamp.pose_at_cam;
"wide"/none frames use the row pose). Recipe for the summary: scripts/rv_diffuse_temporal_eval.py on gvd/rv-diff-temporal with
ClipGeo.c2w patched to take the pose at cam_sim_t (same pattern as logs/rv_pose/measure_warp.py). That tooling is not on main (it needs GT depth,
the clip loader and ClipGeo from #364), and this script does NOT reimplement it (Amendment 5 F4): the ratio comes in as a file and is never
re-measured here, so this script NEVER exits 0 or 1. It gates everything else (binding, clip, pin, coverage, declared ages / probe results) and prints the
supplied ratio as UNVERIFIED. The W1 verdict is an independent re-measure of the ratio from the raw IQU45 frames with the pinned eval tool.

The summary must carry (Amendment 4 B2): clip_state_sha256 (sha256 of the clip's state.jsonl), pose_source "sim_stamp", sim_stamp_module_sha256 (python/data/sim_stamp.py
at the clip's code_sha), usable_share (matches the clip within 0.001) and warp_validation.pair_ratios (median recomputed; every ratio finite and > 0; >= 20). That binds the verdict
to the clip, the stamped-pose source and the usable share; it does not authenticate the file, so a human still reads the eval run.

Declared ages (Amendment 5 F1 / 5b): every stamp carries sim_state_age_s, sim_render_age_s, sim_rate_max_s and optionally a probe reference (path + sha256). Without a
verified reference to probe results (P-A State age, P-B render age, P-R rate ceiling) whose measured maxima the declared values cover, the recording is NOT JUDGED,
whatever the values (below the committed floor: refused; at/above it: unproven).

Exit 3 NOT JUDGED always today (0 PASS and 1 FAIL are reserved for a future re-measuring implementation). Every reason is printed; unreadable inputs and internal errors are 3.
IQU45 provenance cannot be verified here; it is printed as unverified. Not exit 0 on clip015 (no stamps).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data import sim_stamp  # noqa: E402

WARP_AC = 0.50
MIN_COVERAGE = 0.50  # of side-camera frames with a usable sim stamp (read/repeat); RATIFIED by GVD 10:49 AM CT Dec 15 (below it: NOT JUDGED)
MIN_PAIRS = 20  # RATIFIED by GVD 10:49 AM CT Dec 15 (below it: NOT JUDGED)
SIDE_CAMS = ("pillarL", "pillarR", "repeatL", "repeatR", "rear", "chase")
PASS, FAIL, NOT_JUDGED = 0, 1, 3


def _load_rows(path: Path) -> list[dict]:
    """state.jsonl rows; ValueError on anything that is not a JSON object per line (the caller maps it to NOT JUDGED)."""
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"line {n} is not a JSON object")
            rows.append(row)
    return rows


def _pin_has_module(sha: str, repo: Path) -> bool:
    r = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{sha}:python/data/sim_stamp.py"], capture_output=True, text=True)
    return r.returncode == 0


def _module_sha256(sha: str, repo: Path) -> str | None:
    r = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:python/data/sim_stamp.py"], capture_output=True)
    return hashlib.sha256(r.stdout).hexdigest() if r.returncode == 0 else None


def _num(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _check_summary(sm, state_sha: str | None, share: float | None, code_sha: str | None, repo: Path, why: list[str]) -> float | None:
    """Binding of the temporal-eval summary to THIS clip (Amendment 4 B2). Returns the verified median ratio or None (reasons appended)."""
    if not isinstance(sm, dict):
        why.append("summary unreadable (not a JSON object)")
        return None
    wv = sm.get("warp_validation") if isinstance(sm.get("warp_validation"), dict) else {}
    if not any(k in sm for k in ("clip_state_sha256", "pose_source", "sim_stamp_module_sha256", "usable_share")) or "pair_ratios" not in wv:
        why.append("summary is not bound to a clip: it needs clip_state_sha256, pose_source, sim_stamp_module_sha256, usable_share and warp_validation.pair_ratios")
    ratio, n, pairs = wv.get("median_ratio_warped_over_unwarped"), wv.get("n_pairs_ratio"), wv.get("pair_ratios")
    if _num(ratio) is None and isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
        why.append(f"warp ratio {ratio!r} is not finite")  # nan / inf
    elif _num(ratio) is None:
        why.append("summary has no numeric warp_validation.median_ratio_warped_over_unwarped")
    elif ratio <= 0:
        why.append(f"warp ratio {ratio!r} is not > 0")
    if not isinstance(n, int) or isinstance(n, bool) or n < MIN_PAIRS:
        why.append(f"summary has {n!r} ratio pairs (< {MIN_PAIRS})")
    if "pair_ratios" in wv:
        if not isinstance(pairs, list) or any(_num(x) is None or x <= 0 for x in pairs):
            why.append("pair_ratios must be a list of finite ratios > 0")
        else:
            if isinstance(n, int) and n != len(pairs):
                why.append(f"n_pairs_ratio {n} != len(pair_ratios) {len(pairs)}")
            if _num(ratio) is not None and pairs and abs(statistics.median(pairs) - ratio) > 1e-6:
                why.append(f"median of pair_ratios {statistics.median(pairs):.6f} != reported median {ratio!r}")
    if any(k in sm for k in ("clip_state_sha256", "pose_source", "sim_stamp_module_sha256", "usable_share")):
        if state_sha is not None and sm.get("clip_state_sha256") != state_sha:
            why.append("summary clip_state_sha256 does not match this clip's state.jsonl")
        if sm.get("pose_source") != "sim_stamp":
            why.append(f"summary pose_source is {sm.get('pose_source')!r}, not 'sim_stamp'")
        if code_sha and _pin_has_module(code_sha, repo) and sm.get("sim_stamp_module_sha256") != _module_sha256(code_sha, repo):
            why.append("summary sim_stamp_module_sha256 does not match python/data/sim_stamp.py at the clip's code_sha (module)")
        us = _num(sm.get("usable_share"))
        if us is None or (share is not None and abs(us - share) > 0.001):
            why.append(f"summary usable_share {sm.get('usable_share')!r} does not match the clip's {share if share is None else round(share, 4)!r} (usable_share)")
    if why:
        return None
    return float(ratio)


def judge(clip_dir: Path, summary: Path | None, repo: Path = ROOT) -> tuple[int, list[str], dict]:
    """Exit code, reasons, info. Every unreadable input or gate is NOT JUDGED (never an exception, never FAIL)."""
    why: list[str] = []
    info: dict = {"provenance": "IQU45 not verifiable by this script",
                  "binding": "summary is bound to the clip by hash, pose source and usable share; it is not authenticated"}
    clip_dir = Path(clip_dir)
    state = clip_dir / "state.jsonl"
    rows: list[dict] = []
    state_sha = share = code_sha = None
    if not state.is_file():
        why.append(f"no recording: {state} missing")
    else:
        try:
            raw = state.read_bytes()
            state_sha = hashlib.sha256(raw).hexdigest()
            rows = _load_rows(state)
        except (ValueError, OSError):
            rows = []
            why.append("state.jsonl unreadable (corrupt JSON, not rows of objects, or I/O error)")
        else:
            side = [(k, c) for k, r in enumerate(rows) for c in (r.get("cams") or {}) if c in SIDE_CAMS]
            usable = sum(sim_stamp.cam_sim_t(rows[k], c) is not None for k, c in side)
            wide = sum(((rows[k]["cams"][c]).get("sim_how") == "wide") for k, c in side)
            share = usable / len(side) if side else 0.0
            info.update(side_frames=len(side), usable=usable, wide=wide)
            if share < MIN_COVERAGE:
                why.append(f"usable sim stamps on {usable}/{len(side)} side-camera frames ({share:.2f} < {MIN_COVERAGE}); wide {wide}")
    cj = clip_dir / "collect.json"
    if not cj.is_file():
        why.append("collect.json missing (no code pin)")
    else:
        try:
            pin = json.loads(cj.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            pin = {}
        pin = pin if isinstance(pin, dict) else {}
        sha = pin.get("code_sha")
        if not sha or not isinstance(sha, str):
            why.append("collect.json has no code_sha")
        elif pin.get("code_dirty") is not False:
            why.append(f"code pin dirty or unknown (code_dirty={pin.get('code_dirty')!r})")
        elif not _pin_has_module(sha, repo):
            why.append(f"code_sha {sha[:10]} does not contain python/data/sim_stamp.py (or is unknown here)")
        else:
            code_sha = sha
    ratio = None
    if summary is None or not Path(summary).is_file():
        why.append("no temporal warp summary (--summary summary.json from the temporal eval run on this clip)")
    else:
        try:
            sm = json.loads(Path(summary).read_text(encoding="utf-8"))
        except (ValueError, OSError):
            sm = None
            why.append("summary unreadable (corrupt JSON or I/O error)")
        if sm is not None:
            ratio = _check_summary(sm, state_sha, share, code_sha, repo, why)
            if isinstance(sm, dict):
                info["ratio"] = (sm.get("warp_validation") or {}).get("median_ratio_warped_over_unwarped") if isinstance(sm.get("warp_validation"), dict) else None
    if rows:
        gate_why, gate_info = sim_stamp.ages_gate([m for r in rows for m in (r.get("cams") or {}).values()], clip_dir, repo)
        why.extend(gate_why)
        info.update(gate_info)
        rate_why, rate_info = sim_stamp.observed_rate_gate(rows)
        why.extend(rate_why)
        info.update(rate_info)
    if ratio is not None:
        info["supplied_ratio_unverified"] = ratio
        why.append(f"ratio not re-measured: the supplied value {ratio} is UNVERIFIED (limit <= {WARP_AC}); a verdict needs an independent re-measure from the raw "
                   "IQU45 frames with the pinned eval tool (gvd/rv-diff-temporal, #364), which this script does not reimplement")
    return NOT_JUDGED, why, info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip_dir")
    ap.add_argument("--summary", default=None)
    a = ap.parse_args(argv)
    try:
        code, why, info = judge(Path(a.clip_dir), Path(a.summary) if a.summary else None)
    except Exception as exc:  # noqa: BLE001 - a crash must never read as FAIL (exit 1)
        import traceback

        traceback.print_exc(file=sys.stderr)
        code, why, info = NOT_JUDGED, [f"internal error, nothing judged: {exc!r}"], {}
    word = {PASS: "PASS", FAIL: "FAIL", NOT_JUDGED: "NOT JUDGED"}[code]
    print(f"c017 W1 warp <= {WARP_AC}: {word}")
    for line in why:
        print("  -", line)
    print("  info:", json.dumps(info, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
