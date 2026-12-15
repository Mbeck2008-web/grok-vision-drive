#!/usr/bin/env python3
"""c017 warp AC W1 checker (docs/c017_sim_stamp_prereg.md, Amendment 1 A6; moved from #365 by GVD's 08:53 AM CST ruling).

    scripts/c017_warp_check.py <clip_dir> --summary <summary.json>

W1: the clip warp ratio (median warped/unwarped flicker residual over same-camera pairs, gvd/rv-diff-temporal
summary.json -> warp_validation.median_ratio_warped_over_unwarped) must be <= 0.50 on a FRESH IQU45 recording made with
--sim-stamp on, with the temporal eval's pose source set to each camera's sim stamp (python.data.sim_stamp.pose_at_cam;
"wide"/none frames use the row pose). Recipe for the summary: scripts/rv_diffuse_temporal_eval.py on gvd/rv-diff-temporal with
ClipGeo.c2w patched to take the pose at cam_sim_t (same pattern as logs/rv_pose/measure_warp.py). That tooling is not on main, so the
ratio comes in as a file; this script gates everything else.

Exit 0 PASS, 1 FAIL (ratio > 0.50), 3 NOT JUDGED (every reason is printed). It exits 3 until a fresh recording with stamps, a clean
code pin that contains python/data/sim_stamp.py, enough usable stamps and a real warp summary all exist. IQU45 provenance cannot be
verified here; it is printed as unverified. Not exit 0 on clip015 (no stamps).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.data import sim_stamp  # noqa: E402

WARP_AC = 0.50
MIN_COVERAGE = 0.50  # of side-camera frames with a usable sim stamp (read/repeat)
MIN_PAIRS = 20
SIDE_CAMS = ("pillarL", "pillarR", "repeatL", "repeatR", "rear", "chase")
PASS, FAIL, NOT_JUDGED = 0, 1, 3


def _load_rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _pin_has_module(sha: str, repo: Path) -> bool:
    r = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{sha}:python/data/sim_stamp.py"], capture_output=True, text=True)
    return r.returncode == 0


def judge(clip_dir: Path, summary: Path | None, repo: Path = ROOT) -> tuple[int, list[str], dict]:
    why: list[str] = []
    info: dict = {"provenance": "IQU45 not verifiable by this script"}
    clip_dir = Path(clip_dir)
    state = clip_dir / "state.jsonl"
    rows: list[dict] = []
    if not state.is_file():
        why.append(f"no recording: {state} missing")
    else:
        rows = _load_rows(state)
        side = [(k, c) for k, r in enumerate(rows) for c in (r.get("cams") or {}) if c in SIDE_CAMS]
        usable = sum(sim_stamp.cam_sim_t(rows[k], c) is not None for k, c in side)
        wide = sum(((rows[k]["cams"][c]).get("sim_how") == "wide") for k, c in side)
        info.update(side_frames=len(side), usable=usable, wide=wide)
        cov = usable / len(side) if side else 0.0
        if cov < MIN_COVERAGE:
            why.append(f"usable sim stamps on {usable}/{len(side)} side-camera frames ({cov:.2f} < {MIN_COVERAGE}); wide {wide}")
    cj = clip_dir / "collect.json"
    if not cj.is_file():
        why.append("collect.json missing (no code pin)")
    else:
        try:
            pin = json.loads(cj.read_text(encoding="utf-8"))
        except ValueError:
            pin = {}
        sha = pin.get("code_sha")
        if not sha or not isinstance(sha, str):
            why.append("collect.json has no code_sha")
        elif pin.get("code_dirty") is not False:
            why.append(f"code pin dirty or unknown (code_dirty={pin.get('code_dirty')!r})")
        elif not _pin_has_module(sha, repo):
            why.append(f"code_sha {sha[:10]} does not contain python/data/sim_stamp.py (or is unknown here)")
    ratio = None
    if summary is None or not Path(summary).is_file():
        why.append("no temporal warp summary (--summary summary.json from the temporal eval run on this clip)")
    else:
        try:
            wv = json.loads(Path(summary).read_text(encoding="utf-8")).get("warp_validation") or {}
            ratio = wv.get("median_ratio_warped_over_unwarped")
            n = wv.get("n_pairs_ratio")
        except ValueError:
            ratio, n = None, None
        if not isinstance(ratio, (int, float)) or isinstance(ratio, bool):
            why.append("summary has no numeric warp_validation.median_ratio_warped_over_unwarped")
        elif not isinstance(n, int) or n < MIN_PAIRS:
            why.append(f"summary has {n!r} ratio pairs (< {MIN_PAIRS})")
    info["ratio"] = ratio
    if why:
        return NOT_JUDGED, why, info
    return (PASS if ratio <= WARP_AC else FAIL), [f"warp ratio {ratio} vs <= {WARP_AC}"], info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("clip_dir")
    ap.add_argument("--summary", default=None)
    a = ap.parse_args(argv)
    code, why, info = judge(Path(a.clip_dir), Path(a.summary) if a.summary else None)
    word = {PASS: "PASS", FAIL: "FAIL", NOT_JUDGED: "NOT JUDGED"}[code]
    print(f"c017 W1 warp <= {WARP_AC}: {word}")
    for line in why:
        print("  -", line)
    print("  info:", json.dumps(info, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
