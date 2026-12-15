#!/usr/bin/env python3
"""c017 live row (GVD ruling 10:22 AM CT, Amendment 4b): the stamped share of a FRESH --sim-stamp on recording must be >= 0.90.

    scripts/c017_stamp_share_check.py <clip_dir>

stamped share = camera frames (rows after the first) the loader resolves (python.data.sim_stamp.cam_sim_t) / all camera frames.
Exit 3 NOT JUDGED always (N4, Amendment 7: a share PASS needs a critic recompute from the raw frames; this script never exits 0 or 1), including: no recording, unreadable state.jsonl, no stamped frames at all (clip015, flag off), no clean
code pin that contains python/data/sim_stamp.py, declared ages / rate ceiling without a verified probe-results reference (Amendment 5 F1 / 5b: below the
committed floor refused, at/above it unproven; GVD 10:49: with the unproven defaults every stamp is wide, expected, on the IQU45 live-prove list), or an internal error.
Offline this share is report-only (scripts/test_sim_stamp.py prints it per seed). IQU45 provenance cannot be verified here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from python.data import sim_stamp  # noqa: E402
from scripts.c017_warp_check import _load_rows, _pin_has_module  # noqa: E402

FLOOR = 0.90
PASS, FAIL, NOT_JUDGED = 0, 1, 3


def judge(clip_dir: Path, repo: Path = ROOT) -> tuple[int, list[str], dict]:
    why: list[str] = []
    info: dict = {"provenance": "IQU45 not verifiable by this script"}
    clip_dir = Path(clip_dir)
    state = clip_dir / "state.jsonl"
    frames = usable = stamped = 0
    metas: list = []
    if not state.is_file():
        why.append(f"no recording: {state} missing")
    else:
        try:
            rows = _load_rows(state)
        except (ValueError, OSError):
            rows = []
            why.append("state.jsonl unreadable (corrupt JSON, not rows of objects, or I/O error)")
        else:
            for k, r in enumerate(rows):
                if k < 1:
                    continue
                for c, m in (r.get("cams") or {}).items():
                    if not isinstance(m, dict):
                        continue
                    frames += 1
                    stamped += "sim_how" in m
                    usable += sim_stamp.cam_sim_t(r, c) is not None
                    metas.append(m)
            if not stamped:
                why.append(f"no stamped frames among {frames} (recording made without --sim-stamp on)")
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
    if frames:
        gate_why, gate_info = sim_stamp.ages_gate(metas, clip_dir, repo)
        why.extend(gate_why)
        info.update(gate_info)
        rate_why, rate_info = sim_stamp.observed_rate_gate(rows)
        why.extend(rate_why)
        info.update(rate_info)
    share = usable / frames if frames else 0.0
    info.update(frames=frames, stamped=stamped, usable=usable, share=round(share, 4))
    if why:
        return NOT_JUDGED, why, info
    info["supplied_share_unverified"] = round(share, 4)
    return NOT_JUDGED, [f"share not re-derived by a critic: this script computed {share:.4f} (floor {FLOOR}) from the stamps themselves; a PASS needs a critic recompute from the raw frames"], info


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: c017_stamp_share_check.py <clip_dir>", file=sys.stderr)
        return 2
    try:
        code, why, info = judge(Path(argv[0]))
    except Exception as exc:  # noqa: BLE001 - a crash must never read as FAIL
        import traceback

        traceback.print_exc(file=sys.stderr)
        code, why, info = NOT_JUDGED, [f"internal error, nothing judged: {exc!r}"], {}
    print(f"c017 stamped share >= {FLOOR}: " + {0: "PASS", 1: "FAIL", 3: "NOT JUDGED"}[code])
    for line in why:
        print("  -", line)
    print("  info:", json.dumps(info, sort_keys=True))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
