#!/usr/bin/env python3
"""Learned lane head vs the Hough fallback on held-out .npz frames: same frames, same mask (CPU, offline).

    py -3 scripts/eval_lane_vs_hough.py --npz-dir <held-out dir> [--onnx <scene onnx>] --out <prefix>

Writes ``<prefix>.json`` and ``<prefix>.md`` (deterministic: no clock in either).
Hough runs offline on the recorded pixels (``lanes_from_view``; the drive log has
no Hough lane x in scene mode). The learned head is offline inference through
``LearnedLaneSelector``; without a usable ``--onnx`` every learned frame is a
miss. Report-only: exit 0 on a completed eval. Sample format and definitions:
``python/debug/lane_vs_hough_eval.py``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_learned_lanes import load_samples  # noqa: E402
from python.debug.lane_vs_hough_eval import evaluate, to_json, to_md  # noqa: E402


def default_predictors(onnx: str | None) -> tuple[dict, str]:
    from python.perception.lane_select import LearnedLaneSelector
    from python.perception.lanes import lanes_from_view

    selector = LearnedLaneSelector(onnx or None)
    gated = LearnedLaneSelector(None, runtime_factory=lambda _p: None)  # Hough + paint gate

    def learned(s):
        sel = selector.select(s.get("main"), s.get("stitch"), strip=s.get("strip"), dt_s=0.05)
        # A fallback or paint-gated tick is not a learned prediction.
        return (sel.result, "") if sel.source == "learned" else (None, str(sel.source))

    def hough(s):
        return lanes_from_view(s.get("main"), s.get("stitch"))

    def hough_gated(s):
        return gated.select(s.get("main"), s.get("stitch")).result

    return {"learned": learned, "hough": hough, "hough_gated": hough_gated}, selector.describe()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--onnx", default="")
    ap.add_argument("--out", required=True, help="output prefix: writes <out>.json and <out>.md")
    args = ap.parse_args(argv)
    samples = load_samples(Path(args.npz_dir))
    predictors, model = default_predictors(args.onnx)
    report = evaluate(samples, predictors, model=model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(to_json(report), encoding="utf-8", newline="\n")
    Path(str(out) + ".md").write_text(to_md(report), encoding="utf-8", newline="\n")
    fr = report["frames"]
    print(f"[GVD] lane vs hough: {fr['n_scored_frames']} frames scored of {fr['counts']['samples']}; "
          f"wrote {out}.json and {out}.md (report-only)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
