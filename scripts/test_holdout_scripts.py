#!/usr/bin/env python3
"""scripts/eval_onnx_holdout.py and scripts/cam_hold_report.py read the #326 whole-clip holdout split.

Spec: /workspace/shared-cache/handoffs/holdout_scripts_assign.md. Both scripts rebuilt the holdout with the old #187
tail-block ``pass_plan``. With ``--holdout-clips`` (same flag and default as train_scene) they must pick exactly the
``holdout_split.split_by_clip`` eval set; without it the old split is unchanged.

Recordings: the #326 wiring fixture (``test_holdout_split_wiring._clips``: clip_a / clip_b / clip_c, real loader rows).

S1  eval_onnx_holdout.holdout_rows(holdout_clips=...) == split_by_clip eval rows, and differs from the old tail block.
S2  cam_hold_report.report(holdout_clips=...) holdout / train counts == split_by_clip eval / train counts.
S3  Flag off (default) and an empty --holdout-clips give the old #187 split, byte-identical slices.
S4  CLI: both parsers take --holdout-clips / --holdout-buffer-m (defaults "" / 10.0); an unknown clip or
    --holdout-clips with --holdout-cells-file exits 2 with a message.
S5  cam_hold_report builds the selection + plan once (no second pass_plan / selection pass).
S6  #326 ``excluded`` rows (no usable pose) are in neither the report's train nor its holdout group.
"""
from __future__ import annotations

import contextlib
import json
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from test_holdout_split_wiring import _clips  # noqa: E402


def _expected(root: Path, holdout: tuple[str, ...], buffer_m: float = 10.0):
    """The #326 split on the rows the scripts select from ``root`` (same selection as holdout_rows)."""
    from python.data.raw_frames import load_scene_rows
    from python.train.holdout_split import ensure_clip_ids, split_by_clip
    from python.train.scene_loader import select_training_rows

    state_rows = load_scene_rows(root)
    rows, _m, _e = select_training_rows(root, state_rows, cams=("main",), dropped={})
    rows = ensure_clip_ids(rows, [root])
    res = split_by_clip(rows, holdout, buffer_m)
    return rows, res


def check_eval_onnx_holdout_clip_split() -> None:
    from eval_onnx_holdout import holdout_rows

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a", "clip_b"))
        root = c["clip_a"]
        old, _ = holdout_rows(root, cams=("main",), holdout_blocks=1)
        new, _ = holdout_rows(root, cams=("main",), holdout_blocks=1, holdout_clips=("clip_a",))
        rows, res = _expected(root, ("clip_a",))
        want = [int(rows[k]["i"]) for k in res.eval]
        got = [int(r["i"]) for s in new for r in s]
        old_ids = [int(r["i"]) for s in old for r in s]
        assert sorted(got) == sorted(want) and len(want) == len(rows), (len(got), len(want), len(rows))
        assert len(old_ids) < len(want), (len(old_ids), len(want))
    print(f"S1 eval_onnx_holdout: --holdout-clips clip_a -> {len(got)} holdout rows == split_by_clip eval; "
          f"old #187 tail block was {len(old_ids)} OK")


def check_cam_hold_report_clip_split() -> None:
    from cam_hold_report import report

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a",))
        root = c["clip_a"]
        rows, res = _expected(root, ("clip_a",))
        old = report(root, cams=("main",), holdout_blocks=1)
        out = report(root, cams=("main",), holdout_blocks=1, holdout_clips=("clip_a",))
        assert out["rows"]["holdout"] == len(res.eval) == len(rows), (out["rows"], len(res.eval), len(rows))
        assert out["rows"]["train"] == len(res.train) == 0, (out["rows"], len(res.train))
        assert old["rows"]["holdout"] < out["rows"]["holdout"], (old["rows"], out["rows"])
        # black % is per group: the whole-clip holdout is scored over all 200 rows
        assert set(out["black_pct"]) == {"train", "holdout", "holdout_scored"}
    print(f"S2 cam_hold_report: holdout {out['rows']['holdout']} / train {out['rows']['train']} == split_by_clip eval / train "
          f"(clip_a held out whole); old #187 holdout was {old['rows']['holdout']} OK")


def check_cam_hold_report_excluded_not_train() -> None:
    """Rows with no usable ego pose are ``excluded`` by #326: neither train nor holdout in the report."""
    from cam_hold_report import report

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a",))
        root = c["clip_a"]
        path = root / "state.jsonl"
        lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        for row in lines[:10]:
            row["ego"] = {"pos": [float("nan"), 0.0, 100.0]}
        path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
        rows, res = _expected(root, ("clip_a",))
        out = report(root, cams=("main",), holdout_blocks=1, holdout_clips=("clip_a",))
        assert len(res.excluded) == 10, len(res.excluded)
        assert out["rows"]["holdout"] == len(res.eval) == len(rows) - 10, (out["rows"], len(res.eval))
        assert out["rows"]["train"] == len(res.train) == 0, (out["rows"], len(res.train))
    print("S6 cam_hold_report: 10 no-pose rows are excluded by #326 and counted in neither train nor holdout OK")


def check_flag_off_is_old_split() -> None:
    from cam_hold_report import report
    from eval_onnx_holdout import holdout_rows

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a",))
        root = c["clip_a"]
        base, base_text = holdout_rows(root, cams=("main",), holdout_blocks=1)
        same, same_text = holdout_rows(root, cams=("main",), holdout_blocks=1, holdout_clips=())
        ids = lambda sl: [[int(r["i"]) for r in s] for s in sl]  # noqa: E731
        assert ids(base) == ids(same) and base_text == same_text
        rep_base = report(root, cams=("main",), holdout_blocks=1)
        rep_same = report(root, cams=("main",), holdout_blocks=1, holdout_clips=())
        assert rep_base["rows"] == rep_same["rows"], (rep_base["rows"], rep_same["rows"])
        assert rep_base["rows"]["holdout"] == sum(len(s) for s in base)
    print("S3 flag off: holdout_clips=() gives the old #187 slices and report rows OK")


def _cli(module_main, argv) -> tuple[int, str]:
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = module_main(argv)
    except SystemExit as exc:
        rc = exc.code if isinstance(exc.code, int) else 1
    return int(rc or 0), out.getvalue()


def check_cli_flags_and_refusals() -> None:
    import cam_hold_report
    import eval_onnx_holdout

    for mod in (eval_onnx_holdout, cam_hold_report):
        ns = mod.build_parser().parse_args(["--strips", "x"] + (["--onnx", "y"] if mod is eval_onnx_holdout else []))
        assert ns.holdout_clips == "" and ns.holdout_buffer_m == 10.0, (mod.__name__, ns)
    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a",))
        root = str(c["clip_a"])
        rc, text = _cli(cam_hold_report.main, ["--strips", root, "--holdout-clips", "clip_zzz"])
        assert rc == 2 and "clip_zzz" in text, (rc, text)
        rc, text = _cli(eval_onnx_holdout.main, ["--strips", root, "--onnx", "missing.onnx", "--holdout-clips", "clip_zzz"])
        assert rc == 2 and "clip_zzz" in text, (rc, text)
        cells = Path(td) / "cells.json"
        cells.write_text("{}", encoding="utf-8")
        rc, text = _cli(cam_hold_report.main, ["--strips", root, "--holdout-clips", "clip_a", "--holdout-cells-file", str(cells)])
        assert rc == 2 and "separate modes" in text, (rc, text)
        rc, text = _cli(cam_hold_report.main, ["--strips", root, "--holdout-clips", "clip_a", "--json"])
        assert rc == 0, (rc, text)
    print("S4 cli: --holdout-clips '' / --holdout-buffer-m 10.0 defaults; unknown clip and clips+cells exit 2 OK")


def check_report_builds_plan_once() -> None:
    import cam_hold_report
    import python.train.continual as continual

    calls = {"n": 0}
    real = continual.pass_plan

    def counting(*a, **k):
        # _train_only_plan re-enters pass_plan with fraction=0.0; count only the callers' own split calls.
        if float(k.get("fraction", 1.0)) > 0.0:
            calls["n"] += 1
        return real(*a, **k)

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a",))
        continual.pass_plan = counting
        try:
            cam_hold_report.report(c["clip_a"], cams=("main",), holdout_blocks=1)
        finally:
            continual.pass_plan = real
    assert calls["n"] == 1, calls
    print("S5 cam_hold_report: one pass_plan call (selection + split built once) OK")


CHECKS = [
    check_eval_onnx_holdout_clip_split,
    check_cam_hold_report_clip_split,
    check_flag_off_is_old_split,
    check_cli_flags_and_refusals,
    check_report_builds_plan_once,
    check_cam_hold_report_excluded_not_train,
]


def main() -> None:
    for c in CHECKS:
        c()
    print("test_holdout_scripts: OK")


if __name__ == "__main__":
    main()


def test_eval_onnx_holdout_clip_split() -> None:
    check_eval_onnx_holdout_clip_split()


def test_cam_hold_report_clip_split() -> None:
    check_cam_hold_report_clip_split()


def test_flag_off_is_old_split() -> None:
    check_flag_off_is_old_split()


def test_cli_flags_and_refusals() -> None:
    check_cli_flags_and_refusals()


def test_report_builds_plan_once() -> None:
    check_report_builds_plan_once()


def test_cam_hold_report_excluded_not_train() -> None:
    check_cam_hold_report_excluded_not_train()
