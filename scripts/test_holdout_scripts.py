#!/usr/bin/env python3
"""scripts/eval_onnx_holdout.py and scripts/cam_hold_report.py read the #326 whole-clip holdout split.

Spec: /workspace/shared-cache/handoffs/holdout_scripts_assign.md. Both scripts rebuilt the holdout with the old #187
tail-block ``pass_plan``. With ``--holdout-clips`` (same flag and default as train_scene) they must pick exactly the
``holdout_split.split_by_clip`` eval set; without it the old split is unchanged.

Recordings: the #326 wiring fixture's clips (clip_a / clip_b, same ego/map layout), written without cv2 (see _make_clip).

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
import math
import json
import io
import sys
import tempfile
from pathlib import Path

from gvd_test_env import skip_check  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# Same clips as the #326 wiring fixture (test_holdout_split_wiring._make_clip: clip_a x 0.., clip_b x 5000.., same map),
# but the PNG frames are written with zlib: that fixture encodes them with cv2, which the offline suite's isolated HOME
# does not see (user site-packages), and the row selection only checks the PNG signature.
MAP = "west_coast_usa"
X0 = {"clip_a": 0.0, "clip_b": 5000.0, "clip_c": 3.0}
N_ROWS = 200
PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png(width: int = 64, height: int = 48) -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes([90, 120, 60] * width) for _ in range(height))
    return (PNG_SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def _make_clip(parent: Path, name: str) -> Path:
    root = parent / f"{name}_{MAP}"
    cam = root / "raw" / "main"
    cam.mkdir(parents=True)
    png = _png()
    state, gt = [], []
    for index in range(N_ROWS):
        (cam / f"{index:06d}.png").write_bytes(png)
        state.append({
            "i": index, "t": float(index) * 0.1, "dt_s": None if index == 0 else 0.1,
            "segment": f"{MAP}#0", "cams": {"main": {"file": f"raw/main/{index:06d}.png", "t": float(index) * 0.1}},
            "wheel": {"steer": 0.1}, "pedals": {"throttle": 0.2, "brake": 0.0},
            "ego": {"pos": [X0[name] + float(index), 0.0, 100.0], "speed_mps": 10.0}, "map": MAP,
        })
        center = 0.6 * math.sin(index / 9.0)
        lane = []
        for _ in range(4):
            lane += [center, center - 1.8, center + 1.8]
        gt.append({"i": index, "t": float(index) * 0.1,
                   "tech": {"lane_gt": lane + [0.0, 1.0], "lane_gt_valid": [1.0] * 14, "speed_mps": 10.0}})
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in state) + "\n", encoding="utf-8")
    (root / "gt.jsonl").write_text("\n".join(json.dumps(r) for r in gt) + "\n", encoding="utf-8")
    return root


def _clips(tmp: Path, names=("clip_a", "clip_b")) -> dict[str, Path]:
    return {n: _make_clip(tmp, n) for n in names}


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

    try:
        # both mains resolve --holdout-blocks through train_scene (pre-existing), which imports cv2
        import cv2  # noqa: F401
    except ImportError:
        skip_check("cli_flags_and_refusals", "cv2 not installed (train_scene imports it)")
        return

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


def _mid_gap_clip(tmp: Path) -> Path:
    """clip_a with rows 90..99 without a usable ego pose: #326 excludes them, so the eval rows are two runs (0..89, 100..199)."""
    root = _clips(tmp, ("clip_a",))["clip_a"]
    path = root / "state.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in lines[90:100]:
        row["ego"] = {"pos": [float("nan"), 0.0, 100.0]}
    path.write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")
    return root


class _FakeOnnx:
    """Stands in for OnnxRows: no graph, lane_gt output zeros. Records nothing but lets evaluate() run its row loop."""

    def __init__(self, path) -> None:
        self.meta: dict = {}
        self.inputs: dict = {}
        self.outputs = ["lane_gt"]
        self.scale = 1.0
        self.cam_age = False
        self.cond_dim = 0

    def fresh(self) -> dict:
        return {}

    def step(self, frame, row, state):
        import numpy as np

        return {"lane_gt": np.zeros(14, dtype=np.float32)}, {}


def check_evaluate_forwards_clips() -> None:
    """M16: evaluate(holdout_clips=...) scores the #326 whole-clip holdout, not the old #187 tail block."""
    import eval_onnx_holdout as E

    real = E.OnnxRows
    E.OnnxRows = _FakeOnnx
    try:
        with tempfile.TemporaryDirectory() as td:
            root = _clips(Path(td), ("clip_a",))["clip_a"]
            rows, res = _expected(root, ("clip_a",))
            on = E.evaluate(root, "fake.onnx", cams=("main",), holdout_blocks=1, holdout_clips=("clip_a",))
            off = E.evaluate(root, "fake.onnx", cams=("main",), holdout_blocks=1)
    finally:
        E.OnnxRows = real
    assert on["holdout_rows"] == len(res.eval) == len(rows), (on["holdout_rows"], len(res.eval))
    assert off["holdout_rows"] < on["holdout_rows"], (off["holdout_rows"], on["holdout_rows"])
    print(f"S7 evaluate: holdout_clips=clip_a -> holdout_rows={on['holdout_rows']} == split_by_clip eval; flag off {off['holdout_rows']} OK")


def check_eval_main_forwards_clips_and_refuses_cells() -> None:
    """M18: eval main passes --holdout-clips to evaluate(). M12: eval main exits 2 for --holdout-clips + --holdout-cells-file."""
    import eval_onnx_holdout as E

    try:
        import cv2  # noqa: F401
    except ImportError:
        skip_check("eval_main_forwards_clips_and_refuses_cells", "cv2 not installed (train_scene imports it)")
        return
    seen: list[dict] = []
    stub_result = {"selection": "stub", "holdout_rows": 0, "slices": 0, "rows_sha": "x", "step": 0, "epoch": 0, "n": 0,
                   "r": 0.0, "rms": 0.0, "rms_mean": 0.0, "bias": 0.0, "pred_mean": 0.0, "pred_std": 0.0, "eval_chunk": 16}

    def stub(*args, **kwargs):
        seen.append(kwargs)
        return dict(stub_result)

    real = E.evaluate
    with tempfile.TemporaryDirectory() as td:
        root = str(_clips(Path(td), ("clip_a",))["clip_a"])
        E.evaluate = stub
        try:
            rc, text = _cli(E.main, ["--strips", root, "--onnx", "fake.onnx", "--holdout-clips", "clip_a",
                                     "--holdout-buffer-m", "7.5"])
        finally:
            E.evaluate = real
        assert rc == 0 and len(seen) == 1, (rc, text, seen)
        assert tuple(seen[0].get("holdout_clips") or ()) == ("clip_a",), seen[0].get("holdout_clips")
        assert float(seen[0].get("holdout_buffer_m")) == 7.5, seen[0].get("holdout_buffer_m")
        cells = Path(td) / "cells.json"
        cells.write_text("{}", encoding="utf-8")
        rc, text = _cli(E.main, ["--strips", root, "--onnx", "missing.onnx", "--holdout-clips", "clip_a",
                                 "--holdout-cells-file", str(cells)])
        assert rc == 2 and "separate modes" in text, (rc, text)
    print("S8 eval main: --holdout-clips/--holdout-buffer-m reach evaluate(); clips + cells-file -> exit 2 OK")


def check_mid_gap_two_holdout_runs() -> None:
    """M07 / M08 / C10: a no-pose gap inside the holdout clip splits the eval rows into two holdout runs."""
    from cam_hold_report import report
    from eval_onnx_holdout import holdout_rows
    from python.data.cam_hold import plan_labels

    with tempfile.TemporaryDirectory() as td:
        root = _mid_gap_clip(Path(td))
        rows, res = _expected(root, ("clip_a",))
        shared: dict = {}
        slices, _ = holdout_rows(root, cams=("main",), holdout_blocks=1, holdout_clips=("clip_a",), plan_out=shared)
        sizes = [len(s) for s in slices]
        assert sizes == [90, 100], sizes
        assert sum(sizes) == len(res.eval) == 190, (sizes, len(res.eval))
        labels = plan_labels(shared["plan"])
        assert labels.get(89) != labels.get(100), (labels.get(89), labels.get(100))
        out = report(root, cams=("main",), holdout_blocks=1, holdout_clips=("clip_a",))
        assert out["rows"]["holdout"] == 190, out["rows"]
    print(f"S9 mid-gap: holdout slices {sizes} (2 runs, cam-hold label changes across the gap); report holdout "
          f"{out['rows']['holdout']} == both runs OK")


def _p5_rows() -> list[dict]:
    """Skeptic probe P5: one root whose rows carry clip ids; held-out clips A (0..19) and B (20..39) are adjacent."""
    rows = []
    for k in range(60):
        rows.append({"i": k, "map": "m", "ego": {"pos": [float(k), 0.0, 0.0]}, "clip": "A" if k < 20 else ("B" if k < 40 else "T")})
    for k in range(60, 120):
        rows.append({"i": k, "map": "m", "ego": {"pos": [1000.0 + k, 0.0, 0.0]}, "clip": "T"})
    return rows


def check_p5_adjacent_clips_split_like_326() -> None:
    """S10: adjacent held-out clips are separate holdout runs, as in #326 clip_holdout_plan (one holdout item per eval clip run)."""
    import eval_onnx_holdout as E
    from python.train.holdout_split import clip_holdout_plan

    rows = _p5_rows()
    ours = E.clip_split_plan([dict(r) for r in rows], ("A", "B"), 10.0, Path("/nonexistent/x"))
    ref = clip_holdout_plan([dict(r) for r in rows], 32, 16, ("A", "B"), 10.0)
    hold = lambda plan: [[int(r["i"]) for r in it["rows"]] for it in plan if it["kind"] == "holdout"]  # noqa: E731
    ours_runs = [(r[0], r[-1]) for r in hold(ours)]
    ref_runs = [(r[0], r[-1]) for r in hold(ref)]
    assert ref_runs == [(0, 19), (20, 39)], ref_runs
    assert ours_runs == ref_runs, (ours_runs, ref_runs)
    assert hold(ours) == hold(ref)
    print(f"S10 P5 adjacent held-out clips: eval script holdout runs {ours_runs} == #326 clip_holdout_plan {ref_runs} OK")


CHECKS = [
    check_eval_onnx_holdout_clip_split,
    check_cam_hold_report_clip_split,
    check_flag_off_is_old_split,
    check_cli_flags_and_refusals,
    check_report_builds_plan_once,
    check_cam_hold_report_excluded_not_train,
    check_evaluate_forwards_clips,
    check_eval_main_forwards_clips_and_refuses_cells,
    check_mid_gap_two_holdout_runs,
    check_p5_adjacent_clips_split_like_326,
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


def test_evaluate_forwards_clips() -> None:
    check_evaluate_forwards_clips()


def test_eval_main_forwards_clips_and_refuses_cells() -> None:
    check_eval_main_forwards_clips_and_refuses_cells()


def test_mid_gap_two_holdout_runs() -> None:
    check_mid_gap_two_holdout_runs()


def test_p5_adjacent_clips_split_like_326() -> None:
    check_p5_adjacent_clips_split_like_326()
