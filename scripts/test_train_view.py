#!/usr/bin/env python3
"""GVD Training tab (spec: /workspace/shared-cache/gvd-training-tab-spec.md).

* tail: appended rows show on the next poll only, a half-written line waits,
  a shrunk file starts over, bad / NaN lines are skipped.
* tolerance: one bad value does not drop its row's other values; other kinds are ignored.
* new run: a train row with a lower step than the one before resets the series.
* render: fixed size, idle on an empty folder, charts drawn when data exists.
* strip: newest val_worst epoch drawn as tiles equal to ``render_thumbnail``; corrupt JSON -> idle.
* thumbnail: ``render_thumbnail`` bytes equal what ``write_thumbnail`` wrote.
* read-only / create-only PNG / headless refusal of ``--follow``; follow loop with a stubbed window.
"""
# gvd-ci: requires torch
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "train_status"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def _append(path: Path, text: str) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)


def _train(step: int, loss: float, **extra) -> str:
    row = {"kind": "train", "t": 1.0e9 + step, "step": step, "epoch": 0, "loss": loss, "lr": 0.001,
           "grad_norm": 1.0, "step_s": 0.5, "heads": {"lane_gt": loss}, "nan": 0, "inf": 0}
    row.update(extra)
    return json.dumps(row) + "\n"


def _val(step: int, loss: float, r: float = 0.8) -> str:
    return json.dumps({"kind": "val", "t": 1.0e9 + step, "step": step, "epoch": 0, "loss": loss, "r": r,
                       "rms": 0.2, "bias": -0.01, "collapse": False}) + "\n"


def _worst(folder: Path, epoch: int, n: int = 3) -> list[dict]:
    from python.debug.lane_targets import LANE_GT_DIM

    frames = []
    for k in range(n):
        gt = np.zeros(LANE_GT_DIM)
        pred = np.zeros(LANE_GT_DIM)
        gt[0::3] = 0.2 * k
        pred[0::3] = -0.5 - 0.2 * k
        frames.append({"rank": k, "loss": 1.0 - 0.1 * k, "i": k, "pred": pred.tolist(), "gt": gt.tolist(),
                       "gt_valid": [1.0] * LANE_GT_DIM})
    payload = {"kind": "val_worst", "run": "a", "epoch": epoch, "step": 1, "n": n, "scored": n, "frames": frames}
    _write(folder / f"val_worst.runa.ep{epoch}.json", json.dumps(payload))
    return frames


def check_tail() -> None:
    from python.train.train_view import MetricsTail

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metrics.jsonl"
        tail = MetricsTail(path)
        assert tail.poll() is False  # no file yet
        assert tail.state.series["loss"] == []
        _write(path, _train(1, 0.9) + _train(2, 0.8))
        assert tail.poll() is True
        assert tail.state.series["loss"] == [0.9, 0.8]
        assert tail.poll() is False  # nothing appended: nothing changes
        half = _train(3, 0.7)
        _append(path, half[:25])
        assert tail.poll() is False, "a half-written line must wait"
        assert tail.state.series["loss"] == [0.9, 0.8]
        _append(path, half[25:])
        assert tail.poll() is True
        assert tail.state.series["loss"] == [0.9, 0.8, 0.7]
        # blank line, bad JSON, non-object, bytes that are not UTF-8: all skipped, later rows still read
        _append(path, "\n{not json\n[1,2]\n" + _train(4, 0.6))
        with open(path, "ab") as handle:
            handle.write(b"\xff\xfe\n")
        _append(path, _train(5, 0.5))
        tail.poll()
        assert tail.state.series["loss"] == [0.9, 0.8, 0.7, 0.6, 0.5], tail.state.series["loss"]
        # truncated / replaced by a shorter file: start over
        _write(path, _train(1, 0.4))
        assert tail.poll() is True
        assert tail.state.series["loss"] == [0.4], tail.state.series["loss"]
    print("tail: append, half line, bad lines, truncation OK")


def check_tolerance() -> None:
    from python.train.train_view import MetricsTail

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metrics.jsonl"
        _write(
            path,
            '{"kind":"train","step":5,"epoch":1,"loss":NaN,"lr":0.001,"grad_norm":"x",'
            '"heads":{"a":1.0,"b":Infinity,"c":true},"nan":2,"inf":1,"step_s":0.25}\n'
            '{"kind":"future","step":6,"loss":9.0}\n'
            '{"step":7,"loss":9.0}\n'
            '{"kind":"val","step":8,"loss":0.3,"r":0.5,"collapse":true}\n',
        )
        tail = MetricsTail(path)
        tail.poll()
        s = tail.state
        assert s.series["loss"] == [] and s.series["grad_norm"] == [], s.series
        assert s.series["lr"] == [0.001]
        assert s.heads == {"a": [1.0]}, s.heads
        assert (s.step, s.epoch, s.nan, s.inf, s.step_s) == (5, 1, 2, 1, 0.25), vars(s)
        assert s.series["val"] == [0.3] and s.series["val_r"] == [0.5]
        assert s.latest_val["collapse"] is True
        assert 9.0 not in s.series["loss"] + s.series["val"]
    print("tolerance: per-value drop, unknown kinds ignored OK")


def check_new_run_resets() -> None:
    from python.train.train_view import MetricsTail

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metrics.jsonl"
        _write(path, _train(10, 0.9) + _val(10, 0.9) + _train(20, 0.8))
        tail = MetricsTail(path)
        tail.poll()
        _append(path, _train(1, 0.5))
        tail.poll()
        assert tail.state.series["loss"] == [0.5], tail.state.series["loss"]
        assert tail.state.series["val"] == [], tail.state.series["val"]
        assert tail.state.heads == {"lane_gt": [0.5]}
        _append(path, _train(2, 0.4) + _train(2, 0.41))  # equal step is not a new run
        tail.poll()
        assert tail.state.series["loss"] == [0.5, 0.4, 0.41]
    print("new run: step regression resets series OK")


def check_history_cap() -> None:
    from python.train.train_view import HISTORY_N, MetricsTail

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metrics.jsonl"
        _write(path, "".join(_train(i + 1, 1.0 / (i + 1)) for i in range(HISTORY_N + 50)))
        tail = MetricsTail(path)
        tail.poll()
        assert len(tail.state.series["loss"]) == HISTORY_N
        assert len(tail.state.heads["lane_gt"]) == HISTORY_N
    print(f"history cap {HISTORY_N} OK")


def _plot_region(img: np.ndarray, box) -> np.ndarray:
    from python.train.status_window import loss_plot_box

    x0, y0, x1, y1 = loss_plot_box(box)
    return img[y0:y1, x0:x1]


def check_render() -> None:
    from python.train import train_view as tv
    from python.train.status_window import GRAPH_FILL

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        idle = tv.render_dir(folder)
        assert idle.shape == (tv.VIEW_H, tv.VIEW_W, 3) and idle.dtype == np.uint8
        for name, box in tv.chart_boxes().items():
            region = _plot_region(idle, box)
            assert (region == np.array(GRAPH_FILL, dtype=np.uint8)).all(), f"idle {name} plot not untouched"
        missing = tv.render_dir(folder / "nope")
        assert missing.shape == idle.shape
        rows = "".join(_train(i, 1.0 / i) for i in range(1, 30)) + _val(10, 0.5) + _val(20, 0.4)
        _write(folder / "metrics.jsonl", rows)
        _write(folder / "train_heartbeat.json", json.dumps({"steps_per_epoch": 30, "epochs": 4, "eta_s": 90.0}))
        full = tv.render_dir(folder)
        assert full.shape == idle.shape
        for name in ("loss", "heads", "lr", "grad_norm", "val_r"):
            region = _plot_region(full, tv.chart_boxes()[name])
            assert (region != np.array(GRAPH_FILL, dtype=np.uint8)).any(axis=2).any(), f"{name} chart empty"
        head = full[: tv.HEADER_H]
        assert (head != np.array(tv.BG, dtype=np.uint8)).any(), "header empty"
        assert (full != idle).any()
        # footer shows the latest val numbers
        tail = tv.MetricsTail(folder / "metrics.jsonl")
        tail.poll()
        assert "r 0.80" in tv.footer_text(tail.state), tv.footer_text(tail.state)
    print("render: size, idle, charts, header, footer OK")


def check_fixture() -> None:
    from python.train import train_view as tv

    img = tv.render_dir(FIXTURE)
    assert img.shape == (tv.VIEW_H, tv.VIEW_W, 3)
    tail = tv.MetricsTail(FIXTURE / "metrics.jsonl")
    tail.poll()
    assert len(tail.state.series["loss"]) == 12 and len(tail.state.series["val"]) == 2
    out = os.environ.get("GVD_TRAIN_VIEW_PNG")
    if out:
        cv2.imwrite(out, img)
    print("fixture: 12 train + 2 val rows render OK")


def check_strip_and_thumbnail() -> None:
    from python.debug.lane_targets import LANE_GT_DIM
    from python.train import train_view as tv
    from python.train import val_worst

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        _write(folder / "metrics.jsonl", _train(1, 0.5))
        idle = tv.render_dir(folder)
        _worst(folder, 1, n=2)
        frames = _worst(folder, 3, n=3)  # newest epoch wins
        _write(folder / "val_worst.runa.ep2.json", "{corrupt")  # a corrupt older file is not read
        shown = tv.load_worst(folder)
        assert [f["rank"] for f in shown] == [0, 1, 2], shown
        img = tv.render_dir(folder)
        for k, item in enumerate(frames):
            x0, y0, x1, y1 = tv.strip_tile_rect(k)
            want = val_worst.render_thumbnail(item["pred"], item["gt"], item["gt_valid"])
            assert want.shape == (y1 - y0, x1 - x0, 3), (want.shape, (x1 - x0, y1 - y0))
            assert (img[y0:y1, x0:x1] == want).all(), f"tile {k} differs from render_thumbnail"
        x0, y0, x1, y1 = tv.strip_tile_rect(3)
        assert (img[y0:y1, x0:x1] == idle[y0:y1, x0:x1]).all(), "unused tile must stay idle"
        # a corrupt newest file: no strip, no exception
        _write(folder / "val_worst.runa.ep9.json", "{corrupt")
        assert tv.load_worst(folder) == []
        assert tv.render_dir(folder).shape == idle.shape
        # thumbnail bytes: file round trip equals the in-memory image
        item = frames[1]
        png = folder / "t.png"
        assert val_worst.write_thumbnail(png, item["pred"], item["gt"], item["gt_valid"])
        assert (cv2.imread(str(png)) == val_worst.render_thumbnail(item["pred"], item["gt"], item["gt_valid"])).all()
        none = val_worst.render_thumbnail(None, None, None)
        assert none.shape == (160, 120, 3) and (none == 24).all()
        assert LANE_GT_DIM > 0
    print("strip + thumbnail: newest epoch, tiles equal render_thumbnail, corrupt idle OK")


def _tree_state(root: Path) -> dict[str, tuple[str, int]]:
    return {
        str(p.relative_to(root)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _cli(args: list[str], env: dict[str, str | None] | None = None) -> tuple[int, str]:
    from python.train import train_view as tv

    saved = {k: os.environ.get(k) for k in (env or {})}
    for k, v in (env or {}).items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            code = tv.main(args)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return code, out.getvalue()


def check_cli_and_read_only() -> None:
    from python.train import train_view as tv

    before = _tree_state(FIXTURE)
    with tempfile.TemporaryDirectory() as tmp:
        png = Path(tmp) / "view.png"
        code, text = _cli(["--status", str(FIXTURE), "--out", str(png)])
        assert code == 0 and png.is_file(), (code, text)
        img = cv2.imread(str(png))
        assert img.shape == (tv.VIEW_H, tv.VIEW_W, 3)
        code, text = _cli(["--status", str(FIXTURE), "--out", str(png)])
        assert code == 2 and "already exists" in text, (code, text)
        code, text = _cli(["--status", str(FIXTURE), "--out", str(Path(tmp) / "no_such_dir" / "x.png")])
        assert code == 2, (code, text)
        data = Path(tmp) / "data"
        data.mkdir()
        code, text = _cli(["--status", str(FIXTURE), "--out", str(data / "x.png")], {"GVD_DATA_DIR": str(data)})
        assert code == 2 and "data root" in text, (code, text)
        assert not (data / "x.png").exists()
        assert sorted(p.name for p in Path(tmp).iterdir()) == ["data", "view.png"]
    assert _tree_state(FIXTURE) == before, "the status folder changed"
    src = (ROOT / "python" / "train" / "train_view.py").read_text(encoding="utf-8")
    assert "cv2.imwrite" not in src and "write_text" not in src and "write_bytes" not in src
    print("cli: png create-only, refuses existing / data root, status folder untouched OK")


def check_follow() -> None:
    from python.train import train_view as tv

    for label, env in (("GVD_HEADLESS=1", {"GVD_HEADLESS": "1"}),
                       ("no DISPLAY", {"DISPLAY": None, "WAYLAND_DISPLAY": None, "GVD_HEADLESS": None})):
        calls: list[str] = []
        real = cv2.namedWindow, cv2.imshow
        cv2.namedWindow = lambda *a, **k: calls.append("namedWindow")  # type: ignore[assignment]
        cv2.imshow = lambda *a, **k: calls.append("imshow")  # type: ignore[assignment]
        try:
            code, text = _cli(["--status", str(FIXTURE), "--follow"], env)
        finally:
            cv2.namedWindow, cv2.imshow = real  # type: ignore[assignment]
        if sys.platform == "win32" and label == "no DISPLAY":
            continue
        assert code == 2 and calls == [], (label, code, calls, text)
        assert "headless" in text, text
    # the loop itself: stubbed window, appended rows show up in a later frame
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        _write(folder / "metrics.jsonl", _train(1, 0.9))
        view = tv.TrainView(folder)
        shown: list[np.ndarray] = []
        keys = iter([-1, -1, ord("q")])

        def show(img: np.ndarray) -> None:
            shown.append(img.copy())
            if len(shown) == 1:
                _append(folder / "metrics.jsonl", _train(2, 0.8) + _train(3, 0.7))

        n = tv.run_follow(view, show=show, wait_key=lambda _ms: next(keys))
        assert n == 3 and len(shown) == 3, n
        assert (shown[0] != shown[1]).any(), "appended rows did not change the next frame"
        assert (shown[1] == shown[2]).all(), "no new rows: the frame must not change"
        assert view.tail.state.series["loss"] == [0.9, 0.8, 0.7]
    print("follow: headless refused (exit 2, no window call); loop re-reads appended rows OK")


def main() -> None:
    check_tail()
    check_tolerance()
    check_new_run_resets()
    check_history_cap()
    check_render()
    check_fixture()
    check_strip_and_thumbnail()
    check_cli_and_read_only()
    check_follow()
    print("test_train_view: all OK")


if __name__ == "__main__":
    main()
