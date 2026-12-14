"""Training tab: one image of a run, read only from its status folder.

Black ground, thin blue outlines and one amber accent for the live numbers
(the look of the neural_avb world-model video, minus its diffusion diagram).
Top: the worst holdout frames of the newest epoch, real lane green and
predicted lane red. Below: loss (train + val), per-head loss, lr, grad norm
and val r. Footer: the latest val numbers.

Reads ``metrics.jsonl`` (tailed by byte offset; a half-written line waits; a
shrunk file starts over; a lower train step starts a new run), the optional
``train_heartbeat.json`` and the newest ``val_worst.run*.ep*.json``. It writes
nothing into the run folder. ``--out`` writes one create-only PNG (same rules
as ``status_window --replay``); ``--follow`` opens a window and refreshes it.

    python -m python.train.train_view --status <status dir> --out view.png
    python -m python.train.train_view --status <status dir> --follow

Spec: /workspace/shared-cache/gvd-training-tab-spec.md
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np

from python.train.status_window import (
    AMBER,
    BG,
    DIM,
    FG,
    FS_DIM,
    FS_TITLE,
    HISTORY_N,
    ICE,
    VIOLET,
    WARN,
    _finite_number,
    _fmt_loss,
    _fmt_lr,
    _paint_series,
    _put,
    _text_size,
    _write_png_create_only,
    format_duration,
    replay_out_refusal,
)
from python.train.val_worst import render_thumbnail

VIEW_W = 1280
VIEW_H = 720
HEADER_H = 48
OUTLINE = (200, 150, 90)  # thin light blue, BGR
TILE_W, TILE_H, TILE_GAP, TILE_N = 120, 160, 12, 8
STRIP_X, STRIP_Y = 16, 80
WIN_NAME = "GVD TRAINING"
FOLLOW_MS = 1000
_WORST_RE = re.compile(r"^val_worst\.run.*\.ep(\d+)\.json$")
_HEAD_COLORS = (ICE, AMBER, VIOLET, WARN)


def strip_tile_rect(index: int) -> tuple[int, int, int, int]:
    x0 = STRIP_X + index * (TILE_W + TILE_GAP)
    return (x0, STRIP_Y, x0 + TILE_W, STRIP_Y + TILE_H)


def chart_boxes() -> dict[str, tuple[int, int, int, int]]:
    return {
        "loss": (16, 270, 800, 470),
        "heads": (812, 270, 1264, 470),
        "lr": (16, 482, 424, 642),
        "grad_norm": (436, 482, 844, 642),
        "val_r": (856, 482, 1264, 642),
    }


@dataclass
class ViewState:
    series: dict[str, list[float]] = field(default_factory=lambda: {k: [] for k in ("loss", "val", "val_r", "lr", "grad_norm")})
    heads: dict[str, list[float]] = field(default_factory=dict)
    latest_val: dict[str, Any] = field(default_factory=dict)
    step: int | None = None
    epoch: int | None = None
    step_s: float | None = None
    nan: int | None = None
    inf: int | None = None


def _push(values: list[float], raw: Any) -> None:
    number = _finite_number(raw)
    if number is None:
        return
    values.append(number)
    del values[:-HISTORY_N]


class MetricsTail:
    """Incremental reader of ``metrics.jsonl``. Read-only."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.state = ViewState()
        self._at = 0
        self._last_train_step: int | None = None

    def _reset(self) -> None:
        self.state = ViewState()
        self._at = 0
        self._last_train_step = None

    def poll(self) -> bool:
        """Read the appended bytes. True when the state changed."""
        try:
            size = self.path.stat().st_size
        except OSError:
            return False
        changed = False
        if size < self._at:
            self._reset()
            changed = True
        if size == self._at:
            return changed
        try:
            with open(self.path, "rb") as handle:
                handle.seek(self._at)
                chunk = handle.read(size - self._at)
        except OSError:
            return changed
        end = chunk.rfind(b"\n")
        if end < 0:
            return changed
        self._at += end + 1
        for raw in chunk[: end + 1].splitlines():
            try:
                row = json.loads(raw)
            except ValueError:  # bad JSON and bytes that are not UTF-8
                continue
            if isinstance(row, dict):
                changed = self._apply(row) or changed
        return changed

    def _apply(self, row: dict[str, Any]) -> bool:
        kind = row.get("kind")
        state = self.state
        if kind == "train":
            step = _finite_number(row.get("step"))
            step = None if step is None else int(step)
            if step is not None:
                if self._last_train_step is not None and step < self._last_train_step:
                    self.state = state = ViewState()  # a new run appended to the same file
                self._last_train_step = step
                state.step = step
            epoch = _finite_number(row.get("epoch"))
            state.epoch = state.epoch if epoch is None else int(epoch)
            _push(state.series["loss"], row.get("loss"))
            _push(state.series["lr"], row.get("lr"))
            _push(state.series["grad_norm"], row.get("grad_norm"))
            heads = row.get("heads")
            if isinstance(heads, dict):
                for name, value in heads.items():
                    _push(state.heads.setdefault(str(name), []), value)
                for name in [n for n, v in state.heads.items() if not v]:
                    del state.heads[name]
            for key in ("step_s", "nan", "inf"):
                number = _finite_number(row.get(key))
                if number is not None:
                    setattr(state, key, number if key == "step_s" else int(number))
            return True
        if kind == "val":
            _push(state.series["val"], row.get("loss"))
            _push(state.series["val_r"], row.get("r"))
            for key in ("r", "rms", "bias", "collapse"):
                if key in row:
                    state.latest_val[key] = row[key]
            return True
        return False


def load_worst(status_dir: Path | str) -> list[dict[str, Any]]:
    """Frames of the newest-epoch ``val_worst`` file. A corrupt newest file gives ``[]``."""
    folder = Path(status_dir)
    best: tuple[int, str] | None = None
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    for name in names:
        match = _WORST_RE.match(name)
        if match and (best is None or (int(match.group(1)), name) > best):
            best = (int(match.group(1)), name)
    if best is None:
        return []
    try:
        payload = json.loads((folder / best[1]).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    frames = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(frames, list):
        return []
    return [f for f in frames if isinstance(f, dict)][:TILE_N]


def _read_heartbeat(status_dir: Path) -> dict[str, Any]:
    try:
        heart = json.loads((status_dir / "train_heartbeat.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return heart if isinstance(heart, dict) else {}


def footer_text(state: ViewState) -> str:
    val = state.latest_val
    parts = []
    for key, label in (("r", "r"), ("rms", "rms"), ("bias", "bias")):
        number = _finite_number(val.get(key))
        if number is not None:
            parts.append(f"{label} {number:.2f}")
    if "collapse" in val:
        parts.append("collapse " + ("YES" if val["collapse"] is True else "no"))
    text = "val " + ("  ".join(parts) if parts else "--")
    health = []
    if state.nan is not None or state.inf is not None:
        health.append(f"last row nan {state.nan or 0} inf {state.inf or 0}")
    if state.step_s is not None:
        health.append(f"step_s {state.step_s:.2f}")
    return text + ("   |   " + "  ".join(health) if health else "")


def _header(img: np.ndarray, state: ViewState, heart: dict[str, Any]) -> None:
    _put(img, "GVD TRAINING", (16, 34), FS_TITLE, ICE)
    per_epoch = _finite_number(heart.get("steps_per_epoch"))
    epochs = _finite_number(heart.get("epochs"))
    total = int(per_epoch * epochs) if per_epoch and epochs else None
    parts: list[tuple[str, tuple[int, int, int]]] = []
    if state.step is not None:
        parts += [("step ", DIM), (f"{state.step}" + (f"/{total}" if total else ""), AMBER)]
    if state.epoch is not None:
        parts += [("  epoch ", DIM), (f"{state.epoch}" + (f"/{int(epochs)}" if epochs else ""), AMBER)]
    eta = _finite_number(heart.get("eta_s"))
    if eta is not None and eta > 0:
        parts += [("  eta ", DIM), (format_duration(eta), AMBER)]
    width = sum(_text_size(text, FS_TITLE)[0] for text, _c in parts)
    x = VIEW_W - 16 - width
    for text, color in parts:
        _put(img, text, (x, 34), FS_TITLE, color)
        x += _text_size(text, FS_TITLE)[0]
    cv2.line(img, (16, HEADER_H), (VIEW_W - 16, HEADER_H), OUTLINE, 1)


def _strip(img: np.ndarray, frames: Sequence[dict[str, Any]]) -> None:
    if not frames:
        _put(img, "worst holdout frames  --", (16, 70), FS_DIM, DIM)
        return
    x = 16
    for text, color in (("worst holdout frames  ", FG), ("real  ", (80, 220, 80)), ("predicted", (60, 60, 240))):
        _put(img, text, (x, 70), FS_DIM, color)
        x += _text_size(text, FS_DIM)[0]
    for k, item in enumerate(frames[:TILE_N]):
        x0, y0, x1, y1 = strip_tile_rect(k)
        tile = render_thumbnail(item.get("pred"), item.get("gt"), item.get("gt_valid"), (TILE_W, TILE_H))
        img[y0:y1, x0:x1] = tile
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x1, y1), AMBER if k == 0 else OUTLINE, 1)
        loss = _finite_number(item.get("loss"))
        cap = f"#{item.get('rank', k)} " + ("--" if loss is None else f"{loss:.3f}")
        _put(img, cap, (x0, y1 + 20), FS_DIM * 0.8, AMBER if k == 0 else DIM)


def render(state: ViewState, frames: Sequence[dict[str, Any]], heart: dict[str, Any]) -> np.ndarray:
    img = np.empty((VIEW_H, VIEW_W, 3), dtype=np.uint8)
    img[:] = BG
    _header(img, state, heart)
    _strip(img, frames)
    box = chart_boxes()
    s = state.series
    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    _paint_series(img, box["loss"], "loss", [("train", s["loss"], ICE, _fmt_loss), ("val", s["val"], AMBER, _fmt_loss)], shared=True)
    heads = [(name, state.heads[name], _HEAD_COLORS[i], _fmt_loss) for i, name in enumerate(sorted(state.heads)[: len(_HEAD_COLORS)])]
    _paint_series(img, box["heads"], "heads", heads, shared=True)
    _paint_series(img, box["lr"], "lr", [("", s["lr"], ICE, _fmt_lr)], shared=False)
    _paint_series(img, box["grad_norm"], "grad norm", [("", s["grad_norm"], VIOLET, f3)], shared=False)
    _paint_series(img, box["val_r"], "val r", [("", s["val_r"], AMBER, f3)], shared=False)
    _put(img, footer_text(state), (16, 676), FS_DIM, FG)
    return img


class TrainView:
    """A status folder, tailed. ``poll()`` then ``render()``."""

    def __init__(self, status_dir: Path | str) -> None:
        self.status_dir = Path(status_dir)
        self.tail = MetricsTail(self.status_dir / "metrics.jsonl")

    def poll(self) -> bool:
        return self.tail.poll()

    def render(self) -> np.ndarray:
        return render(self.tail.state, load_worst(self.status_dir), _read_heartbeat(self.status_dir))


def render_dir(status_dir: Path | str) -> np.ndarray:
    view = TrainView(status_dir)
    view.poll()
    return view.render()


def run_follow(
    view: TrainView,
    *,
    show: Callable[[np.ndarray], None],
    wait_key: Callable[[int], int],
    interval_ms: int = FOLLOW_MS,
) -> int:
    """Poll, draw, wait; ``q`` or ESC stops. Returns the number of frames shown."""
    frames = 0
    while True:
        view.poll()
        show(view.render())
        frames += 1
        key = wait_key(interval_ms)
        if key != -1 and (key & 0xFF) in (27, ord("q")):
            return frames


def _headless() -> bool:
    if os.environ.get("GVD_HEADLESS", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if sys.platform == "win32":
        return False
    return not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the GVD Training tab from a run's status folder.")
    parser.add_argument("--status", required=True, help="the run's status folder (metrics.jsonl, ...)")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", help="PNG to write (create-only)")
    mode.add_argument("--follow", action="store_true", help="open a window and refresh it (needs a display)")
    args = parser.parse_args(argv)
    view = TrainView(args.status)
    if args.follow:
        if _headless():
            print("[GVD] train view: headless (GVD_HEADLESS=1 or no display); use --out", flush=True)
            return 2
        cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)
        try:
            run_follow(view, show=lambda img: cv2.imshow(WIN_NAME, img), wait_key=cv2.waitKey)
        except KeyboardInterrupt:
            pass
        finally:
            cv2.destroyAllWindows()
        return 0
    out = Path(args.out)
    refusal = replay_out_refusal(out)
    if refusal:
        print(f"[GVD] train view: refused --out {out}: {refusal}", flush=True)
        return 2
    view.poll()
    img = view.render()
    try:
        _write_png_create_only(out, img)
    except FileExistsError:
        print(f"[GVD] train view: refused --out {out}: it already exists", flush=True)
        return 2
    except (OSError, ValueError) as exc:
        print(f"[GVD] train view: could not write {out}: {exc}", flush=True)
        return 1
    print(f"[GVD] train view {img.shape[1]}x{img.shape[0]} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
