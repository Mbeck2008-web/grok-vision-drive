#!/usr/bin/env python3
"""Reality View state-mask review sheet: tiles of one RV tick with the valid / memory / unknown mask overlaid, plus the % of each.

    python scripts/rv_state_sheet.py --run OUT_DIR --tick 160 [--base-run BASE_OUT_DIR] --out sheet.png

OUT_DIR is a rv_far_preview.py output dir (frames/, masks/, metrics.json). Tiles: [base RV (optional)] [this head's RV, overlay off]
[this head's RV + state overlay]; the first two must be pixel-identical (the sheet prints that check). Legend: valid = current-tick
observation (not tinted), memory = filled from earlier ticks (amber), unknown = nothing observed it (blue; includes small-hole /
sky-model / shadow fill, which are renderer output, not observation). Offline only; no RV library is imported besides rv_valid_mask.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.viz import rv_valid_mask as V  # noqa: E402

TILE_W = 640
HEADER_H = 28
LEGEND_H = 76


def legend_lines(state: np.ndarray) -> list[str]:
    n = V.counts(state)
    return [f"{name:8s}{n[name]:9,d} px  {n['pct'][name]:6.2f} %" for name in ("valid", "memory", "unknown")]


def _label(img: np.ndarray, text: str) -> None:
    cv2.rectangle(img, (0, 0), (img.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def compose(tiles: list[tuple[str, np.ndarray]], state: np.ndarray, title: str) -> np.ndarray:
    """Sheet = title bar, labelled tiles side by side (scaled down to <= TILE_W wide), legend with the state % under them."""
    outs = []
    for name, im in tiles:
        h, w = im.shape[:2]
        s = min(1.0, TILE_W / float(w))
        t = cv2.resize(im, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA) if s < 1.0 else im.copy()
        _label(t, name)
        outs.append(t)
    th = max(t.shape[0] for t in outs)
    row = np.zeros((th, sum(t.shape[1] for t in outs), 3), np.uint8)
    x = 0
    for t in outs:
        row[:t.shape[0], x:x + t.shape[1]] = t
        x += t.shape[1]
    head = np.zeros((HEADER_H, row.shape[1], 3), np.uint8)
    cv2.putText(head, title, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    foot = np.zeros((LEGEND_H, row.shape[1], 3), np.uint8)
    for k, ln in enumerate(legend_lines(state)):
        cv2.putText(foot, ln, (170, 18 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for k, s_ in enumerate((V.VALID, V.MEMORY, V.UNKNOWN)):
        col = (200, 200, 200) if s_ == V.VALID else V.OVERLAY_RGB[s_]
        cv2.rectangle(foot, (6, 6 + 22 * k), (26, 20 + 22 * k), tuple(int(c) for c in col)[::-1][::-1], -1)
    return np.concatenate([head, row, foot], axis=0)


def _frame_index(run: Path, tick: int) -> int:
    for n, m in enumerate(json.loads((run / "metrics.json").read_text())["frames"]):
        if int(m["i"]) == tick:
            return n
    raise SystemExit(f"tick {tick} not in {run}/metrics.json")


def _read_rgb(p: Path) -> np.ndarray:
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"cannot read {p}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, type=Path, help="rv_far_preview output dir of this head")
    ap.add_argument("--tick", required=True, type=int)
    ap.add_argument("--base-run", type=Path, help="rv_far_preview output dir of the base head (same clip / tick), for the before tile")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--full", type=Path, help="also write the full-size overlay image here")
    a = ap.parse_args(argv)
    n = _frame_index(a.run, a.tick)
    img = _read_rgb(a.run / "frames" / f"{n:04d}.png")
    st = cv2.imread(str(a.run / "masks" / f"{n:04d}.png"), cv2.IMREAD_UNCHANGED)
    if st is None or st.shape != img.shape[:2]:
        raise SystemExit("mask missing or wrong size")
    tiles = []
    if a.base_run is not None:
        base = _read_rgb(a.base_run / "frames" / f"{_frame_index(a.base_run, a.tick):04d}.png")
        same = base.shape == img.shape and np.array_equal(base, img)
        print(f"base vs this head, overlay off: {'IDENTICAL' if same else 'DIFFERENT'} ({int((base != img).any(axis=2).sum()) if base.shape == img.shape else -1} px differ)")
        tiles.append(("before: base head RV", base))
    ov = V.overlay(img, st)
    tiles += [("after: RV (overlay off)", img), ("after: RV + state overlay", ov)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), cv2.cvtColor(compose(tiles, st, f"{a.run.name}  tick {a.tick}  valid / memory / unknown"), cv2.COLOR_RGB2BGR))
    if a.full:
        cv2.imwrite(str(a.full), cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
    n_ = V.counts(st)
    print(json.dumps({"tick": a.tick, "valid": n_["valid"], "memory": n_["memory"], "unknown": n_["unknown"], "pct": n_["pct"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
