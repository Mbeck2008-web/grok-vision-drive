#!/usr/bin/env python3
"""The two review frames for the far chase camera, built from the smoke stub state.

    python3 scripts/render_chase_cam_stills.py --out <dir> [--prefix after]

* ``lanes``  - the stub traffic pack + stub lanes + three extra lanes that leave the road
               (x=-13, x=13, and one running 5.35 -> 24 m).
* ``ribbon`` - one lead car on the path at y=20 m and one car in the next lane at y=12 m.

``scripts/test_viz_chase_cam.py`` asserts on exactly these states, so the stills that get
reviewed are the frames that are tested. Crops are 640x480 native pixels around the road.
"""
from __future__ import annotations

import argparse
import copy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def smoke_state(stage) -> dict:
    """The state ``stage.smoke`` renders, captured offline."""
    got: dict = {}
    real = stage.render_stage

    def grab(st, *a, **k):
        got["st"] = copy.deepcopy(st)
        return real(st, *a, **k)

    stage.render_stage = grab
    try:
        with tempfile.TemporaryDirectory() as td:
            stage.smoke(ui=stage.VizUI(), out=Path(td) / "f.png", write_bus=False)
    finally:
        stage.render_stage = real
    return got["st"]


def line(x0: float, x1: float, y0: float = -10.0, y1: float = 120.0) -> list[dict]:
    n = int((y1 - y0) // 3)
    return [{"x": x0 + (x1 - x0) * i / n, "y": y0 + (y1 - y0) * i / n} for i in range(n + 1)]


def build_frames(stage) -> dict[str, dict]:
    base = smoke_state(stage)
    lanes = copy.deepcopy(base)
    lanes["lanes_ext"] += [
        {"points": line(-13.0, -13.0), "kind": "stub", "side": "left", "style": "unknown", "index": -4},
        {"points": line(13.0, 13.0), "kind": "stub", "side": "right", "style": "unknown", "index": 4},
        {"points": line(5.35, 24.0, 0.0, 100.0), "kind": "stub", "side": "right", "style": "unknown", "index": 5},
    ]
    car = {"class": "vehicle", "speed_mps": 10.0, "yaw": 1.5708, "yaw_rate": 0.0}
    ribbon = copy.deepcopy(base)
    ribbon["tracks"] = [dict(car, id=1, x=0.0, y=20.0), dict(car, id=2, x=3.6, y=12.0)]
    ribbon["tracks_n"] = ribbon["objects_n"] = 2
    ribbon["signs"] = []
    return {"lanes": lanes, "ribbon": ribbon}


def render(stage, st: dict):
    ui = stage.VizUI()
    ui.chase_far = True
    ui.layers = {0}
    ui.show_nerd = False
    return stage.render_stage(copy.deepcopy(st), ui=ui)


def crop(img):
    return img[140:620, 320:960]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefix", default="after")
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    import cv2

    import python.viz.stage as stage

    args.out.mkdir(parents=True, exist_ok=True)
    for name, st in build_frames(stage).items():
        p = args.out / f"{args.prefix}_{name}.png"
        cv2.imwrite(str(p), crop(render(stage, st)))
        print(p)


if __name__ == "__main__":
    main()
