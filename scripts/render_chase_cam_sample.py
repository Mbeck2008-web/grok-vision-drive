#!/usr/bin/env python3
"""Render the stub-state stage twice: default camera and far chase camera.

    python3 scripts/render_chase_cam_sample.py --out <dir>

Writes ``default_sample.png`` and ``chase_cam_sample.png``. Stub state only
(``python.viz.stage.smoke``); this is not a live drive.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    from python.viz.stage import VizUI, smoke

    args.out.mkdir(parents=True, exist_ok=True)
    default = smoke(ui=VizUI(), out=args.out / "default_sample.png", write_bus=False)
    ui = VizUI()
    ui.chase_far = True
    chase = smoke(ui=ui, out=args.out / "chase_cam_sample.png", write_bus=False)
    print(default)
    print(chase)


if __name__ == "__main__":
    main()
