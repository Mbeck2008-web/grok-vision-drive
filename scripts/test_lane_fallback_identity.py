#!/usr/bin/env python3
"""Returned fallback fits are byte-identical to the 20ba050 estimator."""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.perception import lanes  # noqa: E402

BASE = "20ba0505c7619a6efa468d71e9fb94fa842ed4d8"
FIXTURES = ROOT / "tests" / "fixtures" / "lane_rain_fallback"


def load_base(path: str) -> types.ModuleType:
    cp = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE}:{path}"], capture_output=True)
    assert cp.returncode == 0, (path, cp.stderr.decode("utf-8", "replace"))
    name = "python." + path[len("python/"):-3].replace("/", "_") + "_base20ba050"
    mod = types.ModuleType(name)
    mod.__package__ = path[:-3].replace("/", ".").rsplit(".", 1)[0]
    mod.__file__ = str(ROOT / path)
    sys.modules[name] = mod
    exec(compile(cp.stdout, mod.__file__, "exec"), mod.__dict__)
    return mod


def encoded(result) -> bytes:
    return json.dumps(
        {"conf": result.conf, "lanes_bev": result.lanes_bev, "curvature": result.curvature},
        separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")


def adaptive_road() -> np.ndarray:
    img = np.full((480, 640, 3), 100, dtype=np.uint8)
    cv2.line(img, (60, 479), (300, 180), (240, 240, 240), 8)
    cv2.line(img, (590, 479), (340, 180), (240, 240, 240), 8)
    return img


def test_fallback_is_byte_identical_to_main() -> None:
    base = load_base("python/perception/lanes.py")
    files = sorted(FIXTURES.glob("rain_*.png"))
    assert len(files) == 6, files
    for path in files:
        img = cv2.imread(str(path))
        assert img is not None, path
        fits = []
        original = lanes._fit_forward_lanes

        def spy(*args, **kwargs):
            result = original(*args, **kwargs)
            fits.append((kwargs["legacy"], result))
            return result

        with mock.patch.object(lanes, "_fit_forward_lanes", side_effect=spy):
            got = lanes.estimate_lanes(img.copy())
        assert [legacy for legacy, _ in fits] == [False, True], (path.name, len(fits))
        assert got is fits[1][1], path.name
        want = base.estimate_lanes(img.copy())
        assert want.lanes_bev, path.name
        assert encoded(got) == encoded(want), (path.name, encoded(got), encoded(want))
        assert encoded(lanes.lanes_from_view(img.copy())) == encoded(want), path.name
    print(f"fallback identical to 20ba050: {len(files)} recorded frames")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    test_fallback_is_byte_identical_to_main()
    print("test_lane_fallback_identity: OK")
