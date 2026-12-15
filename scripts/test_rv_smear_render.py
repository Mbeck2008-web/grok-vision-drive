#!/usr/bin/env python3
"""Offline checks for the rv-smear held-out renderer (scripts/rv_smear_render.py) on the synthetic 8-cam clip of test_rv_far_preview.

R1 render writes rgb / drawn / obs PNGs at the held-out camera's own resolution + render_meta.json (ticks, flags, head, per-tick latency).
R2 observed implies drawn; both are masks over the held-out view only.
R3 held-out isolation: garbling EVERY frame of the held-out camera (rgb + depth) leaves the render byte-identical.
R4 determinism: two runs write byte-identical files.
R5 --freeze writes S = GT-valid AND baseline layer-1 observed, refuses to overwrite, refuses --preview-args / a held-out camera without a frame at the tick.
R6 flags the baseline parser does not know cannot be silently dropped: unknown --preview-args exit 2.
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None


def _tree(d: Path) -> dict:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob("*")) if p.is_file() and p.name != "render_meta.json"}


def main() -> None:
    if cv2 is None:
        skip_check("test_rv_smear_render", "cv2 missing")
        return
    import rv_smear_render as R  # noqa: E402
    import test_rv_far_preview as T  # noqa: E402

    tmp = Path(tempfile.mkdtemp(prefix="smear_r_"))
    try:
        clip = T.build_clip(tmp)
        cam = "pillarL"
        tick = max(i for i in range(T.ROWS) if i % T.CAMS[cam][4] == 0 and i >= 4)
        common = ["--clip", str(clip), "--cam", cam, "--ticks", str(tick), "--warmup", "3"]
        o1, o2 = tmp / "o1", tmp / "o2"
        assert R.main(["render", *common, "--out", str(o1)]) == 0
        meta = json.loads((o1 / "render_meta.json").read_text())
        assert meta["cam"] == cam and meta["ticks"] == [tick] and meta["flags"] == [] and meta["new_args"] == [] and meta["baseline_sha"] == "62363f0"
        assert str(tick) in meta["render_s"] and meta["render_s"][str(tick)] >= 0
        res = T.CAMS[cam]
        rgb = cv2.imread(str(o1 / cam / f"t{tick:06d}_rgb.png"))
        drawn = cv2.imread(str(o1 / cam / f"t{tick:06d}_drawn.png"), cv2.IMREAD_UNCHANGED) > 127
        obs = cv2.imread(str(o1 / cam / f"t{tick:06d}_obs.png"), cv2.IMREAD_UNCHANGED) > 127
        assert rgb.shape[:2] == (T.H, T.W) and drawn.shape == obs.shape == (T.H, T.W)  # the held-out cam's own resolution
        assert (drawn | obs).sum() == drawn.sum()  # R2: observed implies drawn
        assert obs.any(), "the synthetic scene must put layer-1 pixels in the held-out view"
        # R4
        assert R.main(["render", *common, "--out", str(o2)]) == 0
        a, b = _tree(o1), _tree(o2)
        assert a.keys() == b.keys() and all(a[k] == b[k] for k in a)
        # R3: garble every held-out frame (rgb, depth, sem) in the clip -> byte-identical render
        rng = np.random.default_rng(3)
        for f in list((clip / "raw").glob(f"{cam}*/000/*.png")):
            old = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            new = rng.integers(0, 255, old.shape).astype(old.dtype) if old.dtype == np.uint8 else rng.integers(500, 20000, old.shape).astype(old.dtype)
            cv2.imwrite(str(f), new)
        o3 = tmp / "o3"
        assert R.main(["render", *common, "--out", str(o3)]) == 0
        c = _tree(o3)
        assert a.keys() == c.keys() and all(a[k] == c[k] for k in a), "held-out camera data leaked into the render"
        # R5
        fz = tmp / "frozen"
        o4 = tmp / "o4"
        assert R.main(["render", *common, "--out", str(o4), "--freeze", str(fz)]) == 0
        man = json.loads((fz / "frozen_manifest.json").read_text())
        assert list(man) == [cam] and list(man[cam]) == [str(tick)]
        S = cv2.imread(str(fz / f"{cam}_t{tick:06d}.png"), cv2.IMREAD_UNCHANGED) > 127
        # GT of the garbled clip is garbage, so S == valid & obs only for the garbled valid mask: recompute it the same way
        P = R.load_preview(ROOT)
        from python.viz import rv_smear_score as C  # noqa: E402
        cl = P.Clip(clip)
        _g, valid = R.gt_frame(P, cl, cam, tick)
        assert (S == (valid & obs)).all() and man[cam][str(tick)]["px"] == int(S.sum())
        assert R.main(["render", *common, "--out", str(tmp / "o5"), "--freeze", str(fz)]) == 2  # never overwritten
        assert R.main(["render", *common, "--out", str(tmp / "o6"), "--freeze", str(tmp / "fz2"), "--preview-args=--no-memory"]) == 2  # baseline only
        assert R.main(["render", "--clip", str(clip), "--cam", cam, "--ticks", "1", "--out", str(tmp / "o7")]) == 3  # no frame of the held-out cam at that tick
        # R6
        assert R.main(["render", *common, "--out", str(tmp / "o8"), "--preview-args=--not-a-flag"]) == 2
        assert R.main(["render", *common, "--out", str(tmp / "o9"), "--preview-args=--splat-px 4"]) == 2  # needs --far-at-cap
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("test_rv_smear_render: OK")


if __name__ == "__main__":
    main()


def test_rv_smear_render() -> None:
    main()
