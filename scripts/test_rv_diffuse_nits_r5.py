#!/usr/bin/env python3
"""Fail-first checks for the 3 nits in Skeptic's findings on 1f5fea0 (/workspace/shared-cache/handoffs/skeptic_findings_1f5fea0.md).

N3  L2 (V5 on the default crop-on config) says out loud that V5 is computed over 0 frames when all its real frames have no {0,2} px.
N4  crop verdict: a run root where no frame has {0,2} px gives C2 NOT JUDGED instead of raising (delta_db None).
N5  parse_timeout rejects a numeric timeout <= 0 (only the string path validated it).
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
RES: list[bool] = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    RES.append(bool(cond))


def n3_l2_says_v5_over_zero_frames():
    if not HAVE_TORCH:
        skip_check("N3", "torch not installed")
        return
    import test_rv_diffuse_lock as TL

    buf = io.StringIO()
    TL.RES.clear()
    with contextlib.redirect_stdout(buf):
        TL.l2_runner_path()
    out = buf.getvalue()
    line = [l for l in out.splitlines() if "V5 over 0 frames" in l]
    check("N3 L2 prints that V5 is computed over 0 frames (all 3 real L2 frames have no {0,2} px; named, not silent)", bool(line) and line[0].startswith("PASS"), out[-300:] if not line else line[0])
    check("N3 L2 itself still passes", TL.RES and all(TL.RES), f"{sum(TL.RES)}/{len(TL.RES)}")


class Paint:
    backbone = None

    def smooth(self, rv, tri, steps=1, **kw):
        return (255 - rv).astype(np.uint8)


def _no_hole_frame(size=128, seed=0):
    rng = np.random.default_rng(seed)
    rv = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    layer = np.full((size, size), 3, np.uint8)
    layer[10:20, 10:20] = 5
    return rv, layer


def n4_c2_no_hole_frames():
    if not HAVE_TORCH:
        skip_check("N4", "torch not installed")
        return
    import rv_diffuse_zeroshot as ZS
    import rv_diffuse_crop_verdict as CV

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd = td / "pairs"
        pd.mkdir()
        for i in range(2):
            rv, layer = _no_hole_frame(seed=i)
            np.savez_compressed(pd / f"v1__pillarL__r{i:05d}.npz", rv=rv, valid=(layer == 1).astype(np.uint8), target=(255 - rv).astype(np.uint8), layer=layer,
                                meta=np.array(json.dumps({"clip": "v1", "t": float(i), "cam": "pillarL", "row": i})))
        man = td / "split.json"
        man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
        root = td / "root"
        root.mkdir()
        for k, ch in (("a1", False), ("a2", False), ("b1", True), ("b2", True), ("f", False)):
            ZS.run_zeroshot(pd, root / k, 128, Paint(), man, hashlib.sha256(man.read_bytes()).hexdigest(), backend="replay", threads=2, warmup=0, crop_holes=ch)
        err = None
        try:
            res = CV.verdicts(root, expected_n=2)
        except Exception as e:  # noqa: BLE001
            err, res = e, None
        check("N4 crop verdict does not raise when no frame has {0,2} px", err is None, "" if err is None else f"{type(err).__name__}: {err}")
        c2 = [l for l in (res or {}).get("lines", []) if l.startswith("C2")]
        check("N4 C2 is NOT JUDGED (no hole frame to compare), never PASS / MISS", res is not None and res.get("C2") == "NOT JUDGED" and c2 and "NOT JUDGED" in c2[0], str(c2))


def n5_numeric_timeout():
    import rv_diffuse_zeroshot as ZS

    for bad in (0, 0.0, -1, -2.5):
        try:
            got = ZS.parse_timeout(bad)
            check(f"N5 parse_timeout({bad!r}) numeric <= 0 is refused", False, f"returned {got!r}")
        except ValueError:
            check(f"N5 parse_timeout({bad!r}) numeric <= 0 is refused", True)
    check("N5 parse_timeout keeps valid values: 7 -> 7.0, None -> None, 'none' -> None, 'default' -> 'default'",
          ZS.parse_timeout(7) == 7.0 and ZS.parse_timeout(None) is None and ZS.parse_timeout("none") is None and ZS.parse_timeout("default") == "default")


def main():
    for fn in (n3_l2_says_v5_over_zero_frames, n4_c2_no_hole_frames, n5_numeric_timeout):
        try:
            fn()
        except (Exception, SystemExit) as e:  # noqa: BLE001
            check(f"{fn.__name__} ran without raising {type(e).__name__}", False, str(e)[:200])
    nf = RES.count(False)
    print(f"test_rv_diffuse_nits_r5: {len(RES) - nf} passed, {nf} failed", flush=True)
    if nf:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
