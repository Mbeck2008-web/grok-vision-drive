#!/usr/bin/env python3
"""Offline checks for scripts/rv_diffuse_guard_eval.py fallback accounting (GVD timeout ruling, 11:08 AM CT).

Every fallback must be counted and reported, and a fallback frame (rv returned unchanged) must never count as a
smoothed frame in the pixel metrics. The model is monkeypatched to raise on some frames. Synthetic layer-coded pairs
in a temp dir, tiny random-weight backbone: no data download.
"""
from __future__ import annotations

import importlib.util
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


def _write_pairs(d: Path, n: int = 6) -> None:
    from gvd.rv_diffuse.data import synth_pair
    for i in range(n):
        p = synth_pair(20 + i, 48, 64)
        layer = np.full((48, 64), 1, np.uint8)
        layer[:8] = 4                                   # sky
        layer[20:30, 10:30] = 3                         # memory
        layer[32:40, 20:40] = 0                         # unfilled
        layer[34:38, 44:56] = 2                         # hole fill
        layer[42:46, 4:12] = 5                          # shadow
        valid = (np.isin(layer, (1, 2, 3, 4))).astype(np.uint8)
        np.savez_compressed(d / f"p{i}.npz", rv=p["rv"], valid=valid, target=p["target"], layer=layer,
                            meta=np.array(json.dumps({"clip": "synth", "t": float(i), "cam": "c"})))


def _run(fail_on: set[int], reason: str = "exception") -> tuple[dict, dict]:
    """evaluate() with the model failing on the given frame indexes. Returns (result, expected counts over applied frames)."""
    import rv_diffuse_guard_eval as E
    from gvd.rv_diffuse import fallback as FB
    from gvd.rv_diffuse.data import iter_pairs
    real_build = E.build
    calls = {"n": 0}

    def build(backbone, seed=5):
        m = real_build(backbone, seed)
        real_gen = m.generate

        def gen(*a, **k):
            i = calls["n"]
            calls["n"] += 1
            if i in fail_on:
                if reason == "exception":
                    raise RuntimeError(f"injected failure on frame {i}")
                import time
                time.sleep(6.0)
            return real_gen(*a, **k)
        m.generate = gen
        return m

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _write_pairs(d)
        E.build = build
        try:
            kw = {"timeout_s": 3.0} if reason == "timeout" else {}
            res = E.evaluate(d, "tiny", **kw)
        finally:
            E.build = real_build
        # expected pixel counts over the applied frames only, recomputed with a fresh model that never fails
        m = real_build("tiny")
        exp = {k: 0 for k in ("locked", "locked_changed", "holes02", "holes02_changed", "layer2", "layer2_changed")}
        allf = {k: 0 for k in ("locked", "locked_changed", "holes02", "holes02_changed")}
        for i, f in enumerate(sorted(d.glob("*.npz"))):
            (q,) = list(iter_pairs(f))
            out = m.smooth(q["rv"], q["tri"], steps=1, timeout_s=None, fallback=False)
            ch = (out != q["rv"]).any(-1)
            layer = q["layer"]
            for name, mask in (("locked", np.isin(layer, (1, 3, 4))), ("holes02", np.isin(layer, (0, 2))),
                               ("layer2", layer == 2)):
                if name != "layer2":
                    allf[name] += int(mask.sum())
                    allf[name + "_changed"] += int(ch[mask].sum())
                if i not in fail_on:
                    exp[name] += int(mask.sum())
                    exp[name + "_changed"] += int(ch[mask].sum())
    exp["_all_holes02_changed"] = allf["holes02_changed"]
    return res, exp


def test_exception_fallback_frames_excluded_and_counted() -> None:
    res, exp = _run({1, 4})
    assert res["frames_smoothed"] == 4, res
    fb = res["fallbacks"]
    assert isinstance(fb, dict), f"fallbacks must report total + by reason, got {fb!r}"
    assert fb["total"] == 2 and fb["exception"] == 2 and fb["timeout"] == 0 and fb["rss"] == 0, fb
    for k in ("locked", "locked_changed", "holes02", "holes02_changed"):
        assert res[k + "_px" if not k.endswith("_changed") else k] == exp[k], (k, res, exp)
    assert exp["holes02_changed"] < exp["_all_holes02_changed"], "fixture: applied frames must change hole px"


def test_timeout_fallback_frames_excluded_and_counted() -> None:
    res, exp = _run({2}, reason="timeout")
    assert res["frames_smoothed"] == 5, res
    fb = res["fallbacks"]
    assert isinstance(fb, dict), f"fallbacks must report total + by reason, got {fb!r}"
    assert fb["total"] == 1 and fb["timeout"] == 1 and fb["exception"] == 0, fb
    assert res["holes02_px"] == exp["holes02"], (res["holes02_px"], exp["holes02"])
    assert res["holes02_changed"] == exp["holes02_changed"], (res["holes02_changed"], exp["holes02_changed"])
    # the fallback frame's unchanged rv would otherwise count as unsmoothed hole px
    assert res["layer2_changed"] == exp["layer2_changed"], (res["layer2_changed"], exp["layer2_changed"])


def test_no_fallback_counts_all_frames() -> None:
    res, exp = _run(set())
    assert res["frames_smoothed"] == 6 and res["pairs"] == 6, res
    fb = res["fallbacks"]
    assert isinstance(fb, dict) and fb["total"] == 0, fb
    assert res["holes02_changed"] == exp["holes02_changed"] and res["locked_changed"] == 0, res


TESTS = [test_exception_fallback_frames_excluded_and_counted,
         test_timeout_fallback_frames_excluded_and_counted,
         test_no_fallback_counts_all_frames]


def main() -> int:
    ran = skipped = failed = 0
    for fn in TESTS:
        if not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_guard_eval] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
