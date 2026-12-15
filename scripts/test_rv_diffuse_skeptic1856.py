#!/usr/bin/env python3
"""Offline checks for Skeptic's static findings on #361 @ 1856e78 (round 11:15 AM CT).

2 invalid model output (NaN / inf / out of range) -> fallback reason "invalid_output", counted
3 holdout guard: splits.holdout_clips read; empty "holdout" does not shadow holdout_clips; only list/tuple of str;
  ids normalised (case, dir prefix, .npz extension)
4 detail test through smooth(): locked px == rv, layer 5 free (synthetic, runs in CI)
8 stale last_smooth_status after a raising call
LOCKED_LAYERS defined once in data.py
Tiny random-weight backbone only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse.data import synth_pair  # noqa: E402
from test_rv_diffuse_fallback import _raises, _tiny  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _garbage_generate(m, fill):
    real = m.generate

    def gen(rv, tri, steps, seed, *a, **k):
        out = np.asarray(real(rv, tri, steps, seed), np.float64).copy()
        out[...] = fill(out)
        return out
    m.generate = gen


def _invalid_case(fill, label):
    from gvd.rv_diffuse import fallback as FB
    FB.reset_fallback_stats()
    m, p = _tiny(21), synth_pair(21, 48, 64)
    _garbage_generate(m, fill)
    out, st = m.smooth(p["rv"], p["valid"], steps=1, return_status=True)
    assert np.array_equal(out, p["rv"]), f"{label}: fallback must return rv bit-exact"
    assert st["fallback"] and st["reason"] == "invalid_output", (label, st)
    assert m.last_smooth_status["reason"] == "invalid_output"
    assert m.smooth_stats["invalid_output"] == 1 and m.smooth_stats["fallbacks"] == 1, m.smooth_stats
    assert FB.fallback_stats()["invalid_output"] == 1 and FB.fallback_stats()["total"] == 1, FB.fallback_stats()
    _raises(ValueError, m.smooth, p["rv"], p["valid"], 1, fallback=False)   # opt-out surfaces it


def test_invalid_output_nan_falls_back() -> None:
    def f(o):
        o[5, 5, 1] = np.nan
        return o
    _invalid_case(f, "nan")


def test_invalid_output_inf_falls_back() -> None:
    def f(o):
        o[6, 7, 0] = np.inf
        o[8, 9, 2] = -np.inf
        return o
    _invalid_case(f, "inf")


def test_invalid_output_out_of_range_falls_back() -> None:
    _invalid_case(lambda o: np.zeros_like(o) - 20.0, "below 0")
    _invalid_case(lambda o: np.zeros_like(o) + 300.0, "above 255")


def test_valid_output_still_applied() -> None:
    m, p = _tiny(22), synth_pair(22, 48, 64)
    out, st = m.smooth(p["rv"], p["valid"], steps=1, return_status=True)
    assert st["applied"] and out.dtype == np.uint8


def _load(td: Path, obj: dict):
    p = td / "m.json"
    p.write_text(json.dumps(obj))
    return load_split_manifest_checked(p)


def load_split_manifest_checked(p: Path):
    from gvd.rv_diffuse.data import load_split_manifest
    return load_split_manifest(p, hashlib.sha256(p.read_bytes()).hexdigest())


def _msg(obj: dict) -> str:
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "m.json"
        p.write_text(json.dumps(obj))
        try:
            load_split_manifest_checked(p)
        except ValueError as e:
            return str(e)
        except Exception as e:  # noqa: BLE001
            return f"WRONG EXC {type(e).__name__}: {e}"
    return ""


def _ok(obj: dict) -> bool:
    return _msg(obj) == ""


def test_holdout_splits_holdout_clips_is_read() -> None:
    msg = _msg({"splits": {"train": ["t1"], "val": ["v1"], "holdout_clips": ["v1"]}})
    assert "holdout" in msg, msg
    msg = _msg({"splits": {"train": ["t1", "h1"], "val": ["v1"], "holdout_clips": ["h1"]}})
    assert "holdout" in msg, msg


def test_holdout_empty_key_does_not_shadow_holdout_clips() -> None:
    msg = _msg({"train": ["t1"], "val": ["v1"], "holdout": [], "holdout_clips": ["v1"]})
    assert "holdout" in msg, msg
    msg = _msg({"splits": {"train": ["t1"], "val": ["v1"], "holdout": []}, "holdout_clips": ["t1"]})
    assert "holdout" in msg, msg


def test_holdout_bad_shapes_rejected() -> None:
    for bad in ("h1", {"h1": 1}, [1, 2], [["h1"]], None.__class__ and [None]):
        msg = _msg({"train": ["t1"], "val": ["v1"], "holdout": bad})
        assert "holdout" in msg and "WRONG EXC" not in msg, (bad, msg)
    assert _ok({"train": ["t1"], "val": ["v1"], "holdout": ("h1",)})
    assert _ok({"train": ["t1"], "val": ["v1"], "holdout": []})


def test_holdout_ids_normalised() -> None:
    for hid in ("V1", " v1 ", "v1.npz", "V1.NPZ", "v2src/v1", "dir/sub/V1.npz"):
        msg = _msg({"train": ["t1"], "val": ["v1"], "holdout": [hid]})
        assert "holdout" in msg, (hid, msg)
    msg = _msg({"train": ["Clip015__pillarL"], "val": ["v1"], "holdout": ["clip015__pillarL.npz"]})
    assert "holdout" in msg, msg
    msg = _msg({"val_clips": ["v1"], "holdout": ["H9.npz"]})           # train=None form still refused
    assert "holdout" in msg, msg
    assert _ok({"train": ["t1"], "val": ["v1"], "holdout": ["h1"]})


def _layer_pair(seed=31, h=48, w=64):
    p = synth_pair(seed, h, w)
    layer = np.full((h, w), 1, np.uint8)
    layer[:8] = 4
    layer[20:30, 10:30] = 3
    layer[32:40, 20:40] = 0
    layer[34:38, 44:56] = 2
    layer[42:46, 4:12] = 5
    return p["rv"], layer


def _smooth_detail_checks(m, rv, layer) -> None:
    from gvd.rv_diffuse.data import tri_from_pair
    tri = tri_from_pair({"layer": layer, "valid": (layer > 0).astype(np.uint8)})
    out, st = m.smooth(rv, tri, steps=1, return_status=True, timeout_s=None)
    assert st["applied"], st
    locked = np.isin(layer, (1, 3, 4))
    assert np.array_equal(out[locked], rv[locked]), "locked px (1/3/4) must equal rv bit-exact"
    free5 = layer == 5
    assert (out[free5] != rv[free5]).any(), "layer 5 (shadow) must be free for the model"
    holes = np.isin(layer, (0, 2))
    assert (out[holes] != rv[holes]).any(), "holes 0/2 must be free for the model"


def test_detail_through_smooth_synthetic_ci() -> None:
    m = _tiny(31)
    rv, layer = _layer_pair()
    _smooth_detail_checks(m, rv, layer)


def test_detail_through_smooth_real_crops() -> str | None:
    import os
    snap = Path(os.environ.get("GVD_RV_VAL_SNAPSHOT", "/workspace/gvd-data/rv_diffuse/zeroshot/val_snapshot/val"))
    files = sorted(snap.glob("*.npz")) if snap.is_dir() else []
    if not files:
        return f"real val crops absent ({snap})"
    from gvd.rv_diffuse.data import iter_pairs
    m = _tiny(32)
    n = 0
    for f in files[:: max(1, len(files) // 8)][:8]:
        (q,) = list(iter_pairs(f))
        if "layer" not in q or not (q["layer"] == 5).any():
            continue
        _smooth_detail_checks(m, q["rv"], q["layer"])
        n += 1
    assert n > 0, "no real crop had layer-5 px"
    return None


def test_last_status_reset_when_call_raises() -> None:
    m, p = _tiny(33), synth_pair(33, 48, 64)
    m.smooth(p["rv"], p["valid"], steps=1)
    assert m.last_smooth_status["applied"]
    _raises(ValueError, m.smooth, p["rv"], p["valid"], 0)
    assert m.last_smooth_status is None, m.last_smooth_status
    m.smooth(p["rv"], p["valid"], steps=1)
    _raises(ValueError, m.smooth, p["rv"].astype(np.float32), p["valid"])
    assert m.last_smooth_status is None, m.last_smooth_status


def test_locked_layers_defined_once() -> None:
    from gvd.rv_diffuse import data
    assert tuple(data.LOCKED_LAYERS) == (1, 3, 4)
    import rv_diffuse_guard_eval as E
    assert E.LOCKED_LAYERS is data.LOCKED_LAYERS or tuple(E.LOCKED_LAYERS) == tuple(data.LOCKED_LAYERS)
    src = (ROOT / "gvd" / "rv_diffuse" / "data.py").read_text()
    assert "LOCKED_LAYERS = (LAYER_OBSERVED, LAYER_MEMORY, LAYER_SKY)" in src
    sig = inspect.signature(data.tri_from_masks).parameters
    assert "sky" in sig


def test_no_dead_geo_kwargs_on_model_branch() -> None:
    from gvd.rv_diffuse.model import RVSmoother
    sig = inspect.signature(RVSmoother._smooth_with_status).parameters
    if "depth" in inspect.signature(RVSmoother.smooth).parameters:
        return                                   # lora branch: depth/bev are real 3D inputs there
    assert "depth" not in sig and "bev" not in sig, list(sig)


TORCH_TESTS = [test_invalid_output_nan_falls_back, test_invalid_output_inf_falls_back,
               test_invalid_output_out_of_range_falls_back, test_valid_output_still_applied,
               test_detail_through_smooth_synthetic_ci, test_detail_through_smooth_real_crops,
               test_last_status_reset_when_call_raises]
TESTS = [test_holdout_splits_holdout_clips_is_read, test_holdout_empty_key_does_not_shadow_holdout_clips,
         test_holdout_bad_shapes_rejected, test_holdout_ids_normalised, test_locked_layers_defined_once,
         test_no_dead_geo_kwargs_on_model_branch]


def main() -> int:
    ran = skipped = failed = 0
    for fn in TESTS + TORCH_TESTS:
        if fn in TORCH_TESTS and not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        try:
            r = fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            continue
        if isinstance(r, str):
            skipped += 1
            skip_check(fn.__name__, r)
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_skeptic1856] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS) + len(TORCH_TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
