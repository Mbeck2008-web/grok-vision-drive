#!/usr/bin/env python3
"""Guard repro for the zero-shot smear (/workspace/rv_shots: ~90 % of each frame changed at valid 0.99).

Project direction (Michael, CHANGE 7:52): diffusion may only change true holes (valid=0); valid pixels stay
hard-copied (strict=True is the default). So with the DEFAULT call, no pixel that is not a true hole may change:
VALID, MEMORY (world-memory evidence) and sky (layer 4, drawn by the renderer) must come out bit-exact, on a
binary mask, a tri-state mask, and a Tracer-format pair (binary valid + layer, memory-dominant like clip015).
strict=False stays as the explicit legacy low-band opt-in.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse import MEMORY, UNKNOWN, VALID  # noqa: E402
from gvd.rv_diffuse.data import validate_pair  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _tiny(seed: int = 5):
    import torch
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    m = RVSmoother(TinyBackbone(seed=seed), seed=seed)
    m.enable_condition()
    with torch.no_grad():  # give the rv+valid side conv weight so the model visibly edits pixels
        w = m.backbone.unet["conv_in"].lora_cond.weight
        g = torch.Generator().manual_seed(seed)
        w.copy_(torch.randn(w.shape, generator=g) * 0.05)
    return m


def _changed(out, rv, keep) -> float:
    return float((out[keep] != rv[keep]).any(-1).mean()) if keep.any() else 0.0


def test_default_smooth_changes_no_valid_or_memory_px_at_valid_099() -> None:
    m = _tiny(5)
    rng = np.random.default_rng(0)
    for h, w in ((128, 128), (48, 80)):
        rv = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        hole = rng.random((h, w)) < 0.01
        b = (~hole).astype(np.uint8)                                   # binary, valid fraction ~0.99
        assert b.mean() >= 0.98
        out = m.smooth(rv, b, steps=1, binary_mask=True)
        c = _changed(out, rv, b == 1)
        assert c == 0.0, f"binary default: {c:.4f} of valid px changed ({h}x{w})"
        tri = np.where(rng.random((h, w)) < 0.6, MEMORY, VALID).astype(np.uint8)
        tri[hole] = UNKNOWN
        out = m.smooth(rv, tri, steps=1)
        for name, keep in (("VALID", tri == VALID), ("MEMORY", tri == MEMORY)):
            c = _changed(out, rv, keep)
            assert c == 0.0, f"tri default: {c:.4f} of {name} px changed ({h}x{w})"
        assert (out[tri == UNKNOWN] != rv[tri == UNKNOWN]).any()        # true holes are still the model's
        legacy = m.smooth(rv, tri, steps=1, strict=False)              # legacy low-band mode: opt-in only
        assert (legacy[tri == VALID] != rv[tri == VALID]).any()


def test_default_smooth_tracer_pair_memory_and_sky_locked() -> None:
    rng = np.random.default_rng(1)
    h = w = 64
    layer = np.full((h, w), 3, np.uint8)                                # mostly memory
    layer[rng.random((h, w)) < 0.08] = 1                                # some observed
    layer[:6, :] = 4                                                    # sky band, drawn by the renderer
    layer[rng.random((h, w)) < 0.01] = 2                                # true holes
    valid = (layer != 0).astype(np.uint8)
    rv = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    q = validate_pair({"rv": rv, "valid": valid, "target": rv, "layer": layer,
                       "meta": json.dumps({"clip": "c", "t": 0, "cam": "pillarL"})})
    assert valid.mean() >= 0.98
    m = _tiny(6)
    out = m.smooth(q["rv"], q["tri"], steps=1)
    keep = (q["tri"] != UNKNOWN) | (layer == 4)                         # observed, memory, sky: never change
    c = _changed(out, rv, keep)
    assert c == 0.0, f"tracer pair default: {c:.4f} of observed/memory/sky px changed"
    assert (q["tri"][layer == 4] != UNKNOWN).all(), "sky (layer 4) must map to a non-hole state"
    holes = layer == 2
    assert holes.any() and (out[holes] != rv[holes]).any()


TESTS = [test_default_smooth_changes_no_valid_or_memory_px_at_valid_099,
         test_default_smooth_tracer_pair_memory_and_sky_locked]


def main() -> int:
    ran = skipped = 0
    for fn in TESTS:
        if not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        fn()
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_guard] {ran} passed, {skipped} skipped, of {len(TESTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
