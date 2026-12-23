#!/usr/bin/env python3
"""Hook-path mask check (Skeptic finding e on 29259de): the #366 hook builds tri with hook.tri_from_masks(observed,
memory) (origin/gvd/rv-diff-hook hook.py:35-40), which has no sky input, so sky (layer 4) arrives as UNKNOWN and the
strict default would let the model repaint it. data.tri_from_masks(observed, memory, sky) must lock sky as MEMORY,
matching data.tri_from_pair (layers 1, 3, 4 locked; 0 and 2 holes). Tiny backbone, synthetic layers."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse import MEMORY, UNKNOWN, VALID  # noqa: E402
from gvd.rv_diffuse.data import tri_from_pair  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _layers(seed=3, h=48, w=64):
    rng = np.random.default_rng(seed)
    layer = np.zeros((h, w), np.uint8)
    layer[h // 3:] = 1
    layer[rng.random((h, w)) < 0.15] = 3
    layer[: h // 6, :] = 4
    layer[h // 6: h // 6 + 3, :] = 2
    layer[h // 2: h // 2 + 2, :] = 5
    return layer, rng


def test_tri_from_masks_locks_sky_like_tri_from_pair() -> None:
    from gvd.rv_diffuse.data import tri_from_masks
    layer, _ = _layers()
    tri = tri_from_masks(layer == 1, layer == 3, layer == 4)
    assert np.array_equal(tri, tri_from_pair({"layer": layer, "valid": np.zeros_like(layer)}))
    assert (tri[layer == 4] == MEMORY).all() and (tri[layer == 3] == MEMORY).all() and (tri[layer == 1] == VALID).all()
    for hole in (0, 2, 5):
        assert (tri[layer == hole] == UNKNOWN).all(), hole
    old = tri_from_masks(layer == 1, layer == 3)                     # hook today: no sky -> sky UNKNOWN
    assert (old[layer == 4] == UNKNOWN).all()


def test_hook_style_tri_with_sky_keeps_sky_bit_exact() -> None:
    import torch
    from gvd.rv_diffuse.data import tri_from_masks
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    layer, rng = _layers(5)
    rv = rng.integers(0, 256, layer.shape + (3,), dtype=np.uint8)
    m = RVSmoother(TinyBackbone(seed=5), seed=5)
    m.enable_condition()
    with torch.no_grad():
        w = m.backbone.unet["conv_in"].lora_cond.weight
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(5)) * 0.05)
    sky = layer == 4
    out = m.smooth(rv, tri_from_masks(layer == 1, layer == 3, layer == 4), steps=1)
    assert np.array_equal(out[sky], rv[sky]), "sky repainted on the hook-style mask path"
    for keep in (layer == 1, layer == 3):
        assert np.array_equal(out[keep], rv[keep])
    holes = np.isin(layer, (0, 2))
    assert (out[holes] != rv[holes]).any()


def main() -> int:
    tests = [test_tri_from_masks_locks_sky_like_tri_from_pair, test_hook_style_tri_with_sky_keeps_sky_bit_exact]
    ran = failed = skipped = 0
    for fn in tests:
        if not HAVE_TORCH and fn is test_hook_style_tri_with_sky_keeps_sky_bit_exact:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:160]}")
            continue
        ran += 1
        print(f"PASS {fn.__name__}")
    print(f"[test_rv_diffuse_hookpath] {ran} passed, {failed} failed, {skipped} skipped, of {len(tests)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
