#!/usr/bin/env python3
"""Guard repro for the zero-shot smear (/workspace/rv_shots: ~90 % of each frame changed at valid 0.99).

Project direction (Michael, CHANGE 7:52): diffusion may only change true holes (valid=0); valid pixels stay
hard-copied (strict=True is the default). So with the DEFAULT call, no pixel that is not a true hole may change:
VALID, MEMORY (world-memory evidence) and sky (layer 4, drawn by the renderer) must come out bit-exact, on a
binary mask, a tri-state mask, and a Tracer-format pair (binary valid + layer, memory-dominant like clip015).
strict=False stays as the explicit legacy low-band opt-in.

Skeptic static findings on 6ae761d (/workspace/skeptic/rv-diff-model_6ae761d/findings_static.md):
(2) the default must be pinned (flipping strict back to False must fail a test); (3) the old fixtures are
blurred noise (sigma=3) and compared detail against the model output, so they cannot see a smear: here the rv
is high-detail (2-px checkerboard + 1-px edges) and the assertion is against rv; (4) hard_blend (strict helper)
copied only VALID: MEMORY must be copied too; (5) step cap must be the documented 1..4; the LoRA loader must
refuse missing or unexpected adapter keys.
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


def _raises(exc, fn, *a, **k) -> None:
    try:
        fn(*a, **k)
    except exc:
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _detail_rv(rng, h, w) -> np.ndarray:
    """High-detail rv: 2-px checkerboard plus 1-px bright/dark edges (real high band a smear would destroy)."""
    yy, xx = np.mgrid[0:h, 0:w]
    chk = (((yy // 2) + (xx // 2)) % 2).astype(np.uint8)
    rv = np.stack([40 + 180 * chk, 200 - 160 * chk, 60 + 120 * (1 - chk)], -1).astype(np.uint8)
    rv[:, w // 3] = (255, 255, 255)
    rv[h // 2, :] = (0, 0, 0)
    rv = rv.astype(np.int16) + rng.integers(-6, 7, rv.shape)
    return np.clip(rv, 0, 255).astype(np.uint8)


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


def test_default_is_pinned_strict_and_high_detail_rv_kept() -> None:
    import inspect
    from gvd.rv_diffuse.model import RVSmoother
    assert inspect.signature(RVSmoother.smooth).parameters["strict"].default is True, "strict must default True"
    m = _tiny(7)
    rng = np.random.default_rng(2)
    h, w = 64, 96
    rv = _detail_rv(rng, h, w)
    tri = np.where(rng.random((h, w)) < 0.5, MEMORY, VALID).astype(np.uint8)
    tri[rng.random((h, w)) < 0.03] = UNKNOWN
    d = m.smooth(rv, tri, steps=1)                                   # default config, no strict argument
    for name, keep in (("VALID", tri == VALID), ("MEMORY", tri == MEMORY)):
        c = _changed(d, rv, keep)
        assert c == 0.0, f"default: {c:.4f} of {name} px of the high-detail rv changed"
    assert np.array_equal(d, m.smooth(rv, tri, steps=1, strict=True))
    legacy = m.smooth(rv, tri, steps=1, strict=False)
    assert _changed(legacy, rv, tri != UNKNOWN) > 0.5                # the legacy mode is the smear: distinguishable


def test_hard_blend_copies_memory_too() -> None:
    from gvd.rv_diffuse.consistency import hard_blend
    rng = np.random.default_rng(3)
    rv = _detail_rv(rng, 20, 30)
    tri = rng.integers(0, 3, (20, 30)).astype(np.uint8)
    model = rng.uniform(0, 255, (20, 30, 3))
    for feather in (0, 3):
        o = hard_blend(model, rv, tri, feather)
        assert np.array_equal(o[tri == VALID], rv[tri == VALID].astype(np.float64))
        assert np.array_equal(o[tri == MEMORY], rv[tri == MEMORY].astype(np.float64)), "MEMORY must be copied"
        assert np.array_equal(o[tri == UNKNOWN], model[tri == UNKNOWN])   # true holes: model output


def test_step_cap_is_documented_1_to_4() -> None:
    from gvd.rv_diffuse import model as M
    assert M.MAX_STEPS == 4, M.MAX_STEPS
    m = _tiny(1)
    p_steps = [len(m.timesteps(k)) for k in (1, 2, 3, 4)]
    assert p_steps == [1, 2, 3, 4]
    _raises(ValueError, m.timesteps, 5)
    _raises(ValueError, m.timesteps, 8)


def test_lora_load_refuses_missing_or_unexpected_keys() -> None:
    import torch
    from gvd.rv_diffuse.model import inject_lora, load_lora, lora_state_dict
    m = _tiny(1, )
    inject_lora(m.backbone.lora_root(), rank=4)
    sd = lora_state_dict(m.backbone)
    assert sd
    load_lora(m.backbone, sd)                               # exact key set loads
    k0 = sorted(sd)[0]
    _raises(ValueError, load_lora, m.backbone, {k: v for k, v in sd.items() if k != k0})
    _raises(ValueError, load_lora, m.backbone, {**sd, "unet.not_an_adapter.weight": torch.zeros(1)})
    base_key = next(k for k in m.backbone.state_dict() if "lora_" not in k)
    _raises(ValueError, load_lora, m.backbone, {**sd, base_key: m.backbone.state_dict()[base_key]})


def test_tracer_locked_layers_bit_exact_and_362_lock_conflict() -> None:
    """Port of Historian's #362 lock test pattern (test_rv_diffuse_lock.py L1/L6), updated for GVD ruling 9:24 AM CT:
    locked = layers 1 (observed), 3 (memory), 4 (sky) come out bit-exact from the DEFAULT smooth; true holes =
    layers 0 (unfilled) + 2 (renderer hole fill) stay the model's. #362's lock.py restores pair valid > 0, which
    INCLUDES layer 2, so applying it after smooth would re-lock the hole fill: the test records that conflict
    (layer-2 px that the model changed are put back to rv by the valid>0 lock)."""
    rng = np.random.default_rng(4)
    h = w = 64
    layer = np.full((h, w), 3, np.uint8)
    layer[rng.random((h, w)) < 0.08] = 1
    layer[:6, :] = 4
    layer[6:8, :] = 2                                                   # hole fill: invented by classic inpaint = true hole
    layer[8:10, :] = 5                                                  # shadow: never drawn
    layer[rng.random((h, w)) < 0.005] = 0                               # unfilled
    valid = np.isin(layer, (1, 2, 3, 4)).astype(np.uint8)               # Tracer's binary drawn mask (includes layer 2)
    rv = _detail_rv(rng, h, w)
    q = validate_pair({"rv": rv, "valid": valid, "target": 255 - rv, "layer": layer,
                       "meta": json.dumps({"clip": "c", "t": 0, "cam": "pillarL"})})
    drawn = q["valid"] > 0
    assert drawn.mean() > 0.9 and (layer == 1)[drawn].mean() < 0.2      # L1: the mask mismatch (layer-VALID is small)
    m = _tiny(8)
    out = m.smooth(q["rv"], q["tri"], steps=1)                          # default, tri-state from layer (runner call)
    from gvd.rv_diffuse.data import LOCKED_LAYERS
    locked = np.isin(layer, LOCKED_LAYERS)
    c = _changed(out, rv, locked)
    assert c == 0.0, f"default: {c:.4f} of locked (layer 1/3/4) px changed"
    holes = np.isin(layer, (0, 2))
    assert holes.any() and (out[holes] != rv[holes]).any()              # V5: true holes (0+2) still the model's
    l2 = layer == 2
    relocked = np.where(drawn[..., None], rv, out)                      # #362 apply_lock(hard): valid > 0
    assert (out[l2] != rv[l2]).any() and np.array_equal(relocked[l2], rv[l2])   # conflict: #362 would undo layer-2 edits


def test_layer2_hole_fill_is_a_true_hole_and_model_may_replace_it() -> None:
    """GVD ruling 9:24 AM CT: layer 2 (the renderer's classic-inpaint hole fill) is invented, so it is a true hole and
    the diffusion model must be free to replace it. Locked bit-exact: layers 1 (observed), 3 (memory), 4 (sky).
    Holes: layers 0 (unfilled) and 2. Hole-region ACs are measured on layers 0+2."""
    rng = np.random.default_rng(9)
    h = w = 64
    layer = np.full((h, w), 3, np.uint8)
    layer[rng.random((h, w)) < 0.1] = 1
    layer[:6, :] = 4
    layer[20:28, 10:50] = 2                                             # hole fill band
    layer[40:44, 10:50] = 0                                             # unfilled band
    valid = np.isin(layer, (1, 2, 3, 4)).astype(np.uint8)
    rv = _detail_rv(rng, h, w)
    q = validate_pair({"rv": rv, "valid": valid, "target": 255 - rv, "layer": layer,
                       "meta": json.dumps({"clip": "c", "t": 0, "cam": "pillarL"})})
    assert (q["tri"][layer == 2] == UNKNOWN).all(), "layer 2 (hole fill) must map to a hole state (UNKNOWN)"
    m = _tiny(9)
    out = m.smooth(q["rv"], q["tri"], steps=1)
    from gvd.rv_diffuse.data import LOCKED_LAYERS
    locked = np.isin(layer, LOCKED_LAYERS)
    c = _changed(out, rv, locked)
    assert c == 0.0, f"default: {c:.4f} of locked (layer 1/3/4) px changed"
    l2 = layer == 2
    assert (out[l2] != rv[l2]).any(), "layer 2 (hole fill) is held: the model cannot replace the invented fill"


TESTS = [test_default_smooth_changes_no_valid_or_memory_px_at_valid_099,
         test_default_smooth_tracer_pair_memory_and_sky_locked,
         test_default_is_pinned_strict_and_high_detail_rv_kept,
         test_hard_blend_copies_memory_too,
         test_step_cap_is_documented_1_to_4,
         test_lora_load_refuses_missing_or_unexpected_keys,
         test_tracer_locked_layers_bit_exact_and_362_lock_conflict,
         test_layer2_hole_fill_is_a_true_hole_and_model_may_replace_it]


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
