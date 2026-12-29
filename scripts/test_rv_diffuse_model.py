#!/usr/bin/env python3
"""Offline CPU checks for gvd.rv_diffuse (RV smoother: pretrained few-step diffusion + LoRA).

Guarantees (from the spec + Skeptic pre-gate), one or more checks each:
G1 contract: smooth(rv HxWx3 uint8, valid HxW, steps=K) -> HxWx3 uint8 for any HxW >= 1, K = 1..4.
G2 mask convention: tri-state 0 UNKNOWN / 1 MEMORY / 2 VALID; binary 0/1 only when asked
   (binary_mask=True); anything else raises.
G3 valid low band (strict=False, legacy opt-in; was the default before the guard fix): on VALID px the masked 8x8 block means of the output equal rv's
   (float: exact; uint8: <= LOWBAND_BOUND); the sigma=4 masked Gaussian band is pulled to rv's;
   non-VALID px are untouched by the projection; the high band stays the model's (no hard blend).
G4 strict=True (DEFAULT since the guard fix): VALID and MEMORY px == rv bit-exact (scripts/test_rv_diffuse_guard.py).
G5 determinism: same seed -> same output; seed changes the noise.
G6 LoRA: base weights frozen, adapters zero-init (wrapping changes nothing), only adapters train,
   one fixed batch overfits (loss falls clearly), checkpoints only outside the repo.
G7 data: NPZ pair loader validates keys/dtypes/shapes; split manifest is sha256-pinned and train/val
   never share a clip; synthetic damage puts seams + hatch INSIDE VALID px and holes in UNKNOWN.
G8 weights: checkpoints.json pins a 40-char revision + sha256 per file + license + source URL,
   only few-step bases, default = SDXS; no weight files in the repo; cache outside the repo;
   diffusers/transformers only in the optional extra.
G9 resources: peak RSS bound (tiny stand-in in-suite; the real SDXS smoke is env-gated).
Torch-dependent checks skip visibly (skip_check) when torch is missing; the pretrained smoke runs
only with GVD_RV_DIFFUSE_SMOKE=1 + the optional extra + fetched weights (the suite never downloads).
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse import LOWBAND_BLOCK, LOWBAND_BOUND, LOWBAND_SIGMA, MEMORY, UNKNOWN, VALID  # noqa: E402
from gvd.rv_diffuse.consistency import (  # noqa: E402
    block_deviation,
    gauss_deviation,
    hard_blend,
    keep_non_holes,
    project_lowband,
    to_uint8,
    tri_state,
)
from gvd.rv_diffuse.data import (  # noqa: E402
    iter_pairs,
    iter_split,
    load_split_manifest,
    save_pair,
    synth_pair,
    synth_sequence,
)
from gvd.rv_diffuse.weights import cache_root, load_manifest  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
GAUSS_BOUND = 4.0  # measured max of the sigma=4 band after projection on the fuzz below is ~3.3


def _raises(exc, fn, *a, **k) -> None:
    try:
        fn(*a, **k)
    except exc:
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _fuzz_case(rng, h, w, saturated=False):
    import cv2
    rv = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3)).astype(np.float32), (0, 0), 3)
    rv = np.clip((rv - rv.mean()) * 6 + 128, 0, 255).astype(np.uint8)
    if saturated:
        rv[: h // 2] = 255
        rv[h // 2:, : max(1, w // 3)] = 0
    vm = rng.random((h, w)) < 0.7
    lf = cv2.resize(rng.normal(0, 20, (4, 4, 3)).astype(np.float32), (w, h))
    out = np.clip(rv + lf + rng.normal(0, 15, (h, w, 3)), 0, 255)
    return rv, vm, out


# ------------------------------------------------------------------ torch-free
def test_constants_exported() -> None:
    assert (UNKNOWN, MEMORY, VALID) == (0, 1, 2)
    assert LOWBAND_SIGMA == 4.0 and LOWBAND_BLOCK == 8 and LOWBAND_BOUND == 1.0


def test_mask_conventions() -> None:
    v = np.array([[0, 1, 2]], np.uint8)
    assert tri_state(v, (1, 3)).tolist() == [[0, 1, 2]]
    assert tri_state(np.array([[0, 1, 1]], np.uint8), (1, 3), binary_mask=True).tolist() == [[0, 2, 2]]
    _raises(ValueError, tri_state, v, (1, 3), binary_mask=True)          # 2 is not binary
    _raises(ValueError, tri_state, np.array([[3, 0, 0]], np.uint8), (1, 3))
    _raises(ValueError, tri_state, v, (3, 1))                             # shape mismatch
    _raises(ValueError, tri_state, v.astype(np.float32), (1, 3))          # float mask


def test_lowband_projection_exact_and_bounded() -> None:
    import cv2
    rng = np.random.default_rng(0)
    for h, w in ((64, 64), (37, 51), (5, 3), (96, 160)):
        for sat in (False, True):
            rv, vm, out = _fuzz_case(rng, h, w, sat)
            g_pre = gauss_deviation(out, rv, vm)
            p = project_lowband(out, rv, vm)
            assert block_deviation(p, rv, vm) < 1e-6, (h, w, sat)           # exact in float
            assert block_deviation(to_uint8(p), rv, vm) <= LOWBAND_BOUND      # bound after rounding
            g = gauss_deviation(p, rv, vm)
            assert g <= GAUSS_BOUND and g < 0.2 * g_pre, (g, g_pre)
            assert np.array_equal(p[~vm], out[~vm])                           # non-VALID untouched
            assert p.min() >= 0 and p.max() <= 255
            if vm.sum() > 64:
                hp_p = p - cv2.GaussianBlur(p, (0, 0), 1.0)
                hp_o = out - cv2.GaussianBlur(out, (0, 0), 1.0)
                corr = np.corrcoef(hp_p[vm].ravel(), hp_o[vm].ravel())[0, 1]
                assert corr > 0.7, corr                                        # high band kept
    rv, vm, out = _fuzz_case(rng, 16, 16)
    assert np.array_equal(project_lowband(out, rv, np.zeros_like(vm)), out)   # no VALID -> no-op


def test_hard_blend_strict() -> None:
    rng = np.random.default_rng(1)
    rv = rng.integers(0, 256, (20, 30, 3)).astype(np.uint8)
    tri = rng.integers(0, 3, (20, 30)).astype(np.uint8)
    model = rng.uniform(0, 255, (20, 30, 3))
    for feather in (0, 3):
        o = hard_blend(model, rv, tri, feather)
        assert np.array_equal(o[tri == VALID], rv[tri == VALID].astype(np.float64))
        assert np.array_equal(o[tri == UNKNOWN], model[tri == UNKNOWN])        # never pulled to junk rv
    o0 = hard_blend(model, rv, tri, 0)
    # MEMORY is evidence: copied bit-exact like VALID (Skeptic finding 4; was: MEMORY left as model output)
    assert np.array_equal(o0[tri == MEMORY], rv[tri == MEMORY].astype(np.float64))


def test_npz_loader_fixture() -> None:
    p = synth_pair(5, 24, 32)
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "one.npz"
        save_pair(f, p["rv"], p["valid"], p["target"], p["meta"])
        (got,) = list(iter_pairs(f))
        assert np.array_equal(got["rv"], p["rv"]) and np.array_equal(got["valid"], p["valid"])
        assert got["meta"]["clip"] == "synthetic-5"
        shard = Path(td) / "shard.npz"
        metas = np.array([json.dumps({"clip": "c%d" % i, "t": i, "cam": "f"}) for i in range(3)])
        np.savez(shard, rv=np.stack([p["rv"]] * 3), valid=np.stack([p["valid"]] * 3),
                 target=np.stack([p["target"]] * 3), meta=metas)
        assert [q["meta"]["clip"] for q in iter_pairs(shard)] == ["c0", "c1", "c2"]
        bad = Path(td) / "bad.npz"
        meta = np.array(json.dumps(p["meta"]))
        np.savez(bad, rv=p["rv"], valid=p["valid"], target=p["target"])               # no meta
        _raises(ValueError, lambda: list(iter_pairs(bad)))
        np.savez(bad, rv=p["rv"], valid=p["valid"].astype(np.float32), target=p["target"], meta=meta)
        _raises(ValueError, lambda: list(iter_pairs(bad)))
        np.savez(bad, rv=p["rv"], valid=p["valid"], target=p["target"][:-1], meta=meta)
        _raises(ValueError, lambda: list(iter_pairs(bad)))
        np.savez(bad, rv=p["rv"], valid=p["valid"] + 3, target=p["target"], meta=meta)
        _raises(ValueError, lambda: list(iter_pairs(bad)))
        # Tracer's builder: binary valid (drawn) + layer codes -> tri-state from layer
        layer = np.array([[0, 1, 2, 3, 4, 5]], np.uint8)
        real = Path(td) / "real.npz"
        np.savez(real, rv=np.zeros((1, 6, 3), np.uint8), valid=np.array([[0, 1, 1, 1, 1, 0]], np.uint8),
                 target=np.zeros((1, 6, 3), np.uint8), meta=meta, layer=layer, mem_valid=(layer == 3).astype(np.uint8))
        (q,) = list(iter_pairs(real))
        # sky (layer 4) is drawn by the renderer: locked as non-hole (MEMORY), was UNKNOWN before the guard fix
        assert q["tri"].tolist() == [[UNKNOWN, VALID, UNKNOWN, MEMORY, MEMORY, UNKNOWN]]
        assert q["mem_valid"].tolist() == [[0, 0, 0, 1, 0, 0]]


def test_split_manifest_pinned_and_disjoint() -> None:
    import hashlib
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for i, clip in enumerate(["c1", "c2", "c3", "c4"]):
            p = synth_pair(i, 16, 16)
            save_pair(d / (clip + ".npz"), p["rv"], p["valid"], p["target"], {"clip": clip, "t": 0, "cam": "f"})
        man = d / "split.json"
        man.write_text(json.dumps({"val_clips": ["c2", "c4"]}))
        sha = hashlib.sha256(man.read_bytes()).hexdigest()
        _raises(ValueError, load_split_manifest, man, "0" * 64)
        sets = load_split_manifest(man, sha)
        tr = {q["meta"]["clip"] for q in iter_split(d, sets, "train")}
        va = {q["meta"]["clip"] for q in iter_split(d, sets, "val")}
        assert tr == {"c1", "c3"} and va == {"c2", "c4"} and not tr & va
        # Tracer's form: explicit train / val lists (+ a holdout list that must never be read)
        (d / "sub").mkdir()
        p = synth_pair(9, 16, 16)
        save_pair(d / "sub" / "c5.npz", p["rv"], p["valid"], p["target"], {"clip": "c5", "t": 0, "cam": "f"})
        man.write_text(json.dumps({"version": 1, "train": ["c1"], "val": ["c2"], "holdout": ["c5"]}))
        sets = load_split_manifest(man, hashlib.sha256(man.read_bytes()).hexdigest())
        assert set(sets) == {"train", "val"}
        tr = {q["meta"]["clip"] for q in iter_split(d, sets, "train")}
        va = {q["meta"]["clip"] for q in iter_split(d, sets, "val")}
        assert tr == {"c1"} and va == {"c2"}                     # c3/c4 in no split, holdout c5 never read
        _raises(ValueError, lambda: list(iter_split(d, sets, "holdout")))
        man.write_text(json.dumps({"train": ["c1", "c2"], "val": ["c2"]}))
        _raises(ValueError, load_split_manifest, man, hashlib.sha256(man.read_bytes()).hexdigest())


def test_synthetic_damage_contract() -> None:
    a, b = synth_pair(7), synth_pair(7)
    assert all(np.array_equal(a[k], b[k]) for k in ("rv", "valid", "target", "band"))
    for s in range(12):
        p = synth_pair(s, 96, 128)
        v = p["valid"]
        assert p["rv"].dtype == np.uint8 and p["rv"].shape == (96, 128, 3) and set(np.unique(v)) <= {0, 1, 2}
        assert (v == UNKNOWN).any() and p["band"].any()
        assert (v[p["band"]] == VALID).all()                     # seams + hatch live INSIDE valid px
        assert (p["rv"][v == UNKNOWN] == 0).all()
        assert np.abs(p["rv"][p["band"]].astype(int) - p["target"][p["band"]]).mean() > 3
    seq = synth_sequence(3, frames=4, h=32, w=32)
    assert all(np.array_equal(f["target"], seq[0]["target"]) for f in seq)
    assert not np.array_equal(seq[0]["rv"], seq[1]["rv"])


def test_checkpoint_manifest_and_no_weights_in_repo() -> None:
    m = load_manifest()
    assert m["default"] == "sdxs-512-dreamshaper"
    sd = m["checkpoints"]["sdxs-512-dreamshaper"]
    assert sd["sources"][0]["repo"] == "IDKiro/sdxs-512-dreamshaper" and sd["sources"][0]["license"] == "openrail++"
    assert sd["native_steps"] == 1
    assert "sd15-inpaint-lcm" in m["checkpoints"]
    for name, ck in m["checkpoints"].items():
        assert ck["few_step"] is True, name
        for src in ck["sources"]:
            assert len(src["revision"]) == 40 and src["source_url"].startswith("https://huggingface.co/")
            assert src["revision"] in src["source_url"] and src["license"] and src["license_url"]
            assert all(len(f["sha256"]) == 64 for f in src["files"].values())
    if "sd-turbo" in m["checkpoints"]:
        assert m["checkpoints"]["sd-turbo"].get("non_commercial_flag") is True
    bad_ck = json.loads(json.dumps(sd))
    bad_ck["few_step"] = False
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "c.json"
        f.write_text(json.dumps({"default": "x", "checkpoints": {"x": bad_ck}}))
        _raises(ValueError, load_manifest, f)
        bad_ck["few_step"] = True
        bad_ck["sources"][0]["revision"] = "main"
        f.write_text(json.dumps({"default": "x", "checkpoints": {"x": bad_ck}}))
        _raises(ValueError, load_manifest, f)
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False).stdout
    heavy = [p for p in tracked.splitlines() if p.startswith("gvd/")
             and p.endswith((".safetensors", ".bin", ".ckpt", ".pt", ".pth", ".onnx"))]
    assert not heavy, heavy
    _raises(ValueError, cache_root, ROOT / "weights")
    assert ROOT not in cache_root(Path(tempfile.gettempdir()) / "rv-weights-test").parents


def test_optional_extra_not_in_base_requirements() -> None:
    base = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "diffusers" not in base and "transformers" not in base
    extra = (ROOT / "gvd/rv_diffuse/optional_extra.txt").read_text(encoding="utf-8").lower()
    assert "diffusers" in extra and "transformers" in extra


def test_fetch_script_refuses_repo_cache() -> None:
    proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_diffuse_fetch.py"), "--verify-only",
                           "--dest", str(ROOT / "weights_here")], capture_output=True, text=True, check=False,
                          timeout=60)
    assert proc.returncode != 0 and "inside the repo" in (proc.stderr + proc.stdout)
    assert not (ROOT / "weights_here").exists()


# ------------------------------------------------------------------ torch (tiny stand-in backbone)
def _tiny(seed: int = 0, perturb: bool = True):
    import torch
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    m = RVSmoother(TinyBackbone(seed=seed), seed=seed)
    m.enable_condition()
    if perturb:  # the zero-init side conv makes cond a no-op; give it weight so the path is exercised
        with torch.no_grad():
            g = torch.Generator().manual_seed(seed)
            w = m.backbone.unet["conv_in"].lora_cond.weight
            w.copy_(torch.randn(w.shape, generator=g) * 0.05)
    return m


def test_shapes_any_size_and_steps() -> None:
    m = _tiny()
    for h, w in ((1, 1), (7, 13), (33, 50), (64, 96)):
        p = synth_pair(h * 100 + w, max(h, 8), max(w, 8))
        rv, va = p["rv"][:h, :w], p["valid"][:h, :w]
        for k in (1, 2, 3, 4):
            o = m.smooth(rv, va, steps=k)
            assert o.shape == (h, w, 3) and o.dtype == np.uint8
    p = synth_pair(1, 16, 16)
    _raises(ValueError, m.smooth, p["rv"], p["valid"], steps=0)
    _raises(ValueError, m.smooth, p["rv"].astype(np.float32), p["valid"])
    assert m.timesteps(1) == [499] and m.timesteps(2) == [499, 249]


def test_determinism_seed() -> None:
    p = synth_pair(11, 40, 56)
    a, b = _tiny(0), _tiny(0)
    o1, o2 = a.smooth(p["rv"], p["valid"], steps=2), b.smooth(p["rv"], p["valid"], steps=2)
    assert np.array_equal(o1, o2) and np.array_equal(o1, a.smooth(p["rv"], p["valid"], steps=2))
    o3 = a.smooth(p["rv"], p["valid"], steps=2, seed=123)
    assert not np.array_equal(o1, o3)


def test_smooth_valid_rules() -> None:
    m = _tiny(2)
    for s in range(4):
        p = synth_pair(30 + s, 48, 64)
        vm = p["valid"] == VALID
        for k in (1, 4):
            o = m.smooth(p["rv"], p["valid"], steps=k)            # default config (Skeptic finding 1)
            mm = p["valid"] == MEMORY
            assert np.array_equal(o[vm], p["rv"][vm])             # default: VALID px == rv exactly (was: may change)
            assert np.array_equal(o[mm], p["rv"][mm])             # default: MEMORY px == rv exactly
            lo = m.smooth(p["rv"], p["valid"], steps=k, strict=False)  # legacy low-band mode, opt-in only
            assert block_deviation(lo, p["rv"], vm) <= LOWBAND_BOUND
            so = m.smooth(p["rv"], p["valid"], steps=k, strict=True, feather_px=2)
            assert np.array_equal(so[vm], p["rv"][vm])
        b = (p["valid"] == VALID).astype(np.uint8)
        ob = m.smooth(p["rv"], b, steps=1, binary_mask=True, strict=True)
        assert np.array_equal(ob[vm], p["rv"][vm])


def test_lora_frozen_zero_init_and_condition() -> None:
    import torch
    from gvd.rv_diffuse.model import LoRALinear, inject_lora, lora_parameters
    m = _tiny(3, perturb=False)
    p = synth_pair(3, 32, 32)
    before = m.smooth(p["rv"], p["valid"], steps=2)
    hits = inject_lora(m.backbone.lora_root(), rank=4)
    assert {"attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0"} <= set(hits)
    assert np.array_equal(before, m.smooth(p["rv"], p["valid"], steps=2))     # zero-init: same output
    lp = lora_parameters(m.backbone)
    assert lp and all(q.requires_grad for q in lp)
    assert any(n.endswith("lora_cond.weight") for n, _ in m.backbone.named_parameters())
    trainable = {n for n, q in m.backbone.lora_root().named_parameters() if q.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    assert isinstance(m.backbone.unet["attn1"].to_q, LoRALinear)
    _raises(ValueError, inject_lora, torch.nn.Conv2d(1, 1, 1))


def test_finetune_smoke_and_overfit_one_batch() -> None:
    from gvd.rv_diffuse.train import check_out_dir, train
    with tempfile.TemporaryDirectory() as td:
        s = train(backbone="tiny", steps=4, batch=2, crop=64, lr=1e-3, out=td, log_every=0)
        assert all(np.isfinite(s["losses"])) and s["base_frozen"] and s["lora_changed"]
        assert Path(s["ckpt"]).is_file() and Path(s["ckpt"]).parent == Path(td).resolve()
    _raises(ValueError, check_out_dir, ROOT / "ckpt")
    _raises(ValueError, train, backbone="tiny", steps=1, pairs="/nonexistent")            # needs pinned manifest
    _raises(ValueError, train, backbone="tiny", steps=1, pairs="/nonexistent", manifest=str(ROOT / "README.md"))
    o = train(backbone="tiny", steps=60, batch=4, crop=64, lr=1e-2, fixed_batch=True, log_every=0)
    assert o["base_frozen"] and o["loss_last"] <= 0.5 * o["loss_first"], (o["loss_first"], o["loss_last"])


def test_peak_rss_tiny_640x480() -> str | None:
    from gvd.rv_diffuse.train import peak_rss_mb
    m = _tiny(4)
    p = synth_pair(9, 480, 640)
    o = m.smooth(p["rv"], p["valid"], steps=1)
    assert o.shape == (480, 640, 3)
    rss = peak_rss_mb()
    if rss is None:
        skip_check("test_peak_rss_tiny_640x480", "resource module missing (Windows)")
        return "skip"
    assert rss <= 3072, rss


def test_pretrained_smoke_env_gated() -> None:
    """Real SDXS: LoRA smoke (128 px crop, 1 step, 3 optimizer steps) in a child process."""
    name = "test_pretrained_smoke_env_gated"
    if os.environ.get("GVD_RV_DIFFUSE_SMOKE") != "1":
        skip_check(name, "set GVD_RV_DIFFUSE_SMOKE=1 (needs optional extra + fetched weights)")
        return None
    if importlib.util.find_spec("diffusers") is None or importlib.util.find_spec("transformers") is None:
        skip_check(name, "optional extra gvd/rv_diffuse/optional_extra.txt not installed")
        return None
    from gvd.rv_diffuse.weights import verify
    if verify(hash_files=False):
        skip_check(name, "weights not fetched (scripts/rv_diffuse_fetch.py)")
        return None
    with tempfile.TemporaryDirectory() as td:
        summ = Path(td) / "s.json"
        proc = subprocess.run([sys.executable, "-m", "gvd.rv_diffuse.train", "--backbone", "sdxs-512-dreamshaper",
                               "--steps", "3", "--batch", "1", "--crop", "128", "--out", td, "--summary", str(summ)],
                              cwd=ROOT, capture_output=True, text=True, check=False, timeout=900)
        assert proc.returncode == 0, proc.stderr[-2000:]
        s = json.loads(summ.read_text())
        assert all(np.isfinite(s["losses"])) and s["base_frozen"] and s["lora_changed"]
        assert s["peak_rss_mb"] is None or s["peak_rss_mb"] <= 6144, s["peak_rss_mb"]


TORCH_TESTS = [
    test_shapes_any_size_and_steps,
    test_determinism_seed,
    test_smooth_valid_rules,
    test_lora_frozen_zero_init_and_condition,
    test_finetune_smoke_and_overfit_one_batch,
    test_peak_rss_tiny_640x480,
    test_pretrained_smoke_env_gated,
]

def _detail_case(rng, h, w):
    """High-detail rv (Skeptic c on 29259de): 2-px checkerboard + 1-px edges + light noise, so rv HAS a high band
    a smear can destroy (the blurred-noise fixture above has none). Model output = smear: heavy blur + faint noise."""
    import cv2
    yy, xx = np.mgrid[0:h, 0:w]
    chk = (((yy // 2) + (xx // 2)) % 2).astype(np.uint8)
    rv = np.stack([40 + 180 * chk, 200 - 160 * chk, 60 + 120 * (1 - chk)], -1).astype(np.int16)
    rv[:, w // 3] = 255
    rv[h // 2, :] = 0
    rv = np.clip(rv + rng.integers(-6, 7, rv.shape), 0, 255).astype(np.uint8)
    tri = np.where(rng.random((h, w)) < 0.5, MEMORY, VALID).astype(np.uint8)
    tri[rng.random((h, w)) < 0.05] = UNKNOWN
    out = np.clip(cv2.GaussianBlur(rv, (0, 0), 6.0).astype(np.float64) + rng.normal(0, 2, rv.shape), 0, 255)
    return rv, tri, out


def _hf_corr(a, b, m) -> float:
    import cv2
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    ha = a - cv2.GaussianBlur(a, (0, 0), 1.0)
    hb = b - cv2.GaussianBlur(b, (0, 0), 1.0)
    return float(np.corrcoef(ha[m].ravel(), hb[m].ravel())[0, 1])


def _detail_checks(rv, tri, out) -> None:
    locked = tri != UNKNOWN
    p = project_lowband(out, rv, tri == VALID)                 # legacy projection (opt-in strict=False path)
    assert block_deviation(to_uint8(p), rv, tri == VALID) <= LOWBAND_BOUND   # its block-mean contract still holds ...
    assert _hf_corr(p, rv, tri == VALID) < 0.7                # ... but it does NOT restore rv's detail (vs rv)
    s = keep_non_holes(out, rv, tri)                           # strict default rule
    assert np.array_equal(s[locked], rv[locked].astype(np.float64))         # detail == rv exactly on locked px


def _smooth_vs_rv(m, rv, tri, layer=None) -> None:
    """Default smooth() on a high-detail rv: locked px (tri != UNKNOWN) == rv bit-exact; free px are the model's."""
    out, st = m.smooth(rv, tri, steps=1, return_status=True, timeout_s=None)
    assert st["applied"], st
    locked = tri != UNKNOWN
    assert locked.any() and np.array_equal(out[locked], rv[locked]), "smooth(): locked px must equal rv bit-exact"
    free = ~locked if layer is None else (layer == 5)
    assert free.any() and (out[free] != rv[free]).any(), "smooth(): free px (layer 5 / holes) must not be copied from rv"


def test_detail_against_rv_high_detail_and_real_crops() -> None:
    """Detail against rv (not against the model output), THROUGH smooth() (Skeptic 1856e78 (c)): high-detail synthetic
    rv (always runs, CI) and real val crops (clip015 val snapshot, skipped visibly when the data is absent)."""
    rng = np.random.default_rng(7)
    m = _tiny(7)
    for h, w in ((64, 64), (37, 51), (96, 160)):
        rv, tri, fake = _detail_case(rng, h, w)
        _detail_checks(rv, tri, fake)                          # legacy projection vs rv (kept)
        _smooth_vs_rv(m, rv, tri)
    snap = Path(os.environ.get("GVD_RV_VAL_SNAPSHOT", "/workspace/gvd-data/rv_diffuse/zeroshot/val_snapshot/val"))
    files = sorted(snap.glob("*.npz")) if snap.is_dir() else []
    if not files:
        skip_check("test_detail_against_rv_high_detail_and_real_crops", f"real val crops absent ({snap})")
        return
    import cv2
    from gvd.rv_diffuse.data import iter_pairs
    n = 0
    for f in files[:: max(1, len(files) // 8)][:8]:
        (q,) = list(iter_pairs(f))
        rv, tri = q["rv"], q["tri"]
        fake = np.clip(cv2.GaussianBlur(rv, (0, 0), 6.0).astype(np.float64) + rng.normal(0, 2, rv.shape), 0, 255)
        if (tri != UNKNOWN).sum() > 64 and (tri == VALID).sum() > 64:
            _detail_checks(rv, tri, fake)
            _smooth_vs_rv(m, rv, tri, q.get("layer"))
            n += 1
    assert n > 0, "no real crop had enough locked px"

TESTS = [
    test_constants_exported,
    test_mask_conventions,
    test_lowband_projection_exact_and_bounded,
    test_detail_against_rv_high_detail_and_real_crops,
    test_hard_blend_strict,
    test_npz_loader_fixture,
    test_split_manifest_pinned_and_disjoint,
    test_synthetic_damage_contract,
    test_checkpoint_manifest_and_no_weights_in_repo,
    test_optional_extra_not_in_base_requirements,
    test_fetch_script_refuses_repo_cache,
]


def main() -> int:
    ran = skipped = 0
    for fn in TESTS + TORCH_TESTS:
        if fn in TORCH_TESTS and not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        if fn() == "skip":
            skipped += 1
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_model] {ran} passed, {skipped} skipped, of {len(TESTS) + len(TORCH_TESTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
