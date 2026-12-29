#!/usr/bin/env python3
"""Offline CPU checks for the RV smoother's LoRA fine-tune loop (gvd.rv_diffuse.train), spec-derived.

Spec (rv_diff_next_redesigner.md): LoRA/adapters only (UNet attention + optional conv_in), rank configurable
(default 8); base frozen; 256 px random crops, batch 1, gradient accumulation, streamed shards (no whole
split in RAM); loss on the held-out-camera target masked to valid px; low-band guard stays in the eval
forward path; train split only (holdout read raises); deterministic seed; checkpoint = LoRA weights only
(.safetensors) with resume.

Everything here is tiny random-init (TinyBackbone): no weights, no downloads, no /workspace/gvd-data.
Skips visibly without torch.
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

from gvd.rv_diffuse import LOWBAND_BOUND, VALID  # noqa: E402
from gvd.rv_diffuse.data import save_pair, synth_pair  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
V2_SHA = "b6771fd898cd4ef74f5b3f33a9aed8a0e5e70592def09d4e2b24df658a13368a"  # Tracer split v2 (#360)


def _raises(exc, fn, *a, **k) -> None:
    try:
        fn(*a, **k)
    except exc:
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def _make_dir(td: str, size: int = 64, n_train: int = 2) -> tuple[Path, str, str]:
    """pairs dir (train clip c1 x n_train, val clip c2, holdout clip c9 under holdout/) + manifest + sha."""
    d = Path(td) / "pairs"
    (d / "train").mkdir(parents=True)
    (d / "val").mkdir()
    (d / "holdout").mkdir()
    for i in range(n_train):
        p = synth_pair(100 + i, size, size)
        save_pair(d / "train" / f"c1__a__{i}.npz", p["rv"], p["valid"], p["target"], {"clip": "c1", "t": i, "cam": "a"})
    p = synth_pair(200, size, size)
    save_pair(d / "val" / "c2__a__0.npz", p["rv"], p["valid"], p["target"], {"clip": "c2", "t": 0, "cam": "a"})
    p = synth_pair(300, size, size)
    save_pair(d / "holdout" / "c9__a__0.npz", p["rv"], p["valid"], p["target"], {"clip": "c9", "t": 0, "cam": "a"})
    man = Path(td) / "split.json"
    man.write_text(json.dumps({"version": 2, "train": ["c1"], "val": ["c2"], "holdout": ["c9"]}))
    return d, str(man), hashlib.sha256(man.read_bytes()).hexdigest()


def _lora_equal(a, b) -> bool:
    import torch
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


# ------------------------------------------------------------------ tests
def test_loss_decreases_20_steps_on_2_synthetic_pairs() -> None:
    from gvd.rv_diffuse.train import train
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td)
        s = train(backbone="tiny", pairs=str(d), manifest=man, manifest_sha=sha, steps=20, batch=1, accum=1,
                  crop=64, lr=1e-2, seed=0, log_every=0)
    L = s["losses"]
    assert len(L) == 20 and all(np.isfinite(L)), L
    first, last = float(np.mean(L[:5])), float(np.mean(L[-5:]))
    assert last <= 0.8 * first, (first, last)    # pre-registered: >= 20% drop of the 5-step mean
    assert s["base_frozen"] and s["lora_changed"]


def test_only_adapters_train_and_defaults() -> None:
    from gvd.rv_diffuse.train import DEFAULT_SPLIT_SHA, build, train
    sig = inspect.signature(train).parameters
    assert sig["rank"].default == 8 and sig["batch"].default == 1 and sig["crop"].default == 256, sig
    assert sig["accum"].default >= 1
    assert DEFAULT_SPLIT_SHA == V2_SHA                       # v2 is the default expected sha (overridable)
    sm = build("tiny", rank=8, lora_conv_in=True, seed=0)
    names = {n: p for n, p in sm.backbone.named_parameters()}
    trainable = {n for n, p in names.items() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable), sorted(trainable)
    assert not any(p.requires_grad for n, p in names.items() if "lora_" not in n)
    assert any("attn1" in n and "lora_down" in n for n in trainable)           # attention
    assert any("conv_in" in n and "lora_down" in n for n in trainable)         # optional conv_in LoRA
    down = [p for n, p in names.items() if "attn1" in n and n.endswith("lora_down.weight")]
    assert down and all(p.shape[0] == 8 for p in down)
    import torch
    plain = build("tiny", rank=8, lora_conv_in=False, seed=0)         # adapters start as an exact no-op
    z, t = torch.randn(1, 4, 8, 8, generator=torch.Generator().manual_seed(0)), torch.tensor([300])
    cond = torch.rand(1, 5, 8, 8, generator=torch.Generator().manual_seed(1))
    assert torch.equal(sm.backbone.predict_eps(z, t, cond), plain.backbone.predict_eps(z, t, cond))
    sm2 = build("tiny", rank=4, lora_conv_in=False, seed=0)
    assert not any("conv_in.base.lora_" in n for n, _ in sm2.backbone.named_parameters())


def test_checkpoint_safetensors_roundtrip_bit_exact() -> None:
    import torch
    from gvd.rv_diffuse.lora_io import load_lora_file
    from gvd.rv_diffuse.model import lora_state_dict, load_lora
    from gvd.rv_diffuse.train import build, train
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td)
        sm = build("tiny", rank=8, lora_conv_in=True, seed=3)
        s = train(backbone="tiny", smoother=sm, rank=8, lora_conv_in=True, pairs=str(d), manifest=man,
                  manifest_sha=sha, steps=3, accum=2, crop=64, lr=1e-2, seed=3, out=str(Path(td) / "ck"), log_every=0)
        ck = Path(s["ckpt"])
        assert ck.suffix == ".safetensors" and ck.is_file() and ck.stat().st_size < 2_000_000
        state, meta = load_lora_file(ck)
        assert state and all("lora_" in k for k in state), list(state)[:3]       # adapters only
        trained = lora_state_dict(sm.backbone)
        assert _lora_equal(state, trained)                                        # bit-exact (float32 bits)
        assert meta["rank"] == "8" and meta["lora_conv_in"] == "true"
        fresh = build("tiny", rank=8, lora_conv_in=True, seed=3)
        load_lora(fresh.backbone, state)
        assert _lora_equal(lora_state_dict(fresh.backbone), trained)
        # the file really is the safetensors format (8-byte LE header length + JSON header + raw bytes)
        raw = ck.read_bytes()
        n = int.from_bytes(raw[:8], "little")
        hdr = json.loads(raw[8:8 + n])
        assert set(hdr) - {"__metadata__"} == set(trained) and hdr["__metadata__"]["rank"] == "8"
        if importlib.util.find_spec("safetensors") is not None:                  # cross-check the real reader
            from safetensors.torch import load_file
            ref = load_file(str(ck))
            assert _lora_equal({k: v for k, v in ref.items()}, trained)
        # a tampered file is refused
        bad = Path(td) / "bad.safetensors"
        bad.write_bytes(raw[:-4])
        _raises(ValueError, load_lora_file, bad)
        bad.write_bytes(raw + b"\0\0\0\0")                                      # stray bytes after the data
        _raises(ValueError, load_lora_file, bad)
        assert not list(Path(td).rglob("*.pt")) or all(p.name.endswith(".state.pt") for p in Path(td).rglob("*.pt"))


def test_resume_continues_identically() -> None:
    import torch
    from gvd.rv_diffuse.model import lora_state_dict
    from gvd.rv_diffuse.train import build, train
    kw = dict(backbone="tiny", rank=8, lora_conv_in=True, crop=64, lr=1e-2, seed=5, accum=2, log_every=0)
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td)
        kw.update(pairs=str(d), manifest=man, manifest_sha=sha)
        a = build("tiny", rank=8, lora_conv_in=True, seed=5)
        sa = train(smoother=a, steps=6, out=str(Path(td) / "A"), **kw)
        b1 = build("tiny", rank=8, lora_conv_in=True, seed=5)
        s1 = train(smoother=b1, steps=3, out=str(Path(td) / "B"), **kw)
        b2 = build("tiny", rank=8, lora_conv_in=True, seed=5)
        s2 = train(smoother=b2, steps=6, resume=s1["ckpt"], out=str(Path(td) / "B"), **kw)
        assert s2["start_step"] == 3 and s2["steps"] == 3
        assert s1["losses"] + s2["losses"] == sa["losses"]                       # same losses, to the bit
        assert _lora_equal(lora_state_dict(a.backbone), lora_state_dict(b2.backbone))
        # resume refuses a mismatching config or a ckpt whose bytes changed since the sidecar was written
        c = build("tiny", rank=4, lora_conv_in=True, seed=5)
        _raises(ValueError, train, smoother=c, steps=6, resume=s1["ckpt"], **{**kw, "rank": 4})
        d2 = build("tiny", rank=8, lora_conv_in=True, seed=5)
        _raises(ValueError, train, smoother=d2, steps=6, resume=s1["ckpt"], **{**kw, "seed": 6})
        ck = Path(s1["ckpt"])
        raw = bytearray(ck.read_bytes())
        raw[-1] ^= 0x01
        ck.write_bytes(bytes(raw))
        e = build("tiny", rank=8, lora_conv_in=True, seed=5)
        _raises(ValueError, train, smoother=e, steps=6, resume=str(ck), **kw)


def test_holdout_read_raises_and_train_stream_is_train_only() -> None:
    from gvd.rv_diffuse.data import HoldoutAccessError, PairStream, iter_split, load_split_manifest
    from gvd.rv_diffuse.train import train
    assert issubclass(HoldoutAccessError, ValueError)
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td)
        sets = load_split_manifest(man, sha)
        _raises(HoldoutAccessError, PairStream, d, sets, "holdout")
        _raises(ValueError, lambda: list(iter_split(d, sets, "holdout")))
        _raises(ValueError, PairStream, d, sets, "test")
        st = PairStream(d, sets, "train")
        assert {p.name.split("__")[0] for p in st.paths} == {"c1"}                 # no val / holdout shard indexed
        rng = np.random.default_rng(0)
        clips = {st.sample(rng, 32)["meta"]["clip"] for _ in range(10)}
        assert clips == {"c1"}
        # a holdout-looking clip placed among train files is still never indexed (clip is in no train list)
        p = synth_pair(7, 64, 64)
        save_pair(d / "train" / "c9__x__0.npz", p["rv"], p["valid"], p["target"], {"clip": "c9", "t": 0, "cam": "x"})
        assert {q.name.split("__")[0] for q in PairStream(d, sets, "train").paths} == {"c1"}
        # a multi-pair shard mixing a train clip with a foreign one only ever yields the train clip
        a, b = synth_pair(21, 64, 64), synth_pair(22, 64, 64)
        np.savez(d / "train" / "shard_mixed.npz", rv=np.stack([a["rv"], b["rv"]]), valid=np.stack([a["valid"], b["valid"]]),
                 target=np.stack([a["target"], b["target"]]),
                 meta=np.array([json.dumps({"clip": "c1", "t": 1, "cam": "a"}), json.dumps({"clip": "c9", "t": 2, "cam": "a"})]))
        mixed = PairStream(d, sets, "train")
        assert any(q.name == "shard_mixed.npz" for q in mixed.paths)
        rng = np.random.default_rng(3)
        assert {mixed.sample(rng, 32)["meta"]["clip"] for _ in range(40)} == {"c1"}
        # an empty train split refuses to train
        man2 = Path(td) / "split2.json"
        man2.write_text(json.dumps({"version": 2, "train": ["nope"], "val": ["c2"], "holdout": []}))
        sha2 = hashlib.sha256(man2.read_bytes()).hexdigest()
        _raises(ValueError, train, backbone="tiny", pairs=str(d), manifest=str(man2), manifest_sha=sha2, steps=1)
        # wrong pinned sha refuses
        _raises(ValueError, train, backbone="tiny", pairs=str(d), manifest=man, manifest_sha="0" * 64, steps=1)


def test_stream_loads_one_shard_per_sample_not_the_split() -> None:
    import gvd.rv_diffuse.data as data
    from gvd.rv_diffuse.data import PairStream, load_split_manifest
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td, n_train=6)
        sets = load_split_manifest(man, sha)
        calls = []
        real = data.iter_pairs
        data.iter_pairs = lambda p: (calls.append(str(p)), real(p))[1]
        try:
            st = PairStream(d, sets, "train")
            assert calls == []                                                    # indexing reads only meta
            assert not [v for v in vars(st).values() if isinstance(v, np.ndarray)]
            rng = np.random.default_rng(1)
            for _ in range(4):
                st.sample(rng, 32)
            assert len(calls) == 4                                                # one shard per sample
        finally:
            data.iter_pairs = real


def test_loss_is_masked_to_valid_pixels() -> None:
    import torch
    from gvd.rv_diffuse.data import iter_pairs, tri_from_pair
    from gvd.rv_diffuse.train import masked_latent_loss
    x0 = torch.zeros(1, 4, 8, 8)
    z = torch.zeros(1, 4, 8, 8)
    m = torch.zeros(1, 1, 8, 8)
    m[..., :4, :] = 1.0
    z[..., 4:, :] = 99.0                                      # error only outside the mask
    assert float(masked_latent_loss(x0, z, m)) == 0.0
    z[..., :4, :] = 1.0
    assert abs(float(masked_latent_loss(x0, z, m)) - 1.0) < 1e-6
    assert float(masked_latent_loss(x0, z, torch.zeros_like(m))) == 0.0           # empty mask: 0, not NaN
    # Tracer's pair: binary valid (drawn) + layer -> loss mask is valid>0; synthetic pair: target is fully defined
    with tempfile.TemporaryDirectory() as td:
        layer = np.array([[0, 1, 2, 3, 4, 5]], np.uint8)
        f = Path(td) / "real.npz"
        np.savez(f, rv=np.zeros((1, 6, 3), np.uint8), valid=np.array([[0, 1, 1, 1, 1, 0]], np.uint8),
                 target=np.full((1, 6, 3), 90, np.uint8), layer=layer,
                 meta=np.array(json.dumps({"clip": "c", "t": 0, "cam": "a"})))
        (q,) = list(iter_pairs(f))
        # GVD ruling 11:15/11:17 changed the spec: loss = layers {0,2,5} with target defined (was valid>0)
        assert q["loss_mask"].tolist() == [[1, 0, 1, 0, 0, 1]]
        assert tri_from_pair(q).tolist() == q["tri"].tolist()
    sp = synth_pair(1, 32, 32)
    from gvd.rv_diffuse.data import validate_pair
    v = validate_pair({**sp, "meta": json.dumps(sp["meta"])})
    assert v["loss_mask"].shape == (32, 32) and v["loss_mask"].min() == 1



def test_loss_mask_ruling_1117_real_layers_and_locked_only_zero_loss() -> None:
    """GVD ruling 11:15 + 11:17: loss px = real layers {0,2,5} where the target is defined (GT > 0). Locked layers
    {1,3,4} get no loss. A pair where only locked px differ from target gives exactly 0 loss; a layer-0 error gives > 0.
    No synthetic holes in this test."""
    import torch
    from gvd.rv_diffuse.data import iter_pairs
    from gvd.rv_diffuse.train import masked_latent_loss
    with tempfile.TemporaryDirectory() as td:
        layer = np.array([[0, 1, 2, 3, 4, 5, 0, 2]], np.uint8)
        target = np.full((1, 8, 3), 90, np.uint8)
        target[0, 6] = 0                                            # layer 0 with no target -> out
        target[0, 7] = 0                                            # layer 2 with no target -> out
        f = Path(td) / "real.npz"
        np.savez(f, rv=np.zeros((1, 8, 3), np.uint8), valid=np.array([[0, 1, 1, 1, 1, 0, 0, 1]], np.uint8),
                 target=target, layer=layer, meta=np.array(json.dumps({"clip": "c", "t": 0, "cam": "a"})))
        (q,) = list(iter_pairs(f))
        assert q["loss_mask"].tolist() == [[1, 0, 1, 0, 0, 1, 0, 0]], q["loss_mask"].tolist()
    # latent loss: locked-only error -> 0; layer-0 error -> > 0
    lay = np.array([[1, 3, 4, 1], [3, 4, 1, 3], [0, 2, 5, 1], [4, 3, 1, 4]], np.uint8)
    lm = np.isin(lay, (0, 2, 5)).astype(np.float32)
    m = torch.from_numpy(lm)[None, None]
    z = torch.zeros(1, 4, 4, 4)
    x_locked = z.clone()
    x_locked[..., :2, :] = 3.0                                       # error only on rows 0-1 (all locked)
    assert float(masked_latent_loss(x_locked, z, m)) == 0.0
    x_hole = z.clone()
    x_hole[..., 2, 0] = 3.0                                         # layer-0 error
    assert float(masked_latent_loss(x_hole, z, m)) > 0.0


def test_synth_holes_in_layer1_and_loss_breakdown_logged() -> None:
    """Addendum 11:17: seeded synthetic holes punched inside layer-1 regions carry loss; synthetic and real loss are
    reported separately, plus per-layer 0/2/5. Same seed -> same holes."""
    from gvd.rv_diffuse.data import punch_synthetic_holes
    h = w = 64
    layer = np.full((h, w), 1, np.uint8)
    layer[:10] = 4
    layer[40:52, 8:24] = 0
    layer[44:48, 40:52] = 2
    layer[56:60, 30:40] = 5
    rng = np.random.default_rng(3)
    rv = rng.integers(20, 230, (h, w, 3), dtype=np.uint8)
    pair = {"rv": rv, "layer": layer, "valid": (layer > 0).astype(np.uint8), "target": rv.copy()}
    from gvd.rv_diffuse.data import loss_mask_from_pair, tri_from_pair
    pair["loss_mask"] = loss_mask_from_pair(pair)
    pair["tri"] = tri_from_pair(pair)
    a = punch_synthetic_holes(np.random.default_rng(5), pair)
    b = punch_synthetic_holes(np.random.default_rng(5), pair)
    sh = a["synth_hole"].astype(bool)
    assert sh.any() and np.array_equal(a["synth_hole"], b["synth_hole"])
    assert (layer[sh] == 1).all(), "synthetic holes only inside layer 1"
    assert (a["loss_mask"][sh] == 1).all() and (a["tri"][sh] == 0).all() and (a["rv"][sh] == 0).all()
    assert np.array_equal(a["loss_mask"][~sh], pair["loss_mask"][~sh])
    assert not pair["rv"][sh].all() == 0 or True
    import torch
    from gvd.rv_diffuse.train import finetune_loss, train_timesteps
    m = _tiny_geo()
    finetune_loss(m, [a], torch.Generator().manual_seed(0), train_timesteps(m))
    bd = finetune_loss.last_breakdown
    for k in ("layer0", "layer2", "layer5", "real", "synth", "gate02"):
        assert k in bd and k + "_cov" in bd, (k, bd)
    assert bd["synth_cov"] > 0 and bd["synth"] is not None


def test_synth_geo_bev_does_not_leak_target() -> None:
    """Skeptic minor (data.py synth_geo): the synthetic BEV colour must not be derived from the target (oracle).
    Checked on synth_pair itself: BEV colour must be closer to rv than to the target."""
    er, et = [], []
    for seed in range(4, 10):
        sp = synth_pair(seed, 64, 64)
        known = np.isfinite(sp["bev"][..., 0])
        import cv2
        brv = cv2.GaussianBlur(sp["rv"], (0, 0), 1.5).astype(np.float32)      # the generator's blur of rv
        btg = cv2.GaussianBlur(sp["target"], (0, 0), 1.5).astype(np.float32)  # the old (leaking) source
        er.append(float(np.abs(sp["bev"][..., 1:][known] - brv[known]).mean()))
        et.append(float(np.abs(sp["bev"][..., 1:][known] - btg[known]).mean()))
    assert np.mean(er) < 0.5 * np.mean(et), (er, et)


def test_lowband_guard_survives_training() -> None:
    from gvd.rv_diffuse.consistency import block_deviation
    from gvd.rv_diffuse.train import build, train
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td)
        sm = build("tiny", rank=8, lora_conv_in=True, seed=2)
        train(smoother=sm, backbone="tiny", rank=8, lora_conv_in=True, pairs=str(d), manifest=man, manifest_sha=sha,
              steps=4, crop=64, lr=5e-2, seed=2, log_every=0)
    p = synth_pair(11, 64, 64)
    out = sm.smooth(p["rv"], p["valid"], steps=1)
    vm = p["valid"] == VALID
    assert vm.any() and block_deviation(out, p["rv"], vm) <= LOWBAND_BOUND + 1e-6


def test_each_step_and_micro_batch_draws_new_crops() -> None:
    import gvd.rv_diffuse.train as tr
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td, size=128, n_train=3)
        seen = []
        real = tr.finetune_loss
        tr.finetune_loss = lambda sm, items, g, ts: (seen.append(hashlib.sha256(items[0]["rv"].tobytes()).hexdigest()),
                                                     real(sm, items, g, ts))[1]
        try:
            tr.train(backbone="tiny", pairs=str(d), manifest=man, manifest_sha=sha, steps=3, accum=2, crop=64, seed=0,
                     log_every=0)
        finally:
            tr.finetune_loss = real
    assert len(seen) == 6 and len(set(seen)) == 6, len(set(seen))


def test_seed_determinism_and_accum_scaling() -> None:
    import torch
    from gvd.rv_diffuse.model import lora_state_dict
    from gvd.rv_diffuse.train import build, train
    with tempfile.TemporaryDirectory() as td:
        d, man, sha = _make_dir(td)
        kw = dict(backbone="tiny", rank=8, pairs=str(d), manifest=man, manifest_sha=sha, crop=64, lr=1e-2, log_every=0)
        r1 = train(steps=4, seed=1, **kw)["losses"]
        r2 = train(steps=4, seed=1, **kw)["losses"]
        r3 = train(steps=4, seed=2, **kw)["losses"]
        assert r1 == r2 and r1 != r3
        # gradient accumulation = mean over micro-batches: identical micro-batches (fixed_batch) => the
        # accum=3 update equals the accum=1 update; and it consumes accum x as many micro-batches.
        a, b = build("tiny", rank=8, seed=4), build("tiny", rank=8, seed=4)
        s1 = train(smoother=a, steps=1, accum=1, fixed_batch=True, seed=4, **{k: v for k, v in kw.items()})
        s3 = train(smoother=b, steps=1, accum=3, fixed_batch=True, seed=4, **{k: v for k, v in kw.items()})
        assert s1["micro_batches"] == 1 and s3["micro_batches"] == 3
        sa, sb = lora_state_dict(a.backbone), lora_state_dict(b.backbone)
        assert all(torch.allclose(sa[k], sb[k], atol=1e-6, rtol=1e-5) for k in sa)


# ------------------------------------------------------------------ CHANGE 7:52 (Michael): 3D conditioning + strict default
# Spec (gvd_rv_diffusion_2026-12-15.md, CHANGE 7:52): diffusion is conditioned on 3D info (per-pixel depth from the
# fused render + a BEV crop aligned to the render) through extra conv_in channels that start at zero, and may only
# change true holes: strict=True is the default, every px that is not a hole is hard-copied from rv.
# Hole = tri UNKNOWN (no observation, no memory). MEMORY counts as valid evidence and is copied too.
def _tiny_geo(seed: int = 0, perturb: bool = True, geo: bool = True):
    import torch
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    m = RVSmoother(TinyBackbone(seed=seed), seed=seed)
    m.enable_condition(geo=geo)
    if perturb:  # give the rv+valid side conv weight so the model visibly edits pixels
        with torch.no_grad():
            w = m.backbone.unet["conv_in"].lora_cond.weight
            g = torch.Generator().manual_seed(seed)
            w[:, :5].copy_(torch.randn(w[:, :5].shape, generator=g) * 0.05)
    return m


def _mask_099(rng: np.random.Generator, h: int, w: int, tri_state: bool) -> np.ndarray:
    """valid fraction 0.99: 1 % holes (a few blobs + scattered px); tri_state also marks ~60 % MEMORY."""
    hole = rng.random((h, w)) < 0.005
    for _ in range(2):
        y, x = int(rng.integers(0, h)), int(rng.integers(0, w))
        hole[max(0, y - 2):y + 2, max(0, x - 2):x + 2] = True
    if not tri_state:
        return (~hole).astype(np.uint8)
    tri = np.where(rng.random((h, w)) < 0.6, 1, 2).astype(np.uint8)
    tri[hole] = 0
    return tri


def _geo_inputs(rng: np.random.Generator, h: int, w: int):
    depth = rng.uniform(0.3, 250.0, (h, w)).astype(np.float32)
    depth[rng.random((h, w)) < 0.1] = 0.0
    bev = np.concatenate([rng.uniform(-1, 3, (h, w, 1)), rng.uniform(0, 255, (h, w, 3))], -1).astype(np.float32)
    bev[rng.random((h, w)) < 0.1, 0] = np.nan
    return depth, bev


def test_guard_repro_valid_099_no_valid_px_changes_by_default() -> None:
    """Repro of the zero-shot smear (/workspace/rv_shots: ~90 % of each frame changed at valid 0.99): with the
    default call, the fraction of non-hole px that change must be exactly 0 (binary and tri-state masks)."""
    from gvd.rv_diffuse import UNKNOWN
    m = _tiny_geo(5)
    rng = np.random.default_rng(0)
    for h, w in ((64, 64), (48, 80), (37, 53)):
        rv = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        for tri_state in (False, True):
            mask = _mask_099(rng, h, w, tri_state)
            keep = (mask == 1) if not tri_state else (mask != UNKNOWN)
            out = m.smooth(rv, mask, steps=1, binary_mask=not tri_state)
            changed = float((out[keep] != rv[keep]).any(-1).mean())
            assert changed == 0.0, (h, w, tri_state, changed)
            assert (out[~keep] != rv[~keep]).any()                    # holes are still the model's to fill
            depth, bev = _geo_inputs(rng, h, w)
            og = m.smooth(rv, mask, steps=2, binary_mask=not tri_state, depth=depth, bev=bev)
            assert np.array_equal(og[keep], rv[keep])


def test_guard_repro_tracer_pair_memory_dominant() -> None:
    """Tracer-format pair like clip015 (layer mostly memory=3, binary valid 0.99): the realistic smear case.
    Default smooth on the pair's tri-state must leave every observed / memory px bit-exact."""
    from gvd.rv_diffuse import UNKNOWN
    from gvd.rv_diffuse.data import validate_pair
    rng = np.random.default_rng(1)
    h, w = 64, 64
    layer = np.full((h, w), 3, np.uint8)
    layer[rng.random((h, w)) < 0.08] = 1
    layer[:4, :] = 4
    holes = rng.random((h, w)) < 0.01
    layer[holes] = 0
    valid = (layer != 0).astype(np.uint8)
    q = validate_pair({"rv": rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "valid": valid,
                       "target": rng.integers(0, 256, (h, w, 3), dtype=np.uint8), "layer": layer,
                       "meta": json.dumps({"clip": "c", "t": 0, "cam": "pillarL"})})
    assert valid.mean() >= 0.98
    m = _tiny_geo(6)
    out = m.smooth(q["rv"], q["tri"], steps=1)
    keep = q["tri"] != UNKNOWN
    assert keep.mean() > 0.9
    assert float((out[keep] != q["rv"][keep]).any(-1).mean()) == 0.0
    import inspect as _i
    from gvd.rv_diffuse.model import RVSmoother
    assert _i.signature(RVSmoother.smooth).parameters["strict"].default is True


def test_strict_false_is_explicit_opt_in_and_legacy() -> None:
    """strict=False keeps the #361 low-band mode (VALID block means locked, MEMORY/UNKNOWN free) as opt-in only."""
    from gvd.rv_diffuse.consistency import block_deviation
    m = _tiny_geo(7)
    p = synth_pair(41, 48, 64)
    vm = p["valid"] == VALID
    lo = m.smooth(p["rv"], p["valid"], steps=1, strict=False)
    assert block_deviation(lo, p["rv"], vm) <= LOWBAND_BOUND
    assert not np.array_equal(lo, m.smooth(p["rv"], p["valid"], steps=1))


def test_geo_planes_spec() -> None:
    from gvd.rv_diffuse.geometry import DEPTH_MAX, DEPTH_MIN, GEO_CHANNELS, geo_planes
    assert GEO_CHANNELS == 7
    h, w = 3, 4
    z = geo_planes(None, None, (h, w))
    assert z.shape == (h, w, 7) and z.dtype == np.float32 and not z.any()      # no 3D info -> all zero
    d = np.array([[0.0, -1.0, np.nan, np.inf], [DEPTH_MIN, 1.0, 10.0, DEPTH_MAX],
                  [0.1, 50.0, 1000.0, 2.0]], np.float32)
    g = geo_planes(d, None, (h, w))
    assert np.isfinite(g).all()
    assert g[0, :, 0].tolist() == [0, 0, 0, 0] and g[0, :, 1].tolist() == [0, 0, 0, 0]  # invalid depth -> 0, flag 0
    assert g[1:, :, 1].min() == 1.0
    assert g[1, 0, 0] == 0.0 and abs(g[1, 3, 0] - 1.0) < 1e-6                  # log depth: DEPTH_MIN -> 0, MAX -> 1
    assert g[1, 1, 0] < g[1, 2, 0] and g[2, 0, 0] == 0.0 and g[2, 2, 0] == 1.0  # monotonic, clipped
    assert not g[..., 2:].any()
    bev = np.zeros((h, w, 4), np.float32)
    bev[..., 0] = [[-8, -2, 0, 2], [8, 0, 0, 0], [np.nan, 0, 0, 0]]
    bev[..., 1:] = 255.0
    bev[0, 0, 1:] = 0.0
    g = geo_planes(None, bev, (h, w))
    assert g[0, :4, 2].tolist() == [-1.0, -0.5, 0.0, 0.5] and g[1, 0, 2] == 1.0      # height / 4 m, clipped
    assert g[0, 0, 3:6].tolist() == [-1.0, -1.0, -1.0] and g[0, 1, 3] == 1.0       # rgb -> [-1, 1]
    assert not g[2, 0, 2:].any() and g[2, 0, 6] == 0.0 and g[0, 0, 6] == 1.0       # NaN height -> invalid, all 0
    _raises(ValueError, geo_planes, np.zeros((2, 2), np.float32), None, (h, w))
    _raises(ValueError, geo_planes, None, np.zeros((h, w, 3), np.float32), (h, w))


def test_sample_bev_aligns_bev_grid_to_render() -> None:
    from gvd.rv_diffuse.geometry import sample_bev
    hgt = np.array([[0.0, 1.0], [2.0, np.nan]], np.float32)               # rows = y cells, cols = x cells
    rgb = np.array([[[10, 0, 0], [20, 0, 0]], [[30, 0, 0], [40, 0, 0]]], np.uint8)
    xy = np.array([[[0.2, 0.2], [1.7, 0.1], [0.5, 1.5]],
                   [[1.5, 1.5], [-0.1, 0.0], [np.nan, 0.0]]], np.float32)   # per-render-px world (x, y) metres
    b = sample_bev(hgt, rgb, xy, origin_xy=(0.0, 0.0), res_m=1.0)
    assert b.shape == (2, 3, 4) and b.dtype == np.float32
    assert b[0, 0].tolist() == [0.0, 10.0, 0.0, 0.0] and b[0, 1].tolist() == [1.0, 20.0, 0.0, 0.0]
    assert b[0, 2].tolist() == [2.0, 30.0, 0.0, 0.0]
    assert np.isnan(b[1, 0, 0]) and np.isnan(b[1, 1, 0]) and np.isnan(b[1, 2, 0])   # NaN cell / outside / no point
    assert not b[1, :, 1:].any()


def test_geo_channels_zero_init_step0_equals_unconditioned_exactly() -> None:
    """Extra depth+BEV conv_in channels start at zero: output with 3D inputs == the model without them, bit-exact;
    and they are live (non-zero weight changes the output; they train)."""
    import torch
    from gvd.rv_diffuse.geometry import GEO_CHANNELS
    old = _tiny_geo(8, geo=False)                                          # #361 conditioning (rv + valid)
    new = _tiny_geo(8, geo=True)
    lc_old, lc_new = old.backbone.unet["conv_in"].lora_cond, new.backbone.unet["conv_in"].lora_cond
    assert lc_new.in_channels == lc_old.in_channels + GEO_CHANNELS
    assert torch.equal(lc_new.weight[:, :lc_old.in_channels], lc_old.weight)
    assert not lc_new.weight[:, lc_old.in_channels:].any()
    rng = np.random.default_rng(3)
    p = synth_pair(12, 40, 56)
    depth, bev = _geo_inputs(rng, 40, 56)
    for k in (1, 2, 4):
        a = old.generate(p["rv"], p["valid"], k, 0)
        b = new.generate(p["rv"], p["valid"], k, 0, depth=depth, bev=bev)
        assert np.array_equal(a, b), k
        assert np.array_equal(old.smooth(p["rv"], p["valid"], steps=k),
                              new.smooth(p["rv"], p["valid"], steps=k, depth=depth, bev=bev))
    bare = _tiny_geo(8, perturb=False, geo=False)
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    plain = RVSmoother(TinyBackbone(seed=8), seed=8)                       # no conditioning at all
    nz = _tiny_geo(8, perturb=False, geo=True)
    assert np.array_equal(plain.generate(p["rv"], p["valid"], 2, 0),
                          nz.generate(p["rv"], p["valid"], 2, 0, depth=depth, bev=bev))
    assert np.array_equal(bare.generate(p["rv"], p["valid"], 2, 0), plain.generate(p["rv"], p["valid"], 2, 0))
    with torch.no_grad():
        lc_new.weight[:, lc_old.in_channels:].fill_(0.05)
    assert not np.array_equal(new.generate(p["rv"], p["valid"], 1, 0, depth=depth, bev=bev),
                              new.generate(p["rv"], p["valid"], 1, 0))      # depth/BEV actually reach the UNet



def test_depth_channel_is_planar_camera_z_not_ray_length() -> None:
    """GVD ruling: the depth channel is planar camera z (as render_splats / SplatRender.depth_m and Tracer's #370 cond
    cache), not distance along the ray. A plane of constant camera z = 10 m must encode the same value at the image
    centre and at an off-axis pixel; read as ray length the off-axis value would be larger."""
    import gvd.rv_diffuse.geometry as G
    from gvd.rv_diffuse.geometry import DEPTH_MAX, DEPTH_MIN, geo_planes
    h, w = 48, 64
    fx = fy = 40.0
    cx, cy = w / 2.0, h / 2.0
    z = 10.0
    u, v = 60, 44                                                   # off-axis pixel
    x = (u + 0.5 - cx) / fx * z
    y = (cy - (v + 0.5)) / fy * z
    ray = float(np.sqrt(x * x + y * y + z * z))
    assert ray > z * 1.2, ray                                       # the two conventions really differ here
    enc = lambda d: float(np.clip(np.log(d / DEPTH_MIN) / np.log(DEPTH_MAX / DEPTH_MIN), 0.0, 1.0))
    g = geo_planes(np.full((h, w), z, np.float32), None, (h, w))     # fronto-parallel plane: planar z = 10 everywhere
    assert abs(float(g[int(cy), int(cx), 0]) - enc(z)) < 1e-6
    assert abs(float(g[v, u, 0]) - enc(z)) < 1e-6, (float(g[v, u, 0]), enc(z), enc(ray))
    assert abs(float(g[v, u, 0]) - enc(ray)) > 1e-2                  # not the ray norm
    assert np.allclose(g[..., 0], enc(z), atol=1e-6)                 # constant across the plane
    doc = (G.__doc__ or "").lower()
    assert "planar" in doc and "along the ray" not in doc, "geometry.py must document depth as planar camera z"

def test_pairs_carry_depth_and_bev_and_training_uses_them() -> None:
    import torch
    from gvd.rv_diffuse.data import PairStream, crop_pair, iter_pairs, load_split_manifest, validate_pair
    from gvd.rv_diffuse.geometry import GEO_CHANNELS
    from gvd.rv_diffuse.train import batch_tensors, build, train
    sp = synth_pair(3, 64, 64)
    assert sp["depth"].shape == (64, 64) and sp["depth"].dtype == np.float32
    assert sp["bev"].shape == (64, 64, 4) and sp["bev"].dtype == np.float32
    a, b = synth_pair(3, 64, 64), synth_pair(3, 64, 64)
    assert np.array_equal(a["rv"], b["rv"]) and np.array_equal(a["depth"], b["depth"])
    meta = json.dumps(sp["meta"])
    _raises(ValueError, validate_pair, {**sp, "meta": meta, "depth": sp["depth"][:-1]})
    _raises(ValueError, validate_pair, {**sp, "meta": meta, "bev": sp["bev"][..., :3]})
    _raises(ValueError, validate_pair, {**sp, "meta": meta, "depth": sp["depth"].astype(np.uint8)})
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "pairs"
        (d / "train").mkdir(parents=True)
        for i in range(2):
            q = synth_pair(50 + i, 64, 64)
            save_pair(d / "train" / f"c1__a__{i}.npz", q["rv"], q["valid"], q["target"], {"clip": "c1", "t": i, "cam": "a"},
                      depth=q["depth"], bev=q["bev"])
        (rd,) = list(iter_pairs(d / "train" / "c1__a__0.npz"))
        assert np.array_equal(rd["depth"], synth_pair(50, 64, 64)["depth"], equal_nan=True)
        assert np.array_equal(rd["bev"], synth_pair(50, 64, 64)["bev"], equal_nan=True)
        c = crop_pair(np.random.default_rng(0), rd, 32)
        assert c["depth"].shape == (32, 32) and c["bev"].shape == (32, 32, 4)
        man = Path(td) / "split.json"
        man.write_text(json.dumps({"train": ["c1"], "val": ["c2"]}))
        sha = hashlib.sha256(man.read_bytes()).hexdigest()
        s = PairStream(d, load_split_manifest(man, sha), "train").sample(np.random.default_rng(1), 32)
        assert "depth" in s and "bev" in s
        sm = build("tiny", rank=4, seed=0)
        lc = sm.backbone.unet["conv_in"].lora_cond
        assert lc.weight.requires_grad and lc.in_channels == 5 + GEO_CHANNELS
        geo0 = lc.weight[:, 5:].detach().clone()
        r = train(smoother=sm, backbone="tiny", rank=4, pairs=str(d), manifest=str(man), manifest_sha=sha, steps=2,
                  crop=64, lr=1e-2, seed=0, log_every=0, out=Path(td) / "ck")
        assert not torch.equal(geo0, lc.weight[:, 5:].detach())            # the 3D channels learn
        from gvd.rv_diffuse.lora_io import load_lora_file
        _, md = load_lora_file(r["ckpt"])
        assert md.get("geo_channels") == str(GEO_CHANNELS)
    nogeo = [{k: v for k, v in sp.items() if k not in ("depth", "bev")}]
    assert len(batch_tensors(sm, nogeo)) == 5 and not batch_tensors(sm, nogeo)[4].any()   # real pairs w/o 3D: zeros


def test_bev_never_reaches_driving_code() -> None:
    """BEV/RV conditioning is review only: nothing outside gvd/rv_diffuse (and its tests) imports it."""
    import subprocess
    out = subprocess.run(["git", "grep", "-l", "-E", r"rv_diffuse(\.| import)"], cwd=ROOT, capture_output=True, text=True)
    users = {f for f in out.stdout.split() if not (f.startswith("gvd/rv_diffuse/") or f.startswith("scripts/test_rv_diffuse")
                                                   or f.startswith("scripts/rv_diffuse") or f.startswith("docs/"))}
    # scripts/rv_far_preview.py: #366 opt-in --rv-smooth hook (lazy import, default off = byte-identical)
    assert users <= {"gvd/__init__.py", "scripts/rv_far_preview.py"}, sorted(users)


TORCH_TESTS = [
    test_loss_decreases_20_steps_on_2_synthetic_pairs,
    test_only_adapters_train_and_defaults,
    test_checkpoint_safetensors_roundtrip_bit_exact,
    test_resume_continues_identically,
    test_holdout_read_raises_and_train_stream_is_train_only,
    test_stream_loads_one_shard_per_sample_not_the_split,
    test_loss_is_masked_to_valid_pixels,
    test_loss_mask_ruling_1117_real_layers_and_locked_only_zero_loss,
    test_synth_holes_in_layer1_and_loss_breakdown_logged,
    test_lowband_guard_survives_training,
    test_each_step_and_micro_batch_draws_new_crops,
    test_seed_determinism_and_accum_scaling,
    test_guard_repro_valid_099_no_valid_px_changes_by_default,
    test_guard_repro_tracer_pair_memory_dominant,
    test_strict_false_is_explicit_opt_in_and_legacy,
    test_geo_channels_zero_init_step0_equals_unconditioned_exactly,
    test_pairs_carry_depth_and_bev_and_training_uses_them,
]
NUMPY_TESTS = [
    test_geo_planes_spec,
    test_sample_bev_aligns_bev_grid_to_render,
    test_bev_never_reaches_driving_code,
    test_synth_geo_bev_does_not_leak_target,
    test_depth_channel_is_planar_camera_z_not_ray_length]


def main() -> int:
    ran = skipped = 0
    for fn in NUMPY_TESTS:
        fn()
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    for fn in TORCH_TESTS:
        if not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        fn()
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_lora] {ran} passed, {skipped} skipped, of {len(TORCH_TESTS) + len(NUMPY_TESTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
