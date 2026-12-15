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
                 target=np.zeros((1, 6, 3), np.uint8), layer=layer,
                 meta=np.array(json.dumps({"clip": "c", "t": 0, "cam": "a"})))
        (q,) = list(iter_pairs(f))
        assert q["loss_mask"].tolist() == [[0, 1, 1, 1, 1, 0]]
        assert tri_from_pair(q).tolist() == q["tri"].tolist()
    sp = synth_pair(1, 32, 32)
    from gvd.rv_diffuse.data import validate_pair
    v = validate_pair({**sp, "meta": json.dumps(sp["meta"])})
    assert v["loss_mask"].shape == (32, 32) and v["loss_mask"].min() == 1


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


TORCH_TESTS = [
    test_loss_decreases_20_steps_on_2_synthetic_pairs,
    test_only_adapters_train_and_defaults,
    test_checkpoint_safetensors_roundtrip_bit_exact,
    test_resume_continues_identically,
    test_holdout_read_raises_and_train_stream_is_train_only,
    test_stream_loads_one_shard_per_sample_not_the_split,
    test_loss_is_masked_to_valid_pixels,
    test_lowband_guard_survives_training,
    test_each_step_and_micro_batch_draws_new_crops,
    test_seed_determinism_and_accum_scaling,
]


def main() -> int:
    ran = skipped = 0
    for fn in TORCH_TESTS:
        if not HAVE_TORCH:
            skip_check(fn.__name__, "torch is not installed")
            skipped += 1
            continue
        fn()
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_lora] {ran} passed, {skipped} skipped, of {len(TORCH_TESTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
