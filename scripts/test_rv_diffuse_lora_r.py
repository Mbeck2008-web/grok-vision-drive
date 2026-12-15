#!/usr/bin/env python3
"""Offline checks for Skeptic 3f972ba lora minors: geo input mismatch raises before the fallback; from_pretrained
geo= / backbone checks and checkpoint sidecar provenance (GEO_CONFIG + split sha). Tiny backbone; no weights."""
from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402
from gvd.rv_diffuse.data import synth_pair  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError as e:
        return str(e)
    raise AssertionError("did not raise ValueError")


def test_geo_shape_or_channel_mismatch_raises_before_fallback() -> None:
    from test_rv_diffuse_lora import _tiny_geo
    p = synth_pair(3, 40, 56)
    h, w = 40, 56
    depth = np.full((h, w), 10.0, np.float32)
    bev = np.zeros((h, w, 4), np.float32)
    m = _tiny_geo(3, geo=True)
    for kw in (dict(depth=depth[:-1]), dict(bev=bev[:, :, :3]), dict(depth=depth.astype(np.uint8)),
               dict(bev=np.zeros((h, w + 1, 4), np.float32))):
        before = dict(m.smooth_stats)
        _raises(m.smooth, p["rv"], p["valid"], 1, **kw)
        assert m.smooth_stats == before, "caller error must not be counted as a fallback"
    m0 = _tiny_geo(3, geo=False)                                   # model without 3D channels
    for kw in (dict(depth=depth), dict(bev=bev)):
        before = dict(m0.smooth_stats)
        msg = _raises(m0.smooth, p["rv"], p["valid"], 1, **kw)
        assert "3D" in msg, msg
        assert m0.smooth_stats == before
    out, st = m.smooth(p["rv"], p["valid"], 1, depth=depth, bev=bev, return_status=True)
    assert st["applied"]


def test_from_pretrained_geo_mismatch_and_backbone_check_signatures() -> None:
    from gvd.rv_diffuse.model import RVSmoother
    sig = inspect.signature(RVSmoother.from_pretrained).parameters
    assert "geo" in sig
    src = inspect.getsource(RVSmoother.from_pretrained)
    assert " geo = int(meta.get(" not in src and "ck_geo = int(meta.get(" in src and "but {Path(lora).name} was trained with geo=" in src, "from_pretrained must not silently override the caller geo="
    assert "backbone" in src and "meta.get(\"backbone\")" in src, "from_pretrained must compare meta backbone"


def test_checkpoint_sidecar_records_geo_config_and_split_sha() -> None:
    import json
    import tempfile
    import torch
    from gvd.rv_diffuse.geometry import GEO_CONFIG
    from gvd.rv_diffuse.train import DEFAULT_SPLIT_SHA, train
    with tempfile.TemporaryDirectory() as td:
        s = train(backbone="tiny", steps=2, batch=1, crop=64, out=td, log_every=0)
        ck = Path(s["ckpt"])
        side = [q for q in Path(td).iterdir() if q.name.endswith(".state.pt")]
        assert side, list(Path(td).iterdir())
        st = torch.load(side[0], map_location="cpu", weights_only=False)
        prov = st.get("provenance") or st["config"].get("provenance")
        assert prov is not None, sorted(st)
        assert prov["geo_config"] == dict(GEO_CONFIG), prov
        assert prov["split_sha"] == DEFAULT_SPLIT_SHA, prov
        from gvd.rv_diffuse.lora_io import load_lora_file
        _, meta = load_lora_file(ck)
        assert json.loads(meta["geo_config"]) == dict(GEO_CONFIG), meta
        assert meta["split_sha"] == DEFAULT_SPLIT_SHA, meta


def test_geo_constants_pinned() -> None:
    """3D AC item 5: depth 0.5-200 m planar z, BEV +-4 m, 0.2 m cell live in config."""
    from gvd.rv_diffuse import geometry as G
    assert G.GEO_CONFIG["depth_min_m"] == 0.5 and G.GEO_CONFIG["depth_max_m"] == 200.0
    assert G.GEO_CONFIG["bev_height_range_m"] == 4.0
    assert G.GEO_CONFIG.get("bev_cell_m") == 0.2, G.GEO_CONFIG


TESTS = [test_geo_shape_or_channel_mismatch_raises_before_fallback,
         test_from_pretrained_geo_mismatch_and_backbone_check_signatures,
         test_checkpoint_sidecar_records_geo_config_and_split_sha,
         test_geo_constants_pinned]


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
    print(f"[test_rv_diffuse_lora_r] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
