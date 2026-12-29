#!/usr/bin/env python3
"""Offline CPU checks for the RVSmoother runtime fallback (GVD ruling 9:24 AM CT).

RVSmoother.smooth returns rv unchanged (bit-exact) when the model path raises, runs past the timeout, or the process
RSS is over the cap; each fallback is logged and counted (gvd.rv_diffuse.fallback). Invalid inputs still raise.
Triggers are injected: generate() raising, a fake slow step (sleep), an RSS reader returning a value over a low cap.
Tiny random-weight backbone only: no weights, no downloads.
"""
from __future__ import annotations

import importlib.util
import logging
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse.data import synth_pair  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _tiny(seed: int = 5):
    import torch
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    m = RVSmoother(TinyBackbone(seed=seed), seed=seed)
    m.enable_condition()
    with torch.no_grad():
        w = m.backbone.unet["conv_in"].lora_cond.weight
        w.copy_(torch.randn(w.shape, generator=torch.Generator().manual_seed(seed)) * 0.05)
    return m


def _raises(exc, fn, *a, **k) -> None:
    try:
        fn(*a, **k)
    except exc:
        return
    raise AssertionError(f"did not raise {exc.__name__}")


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


def test_defaults_and_normal_path_counts_nothing() -> None:
    import inspect
    from gvd.rv_diffuse import fallback as FB
    from gvd.rv_diffuse.model import RVSmoother
    sig = inspect.signature(RVSmoother.smooth).parameters
    assert sig["timeout_s"].default == FB.DEFAULT_TIMEOUT_S == 2.0 * FB.P50_BUDGET_S
    assert sig["rss_limit_mb"].default == FB.DEFAULT_RSS_LIMIT_MB == 3072.0       # AC8 inference <= 3 GB
    assert sig["fallback"].default is True
    FB.reset_fallback_stats()
    m, p = _tiny(), synth_pair(3, 48, 64)
    out = m.smooth(p["rv"], p["valid"], steps=1)
    assert out.shape == p["rv"].shape and FB.fallback_stats()["total"] == 0
    assert (out[p["valid"] == 0] != p["rv"][p["valid"] == 0]).any()             # model ran (holes changed)


def test_fallback_on_exception_returns_rv_logs_and_counts() -> None:
    from gvd.rv_diffuse import fallback as FB
    FB.reset_fallback_stats()
    m, p = _tiny(), synth_pair(4, 48, 64)
    rv0 = p["rv"].copy()

    def boom(*a, **k):
        raise RuntimeError("injected model failure")
    m.generate = boom
    cap = _Capture()
    FB.logger.addHandler(cap)
    try:
        out = m.smooth(p["rv"], p["valid"], steps=1)
    finally:
        FB.logger.removeHandler(cap)
    assert out.dtype == np.uint8 and np.array_equal(out, rv0) and np.array_equal(p["rv"], rv0)
    assert out is not p["rv"]                                                    # a copy: caller cannot alias rv
    st = FB.fallback_stats()
    assert st["exception"] == 1 and st["total"] == 1 and st["timeout"] == 0 and st["rss"] == 0, st
    assert any("injected model failure" in r.getMessage() for r in cap.records), [r.getMessage() for r in cap.records]
    m.smooth(p["rv"], p["valid"], steps=1)
    assert FB.fallback_stats()["exception"] == 2
    _raises(RuntimeError, m.smooth, p["rv"], p["valid"], 1, fallback=False)     # opt-out re-raises
    _raises(ValueError, m.smooth, p["rv"].astype(np.float32), p["valid"])      # bad input is a caller error: raises


def test_fallback_on_timeout_via_fake_slow_step() -> None:
    from gvd.rv_diffuse import fallback as FB
    FB.reset_fallback_stats()
    import threading
    threads_before = threading.active_count()                                   # recorded BEFORE the calls
    m, p = _tiny(), synth_pair(5, 48, 64)
    real = m.generate

    def slow(*a, **k):
        time.sleep(0.4)                                                          # fake slow step
        return real(*a, **k)
    m.generate = slow
    out = m.smooth(p["rv"], p["valid"], steps=1, timeout_s=0.1)
    assert np.array_equal(out, p["rv"])                                          # late result discarded -> rv
    st = FB.fallback_stats()
    assert st["timeout"] == 1 and st["total"] == 1 and st["exception"] == 0, st
    out = m.smooth(p["rv"], p["valid"], steps=1, timeout_s=30.0)                # generous timeout: no fallback
    assert FB.fallback_stats()["timeout"] == 1 and not np.array_equal(out[p["valid"] == 0], p["rv"][p["valid"] == 0])
    out = m.smooth(p["rv"], p["valid"], steps=1, timeout_s=None)                # None disables the timeout
    assert FB.fallback_stats()["timeout"] == 1
    assert threading.active_count() == threads_before, (threading.active_count(), threads_before)  # no helper threads leaked


def test_fallback_on_rss_guard() -> None:
    from gvd.rv_diffuse import fallback as FB
    FB.reset_fallback_stats()
    m, p = _tiny(), synth_pair(6, 48, 64)
    calls = []
    real = m.generate
    m.generate = lambda *a, **k: (calls.append(1), real(*a, **k))[1]
    out = m.smooth(p["rv"], p["valid"], steps=1, rss_limit_mb=1.0)               # low cap: this process is far above 1 MB
    assert np.array_equal(out, p["rv"]) and not calls                            # refused before running the model
    st = FB.fallback_stats()
    assert st["rss"] == 1 and st["total"] == 1, st
    real_reader = FB.current_rss_mb
    try:
        FB.current_rss_mb = lambda: 5000.0                                       # monkeypatched RSS over the default cap
        out = m.smooth(p["rv"], p["valid"], steps=1)
        assert np.array_equal(out, p["rv"]) and FB.fallback_stats()["rss"] == 2
        FB.current_rss_mb = lambda: 100.0
        m.smooth(p["rv"], p["valid"], steps=1)
        assert FB.fallback_stats()["rss"] == 2
        seq = iter([100.0, 9000.0])                                              # grows past the cap DURING the call
        FB.current_rss_mb = lambda: next(seq, 9000.0)
        out = m.smooth(p["rv"], p["valid"], steps=1)
        assert np.array_equal(out, p["rv"]) and FB.fallback_stats()["rss"] == 3
    finally:
        FB.current_rss_mb = real_reader
    assert real_reader() is None or real_reader() > 0


TESTS = [test_defaults_and_normal_path_counts_nothing,
         test_fallback_on_exception_returns_rv_logs_and_counts,
         test_fallback_on_timeout_via_fake_slow_step,
         test_fallback_on_rss_guard]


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
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {str(e)[:160]}", flush=True)
            continue
        ran += 1
        print(f"PASS {fn.__name__}", flush=True)
    print(f"[test_rv_diffuse_fallback] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
