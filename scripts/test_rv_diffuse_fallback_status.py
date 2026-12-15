#!/usr/bin/env python3
"""Offline CPU checks: a caller can tell a smooth() fallback from a real result (Skeptic N1, hook d2c5883).

smooth() keeps returning a plain ndarray by default. Opt-in return_status=True returns (out, status), where
status = {"applied": bool, "fallback": bool, "reason": None | "exception" | "timeout" | "rss", "error": str | None}.
The smoother also keeps last_smooth_status and smooth_stats (per-object counters). Triggers injected as in
test_rv_diffuse_fallback.py. Tiny random-weight backbone only.
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse.data import synth_pair  # noqa: E402
from test_rv_diffuse_fallback import _raises, _tiny  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None


def _check_status(st, applied: bool, reason):
    assert isinstance(st, dict), type(st)
    assert st["applied"] is applied and st["fallback"] is (not applied), st
    assert st["reason"] == reason, st
    if reason is None:
        assert st["error"] is None, st
    else:
        assert isinstance(st["error"], str) and st["error"], st


def test_default_return_is_ndarray_and_applied_status() -> None:
    m, p = _tiny(), synth_pair(7, 48, 64)
    out = m.smooth(p["rv"], p["valid"], steps=1)
    assert isinstance(out, np.ndarray), type(out)                    # existing callers unchanged
    res = m.smooth(p["rv"], p["valid"], steps=1, return_status=True)
    assert isinstance(res, tuple) and len(res) == 2
    out, st = res
    assert isinstance(out, np.ndarray) and out.shape == p["rv"].shape
    _check_status(st, True, None)
    assert (out[p["valid"] == 0] != p["rv"][p["valid"] == 0]).any()  # model really ran
    assert m.last_smooth_status == st


def test_caller_detects_exception_fallback() -> None:
    m, p = _tiny(), synth_pair(8, 48, 64)

    def boom(*a, **k):
        raise RuntimeError("injected model failure")
    m.generate = boom
    out, st = m.smooth(p["rv"], p["valid"], steps=1, return_status=True)
    assert np.array_equal(out, p["rv"])
    _check_status(st, False, "exception")
    assert "injected model failure" in st["error"] and "RuntimeError" in st["error"], st
    assert m.last_smooth_status["reason"] == "exception"


def test_caller_detects_timeout_fallback() -> None:
    m, p = _tiny(), synth_pair(9, 48, 64)
    real = m.generate

    def slow(*a, **k):
        time.sleep(0.4)
        return real(*a, **k)
    m.generate = slow
    out, st = m.smooth(p["rv"], p["valid"], steps=1, timeout_s=0.1, return_status=True)
    assert np.array_equal(out, p["rv"])
    _check_status(st, False, "timeout")
    assert m.last_smooth_status["reason"] == "timeout"


def test_caller_detects_rss_fallback() -> None:
    m, p = _tiny(), synth_pair(10, 48, 64)
    out, st = m.smooth(p["rv"], p["valid"], steps=1, rss_limit_mb=1.0, return_status=True)
    assert np.array_equal(out, p["rv"])
    _check_status(st, False, "rss")
    assert m.last_smooth_status["reason"] == "rss"


def test_per_object_counter_and_plain_call_updates_last_status() -> None:
    m, p = _tiny(), synth_pair(11, 48, 64)
    real = m.generate
    m.smooth(p["rv"], p["valid"], steps=1)
    before = dict(m.smooth_stats)

    def boom(*a, **k):
        raise ValueError("boom2")
    m.generate = boom
    out = m.smooth(p["rv"], p["valid"], steps=1)                     # plain call (no return_status) still an ndarray
    assert isinstance(out, np.ndarray) and np.array_equal(out, p["rv"])
    assert m.last_smooth_status["fallback"] and m.last_smooth_status["reason"] == "exception"
    m.generate = real
    m.smooth(p["rv"], p["valid"], steps=1)
    assert not m.last_smooth_status["fallback"] and m.last_smooth_status["applied"]
    s = m.smooth_stats
    assert s["exception"] == before["exception"] + 1 and s["applied"] == before["applied"] + 1, (before, s)   # one applied call after before
    assert s["fallbacks"] == s["exception"] + s["timeout"] + s["rss"]
    other = _tiny()                                                  # counters are per smoother object
    assert other.smooth_stats["calls"] == 0


def test_caller_errors_still_raise_with_return_status() -> None:
    m, p = _tiny(), synth_pair(12, 48, 64)
    _raises(ValueError, m.smooth, p["rv"], p["valid"], 0, return_status=True)
    _raises(ValueError, m.smooth, p["rv"].astype(np.float32), p["valid"], 1, return_status=True)


TESTS = [test_default_return_is_ndarray_and_applied_status,
         test_caller_detects_exception_fallback,
         test_caller_detects_timeout_fallback,
         test_caller_detects_rss_fallback,
         test_per_object_counter_and_plain_call_updates_last_status,
         test_caller_errors_still_raise_with_return_status]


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
    print(f"[test_rv_diffuse_fallback_status] {ran} passed, {failed} failed, {skipped} skipped, of {len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
