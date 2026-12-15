"""Runtime fallback for RVSmoother.smooth (GVD ruling 9:24 AM CT, Dec 15). numpy only, no new deps.

If the model path raises, runs past the timeout, or the process RSS is over the cap, smooth() returns rv unchanged
(bit-exact copy: the renderer's own classic fill), logs it (WARNING for the first fallback of each reason, INFO after)
and increments a counter. RV is review-only; nothing here touches the drive path.

Counters: fallback_stats() -> {"exception", "timeout", "rss", "total"}; reset_fallback_stats() zeroes them.

Status (Skeptic N1): a fallback returns rv, which a caller cannot tell apart from a real result by looking at the
output. smooth(..., return_status=True) returns (out, status) with status = make_status(reason, error):
{"applied": bool, "fallback": bool, "reason": None | "exception" | "timeout" | "rss", "error": str | None}.
The default call still returns a plain ndarray. Every RVSmoother also keeps last_smooth_status (the status of its last
smooth() call, plain or with return_status) and smooth_stats (per-object counts: applied, exception, timeout, rss,
fallbacks, calls). Counters are plain ints, fine for the single-threaded preview path.

Timeout (simple, CPU-safe): a wall-clock deadline checked cooperatively. It is checked before the model runs and after
it returns; a call that finishes late is discarded and rv is returned. It cannot interrupt a torch kernel mid-call, so
the worst-case latency of a hung call is the call itself; in exchange there are no threads, processes or signals, so
nothing can leak and it works on any thread and on Windows. Default timeout = 2 x P50_BUDGET_S (ruling: 2x the p50
budget); P50_BUDGET_S = 5 s is the AC7 / Historian C1 CPU target at 256 px (docs/rv_diffuse_ac.md), not a measurement.
timeout_s=None disables it.

RSS guard: current RSS from /proc/self/statm (Linux), else ru_maxrss peak (resource). Checked before the model runs
(then the model is skipped) and after it returns. Default cap 3072 MB = AC8 inference process <= 3 GB.
rss_limit_mb=None disables it.
"""
from __future__ import annotations

import logging
import os
import sys

import numpy as np

logger = logging.getLogger("gvd.rv_diffuse.fallback")

P50_BUDGET_S = 5.0            # AC7 / Historian C1 target: CPU latency <= 5 s per frame at 256 px
TIMEOUT_FACTOR = 2.0          # ruling: default timeout = 2x the p50 budget
DEFAULT_TIMEOUT_S = TIMEOUT_FACTOR * P50_BUDGET_S
DEFAULT_RSS_LIMIT_MB = 3072.0  # AC8: inference process <= 3 GB

REASONS = ("exception", "timeout", "rss", "invalid_output")
_COUNTS = {k: 0 for k in REASONS}
_LOGGED: set[str] = set()


def fallback_stats() -> dict[str, int]:
    return {**_COUNTS, "total": sum(_COUNTS.values())}


def reset_fallback_stats() -> None:
    for k in _COUNTS:
        _COUNTS[k] = 0
    _LOGGED.clear()


def current_rss_mb() -> float | None:
    """Current resident set in MB (Linux /proc/self/statm), else peak ru_maxrss, else None (guard skipped)."""
    try:
        with open("/proc/self/statm", "rb") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        import resource
    except ImportError:
        return None
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform != "darwin" else r / (1024.0 * 1024.0)


def rss_exceeded(limit_mb: float | None) -> bool:
    if limit_mb is None:
        return False
    rss = current_rss_mb()
    return rss is not None and rss > float(limit_mb)


def record(reason: str, detail: str) -> None:
    if reason not in _COUNTS:
        raise ValueError(f"unknown fallback reason {reason!r}")
    _COUNTS[reason] += 1
    level = logging.INFO if reason in _LOGGED else logging.WARNING
    _LOGGED.add(reason)
    logger.log(level, "rv_diffuse smooth fallback (%s): returning rv unchanged; count=%d; %s",
               reason, _COUNTS[reason], detail)


def unchanged(rv: np.ndarray) -> np.ndarray:
    return np.array(rv, dtype=np.uint8, copy=True)


def make_status(reason: str | None, error: str | None = None) -> dict:
    """Status of one smooth() call: reason None = the model result was applied."""
    if reason is not None and reason not in REASONS:
        raise ValueError(f"unknown fallback reason {reason!r}")
    return {"applied": reason is None, "fallback": reason is not None, "reason": reason, "error": error}


def new_object_stats() -> dict[str, int]:
    return {"applied": 0, **{k: 0 for k in REASONS}, "fallbacks": 0, "calls": 0}


class InvalidOutput(ValueError):
    """The model returned a non-finite value or a value outside [0, 255] (e.g. the fp16 all-black / NaN failure)."""


OUTPUT_LO, OUTPUT_HI, OUTPUT_TOL = 0.0, 255.0, 1e-3


def check_output(out) -> None:
    """Raise InvalidOutput if the raw model output is not finite or lies outside [0, 255] (small fp tolerance)."""
    a = np.asarray(out, dtype=np.float64)
    if not np.isfinite(a).all():
        raise InvalidOutput(f"model output has {int((~np.isfinite(a)).sum())} non-finite values")
    lo, hi = float(a.min()), float(a.max())
    if lo < OUTPUT_LO - OUTPUT_TOL or hi > OUTPUT_HI + OUTPUT_TOL:
        raise InvalidOutput(f"model output range [{lo:.3f}, {hi:.3f}] outside [0, 255]")
