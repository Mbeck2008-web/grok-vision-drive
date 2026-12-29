#!/usr/bin/env python3
"""Offline-suite wrapper for tests/test_rl_cf_ipo_gru.py.

Runs the Breakthrough P5 GVD-CF-IPO-GRU tests via pytest when installed,
or via a tiny built-in stdlib runner when pytest is unavailable.
"""
# gvd-ci: requires torch
from __future__ import annotations

import importlib.util
import math
import sys
import traceback
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tests" / "test_rl_cf_ipo_gru.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _Approx:
    def __init__(self, expected: float, rel: float | None = None, abs: float | None = None) -> None:
        self.expected = float(expected)
        self.rel = rel
        self.abs = abs

    def __eq__(self, actual: object) -> bool:
        act = float(actual)  # type: ignore[arg-type]
        if math.isnan(self.expected) or math.isnan(act):
            return False
        if self.expected == act:
            return True
        rel = 1e-6 if (self.rel is None and self.abs is None) else self.rel
        tol = 0.0
        if rel is not None:
            tol = max(tol, float(rel) * abs(self.expected), 1e-12)
        if self.abs is not None:
            tol = max(tol, float(self.abs))
        return abs(act - self.expected) <= tol


class _Raises:
    def __init__(self, exc: type[BaseException]) -> None:
        self.exc = exc

    def __enter__(self) -> "_Raises":
        return self

    def __exit__(self, etype: type[BaseException] | None, value: BaseException | None, tb: object) -> bool:
        if etype is None:
            raise AssertionError(f"DID NOT RAISE {self.exc!r}")
        return issubclass(etype, self.exc)


def _run_shim() -> int:
    shim = types.ModuleType("pytest")
    shim.approx = lambda expected, rel=None, abs=None: _Approx(expected, rel, abs)
    shim.raises = _Raises
    sys.modules["pytest"] = shim
    warnings.simplefilter("error")
    spec = importlib.util.spec_from_file_location("test_rl_cf_ipo_gru", TARGET)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    passed = failed = 0
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        fn = getattr(mod, name)
        if not callable(fn):
            continue
        try:
            fn()
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
        else:
            passed += 1
    print(f"{passed} passed, {failed} failed (built-in runner, pytest not installed)")
    return 1 if failed else 0


def main() -> int:
    try:
        import pytest  # noqa: F401
        have_pytest = True
    except ImportError:
        have_pytest = False
    if have_pytest:
        import pytest
        code = int(pytest.main(["-q", "-W", "error", "-p", "no:cacheprovider", str(TARGET)]))
    else:
        code = _run_shim()
    if code == 0:
        print("test_rl_cf_ipo_gru: OK")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
