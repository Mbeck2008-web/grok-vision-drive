#!/usr/bin/env python3
"""Offline-suite runner for tests/test_runtime_safety_fuzz.py.

run_offline_suite.py executes every scripts/test_*.py. Runs the pytest-style tests via
pytest when installed, else via a tiny built-in runner (stdlib only). Output is ASCII.
"""
from __future__ import annotations

import importlib
import inspect
import sys
import time
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TEST_FILE = _REPO_ROOT / "tests" / "test_runtime_safety_fuzz.py"


def _run_with_pytest() -> int:
    import pytest

    return int(pytest.main(["-q", "-W", "error", "-p", "no:cacheprovider", str(TEST_FILE)]))


def _run_builtin() -> int:
    tests = importlib.import_module("tests.test_runtime_safety_fuzz")
    fns = [(n, f) for n, f in vars(tests).items() if n.startswith("test_") and inspect.isfunction(f)]
    fns.sort(key=lambda nf: nf[1].__code__.co_firstlineno)
    passed = failed = 0
    t0 = time.perf_counter()
    for name, fn in fns:
        if inspect.signature(fn).parameters:
            failed += 1
            print("FAILED " + name + ": fixtures are not supported by the builtin runner")
            continue
        try:
            fn()
            passed += 1
        except Exception:  # noqa: BLE001
            failed += 1
            print("FAILED " + name)
            traceback.print_exc()
    print(f"test_runtime_safety_fuzz: {passed}/{passed + failed} OK ({time.perf_counter() - t0:.2f}s)")
    return 0 if failed == 0 else 1


def main() -> int:
    try:
        import pytest
    except ImportError:
        return _run_builtin()
    if pytest is None:  # sys.modules['pytest'] = None simulates "pytest absent"
        return _run_builtin()
    return _run_with_pytest()


if __name__ == "__main__":
    raise SystemExit(main())
