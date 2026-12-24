#!/usr/bin/env python3
"""Offline-suite runner for tests/test_perf_planning_runtime_debug.py (stdlib + numpy only).

run_offline_suite.py executes every scripts/test_*.py. This thin wrapper runs the
pytest-style tests in tests/test_perf_planning_runtime_debug.py: via pytest when it is
installed, otherwise via a tiny built-in runner that supports the pytest features the
test module uses (raises, approx, mark.parametrize, tmp_path, monkeypatch).
"""
from __future__ import annotations

import importlib
import inspect
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

TEST_FILE = _REPO_ROOT / "tests" / "test_perf_planning_runtime_debug.py"


def _run_with_pytest() -> int:
    import pytest

    return int(pytest.main(["-q", "-W", "error", "-p", "no:cacheprovider", str(TEST_FILE)]))


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is None:
            raise AssertionError("DID NOT RAISE " + repr(self.exc))
        return issubclass(et, self.exc)


class _Approx:
    def __init__(self, v, rel=1e-6, abs_=1e-12):
        self.v, self.rel, self.abs = v, rel, abs_

    def __eq__(self, other):
        return abs(other - self.v) <= max(self.rel * abs(self.v), self.abs)


class _MonkeyPatch:
    def __init__(self):
        self._undo = []

    def setattr(self, obj, name, value):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def undo(self):
        for obj, name, old in reversed(self._undo):
            setattr(obj, name, old)
        self._undo.clear()


def _install_pytest_shim() -> None:
    import types

    mod = types.ModuleType("pytest")
    mod.raises = lambda exc: _Raises(exc)
    mod.approx = lambda v, rel=1e-6, abs=1e-12: _Approx(v, rel, abs)

    class _Mark:
        @staticmethod
        def parametrize(argnames, argvalues, **_kw):
            names = [a.strip() for a in argnames.split(",")] if isinstance(argnames, str) else list(argnames)

            def deco(fn):
                cases = getattr(fn, "_shim_params", [])
                for vals in argvalues:
                    vals = tuple(vals) if len(names) > 1 else (vals,)
                    cases.append(dict(zip(names, vals)))
                fn._shim_params = cases
                return fn

            return deco

    mod.mark = _Mark()
    sys.modules["pytest"] = mod


def _run_builtin() -> int:
    _install_pytest_shim()
    tests = importlib.import_module("tests.test_perf_planning_runtime_debug")
    fns = [(n, f) for n, f in vars(tests).items() if n.startswith("test_") and inspect.isfunction(f)]
    fns.sort(key=lambda nf: nf[1].__code__.co_firstlineno)
    passed = failed = 0
    for name, fn in fns:
        cases = getattr(fn, "_shim_params", [{}])
        for i, case in enumerate(cases):
            tmp = Path(tempfile.mkdtemp(prefix="pprd_"))
            mp = _MonkeyPatch()
            kwargs = dict(case)
            params = inspect.signature(fn).parameters
            if "tmp_path" in params:
                kwargs["tmp_path"] = tmp
            if "monkeypatch" in params:
                kwargs["monkeypatch"] = mp
            label = name + (f"[{i}]" if len(cases) > 1 else "")
            try:
                fn(**kwargs)
                passed += 1
            except Exception:  # noqa: BLE001
                failed += 1
                print("FAILED " + label)
                traceback.print_exc()
            finally:
                mp.undo()
                shutil.rmtree(tmp, ignore_errors=True)
    print(f"test_perf_planning_runtime_debug: {passed}/{passed + failed} OK")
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
