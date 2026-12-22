#!/usr/bin/env python3
"""Offline-suite wrapper for tests/test_rl_safety_weighted_loss.py.

Runs the safety-weighted trajectory & DPO loss tests so
scripts/run_offline_suite.py covers them in CI.

* If pytest is importable, runs the file under pytest with warnings as errors.
* Otherwise (CI installs torch but not pytest) uses a tiny built-in runner that
  implements the pytest subset the test file uses: approx, raises, skip, and
  mark.parametrize.
"""
# gvd-ci: requires torch
from __future__ import annotations

import importlib.util
import itertools
import math
import sys
import traceback
import types
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "tests" / "test_rl_safety_weighted_loss.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _Approx:
    def __init__(self, expected, rel=None, abs=None):
        self.expected = expected
        self.rel = rel
        self.abs = abs

    def _close(self, actual) -> bool:
        exp = float(self.expected)
        act = float(actual)
        if math.isnan(exp) or math.isnan(act):
            return False
        if exp == act:
            return True
        rel = self.rel
        abst = self.abs
        if rel is None and abst is None:
            rel = 1e-6
        tol = 0.0
        if rel is not None:
            tol = max(tol, float(rel) * abs(exp))
        if abst is not None:
            tol = max(tol, float(abst))
        elif rel is not None:
            tol = max(tol, 1e-12)
        return abs(act - exp) <= tol

    def __eq__(self, actual) -> bool:
        return self._close(actual)

    def __ne__(self, actual) -> bool:
        return not self._close(actual)

    def __repr__(self) -> str:
        return f"approx({self.expected!r})"


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, etype, value, tb):
        if etype is None:
            raise AssertionError(f"DID NOT RAISE {self.exc!r}")
        return issubclass(etype, self.exc)


class _Skipped(Exception):
    pass


def _install_shim() -> None:
    shim = types.ModuleType("pytest")

    def skip(reason: str = ""):
        raise _Skipped(reason)

    def parametrize(argnames, argvalues):
        names = [n.strip() for n in argnames.split(",")] if isinstance(argnames, str) else list(argnames)

        def deco(fn):
            marks = list(getattr(fn, "_shim_params", []))
            marks.append((names, list(argvalues)))
            fn._shim_params = marks
            return fn

        return deco

    shim.approx = lambda expected, rel=None, abs=None: _Approx(expected, rel, abs)
    shim.raises = _Raises
    shim.skip = skip
    shim.mark = types.SimpleNamespace(parametrize=parametrize)
    sys.modules["pytest"] = shim


def _cases(fn):
    marks = list(getattr(fn, "_shim_params", []))
    if not marks:
        return [({}, "")]
    marks = marks[::-1]
    out = []
    for combo in itertools.product(*[vals for _, vals in marks]):
        kwargs = {}
        ids = []
        for (names, _), val in zip(marks, combo):
            if len(names) == 1:
                kwargs[names[0]] = val
            else:
                for n, v in zip(names, val):
                    kwargs[n] = v
            ids.append(repr(val))
        out.append((kwargs, "[" + "-".join(ids) + "]"))
    return out


def _run_shim() -> int:
    _install_shim()
    warnings.simplefilter("error")
    spec = importlib.util.spec_from_file_location("test_rl_safety_weighted_loss", TARGET)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    passed = failed = skipped = 0
    for name in sorted(n for n in dir(mod) if n.startswith("test_")):
        fn = getattr(mod, name)
        if not callable(fn):
            continue
        for kwargs, suffix in _cases(fn):
            try:
                fn(**kwargs)
            except _Skipped as exc:
                skipped += 1
                print(f"SKIP {name}{suffix}: {exc}")
            except Exception:
                failed += 1
                print(f"FAIL {name}{suffix}")
                traceback.print_exc()
            else:
                passed += 1
    print(f"{passed} passed, {failed} failed, {skipped} skipped (built-in runner, pytest not installed)")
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
        print("test_rl_safety_weighted_loss: OK")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
