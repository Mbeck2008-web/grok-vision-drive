"""Offline suite wrapper for tests/test_rl_curriculum_scheduler.py."""

from __future__ import annotations

import importlib.util
import inspect
import math
import re
import sys
import tempfile
import traceback
import types
import warnings
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


class _SkipTest(Exception):
    """Raised by the stdlib fallback shim when a test calls pytest.skip()."""


class _RaisesCtx:
    def __init__(self, expected: Any, match: str | None = None) -> None:
        self.expected = expected
        self.match = match
        self.value: BaseException | None = None

    def __enter__(self) -> _RaisesCtx:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is None:
            raise AssertionError(f"DID NOT RAISE {self.expected!r}")
        if not issubclass(exc_type, self.expected):
            return False
        if self.match is not None and re.search(self.match, str(exc_val)) is None:
            raise AssertionError(f"Regex {self.match!r} did not match {str(exc_val)!r}")
        self.value = exc_val
        return True


class _Approx:
    def __init__(self, expected: float, rel: float | None = 1e-6, abs: float | None = 1e-12) -> None:
        self.expected = float(expected)
        self.rel = 1e-6 if rel is None else float(rel)
        self.abs = 1e-12 if abs is None else float(abs)

    def __eq__(self, other: object) -> bool:
        try:
            val = float(other)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False
        if not (math.isfinite(val) and math.isfinite(self.expected)):
            return False
        tol = max(self.rel * abs(self.expected), self.abs)
        return abs(val - self.expected) <= tol

    def __repr__(self) -> str:
        return f"approx({self.expected!r}, rel={self.rel!r}, abs={self.abs!r})"


class _MiniMonkeyPatch:
    def __init__(self) -> None:
        self._undo: list[tuple[Any, str, Any]] = []

    def setattr(self, target: Any, name: str, value: Any) -> None:
        self._undo.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self) -> None:
        for target, name, old in reversed(self._undo):
            setattr(target, name, old)
        self._undo.clear()


class _MiniMark:
    @staticmethod
    def parametrize(argnames: str | list[str] | tuple[str, ...], argvalues: Any) -> Any:
        if isinstance(argnames, str):
            names = [n.strip() for n in argnames.split(",") if n.strip()]
        else:
            names = [str(n) for n in argnames]
        cases = list(argvalues)

        def _decorator(fn: Any) -> Any:
            fn._mini_parametrize = (names, cases)
            return fn

        return _decorator


def _install_pytest_shim() -> None:
    shim = types.ModuleType("pytest")
    shim.raises = _RaisesCtx  # type: ignore[attr-defined]
    shim.approx = _Approx  # type: ignore[attr-defined]
    shim.mark = _MiniMark()  # type: ignore[attr-defined]
    shim.MonkeyPatch = _MiniMonkeyPatch  # type: ignore[attr-defined]

    def _skip(reason: str = "") -> None:
        raise _SkipTest(reason)

    shim.skip = _skip  # type: ignore[attr-defined]
    sys.modules["pytest"] = shim


def _run_without_pytest(test_file: Path) -> int:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    _install_pytest_shim()
    warnings.simplefilter("error")

    spec = importlib.util.spec_from_file_location(test_file.stem, str(test_file))
    if spec is None or spec.loader is None:
        print(f"ERROR: could not load {test_file}")
        return 1
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    test_fns = [v for k, v in vars(mod).items() if k.startswith("test_") and callable(v)]
    passed = 0
    skipped = 0
    failed = 0

    for fn in test_fns:
        param_meta = getattr(fn, "_mini_parametrize", None)
        if param_meta is not None:
            names, raw_cases = param_meta
            case_dicts: list[dict[str, Any]] = []
            for raw in raw_cases:
                if len(names) == 1 and not isinstance(raw, tuple):
                    case_dicts.append({names[0]: raw})
                else:
                    case_dicts.append(dict(zip(names, raw)))
        else:
            case_dicts = [{}]

        sig_params = inspect.signature(fn).parameters
        for idx, base_kwargs in enumerate(case_dicts):
            label = fn.__name__ if len(case_dicts) == 1 else f"{fn.__name__}[{idx}]"
            mp: _MiniMonkeyPatch | None = None
            tmp_ctx: tempfile.TemporaryDirectory[str] | None = None
            kwargs = dict(base_kwargs)
            try:
                if "tmp_path" in sig_params and "tmp_path" not in kwargs:
                    tmp_ctx = tempfile.TemporaryDirectory(prefix="gvd_rl_test_")
                    kwargs["tmp_path"] = Path(tmp_ctx.name)
                if "monkeypatch" in sig_params and "monkeypatch" not in kwargs:
                    mp = _MiniMonkeyPatch()
                    kwargs["monkeypatch"] = mp
                fn(**kwargs)
                passed += 1
            except _SkipTest:
                skipped += 1
            except Exception as exc:
                failed += 1
                print(f"FAIL {label}: {exc}")
                traceback.print_exc()
            finally:
                if mp is not None:
                    mp.undo()
                if tmp_ctx is not None:
                    tmp_ctx.cleanup()

    print(f"{test_file.name}: {passed} passed, {skipped} skipped, {failed} failed")
    return 0 if (failed == 0 and passed > 0) else 1


def main() -> int:
    test_file = ROOT / "tests" / "test_rl_curriculum_scheduler.py"
    try:
        import pytest
    except ModuleNotFoundError:
        return _run_without_pytest(test_file)
    return int(pytest.main(["-q", "-W", "error", str(test_file)]))


if __name__ == "__main__":
    raise SystemExit(main())
