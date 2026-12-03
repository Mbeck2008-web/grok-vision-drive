#!/usr/bin/env python3
"""Test-only: emulate Windows sharing violations on Linux.

While a path has an open handle in this process, ``os.replace`` onto it,
``os.remove`` / ``os.unlink`` of it, or ``shutil.rmtree`` of a tree that
contains it raises ``PermissionError`` — the same failure IQU45 hits as
WinError 5 (replace) and WinError 32 (unlink).

Not used in production. ``test_m6_retail.py`` installs it inside one
regression check so the flake is fail-first on Linux.
"""
from __future__ import annotations

import builtins
import io
import os
import shutil
import threading
from collections import Counter
from contextlib import contextmanager
from typing import Iterator

_lock = threading.Lock()
_open_counts: Counter[str] = Counter()


def _key(path: object) -> str:
    return os.path.abspath(os.fspath(path))


def _acquire(path: str) -> None:
    with _lock:
        _open_counts[path] += 1


def _release(path: str) -> None:
    with _lock:
        n = _open_counts[path] - 1
        if n <= 0:
            _open_counts.pop(path, None)
        else:
            _open_counts[path] = n


def _held(path: object) -> bool:
    with _lock:
        return _open_counts[_key(path)] > 0


class _Tracked:
    """File object wrapper that releases the path on close / GC."""

    def __init__(self, fh: object, path: str) -> None:
        object.__setattr__(self, "_fh", fh)
        object.__setattr__(self, "_path", path)
        object.__setattr__(self, "_closed", False)

    def close(self) -> None:
        if not object.__getattribute__(self, "_closed"):
            object.__setattr__(self, "_closed", True)
            _release(object.__getattribute__(self, "_path"))
        return object.__getattribute__(self, "_fh").close()

    def __enter__(self) -> "_Tracked":
        object.__getattribute__(self, "_fh").__enter__()
        return self

    def __exit__(self, *args: object) -> object | None:
        try:
            return object.__getattribute__(self, "_fh").__exit__(*args)
        finally:
            if not object.__getattribute__(self, "_closed"):
                object.__setattr__(self, "_closed", True)
                _release(object.__getattribute__(self, "_path"))

    def __del__(self) -> None:
        try:
            if not object.__getattribute__(self, "_closed"):
                self.close()
        except Exception:
            pass

    def __iter__(self):
        return iter(object.__getattribute__(self, "_fh"))

    def __getattr__(self, name: str) -> object:
        return getattr(object.__getattribute__(self, "_fh"), name)


def _wrap_open(orig):
    def opener(file, *args, **kwargs):
        if isinstance(file, int):
            return orig(file, *args, **kwargs)
        path = _key(file)
        fh = orig(file, *args, **kwargs)
        _acquire(path)
        return _Tracked(fh, path)

    return opener


def _wrap_replace(orig):
    def replace(src, dst, *args, **kwargs):
        for p in (src, dst):
            if _held(p):
                raise PermissionError(13, "Access is denied", _key(p))
        return orig(src, dst, *args, **kwargs)

    return replace


def _wrap_unlink(orig):
    def unlink(path, *args, **kwargs):
        if _held(path):
            raise PermissionError(
                13,
                "The process cannot access the file because it is being used by another process",
                _key(path),
            )
        return orig(path, *args, **kwargs)

    return unlink


def _wrap_rmtree(orig):
    def rmtree(path, *args, **kwargs):
        root = _key(path)
        with _lock:
            held = [p for p in _open_counts if p == root or p.startswith(root + os.sep)]
        if held:
            raise PermissionError(
                13,
                "The process cannot access the file because it is being used by another process",
                held[0],
            )
        return orig(path, *args, **kwargs)

    return rmtree


@contextmanager
def open_handle_guard() -> Iterator[None]:
    """Install the wrappers for the duration of the ``with`` block."""
    real_open = builtins.open
    real_replace = os.replace
    real_remove = os.remove
    real_unlink = os.unlink
    real_rmtree = shutil.rmtree
    wrapped_open = _wrap_open(real_open)
    builtins.open = wrapped_open  # type: ignore[assignment]
    io.open = wrapped_open  # type: ignore[assignment]
    os.replace = _wrap_replace(real_replace)  # type: ignore[assignment]
    os.remove = _wrap_unlink(real_remove)  # type: ignore[assignment]
    os.unlink = _wrap_unlink(real_unlink)  # type: ignore[assignment]
    shutil.rmtree = _wrap_rmtree(real_rmtree)  # type: ignore[assignment]
    try:
        yield
    finally:
        builtins.open = real_open  # type: ignore[assignment]
        io.open = real_open  # type: ignore[assignment]
        os.replace = real_replace  # type: ignore[assignment]
        os.remove = real_remove  # type: ignore[assignment]
        os.unlink = real_unlink  # type: ignore[assignment]
        shutil.rmtree = real_rmtree  # type: ignore[assignment]
        with _lock:
            _open_counts.clear()
