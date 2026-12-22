"""Optional Trackio mirror of ``metrics.jsonl``. Off by default; training never depends on it.

On with ``train_scene --trackio`` or ``GVD_TRACKIO=1``, and only with a project name
(``--trackio-project`` or ``GVD_TRACKIO_PROJECT``); no default name is invented. ``trackio`` is
imported only when on. If the import fails, ``init`` raises, or any ``log`` raises (network down),
the hook prints one line and turns itself off; no exception reaches the training loop.
``metrics.jsonl`` stays the source of truth and is written either way.
"""
from __future__ import annotations

import math
import os
from typing import Any, Mapping

ENV_ON = "GVD_TRACKIO"
ENV_PROJECT = "GVD_TRACKIO_PROJECT"
_SKIP = frozenset({"kind", "t", "step"})


def wanted(flag: bool) -> bool:
    """True when ``--trackio`` was passed or ``GVD_TRACKIO=1``."""
    return bool(flag) or os.environ.get(ENV_ON, "").strip() == "1"


def _flatten(prefix: str, value: Any, out: dict[str, float | int]) -> None:
    if isinstance(value, Mapping):
        for key, sub in value.items():
            _flatten(f"{prefix}/{key}" if prefix else str(key), sub, out)
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    if isinstance(value, float) and not math.isfinite(value):
        return
    out[prefix] = value


def payload(record: Mapping[str, Any]) -> dict[str, float | int]:
    """Finite numeric fields of a metrics record, nested dicts flattened with ``/``.

    Step rows log under their own names (``loss``, ``lr``, ``heads/lane_gt``); val rows under ``val/``.
    ``step`` is always present. NaN, inf, None, bools and strings are dropped.
    """
    prefix = "val" if record.get("kind") == "val" else ""
    out: dict[str, float | int] = {}
    for key, value in record.items():
        if key in _SKIP:
            continue
        _flatten(f"{prefix}/{key}" if prefix else str(key), value, out)
    out["step"] = int(record.get("step") or 0)
    return out


class TrackioLog:
    def __init__(self, module: Any = None):
        self._mod = module

    @property
    def active(self) -> bool:
        return self._mod is not None

    @classmethod
    def start(cls, on: bool, *, project: str | None, config: Mapping[str, Any] | None = None,
              name: str | None = None) -> "TrackioLog":
        if not on:
            return cls()
        project = (project or os.environ.get(ENV_PROJECT, "")).strip()
        if not project:
            print(f"[GVD] trackio: off (no project name; pass --trackio-project or set {ENV_PROJECT})", flush=True)
            return cls()
        try:
            import trackio  # noqa: PLC0415 - optional, dev-only

            trackio.init(project=project, name=name, config=dict(config or {}))
        except Exception as exc:  # noqa: BLE001 - any failure leaves training unchanged
            print(f"[GVD] trackio: off ({type(exc).__name__}: {exc})", flush=True)
            return cls()
        print(f"[GVD] trackio: on, project {project!r} (metrics.jsonl still written)", flush=True)
        return cls(trackio)

    def log(self, record: Mapping[str, Any]) -> None:
        if self._mod is None:
            return
        try:
            data = payload(record)
            self._mod.log(data, step=data["step"])
        except Exception as exc:  # noqa: BLE001
            print(f"[GVD] trackio: off after log failure ({type(exc).__name__}: {exc})", flush=True)
            self._mod = None

    def finish(self) -> None:
        mod, self._mod = self._mod, None
        if mod is None:
            return
        try:
            mod.finish()
        except Exception as exc:  # noqa: BLE001
            print(f"[GVD] trackio: finish failed ({type(exc).__name__}: {exc})", flush=True)
