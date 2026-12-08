"""Pause file for a scene-training run.

The file sits next to the strip folder, not inside it. A wipe of training
strips deletes JPEGs, ``state.jsonl``, and ``meta.json`` in that folder only.
It does not delete this checkpoint.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PAUSE_SUFFIX = ".gvd-pause.npz"


def checkpoint_path(strip_root: Path | str, pause_dir: Path | str | None = None) -> Path:
    """Sibling of the strip folder: ``<parent>/<name>.gvd-pause.npz``.

    With ``pause_dir`` the same file name lives in that folder instead.
    """
    root = Path(strip_root)
    base = root.parent if pause_dir is None else Path(pause_dir)
    name = root.name
    if name in ("", ".", ".."):
        return base / f"gvd-train{PAUSE_SUFFIX}"
    return base / f"{name}{PAUSE_SUFFIX}"


class PauseDirRefused(ValueError):
    """``--pause-dir`` points somewhere a run must not write its pause file."""


def check_pause_dir(
    strip_root: Path | str, pause_dir: Path | str, *, no_resume: bool
) -> Path:
    """Return the pause file a ``--pause-dir`` run will use, or refuse.

    Refuses a folder that is the strips parent, under it, or one of its
    ancestors (the data root holding the dataset). With ``no_resume`` also
    refuses when the pause file already exists, so a fresh run cannot
    replace another run's pause.
    """
    data = Path(strip_root).resolve().parent
    target = Path(pause_dir).resolve()
    if target == data or data in target.parents:
        raise PauseDirRefused(f"{target} is under the data root {data}")
    if target in data.parents:
        raise PauseDirRefused(f"{target} contains the data root {data}")
    path = checkpoint_path(strip_root, target)
    if no_resume and path.exists():
        raise PauseDirRefused(f"{path} already exists and --no-resume is set")
    return path


def _outside_strip_folder(strip_root: Path, path: Path) -> None:
    root = Path(strip_root)
    try:
        root_resolved = root.resolve()
        path_resolved = path.resolve()
    except OSError:
        return
    try:
        path_resolved.relative_to(root_resolved)
    except ValueError:
        return
    raise ValueError("pause checkpoint must stay outside the strip folder")


def _pack(value: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = np.array(value, copy=True)
        return {"$array": key}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _pack(item, arrays) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_pack(item, arrays) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise TypeError(f"cannot store {type(value).__name__} in a pause checkpoint")


def _unpack(value: Any, arrays: Mapping[str, np.ndarray]) -> Any:
    if isinstance(value, dict) and set(value.keys()) == {"$array"}:
        key = str(value["$array"])
        if key not in arrays:
            raise ValueError(f"pause checkpoint is missing array {key}")
        return np.array(arrays[key], copy=True)
    if isinstance(value, dict):
        return {str(key): _unpack(item, arrays) for key, item in value.items()}
    if isinstance(value, list):
        return [_unpack(item, arrays) for item in value]
    return value


def _as_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        item = value.item()
        if isinstance(item, bytes):
            return item.decode("utf-8")
        return str(item)
    return str(value)


def save_checkpoint(
    strip_root: Path | str,
    payload: Mapping[str, Any],
    *,
    pause_dir: Path | str | None = None,
) -> Path:
    """Write optimizer, step, epoch, and weights next to ``strip_root``.

    Does not create, rewrite, or delete files inside the strip folder.
    Refuses a payload with no weights, so a pause cannot drop the model.
    """
    weights = payload.get("weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("pause needs model weights")
    path = checkpoint_path(strip_root, pause_dir)
    _outside_strip_folder(Path(strip_root), path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta = _pack(dict(payload), arrays)
    partial = path.with_name(path.name + ".partial.npz")
    np.savez(partial, meta=np.array(json.dumps(meta)), **arrays)
    os.replace(partial, path)
    return path


def load_checkpoint(
    strip_root: Path | str, *, pause_dir: Path | str | None = None
) -> dict[str, Any] | None:
    """Read a pause file. ``None`` when this run has not been paused."""
    path = checkpoint_path(strip_root, pause_dir)
    if not path.is_file():
        return None
    with np.load(path) as blob:
        meta = json.loads(_as_text(blob["meta"]))
        arrays = {key: np.array(blob[key], copy=True) for key in blob.files if key != "meta"}
    loaded = _unpack(meta, arrays)
    if not isinstance(loaded, dict):
        raise ValueError("pause checkpoint is not an object")
    return loaded


def clear_checkpoint(strip_root: Path | str, *, pause_dir: Path | str | None = None) -> None:
    """Remove the pause file after a finished run. Strip files stay."""
    path = checkpoint_path(strip_root, pause_dir)
    _outside_strip_folder(Path(strip_root), path)
    try:
        if path.is_file() and not path.is_symlink():
            path.unlink()
    except OSError:
        return


class ExactEpochsMismatch(ValueError):
    """A resume whose ``--exact-epochs`` does not match the pause file."""


def exact_epochs_resume_refusal(saved: Mapping[str, Any] | None, exact_epochs: int | None) -> str | None:
    """Why a resume with ``--exact-epochs`` (or without it) cannot continue this pause file, or None.

    With the flag the pause file must hold the same N. Without it a numeric
    ``exact_epochs`` is refused; a missing key or null resumes as before.
    """
    if saved is None:
        return None
    value = saved.get("exact_epochs")
    if value is not None:
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = str(value)
    if exact_epochs is None:
        if value is None:
            return None
        return f"no --exact-epochs does not match the paused run (saved: exact_epochs={value})"
    if "exact_epochs" in saved and value == int(exact_epochs):
        return None
    shown = "no exact_epochs key" if "exact_epochs" not in saved else f"exact_epochs={value}"
    return f"--exact-epochs {int(exact_epochs)} does not match the paused run (saved: {shown})"


def _clip_list(text: Any) -> tuple[str, ...]:
    return tuple(sorted(c.strip() for c in str(text or "").split(",") if c.strip()))


def holdout_split_resume_refusal(
    saved: Mapping[str, Any] | None, holdout_clips: Any, holdout_buffer_m: float = 10.0
) -> str | None:
    """Why a resume cannot continue this pause file because its holdout split differs, or None.

    A pause file without ``holdout_clips`` / ``holdout_buffer_m`` (written before these fields existed) is the
    flag-off split: ``""`` and 10.0. Clip order does not matter. The buffer is compared only when either side
    names holdout clips (it is not read by the old split). Same shape as ``exact_epochs_resume_refusal``.
    """
    if saved is None:
        return None
    saved_clips = _clip_list(saved.get("holdout_clips"))
    now_clips = _clip_list(holdout_clips)
    try:
        saved_buf = float(saved.get("holdout_buffer_m", 10.0))
    except (TypeError, ValueError):
        saved_buf = float("nan")
    now_buf = float(holdout_buffer_m)
    if saved_clips == now_clips and (not (saved_clips or now_clips) or saved_buf == now_buf):
        return None
    return (
        f"--holdout-clips {','.join(now_clips) or '(off)'} --holdout-buffer-m {now_buf:g} does not match the paused run "
        f"(saved: holdout_clips={','.join(saved_clips) or '(off)'}, holdout_buffer_m={saved_buf:g}); "
        "resuming would score weights trained under another holdout split. Start fresh (--no-resume) or use the saved flags"
    )


def holdout_split_fields(holdout_clips: Any, holdout_buffer_m: float) -> dict[str, Any]:
    """The split provenance a pause file / epoch checkpoint records."""
    return {
        "holdout_clips": ",".join(c.strip() for c in str(holdout_clips or "").split(",") if c.strip()),
        "holdout_buffer_m": float(holdout_buffer_m),
    }


def resume_fields(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Step, loss, and weights a Start continues from.

    Raises when the weights are missing so resume cannot invent a new model.
    """
    weights = payload.get("weights")
    if not isinstance(weights, dict) or not weights:
        raise ValueError("pause checkpoint has no weights")
    raw_loss = payload.get("loss")
    loss = None if raw_loss is None else float(raw_loss)
    losses: list[float] = []
    for item in payload.get("losses") or []:
        try:
            number = float(item)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number) and number >= 0:
            losses.append(number)
    optimizer = payload.get("optimizer")
    if not isinstance(optimizer, dict):
        optimizer = {}
    return {
        "step": int(payload.get("step") or 0),
        "epoch": int(payload.get("epoch") or 0),
        "cursor": int(payload.get("cursor") or 0),
        "loss": loss,
        "lr": float(payload.get("lr") or 0.0),
        "epochs": int(payload.get("epochs") or 1),
        "batch": int(payload.get("batch") or 1),
        "device": str(payload.get("device") or "cpu"),
        "recommended": bool(payload.get("recommended", True)),
        "losses": losses,
        "weights": weights,
        "optimizer": optimizer,
        "scaler": payload.get("scaler"),
        "arch": None if payload.get("arch") is None else str(payload.get("arch")),
        "exact_epochs": None if payload.get("exact_epochs") is None else int(payload.get("exact_epochs")),
    }
