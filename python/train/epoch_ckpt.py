"""Per-epoch checkpoints: the exact weights behind one holdout val row.

The trainer keeps only the best weights in memory (``best_blob``) and exports
them at the end. A run that is stopped early leaves nothing to score, and the
exported file cannot be tied to one val row. At each epoch's val the trainer
now writes the weights that produced that row, with the step and epoch in the
file name and inside the file:

    <dir>/<strips>.run<UTC start>.ckpt_ep{N}_step{S}.npz

The directory is ``--ckpt-dir`` or, by default, the folder that holds the
strip folder (beside the pause file, never inside the recording).

Writes are create-only: an existing file is never replaced. Before writing,
the file is serialised in memory and its size is checked against the free
space on the target volume; a write that would leave less than the floor
(``--ckpt-min-free-gb``, default 8) is refused. A refusal is logged and the
run keeps training.

``export_epoch_onnx`` builds the ONNX from one of these files, never from
``best_blob``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

from python.data.binary_io import link_or_copy_new

FORMAT = "gvd-epoch-ckpt-1"
DEFAULT_MIN_FREE_GB = 8.0
GB = 1_000_000_000
_NAME_RE = re.compile(r"^(?P<strips>.+)\.run(?P<run>\d{8}T\d{6}Z)\.ckpt_ep(?P<epoch>\d+)_step(?P<step>\d+)\.npz$")


class EpochCkptRefused(RuntimeError):
    """The checkpoint was not written (file exists, low space, or a write error)."""


def run_id(started: float | None = None) -> str:
    """UTC start time of the run, second resolution: ``20261021T040702Z``."""
    stamp = time.time() if started is None else float(started)
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(stamp))


def strips_name(strip_root: Path | str) -> str:
    name = Path(strip_root).name
    return name if name not in ("", ".", "..") else "gvd-train"


def default_ckpt_dir(strip_root: Path | str) -> Path:
    """The folder that holds the strip folder (where the pause file lives)."""
    return Path(strip_root).parent


def epoch_ckpt_path(ckpt_dir: Path | str, strip_root: Path | str, run: str, epoch: int, step: int) -> Path:
    return Path(ckpt_dir) / f"{strips_name(strip_root)}.run{run}.ckpt_ep{int(epoch)}_step{int(step)}.npz"


def parse_ckpt_name(path: Path | str) -> dict[str, Any] | None:
    """``{"strips", "run", "epoch", "step"}`` from a checkpoint file name, or None."""
    match = _NAME_RE.match(Path(path).name)
    if match is None:
        return None
    return {
        "strips": match.group("strips"),
        "run": match.group("run"),
        "epoch": int(match.group("epoch")),
        "step": int(match.group("step")),
    }


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except (OSError, ValueError):
        return False
    return True


def serialise(weights: Mapping[str, Any], meta: Mapping[str, Any]) -> bytes:
    """The exact bytes of the ``.npz``: ``meta`` (JSON) plus one array per weight."""
    arrays: dict[str, np.ndarray] = {}
    names: list[str] = []
    for index, (key, value) in enumerate(weights.items()):
        arrays[f"w{index}"] = np.array(value, copy=True)
        names.append(str(key))
    body = dict(meta)
    body["format"] = FORMAT
    body["weight_names"] = names
    buffer = io.BytesIO()
    np.savez(buffer, meta=np.array(json.dumps(body, sort_keys=True)), **arrays)
    return buffer.getvalue()


def ensure_free_space(
    parent: Path | str,
    size: int,
    min_free_bytes: int,
    disk_free: Callable[[Path], int] | None = None,
) -> int:
    """Create ``parent`` if needed; refuse when writing ``size`` bytes would leave less than the floor.

    Returns the free bytes before the write. Shared by every checkpoint writer.
    """
    parent = Path(parent)
    try:
        parent.mkdir(parents=True, exist_ok=True)
        probe = disk_free or (lambda p: int(shutil.disk_usage(p).free))
        free = int(probe(parent))
    except OSError as exc:
        raise EpochCkptRefused(f"cannot check free space at {parent}: {exc}") from exc
    if free - size < int(min_free_bytes):
        raise EpochCkptRefused(
            f"low space: {parent} has {free / GB:.2f} GB free; this {size / 1e6:.1f} MB checkpoint "
            f"would leave {(free - size) / GB:.2f} GB < floor {int(min_free_bytes) / GB:.2f} GB"
        )
    return free


def may_unlink_partial(path: Path | str, *, owned_partials: Iterable[Path | str]) -> bool:
    """True only for a ``.partial`` file this writer owns; an existing checkpoint is never unlinked."""
    p = Path(path)
    try:
        owned = {Path(x).resolve() for x in owned_partials}
        return ".partial" in p.name and p.resolve() in owned
    except OSError:
        return False


def unlink_own_partial(path: Path | str, *, owned_partials: Iterable[Path | str]) -> None:
    """Unlink ``path`` only if :func:`may_unlink_partial` allows it; refuses (``EpochCkptRefused``) otherwise."""
    p = Path(path)
    if not may_unlink_partial(p, owned_partials=owned_partials):
        raise EpochCkptRefused(f"refusing to unlink existing checkpoint {p}")
    if p.exists():
        p.unlink()


def write_epoch_ckpt(
    path: Path | str,
    weights: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    min_free_bytes: int = int(DEFAULT_MIN_FREE_GB * GB),
    strip_root: Path | str | None = None,
    disk_free: Callable[[Path], int] | None = None,
) -> dict[str, Any]:
    """Write one checkpoint create-only. Returns ``{"path", "sha256", "bytes", "free_after"}``.

    Raises ``EpochCkptRefused`` when the file exists, when the write would
    leave less than ``min_free_bytes`` free on the target volume, when the
    target is inside the strip folder, or on an OS error. Nothing is replaced.
    """
    path = Path(path)
    if not weights:
        raise EpochCkptRefused("no weights")
    if strip_root is not None and _inside(path, Path(strip_root)):
        raise EpochCkptRefused(f"{path} is inside the strip folder")
    if path.exists():
        raise EpochCkptRefused(f"{path} already exists (create-only)")
    blob = serialise(weights, meta)
    size = len(blob)
    free = ensure_free_space(path.parent, size, min_free_bytes, disk_free)
    try:
        handle = open(path, "xb")
    except FileExistsError as exc:
        raise EpochCkptRefused(f"{path} already exists (create-only)") from exc
    except OSError as exc:
        raise EpochCkptRefused(f"cannot create {path}: {exc}") from exc
    try:
        with handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as exc:
        try:
            path.unlink()
        except OSError:
            pass
        raise EpochCkptRefused(f"write failed for {path}: {exc}") from exc
    return {
        "path": str(path),
        "sha256": hashlib.sha256(blob).hexdigest(),
        "bytes": size,
        "free_after": free - size,
    }


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_epoch_ckpt(path: Path | str, data: bytes | None = None) -> dict[str, Any]:
    """``{"meta": {...}, "weights": {name: ndarray}}``. Checks the embedded step/epoch against the name.

    ``data`` (optional) is the file's bytes already in memory: they are parsed instead of re-reading ``path``,
    which is then only used for the name check.
    """
    path = Path(path)
    with np.load(io.BytesIO(data) if data is not None else path, allow_pickle=False) as blob:
        meta = json.loads(str(blob["meta"].item() if blob["meta"].shape == () else blob["meta"]))
        if not isinstance(meta, dict):
            raise ValueError(f"{path.name}: meta must be a JSON object, not {type(meta).__name__}")
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path.name}: not a {FORMAT} file")
        meta.setdefault("exact_epochs", None)  # written by --exact-epochs runs; older files read as null
        raw_names = meta.get("weight_names")
        if raw_names is None:
            names = []
        elif not (isinstance(raw_names, list) and all(isinstance(name, str) for name in raw_names)):
            raise ValueError(f"{path.name}: weight_names must be a list of str")
        else:
            names = list(raw_names)
        weights = {name: np.array(blob[f"w{index}"], copy=True) for index, name in enumerate(names)}
    parsed = parse_ckpt_name(path)
    if parsed is not None and (parsed["epoch"] != int(meta.get("epoch", -1)) or parsed["step"] != int(meta.get("step", -1))):
        raise ValueError(
            f"{path.name}: name says epoch {parsed['epoch']} step {parsed['step']}, "
            f"file says epoch {meta.get('epoch')} step {meta.get('step')}"
        )
    return {"meta": meta, "weights": weights}


def find_epoch_ckpt(ckpt_dir: Path | str, epoch: int, run: str | None = None) -> Path:
    """The one checkpoint for ``epoch`` in ``ckpt_dir`` (optionally of one ``run``). Ambiguity raises."""
    hits = []
    for item in sorted(Path(ckpt_dir).glob("*.ckpt_ep*_step*.npz")):
        parsed = parse_ckpt_name(item)
        if parsed is None or parsed["epoch"] != int(epoch):
            continue
        if run is not None and parsed["run"] != run:
            continue
        hits.append(item)
    if not hits:
        raise FileNotFoundError(f"no epoch {int(epoch)} checkpoint in {ckpt_dir}" + (f" for run {run}" if run else ""))
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} epoch {int(epoch)} checkpoints in {ckpt_dir}; pass --run: " + ", ".join(h.name for h in hits))
    return hits[0]


_RESUME_NAME_RE = re.compile(r"(?:^|\.)ckpt_ep(?P<epoch>\d+)_step(?P<step>\d+)\.npz$")


def resume_candidates(ckpt_dir: Path | str) -> list[tuple[int, int, str, Path]]:
    """Every ``*ckpt_ep<N>_step<S>.npz`` in ``ckpt_dir``, newest first.

    Ordered by the numbers ``(epoch, step)`` (so ``ep10`` is above ``ep9``), then by the run stamp
    in the name, then by name, so the order is the same on every call. A missing folder is empty.
    """
    folder = Path(ckpt_dir)
    found: list[tuple[int, int, str, Path]] = []
    try:
        items = list(folder.iterdir())
    except OSError:
        return []
    for item in items:
        match = _RESUME_NAME_RE.search(item.name)
        if match is None or not item.is_file():
            continue
        parsed = parse_ckpt_name(item)
        found.append((int(match.group("epoch")), int(match.group("step")), parsed["run"] if parsed else "", item))
    found.sort(key=lambda row: (row[0], row[1], row[2], row[3].name), reverse=True)
    return found


def select_resume_ckpt(
    ckpt_dir: Path | str,
    *,
    arch: str,
    strips: str | None = None,
    accept: Callable[[Mapping[str, Any]], str | None] | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Any] | None:
    """The newest epoch checkpoint this run can continue from, or ``None``.

    Walks :func:`resume_candidates` from the newest. A file is skipped (with a log line saying why)
    when it does not load, when its name disagrees with its content, when it was written for another
    strip folder name, when its ``arch`` is not ``arch``, or when ``accept(weights)`` returns a reason.
    Returns ``{"path", "meta", "weights", "epoch", "step"}`` for the first file that passes. Reads only.
    """
    for epoch, step, _run, path in resume_candidates(ckpt_dir):
        try:
            loaded = load_epoch_ckpt(path)
            meta = loaded["meta"]
            if int(meta.get("epoch", -1)) != epoch or int(meta.get("step", -1)) != step:
                raise ValueError(f"name says epoch {epoch} step {step}, file says epoch {meta.get('epoch')} step {meta.get('step')}")
        except Exception as exc:  # truncated by a power cut, not an npz, wrong format, ...
            log(f"[GVD] resume: skip {path.name}: does not load ({type(exc).__name__}: {str(exc)[:120]})")
            continue
        parsed = parse_ckpt_name(path)
        if strips is not None and parsed is not None and parsed["strips"] != strips:
            log(f"[GVD] resume: skip {path.name}: written for strips {parsed['strips']!r}, not {strips!r}")
            continue
        if meta.get("arch") != arch:
            log(f"[GVD] resume: skip {path.name}: arch {meta.get('arch')!r} != {arch!r}")
            continue
        if accept is not None:
            reason = accept(loaded["weights"])
            if reason:
                log(f"[GVD] resume: skip {path.name}: {reason}")
                continue
        return {"path": path, "meta": meta, "weights": loaded["weights"], "epoch": epoch, "step": step}
    return None


def resume_payload(picked: Mapping[str, Any]) -> dict[str, Any]:
    """A pause-file-shaped payload from a :func:`select_resume_ckpt` result.

    The checkpoint is written after epoch ``E``'s holdout val, so the run continues at epoch ``E + 1``
    with the saved step. The file holds weights only: the optimizer, GRU carry, loss curve and
    window cursor are not stored, so they start fresh (``resume_fields`` reads the empty values).
    """
    meta = picked["meta"]
    return {
        "step": int(picked["step"]),
        "epoch": int(picked["epoch"]) + 1,
        "cursor": 0,
        "loss": None,
        "lr": float(meta.get("lr") or 0.0),
        "epochs": int(meta.get("epochs") or 1),
        "batch": int(meta.get("batch") or 1),
        "device": "cpu",
        "recommended": True,
        "losses": [],
        "weights": picked["weights"],
        "optimizer": {},
        "scaler": None,
        "arch": meta.get("arch"),
        "exact_epochs": meta.get("exact_epochs"),
    }


def _arch_flag(meta: Mapping[str, Any], weights: Mapping[str, Any] | None, key: str, prefixes: tuple[str, ...], token: str) -> bool:
    """True when meta says so, or (for older files) the weights / arch string carry the head."""
    if meta.get(key) is True:
        return True
    if weights:
        for name in weights:
            text = str(name)
            if any(text.startswith(prefix) for prefix in prefixes):
                return True
    arch = str(meta.get("arch") or "")
    return bool(token) and token in arch


def _plan_steps(meta: Mapping[str, Any], weights: Mapping[str, Any] | None) -> int | None:
    """plan_steps of an opt-in plan-head checkpoint: meta, else the ``:plan=<steps>x<feat>`` arch token, else the traj head shape."""
    from python.train.plan_labels import PLAN_FEAT

    raw = meta.get("plan_steps")
    if raw is not None:
        try:
            steps = int(raw)
        except (TypeError, ValueError):
            steps = 0
        if steps >= 1:
            return steps
    match = re.search(r":plan=(\d+)x(\d+)", str(meta.get("arch") or ""))
    if match and int(match.group(1)) >= 1:
        return int(match.group(1))
    if weights:
        # The last Linear of plan_traj_head emits plan_steps * PLAN_FEAT values.
        last = sorted(
            str(name) for name in weights if str(name).startswith("plan_traj_head.") and str(name).endswith(".weight")
        )
        if last:
            shape = getattr(weights[last[-1]], "shape", None)
            if shape is not None and len(shape) >= 1 and int(shape[0]) % int(PLAN_FEAT) == 0 and int(shape[0]) >= PLAN_FEAT:
                return int(shape[0]) // int(PLAN_FEAT)
    return None


def build_net(meta: Mapping[str, Any], weights: Mapping[str, Any] | None = None) -> Any:
    """A CPU net of the checkpoint's architecture (cams, scale, backbone, cam_age).

    A checkpoint written before ``cam_age`` existed has no key: no ages.
    The same holds for ``ctl``: no key, no ctl head; and ``ctl_cond_dim``: no key, no cond input.
    Aux depth/sem (``aux_sensors``) and ``road_edge`` were added the same way:
    older files may omit the meta key but still store the heads in ``weights`` or
    ``arch`` (``:aux=`` / ``:road_edge=``). Pass ``weights`` so those files load.
    """
    cams = tuple(meta.get("cams") or ()) or None
    scale = float(meta.get("scale") or 1.0)
    backbone = str(meta.get("backbone") or "scratch")
    aux = _arch_flag(meta, weights, "aux_sensors", ("aux_depth_head.", "aux_sem_head."), ":aux=")
    road = _arch_flag(meta, weights, "road_edge", ("road_edge_head.",), ":road_edge=")
    stop_line_on = _arch_flag(meta, weights, "stop_line", ("stop_line_head.",), ":stop_line=")
    route = _arch_flag(meta, weights, "route_cond", ("route_proj.",), ":route_cond=")
    depth_hi = _arch_flag(meta, weights, "depth_hires", ("depth_hires_head.",), ":depth_hi=")
    from python.train.sector_tokens import parse_arch_token

    sector_tok = meta.get("sector_tokens")
    if not sector_tok:
        sector_tok = parse_arch_token(meta.get("arch"), cams)
    laplace = _arch_flag(
        meta,
        weights,
        "laplace_uncert",
        ("lane_scale_head.", "lane_gt_scale_head.", "object_scale_head."),
        ":laplace_uncert=",
    )
    lead = _arch_flag(meta, weights, "lead_forecast", ("lead_forecast_head.",), ":lead_forecast=")
    plan = _arch_flag(meta, weights, "plan_head", ("plan_traj_head.", "plan_action_head."), ":plan=")
    plan_steps = _plan_steps(meta, weights) if plan else None
    if backbone in ("", "scratch"):
        from python.train.model_size import checkpoint_preset, scene_net_kwargs
        from python.train.scene_net import SceneNet

        return SceneNet(
            cams=cams,
            scale=scale,
            cam_age=bool(meta.get("cam_age")),
            ctl=bool(meta.get("ctl")),
            cond_dim=int(meta.get("ctl_cond_dim") or 0),
            aux_sensors=aux,
            road_edge=road,
            stop_line=stop_line_on,
            route_cond=route,
            depth_hires=depth_hi,
            sector_tokens=sector_tok,
            laplace_uncert=laplace,
            lead_forecast=lead,
            plan_head=plan,
            **({"plan_steps": plan_steps} if plan_steps else {}),
            **scene_net_kwargs(checkpoint_preset(meta)),
        )
    if (meta.get("cam_age") or meta.get("ctl") or aux or road or route or stop_line_on or laplace or lead
            or sector_tok or plan):
        raise ValueError("a --cam-age, ctl, aux, road_edge, route_cond, laplace_uncert, lead_forecast, sector_tokens, or plan_head checkpoint is a scratch-net checkpoint; this one names a backbone")
    from python.train.pretrained_net import build_scene_net

    return build_scene_net(cams, scale, backbone, freeze=bool(meta.get("freeze_backbone")))


def load_into_net(net: Any, weights: Mapping[str, Any]) -> None:
    """Copy every weight; a missing or extra key raises (no silent partial load)."""
    import torch

    current = net.state_dict()
    extra = [key for key in weights if key not in current]
    missing = [key for key in current if key not in weights]
    if extra or missing:
        raise KeyError(f"checkpoint does not match the net: extra={extra[:3]} missing={missing[:3]}")
    from python.train.scene_net import check_object_class_head

    check_object_class_head(weights, "epoch checkpoint")
    mapped = {
        key: torch.tensor(np.array(value, copy=True), dtype=current[key].dtype, device=current[key].device)
        for key, value in weights.items()
    }
    net.load_state_dict(mapped)


def export_epoch_onnx(ckpt: Path | str, out: Path | str, *, trace: Any = None) -> dict[str, Any]:
    """Export the ONNX of one epoch checkpoint. ``out`` is create-only."""
    from python.train.cam_strip import stamp_onnx_metadata
    from python.train.scene_net import export_scene_onnx

    ckpt = Path(ckpt)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} already exists (create-only)")
    loaded = load_epoch_ckpt(ckpt)
    meta = loaded["meta"]
    net = build_net(meta, loaded["weights"])
    load_into_net(net, loaded["weights"])
    net = net.cpu().eval()
    heads = tuple(meta.get("heads") or ()) or None
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f"{out.name}.partial-{os.getpid()}.onnx")
    try:
        from python.train.cam_strip import GT_LABELER_META, GT_ORIGIN_META

        # E0: the checkpoint's label frame; a checkpoint written before E0 has none (unknown).
        gt_frame = {key: str(meta.get(key) or "unknown") for key in (GT_ORIGIN_META, GT_LABELER_META)}
        export_scene_onnx(partial, net, heads=heads, trace=trace, gt_frame=gt_frame)
        ckpt_sha = sha256_file(ckpt)
        stamp_onnx_metadata(
            str(partial),
            {
                "gvd_ckpt_file": ckpt.name,
                "gvd_ckpt_sha256": ckpt_sha,
                "gvd_ckpt_epoch": str(int(meta["epoch"])),
                "gvd_ckpt_step": str(int(meta["step"])),
                "gvd_ckpt_run": str(meta.get("run") or ""),
                "gvd_scale": str(float(meta.get("scale") or 1.0)),
                # B'2 (--ctl-loss l1); absent is the default huber.
                **({"gvd_ctl_loss": str(meta["ctl_loss"])} if meta.get("ctl_loss") else {}),
            },
        )
        link_or_copy_new(partial, out)
    finally:
        if partial.exists():
            # Only this call's own .partial file may be unlinked (Trainer 2.0 retention rule).
            unlink_own_partial(partial, owned_partials=(partial,))
    return {
        "onnx": str(out),
        "onnx_sha256": sha256_file(out),
        "ckpt": str(ckpt),
        "ckpt_sha256": ckpt_sha,
        "epoch": int(meta["epoch"]),
        "step": int(meta["step"]),
        "val": meta.get("val"),
    }
