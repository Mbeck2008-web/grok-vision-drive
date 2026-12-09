"""Trainer 2.0 curriculum runner (docs/specs/trainer_2.md, Appendix C PR 6).

``train_scene --recipe trainer2`` trains SceneNet through a fixed curriculum.
The recipe flag itself stays default off (**spec proposal**). Stages 0, 1, 2
and 2b run; stages 3-6 are skipped and logged until Reality View is built and
integrated (decided by Michael 2026-11-25). Stage 7 (joint) runs over the
heads that have already run, at peak LR x 0.1 (**spec proposal**).

This recipe is meant for a live export: ``--scale < 1`` and ``--augment`` are
refused. Those refusals were deferred from Historian PR 2b; this module does
not invent ``strip_to_nchw`` and does not import or edit ``scene_ckpt_runtime``.

Exit ("no gain > 1% over 3 evals, or a max epoch count"), the 5% non-regression
gate, joint-head 2% cap, and ``--accum`` limits are **spec proposals** and are
pinned in ``recipe_run_config`` / the run manifest. This PR does not decide them.

`--kd` is refused: teacher KD is Appendix C PR 8, not this PR.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

# --- proposal / decided constants (do not retune in this PR) -----------------

# Spec proposal: the recipe flag itself stays default off.
RECIPE_DEFAULT = ""
# Spec proposal: holdout primary metric has no gain > 1% over 3 evals (--eval-every).
EXIT_GAIN = 0.01
EXIT_PATIENCE_EVALS = 3
# Spec proposal: a max epoch count, pinned in the run manifest before training.
STAGE_MAX_EPOCHS = 20
# Spec proposal: a stage may not make any earlier-stage holdout metric > 5% (relative) worse.
NON_REGRESSION_FRAC = 0.05
# Spec proposal: joint "no head worse than its stage exit by > 2%".
JOINT_HEAD_REGRESSION_FRAC = 0.02
# Spec proposal: --accum used only if the auto-fit batch < 4 windows (floor 2, cap 8).
ACCUM_BATCH_LT = 4
ACCUM_FLOOR = 2
ACCUM_CAP = 8
# Decided by Michael 2026-11-25: live inference VRAM stays <= 4 GB.
LIVE_INFER_VRAM_GB = 4.0
# Decided by Michael 2026-11-25: stages 3-6 wait until Reality View is built and integrated.
REALITY_VIEW_BUILT_AND_INTEGRATED = False
# Deploy check: only these presets may ship as the live student.
DEPLOY_PRESETS = frozenset({"tiny", "small"})

PROPOSAL_FLAGS = {
    "RECIPE_DEFAULT_OFF": "the --recipe flag itself stays default off",
    "EXIT_GAIN": "no gain > 1% over 3 evals (EXIT_GAIN = 0.01)",
    "EXIT_PATIENCE_EVALS": "patience of 3 evals",
    "STAGE_MAX_EPOCHS": "max epoch count per stage (STAGE_MAX_EPOCHS = 20)",
    "NON_REGRESSION_FRAC": "earlier-stage metric may not get > 5% relative worse",
    "JOINT_HEAD_REGRESSION_FRAC": "joint: no head worse than its stage exit by > 2%",
    "ACCUM": "--accum only if auto-fit batch < 4 (floor 2, cap 8)",
    "WEIGHT_LR": "GradNorm WEIGHT_LR = 0.025 (owned by trainer2_balance, unchanged)",
    "JOINT_PEAK_MULT": "joint peak = 0.1 x CLI LR (owned by lr_schedule, unchanged)",
}

STAGE_ORDER = ("0", "1", "2", "2b", "3", "4", "5", "6", "7")

# Primary holdout metrics used for exit / non-regression. Direction: True = higher is better.
METRIC_HIGHER_IS_BETTER: dict[str, bool] = {
    "ssl_pretext": False,
    "depth_absrel": False,
    "sem_miou": True,
    "lane_r": True,
    "lane_rms": False,
    "missed_stop": False,
    "missed_light": False,
    "false_brake": False,
}

STAGE_PRIMARY_METRICS: dict[str, tuple[str, ...]] = {
    "0": ("ssl_pretext",),
    "1": ("depth_absrel", "sem_miou"),
    "2": ("lane_rms",),
    "2b": ("missed_stop", "missed_light", "false_brake"),
    "3": ("bev_iou",),
    "4": ("future_bev_iou",),
    "5": ("depth_absrel",),
    "6": ("refine",),
    "7": ("lane_rms",),
}


class RecipeRefused(ValueError):
    """Illegal --recipe trainer2 request (CLI, deploy check, or entry)."""


class CheckpointRejected(ValueError):
    """Non-regression (or joint-head) gate rejected this stage's checkpoint; the run stops."""


class MetricNotMeasured(RecipeRefused):
    """A stage's exit metric is not measured offline in PR 6; the runner does not claim exit or advance."""


@dataclass(frozen=True)
class StageSpec:
    id: str
    name: str
    requires_reality_view: bool
    entering_loss_terms: tuple[str, ...]
    entering_modules: tuple[str, ...]


# Loss-term names follow train_scene / scene_net.LOSS_TERMS plus aux / ctl extras.
# Module names are SceneNet children used by lr_schedule.scene_param_groups.
STAGES: dict[str, StageSpec] = {
    "0": StageSpec("0", "SSL", False, (), ()),
    "1": StageSpec("1", "depth/sem", False, ("aux_depth", "aux_sem"), ("aux_depth_head", "aux_sem_head")),
    "2": StageSpec(
        "2",
        "lanes",
        False,
        ("points", "valid", "lane_gt"),
        ("lane_head", "lane_valid_head", "lane_gt_head", "road_edge_head"),
    ),
    "2b": StageSpec(
        "2b",
        "stop",
        False,
        ("class", "lamps", "ctl", "stop_line"),
        ("sign_head", "sign_class_head", "sign_state_head", "ctl_head", "stop_line_head"),
    ),
    "3": StageSpec("3", "BEV", True, ("bev",), ("bev_head",)),
    "4": StageSpec("4", "temporal", True, ("future_bev",), ("future_bev_head",)),
    "5": StageSpec("5", "3DGS", True, ("gs",), ("gs_head",)),
    "6": StageSpec("6", "refine", True, (), ()),
    "7": StageSpec("7", "joint", False, (), ()),
}


@dataclass
class PlannedStage:
    id: str
    name: str
    action: str  # "run" or "skip"
    reason: str
    log_skip: bool = False
    requires_reality_view: bool = False


@dataclass
class StageResult:
    """One trained stage. ``metrics`` / ``evals`` must be real measurements (never placeholders)."""

    ckpt: str | None
    metrics: dict[str, float]
    evals: list[float]
    epochs: int
    # Every primary metric's per-eval series (stage 1 has two). Empty: ``evals`` stands for each primary metric.
    evals_by: dict[str, list[float]] = field(default_factory=dict)


@dataclass
class CurriculumResult:
    trained: list[str]
    skipped: list[str]
    metrics: dict[str, float]
    last_ckpt: str | None
    logs: list[str] = field(default_factory=list)
    deploy: dict[str, Any] | None = None  # filled by the CLI runner after the camera-only export


def validate_live_export_recipe(
    *,
    recipe: str | None,
    scale: float,
    augment: bool,
    kd: bool = False,
) -> None:
    """Refuse unknown recipes, and for trainer2 refuse train-only input transforms and --kd."""
    name = "" if recipe is None else str(recipe).strip()
    if not name or name in ("off", "false", "0"):
        return
    if name != "trainer2":
        raise RecipeRefused(f"unknown --recipe {name!r}; only 'trainer2' is defined")
    if not math.isfinite(float(scale)) or float(scale) < 1.0:
        raise RecipeRefused(
            "--recipe trainer2 refuses --scale < 1 (train-only downscale; this recipe is meant for a live export)"
        )
    if augment:
        raise RecipeRefused(
            "--recipe trainer2 refuses --augment (train-only photometric jitter; this recipe is meant for a live export)"
        )
    if kd:
        raise RecipeRefused("--kd is PR 8 (optional teacher KD) and is not enabled in PR 6")


def validate_recipe_args(args: Any) -> None:
    """Validate argparse / namespace flags. No-op when the recipe is off."""
    recipe = getattr(args, "recipe", "") or ""
    validate_live_export_recipe(
        recipe=recipe,
        scale=1.0 if getattr(args, "scale", None) is None else float(args.scale),
        augment=bool(getattr(args, "augment", False)),
        kd=bool(getattr(args, "kd", False)),
    )
    if recipe and recipe not in ("off", "false", "0"):
        parse_stage_filter(getattr(args, "stage", "") or "")
        if bool(getattr(args, "ctl_cond", False)):
            # --ctl-cond feeds the ctl head the previous row's recorded speed and pedals, so the stage-2b speed profile
            # (integrated from that head) would read recorded speed after t0; the export refuses such a checkpoint too.
            raise RecipeRefused("--ctl-cond is refused under --recipe trainer2: its ctl input is the recorded speed and "
                                "pedals (stage 2b would score a profile that reads them, and the export drops it)")


def parse_stage_filter(text: str | None) -> tuple[str, ...] | None:
    """``None`` means the full curriculum. Values are ids from STAGE_ORDER, in that order."""
    raw = str(text or "").strip()
    if not raw:
        return None
    wanted: list[str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token and token not in STAGE_ORDER:
            start, _, end = token.partition("-")
            start, end = start.strip(), end.strip()
            if start not in STAGE_ORDER or end not in STAGE_ORDER:
                raise RecipeRefused(f"unknown --stage {token!r}; expected ids in {STAGE_ORDER}")
            lo, hi = STAGE_ORDER.index(start), STAGE_ORDER.index(end)
            if lo > hi:
                raise RecipeRefused(f"--stage range {token!r} is backwards")
            wanted.extend(STAGE_ORDER[lo : hi + 1])
        else:
            if token not in STAGE_ORDER:
                raise RecipeRefused(f"unknown --stage {token!r}; expected ids in {STAGE_ORDER}")
            wanted.append(token)
    # Keep STAGE_ORDER, drop duplicates.
    return tuple(s for s in STAGE_ORDER if s in set(wanted))


def default_heads_exist() -> dict[str, bool]:
    """What this checkout actually has. BEV / temporal / 3DGS / refine are not on main."""
    train = Path(__file__).resolve().parent
    repo = train.parent.parent
    bev = (train / "bev_lss.py").is_file()
    return {
        "0": (train / "exp_ssl.py").is_file(),
        "1": (train / "sensor_aux.py").is_file(),
        "2": (train / "scene_net.py").is_file(),
        "2b": (train / "stop_events.py").is_file(),
        "3": bev,
        "4": bev,
        "5": (repo / "docs" / "specs" / "reality_view_3dgs.md").is_file() and False,  # not integrated
        "6": False,
        "7": True,
    }


def default_data_exist() -> dict[str, bool]:
    """Entry also requires the stage's data path to exist on main (modules, not a recording)."""
    heads = default_heads_exist()
    # Data sources for 0-2 / 2b already landed; 3-6 wait on Reality View labels.
    return {k: (bool(heads[k]) if k not in ("3", "4", "5", "6") else False) for k in STAGE_ORDER}


def plan_curriculum(
    *,
    reality_view_ready: bool | None = None,
    heads_exist: Mapping[str, bool] | None = None,
    data_exist: Mapping[str, bool] | None = None,
    stages: Iterable[str] | None = None,
) -> list[PlannedStage]:
    """Fixed stage order. Stages 3-6 are skip-logged until Reality View is ready *and* heads exist."""
    rv = REALITY_VIEW_BUILT_AND_INTEGRATED if reality_view_ready is None else bool(reality_view_ready)
    heads = dict(default_heads_exist() if heads_exist is None else heads_exist)
    data = dict(default_data_exist() if data_exist is None else data_exist)
    only = None if stages is None else tuple(stages)
    planned: list[PlannedStage] = []
    for sid in STAGE_ORDER:
        if only is not None and sid not in only:
            continue
        spec = STAGES[sid]
        if spec.requires_reality_view and not rv:
            planned.append(
                PlannedStage(
                    sid,
                    spec.name,
                    "skip",
                    "skipped until Reality View is built and integrated",
                    log_skip=True,
                    requires_reality_view=True,
                )
            )
            continue
        missing = []
        if not heads.get(sid, False):
            missing.append("head")
        if not data.get(sid, False):
            missing.append("data")
        if missing:
            planned.append(
                PlannedStage(
                    sid,
                    spec.name,
                    "skip",
                    f"{' and '.join(missing)} not on main",
                    log_skip=True,
                    requires_reality_view=spec.requires_reality_view,
                )
            )
            continue
        planned.append(
            PlannedStage(sid, spec.name, "run", "entry: previous stage exited and head/data exist on main", log_skip=False)
        )
    return planned


def entry_allowed(
    stage_id: str,
    *,
    prev_exited: bool,
    heads_exist: bool,
    data_exist: bool,
    reality_view_ready: bool | None = None,
) -> tuple[bool, str]:
    """Entry = the previous stage exited, plus the stage's data and head exist on main.

    For stages 3-6, entry also requires Reality View built and integrated.
    """
    if stage_id not in STAGES:
        return False, f"unknown stage {stage_id}"
    spec = STAGES[stage_id]
    rv = REALITY_VIEW_BUILT_AND_INTEGRATED if reality_view_ready is None else bool(reality_view_ready)
    if spec.requires_reality_view and not rv:
        return False, "skipped until Reality View is built and integrated"
    if stage_id != "0" and not prev_exited:
        return False, "previous stage has not exited"
    if not heads_exist:
        return False, "head does not exist on main"
    if not data_exist:
        return False, "data does not exist on main"
    return True, "ok"


def metric_gain(old: float, new: float, *, metric: str) -> float:
    """Positive gain is an improvement. Relative to ``|old|``; a zero baseline with no change is 0."""
    higher = METRIC_HIGHER_IS_BETTER.get(metric, False)
    old_f, new_f = float(old), float(new)
    if not math.isfinite(old_f) or not math.isfinite(new_f):
        return float("nan")  # not measured: never a gain, never "no worse"
    if old_f == 0.0:
        if new_f == old_f:
            return 0.0
        # A move away from a zero baseline counts as a full gain (or a loss → 0).
        improved = new_f > old_f if higher else new_f < old_f
        return 1.0 if improved else 0.0
    if higher:
        return (new_f - old_f) / abs(old_f)
    return (old_f - new_f) / abs(old_f)


def _worse_frac(old: float, new: float, *, metric: str) -> float:
    """Positive means worse, relative to ``|old|``. A zero baseline that gets worse is infinitely worse (a 0-miss
    stage must stay 0-miss); ``metric_gain`` alone would call it "no worse"."""
    old_f, new_f = float(old), float(new)
    if math.isfinite(old_f) and math.isfinite(new_f) and old_f == 0.0 and new_f != old_f:
        worse = new_f < old_f if METRIC_HIGHER_IS_BETTER.get(metric, False) else new_f > old_f
        if worse:
            return float("inf")
    return -metric_gain(old, new, metric=metric)


def stage_exited(stage_id: str, evals: list[float], *, epochs: int, metric: str | None = None) -> bool:
    """True when the max-epoch cap is hit, or the last ``EXIT_PATIENCE_EVALS`` steps each gain <= EXIT_GAIN."""
    if int(epochs) >= STAGE_MAX_EPOCHS:
        return True
    if len(evals) < EXIT_PATIENCE_EVALS + 1:
        return False
    name = metric or STAGE_PRIMARY_METRICS.get(stage_id, ("lane_rms",))[0]
    window = [float(x) for x in evals[-(EXIT_PATIENCE_EVALS + 1) :]]
    if not all(math.isfinite(x) for x in window):
        return False  # a NaN / inf eval is not a plateau
    for prev, cur in zip(window, window[1:]):
        if metric_gain(prev, cur, metric=name) > EXIT_GAIN:
            return False
    return True


def stage_exited_all(stage_id: str, evals_by: Mapping[str, list[float]], *, epochs: int) -> bool:
    """The stage exits at the max-epoch cap, or when EVERY primary metric of the stage has plateaued.

    A primary metric with no series (never evaluated) has not plateaued.
    """
    if int(epochs) >= STAGE_MAX_EPOCHS:
        return True
    names = STAGE_PRIMARY_METRICS.get(stage_id, ("lane_rms",))
    return all(
        name in evals_by and stage_exited(stage_id, list(evals_by[name]), epochs=int(epochs), metric=name)
        for name in names
    )


def check_non_regression(
    earlier: Mapping[str, float],
    current: Mapping[str, float],
    *,
    frac: float = NON_REGRESSION_FRAC,
) -> None:
    """Reject the checkpoint if any earlier-stage metric is > ``frac`` relative worse.  Exactly ``frac`` is allowed."""
    for name, old in earlier.items():
        if name not in current:
            raise CheckpointRejected(
                f"stage checkpoint rejected: earlier-stage metric {name} was not measured by this stage"
            )
        worse = _worse_frac(float(old), float(current[name]), metric=name)
        if worse == float("inf") and math.isfinite(float(old)) and math.isfinite(float(current[name])):
            raise CheckpointRejected(
                f"stage checkpoint rejected: {name} got worse from a zero baseline ({old} -> {current[name]})"
            )
        if not math.isfinite(worse):
            raise CheckpointRejected(
                f"stage checkpoint rejected: {name} is not finite ({old} -> {current[name]})"
            )
        # "> frac": exact frac (and 0.05-vs-1.05/1.0 binary residue) is allowed.
        if worse - float(frac) > 1e-12:
            raise CheckpointRejected(
                f"stage checkpoint rejected: {name} got {worse:.6%} worse "
                f"({old} -> {current[name]}; limit is {float(frac):.2%} relative, a spec proposal)"
            )



def live_vram_fits(vram: float) -> bool:
    """True iff the estimate is <= the 4 GB live-inference cap (Michael 2026-11-25)."""
    return float(vram) <= LIVE_INFER_VRAM_GB


def student_export_fits_deploy(
    *,
    preset: str,
    student_param_count: int,
    exported_param_count: int,
    reference_param_count: int | None = None,
    student_arch_count: int | None = None,
) -> None:
    """The exported student's param count matches the architecture, and the preset fits a 4 GB live budget.

    ``reference_param_count`` is the deployed parameter count of a net built from the
    *preset's* own constructor kwargs (same cams and flags); ``student_arch_count`` is the
    student's, counted the same way. A net of another size labelled with this preset
    differs from the reference and is refused (the spec's ``architecture_parameter_count``).
    """
    from python.train.model_size import PRESETS

    name = str(preset or "")
    if name not in DEPLOY_PRESETS:
        raise RecipeRefused(
            f"student export preset {name!r} is not a live deploy size "
            f"(must be one of {sorted(DEPLOY_PRESETS)})"
        )
    if name not in PRESETS:
        raise RecipeRefused(f"unknown model-size preset {name!r}")
    vram = float(PRESETS[name].est_vram_gb)
    if not live_vram_fits(vram):
        raise RecipeRefused(
            f"student export preset {name!r} estimates {vram} GB; live inference VRAM must be "
            f"<= {LIVE_INFER_VRAM_GB} GB"
        )
    if int(student_param_count) != int(exported_param_count):
        raise RecipeRefused(
            f"exported ONNX param count {int(exported_param_count)} != student "
            f"param count {int(student_param_count)} (both counted by export_param_counts)"
        )
    if reference_param_count is not None:
        if student_arch_count is None or int(student_arch_count) != int(reference_param_count):
            raise RecipeRefused(
                f"student has {student_arch_count} deployed parameters but preset {name!r} "
                f"builds {int(reference_param_count)}: the net is not a {name!r} net"
            )


def deployed_parameters(net: Any) -> list[Any]:
    """Parameters the exported graph uses: those reached from the ``_OnnxScene`` forward the exporter traces.

    Training-only heads (``aux_depth_head``, ``aux_sem_head``) are not in the
    export. Leaves ``net`` on CPU in eval mode, as the export itself does.
    """
    import torch

    from python.train.scene_net import _OnnxScene, cpu_export_inputs

    model, args = cpu_export_inputs(net, torch.zeros)
    params = list(model.parameters())
    wrapper = _OnnxScene(model).eval()
    with torch.enable_grad():
        out = wrapper(*args)
        leaves = [t for t in _tensors(out) if t.requires_grad]
        if not leaves:
            raise RecipeRefused("the export forward reached no parameter")
        total = sum(t.float().sum() for t in leaves)
        grads = torch.autograd.grad(total, params, allow_unused=True)
    return [prm for prm, g in zip(params, grads) if g is not None]


def _tensors(obj: Any) -> list[Any]:
    import torch

    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, Mapping):
        return [t for v in obj.values() for t in _tensors(v)]
    if isinstance(obj, (list, tuple)):
        return [t for v in obj for t in _tensors(v)]
    return []


def deduplicated_parameter_count(params: Iterable[Any]) -> int:
    """Elements of ``params`` with byte-identical tensors counted once.

    The ONNX exporter stores one initializer for identical tensors (a fresh
    net's GroupNorm scales are all 1, for example) and reshapes GroupNorm /
    GRU tensors without changing their size, so this is the count the ONNX
    initializers must add up to.
    """
    seen: set[tuple[int, bytes]] = set()
    total = 0
    for param in params:
        data = param.detach().cpu().contiguous().numpy().tobytes()
        key = (int(param.numel()), data)
        if key in seen:
            continue
        seen.add(key)
        total += int(param.numel())
    return total


def onnx_initializer_count(path: Path | str) -> int:
    """Sum of ONNX initializer elements. Refuses (never passes) when the file cannot be read."""
    try:
        import onnx  # type: ignore
    except ImportError as exc:
        raise RecipeRefused("deploy check needs the onnx package to read the export; not passing it unread") from exc
    try:
        model = onnx.load(str(path))
    except Exception as exc:  # noqa: BLE001
        raise RecipeRefused(f"deploy check cannot read the export {Path(path).name}: {exc}") from exc
    total = 0
    for init in model.graph.initializer:
        size = 1
        for dim in init.dims:
            size *= int(dim)
        total += size
    if total <= 0:
        raise RecipeRefused(f"deploy check: export {Path(path).name} has no initializers")
    return total


def export_param_counts(net: Any, path: Path | str) -> tuple[int, int]:
    """``(student, exported)`` element counts for the deploy check, counted the same way."""
    return deduplicated_parameter_count(deployed_parameters(net)), onnx_initializer_count(path)


def check_export_fits_deploy(net: Any, path: Path | str, *, preset: str, reference: Any) -> dict[str, Any]:
    """Deploy check on a real export, bound to the preset.

    ``reference`` is a net built from ``scene_net_kwargs(preset)`` (same cams and flags),
    never from the student's own checkpoint: the student must have the preset's deployed
    parameter count, and its ONNX initializers must add up to the student's parameters.
    """
    student, exported = export_param_counts(net, path)
    arch = sum(int(p.numel()) for p in deployed_parameters(net))
    ref = sum(int(p.numel()) for p in deployed_parameters(reference))
    student_export_fits_deploy(
        preset=preset, student_param_count=student, exported_param_count=exported,
        reference_param_count=ref, student_arch_count=arch,
    )
    return {"ok": True, "preset": str(preset), "params": int(student), "arch_params": int(arch),
            "onnx": str(path)}


def camera_only_deploy_net(ckpt: Path | str, *, preset: str) -> tuple[Any, dict[str, Any]]:
    """``(net, meta)`` for the camera-only deploy graph of one recipe checkpoint.

    The last stage trains ``ctl`` (stage 7) and ``--export`` refuses a ctl net. The
    deployed student is camera-only: this builds the checkpoint's net without the ctl
    head (and with no ctl-cond input), loads every other tensor, and refuses a
    checkpoint that carries ``--ctl-cond`` / route-cond inputs or whose preset label
    is not ``preset``. The preset binding is enforced here, before anything is exported: ``refuse_preset_mismatch``
    on the label, then a strict ``load_into_net`` into a net built from the preset's kwargs (a tensor of another size,
    e.g. an XL net labelled small, is refused).
    """
    from python.train.epoch_ckpt import build_net, load_epoch_ckpt, load_into_net
    from python.train.model_size import refuse_preset_mismatch

    from python.train.model_size import PresetMismatch

    loaded = load_epoch_ckpt(ckpt)
    meta, weights = dict(loaded["meta"]), dict(loaded["weights"])
    try:
        refuse_preset_mismatch(preset, meta)
    except PresetMismatch as exc:
        raise RecipeRefused(str(exc)) from exc
    if int(meta.get("ctl_cond_dim") or 0) or meta.get("route_cond") or any(k.startswith("route_proj.") for k in weights):
        raise RecipeRefused("the deploy export is camera-only: a ctl-cond / route-cond checkpoint is not exported")
    meta_free = dict(meta, ctl=False, ctl_cond_dim=0, route_cond=False)
    try:
        net = build_net(meta_free, weights)
    except PresetMismatch as exc:
        raise RecipeRefused(str(exc)) from exc
    keep = net.state_dict()
    dropped = [k for k in weights if k not in keep]
    if any(not k.startswith("ctl_head.") for k in dropped):
        raise RecipeRefused(f"the camera-only net does not have tensors {[k for k in dropped if not k.startswith('ctl_head.')][:3]}")
    free = {k: v for k, v in weights.items() if k in keep}
    try:
        load_into_net(net, free)
    except (RuntimeError, KeyError, ValueError) as exc:
        raise RecipeRefused(f"the checkpoint's tensors are not a {preset!r} net: {str(exc)[:200]}") from exc
    return net.cpu().eval(), meta


def export_camera_only_deploy(ckpt: Path | str, out: Path | str, *, preset: str) -> dict[str, Any]:
    """Export the camera-only (ctl-free) ONNX of the last recipe checkpoint and run the deploy check on it.

    ``out`` is create-only (``export_scene_onnx`` overwrites an existing non-ctl file, so
    this refuses first). The graph is written to a private ``.partial`` file, checked, then
    linked into place; a failed check leaves no ``out``.
    """
    import os

    from python.data.binary_io import link_or_copy_new
    from python.train.cam_strip import GT_LABELER_META, GT_ORIGIN_META, stamp_onnx_metadata
    from python.train.epoch_ckpt import sha256_file, unlink_own_partial
    from python.train.scene_net import export_scene_onnx

    ckpt, out = Path(ckpt), Path(out)
    if out.exists():
        raise RecipeRefused(f"--export {out.name} already exists; the recipe export is create-only")
    net, meta = camera_only_deploy_net(ckpt, preset=preset)
    heads = tuple(h for h in (meta.get("heads") or ()) if h != "ctl") or None
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f"{out.name}.partial-{os.getpid()}.onnx")
    try:
        gt_frame = {key: str(meta.get(key) or "unknown") for key in (GT_ORIGIN_META, GT_LABELER_META)}
        export_scene_onnx(partial, net, heads=heads, gt_frame=gt_frame)
        # the net is the reference: it was built from the preset's kwargs and strictly loaded in camera_only_deploy_net
        deploy = check_export_fits_deploy(net, partial, preset=preset, reference=net)
        stamp_onnx_metadata(str(partial), {
            "gvd_ckpt_file": ckpt.name, "gvd_ckpt_sha256": sha256_file(ckpt),
            "gvd_ckpt_epoch": str(int(meta["epoch"])), "gvd_ckpt_step": str(int(meta["step"])),
            "gvd_ckpt_run": str(meta.get("run") or ""), "gvd_scale": str(float(meta.get("scale") or 1.0)),
        })
        try:
            link_or_copy_new(partial, out)
        except FileExistsError as exc:  # another process created ``out`` after the exists() check: never replaced
            raise RecipeRefused(f"--export {out.name} appeared during the export; the recipe export is create-only") from exc
    finally:
        if partial.exists():
            unlink_own_partial(partial, owned_partials=(partial,))
    deploy["onnx"] = str(out)
    deploy["ckpt"] = str(ckpt)
    return deploy


def may_unlink_checkpoint(path: Path | str, *, owned_partials: Iterable[Path | str] | None = None) -> bool:
    """The trainer may only unlink its own ``.partial`` files, never an existing checkpoint.

    With ``owned_partials`` this is ``epoch_ckpt.may_unlink_partial`` (the rule the real writer uses).
    """
    from python.train.epoch_ckpt import may_unlink_partial

    p = Path(path)
    if owned_partials is not None:
        return may_unlink_partial(p, owned_partials=owned_partials)
    return ".partial" in p.name


def safe_unlink_checkpoint(path: Path | str, *, owned_partials: Iterable[Path | str] | None = None) -> None:
    p = Path(path)
    if not may_unlink_checkpoint(p, owned_partials=owned_partials):
        raise RecipeRefused(f"refusing to unlink existing checkpoint {p}")
    if p.exists():
        p.unlink()


def snapshot_checkpoints(root: Path | str) -> dict[str, str]:
    """sha256 of non-partial checkpoint-like files under ``root`` (files only)."""
    out: dict[str, str] = {}
    base = Path(root)
    if not base.is_dir():
        return out
    for path in sorted(base.rglob("*")):
        if not path.is_file() or ".partial" in path.name:
            continue
        if path.suffix.lower() not in {".ckpt", ".npz", ".onnx", ".pt", ".pth", ".bin"} and "ckpt" not in path.name.lower():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        out[str(path.relative_to(base))] = digest
    return out


def assert_old_checkpoints_untouched(before: Mapping[str, str], after: Mapping[str, str]) -> None:
    for name, digest in before.items():
        if name not in after:
            raise RecipeRefused(f"existing checkpoint {name} was removed")
        if after[name] != digest:
            raise RecipeRefused(f"existing checkpoint {name} was modified (sha256 changed)")


def stage_train_kwargs(stage_id: str) -> dict[str, Any]:
    """Flags / heads for one stage. ``depth_hires`` stays opt-in (PR #265); curbs stay omitted."""
    if stage_id not in STAGES:
        raise RecipeRefused(f"unknown stage {stage_id}")
    if stage_id == "0":
        return {"kind": "ssl", "heads": (), "aux_depth": False, "aux_sem": False, "joint": False}
    if stage_id == "1":
        # aux_depth / aux_sem are flags, not --heads names. An empty heads tuple means
        # "do not fall back to the default lane/sign set". depth_hires is not defaulted on.
        return {"kind": "supervised", "heads": (), "aux_depth": True, "aux_sem": True, "joint": False}
    if stage_id == "2":
        # curb_* is in the spec's active-head list, but --heads curbs is refused on main
        # until a labeler sets curb_valid. This PR does not invent that labeler.
        return {
            "kind": "supervised",
            "heads": ("lanes", "lane_gt", "road_edge"),
            "aux_depth": False,
            "aux_sem": False,
            "joint": False,
        }
    if stage_id == "2b":
        # ctl_refusal: ctl needs lane_gt (--heads lane_gt,ctl).
        return {
            "kind": "supervised",
            "heads": ("lane_gt", "signs", "stop_line", "ctl"),
            "aux_depth": False,
            "aux_sem": False,
            "joint": False,
        }
    if stage_id == "7":
        return {
            "kind": "supervised",
            "heads": ("lanes", "objects", "signs", "lane_gt", "road_edge", "stop_line", "ctl"),
            "aux_depth": True,
            "aux_sem": True,
            "joint": True,
        }
    return {"kind": "supervised", "heads": (), "aux_depth": False, "aux_sem": False, "joint": False}


def _prior_modules(stage_id: str) -> list[str]:
    out: list[str] = []
    for sid in STAGE_ORDER:
        if sid == stage_id:
            break
        if STAGES[sid].requires_reality_view:
            continue  # not yet trained when 3-6 are skipped
        out.extend(STAGES[sid].entering_modules)
    return out


def stage_lr_mults_for(stage_id: str) -> dict[str, float]:
    """Differential LR for this stage. Numbers are the existing lr_schedule proposals, unchanged."""
    from python.train.lr_schedule import stage_lr_mults

    if stage_id == "0":
        return stage_lr_mults(ssl_done=False, trained_heads=(), entering_heads=())
    entering = STAGES[stage_id].entering_modules if stage_id != "7" else ()
    trained = _prior_modules(stage_id) if stage_id != "7" else _prior_modules("7") + list(STAGES["7"].entering_modules)
    # A module listed as entering must not also be trained.
    trained = tuple(n for n in trained if n not in set(entering))
    return stage_lr_mults(ssl_done=True, trained_heads=trained, entering_heads=entering)


def resolve_accum(*, requested: int, batch: int) -> int:
    """``1`` unless the recipe asked for accum *and* the auto-fit batch is < 4 windows."""
    want = int(requested or 0)
    if want <= 0 or int(batch) >= ACCUM_BATCH_LT:
        return 1
    return min(ACCUM_CAP, max(ACCUM_FLOOR, want))


def recipe_run_config(**extra: Any) -> dict[str, Any]:
    """Pinned values written into the run manifest before training."""
    cfg = {
        "recipe": "trainer2",
        "exit_gain": EXIT_GAIN,
        "exit_patience_evals": EXIT_PATIENCE_EVALS,
        "stage_max_epochs": STAGE_MAX_EPOCHS,
        "non_regression_frac": NON_REGRESSION_FRAC,
        "joint_head_regression_frac": JOINT_HEAD_REGRESSION_FRAC,
        "proposal_flags": dict(PROPOSAL_FLAGS),
        "reality_view_built_and_integrated": REALITY_VIEW_BUILT_AND_INTEGRATED,
        "stage_order": list(STAGE_ORDER),
    }
    cfg.update(extra)
    return cfg


# Stage 0's pretext loss is a property of the SSL run: no later stage's net can score it again, so it is
# a stage-0 exit metric only and is not carried into the non-regression baseline.
NOT_REMEASURABLE_METRICS = ("ssl_pretext",)

# Stages whose exit metric cannot be measured offline yet, and exactly why. A run that includes one is refused
# before it trains anything (``require_measurable_stages``), not after hours of SSL and stage 1. Empty since stage 2b's
# metric exists (``python/train/stop_pred.py``); the guard stays for any stage that loses its measurement again.
UNMEASURABLE_STAGES: dict[str, str] = {}

# holdout_evals keys the recipe scores each pass, by stage metric name (train_directory records them).
_EVAL_KEY = {"lane_rms": "lane_rms", "lane_r": "lane_r", "depth_absrel": "depth_absrel", "sem_miou": "sem_miou",
             "missed_stop": "missed_stop", "missed_light": "missed_light", "false_brake": "false_brake"}
# Stage 2b owns these; stage 7 re-measures them (when the run had a 2b) for the non-regression gate.
STOP_METRICS = ("missed_stop", "missed_light", "false_brake")


def require_measurable_stages(stage_ids: Iterable[str]) -> None:
    """Refuse a plan holding a stage whose exit metric cannot be measured, before any stage trains."""
    for sid in stage_ids:
        if sid in UNMEASURABLE_STAGES:
            raise MetricNotMeasured(
                f"stage {sid} is in this run but cannot exit: {UNMEASURABLE_STAGES[sid]}. "
                "Nothing was trained; drop it with --stage (e.g. --stage 0,1,2,7) or wait for PR 6b"
            )


def eval_series(stage_id: str, holdout_evals: Iterable[Mapping[str, Any]]) -> dict[str, list[float]]:
    """Per primary metric of ``stage_id``, its value at every holdout eval. A missing value is NaN, never 0.0."""
    evals = list(holdout_evals)
    out: dict[str, list[float]] = {}
    for name in STAGE_PRIMARY_METRICS.get(stage_id, ("lane_rms",)):
        key = _EVAL_KEY.get(name)
        out[name] = [float("nan") if key is None or e.get(key) is None else float(e[key]) for e in evals]
    return out


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def stage_result_from_stats(stage_id: str, stats: Mapping[str, Any]) -> StageResult:
    """Real per-stage metrics from a stage's stats, or ``MetricNotMeasured``. Nothing is a placeholder.

    * stage 0: ``stats["ssl"]["losses"]``, the SSL run's mean pretext loss per epoch (``exp_ssl`` records it).
    * stages 1 / 2 / 7: ``stats["holdout_evals"]``, the holdout pass ``train_directory`` scores every eval:
      depth AbsRel and sem mIoU (stage 1), the 8 m lane ``rms`` / ``r`` (stages 2 and 7). A later stage's net
      keeps the earlier aux heads (at weight 0) so it re-measures AbsRel / mIoU for the non-regression gate.
    * stage 2b: ``missed_stop`` / ``missed_light`` / ``false_brake`` from ``python/train/stop_pred.py`` (per-event stop ids
      on the holdout rows, the predicted speed profile as the held-stop speed key), plus the lane and aux metrics it
      keeps measuring. Stage 7 re-measures the stop metrics when it can (``train_directory`` records them).
    """
    if stage_id in UNMEASURABLE_STAGES:
        raise MetricNotMeasured(f"stage {stage_id} cannot exit: {UNMEASURABLE_STAGES[stage_id]}")
    if stage_id == "0":
        ssl = dict(stats.get("ssl") or {})
        losses = ssl.get("losses")
        if not isinstance(losses, (list, tuple)) or not losses:
            raise MetricNotMeasured(
                f"stage 0: no per-epoch pretext loss was recorded ({ssl.get('why') or 'the SSL stage did not run'}); "
                "not claiming a plateau"
            )
        series = [_finite_or_none(v) for v in losses]
        if any(v is None for v in series):
            raise MetricNotMeasured(f"stage 0: a pretext loss is not finite ({list(losses)!r}); not claiming a plateau")
        return StageResult(
            ckpt=None, metrics={"ssl_pretext": float(series[-1])}, evals=[float(v) for v in series],
            epochs=len(series), evals_by={"ssl_pretext": [float(v) for v in series]},
        )
    if stage_id not in ("1", "2", "2b", "7"):
        raise MetricNotMeasured(f"stage {stage_id}: no exit metric is defined for it in this PR; not claiming exit")
    evals_raw = list(stats.get("holdout_evals") or [])
    by = eval_series(stage_id, evals_raw)
    for name, values in by.items():
        if not values or any(not math.isfinite(v) for v in values):
            raise MetricNotMeasured(
                f"stage {stage_id}: no finite holdout {name} on every eval ({values!r}); not claiming exit"
            )
    last = evals_raw[-1]
    metrics: dict[str, float] = {}
    # Stage 1 trains no lane head: its (untrained) lane score is not a metric it owns, so it is not a baseline.
    names = ("depth_absrel", "sem_miou") if stage_id == "1" else ("lane_rms", "lane_r", "depth_absrel", "sem_miou")
    if stage_id in ("2b", "7"):
        names = names + STOP_METRICS
    for name in names:
        value = _finite_or_none(last.get(_EVAL_KEY[name]))
        if value is not None:
            metrics[name] = value
    ckpts = list(stats.get("epoch_ckpts") or [])
    primary = STAGE_PRIMARY_METRICS[stage_id]
    return StageResult(
        ckpt=str(ckpts[-1]) if ckpts else None,
        metrics=metrics,
        evals=list(by[primary[0]]),
        epochs=int(stats.get("epochs_run") or len(evals_raw)),
        evals_by=by,
    )


def run_curriculum(
    train_fn: Callable[[PlannedStage, str | None], StageResult],
    *,
    log: Callable[[str], None] | None = None,
    reality_view_ready: bool | None = None,
    heads_exist: Mapping[str, bool] | None = None,
    data_exist: Mapping[str, bool] | None = None,
    stages: Iterable[str] | None = None,
    earlier_metrics: Mapping[str, float] | None = None,
    start_ckpt: str | None = None,
    ckpt_root: Path | str | None = None,
) -> CurriculumResult:
    """Run live stages in order, skip-log 3-6 until Reality View, reject a regressing checkpoint.

    A start after stage 0 (``--stage 2``) needs ``earlier_metrics`` and ``start_ckpt``
    (the previous stage's exit); without them it is refused. Stage 7 (joint) uses the
    2% ``JOINT_HEAD_REGRESSION_FRAC`` cap (spec proposal) instead of 5%. With
    ``ckpt_root`` every existing checkpoint there is hashed before the first stage and
    re-checked after each stage (none removed or changed).
    """
    notes: list[str] = []

    def _log(msg: str) -> None:
        notes.append(msg)
        if log is not None:
            log(msg)

    plan = plan_curriculum(
        reality_view_ready=reality_view_ready,
        heads_exist=heads_exist,
        data_exist=data_exist,
        stages=stages,
    )
    live = [s for s in plan if s.action == "run"]
    if live and live[0].id != "0" and (not earlier_metrics or not start_ckpt):
        raise RecipeRefused(
            f"--stage starts at {live[0].id}: a mid-curriculum start needs the previous stage's exit "
            "checkpoint and its holdout metrics as the non-regression baseline; refusing"
        )
    before = snapshot_checkpoints(ckpt_root) if ckpt_root is not None else None
    trained: list[str] = []
    skipped: list[str] = []
    kept = {k: v for k, v in dict(earlier_metrics or {}).items() if k not in NOT_REMEASURABLE_METRICS}
    prev_exited = True
    prev_ckpt: str | None = start_ckpt
    for stage in plan:
        if stage.action == "skip":
            skipped.append(stage.id)
            _log(f"[GVD] recipe trainer2: skip stage {stage.id} ({stage.name}): {stage.reason}")
            continue
        exist_h = True if heads_exist is None else bool(heads_exist.get(stage.id, False))
        exist_d = True if data_exist is None else bool(data_exist.get(stage.id, False))
        if heads_exist is None:
            exist_h = bool(default_heads_exist().get(stage.id, False))
        if data_exist is None:
            exist_d = bool(default_data_exist().get(stage.id, False))
        ok, reason = entry_allowed(
            stage.id,
            prev_exited=prev_exited,
            heads_exist=exist_h,
            data_exist=exist_d,
            reality_view_ready=reality_view_ready,
        )
        if not ok:
            raise RecipeRefused(f"stage {stage.id} entry refused: {reason}")
        try:
            result = train_fn(stage, prev_ckpt)
        except MetricNotMeasured as exc:
            trained.append(stage.id)
            _log(f"[GVD] recipe trainer2: stop after stage {stage.id}: {exc}")
            if before is not None:
                assert_old_checkpoints_untouched(before, snapshot_checkpoints(ckpt_root))
            raise
        trained.append(stage.id)
        if before is not None:
            assert_old_checkpoints_untouched(before, snapshot_checkpoints(ckpt_root))
        frac = JOINT_HEAD_REGRESSION_FRAC if stage.id == "7" else NON_REGRESSION_FRAC
        try:
            check_non_regression(kept, result.metrics, frac=frac)
        except CheckpointRejected as exc:
            _log(f"[GVD] recipe trainer2: stage {stage.id} checkpoint rejected (non-regression): {exc}")
            raise
        kept.update({k: v for k, v in result.metrics.items() if k not in NOT_REMEASURABLE_METRICS})
        prev_ckpt = result.ckpt
        prev_exited = stage_exited_all(
            stage.id,
            result.evals_by or {name: list(result.evals) for name in STAGE_PRIMARY_METRICS.get(stage.id, ("lane_rms",))},
            epochs=int(result.epochs),
        )
        if not prev_exited:
            raise RecipeRefused(
                f"stage {stage.id} did not exit (need no gain > {EXIT_GAIN:.0%} over "
                f"{EXIT_PATIENCE_EVALS} evals, or {STAGE_MAX_EPOCHS} epochs)"
            )
        _log(
            f"[GVD] recipe trainer2: stage {stage.id} ({stage.name}) exited after {int(result.epochs)} epoch(s), "
            f"ckpt={result.ckpt} metrics={json.dumps({k: round(float(v), 6) for k, v in result.metrics.items()}, sort_keys=True)}"
        )
    return CurriculumResult(trained=trained, skipped=skipped, metrics=kept, last_ckpt=prev_ckpt, logs=notes)


# --- split / run manifest (every stage reads the one manifest) ---------------

PINNED_CONFIG_KEYS = (
    "recipe",
    "exit_gain",
    "exit_patience_evals",
    "stage_max_epochs",
    "non_regression_frac",
    "joint_head_regression_frac",
    "reality_view_built_and_integrated",
    "stage_order",
)


def _tag_source(rows: Iterable[Mapping[str, Any]], source: str) -> list[dict[str, Any]]:
    """A single-root row has no ``source``; give it the recording root so manifest keys name it."""
    out = []
    for row in rows:
        item = dict(row)
        if not str(item.get("source") or ""):
            item["source"] = source
        out.append(item)
    return out


def legacy_split_rows(strip_roots: Iterable[Path | str], holdout_root: Path | str, *, holdout_blocks: int,
                      holdout_clips: Sequence[str] | None = None, buffer_m: float = 10.0) -> tuple[list, list]:
    """``(train, holdout)`` rows of the #187 split ``train_directory`` uses, tagged with ``source``.

    The train rows are the manifest's: those within the 4 s purge of a holdout row (``trainer2_split.build_split_manifest``)
    are not in it, and ``train_directory`` drops them from its recipe windows too (``plan_train_keys``).
    """
    from python.train.trainer2_split import filter_rows

    train, hold = _unpurged_split_rows(strip_roots, holdout_root, holdout_blocks=holdout_blocks,
                                       holdout_clips=holdout_clips, buffer_m=buffer_m)
    manifest = _manifest_of(train, hold)
    return filter_rows(train, manifest, "train"), hold


def _manifest_of(train: list, hold: list, *, heldout_map: str | None = None) -> dict[str, Any]:
    from python.train.trainer2_split import build_split_manifest

    return build_split_manifest([{"kind": "train", "rows": train}, {"kind": "holdout", "rows": hold}],
                                heldout_map=heldout_map)


def plan_train_keys(plan: Iterable[Mapping[str, Any]]) -> frozenset[tuple[str, int]]:
    """The manifest's train ``(source, i)`` keys of a ``train_directory`` pass plan (the 4 s purge applied)."""
    manifest = _manifest_of(*_plan_rows(plan))
    return frozenset((str(k[0]), int(k[1])) for k in manifest["train"])


def _plan_rows(plan: Iterable[Mapping[str, Any]]) -> tuple[list, list]:
    train: list = []
    hold: list = []
    for item in plan:
        kind = str(item.get("kind") or "")
        if kind in ("train", "holdout"):
            (train if kind == "train" else hold).extend(item.get("rows") or [])
    return train, hold


def restrict_train_windows(steps: list[dict[str, Any]], keys: frozenset[tuple[str, int]]) -> tuple[list[dict[str, Any]], int]:
    """``steps`` with every train row outside ``keys`` removed (a window left empty is dropped); holdout windows are kept
    as they are. Returns ``(steps, n_distinct_rows_removed)`` (windows overlap: a row counts once)."""
    out: list[dict[str, Any]] = []
    removed: set[tuple[str, int]] = set()
    for item in steps:
        if str(item.get("kind") or "") == "holdout":
            out.append(item)
            continue
        rows = list(item.get("rows") or [])
        ids = [(str(r.get("source") or ""), int(r["i"])) for r in rows]
        kept = [r for r, key in zip(rows, ids) if key in keys]
        removed.update(key for key in ids if key not in keys)
        if kept:
            out.append(dict(item, rows=kept))
    return out, len(removed)


def _unpurged_split_rows(strip_roots: Iterable[Path | str], holdout_root: Path | str, *, holdout_blocks: int,
                         holdout_clips: Sequence[str] | None = None, buffer_m: float = 10.0) -> tuple[list, list]:
    from python.train.exp_distill import split_tagged_rows
    from python.train.strip_sources import load_multi_source_rows

    roots = tuple(Path(r) for r in strip_roots)
    rows, meta = load_multi_source_rows(roots, holdout_source=Path(holdout_root))
    # ``holdout_clips`` None (the default) is the #187 split, call for call as before; set, it is the whole-clip split.
    clip_kw = {} if holdout_clips is None else {"holdout_clips": holdout_clips, "buffer_m": float(buffer_m)}
    train, hold = split_tagged_rows(rows, meta, holdout_blocks=int(holdout_blocks), **clip_kw)
    src = str(Path(holdout_root).resolve())
    return _tag_source(train, src), _tag_source(hold, src)


def build_recipe_split(strip_roots: Iterable[Path | str], holdout_root: Path | str, *, holdout_blocks: int,
                       heldout_map: str | None = None, holdout_clips: Sequence[str] | None = None,
                       buffer_m: float = 10.0) -> dict[str, Any]:
    """Split manifest from the same #187 split the trainer uses (``trainer2_split.build_split_manifest``)."""
    train, hold = _unpurged_split_rows(strip_roots, holdout_root, holdout_blocks=holdout_blocks,
                                       holdout_clips=holdout_clips, buffer_m=buffer_m)
    return _manifest_of(train, hold, heldout_map=heldout_map)


def preregister_recipe_run(out_dir: Path | str, *, split_path: Path | str, git_sha: str, seed: int,
                           ssl_pretrain: bool, registry: Path | str, decision_tier: str = "iteration") -> dict[str, Any]:
    """``trainer2_split.preregister`` with ``recipe_run_config()`` as the pinned config."""
    from python.train.trainer2_split import preregister

    return preregister(out_dir, split_path=split_path, git_sha=git_sha, config=recipe_run_config(),
                       seed=int(seed), ssl_pretrain=bool(ssl_pretrain), decision_tier=decision_tier,
                       registry=registry)


def _repo_git_sha() -> str:
    import subprocess

    root = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RecipeRefused(f"cannot read the git commit to pre-register the run: {exc}") from exc
    sha = out.stdout.strip().lower()
    if out.returncode != 0 or not re.fullmatch(r"[0-9a-f]{7,64}", sha):
        raise RecipeRefused("cannot read the git commit to pre-register the run (is this a git checkout?)")
    return sha


def ensure_recipe_manifest(ckpt_dir: Path | str | None, *, strip_roots: Iterable[Path | str], holdout_root: Path | str,
                           holdout_blocks: int, seed: int, ssl_pretrain: bool, git_sha: str | None = None,
                           holdout_clips: Sequence[str] | None = None, buffer_m: float = 10.0) -> bool:
    """Pre-register the run on the real CLI path. True when it wrote the manifests, False when ``--ckpt-dir`` had one.

    Writes ``split_manifest.json`` (the #187 split ``train_directory`` uses) and ``run_manifest.json``
    (pinned recipe config, seed, SSL on/off, git commit) into ``--ckpt-dir`` BEFORE any stage trains,
    create-only: an existing run manifest is never replaced here (``require_recipe_manifest`` then
    checks it against this run), and a different existing split manifest is refused. The shared
    run registry is ``<ckpt-dir parent>/prereg_registry``, so a second seed for the same arm in a
    sibling folder is refused as a re-roll.
    """
    from python.train.trainer2_split import RUN_MANIFEST, write_split_manifest

    if not ckpt_dir:
        raise RecipeRefused("--recipe trainer2 needs --ckpt-dir holding the run_manifest.json it pre-registers")
    out = Path(ckpt_dir)
    if (out / RUN_MANIFEST).exists():
        return False
    split = build_recipe_split(strip_roots, holdout_root, holdout_blocks=int(holdout_blocks),
                               holdout_clips=holdout_clips, buffer_m=buffer_m)
    out.mkdir(parents=True, exist_ok=True)
    split_path = write_split_manifest(out / "split_manifest.json", split)
    preregister_recipe_run(out, split_path=split_path, git_sha=git_sha or _repo_git_sha(), seed=int(seed),
                           ssl_pretrain=bool(ssl_pretrain), registry=out.parent / "prereg_registry")
    return True


def check_ssl_rows_in_manifest(ssl_rows: Iterable[Mapping[str, Any]], run: Mapping[str, Any], *, holdout_root: Path | str) -> int:
    """Refuse an SSL row that is not a train row of the run's split manifest. Returns the number checked.

    SSL rows (``ssl_rows_from_split``) exclude the holdout blocks; a row the manifest does not list
    as train (holdout, the 4 s purge, a held-out map cell) must never feed the pretext.
    """
    from python.train.trainer2_split import _load, check_subset_of_train

    rows = _tag_source(ssl_rows, str(Path(holdout_root).resolve()))
    split = _load(Path(run["split_path"]), "split manifest")
    check_subset_of_train(rows, split, what="ssl")
    return len(rows)


def require_recipe_manifest(ckpt_dir: Path | str | None, *, seed: int, ssl_pretrain: bool,
                            train_rows: Iterable[Mapping[str, Any]], holdout_rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Refuse a recipe run without a pre-registered run + split manifest that matches this run.

    Checks: the run manifest and split hash (``require_preregistered``), the pinned recipe
    values, seed and SSL on/off, every train row the trainer will use is a manifest train
    row, and every holdout row it scores is a manifest holdout row. Raises ``SplitError``
    or ``RecipeRefused``.
    """
    from python.train.trainer2_split import _load, check_subset_of_train, filter_rows, require_preregistered

    if not ckpt_dir:
        raise RecipeRefused("--recipe trainer2 needs --ckpt-dir holding a pre-registered run_manifest.json")
    run = require_preregistered(ckpt_dir)
    cfg = dict(run.get("config") or {})
    want = recipe_run_config()
    drift = [k for k in PINNED_CONFIG_KEYS if cfg.get(k) != want[k]]
    if drift:
        raise RecipeRefused(f"run manifest pins differ from this recipe for {drift}; pre-register a new run")
    if int(run.get("seed", -1)) != int(seed):
        raise RecipeRefused(f"run manifest seed {run.get('seed')} != --seed {seed}")
    if bool(run.get("ssl_pretrain")) != bool(ssl_pretrain):
        raise RecipeRefused(f"run manifest ssl_pretrain={run.get('ssl_pretrain')} but this run has SSL {'on' if ssl_pretrain else 'off'}")
    split = _load(Path(run["split_path"]), "split manifest")
    check_subset_of_train(train_rows, split, what="recipe train")
    hold = list(holdout_rows)
    kept = filter_rows(hold, split, "holdout")
    if len(kept) != len(hold):
        raise RecipeRefused(
            f"{len(hold) - len(kept)} holdout row(s) the trainer scores are not manifest holdout rows "
            "(held-out map or purge); the exit / selection holdout must be the manifest's"
        )
    return run
