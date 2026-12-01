#!/usr/bin/env python3
"""Fail-first tests for Trainer 2.0 PR 8 teacher→student KD.

On main (no ``python.train.trainer2_distill``) importing this file raises
ImportError. On the branch every named check below must pass.

Named AC: check_teacher_not_on_live_path, check_onnx_student_only,
check_kd_bev_masks_unknown, check_kd_cache_train_only,
check_kd_refused_without_teacher, check_kd_off_bit_identical,
check_teacher_train_vram_est_le_9_5, check_kd_ab_same_holdout_seed_epochs_cache,
check_student_live_vram_est_le_4, check_teacher_frozen, check_kd_deterministic,
check_shape_mismatch_raises, check_recipe_off_omits_kd_teacher_flags.
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Fail-first on main: this import must raise ImportError until the module lands.
from python.train import trainer2_distill as distill  # noqa: E402

LIVE_ENTRY_POINTS = (
    "python.run_vision",
    "python.train.scene_live",
    "python.train.scene_ckpt_runtime",
    "python.runtime.models",
    "python.perception.occ_sparse",
    "python.perception.occ_geometry",
    "python.perception.occ_outputs",
    "python.perception.occ_ego",
    "python.viz.occ_viz",
)


def _reachable(entries: tuple[str, ...]) -> set[str]:
    import ast

    def module_path(name: str) -> Path | None:
        rel = Path(*name.split("."))
        py = ROOT / f"{rel}.py"
        pkg = ROOT / rel / "__init__.py"
        if py.is_file():
            return py
        if pkg.is_file():
            return pkg
        return None

    def imports_of(name: str) -> set[str]:
        path = module_path(name)
        if path is None:
            return set()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found: set[str] = set()

        def visit(node: ast.AST) -> None:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    found.add(node.module)
            for child in ast.iter_child_nodes(node):
                visit(child)

        visit(tree)
        return {n for n in found if n.startswith("python.")}

    seen: set[str] = set()
    stack = list(entries)
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        seen.add(name)
        for dep in imports_of(name):
            if dep not in seen:
                stack.append(dep)
    return seen


class Trainer2DistillTests(unittest.TestCase):
    def test_named_checks(self) -> None:
        # One entry so a direct `python scripts/test_trainer2_distill.py` and pytest
        # both run the full AC list.
        for check in _CHECKS:
            with self.subTest(check=check.__name__):
                check()


def check_teacher_not_on_live_path() -> None:
    seen = _reachable(LIVE_ENTRY_POINTS)
    if "python.train.trainer2_distill" in seen:
        raise AssertionError("trainer2_distill is reachable from a live entry point")
    code = (
        "import importlib, json, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"for name in {LIVE_ENTRY_POINTS!r}:\n"
        "    importlib.import_module(name)\n"
        "print(json.dumps(sorted(sys.modules)))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONNOUSERSITE": "1"},
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"live import failed: {proc.stderr[-800:]}")
    loaded = set(json.loads(proc.stdout.strip().splitlines()[-1]))
    if "python.train.trainer2_distill" in loaded:
        raise AssertionError("importing a live entry loaded trainer2_distill")


def _tiny_onnx(path: Path, *, extra_names: tuple[str, ...] = ()) -> None:
    """Write a tiny Gemm ONNX with the given initializer names. No torch exporter."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    inits = [
        numpy_helper.from_array(np.zeros((2, 4), np.float32), name="lane_gt.weight"),
        numpy_helper.from_array(np.zeros((2,), np.float32), name="lane_gt.bias"),
    ]
    for name in extra_names:
        inits.append(numpy_helper.from_array(np.zeros((2, 4), np.float32), name=name))
    graph = helper.make_graph(
        [helper.make_node("Gemm", ["tokens", "lane_gt.weight", "lane_gt.bias"], ["lane_gt"])],
        "student",
        [helper.make_tensor_value_info("tokens", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("lane_gt", TensorProto.FLOAT, [1, 2])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, str(path))


def check_onnx_student_only() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "student.onnx"
        _tiny_onnx(path)
        distill.assert_onnx_student_only(path)
        bad = Path(tmp) / "bad.onnx"
        _tiny_onnx(bad, extra_names=("teacher_stem.weight",))
        try:
            distill.assert_onnx_student_only(bad)
        except distill.DistillError:
            pass
        else:
            raise AssertionError("teacher-named ONNX initializer must be refused")


def check_kd_bev_masks_unknown() -> None:
    import numpy as np

    # student "free" (class 0) disagrees with teacher on an unknown cell.
    student = np.array([[[4.0, 0.0], [0.0, 4.0]]], dtype=np.float32)  # (1, 2 cells, 2 cls)
    teacher = np.array([[[0.0, 4.0], [0.0, 4.0]]], dtype=np.float32)
    observed = np.array([[0.0, 1.0]], dtype=np.float32)  # cell 0 unknown, cell 1 observed
    masked = float(distill.l_bev(student, teacher, observed))
    unmasked = float(distill.l_bev(student, teacher, np.ones_like(observed)))
    if not unmasked > masked + 1e-6:
        raise AssertionError(f"unknown cells must not pull toward the teacher (masked={masked}, unmasked={unmasked})")
    only_unknown = float(distill.l_bev(student, teacher, np.zeros_like(observed)))
    if only_unknown != 0.0:
        raise AssertionError(f"all-unknown mask must give zero BEV KD, got {only_unknown}")


def check_kd_cache_train_only() -> None:
    import numpy as np

    rows = [
        {"i": 0, "kind": "train", "source": "a"},
        {"i": 1, "kind": "holdout", "source": "a"},
        {"i": 2, "kind": "train", "source": "a"},
        {"i": 3, "kind": "heldout_map", "source": "a"},
    ]
    tokens = {
        0: np.zeros(64, dtype=np.float32),
        1: np.ones(64, dtype=np.float32),
        2: np.full(64, 2.0, dtype=np.float32),
        3: np.full(64, 3.0, dtype=np.float32),
    }

    def encode(row):
        return tokens[int(row["i"])]

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cache"
        written = distill.build_kd_cache(path, rows, encode=encode)
        if sorted(written) != [0, 2]:
            raise AssertionError(f"cache must be train-only, wrote {written}")
        cache = distill.load_kd_cache(path)
        if 1 in cache.indices or 3 in cache.indices:
            raise AssertionError("holdout / held-out-map rows leaked into the cache")
        try:
            distill.build_kd_cache(path / "untagged", [{"i": 9, "source": "a"}], encode=encode)
        except distill.DistillError:
            pass
        else:
            raise AssertionError("untagged rows must be refused")


def check_kd_refused_without_teacher() -> None:
    from python.train.trainer2_recipe import RecipeRefused, validate_recipe_args
    from python.train.train_scene import build_parser

    args = build_parser().parse_args(["--recipe", "trainer2", "--no-augment", "--kd"])
    try:
        validate_recipe_args(args)
    except (RecipeRefused, distill.DistillError) as exc:
        if "PR 8" not in str(exc) and "PR8" not in str(exc):
            raise AssertionError(f"refuse message must mention PR 8, got {exc}") from exc
        if "teacher" not in str(exc).lower() and "needs" not in str(exc).lower():
            # Accept the historical PR 6 wording or the PR 8 "needs a teacher path" wording.
            if "not enabled" not in str(exc):
                raise AssertionError(f"expected a teacher-path refuse, got {exc}") from exc
    else:
        raise AssertionError("--kd without a teacher path must be refused")

    # Recipe off: --kd is ignored (same pin as check_kd_refused_in_pr6).
    validate_recipe_args(build_parser().parse_args(["--kd"]))

    try:
        distill.validate_kd_enabled(teacher_path="")
    except distill.DistillError as exc:
        if "PR 8" not in str(exc) and "teacher" not in str(exc).lower():
            raise AssertionError(exc) from exc
    else:
        raise AssertionError("validate_kd_enabled must refuse an empty teacher path")



def check_recipe_off_omits_kd_teacher_flags() -> None:
    """Recipe-off argparse must stay bit-identical: PR 8 teacher flags are SUPPRESS.

    ``check_recipe_off_is_bit_identical`` in test_trainer2_recipe.py and
    test_trainer2_ssl.py pins the added keys to recipe/ssl/``kd`` only.
    ``kd_teacher``, ``kd_teacher_preset``, ``kd_grad_ckpt``, and ``kd_amp``
    must not appear on ``parse_args([])`` (or ``--no-ssl-pretrain`` alone).
    """
    from python.train.train_scene import build_parser
    from python.train.trainer2_recipe import RecipeRefused, validate_recipe_args

    hidden = ("kd_teacher", "kd_teacher_preset", "kd_grad_ckpt", "kd_amp")
    off = vars(build_parser().parse_args([]))
    for key in hidden:
        if key in off:
            raise AssertionError(f"recipe-off parse_args([]) must omit {key}, got {off[key]!r}")
    if off.get("kd") is not False:
        raise AssertionError(f"existing --kd default must stay False, got {off.get('kd')!r}")
    ssl_off = vars(build_parser().parse_args(["--no-ssl-pretrain"]))
    for key in hidden:
        if key in ssl_off:
            raise AssertionError(f"--no-ssl-pretrain must still omit {key}")

    # Flags appear only when passed, and --kd under trainer2 still needs a teacher.
    on = build_parser().parse_args(
        [
            "--recipe", "trainer2", "--no-augment",
            "--kd", "--kd-teacher", "/tmp/gvd-teacher-cache",
            "--kd-teacher-preset", "xl", "--kd-grad-ckpt", "--kd-amp",
        ]
    )
    assert on.kd is True
    assert on.kd_teacher == "/tmp/gvd-teacher-cache"
    assert on.kd_teacher_preset == "xl"
    assert on.kd_grad_ckpt is True
    assert on.kd_amp is True
    try:
        validate_recipe_args(build_parser().parse_args(["--recipe", "trainer2", "--no-augment", "--kd"]))
    except (RecipeRefused, distill.DistillError) as exc:
        if "PR 8" not in str(exc):
            raise AssertionError(exc) from exc
    else:
        raise AssertionError("--kd without --kd-teacher must still be refused")


def check_kd_off_bit_identical() -> None:
    import numpy as np

    gt = np.array(1.25, dtype=np.float32)
    teacher_tok = np.ones((1, 64), dtype=np.float32)
    student_tok = np.zeros((1, 64), dtype=np.float32)
    off = distill.kd_total_loss(
        gt_loss=gt,
        student_tokens=student_tok,
        teacher_tokens=teacher_tok,
        kd_on=False,
    )
    if float(off) != float(gt) or off.shape != gt.shape:
        raise AssertionError(f"KD-off must equal the GT loss, got {off} vs {gt}")
    on = distill.kd_total_loss(
        gt_loss=gt,
        student_tokens=student_tok,
        teacher_tokens=teacher_tok,
        kd_on=True,
    )
    if not float(on) > float(gt):
        raise AssertionError("KD-on must add a positive feature term when tokens differ")


def check_teacher_train_vram_est_le_9_5() -> None:
    cap = float(distill.TEACHER_TRAIN_VRAM_CAP_GB)
    if cap != 9.5:
        raise AssertionError(f"train VRAM cap must be 9.5 GB, got {cap}")
    chosen = distill.choose_teacher_config()
    if chosen.get("kind") != "estimate":
        raise AssertionError(f"chosen teacher config must be labeled estimate, got {chosen}")
    est = distill.teacher_config_fits_train_budget(chosen)
    if est.get("kind") != "estimate":
        raise AssertionError("fits-budget result must be labeled estimate")
    if float(est["estimate_gb"]) > cap:
        raise AssertionError(f"chosen config estimate {est['estimate_gb']} GB exceeds {cap}")

    # xl, default batch, no ckpt, no AMP: the estimate must exceed the cap
    # (otherwise this gate is too weak). trainer_2.md ~9.8 GB at batch 3.
    raw_xl = distill.estimate_teacher_train_vram_gb(
        "xl", batch=distill.DEFAULT_TEACHER_BATCH, grad_ckpt=False, amp=False
    )
    if raw_xl.get("kind") != "estimate":
        raise AssertionError("raw xl estimate must be labeled estimate")
    if float(raw_xl["estimate_gb"]) <= cap:
        raise AssertionError(
            f"xl without ckpt/AMP should estimate over {cap} GB, got {raw_xl['estimate_gb']}"
        )
    try:
        distill.teacher_config_fits_train_budget(
            {"preset": "xl", "batch": distill.DEFAULT_TEACHER_BATCH, "grad_ckpt": False, "amp": False}
        )
    except distill.TeacherBudgetError as exc:
        if "estimate" not in str(exc).lower() and "9.5" not in str(exc):
            raise AssertionError(f"budget error should mention the estimate cap, got {exc}") from exc
    else:
        raise AssertionError("xl with no ckpt/AMP must be refused by the 9.5 GB estimate gate")


def check_kd_ab_same_holdout_seed_epochs_cache() -> None:
    frames = ("a:1", "a:2", "b:0")
    cache = hashlib.sha256(b"teacher-cache-v1").hexdigest()
    kd = distill.KdAbRun(
        holdout_frames=frames,
        seed=73,
        epochs=4,
        teacher_cache_hash=cache,
        arm="kd",
        rms_8m=0.40,
        rms_20m=0.80,
        n=10,
    )
    nokd = distill.KdAbRun(
        holdout_frames=frames,
        seed=73,
        epochs=4,
        teacher_cache_hash=cache,
        arm="nokd",
        rms_8m=0.50,
        rms_20m=0.90,
        n=10,
    )
    report = distill.kd_ab_report(kd, nokd, n_seeds=1)
    if report["n"] != 10:
        raise AssertionError(f"report n={report['n']}")
    if abs(float(report["delta_rms_8m"]) - (-0.10)) > 1e-9:
        raise AssertionError(f"delta 8 m {report['delta_rms_8m']}")
    if abs(float(report["delta_rms_20m"]) - (-0.10)) > 1e-9:
        raise AssertionError(f"delta 20 m {report['delta_rms_20m']}")
    if report.get("verdict") != "hint, not win":
        raise AssertionError(f"single seed must be flagged hint, not win; got {report.get('verdict')}")
    if "estimate" in str(report.get("verdict")):
        raise AssertionError("verdict is not a VRAM estimate")

    def _mismatch(field: str, value: object) -> None:
        tweaked = dict(
            holdout_frames=frames,
            seed=73,
            epochs=4,
            teacher_cache_hash=cache,
            arm="nokd",
            rms_8m=0.50,
            rms_20m=0.90,
            n=10,
        )
        tweaked[field] = value
        try:
            distill.kd_ab_report(kd, distill.KdAbRun(**tweaked), n_seeds=1)
        except distill.KdAbMismatch:
            return
        raise AssertionError(f"mismatch in {field} must raise")

    _mismatch("seed", 74)
    _mismatch("epochs", 5)
    _mismatch("teacher_cache_hash", "deadbeef")
    _mismatch("holdout_frames", ("a:1", "a:2"))
    # n is a scored-frame count; a different n is also a mismatch.
    _mismatch("n", 9)


def check_student_live_vram_est_le_4() -> None:
    for name in ("tiny", "small"):
        est = distill.student_live_vram_estimate(name, long_side=640)
        if est.get("kind") != "estimate":
            raise AssertionError(f"{name} live VRAM must be labeled estimate, got {est}")
        if float(est["estimate_gb"]) > 4.0:
            raise AssertionError(f"{name} estimate {est['estimate_gb']} GB exceeds 4 GB")
        distill.require_student_live_vram(name, long_side=640)
    for name in ("medium", "large", "xl"):
        est = distill.student_live_vram_estimate(name, long_side=640)
        if est.get("kind") != "estimate":
            raise AssertionError(f"{name} must still be labeled estimate")
        try:
            distill.require_student_live_vram(name, long_side=640)
        except distill.DistillError:
            pass
        else:
            raise AssertionError(f"{name} must fail the 4 GB live-inference estimate gate")


def check_teacher_frozen() -> None:
    import torch
    from torch import nn

    teacher = nn.Linear(4, 4, bias=True)
    start = teacher.weight.detach().clone()
    distill.freeze_teacher(teacher)
    if not distill.teacher_is_frozen(teacher):
        raise AssertionError("freeze_teacher must clear requires_grad")
    teacher.weight.grad = torch.ones_like(teacher.weight)
    # A caller must not be able to train the teacher through a KD step.
    student = nn.Linear(4, 4, bias=True)
    opt = torch.optim.SGD(list(student.parameters()) + list(teacher.parameters()), lr=0.1)
    x = torch.ones(1, 4)
    loss = ((student(x) - teacher(x).detach()) ** 2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if not torch.equal(teacher.weight.detach(), start):
        raise AssertionError("frozen teacher weights moved")
    if teacher.weight.requires_grad:
        raise AssertionError("teacher requires_grad became True")


def check_kd_deterministic() -> None:
    import numpy as np

    student = np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32)
    teacher = np.array([[0.4, 0.3, 0.2, 0.1]], dtype=np.float32)
    a = float(distill.l_feat(student, teacher))
    b = float(distill.l_feat(student, teacher))
    if a != b:
        raise AssertionError(f"l_feat is not deterministic: {a} vs {b}")
    distill.seed_everything(0)
    x1 = distill.seeded_noise((2, 4), seed=0)
    distill.seed_everything(0)
    x2 = distill.seeded_noise((2, 4), seed=0)
    if not (x1 == x2).all():
        raise AssertionError("seed_everything / seeded_noise must be deterministic")


def check_shape_mismatch_raises() -> None:
    import numpy as np

    student = np.zeros((1, 64), dtype=np.float32)
    teacher = np.zeros((1, 32), dtype=np.float32)
    try:
        distill.l_feat(student, teacher)
    except distill.DistillError as exc:
        if "shape" not in str(exc).lower():
            raise AssertionError(f"expected a shape error, got {exc}") from exc
    else:
        raise AssertionError("token shape mismatch must raise")
    try:
        distill.l_bev(
            np.zeros((1, 2, 2), dtype=np.float32),
            np.zeros((1, 3, 2), dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
        )
    except distill.DistillError:
        pass
    else:
        raise AssertionError("BEV shape mismatch must raise")


_CHECKS = (
    check_teacher_not_on_live_path,
    check_onnx_student_only,
    check_kd_bev_masks_unknown,
    check_kd_cache_train_only,
    check_kd_refused_without_teacher,
    check_recipe_off_omits_kd_teacher_flags,
    check_kd_off_bit_identical,
    check_teacher_train_vram_est_le_9_5,
    check_kd_ab_same_holdout_seed_epochs_cache,
    check_student_live_vram_est_le_4,
    check_teacher_frozen,
    check_kd_deterministic,
    check_shape_mismatch_raises,
)


def main() -> int:
    failed = 0
    for check in _CHECKS:
        try:
            check()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {check.__name__}")
    print(f"{len(_CHECKS) - failed}/{len(_CHECKS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
