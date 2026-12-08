#!/usr/bin/env python3
"""Split provenance across pause / resume (Skeptic r1 on d52d694, Fix 1).

A pause file or epoch checkpoint trained under one holdout split must not be resumed under another one: weights that
saw the holdout clip's prefix would then be scored as a "whole-clip holdout" run.

R1  the pause file and every epoch checkpoint record ``holdout_clips`` + ``holdout_buffer_m`` (flag on and flag off).
R2  a resume whose flags differ from the saved ones is refused: exit 2, message names both, nothing written.
R3  a matching resume proceeds (same clips and buffer; flag off after flag off).
R4  an old pause file / epoch checkpoint without the fields + flag off resumes as before (missing = "" / 10.0).
R5  the refusal rule itself (unit level), including buffer mismatches.
"""
# gvd-ci: requires torch
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import test_exact_epochs as E  # noqa: E402
from test_holdout_split_wiring import _clips  # noqa: E402  (tiny recordings with ego pos + map, via the fixture writer)


def _args(saved, holdout: str, buffer_m: float = 10.0) -> list[str]:
    out = ["--holdout-clips", holdout] if holdout else []
    return out + ["--holdout-buffer-m", str(buffer_m)]


def _cli(strips: Path, *roots: Path, ckpt: Path, pause: Path, holdout: str = "", buffer_m: float = 10.0) -> list[str]:
    all_roots = ",".join(str(r) for r in roots)
    return [
        "--strips", all_roots, "--cams", "main", "--heads", "lane_gt", "--lr", str(E.FLAT_LR),
        "--no-panel", "--autostart", "--workers", "0", "--min-valid", "0", "--holdout-blocks", "1",
        "--exact-epochs", "2", "--no-ssl-pretrain", "--ckpt-dir", str(ckpt), "--pause-dir", str(pause),
        *_args(None, holdout, buffer_m),
    ]


def _tmp() -> Path:
    """A temp dir whose clips live in ``<tmp>/data``; pause / ckpt folders sit in ``<tmp>/run`` (a pause dir under the
    data root is refused by train_scene)."""
    p = Path(tempfile.mkdtemp())
    (p / "data").mkdir()
    return p


def _pause(strips_cli: list[str]) -> None:
    with E._pause_in_epoch(1) as (view, state):
        _patch_view(view)
        code, text = E._main_code(strips_cli)
    assert state["fired"], text[-2000:]


_VIEW = {}


def _patch_view(view) -> None:
    """Make ``main`` use this panel view (it builds its own otherwise)."""
    from python.train import train_scene

    _VIEW["view"] = view
    train_scene.TrainWindow = lambda *a, **k: view  # noqa: E731


def _restore_view() -> None:
    from python.train import train_scene
    from python.train.status_window import TrainWindow

    train_scene.TrainWindow = TrainWindow


def _epoch_metas(ck: Path) -> list[dict]:
    return [c["meta"] for c in E._ckpts(ck)]


def _load_pause(strips: Path, pause: Path):
    from python.train.checkpoint import load_checkpoint

    return load_checkpoint(strips, pause_dir=pause)


def _listing(base: Path) -> dict:
    return E._listing(base)


def check_meta_records_split() -> None:
    base = _tmp()
    c = _clips(base / "data", ("clip_a", "clip_b"))
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "on/ck", pause=base / "on/pause", holdout="clip_b", buffer_m=7.5))
    saved = _load_pause(c["clip_a"], base / "on/pause")
    assert saved is not None
    assert saved.get("holdout_clips") == "clip_b" and saved.get("holdout_buffer_m") == 7.5, {
        k: v for k, v in saved.items() if "holdout" in k}
    metas = _epoch_metas(base / "on/ck")
    assert metas and all(m.get("holdout_clips") == "clip_b" and m.get("holdout_buffer_m") == 7.5 for m in metas), metas
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "off/ck", pause=base / "off/pause"))
    saved = _load_pause(c["clip_a"], base / "off/pause")
    assert saved.get("holdout_clips") == "" and saved.get("holdout_buffer_m") == 10.0, {k: v for k, v in saved.items() if "holdout" in k}
    metas = _epoch_metas(base / "off/ck")
    assert metas and all(m.get("holdout_clips") == "" and m.get("holdout_buffer_m") == 10.0 for m in metas), metas
    _restore_view()
    print("R1 pause file + epoch checkpoints record holdout_clips / holdout_buffer_m (on: clip_b 7.5, off: '' 10.0) OK")


def check_resume_mismatch_exit2() -> None:
    base = _tmp()
    c = _clips(base / "data", ("clip_a", "clip_b"))
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "old/ck", pause=base / "old/pause"))  # flag off
    cases = {
        "flag off -> --holdout-clips clip_b": dict(holdout="clip_b"),
        "flag off -> --holdout-clips clip_a": dict(holdout="clip_a"),
    }
    for label, kw in cases.items():
        before = _listing(base)
        code, text = E._main_code(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "old/ck", pause=base / "old/pause", **kw))
        after = _listing(base)
        assert code == 2, (label, code, text[-1500:])
        assert "holdout" in text and "paused run" in text, (label, text[-1500:])
        assert before == after, (label, set(after) ^ set(before))
        print(f"R2 resume refused ({label}): exit 2, nothing written OK")
    _restore_view()


def check_resume_mismatch_reverse_and_buffer() -> None:
    base = _tmp()
    c = _clips(base / "data", ("clip_a", "clip_b"))
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "on/ck", pause=base / "on/pause", holdout="clip_b", buffer_m=10.0))
    cases = {
        "clip_b -> flag off": dict(),
        "clip_b -> clip_b, buffer 5": dict(holdout="clip_b", buffer_m=5.0),
        "clip_b -> clip_a": dict(holdout="clip_a"),
    }
    for label, kw in cases.items():
        before = _listing(base)
        code, text = E._main_code(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "on/ck", pause=base / "on/pause", **kw))
        after = _listing(base)
        assert code == 2, (label, code, text[-1500:])
        assert "holdout" in text and "paused run" in text, (label, text[-1500:])
        assert before == after, (label, set(after) ^ set(before))
        print(f"R2 resume refused ({label}): exit 2, nothing written OK")
    _restore_view()


def check_matching_resume_proceeds() -> None:
    base = _tmp()
    c = _clips(base / "data", ("clip_a", "clip_b"))
    for name, kw in (("on", dict(holdout="clip_b", buffer_m=7.5)), ("off", dict())):
        _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / f"{name}/ck", pause=base / f"{name}/pause", **kw))
        code, text = E._main_code(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / f"{name}/ck", pause=base / f"{name}/pause", **kw))
        assert code in (None, 0), (name, code, text[-1500:])
        assert "paused run" not in text, text[-500:]
        eps = [m["epoch"] for m in _epoch_metas(base / f"{name}/ck")]
        assert 1 in eps, (name, eps)  # resumed into epoch 1
        assert _load_pause(c["clip_a"], base / f"{name}/pause") is None, "finished run kept its pause file"
        print(f"R3 matching resume ({name}, {kw or 'flag off'}) proceeds and finishes OK")
    _restore_view()


def check_old_pause_without_fields_flag_off() -> None:
    from python.train.checkpoint import save_checkpoint

    base = _tmp()
    c = _clips(base / "data", ("clip_a", "clip_b"))
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "old/ck", pause=base / "old/pause"))
    saved = dict(_load_pause(c["clip_a"], base / "old/pause"))
    saved.pop("holdout_clips", None)
    saved.pop("holdout_buffer_m", None)
    save_checkpoint(c["clip_a"], saved, pause_dir=base / "old/pause")
    assert "holdout_clips" not in _load_pause(c["clip_a"], base / "old/pause")
    # flag off resumes
    code, text = E._main_code(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "old/ck", pause=base / "old/pause"))
    assert code in (None, 0) and "paused run" not in text, (code, text[-1500:])
    assert 1 in [m["epoch"] for m in _epoch_metas(base / "old/ck")]
    print("R4 old pause file without the fields + flag off resumes as before OK")

    # same old file, flag on -> refused
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "o2/ck", pause=base / "o2/pause"))
    saved = dict(_load_pause(c["clip_a"], base / "o2/pause"))
    saved.pop("holdout_clips", None)
    saved.pop("holdout_buffer_m", None)
    save_checkpoint(c["clip_a"], saved, pause_dir=base / "o2/pause")
    code, text = E._main_code(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "o2/ck", pause=base / "o2/pause", holdout="clip_b"))
    assert code == 2 and "paused run" in text, (code, text[-1500:])
    print("R4 old pause file without the fields + --holdout-clips refused: exit 2 OK")
    _restore_view()


def check_rule_unit() -> None:
    from python.train.checkpoint import holdout_split_resume_refusal as f

    assert f(None, "", 10.0) is None
    assert f(None, "clip_b", 10.0) is None  # nothing paused: fresh run
    assert f({}, "", 10.0) is None  # old pause file, flag off
    assert f({"holdout_clips": "", "holdout_buffer_m": 10.0}, "", 10.0) is None
    assert f({"holdout_clips": "clip_b", "holdout_buffer_m": 7.5}, "clip_b", 7.5) is None
    assert f({"holdout_clips": "clip_b,clip_a", "holdout_buffer_m": 10.0}, "clip_a,clip_b", 10.0) is None  # order does not matter
    assert f({}, "clip_b", 10.0) is not None
    assert f({"holdout_clips": "clip_b"}, "", 10.0) is not None
    assert f({"holdout_clips": "clip_b", "holdout_buffer_m": 10.0}, "clip_b", 5.0) is not None
    # flag off on both sides: the buffer is not read by the old split, so a buffer value alone is not a split change
    assert f({}, "", 5.0) is None
    assert f({"holdout_buffer_m": 5.0}, "", 10.0) is None
    print("R5 refusal rule: old file = flag off ('' / 10.0), order-free clip list, buffer compared OK")


CHECKS = [
    check_meta_records_split,
    check_resume_mismatch_exit2,
    check_resume_mismatch_reverse_and_buffer,
    check_matching_resume_proceeds,
    check_old_pause_without_fields_flag_off,
    check_rule_unit,
]


def main() -> None:
    failed = 0
    for c in CHECKS:
        try:
            c()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {c.__name__}: {type(exc).__name__}: {str(exc)[:300]}")
    _restore_view()
    print(f"test_holdout_split_resume: {len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()


for _name in [c.__name__ for c in CHECKS]:
    pass


def test_meta_records_split() -> None:
    check_meta_records_split()


def test_resume_mismatch_exit2() -> None:
    check_resume_mismatch_exit2()


def test_resume_mismatch_reverse_and_buffer() -> None:
    check_resume_mismatch_reverse_and_buffer()


def test_matching_resume_proceeds() -> None:
    check_matching_resume_proceeds()


def test_old_pause_without_fields_flag_off() -> None:
    check_old_pause_without_fields_flag_off()


def test_rule_unit() -> None:
    check_rule_unit()
