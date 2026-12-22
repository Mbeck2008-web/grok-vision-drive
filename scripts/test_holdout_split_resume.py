#!/usr/bin/env python3
"""Split provenance across pause / resume (Skeptic r1 on d52d694, Fix 1).

A pause file or epoch checkpoint trained under one holdout split must not be resumed under another one: weights that
saw the holdout clip's prefix would then be scored as a "whole-clip holdout" run.

R1  the pause file and every epoch checkpoint record ``holdout_clips`` + ``holdout_buffer_m`` (flag on and flag off).
R2  a resume whose flags differ from the saved ones is refused: exit 2, message names both, nothing written.
R3  a matching resume proceeds (same clips and buffer; flag off after flag off).
R4  an old pause file / epoch checkpoint without the fields + flag off resumes as before (missing = "" / 10.0).
R5  the refusal rule itself (unit level), including buffer mismatches.

Skeptic ruling 15:16 CT on 2ad5923 (Minor): the two resume guards sit in series (``main`` before dispatch, and
``train_directory`` before resume) and call the same ``holdout_split_resume_refusal``, so they mask each other and
mutants G1 / G2 / G17 survive. Both guards are kept; each is pinned on its own:
R6  ``train_directory`` guard alone (main's guard stubbed): exit 2 + refuse text from ``train_directory``  [G2, G17].
R7  ``main`` guard alone (the train_directory-side guard stubbed): exit 2 + refuse text, before any dispatch  [G1].
"""
# gvd-ci: requires torch
from __future__ import annotations

import contextlib
import inspect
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
        # split provenance does not depend on model size; micro keeps the 4+ CPU training runs fast
        # (the default small preset is 8.39M params since the preset scale-up and blew the 300 s CI timeout).
        "--model-size", "micro",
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


# --- R6 / R7: pin each of the two resume guards on its own (Skeptic ruling on 2ad5923) -----------------------

_DISPATCH = (("python.train.train_scene", "train_directory"), ("python.train.train_scene", "_run_trainer2_recipe"),
             ("python.train.train_scene", "_default_ssl_stage"), ("python.train.exp_ssl", "ssl_plan"))


@contextlib.contextmanager
def _guard_stubbed_for(caller: str, log: list):
    """Replace ``python.train.checkpoint.holdout_split_resume_refusal`` with a wrapper that returns None (no refusal)
    only when its direct caller is ``caller``, and runs the real rule for every other caller. Both guards import the
    function from the checkpoint module at call time, so this reaches them; the caller's name picks which guard is
    stubbed. ``log`` records (caller, saved-is-not-None, result) per call."""
    import python.train.checkpoint as ckpt

    real = ckpt.holdout_split_resume_refusal

    def selective(saved, holdout_clips, holdout_buffer_m=10.0):
        name = inspect.currentframe().f_back.f_code.co_name
        out = None if name == caller else real(saved, holdout_clips, holdout_buffer_m)
        log.append((name, saved is not None, out))
        return out

    ckpt.holdout_split_resume_refusal = selective
    try:
        yield
    finally:
        ckpt.holdout_split_resume_refusal = real


@contextlib.contextmanager
def _dispatch_spy(log: list):
    """Record calls from ``main`` into the stage functions that come after its resume guard."""
    import importlib

    saved = {key: getattr(importlib.import_module(key[0]), key[1]) for key in _DISPATCH}

    def wrap(n, f):
        def spy(*a, **k):
            log.append(n)
            return f(*a, **k)
        return spy

    for key, f in saved.items():
        setattr(importlib.import_module(key[0]), key[1], wrap(key[1], f))
    try:
        yield
    finally:
        for key, f in saved.items():
            setattr(importlib.import_module(key[0]), key[1], f)


def _paused_flag_off(base: Path):
    """Two clips; a pause file written flag off (saved holdout_clips '' / buffer 10.0) in ``base/run/pause``."""
    c = _clips(base / "data", ("clip_a", "clip_b"))
    _pause(_cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "run/ck", pause=base / "run/pause"))
    saved = _load_pause(c["clip_a"], base / "run/pause")
    assert saved is not None and saved.get("holdout_clips", "") == "", saved
    return c


def _resume_clip_b(c, base: Path) -> list[str]:
    return _cli(c["clip_a"], c["clip_a"], c["clip_b"], ckpt=base / "run/ck", pause=base / "run/pause", holdout="clip_b")


def check_train_directory_guard_alone() -> None:
    """R6 [G2, G17]: main's guard is stubbed, so only train_directory's guard can refuse the mismatched resume."""
    base = _tmp()
    c = _paused_flag_off(base)
    calls: list = []
    dispatch: list = []
    before = _listing(base)
    with _guard_stubbed_for("main", calls), _dispatch_spy(dispatch):
        code, text = E._main_code(_resume_clip_b(c, base))
    after = _listing(base)
    _restore_view()
    # control: main did not refuse, it dispatched into train_directory (so the refusal below is train_directory's)
    assert "train_directory" in dispatch, (dispatch, calls, text[-1500:])
    assert code == 2, (code, dispatch, calls, text[-1500:])
    assert "does not match the paused run" in text and "--holdout-clips clip_b" in text, text[-1500:]
    assert before == after, set(after) ^ set(before)
    print("R6 train_directory guard alone (main guard stubbed): dispatched, train_directory refused: exit 2, "
          "refuse text, nothing written OK")


def check_main_guard_alone_before_dispatch() -> None:
    """R7 [G1]: the train_directory-side guard is stubbed, so only main's guard can refuse; it must do so before
    any dispatch."""
    base = _tmp()
    c = _paused_flag_off(base)
    calls: list = []
    dispatch: list = []
    before = _listing(base)
    with _guard_stubbed_for("train_directory", calls), _dispatch_spy(dispatch):
        code, text = E._main_code(_resume_clip_b(c, base))
    after = _listing(base)
    _restore_view()
    assert code == 2, (code, calls, dispatch, text[-1500:])
    assert "does not match the paused run" in text and "--holdout-clips clip_b" in text, text[-1500:]
    assert not dispatch, (dispatch, text[-1500:])
    assert "no panel" not in text and "ssl-pretrain" not in text, text[-1500:]
    assert before == after, set(after) ^ set(before)
    print("R7 main guard alone (train_directory guard stubbed): exit 2, refuse text, no dispatch "
          "(train_directory / recipe / SSL not called), nothing written OK")


CHECKS = [
    check_meta_records_split,
    check_resume_mismatch_exit2,
    check_resume_mismatch_reverse_and_buffer,
    check_matching_resume_proceeds,
    check_old_pause_without_fields_flag_off,
    check_rule_unit,
    check_train_directory_guard_alone,
    check_main_guard_alone_before_dispatch,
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


def test_train_directory_guard_alone() -> None:
    check_train_directory_guard_alone()


def test_main_guard_alone_before_dispatch() -> None:
    check_main_guard_alone_before_dispatch()
