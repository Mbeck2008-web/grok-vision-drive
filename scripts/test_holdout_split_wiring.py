#!/usr/bin/env python3
"""``--holdout-clips`` / ``--holdout-buffer-m`` reach every trainer that splits train/eval (spec AC6 + GVD ruling).

Rows come from the real loader (``load_multi_source_rows``) on tiny on-disk recordings, not hand-made dicts.
Clips: ``clip_a`` (x 0..199), ``clip_b`` (x 5000.., far), ``clip_c`` (x 3..202, 3 m beside ``clip_a``).

W1  single-root loader rows carry no clip id: the label comes from the strip root (no ValueError).
W2  ``clip_holdout_plan`` (train_directory plan): whole-clip holdout windows, buffer-dropped clip absent from train.
W3  ``ssl_rows_from_split``: SSL never sees the holdout clip or buffer-dropped rows.
W4  trainer2 recipe / manifest split (``legacy_split_rows``, ``build_recipe_split``): same split; flag off = old split.
W5  ``train_directory(holdout_clips=...)`` trains and evaluates on the clip split; flag off = old split (val n unchanged).
W6  ``train_scene`` exp-distill path forwards holdout_clips / buffer_m / report_dir to the split (stub teacher).
W7  ``train_scene.main`` forwards the flags to train_directory and to the trainer2 recipe split; unknown clips and a
    holdout that leaves no train root exit 2 with a message; the old refusal is gone.
"""
# gvd-ci: requires torch
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from test_epoch_ckpt import N_ROWS, _fixture, _train  # noqa: E402

MAP = "west_coast_usa"
X0 = {"clip_a": 0.0, "clip_b": 5000.0, "clip_c": 3.0}
T0 = {"clip_a": 0.0, "clip_b": 10000.0, "clip_c": 20000.0}


def _make_clip(parent: Path, name: str) -> Path:
    """A tiny trainable recording whose state rows carry ego pos and map, as the collector writes them."""
    root = parent / f"{name}_{MAP}"
    _fixture(root)
    lines = []
    for raw in (root / "state.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        row["ego"] = {"pos": [X0[name] + float(row["i"]), 0.0, 100.0], "speed_mps": 10.0}
        row["map"] = MAP
        row["t"] = float(row["t"]) + T0[name]  # clips are recorded one after another: distinct times (the SSL 4 s purge is by time)
        for cam in row["cams"].values():
            cam["t"] = float(cam["t"]) + T0[name]
        lines.append(json.dumps(row))
    (root / "state.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _clips(tmp: Path, names=("clip_a", "clip_b", "clip_c")) -> dict[str, Path]:
    return {n: _make_clip(tmp, n) for n in names}


def _load(roots, holdout):
    from python.train.strip_sources import load_multi_source_rows

    return load_multi_source_rows(list(roots), holdout_source=holdout)


def _src(rows, root: Path) -> set:
    from python.train.strip_sources import source_key_for

    key = source_key_for(root)
    return {int(r["i"]) for r in rows if r.get("source") == key}


def check_single_root_label_from_root() -> None:
    from python.train.exp_distill import split_tagged_rows

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td), ("clip_a", "clip_b"))
        rows, meta = _load([c["clip_a"]], c["clip_a"])
        assert rows and "source_root" not in rows[0] and "source" not in rows[0] and "clip" not in rows[0], sorted(rows[0])
        train, hold = split_tagged_rows(rows, meta, holdout_blocks=1, holdout_clips=("clip_a",), buffer_m=10.0)
        assert len(hold) == len(rows) and not train, (len(train), len(hold))
        # an unknown clip in a single-root run is still refused, as ValueError naming the clip
        try:
            split_tagged_rows(rows, meta, holdout_blocks=1, holdout_clips=("clip_zzz",), buffer_m=10.0)
        except ValueError as exc:
            assert "clip_zzz" in str(exc)
        else:
            raise AssertionError("unknown clip must raise")
        # the label is derived without mutating the caller's rows
        assert "clip" not in rows[0]
    print("W1 single-root loader rows: clip label from the strip root, all rows eval, unknown clip raises OK")


def check_plan_by_clip() -> None:
    from python.train.holdout_split import clip_holdout_plan

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td))
        roots = [c["clip_a"], c["clip_b"], c["clip_c"]]
        rows, meta = _load(roots, c["clip_a"])
        plan = clip_holdout_plan(rows, 32, 16, ("clip_a",), 10.0, roots=meta["roots"])
        hold = [it for it in plan if it["kind"] == "holdout"]
        train = [it for it in plan if it["kind"] == "train"]
        assert hold and train
        hold_ids = {(r["source"], r["i"]) for it in hold for r in it["rows"]}
        train_src = {r["source"] for it in train for r in it["rows"]}
        from python.train.strip_sources import source_key_for

        assert hold_ids == {(source_key_for(c["clip_a"]), i) for i in _src(rows, c["clip_a"])}, "holdout = all of clip_a"
        assert train_src == {source_key_for(c["clip_b"])}, "clip_c is within 10 m of clip_a and clip_a is held out"
        assert all(it["kind"] in ("train", "holdout") and {"rows", "incoming", "stride", "grad_frames"} <= set(it) for it in plan)
        assert {it["incoming"] for it in hold} == {"reset"}
        # buffer 0: clip_c (3 m away) is no longer dropped
        plan0 = clip_holdout_plan(rows, 32, 16, ("clip_a",), 0.0, roots=meta["roots"])
        assert {r["source"] for it in plan0 if it["kind"] == "train" for r in it["rows"]} == {
            source_key_for(c["clip_b"]), source_key_for(c["clip_c"])}
        # no train rows at all -> refused, not an empty plan
        try:
            clip_holdout_plan(rows, 32, 16, ("clip_a", "clip_b", "clip_c"), 10.0, roots=meta["roots"])
        except ValueError as exc:
            assert "no train" in str(exc).lower(), exc
        else:
            raise AssertionError("a holdout that leaves no train rows must raise")
    print("W2 train_directory plan: whole-clip holdout windows, buffer-dropped clip absent from train, empty train refused OK")


def check_ssl_rows() -> None:
    from python.train.exp_ssl import ssl_rows_from_split
    from python.train.strip_sources import source_key_for

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td))
        rows, meta = _load([c["clip_a"], c["clip_b"], c["clip_c"]], c["clip_a"])
        old = ssl_rows_from_split(rows, meta, holdout_blocks=1)
        assert {r["source"] for r in old} >= {source_key_for(c["clip_a"])}, "old split pretrains on the prefix of the holdout clip"
        got = ssl_rows_from_split(rows, meta, holdout_blocks=1, holdout_clips=("clip_a",), buffer_m=10.0)
        assert got and {r["source"] for r in got} == {source_key_for(c["clip_b"])}, {r["source"] for r in got}
    print("W3 SSL rows: flag off pretrains on the old train rows; flag on never sees clip_a / buffer-dropped clip_c OK")


def check_recipe_split() -> None:
    import python.train.trainer2_recipe as rec
    from python.train.strip_sources import source_key_for

    with tempfile.TemporaryDirectory() as td:
        c = _clips(Path(td))
        roots = (c["clip_a"], c["clip_b"], c["clip_c"])
        ka, kb = source_key_for(c["clip_a"]), source_key_for(c["clip_b"])
        old_tr, old_ho = rec.legacy_split_rows(roots, c["clip_a"], holdout_blocks=1)
        off_tr, off_ho = rec.legacy_split_rows(roots, c["clip_a"], holdout_blocks=1, holdout_clips=None)
        assert [(r["source"], r["i"]) for r in old_tr] == [(r["source"], r["i"]) for r in off_tr]
        assert [(r["source"], r["i"]) for r in old_ho] == [(r["source"], r["i"]) for r in off_ho]
        assert any(r["source"] == ka for r in old_tr), "old split: prefix of the holdout clip trains"
        tr, ho = rec.legacy_split_rows(roots, c["clip_a"], holdout_blocks=1, holdout_clips=("clip_a",), buffer_m=10.0)
        assert {r["source"] for r in ho} == {ka} and len(ho) == N_ROWS
        assert tr and {r["source"] for r in tr} == {kb}, {r["source"] for r in tr}
        man = rec.build_recipe_split(roots, c["clip_a"], holdout_blocks=1, holdout_clips=("clip_a",), buffer_m=10.0)
        assert {k[0] for k in man["holdout"]} == {ka} and {k[0] for k in man["train"]} <= {kb} and man["train"], man.keys()
    print("W4 trainer2 recipe/manifest split: flag off identical to old; flag on = clip_a eval, clip_b train OK")


def _val_n(status: Path) -> int:
    vals = [json.loads(line) for line in (status / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("kind") == "val"]
    assert vals, "no val record"
    return int(vals[0]["n"])


def check_train_directory() -> None:
    import torch

    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c = _clips(tmp, ("clip_a", "clip_b"))
        roots = (c["clip_a"], c["clip_b"])

        def run(name: str, **kw):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                _train(c["clip_a"], roots=roots, holdout_source=c["clip_a"], status_root=tmp / name,
                       exact_epochs=1, **kw)
            return out.getvalue()

        off = run("off")
        n_off = _val_n(tmp / "off")
        assert n_off < N_ROWS // 2, n_off  # old split: the tail block of clip_a
        on = run("on", holdout_clips=("clip_b",), holdout_buffer_m=10.0)
        n_on = _val_n(tmp / "on")
        assert n_on == N_ROWS, (n_on, N_ROWS)  # whole clip_b is the holdout
        assert f"holdout: rows={N_ROWS} " in on, [ln for ln in on.splitlines() if "holdout" in ln][:3]
        try:
            run("cells", holdout_clips=("clip_b",), holdout_cells=True)
        except SystemExit as exc:
            assert exc.code not in (0, None)
        else:
            raise AssertionError("--holdout-clips with --holdout-cells must refuse")
        try:
            run("all", holdout_clips=("clip_a", "clip_b"))
        except (SystemExit, ValueError) as exc:
            assert "train" in str(exc).lower() or getattr(exc, "code", 0) not in (0, None), exc
        else:
            raise AssertionError("a holdout with no train rows must refuse")
    print(f"W5 train_directory: flag off val n={n_off} (old tail block); flag on val n={n_on} (whole clip_b); "
          "cells conflict and empty train refused OK")


class _StubTeacher:
    token_dim = 64

    def encode(self, row):
        return np.full(64, float(row["i"]), dtype=np.float32)

    def target(self, row):
        from python.debug.lane_targets import LANE_GT_DIM

        return np.full(LANE_GT_DIM, float(row["i"]) * 0.01, dtype=np.float32)


def _run_main(argv: list[str]) -> tuple[int | None, str]:
    from python.train import train_scene as T

    out = io.StringIO()
    code: int | None = None
    try:
        with contextlib.redirect_stdout(out):
            T.main(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) or exc.code is None else 1
    return code, out.getvalue()


def check_main_exp_distill_forwarding() -> None:
    import python.train.exp_distill as D

    real_split, real_load = D.split_tagged_rows, D.load_teacher
    seen: list[dict] = []

    def spy(rows, meta=None, **kw):
        seen.append(dict(kw))
        return real_split(rows, meta, **kw)

    D.split_tagged_rows, D.load_teacher = spy, lambda path: _StubTeacher()
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            c = _clips(tmp, ("clip_a", "clip_b", "clip_c"))
            strips = ",".join(str(c[k]) for k in ("clip_a", "clip_b", "clip_c"))
            base = ["--strips", strips, "--exp-distill-feats", "--exp-distill-teacher", "stub.json", "--epochs", "1"]
            cache = tmp / "feats"
            code, out = _run_main(base + ["--exp-distill-cache", str(cache), "--holdout-clips", "clip_a",
                                          "--holdout-buffer-m", "7.5"])
            assert code in (None, 0), (code, out[-800:])
            assert len(seen) == 1, seen
            kw = seen[0]
            assert tuple(kw["holdout_clips"]) == ("clip_a",) and kw["buffer_m"] == 7.5, kw
            assert str(kw["report_dir"]) == str(cache), kw
            assert (cache / "holdout_split_report.json").is_file() and (cache / "holdout_split.json").is_file()
            rep = json.loads((cache / "holdout_split_report.json").read_text(encoding="utf-8"))
            assert rep["buffer_m"] == 7.5 and rep["holdout_clips"] == ["clip_a"] and rep["eval"] == N_ROWS, rep
            seen.clear()
            cache2 = tmp / "feats_off"
            code, out = _run_main(base + ["--exp-distill-cache", str(cache2)])
            assert code in (None, 0), (code, out[-800:])
            kw = seen[0]
            assert kw.get("holdout_clips") is None and kw.get("report_dir") is None, kw
            assert not (cache2 / "holdout_split_report.json").exists()
    finally:
        D.split_tagged_rows, D.load_teacher = real_split, real_load
    print("W6 exp-distill (stub teacher): holdout_clips, buffer_m, report_dir forwarded + report written; flag off forwards None OK")


class _Stop(Exception):
    pass


def check_main_forwarding_and_refusals() -> None:
    from python.train import train_scene as T
    import python.train.trainer2_recipe as R

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        c = _clips(tmp, ("clip_a", "clip_b"))
        strips = f"{c['clip_a']},{c['clip_b']}"
        # unknown clip: exit 2 naming it (not a traceback), on the main trainer path
        code, out = _run_main(["--strips", strips, "--holdout-clips", "clip_zzz"])
        assert code == 2 and "clip_zzz" in out, (code, out[-400:])
        # the holdout leaves no train root (also: single root, the whole recording is the holdout)
        code, out = _run_main(["--strips", strips, "--holdout-clips", "clip_a,clip_b"])
        assert code == 2 and "no train" in out.lower(), (code, out[-400:])
        code, out = _run_main(["--strips", str(c["clip_a"]), "--holdout-clips", "clip_a"])
        assert code == 2 and "no train" in out.lower(), (code, out[-400:])
        assert "only wired into" not in out, "the old refusal is gone"

        # main -> train_directory
        got: dict = {}
        real_td = T.train_directory

        def fake_td(root, **kw):
            got.update(kw)
            return {"strips": 2, "windows": 0, "supervised": 0, "steps_per_epoch": 0, "precision": "fp32", "device": "cpu",
                    "batch": 1, "recommended": True, "export": None}

        T.train_directory = fake_td
        try:
            code, out = _run_main(["--strips", strips, "--holdout-clips", "clip_b", "--holdout-buffer-m", "6.5",
                                   "--no-ssl-pretrain", "--epochs", "1"])
            assert code in (None, 0), (code, out[-600:])
            assert tuple(got["holdout_clips"]) == ("clip_b",) and got["holdout_buffer_m"] == 6.5, {
                k: v for k, v in got.items() if "holdout" in k}
            got.clear()
            code, out = _run_main(["--strips", strips, "--no-ssl-pretrain", "--epochs", "1"])
            assert code in (None, 0), (code, out[-600:])
            assert not got.get("holdout_clips") and got["holdout_buffer_m"] == 10.0, {k: v for k, v in got.items() if "holdout" in k}
        finally:
            T.train_directory = real_td

        # main -> trainer2 recipe split + manifest
        real_split, real_man = R.legacy_split_rows, R.ensure_recipe_manifest
        seen: dict = {}

        def spy_split(*a, **kw):
            seen["split"] = kw
            raise _Stop

        R.legacy_split_rows = spy_split
        try:
            try:
                _run_main(["--strips", strips, "--recipe", "trainer2", "--stage", "1", "--no-augment", "--ckpt-dir", str(tmp / "ck"),
                           "--holdout-clips", "clip_b", "--holdout-buffer-m", "6.5"])
            except _Stop:
                pass
            else:
                raise AssertionError("the recipe path never reached legacy_split_rows")
        finally:
            R.legacy_split_rows = real_split
        kw = seen["split"]
        assert tuple(kw["holdout_clips"]) == ("clip_b",) and kw["buffer_m"] == 6.5, kw
        seen.clear()

        def spy_man(*a, **kw):
            seen["manifest"] = kw
            raise _Stop

        R.ensure_recipe_manifest = spy_man
        try:
            try:
                _run_main(["--strips", strips, "--recipe", "trainer2", "--stage", "1", "--no-augment", "--ckpt-dir", str(tmp / "ck2"),
                           "--holdout-clips", "clip_b", "--holdout-buffer-m", "6.5"])
            except _Stop:
                pass
            else:
                raise AssertionError("the recipe path never reached ensure_recipe_manifest")
        finally:
            R.ensure_recipe_manifest = real_man
        kw = seen["manifest"]
        assert tuple(kw["holdout_clips"]) == ("clip_b",) and kw["buffer_m"] == 6.5, kw
    print("W7 main: flags reach train_directory and the trainer2 recipe split + manifest; unknown clip / no train root exit 2; "
          "flag off forwards nothing OK")


CHECKS = [
    check_single_root_label_from_root,
    check_plan_by_clip,
    check_ssl_rows,
    check_recipe_split,
    check_train_directory,
    check_main_exp_distill_forwarding,
    check_main_forwarding_and_refusals,
]


def main() -> None:
    failed = 0
    for c in CHECKS:
        try:
            c()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {c.__name__}: {type(exc).__name__}: {str(exc)[:300]}")
    print(f"test_holdout_split_wiring: {len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()


# Pytest entrypoints
def test_single_root_label_from_root() -> None:
    check_single_root_label_from_root()


def test_plan_by_clip() -> None:
    check_plan_by_clip()


def test_ssl_rows() -> None:
    check_ssl_rows()


def test_recipe_split() -> None:
    check_recipe_split()


def test_train_directory() -> None:
    check_train_directory()


def test_main_exp_distill_forwarding() -> None:
    check_main_exp_distill_forwarding()


def test_main_forwarding_and_refusals() -> None:
    check_main_forwarding_and_refusals()
