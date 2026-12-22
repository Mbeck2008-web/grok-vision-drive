#!/usr/bin/env python3
"""``--ensure-cache`` and the resume fallback to the latest arch-matching epoch checkpoint.

Cache (``python/train/frame_cache.py::ensure_frame_cache``, ``--ensure-cache DIR``):
* DIR missing: the cache is built into a temp folder beside it and renamed in one step; DIR never
  exists half-built, and a failed build leaves no DIR and no temp folder.
* DIR holds a valid cache: reused. No frame is decoded and no file's bytes or mtime change.
* DIR holds a partial, torn, stale, or mismatched cache: refused (exit 2 on the CLI), and nothing
  in DIR changes. It is never rewritten in place.

Resume (``python/train/epoch_ckpt.py::select_resume_ckpt`` and ``train_directory(resume=True)``):
* the pause file is missing or corrupt: continue from the newest ``ckpt_ep*_step*.npz`` whose arch
  matches the net, ordered by (epoch, step) as numbers (ep10 above ep9);
* a checkpoint of another arch, one that does not load, or one written for other strips is skipped;
* none left: start fresh at step 0 with a log line saying so.

Every check runs even after one fails, so a run on an older tree lists all that fail.
"""
# gvd-ci: requires torch
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from python.debug.lane_targets import LANE_GT_DIM  # noqa: E402

N_ROWS = 60  # the training fixture: 1 epoch is a few dozen CPU steps


# ----------------------------------------------------------------------------- fixtures
def _png(colour: tuple[int, int, int]) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", np.full((32, 40, 3), colour, dtype=np.uint8))
    assert ok
    return buf.tobytes()


def _recording(root: Path, n: int, session: str, colour: tuple[int, int, int]) -> None:
    cam = root / "raw" / "main"
    cam.mkdir(parents=True)
    blob = _png(colour)
    lines = []
    for i in range(n):
        (cam / f"{i:06d}.png").write_bytes(blob)
        lines.append({"i": i, "t": float(i), "dt_s": None if i == 0 else 1.0, "session": session,
                      "cams": {"main": {"file": f"raw/main/{i:06d}.png"}}})
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in lines) + "\n", encoding="utf-8")


def _two_roots(base: Path) -> tuple[Path, Path]:
    a, b = base / "data" / "rec_a", base / "data" / "rec_b"
    _recording(a, 5, "s1", (12, 24, 36))
    _recording(b, 4, "s2", (90, 60, 30))
    return a, b


def _lane(index: int) -> list[float]:
    center = 0.6 * math.sin(index / 9.0)
    values: list[float] = []
    for _ in range(4):
        values += [center, center - 1.8, center + 1.8]
    return values + [0.0, 1.0]


def _train_fixture(root: Path) -> None:
    import cv2

    cam = root / "raw" / "main"
    cam.mkdir(parents=True)
    rng = np.random.default_rng(0)
    state_lines, gt_lines = [], []
    for index in range(N_ROWS):
        frame = (rng.random((48, 64, 3)) * 160 + 40).astype(np.uint8)
        col = int(32 + 20 * math.sin(index / 9.0))
        frame[:, max(0, col - 2): col + 2, :] = 250
        ok, buf = cv2.imencode(".png", frame)
        assert ok
        (cam / f"{index:06d}.png").write_bytes(buf.tobytes())
        state_lines.append({"i": index, "t": float(index) * 0.1, "dt_s": None if index == 0 else 0.1,
                            "segment": "west_coast_usa#0",
                            "cams": {"main": {"file": f"raw/main/{index:06d}.png", "t": float(index) * 0.1}},
                            "wheel": {"steer": 0.1}, "pedals": {"throttle": 0.2, "brake": 0.0}})
        tech = {"lane_gt": _lane(index), "lane_gt_valid": [1.0] * LANE_GT_DIM, "speed_mps": 10.0}
        gt_lines.append({"i": index, "t": float(index) * 0.1, "tech": tech})
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in state_lines) + "\n", encoding="utf-8")
    (root / "gt.jsonl").write_text("\n".join(json.dumps(r) for r in gt_lines) + "\n", encoding="utf-8")


def _snapshot(folder: Path) -> dict[str, tuple[str, int]]:
    """name -> (sha256, mtime_ns) of every file under ``folder``."""
    out = {}
    for item in sorted(folder.rglob("*")):
        if item.is_file():
            out[str(item.relative_to(folder))] = (hashlib.sha256(item.read_bytes()).hexdigest(), item.stat().st_mtime_ns)
    return out


@contextlib.contextmanager
def _count_decodes():
    from python.train import frame_cache as fc

    seen = {"n": 0}
    old = fc._read_cam

    def counted(root, cam, index):
        seen["n"] += 1
        return old(root, cam, index)

    fc._read_cam = counted
    try:
        yield seen
    finally:
        fc._read_cam = old


def _siblings(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.parent.iterdir())


# ----------------------------------------------------------------------------- cache checks
def check_cache_missing_is_built() -> None:
    from python.train.frame_cache import CACHE_FORMAT_MULTI, FrameCache, ensure_frame_cache

    with tempfile.TemporaryDirectory() as tmp:
        a, b = _two_roots(Path(tmp))
        dest = Path(tmp) / "cache"
        seen_during: list[bool] = []
        with _count_decodes() as decodes:
            path, action = ensure_frame_cache((a, b), dest, ("main",), progress=lambda _n: seen_during.append(dest.exists()))
        assert action == "built" and path == dest, (action, path)
        assert decodes["n"] == 9, decodes  # 5 + 4 frames, one camera
        assert seen_during and not any(seen_during), "dest must not exist while the build is in progress"
        cache = FrameCache(dest)
        assert not cache.stale and cache.format == CACHE_FORMAT_MULTI, (cache.stale, cache.format)
        assert (dest / "manifest.sha256").is_file()
        assert _siblings(dest) == ["cache", "data"], _siblings(dest)  # the temp folder is gone
    print("cache missing -> built (format-3, renamed in one step, no temp left) OK")


def check_valid_cache_is_reused() -> None:
    from python.train.frame_cache import ensure_frame_cache

    with tempfile.TemporaryDirectory() as tmp:
        a, b = _two_roots(Path(tmp))
        dest = Path(tmp) / "cache"
        ensure_frame_cache((a, b), dest, ("main",))
        before = _snapshot(dest)
        with _count_decodes() as decodes:
            path, action = ensure_frame_cache((a, b), dest, ("main",))
        assert action == "reused" and path == dest, action
        assert decodes["n"] == 0, f"a valid cache must not decode again ({decodes['n']} frames decoded)"
        assert _snapshot(dest) == before, "a reused cache changed on disk (hash or mtime)"
        assert _siblings(dest) == ["cache", "data"], _siblings(dest)
    print("valid cache -> reused: 0 frames decoded, every file's sha256 and mtime unchanged OK")


def check_bad_cache_is_not_overwritten() -> None:
    from python.train.frame_cache import CacheEnsureError, ensure_frame_cache

    def cases(good: Path, other_root: Path):
        def no_manifest(d):  # a build killed before the manifest was written (old in-place layout)
            (d / "manifest.json").unlink()

        def torn_manifest(d):
            (d / "manifest.json").write_text('{"format": "gvd-frame', encoding="utf-8")

        def bad_sha(d):
            (d / "manifest.sha256").write_text("0" * 64 + "  manifest.json\n", encoding="utf-8")

        def chunk_gone(d):
            next(d.glob("*.npy")).unlink()

        def old_format(d):
            data = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
            data["format"] = "gvd-frame-cache-1"
            (d / "manifest.json").write_text(json.dumps(data), encoding="utf-8")

        return {"no manifest": no_manifest, "torn manifest": torn_manifest, "sha mismatch": bad_sha,
                "chunk missing": chunk_gone, "old format": old_format}

    with tempfile.TemporaryDirectory() as tmp:
        a, b = _two_roots(Path(tmp))
        c = Path(tmp) / "data" / "rec_c"
        _recording(c, 3, "s3", (1, 2, 3))
        good = Path(tmp) / "good"
        ensure_frame_cache((a, b), good, ("main",))
        for name, damage in cases(good, c).items():
            bad = Path(tmp) / f"bad_{name.replace(' ', '_')}"
            shutil.copytree(good, bad)
            damage(bad)
            before = _snapshot(bad)
            with _count_decodes() as decodes:
                try:
                    ensure_frame_cache((a, b), bad, ("main",))
                except CacheEnsureError as exc:
                    assert str(bad) in str(exc) or bad.name in str(exc), str(exc)
                else:
                    raise AssertionError(f"{name}: ensure_frame_cache accepted a bad cache")
            assert decodes["n"] == 0, (name, decodes)
            assert _snapshot(bad) == before, f"{name}: the bad cache was modified in place"
            assert not [p for p in bad.parent.iterdir() if "partial" in p.name], f"{name}: temp folder left behind"
        # A valid cache for other recording roots, other cams or another scale is not this run's cache.
        for label, roots, cams, scale in (("other roots", (a, c), ("main",), 1.0), ("other scale", (a, b), ("main",), 0.5),
                                          ("other cams", (a, b), ("main", "pillarL"), 1.0)):
            before = _snapshot(good)
            try:
                ensure_frame_cache(roots, good, cams, scale=scale)
            except CacheEnsureError:
                pass
            else:
                raise AssertionError(f"{label}: accepted a cache built for something else")
            assert _snapshot(good) == before, f"{label}: cache changed"
    print("corrupt/partial/stale/mismatched cache -> refused, bytes and mtimes unchanged, no temp left OK")


def check_failed_build_leaves_nothing() -> None:
    from python.train import frame_cache as fc

    with tempfile.TemporaryDirectory() as tmp:
        a, b = _two_roots(Path(tmp))
        dest = Path(tmp) / "cache"
        old = fc._read_cam
        calls = {"n": 0}

        def boom(root, cam, index):
            calls["n"] += 1
            if calls["n"] > 6:
                raise OSError("disk pulled")
            return old(root, cam, index)

        fc._read_cam = boom
        try:
            fc.ensure_frame_cache((a, b), dest, ("main",))
        except OSError:
            pass
        else:
            raise AssertionError("the build failure was swallowed")
        finally:
            fc._read_cam = old
        assert not dest.exists(), "a failed build published a cache"
        assert _siblings(dest) == ["data"], _siblings(dest)
        path, action = fc.ensure_frame_cache((a, b), dest, ("main",))  # and the retry works
        assert action == "built"
    print("failed build -> no dest, no temp folder; the retry builds OK")


def _cli(argv: list[str], stub_stats=None) -> tuple[object, str, list[dict]]:
    from python.train import train_scene

    out = io.StringIO()
    code = None
    calls: list[dict] = []
    old = train_scene.train_directory

    def fake(root, **kw):
        calls.append({"root": root, **kw})
        return {"windows": 0, "recommended": True, "strips": 0, "supervised": 0, "precision": "fp32",
                "device": "cpu", "batch": 1, "export": None}

    train_scene.train_directory = fake
    try:
        with contextlib.redirect_stdout(out):
            try:
                train_scene.main(argv)
            except SystemExit as exc:
                code = exc.code
    finally:
        train_scene.train_directory = old
    return code, out.getvalue(), calls


def check_cli_ensure_cache() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        a, b = _two_roots(Path(tmp))
        dest = Path(tmp) / "cache"
        base = ["--strips", str(a), "--strips", str(b), "--cams", "main", "--no-panel", "--autostart", "--no-resume"]
        code, text, calls = _cli(["--ensure-cache", str(dest), *base])
        assert code in (None, 0), (code, text[-1500:])
        assert "[GVD] cache built:" in text and calls, text[-1500:]
        assert calls[0]["cache"] is not None and Path(calls[0]["cache"].root) == dest, calls[0].get("cache")
        snap = _snapshot(dest)
        code, text, calls = _cli(["--ensure-cache", str(dest), *base])
        assert code in (None, 0) and "[GVD] cache reused:" in text and calls, (code, text[-1500:])
        assert _snapshot(dest) == snap
        # bad cache: exit 2 before training, bytes unchanged
        (dest / "manifest.json").write_text("{", encoding="utf-8")
        snap = _snapshot(dest)
        code, text, calls = _cli(["--ensure-cache", str(dest), *base])
        assert code == 2 and "--ensure-cache refused" in text and not calls, (code, text[-1500:])
        assert _snapshot(dest) == snap
        # not combinable with the two-step flags
        code, text, calls = _cli(["--ensure-cache", str(Path(tmp) / "x"), "--cache", str(dest), *base])
        assert code == 2 and "cannot be combined" in text and not calls, (code, text[-800:])
        assert not (Path(tmp) / "x").exists()
    print("cli: --ensure-cache builds, reuses, refuses a bad cache (exit 2), and rejects --cache/--build-cache OK")


# ----------------------------------------------------------------------------- selection checks (no training)
ARCH = "groupnorm-stem:123:cams=main"


def _put(folder: Path, epoch: int, step: int, *, arch: str = ARCH, run: str = "20261209T000000Z",
         strips: str = "rec", marker: float = 0.0) -> Path:
    from python.train.epoch_ckpt import epoch_ckpt_path, write_epoch_ckpt

    path = epoch_ckpt_path(folder, folder.parent / strips, run, epoch, step)
    meta = {"epoch": epoch, "step": step, "arch": arch, "strips": strips, "lr": 1e-3, "exact_epochs": None}
    write_epoch_ckpt(path, {"w": np.full((2,), marker, dtype=np.float32)}, meta, min_free_bytes=0)
    return path


def check_select_latest_numeric() -> None:
    from python.train.epoch_ckpt import select_resume_ckpt

    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "ckpts"
        for ep, step in ((0, 10), (1, 20), (9, 90), (10, 100), (2, 25)):
            _put(ck, ep, step)
        logs: list[str] = []
        picked = select_resume_ckpt(ck, arch=ARCH, strips="rec", log=logs.append)
        assert picked is not None and (picked["epoch"], picked["step"]) == (10, 100), picked and (picked["epoch"], picked["step"])
        assert "ckpt_ep10_step100" in Path(picked["path"]).name
        # same epoch, two files: the larger step; same (epoch, step) in two runs: the newer run stamp
        _put(ck, 10, 150)
        assert select_resume_ckpt(ck, arch=ARCH, strips="rec")["step"] == 150
        _put(ck, 11, 7, run="20261209T010000Z", marker=1.0)
        _put(ck, 11, 7, run="20261209T020000Z", marker=2.0)
        picked = select_resume_ckpt(ck, arch=ARCH, strips="rec")
        assert (picked["epoch"], picked["step"]) == (11, 7) and "20261209T020000Z" in Path(picked["path"]).name
        assert float(picked["weights"]["w"][0]) == 2.0
    print("selection: ep10 above ep9 (numeric), step breaks epoch ties, newer run breaks step ties OK")


def check_select_skips_wrong_arch() -> None:
    from python.train.epoch_ckpt import select_resume_ckpt

    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "ckpts"
        _put(ck, 3, 30)
        _put(ck, 4, 40)
        _put(ck, 5, 50, arch="groupnorm-stem:999:cams=main,pillarL")
        _put(ck, 6, 60, arch="groupnorm-stem:123:cams=main:ctl=3x4")
        logs: list[str] = []
        picked = select_resume_ckpt(ck, arch=ARCH, strips="rec", log=logs.append)
        assert (picked["epoch"], picked["step"]) == (4, 40), picked and picked["epoch"]
        assert sum("arch" in line and "skip" in line for line in logs) == 2, logs
        only_wrong = Path(tmp) / "wrong"
        _put(only_wrong, 7, 70, arch="other")
        assert select_resume_ckpt(only_wrong, arch=ARCH, strips="rec") is None
    print("selection: a newer checkpoint of another arch is skipped (logged), the newest matching one wins OK")


def check_select_skips_unloadable() -> None:
    from python.train.epoch_ckpt import select_resume_ckpt

    with tempfile.TemporaryDirectory() as tmp:
        ck = Path(tmp) / "ckpts"
        good = _put(ck, 1, 10)
        torn = _put(ck, 2, 20)
        torn.write_bytes(torn.read_bytes()[:40])  # a power cut mid-write
        junk = _put(ck, 3, 30)
        junk.write_bytes(b"not an npz at all")
        liar = _put(ck, 4, 40)  # content says epoch 4 step 40; rename it to claim epoch 8
        liar.rename(liar.with_name(liar.name.replace("ckpt_ep4_step40", "ckpt_ep8_step80")))
        _put(ck, 9, 90, strips="other_strips")
        logs: list[str] = []
        picked = select_resume_ckpt(ck, arch=ARCH, strips="rec", log=logs.append)
        assert picked is not None and picked["path"] == good, picked and picked["path"]
        assert sum("does not load" in line for line in logs) == 3, logs
        assert any("other_strips" in line for line in logs), logs
        reject = select_resume_ckpt(ck, arch=ARCH, strips="rec", accept=lambda w: "shape mismatch", log=logs.append)
        assert reject is None
    print("selection: truncated / not-npz / renamed / other-strips files are skipped; accept() can veto OK")


def check_select_none() -> None:
    from python.train.epoch_ckpt import select_resume_ckpt

    with tempfile.TemporaryDirectory() as tmp:
        assert select_resume_ckpt(Path(tmp) / "missing", arch=ARCH, strips="rec") is None
        empty = Path(tmp) / "empty"
        empty.mkdir()
        (empty / "notes.txt").write_text("x")
        (empty / "rec.run20261209T000000Z.ckpt_epX_stepY.npz").write_bytes(b"")
        assert select_resume_ckpt(empty, arch=ARCH, strips="rec") is None
    print("selection: missing folder / no checkpoint files -> None OK")


# ----------------------------------------------------------------------------- training checks
def _train(root: Path, ckpt_dir: Path, *, resume: bool, exact_epochs: int, tag: str) -> tuple[dict, str, list[dict]]:
    """A tiny CPU run. Returns (stats, stdout, the pause-shaped fields every ``_apply_checkpoint`` call saw)."""
    from python.train import train_scene

    applied: list[dict] = []
    old = train_scene._apply_checkpoint

    def spy(net, opt, scaler, fields, device):
        applied.append({"step": int(fields["step"]), "epoch": int(fields["epoch"]), "arch": fields.get("arch"),
                        "w": {k: np.array(v, copy=True) for k, v in fields["weights"].items()}})
        return old(net, opt, scaler, fields, device)

    train_scene._apply_checkpoint = spy
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            stats = train_scene.train_directory(
                root, epochs=exact_epochs, lr=1e-3, capability=None, export_path=None, free_vram_bytes=0,
                free_ram_bytes=8_000_000_000, resume=resume, open_panel=False, autostart=True, cams=("main",),
                heads=("lane_gt",), augment=False, workers=0, min_valid=0.0, holdout_blocks=1,
                status_root=root.parent / f"_status_{tag}", ckpt_dir=ckpt_dir, exact_epochs=exact_epochs,
            )
    finally:
        train_scene._apply_checkpoint = old
    return stats, out.getvalue(), applied


def _ckpts(folder: Path) -> list[tuple[int, int]]:
    from python.train.epoch_ckpt import parse_ckpt_name

    return sorted((parse_ckpt_name(p)["epoch"], parse_ckpt_name(p)["step"]) for p in folder.glob("*.npz"))


def check_training_resume_fallback() -> None:
    from python.train.checkpoint import checkpoint_path
    from python.train.epoch_ckpt import load_epoch_ckpt, parse_ckpt_name, serialise

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "rec"
        _train_fixture(root)
        base = Path(tmp) / "base"
        _train(root, base, resume=False, exact_epochs=2, tag="base")
        made = _ckpts(base)
        assert [e for e, _ in made] == [0, 1], made
        ep0_step = made[0][1]
        ep0 = next(p for p in base.glob("*.npz") if parse_ckpt_name(p)["epoch"] == 0)
        ep0_w = load_epoch_ckpt(ep0)["weights"]

        def fresh_dir(name: str, *, keep_ep0: bool = True) -> Path:
            d = Path(tmp) / name
            d.mkdir()
            if keep_ep0:
                shutil.copy2(ep0, d / ep0.name)  # the run died after epoch 0's checkpoint
            return d

        pause = checkpoint_path(root)

        def assert_continued(label: str, ck: Path, applied: list[dict], text: str) -> None:
            assert len(applied) == 1, (label, applied and [a["step"] for a in applied], text[-1500:])
            got = applied[0]
            assert got["step"] == ep0_step and got["epoch"] == 1, (label, got["step"], got["epoch"])
            assert all(np.array_equal(got["w"][k], ep0_w[k]) for k in ep0_w), f"{label}: the epoch 0 weights were not loaded"
            assert "continuing from epoch checkpoint" in text and ep0.name in text, (label, text[-1500:])
            names = _ckpts(ck)
            assert names[0] == (0, ep0_step) and len(names) == 2 and names[1][0] == 1 and names[1][1] > ep0_step, (label, names)

        # 1. pause file missing
        assert not pause.exists()
        ck = fresh_dir("ck_missing")
        _stats, text, applied = _train(root, ck, resume=True, exact_epochs=2, tag="missing")
        assert_continued("pause missing", ck, applied, text)
        # 2. pause file corrupt (a torn write): the run must not crash, and falls back the same way
        pause.write_bytes(b"\x00torn pause file" * 16)
        ck = fresh_dir("ck_corrupt")
        _stats, text, applied = _train(root, ck, resume=True, exact_epochs=2, tag="corrupt")
        assert_continued("pause corrupt", ck, applied, text)
        assert "is unreadable" in text, text[-1500:]
        pause.unlink(missing_ok=True)  # a finished run clears the pause file it was handed
        # 3. a newer checkpoint of another arch is not used: the matching ep0 still is
        ck = fresh_dir("ck_wrong_arch")
        meta = dict(load_epoch_ckpt(ep0)["meta"])
        meta.update(epoch=5, step=500, arch="groupnorm-stem:1:cams=main,pillarL")
        (ck / ep0.name.replace("ckpt_ep0_step%d" % ep0_step, "ckpt_ep5_step500")).write_bytes(serialise(ep0_w, meta))
        _stats, text, applied = _train(root, ck, resume=True, exact_epochs=2, tag="wrongarch")
        assert len(applied) == 1 and applied[0]["step"] == ep0_step and applied[0]["epoch"] == 1, (applied and applied[0]["step"], text[-1500:])
        assert "skip" in text and "arch" in text
        # 4. only a wrong-arch checkpoint, and an empty folder: fresh start at step 0, with a log line
        for name, wrong in (("ck_only_wrong", True), ("ck_none", False)):
            ck = fresh_dir(name, keep_ep0=False)
            if wrong:
                (ck / ep0.name.replace("ckpt_ep0_step%d" % ep0_step, "ckpt_ep5_step500")).write_bytes(serialise(ep0_w, meta))
            _stats, text, applied = _train(root, ck, resume=True, exact_epochs=2, tag=name)
            assert not applied, (name, "loaded a checkpoint it must not use", applied[0]["step"])
            assert "starting fresh at step 0" in text, (name, text[-1500:])
            names = _ckpts(ck)
            assert (0, ep0_step) in names, (name, names)  # epoch 0 ran again from step 0
    print("training: pause missing / corrupt -> newest matching ckpt (weights + step); wrong arch skipped; none -> fresh start OK")


CHECKS = [
    check_cache_missing_is_built,
    check_valid_cache_is_reused,
    check_bad_cache_is_not_overwritten,
    check_failed_build_leaves_nothing,
    check_cli_ensure_cache,
    check_select_latest_numeric,
    check_select_skips_wrong_arch,
    check_select_skips_unloadable,
    check_select_none,
    check_training_resume_fallback,
]


def main() -> None:
    failed = []
    for check in CHECKS:
        try:
            check()
        except Exception as exc:  # run the rest: the list of failures is the point on an older tree
            failed.append(check.__name__)
            print(f"FAIL {check.__name__}: {type(exc).__name__}: {str(exc)[:300]}")
            traceback.print_exc(limit=3, file=sys.stdout)
    if failed:
        print(f"test_train_resume_cache: {len(failed)} FAILED: {', '.join(failed)}")
        sys.exit(1)
    print("test_train_resume_cache: all OK")


if __name__ == "__main__":
    main()
