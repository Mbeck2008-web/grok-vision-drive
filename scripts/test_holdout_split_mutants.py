#!/usr/bin/env python3
"""Pins for the holdout-split survivors of Skeptic's 71-mutant run on c996394 (verdict_c996394_final.md, Fix 1-5).

Tests only; no production change. Each check names the mutant it kills.

M8   an eval row with no map tag next to a tagged train row inside the buffer drops that train row (leak direction).
N20  SSL with holdout rows interleaved in time with train rows: the 4 s purge removes the neighbouring train rows.
N9   ``train_directory`` labels single-root loader rows from the strip root before it splits (real-loader rows).
N13  the recipe stage's ``train_directory`` kwargs carry the non-default ``--holdout-buffer-m`` (6.5, not 10.0).
N25  the SSL stage rows (``_ssl_train_rows_and_reader``) use the non-default ``--holdout-buffer-m`` (6.5, not 10.0).
G11  the timed pause save (``CHECKPOINT_S``) records ``holdout_clips`` and ``holdout_buffer_m``; the timer is set to 0
     in the test, nothing sleeps for 180 s.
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

from test_epoch_ckpt import N_ROWS, _fixture, _train  # noqa: E402

MAP = "west_coast_usa"


def _row(clip: str, i: int, x: float, y: float, t: float, map_: str | None) -> dict:
    row = {"clip": clip, "i": i, "t": t, "ego": {"pos": [x, y, 100.0]}}
    if map_ is not None:
        row["map"] = map_
    return row


def check_m8_untagged_eval_drops_tagged_train() -> None:
    from python.train.holdout_split import split_by_clip

    recs = [
        _row("hold", 0, 0.0, 0.0, 0.0, None),  # eval row, no map tag
        _row("tr", 1, 1.0, 0.0, 1.0, "m"),  # tagged train row 1 m away: inside the 10 m buffer
        _row("tr", 2, 50.0, 0.0, 2.0, "m"),  # tagged train row 50 m away: kept
    ]
    for order in (recs, list(reversed(recs))):
        res = split_by_clip(order, ("hold",), 10.0)
        keep = {order[k]["i"] for k in res.train}
        drop = {order[k]["i"] for k in res.dropped_buffer}
        ev = {order[k]["i"] for k in res.eval}
        assert (keep, drop, ev) == ({2}, {1}, {0}), (keep, drop, ev)
    # control: a tagged eval row on ANOTHER map does not reach the train row (the map rule itself is unchanged)
    other = [dict(recs[0], map="n"), recs[1], recs[2]]
    res = split_by_clip(other, ("hold",), 10.0)
    assert {other[k]["i"] for k in res.train} == {1, 2} and not res.dropped_buffer
    print("M8 untagged eval row drops the tagged train row 1 m away (both input orders); other-map eval does not OK")


def check_n20_ssl_purge_sees_holdout_rows() -> None:
    from python.train.exp_ssl import ssl_rows_from_split

    rows = []
    for n in range(11):  # holdout clip: t = 0, 2, ..., 20 at x 0..10
        rows.append(_row("hold", n, float(n), 0.0, 2.0 * n, MAP))
    for n in range(10):  # train clip 5 km away (outside the buffer), t = 1, 3, ..., 19: between the holdout rows in time
        rows.append(_row("tr", 100 + n, 5000.0 + n, 0.0, 2.0 * n + 1.0, MAP))
    rows.append(_row("tr", 200, 5100.0, 0.0, 22.0, MAP))  # 2 s after the last holdout row: purged
    rows.append(_row("tr", 300, 5200.0, 0.0, 500.0, MAP))  # far in time from every holdout row: kept
    got = ssl_rows_from_split(rows, None, holdout_clips=("hold",), buffer_m=10.0)
    assert [r["i"] for r in got] == [300], [r["i"] for r in got]
    assert all(r["kind"] == "train" for r in got)
    print("N20 SSL rows with holdout rows interleaved in time: only the train row far from every holdout row survives (1 of 21) OK")


def _make_clip(parent: Path, name: str, x0: float, y: float, t0: float) -> Path:
    """A tiny trainable recording (the epoch-ckpt fixture) with ego pos / map / time as the collector writes them."""
    root = parent / f"{name}_{MAP}"
    _fixture(root)
    lines = []
    for raw in (root / "state.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(raw)
        row["ego"] = {"pos": [x0 + float(row["i"]), y, 100.0], "speed_mps": 10.0}
        row["map"] = MAP
        row["t"] = float(row["t"]) + t0
        for cam in row["cams"].values():
            cam["t"] = float(cam["t"]) + t0
        lines.append(json.dumps(row))
    (root / "state.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _args(*argv: str):
    from python.train.train_scene import build_parser

    return build_parser().parse_args(list(argv))


def check_n9_single_root_label_in_train_directory() -> None:
    import python.train.holdout_split as H

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        a = _make_clip(tmp / "data", "clip_a", 0.0, 0.0, 0.0)
        roots = (a,)

        def run(name: str) -> tuple[int | None, str]:
            out = io.StringIO()
            code = None
            try:
                with contextlib.redirect_stdout(out):
                    _train(a, roots=roots, holdout_source=a, status_root=tmp / name, exact_epochs=1,
                           holdout_clips=("clip_a",), holdout_buffer_m=10.0)
            except SystemExit as exc:
                code = exc.code
            return code, out.getvalue()

        # real loader row shape: a single root carries no clip / source_root / source
        from python.train.strip_sources import load_multi_source_rows

        rows, _meta = load_multi_source_rows(list(roots), holdout_source=a)
        assert rows and not any(k in rows[0] for k in ("clip", "source_root", "source")), sorted(rows[0])
        # 1. the guard path: the whole single root is the holdout -> exit 2, named
        code, text = run("guard")
        assert code == 2 and "cover every --strips root" in text, (code, text[-600:])
        # 2. the labelling line on its own: with the root guard stubbed out, train_directory itself must label the
        #    rows from the strip root, so the split sees N_ROWS eval rows (not "clip not in the records")
        real = H.check_holdout_roots
        H.check_holdout_roots = lambda *a_, **k_: None
        try:
            code, text = run("label")
        finally:
            H.check_holdout_roots = real
        assert code == 2, (code, text[-600:])
        want = f"the holdout split leaves no train rows ({N_ROWS} eval, 0 dropped by the 10.0 m buffer, 0 excluded)"
        assert want in text, text[-800:]
        assert "not in the records" not in text, text[-800:]
    print(f"N9 train_directory single-root: guard exits 2; with the guard stubbed the rows are labelled from the root ({N_ROWS} eval, 0 excluded) OK")


def check_n13_recipe_stage_kwargs_buffer() -> None:
    from python.train.train_scene import _recipe_stage_kwargs

    ctx = {"strip_roots": (Path("x"),), "holdout_root": Path("x"), "cam_names": ("main",)}
    args = _args("--strips", "x", "--holdout-clips", "clip_b,clip_a", "--holdout-buffer-m", "6.5")
    kw = _recipe_stage_kwargs(args, "1", ctx)
    assert tuple(kw["holdout_clips"]) == ("clip_b", "clip_a") and kw["holdout_buffer_m"] == 6.5, {
        k: v for k, v in kw.items() if "holdout" in k}
    off = _recipe_stage_kwargs(_args("--strips", "x"), "1", ctx)
    assert not off["holdout_clips"] and off["holdout_buffer_m"] == 10.0, {k: v for k, v in off.items() if "holdout" in k}
    print("N13 recipe stage train_directory kwargs: holdout_clips + buffer 6.5 forwarded; flag off = no clips, 10.0 OK")


def check_n25_ssl_stage_rows_buffer() -> None:
    from python.train.strip_sources import source_key_for
    from python.train.train_scene import _ssl_train_rows_and_reader

    with tempfile.TemporaryDirectory() as td:
        data = Path(td) / "data"
        a = _make_clip(data, "clip_a", 0.0, 0.0, 0.0)  # holdout
        b = _make_clip(data, "clip_b", 5000.0, 0.0, 10000.0)  # far
        d = _make_clip(data, "clip_d", 0.0, 8.0, 20000.0)  # 8 m beside clip_a: dropped at 10 m, kept at 6.5 m
        roots = (a, b, d)

        def sources(buf: str) -> set:
            args = _args("--strips", ",".join(str(r) for r in roots), "--holdout-clips", "clip_a", "--holdout-buffer-m", buf,
                         "--scale", "1.0")
            rows, _reader = _ssl_train_rows_and_reader(args, roots, a, ("main",))
            return {r["source"] for r in rows}

        kb, kd = source_key_for(b), source_key_for(d)
        assert sources("6.5") == {kb, kd}, sources("6.5")
        assert sources("10.0") == {kb}, sources("10.0")
    print("N25 SSL stage rows: buffer 6.5 keeps the clip 8 m from the holdout, buffer 10 drops it OK")


def check_g11_timed_pause_save_records_split() -> None:
    import python.debug.remote_status as RS
    import python.train.train_scene as T

    real_save, real_s = T._save_pause, RS.CHECKPOINT_S
    calls: list[dict] = []

    def spy(*a, **kw):
        payload = real_save(*a, **kw)
        calls.append({"split_fields": kw.get("split_fields"), "payload": dict(payload)})
        return payload

    T._save_pause, RS.CHECKPOINT_S = spy, 0.0  # the timer fires on every step: no 180 s wait
    try:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            a = _make_clip(tmp / "data", "clip_a", 0.0, 0.0, 0.0)
            b = _make_clip(tmp / "data", "clip_b", 5000.0, 0.0, 10000.0)
            roots = (a, b)
            for name, kw, want in (
                ("on", dict(holdout_clips=("clip_b",), holdout_buffer_m=7.5), ("clip_b", 7.5)),
                ("off", dict(), ("", 10.0)),
            ):
                calls.clear()
                with contextlib.redirect_stdout(io.StringIO()):
                    _train(a, roots=roots, holdout_source=a, status_root=tmp / f"st_{name}", exact_epochs=1,
                           pause_dir=tmp / f"pause_{name}", **kw)
                assert calls, f"{name}: the timed pause save never ran"
                for c in calls:
                    got = (c["payload"].get("holdout_clips"), c["payload"].get("holdout_buffer_m"))
                    assert got == want, (name, got, want)
                    assert c["split_fields"] == {"holdout_clips": want[0], "holdout_buffer_m": want[1]}, (name, c["split_fields"])
                print(f"G11 timed pause save ({name}): {len(calls)} save(s), each records holdout_clips={want[0]!r} buffer={want[1]} OK")
    finally:
        T._save_pause, RS.CHECKPOINT_S = real_save, real_s


CHECKS = [
    check_m8_untagged_eval_drops_tagged_train,
    check_n20_ssl_purge_sees_holdout_rows,
    check_n9_single_root_label_in_train_directory,
    check_n13_recipe_stage_kwargs_buffer,
    check_n25_ssl_stage_rows_buffer,
    check_g11_timed_pause_save_records_split,
]


def main() -> None:
    failed = 0
    for c in CHECKS:
        try:
            c()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {c.__name__}: {type(exc).__name__}: {str(exc)[:400]}")
    print(f"test_holdout_split_mutants: {len(CHECKS) - failed}/{len(CHECKS)} checks passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()


# Pytest entrypoints
def test_m8_untagged_eval_drops_tagged_train() -> None:
    check_m8_untagged_eval_drops_tagged_train()


def test_n20_ssl_purge_sees_holdout_rows() -> None:
    check_n20_ssl_purge_sees_holdout_rows()


def test_n9_single_root_label_in_train_directory() -> None:
    check_n9_single_root_label_in_train_directory()


def test_n13_recipe_stage_kwargs_buffer() -> None:
    check_n13_recipe_stage_kwargs_buffer()


def test_n25_ssl_stage_rows_buffer() -> None:
    check_n25_ssl_stage_rows_buffer()


def test_g11_timed_pause_save_records_split() -> None:
    check_g11_timed_pause_save_records_split()
