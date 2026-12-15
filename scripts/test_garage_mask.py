#!/usr/bin/env python3
"""Garage mask (``label_unsafe=garage_deck``) reaches the trainer's own row loader.

``train_directory`` is the function the trainer calls; the holdout tail of a
synthetic recording (ego poses from the real west_coast_usa garage, spiral and
stacked-junction scenes) must lose exactly the garage rows to ``drop_garage``,
and keep every real stacked junction / hill-junction pose. Roads are the shipped
``tests/fixtures/roads/west_coast_usa.json.gz`` (real nav graph).
"""
# gvd-ci: requires torch
from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

ROADS = ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz"
# Real ego poses (x, y, z). GARAGE: inside the multi-deck structures (audit scenes decks/*).
GARAGE = {
    "garage_890810": (-1466.99, -935.76, 100.56),
    "garage_890825": (-1448.36, -956.86, 97.56),
    "spiral_894606_k60": (-718.50, 748.35, 91.42),
    "spiral_894606_k110": (-703.06, 738.32, 88.49),
    "spiral_894606_k170": (-706.53, 725.41, 85.49),
    "garage_890810_b": (-1467.5, -936.2, 100.56),
}
# Real stacked junctions / tunnel / overpass scenes and real clip frames (clip_000 f70 is the +3.6 m hill junction).
NOT_GARAGE = {
    "stacked_under_890836_6": (-1133.46, -565.18, 96.25),
    "junction_3way_893357_3": (-189.79, -250.31, 118.98),
    "tunnel_892726_under_895357": (-432.98, -266.64, 92.77),
    "over_895357_above_892726": (-495.81, -105.46, 98.91),
    "stacked_under_890107_4": (-336.74, 1985.96, 77.11),
    "stacked_under_892576_2": (-500.67, -329.27, 99.33),
    "clip000_f70_hill_junction": (-668.28, 73.53, 107.99),
    "clip015_f100": (-724.25, -221.41, 94.60),
    "clip003_f323": (978.35, -370.49, 157.33),
    "clip028_f254": (-188.70, 1686.03, 75.12),
}
N_HOLD = 80
TAIL = 64  # holdout = last 20% (rows 64..79), as test_eval_scene_ckpt


def _plant(root: Path, tail: list[tuple[float, float, float]]) -> None:
    from test_eval_scene_ckpt import _write_recording

    _write_recording(root, N_HOLD, segment="west_coast_usa#0", seed=0)
    rows = [json.loads(line) for line in (root / "state.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    fillers = list(NOT_GARAGE.values())
    for i, row in enumerate(rows):
        pos = tail[i - TAIL] if i >= TAIL and i - TAIL < len(tail) else fillers[i % len(fillers)]
        row["ego"] = {"pos": list(pos), "dir": [1.0, 0.0, 0.0]}
        row["map"] = "west_coast_usa"
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _rows_at_label_join(log: str) -> int:
    """The trainer's own ``signs:`` line: rows that reached the label join (after every row filter)."""
    m = re.search(r"\[GVD\] signs: .*?absent=(\d+)", log)
    assert m, log[-2000:]
    return int(m.group(1))


_CACHE: dict = {}


def _loader_run() -> dict:
    """One tiny train_directory run: GARAGE + NOT_GARAGE rows interleaved in the holdout tail."""
    if _CACHE:
        return _CACHE
    import torch

    from python.train.model_size import scene_net_kwargs
    from python.train.train_scene import train_directory

    g, n = list(GARAGE.values()), list(NOT_GARAGE.values())
    tail, kinds = [], []
    for i in range(N_HOLD - TAIL):  # 16 holdout rows: every third is a garage pose (6), the other 10 are real non-garage poses
        if i % 3 == 0:
            tail.append(g[i // 3]); kinds.append("garage")
        else:
            tail.append(n[(i - i // 3 - 1) % len(n)]); kinds.append("other")
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        prior = Path(tmp) / "prior" / "ctl_synth"
        _plant(prior, tail)
        ckpts, status = Path(tmp) / "ckpts", Path(tmp) / "_status"
        kw: dict = {}
        if "drop_garage" in inspect.signature(train_directory).parameters:
            kw["drop_garage"] = True
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            train_directory(
                prior, roots=(prior,), holdout_source=prior, epochs=1, exact_epochs=1, lr=1e-3, capability=None,
                export_path=None, free_vram_bytes=0, free_ram_bytes=8_000_000_000, resume=False, open_panel=False,
                autostart=True, cams=("main",), heads=("lane_gt",), augment=False, workers=0, min_valid=0.0,
                holdout_blocks=1, drop_wrong_way=False, road_dump=str(ROADS), seed=73, ckpt_dir=ckpts,
                status_root=status, model_net_kwargs=scene_net_kwargs("tiny"), model_preset="tiny", **kw,
            )
        _CACHE.update(log=log.getvalue(), garage=kinds.count("garage"), other=kinds.count("other"))
        _CACHE["rows_in"] = _rows_at_label_join(_CACHE["log"])
    return _CACHE


def test_garage_frames_never_reach_loader_as_clean_labels() -> None:
    r = _loader_run()
    assert r["garage"] >= 5, r
    assert r["rows_in"] == N_HOLD - r["garage"], (
        f"{r['rows_in']} rows reached the label join of {N_HOLD}; {r['garage']} garage rows must be dropped (garage rows reached the loader as clean labels)"
    )
    assert f"garage_deck={r['garage']}" in r["log"], r["log"][-2000:]


def test_real_stacked_junctions_and_hill_junction_are_not_flagged() -> None:
    r = _loader_run()
    # N_HOLD - rows_in is exactly the garage count: no real stacked junction / tunnel / overpass / clip frame was dropped
    assert N_HOLD - r["rows_in"] == r["garage"], r
    from python.train import garage_deck
    from python.train.frame_quality import load_quality_roads

    zones = garage_deck.garage_zones(load_quality_roads(ROADS))
    for name, pos in NOT_GARAGE.items():
        assert not garage_deck.in_garage((pos[0], pos[1]), zones), name
    for name, pos in GARAGE.items():
        assert garage_deck.in_garage((pos[0], pos[1]), zones), name


def test_no_structure_on_italy_and_east_coast_dumps() -> None:
    from python.train import garage_deck
    from python.train.frame_quality import load_quality_roads

    for m in ("italy", "east_coast_usa"):
        assert len(garage_deck.garage_zones(load_quality_roads(ROOT / "tests" / "fixtures" / "roads" / f"{m}.json.gz"))) == 0, m


def test_flag_value_and_keep_flag() -> None:
    from python.train import garage_deck
    from python.train.frame_quality import apply_frame_quality, load_quality_roads

    roads = load_quality_roads(ROADS)
    rows = [{"i": 0, "ego": {"pos": list(GARAGE["garage_890810"])}}, {"i": 1, "ego": {"pos": list(NOT_GARAGE["stacked_under_890836_6"])}}]
    flagged, n = garage_deck.flag_rows(rows, garage_deck.garage_zones(roads))
    assert n == 1 and flagged[0]["label_unsafe"] == "garage_deck" and "label_unsafe" not in flagged[1]
    kept, stats = apply_frame_quality(rows, roads=roads, drop_garage=True)
    assert [r["i"] for r in kept] == [1] and stats["garage_deck"] == 1
    kept, stats = apply_frame_quality(rows, roads=roads)
    assert [r["i"] for r in kept] == [0, 1] and stats["garage_deck"] == 0


def main() -> None:
    for fn in (test_flag_value_and_keep_flag, test_no_structure_on_italy_and_east_coast_dumps,
               test_garage_frames_never_reach_loader_as_clean_labels, test_real_stacked_junctions_and_hill_junction_are_not_flagged):
        fn()
        print("  ", fn.__name__, "OK")
    print("test_garage_mask: all OK")


if __name__ == "__main__":
    main()
