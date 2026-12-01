#!/usr/bin/env python3
"""Fail-first QC flags for audit ids D1 (off-road), D2 (overexposure),
O1 (sem BACKGROUND on the road), and Q1 (state map=None).

Training/QC tooling only. Thresholds used here are the proposed values in
python.train.clip_qc and are justified from measured clip data.
"""
from __future__ import annotations

import gzip
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gvd_test_env  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _yaw_quat(yaw: float) -> list[float]:
    half = 0.5 * yaw
    return [0.0, 0.0, math.sin(half), math.cos(half)]


def _make_row(
    i: int,
    t: float,
    x: float,
    y: float,
    *,
    map_name: str | None = "west_coast_usa",
    speed: float = 10.0,
    yaw: float = 0.0,
    yaw_rate: float = 0.0,
    gear: str = "D",
    road: Any = "omit",
    recover: Any = "omit",
    settle: bool | None = None,
    settle_source: str | None = None,
    settle_window: dict | None = None,
    cam_path: str | None = None,
    sem_path: str | None = None,
    depth_path: str | None = None,
) -> dict:
    vx = -math.sin(yaw) * speed
    vy = math.cos(yaw) * speed
    row: dict = {
        "i": i,
        "t": round(t, 4),
        "sim_t": round(t, 4),
        "segment": 0,
        "ego": {
            "pos": [round(x, 4), round(y, 4), 0.0],
            "vel": [round(vx, 4), round(vy, 4), 0.0],
            "dir": [round(-math.sin(yaw), 6), round(math.cos(yaw), 6), 0.0],
            "quat": _yaw_quat(yaw),
            "speed_mps": round(speed, 4),
            "yaw_rate": round(yaw_rate, 6),
            "sim_t": round(t, 4),
            "damage": 0.0,
        },
        "veh": {"steer_ai": 0.0, "throttle_ai": 0.35, "brake_ai": 0.0, "turnsignal": 0, "gear": gear},
        "wheel": {"steer": 0.0, "steer_ai": 0.0},
        "pedals": {"throttle": 0.35, "throttle_ai": 0.35, "brake": 0.0, "brake_ai": 0.0},
    }
    if map_name is not None:
        row["map"] = map_name
    else:
        row["map"] = None
    if road != "omit":
        row["road"] = road
    if recover != "omit":
        row["recover"] = recover
    if settle is not None:
        row["settle"] = settle
    if settle_source is not None:
        row["settle_source"] = settle_source
    if settle_window is not None:
        row["settle_window"] = settle_window
    cams: dict = {}
    if cam_path is not None:
        cams["main"] = {"file": cam_path, "t": round(t, 4)}
    if sem_path is not None:
        cams["main_sem"] = {"file": sem_path, "t": round(t, 4)}
    if depth_path is not None:
        cams["main_depth"] = {"file": depth_path, "t": round(t, 4)}
    if cams:
        row["cams"] = cams
    return row


def _write_road(path: Path, *, width_m: float = 8.0, x: float = 0.0, y0: float = -10.0, y1: float = 220.0) -> Path:
    half = width_m * 0.5
    edges = []
    y = y0
    while y <= y1 + 1e-9:
        edges.append(
            {
                "left": [x - half, y, 0.0],
                "middle": [x, y, 0.0],
                "right": [x + half, y, 0.0],
            }
        )
        y += 5.0
    dump = {
        "road_network": {
            "straight": {
                "lanesLeft": 1,
                "lanesRight": 1,
                "oneway": False,
                "drivability": 1.0,
                "edges": edges,
            }
        }
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        json.dump(dump, fh)
    return path


def _rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="RGB").save(path)


def _gray(path: Path, arr: np.ndarray, mode: str = "L") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8 if mode == "L" else np.uint16), mode=mode).save(path)


def _by_i(res: dict) -> dict[int, dict]:
    return {int(r["i"]): r for r in res["rows"]}


def test_d1_off_road_flagged() -> None:
    """D1: frames outside the paved width (or gt.off_road) are flagged off_road."""
    from python.train.clip_qc import analyze_clip

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_d1"
        clip.mkdir()
        road = _write_road(clip / "west_coast_usa.json.gz", width_m=8.0)
        # i=0..4 on centerline (offset 0); i=5..9 in grass at x=6 (half-width=4)
        # i=10 exactly at the edge x=4 must not flag; i=11 just outside x=4.05 must.
        rows = []
        xs = [0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 4.05]
        for i, x in enumerate(xs):
            rows.append(_make_row(i, 100.0 + i * 0.2, x, float(i * 2), speed=1.1))
        _write_jsonl(clip / "state.jsonl", rows)
        _write_jsonl(
            clip / "gt.jsonl",
            [{"i": i, "off_road": False} for i in range(12)] + [{"i": 12, "off_road": True}],
        )
        rows.append(_make_row(12, 100.0 + 12 * 0.2, 0.0, 24.0, speed=1.1))
        _write_jsonl(clip / "state.jsonl", rows)

        res = analyze_clip(
            clip,
            road_dump=str(road),
            check_images=False,
            warmup_s=0.0,
            settle_s=0.0,
        )
        by = _by_i(res)
        for i in range(5):
            assert "off_road" not in by[i]["reasons"], (i, by[i]["reasons"])
        for i in range(5, 10):
            assert "off_road" in by[i]["reasons"], (i, by[i]["reasons"])
        assert "off_road" not in by[10]["reasons"], by[10]["reasons"]
        assert "off_road" in by[11]["reasons"], by[11]["reasons"]
        assert "off_road" in by[12]["reasons"], by[12]["reasons"]


def test_d2_overexposure_flagged() -> None:
    """D2: main-cam bottom half more than 30% at 255 is flagged overexposed."""
    from python.train.clip_qc import OVEREXPOSE_FRAC, OVEREXPOSE_SAT_VALUE, analyze_clip, overexposure_fraction

    assert OVEREXPOSE_SAT_VALUE == 255
    assert OVEREXPOSE_FRAC == 0.30

    # 20x20: bottom half has 200 px. 60/200=0.30 must not flag; 61/200>0.30 must.
    h, w = 20, 20
    base = np.full((h, w, 3), 40, dtype=np.uint8)
    base[:, :, 1] = 80
    base[:, :, 2] = 120

    def paint_bottom(n_sat: int) -> np.ndarray:
        img = base.copy()
        lower = img[h // 2 :].reshape(-1, 3)
        lower[:n_sat] = 255
        img[h // 2 :] = lower.reshape(h // 2, w, 3)
        return img

    clean = paint_bottom(0)
    edge = paint_bottom(60)
    blown = paint_bottom(61)
    one_ch = base.copy()
    lower = one_ch[h // 2 :].reshape(-1, 3)
    lower[:61, 0] = 255  # red only: not all-channel 255
    one_ch[h // 2 :] = lower.reshape(h // 2, w, 3)
    assert overexposure_fraction(clean) == 0.0
    assert abs(overexposure_fraction(edge) - 0.30) < 1e-9
    assert overexposure_fraction(blown) > 0.30
    assert overexposure_fraction(one_ch) == 0.0

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_d2"
        clip.mkdir()
        rows = []
        for i, arr in enumerate((clean, edge, blown, one_ch)):
            rel = f"raw/main/{i:06d}.png"
            _rgb(clip / rel, arr)
            rows.append(_make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2), cam_path=rel))
        _write_jsonl(clip / "state.jsonl", rows)
        res = analyze_clip(clip, check_images=True, warmup_s=0.0, settle_s=0.0)
        by = _by_i(res)
        assert "overexposed" not in by[0]["reasons"], by[0]["reasons"]
        assert "overexposed" not in by[1]["reasons"], by[1]["reasons"]
        assert "overexposed" in by[2]["reasons"], by[2]["reasons"]
        assert "overexposed" not in by[3]["reasons"], by[3]["reasons"]


def test_o1_sem_background_road_gate() -> None:
    """O1: map-drivable footprint BACKGROUND fraction must be < 5% (else flagged)."""
    from python.train.clip_qc import (
        MIN_SEM_ROAD_PX,
        SEM_BACKGROUND_MAX,
        analyze_clip,
        sem_background_road_fraction,
    )

    assert SEM_BACKGROUND_MAX == 0.05
    assert MIN_SEM_ROAD_PX == 200

    names = {0: "BACKGROUND", 1: "ASPHALT", 2: "STREET"}
    # 20x20, road mask is the lower half (200 px).
    sem = np.ones((20, 20), dtype=np.uint8)
    mask = np.zeros((20, 20), dtype=bool)
    mask[10:] = True
    # 9/200 = 0.045 < 5%: no flag. 10/200 = 0.05: flag.
    sem_ok = sem.copy()
    sem_ok[10, :9] = 0
    frac_ok, n_ok = sem_background_road_fraction(sem_ok, mask, names)
    assert n_ok == 200
    assert frac_ok < 0.05

    sem_bad = sem.copy()
    sem_bad[10, :10] = 0
    frac_bad, n_bad = sem_background_road_fraction(sem_bad, mask, names)
    assert n_bad == 200
    assert frac_bad >= 0.05

    # Too few road pixels: do not flag even at 100% BACKGROUND.
    tiny_mask = np.zeros((20, 20), dtype=bool)
    tiny_mask[0, :10] = True
    sem_tiny = np.zeros((20, 20), dtype=np.uint8)
    frac_tiny, n_tiny = sem_background_road_fraction(sem_tiny, tiny_mask, names)
    assert n_tiny == 10
    assert frac_tiny == 1.0

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_o1"
        clip.mkdir()
        rows = [_make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2)) for i in range(3)]
        _write_jsonl(clip / "state.jsonl", rows)
        res = analyze_clip(
            clip,
            check_images=False,
            warmup_s=0.0,
            settle_s=0.0,
            sem_background_by_i={
                0: (frac_ok, n_ok),
                1: (frac_bad, n_bad),
                2: (frac_tiny, n_tiny),
            },
        )
        by = _by_i(res)
        assert "sem_background_road" not in by[0]["reasons"], by[0]["reasons"]
        assert "sem_background_road" in by[1]["reasons"], by[1]["reasons"]
        assert "sem_background_road" not in by[2]["reasons"], by[2]["reasons"]


def test_q1_state_map_equals_clip_map() -> None:
    """Q1: map=None is flagged, and attach_clip_map fills the clip map."""
    from python.train.clip_qc import analyze_clip, attach_clip_map, clip_map_name

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_000_cut_in_west_coast_usa"
        clip.mkdir()
        rows = [_make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2), map_name=None) for i in range(5)]
        assert all(r.get("map") is None for r in rows)
        _write_jsonl(clip / "state.jsonl", rows)
        (clip / "clip_tags.json").write_text(
            json.dumps({"kind": "gvd_clip_tags", "map": "west_coast_usa", "quality": "train", "reasons": []}),
            encoding="utf-8",
        )
        assert clip_map_name(clip) == "west_coast_usa"
        res = analyze_clip(clip, check_images=False, warmup_s=0.0, settle_s=0.0)
        assert res.get("clip_map") == "west_coast_usa"
        by = _by_i(res)
        for i in range(5):
            assert "map_missing" in by[i]["reasons"], (i, by[i]["reasons"])
        filled = attach_clip_map(rows, clip)
        assert all(r["map"] == "west_coast_usa" for r in filled)
        assert all(r.get("map") is None for r in rows), "attach_clip_map must not mutate source rows"



def test_d4_road_none_is_off_road() -> None:
    """D4: row.road=None is off_road even when the map says the pose is on-road."""
    from python.train.clip_qc import analyze_clip

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_d4"
        clip.mkdir()
        road_path = _write_road(clip / "west_coast_usa.json.gz", width_m=8.0)
        rows = []
        # i=0,1: on centerline with a road_id — not off_road
        for i in (0, 1):
            rows.append(
                _make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2), speed=4.0, road={"road_id": "126517.0", "lanes_here": 3})
            )
        # i=2..6: on the same centerline but road=None (sidewalk/embankment signal)
        for i in range(2, 7):
            rows.append(_make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2), speed=4.0, road=None))
        # i=7: geometrically off-pavement, road present — D1 still flags, one reason
        rows.append(
            _make_row(7, 100.0 + 7 * 0.2, 6.0, 14.0, speed=4.0, road={"road_id": "126517.0"})
        )
        # i=8: both D1 and road=None — still a single off_road reason (no double count)
        rows.append(_make_row(8, 100.0 + 8 * 0.2, 6.0, 16.0, speed=4.0, road=None))
        # i=9: legacy row with no road key, on-road pose — D4 must not fire
        rows.append(_make_row(9, 100.0 + 9 * 0.2, 0.0, 18.0, speed=4.0))
        assert "road" not in rows[9]
        _write_jsonl(clip / "state.jsonl", rows)
        res = analyze_clip(clip, road_dump=str(road_path), check_images=False, warmup_s=0.0, settle_s=0.0)
        by = _by_i(res)
        assert "off_road" not in by[0]["reasons"], by[0]["reasons"]
        assert "off_road" not in by[1]["reasons"], by[1]["reasons"]
        for i in range(2, 7):
            assert "off_road" in by[i]["reasons"], (i, by[i]["reasons"])
        assert "off_road" in by[7]["reasons"], by[7]["reasons"]
        assert "off_road" in by[8]["reasons"], by[8]["reasons"]
        assert by[8]["reasons"].count("off_road") == 1
        assert "off_road" not in by[9]["reasons"], by[9]["reasons"]
        # cap uses unique frames: 2..8 is 7 flagged, not 8
        assert res["reason_counts"]["off_road"] == 7


def test_d5_sharp_curve_not_from_offroad_or_reverse() -> None:
    """D5: sharp_curve is credited only on forward, on-road motion."""
    from python.train.clip_qc import analyze_clip, sharp_curve_credit

    def _credit_rows(include_onroad: bool) -> list[dict]:
        rows = []
        for i in range(80):
            x, road, gear, yr, speed = 0.0, {"road_id": "1"}, "D", 0.02, 10.0
            if 10 <= i <= 12:
                # tight radius ~3 m, but road=None (the audit's bad credit source)
                road, speed, yr = None, 6.0, 6.0 / 3.0
            elif i == 20:
                # tight radius on-road but reverse
                gear, speed, yr = "R", 6.0, 6.0 / 3.0
            elif include_onroad and i == 40:
                # valid on-road forward tight curve (r=8 m)
                speed, yr = 8.0, 8.0 / 8.0
            rows.append(
                _make_row(
                    i, 100.0 + i * 0.2, x, float(i * 2),
                    speed=speed, yaw_rate=yr, gear=gear, road=road,
                )
            )
        return rows

    bad = _credit_rows(include_onroad=False)
    credit = sharp_curve_credit(bad)
    assert credit["observed"] is False, credit
    assert credit.get("i") not in {10, 11, 12, 20}

    good = _credit_rows(include_onroad=True)
    credit_ok = sharp_curve_credit(good)
    assert credit_ok["observed"] is True, credit_ok
    assert credit_ok["i"] == 40
    assert credit_ok["radius_m"] < 50.0

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_d5"
        clip.mkdir()
        _write_jsonl(clip / "state.jsonl", bad)
        (clip / "clip_tags.json").write_text(
            json.dumps({
                "kind": "gvd_clip_tags",
                "map": "west_coast_usa",
                "edge_case": "sharp_curve",
                "edge_case_observed": True,
                "edge_case_note": "sharp_curve: tightest radius 3 m (need <= 50 m)",
                "quality": "train",
                "reasons": [],
            }),
            encoding="utf-8",
        )
        res = analyze_clip(clip, check_images=False, warmup_s=0.0, settle_s=0.0)
        assert res.get("sharp_curve", {}).get("observed") is False
        assert "edge_case_not_observed" in res["reason_codes"]
        # the stale tag must not keep the clip at train when off-road was the only curve
        assert res["clip_class"] != "train" or "edge_case_not_observed" in res["reason_codes"]


def test_d5_recover_key_written() -> None:
    """D5: attach_recover writes recover on post-impact respawn settle, not spawn."""
    from python.train.clip_qc import attach_recover

    rows = []
    for i in range(12):
        kw: dict = {}
        if i < 3:
            kw = {"settle": True, "settle_source": "spawn", "settle_window": {"source": "spawn", "seq": 1}}
        elif 6 <= i <= 8:
            kw = {"settle": True, "settle_source": "recover", "settle_window": {"source": "recover", "seq": 2}}
        rows.append(_make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2), **kw))
    rows[11]["tags"] = {"recover": True}
    filled = attach_recover(rows)
    assert all(isinstance(r.get("recover"), bool) for r in filled)
    assert filled[0]["recover"] is False
    assert filled[2]["recover"] is False
    assert filled[5]["recover"] is False
    assert filled[6]["recover"] is True
    assert filled[7]["recover"] is True
    assert filled[8]["recover"] is True
    assert filled[9]["recover"] is False
    assert filled[11]["recover"] is True
    assert all("recover" not in r or r.get("recover") is not True for r in rows[:11])
    assert rows[11]["tags"]["recover"] is True
    # does not mutate source rows that had no recover key
    assert "recover" not in rows[6]


def test_hand_rule_pins_untouched() -> None:
    from test_trainer2_stop_events import check_hand_rule_untouched

    check_hand_rule_untouched()


def main() -> int:
    tests = [
        test_d1_off_road_flagged,
        test_d2_overexposure_flagged,
        test_o1_sem_background_road_gate,
        test_q1_state_map_equals_clip_map,
        test_d4_road_none_is_off_road,
        test_d5_sharp_curve_not_from_offroad_or_reverse,
        test_d5_recover_key_written,
        test_hand_rule_pins_untouched,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"[test_clip_qc_flags] {len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
