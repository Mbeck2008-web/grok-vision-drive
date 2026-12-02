#!/usr/bin/env python3
"""Fail-first QC flags for audit ids D1 (off-road), D2 (overexposure),
O1 (sem BACKGROUND on the road), and Q1 (state map=None).

Training/QC tooling only. Thresholds used here are the proposed values in
python.train.clip_qc and are justified from measured clip data.
"""
from __future__ import annotations

import gzip
import hashlib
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
            assert "off_road" not in by[i]["flags"], (i, by[i]["flags"])
        for i in range(5, 10):
            assert "off_road" in by[i]["flags"], (i, by[i]["flags"])
        assert "off_road" not in by[10]["flags"], by[10]["flags"]
        assert "off_road" in by[11]["flags"], by[11]["flags"]
        assert "off_road" in by[12]["flags"], by[12]["flags"]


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
        assert "overexposed" not in by[0]["flags"], by[0]["flags"]
        assert "overexposed" not in by[1]["flags"], by[1]["flags"]
        assert "overexposed" in by[2]["flags"], by[2]["flags"]
        assert "overexposed" not in by[3]["flags"], by[3]["flags"]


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
        assert "sem_background_road" not in by[0]["flags"], by[0]["flags"]
        assert "sem_background_road" in by[1]["flags"], by[1]["flags"]
        assert "sem_background_road" not in by[2]["flags"], by[2]["flags"]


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
            assert "map_missing" in by[i]["flags"], (i, by[i]["flags"])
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
        assert "off_road" not in by[0]["flags"], by[0]["flags"]
        assert "off_road" not in by[1]["flags"], by[1]["flags"]
        for i in range(2, 7):
            assert "off_road" in by[i]["flags"], (i, by[i]["flags"])
        assert "off_road" in by[7]["flags"], by[7]["flags"]
        assert "off_road" in by[8]["flags"], by[8]["flags"]
        assert by[8]["flags"].count("off_road") == 1
        assert "off_road" not in by[9]["flags"], by[9]["flags"]
        # cap uses unique frames: 2..8 is 7 flagged, not 8
        assert res["flag_counts"]["off_road"] == 7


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



def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (16, 12), (40, 80, 120))
    # Distinct pixels per filename so a moving-pose fixture is not flagged stale_frame.
    tag = int(hashlib.md5(path.name.encode()).hexdigest()[:6], 16)
    img.putpixel((0, 0), ((tag >> 16) & 255, (tag >> 8) & 255, tag & 255))
    img.save(path)


def _lane_tech() -> dict:
    valid = [1.0] * 13 + [1.0]
    return {"lane_gt": [0.1] * 13 + [0.0], "lane_gt_valid": valid, "off_road": None}


def _q1_clip(td: str, n: int = 80, *, with_gt: bool = True) -> Path:
    """Q1-like clip: state map=None everywhere, clip_tags has the map, row.road=None on some rows."""
    clip = Path(td) / "clip_q1"
    clip.mkdir()
    rows = []
    for i in range(n):
        rel = f"raw/main/000/{i:06d}.png"
        _png(clip / rel)
        road = None if 10 <= i < 20 else {"road_id": "1", "lanes_here": 2}
        rows.append(_make_row(i, 100.0 + i * 0.2, 0.0, float(i * 2), map_name=None, speed=8.0, road=road, cam_path=rel))
    _write_jsonl(clip / "state.jsonl", rows)
    if with_gt:
        _write_jsonl(clip / "gt.jsonl", [{"i": i, "t": 100.0 + i * 0.2, "tech": _lane_tech()} for i in range(n)])
    (clip / "raw_layout.json").write_text(
        json.dumps({"kind": "gvd_raw_layout", "raw_frames_per_dir": 10000}), encoding="utf-8"
    )
    (clip / "clip_tags.json").write_text(
        json.dumps({"kind": "gvd_clip_tags", "map": "west_coast_usa", "quality": "train", "reasons": []}),
        encoding="utf-8",
    )
    return clip


def _tree_digest(clip: Path, skip: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in sorted(p for p in clip.rglob("*") if p.is_file()):
        rel = f.relative_to(clip).as_posix()
        if rel in skip:
            continue
        out[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def test_q1_mask_path_keeps_labels_and_flags_never_mask() -> None:
    """Fix 1: QC flags (map_missing, off_road incl. D4) never mask training labels by default.

    Real loader path: load_multi_source_rows -> select_training_rows ->
    apply_clip_qc_masks -> labels_for_row, on a clip with state map=None.
    """
    import numpy as np

    from python.train.clip_qc import apply_clip_qc_masks
    from python.train.scene_loader import select_training_rows
    from python.train.scene_net import labels_for_row
    from python.train.strip_sources import load_multi_source_rows

    with tempfile.TemporaryDirectory() as td:
        clip = _q1_clip(td)
        state_rows, _meta = load_multi_source_rows([clip])
        assert all(r.get("map") is None for r in state_rows)
        rows, missing, _ex = select_training_rows(clip, state_rows, cams=("main",))
        assert len(rows) == len(state_rows) and missing == 0
        qc = apply_clip_qc_masks(state_rows, rows, root=clip, warmup_s=0.0, settle_s=0.0)
        assert qc["masked_rows"] == 0, qc
        assert qc["masked_ids"] == set()
        for name in ("map_missing", "off_road", "overexposed", "sem_background_road"):
            assert not qc["reason_counts"].get(name), (name, qc["reason_counts"])
        assert not any(r.get("clip_qc_masked") or r.get("driving_target_masked") for r in rows)
        assert all(r.get("map") is None for r in state_rows), "state rows must not be rewritten"
        for r in rows:
            lab = labels_for_row(r)
            assert float(lab["driving_target_valid"]) == 1.0, r["i"]
            assert float(np.asarray(lab["lane_gt_valid"])[:-1].sum()) == 13.0, r["i"]
        # the flags are still computed and reported
        from python.train.clip_qc import analyze_clip

        res = analyze_clip(clip, check_images=False, warmup_s=0.0, settle_s=0.0)
        assert res["flag_counts"]["map_missing"] == len(rows)
        assert res["flag_counts"]["off_road"] == 10
        assert res["masked_rows"] == 0
        assert res["clip_class"] == "train", (res["clip_class"], res["reason_codes"])


def test_apply_masks_on_map_none_rows_resolves_clip_map() -> None:
    """Fix 1/2: apply_clip_qc_masks on map=None rows resolves the map from clip_tags (road dump found)."""
    from python.train.clip_qc import apply_clip_qc_masks

    with tempfile.TemporaryDirectory() as td:
        clip = _q1_clip(td, n=20)
        _write_road(clip / "west_coast_usa.json.gz", width_m=8.0)
        rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        # wrong-way heading on a one-way-less road is not needed: put 5 rows far off the road
        # (geometric D1) and make sure they are a flag, not a mask.
        for i in range(5, 10):
            rows[i]["ego"]["pos"] = [30.0, float(i * 2), 0.0]
            rows[i]["road"] = {"road_id": "1"}
        qc = apply_clip_qc_masks(rows, rows, root=clip, warmup_s=0.0, settle_s=0.0)
        assert qc["masked_rows"] == 0, qc
        assert qc["flag_counts"]["off_road"] >= 5, qc["flag_counts"]  # map resolved -> road dump found
        assert qc["flag_counts"]["map_missing"] == 0, qc["flag_counts"]  # clip map attached on copies
        assert all(r.get("map") is None for r in rows), "source rows keep map=None (no mutation)"


def test_enforce_flags_is_explicit_and_map_missing_never_enforceable() -> None:
    """Fix 3: thresholds are PROPOSED; default reports only. enforce_flags opts in, map_missing never."""
    from python.train.clip_qc import (
        ENFORCEABLE_FLAGS,
        MAX_TRAIN_OFF_ROAD_SHARE,
        analyze_clip,
        apply_clip_qc_masks,
    )

    assert "map_missing" not in ENFORCEABLE_FLAGS
    assert set(ENFORCEABLE_FLAGS) == {"off_road", "overexposed", "sem_background_road"}
    assert MAX_TRAIN_OFF_ROAD_SHARE == 0.10

    with tempfile.TemporaryDirectory() as td:
        clip = _q1_clip(td, n=60)
        # 20/60 = 33% road=None rows: over the proposed 0.10 cap
        rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        for i in range(10, 30):
            rows[i]["road"] = None
        _write_jsonl(clip / "state.jsonl", rows)
        (clip / "clip_tags.json").write_text(
            json.dumps({"kind": "gvd_clip_tags", "map": "west_coast_usa", "duration_s": 12.0, "edge_case_observed": True}),
            encoding="utf-8",
        )
        base = analyze_clip(clip, check_images=False, warmup_s=0.0, settle_s=0.0)
        assert base["flag_counts"]["off_road"] == 20
        assert base["masked_rows"] == 0
        assert "excessive_off_road" not in base["reason_codes"], base["reason_codes"]
        assert all(not r["masked"] for r in base["rows"])

        on = analyze_clip(clip, check_images=False, warmup_s=0.0, settle_s=0.0, enforce_flags=("off_road",))
        assert on["masked_rows"] == 20, on["masked_rows"]
        assert "excessive_off_road" in on["reason_codes"], on["reason_codes"]
        assert on["clip_class"] == "pretrain_only"
        assert all(r["masked"] == (10 <= r["i"] < 30) for r in on["rows"])

        # exposure / sem gates are also report-only until enforced
        ox_off = analyze_clip(
            clip, check_images=False, warmup_s=0.0, settle_s=0.0,
            sem_background_by_i={3: (0.9, 500)},
        )
        assert ox_off["flag_counts"]["sem_background_road"] == 1 and ox_off["masked_rows"] == 0
        ox_on = analyze_clip(
            clip, check_images=False, warmup_s=0.0, settle_s=0.0,
            sem_background_by_i={3: (0.9, 500)}, enforce_flags=("sem_background_road",),
        )
        assert ox_on["reason_counts"]["sem_background_road"] == 1
        assert [r["i"] for r in ox_on["rows"] if r["masked"]] == [3]

        for bad in (("map_missing",), ("nope",)):
            try:
                analyze_clip(clip, check_images=False, enforce_flags=bad)
            except ValueError:
                pass
            else:
                raise AssertionError(f"enforce_flags={bad} must raise ValueError")

        rows2 = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        qc = apply_clip_qc_masks(rows2, rows2, root=clip, warmup_s=0.0, settle_s=0.0, enforce_flags=("off_road",))
        assert qc["masked_rows"] == 20 and qc["reason_counts"]["off_road"] == 20


def test_sidecars_stay_byte_identical() -> None:
    """Fix 2: analyze_clip / write_clip_qc / apply_clip_qc_masks touch only their own two outputs."""
    from python.train.clip_qc import analyze_clip, apply_clip_qc_masks, write_clip_qc

    with tempfile.TemporaryDirectory() as td:
        clip = _q1_clip(td, n=30)
        _write_jsonl(clip / "stoplines.jsonl", [{"i": i, "bars": []} for i in range(30)])
        own = {"clip_qc.json", "clip_qc_mask.jsonl"}
        before = _tree_digest(clip, own)
        assert "gt.jsonl" in before and "state.jsonl" in before and "stoplines.jsonl" in before
        res = analyze_clip(clip, check_images=True, warmup_s=0.0, settle_s=0.0, enforce_flags=("off_road",))
        write_clip_qc(clip, res)
        rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        apply_clip_qc_masks(rows, rows, root=clip, warmup_s=0.0, settle_s=0.0, enforce_flags=("off_road",))
        after = _tree_digest(clip, own)
        assert after == before, sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        written = {p.name for p in clip.iterdir() if p.is_file()} - {k for k in before if "/" not in k}
        assert written == own, written



REAL_CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
# Measured on main e8cabb2 (no new QC reasons) with the real loader/mask path:
# 269 rows kept, 144 masked, 125 rows with driving_target_valid, 18 rows with lane labels.
# Those 144/125 numbers hold only when no west_coast_usa road dump sits beside the
# clip (as on this host). With the dump present, PR and main-with-map both give
# 146 masked / 123 driving_valid (lane rows stay 18). See
# test_map_none_road_dump_matches_map_set_masks.
REAL_CLIP000_MAIN = {"masked": 144, "driving_valid": 125, "lane_rows": 18, "lane_rows_unmasked": 27}


def test_real_clip000_mask_path_matches_main() -> None:
    """Fix 1 real-clip regression: clip_000 (state map=None on 269/269) keeps the label rows main keeps.

    The 144 masked / 125 driving_valid pin holds only when no west_coast_usa
    road dump is beside the clip. With that dump, the same path is 146 / 123
    (lane rows stay 18) — equal to main once the map is filled in.
    """
    if not (REAL_CLIP000 / "state.jsonl").is_file():
        gvd_test_env.skip_check("real_clip000_mask_path", f"{REAL_CLIP000} not on this host")
        return
    import numpy as np

    from python.train.clip_qc import apply_clip_qc_masks
    from python.train.scene_loader import select_training_rows
    from python.train.scene_net import labels_for_row
    from python.train.strip_sources import load_multi_source_rows

    state_rows, _meta = load_multi_source_rows([REAL_CLIP000])
    assert len(state_rows) == 269 and all(r.get("map") is None for r in state_rows)
    rows, _missing, _ex = select_training_rows(REAL_CLIP000, state_rows, cams=("main",))

    def lane_rows(rs):
        return sum(int(bool(np.asarray(labels_for_row(r)["lane_gt_valid"])[:-1].any())) for r in rs)

    assert lane_rows(rows) == REAL_CLIP000_MAIN["lane_rows_unmasked"]
    qc = apply_clip_qc_masks(state_rows, rows, root=REAL_CLIP000)
    drv = sum(int(float(labels_for_row(r)["driving_target_valid"]) > 0.5) for r in rows)
    assert qc["masked_rows"] == REAL_CLIP000_MAIN["masked"], qc["masked_rows"]
    assert drv == REAL_CLIP000_MAIN["driving_valid"], drv
    assert lane_rows(rows) == REAL_CLIP000_MAIN["lane_rows"], lane_rows(rows)
    assert not qc["reason_counts"].get("map_missing") and not qc["reason_counts"].get("off_road")



def test_map_none_road_dump_matches_map_set_masks() -> None:
    """Pin: a map=None clip with a road dump beside it gets the same
    wrong_way / over_line_corner masks as the same rows with ``map`` set.

    apply_clip_qc_masks resolves the clip map from clip_tags so the dump is
    found; those two reasons are pre-existing masks, not QC flags. The
    real-clip 144 masked / 125 driving_valid figure for clip_000 holds only
    when no dump is beside it (146 masked / 123 driving_valid with the
    west_coast_usa dump; lane rows stay 18).
    """
    import copy

    from python.train.clip_qc import apply_clip_qc_masks

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_map_none_dump"
        clip.mkdir()
        _write_road(clip / "synth_map.json.gz", width_m=8.0)
        rows: list[dict] = []
        # i=0..9: right-lane +Y, gentle curve — neither reason.
        for i in range(10):
            rows.append(
                _make_row(
                    i, 100.0 + i * 0.2, 2.0, float(i * 2),
                    map_name=None, speed=10.0, yaw=0.0, yaw_rate=0.02,
                    road={"road_id": "1"},
                )
            )
        # i=10..14: +Y on the left side — two-way opposing lane = wrong_way.
        for i in range(10, 15):
            rows.append(
                _make_row(
                    i, 100.0 + i * 0.2, -2.0, float(i * 2),
                    map_name=None, speed=10.0, yaw=0.0, yaw_rate=0.02,
                    road={"road_id": "1"},
                )
            )
        # i=15..19: tight curve on the centerline — over_line_corner.
        for i in range(15, 20):
            rows.append(
                _make_row(
                    i, 100.0 + i * 0.2, 0.0, float(i * 2),
                    map_name=None, speed=10.0, yaw=0.0, yaw_rate=0.4,
                    road={"road_id": "1"},
                )
            )
        _write_jsonl(clip / "state.jsonl", rows)
        (clip / "clip_tags.json").write_text(
            json.dumps({"kind": "gvd_clip_tags", "map": "synth_map", "quality": "train", "reasons": []}),
            encoding="utf-8",
        )

        def _reason_sets(src: list[dict]) -> tuple[dict[str, int], set[int], set[int]]:
            state = copy.deepcopy(src)
            kept = copy.deepcopy(src)
            qc = apply_clip_qc_masks(state, kept, root=clip, warmup_s=0.0, settle_s=0.0)
            ww: set[int] = set()
            ol: set[int] = set()
            for rec in state:
                reasons = rec.get("clip_qc_reasons") or []
                if "wrong_way" in reasons:
                    ww.add(int(rec["i"]))
                if "over_line_corner" in reasons:
                    ol.add(int(rec["i"]))
            counts = {
                "wrong_way": int(qc["reason_counts"].get("wrong_way") or 0),
                "over_line_corner": int(qc["reason_counts"].get("over_line_corner") or 0),
            }
            return counts, ww, ol

        none_counts, none_ww, none_ol = _reason_sets(rows)
        filled = [dict(r, map="synth_map") for r in rows]
        set_counts, set_ww, set_ol = _reason_sets(filled)
        assert none_ww and none_ol, (none_ww, none_ol)
        assert none_counts == set_counts, (none_counts, set_counts)
        assert none_ww == set_ww, (none_ww, set_ww)
        assert none_ol == set_ol, (none_ol, set_ol)
        assert all(r.get("map") is None for r in rows), "source rows keep map=None"


def test_d5_offroad_frames_get_no_sharp_curve_credit_default_mode() -> None:
    """D5: D1-geometric and gt.off_road frames get no sharp_curve credit in default mode.

    Uses a road that is not None so D4 does not independently block credit.
    off_road lives in flags, not reasons, unless enforce_flags is set; both
    classify_clip and analyze_clip must read flags (a reasons lookup would
    credit these frames).
    """
    from python.train.clip_qc import analyze_clip

    d1_is = {10, 11, 12}
    gt_is = {20, 21, 22}
    off_is = d1_is | gt_is

    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip_d5_flags"
        clip.mkdir()
        _write_road(clip / "west_coast_usa.json.gz", width_m=8.0)
        rows: list[dict] = []
        for i in range(80):
            x, speed, yr = 0.0, 10.0, 0.02
            if i in d1_is:
                # Geometrically off the pavement (x=6 > half-width 4), tight r=3 m.
                x, speed, yr = 6.0, 6.0, 6.0 / 3.0
            elif i in gt_is:
                # On the pavement, tight r=3 m; gt.off_road is the only off-road signal.
                speed, yr = 6.0, 6.0 / 3.0
            rows.append(
                _make_row(
                    i, 100.0 + i * 0.2, x, float(i * 2),
                    speed=speed, yaw_rate=yr, road={"road_id": "1"},
                )
            )
        _write_jsonl(clip / "state.jsonl", rows)
        _write_jsonl(
            clip / "gt.jsonl",
            [{"i": i, "off_road": (i in gt_is)} for i in range(80)],
        )
        (clip / "clip_tags.json").write_text(
            json.dumps({
                "kind": "gvd_clip_tags",
                "map": "west_coast_usa",
                "edge_case": "sharp_curve",
                "edge_case_observed": True,
                "edge_case_note": "sharp_curve: tightest radius 3 m (need <= 50 m)",
                "quality": "train",
                "reasons": [],
                "duration_s": 16.0,
            }),
            encoding="utf-8",
        )
        # Default mode: no enforce_flags.
        res = analyze_clip(clip, check_images=False, warmup_s=0.0, settle_s=0.0)
        by = _by_i(res)
        for i in off_is:
            assert "off_road" in by[i]["flags"], (i, by[i]["flags"])
            assert "off_road" not in (by[i]["reasons"] or []), (i, by[i]["reasons"])
            assert rows[i].get("road") == {"road_id": "1"}
        for i in (0, 40):
            assert "off_road" not in by[i]["flags"], (i, by[i]["flags"])

        # analyze_clip site
        curve = res.get("sharp_curve") or {}
        assert curve.get("observed") is False, curve
        assert curve.get("i") not in off_is, curve

        # classify_clip site
        assert "edge_case_not_observed" in res["reason_codes"], res["reason_codes"]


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
        test_q1_mask_path_keeps_labels_and_flags_never_mask,
        test_apply_masks_on_map_none_rows_resolves_clip_map,
        test_enforce_flags_is_explicit_and_map_missing_never_enforceable,
        test_sidecars_stay_byte_identical,
        test_real_clip000_mask_path_matches_main,
        test_map_none_road_dump_matches_map_set_masks,
        test_d5_offroad_frames_get_no_sharp_curve_credit_default_mode,
        test_hand_rule_pins_untouched,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"[test_clip_qc_flags] {len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
