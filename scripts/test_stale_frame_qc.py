#!/usr/bin/env python3
"""Stale-frame QC on recording-shaped input (no real clips needed).

The clip is written by the recorder's own writer (``RawFrameWriter``: lossless PNG per
camera, ``state.jsonl`` rows with the ``cams.<id>`` schema incl. ``t`` / ``sensor_t``
capture stamps), so the schema is the one ``collect_scene_lanes.py`` produces.

Rules under test:
* every one of the eight rig cameras is hashed and reported;
* only the MAIN camera is the training mask (``stale_frame``);
* a duplicate on one aux camera is reported, not masked;
* labels and sidecars are never rewritten.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gvd_test_env  # noqa: E402,F401
from python.data.raw_frames import RawFrameWriter  # noqa: E402
from python.sensors.cameras import CAM_IDS  # noqa: E402
from python.train.clip_qc import analyze_clip, apply_clip_qc_masks, write_clip_qc  # noqa: E402

N_ROWS = 40
HZ = 5.0
SHAPE = (24, 32, 3)


def _frame(cam: str, i: int, salt: int = 0) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(f"{cam}:{i}:{salt}".encode()).digest()[:8], "little")
    return np.random.default_rng(seed).integers(0, 256, SHAPE, dtype=np.uint8)


def make_clip(root: Path, dups: dict[str, list[int]], *, nudge: dict[str, list[int]] | None = None) -> Path:
    """Moving ego, 40 rows at 5 Hz, all 8 cams every row.

    ``dups[cam]`` lists row indices whose image is a byte copy of the previous row's.
    ``nudge[cam]`` lists rows whose image is the previous one with one pixel changed by 1
    (a stall that was re-encoded / not byte-identical).
    """
    nudge = nudge or {}
    writer = RawFrameWriter(root, [])
    prev: dict[str, np.ndarray] = {}
    t0 = 1_800_000_000.0
    speed = 10.0
    for i in range(N_ROWS):
        t = t0 + i / HZ
        frames = {}
        stamps = {}
        for k, cam in enumerate(CAM_IDS):
            if i in dups.get(cam, []) and cam in prev:
                img = prev[cam].copy()
            elif i in nudge.get(cam, []) and cam in prev:
                img = prev[cam].copy()
                img[0, 0, 0] = np.uint8((int(img[0, 0, 0]) + 1) % 256)
            else:
                img = _frame(cam, i)
            prev[cam] = img
            frames[cam] = img
            cam_wall = t - 0.004 + 0.0003 * k  # read time, before the vehicle read
            stamps[cam] = {
                "wall": cam_wall,
                "sensor_t": cam_wall - 0.012,  # capture stamp
                "mono_before": 5000.0 + i / HZ,
                "mono_after": 5000.0 + i / HZ + 0.001,
            }
        y = i * speed / HZ
        writer.write(
            frames,
            t=t,
            timestamps=stamps,
            ego={
                "pos": [0.0, y, 0.0],
                "vel": [0.0, speed, 0.0],
                "dir": [0.0, 1.0, 0.0],
                "speed_mps": speed,
                "yaw_rate": 0.0,
                "sim_t": t - t0,
            },
            wheel={"steer": 0.0},
            pedals={"throttle": 0.3, "brake": 0.0},
            tech={"lanes": [], "curbs": [], "objects": [], "signs": [], "lane_gt": [0.0] * 13 + [1.0]},
            driver="beamng_ai",
            tags={"map": "west_coast_usa", "segment": 0, "settle": False, "stall": False, "recover": False},
        )
    writer.close()
    return root


def _stale_is(result: dict) -> list[int]:
    return [int(r["i"]) for r in result["rows"] if "stale_frame" in (r.get("reasons") or [])]


def _state_rows(clip: Path) -> list[dict]:
    return [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]


def _snapshot(clip: Path) -> dict:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(clip.glob("*.jsonl"))
    }


def test_schema_is_recorder_shaped() -> None:
    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {})
        rows = _state_rows(clip)
        assert len(rows) == N_ROWS
        assert set(rows[0]["cams"]) == set(CAM_IDS)
        cam = rows[3]["cams"]["main"]
        assert cam["t"] is not None and cam["sensor_t"] is not None
        assert cam["t"] < rows[3]["t"], "cams.t is the read time, before row.t"
        assert (clip / cam["file"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_aux_only_dup_reported_not_masked() -> None:
    """A duplicate on ONE aux cam (pillarL, rows 12 and 25): reported for that cam only, not masked."""
    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {"pillarL": [12, 25]})
        before = _snapshot(clip)
        res = analyze_clip(clip, check_images=False)
        cams = res["stale_frames"]["cameras"]
        assert set(cams) == set(CAM_IDS), sorted(cams)  # all eight reported
        for cam in CAM_IDS:
            assert cams[cam]["hashed"] == N_ROWS and cams[cam]["missing_file"] == 0, (cam, cams[cam])
        assert cams["pillarL"]["stale_is"] == [12, 25]
        assert all(cams[c]["stale_n"] == 0 for c in CAM_IDS if c != "pillarL")
        assert res["stale_frames"]["mask_is"] == []  # main-only rule: nothing masked
        assert _stale_is(res) == []
        assert res["reason_counts"].get("stale_frame", 0) == 0
        stats = apply_clip_qc_masks(_state_rows(clip), _state_rows(clip), root=clip)
        assert "stale_frame" not in [k for k, v in stats["reason_counts"].items() if v]
        assert _snapshot(clip) == before, "labels and sidecars unchanged"


def test_main_dup_masked_and_all_cams_reported() -> None:
    """Main dup on rows 10 and 21 plus a wide dup on 21 and a rear dup on 30: main masked, others reported."""
    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {"main": [10, 21], "wide": [21], "rear": [30]})
        before = _snapshot(clip)
        res = analyze_clip(clip, check_images=False)
        cams = res["stale_frames"]["cameras"]
        assert set(cams) == set(CAM_IDS)
        assert cams["main"]["stale_is"] == [10, 21]
        assert cams["wide"]["stale_is"] == [21]
        assert cams["rear"]["stale_is"] == [30]
        assert sum(cams[c]["stale_n"] for c in CAM_IDS) == 4
        assert _stale_is(res) == [10, 21]  # main only
        assert res["reason_counts"]["stale_frame"] == 2
        for r in res["rows"]:
            assert ("stale_frame" in r["reasons"]) == (r["i"] in (10, 21)), r["i"]
            if r["i"] in (10, 21):
                assert r["masked"] is True
        rows = _state_rows(clip)
        kept = [dict(r) for r in rows]
        stats = apply_clip_qc_masks(rows, kept, root=clip)
        assert {10, 21} <= set(stats["masked_ids"])
        for r in rows:
            has = "stale_frame" in (r.get("clip_qc_reasons") or [])
            assert has == (r["i"] in (10, 21)), r["i"]
            if has:
                assert r.get("clip_qc_masked") is True
        assert "stale_frame" not in (rows[30].get("clip_qc_reasons") or [])  # rear-only dup
        assert _snapshot(clip) == before


def test_write_qc_does_not_touch_sidecars() -> None:
    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {"main": [10]})
        before = _snapshot(clip)
        res = analyze_clip(clip, check_images=False)
        write_clip_qc(clip, res)
        after = _snapshot(clip)
        assert all(after[k] == v for k, v in before.items()), "state/gt sidecars rewritten"
        mask = [json.loads(l) for l in (clip / "clip_qc_mask.jsonl").read_text().splitlines() if l.strip()]
        assert {m["i"] for m in mask if "stale_frame" in m.get("reasons", [])} == {10}


def test_not_byte_identical_stall_is_missed() -> None:
    """Documented limit: sha256 only sees byte-identical files. A stall that differs by one
    pixel value (re-encoded / lossy) is not reported."""
    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {}, nudge={"main": [10]})
        res = analyze_clip(clip, check_images=False)
        assert res["stale_frames"]["mask_is"] == []


def test_mutants_hash_and_main_mask() -> None:
    from python.train import stale_frame_qc as sf

    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {"main": [10, 21], "pillarL": [12]})
        rows = _state_rows(clip)
        real = sf.stale_frame_report(clip, rows)
        assert real["mask_is"] == [10, 21]
        orig = sf.frame_signature
        n = [0]

        def unique(_p: Path) -> str:
            n[0] += 1
            return f"u{n[0]}"

        sf.frame_signature = unique  # type: ignore[assignment]
        try:
            assert sf.stale_frame_report(clip, rows)["mask_is"] == []  # mutant: never equal
        finally:
            sf.frame_signature = orig
        sf.frame_signature = lambda _p: "same"  # type: ignore[assignment]
        try:
            assert len(sf.stale_frame_report(clip, rows)["mask_is"]) == N_ROWS - 1  # mutant: always equal
        finally:
            sf.frame_signature = orig
        # mutant: mask taken from any camera would also mask row 12 (pillarL only)
        any_cam = sorted({i for c in real["cameras"].values() for i in c["stale_is"]})
        assert any_cam == [10, 12, 21] and real["mask_is"] != any_cam
        # mutant: previous-row check ignoring adjacency (compare to last seen) is not used: a gap resets
        assert sf.stale_frame_report(clip, rows[:5])["mask_is"] == []


def test_signature_is_pixel_not_file_bytes() -> None:
    """File-bytes and pixel signature agree on an identical re-saved PNG; a changed pixel differs."""
    import cv2

    from python.train.stale_frame_qc import frame_signature

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        img = _frame("main", 3)
        ok, b1 = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
        ok2, b9 = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
        assert ok and ok2 and b1.tobytes() != b9.tobytes(), "re-save must change the encoded bytes"
        (d / "a.png").write_bytes(b1.tobytes())
        (d / "b.png").write_bytes(b9.tobytes())
        assert hashlib.sha256((d / "a.png").read_bytes()).hexdigest() != hashlib.sha256((d / "b.png").read_bytes()).hexdigest()
        sig = frame_signature(d / "a.png")
        assert sig == frame_signature(d / "b.png") == frame_signature(img) == frame_signature(str(d / "a.png"))
        np.save(d / "c.npy", img)
        assert frame_signature(d / "c.npy") == sig
        other = img.copy()
        other[0, 0, 0] = np.uint8((int(other[0, 0, 0]) + 1) % 256)
        assert frame_signature(other) != sig
        # same bytes, different shape or dtype must not collide
        assert frame_signature(img.reshape(SHAPE[0] * 2, SHAPE[1] // 2, 3)) != sig
        assert frame_signature(img.astype(np.int8)) != sig
        (d / "bad.png").write_bytes(b"not a png")
        assert frame_signature(d / "bad.png").startswith("bytes:")


def test_resaved_duplicate_is_still_a_duplicate() -> None:
    """A main duplicate whose second PNG was re-saved at another compression level is still stale."""
    import cv2

    with tempfile.TemporaryDirectory() as td:
        clip = make_clip(Path(td) / "c", {"main": [10]})
        rows = _state_rows(clip)
        f = clip / rows[10]["cams"]["main"]["file"]
        img = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
        f.write_bytes(buf.tobytes())
        res = analyze_clip(clip, check_images=False)
        assert res["stale_frames"]["mask_is"] == [10]


def main() -> int:
    tests = [
        test_schema_is_recorder_shaped,
        test_aux_only_dup_reported_not_masked,
        test_main_dup_masked_and_all_cams_reported,
        test_write_qc_does_not_touch_sidecars,
        test_not_byte_identical_stall_is_missed,
        test_mutants_hash_and_main_mask,
        test_signature_is_pixel_not_file_bytes,
        test_resaved_duplicate_is_still_a_duplicate,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"[test_stale_frame_qc] {len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
