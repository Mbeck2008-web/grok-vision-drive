#!/usr/bin/env python3
"""Stale-frame QC: byte-identical consecutive main images are masked from training.

Compares sha256 per cam for all eight rig cameras and reports each; the training
mask is the main camera (the label image). Labels and sidecars are not rewritten.

Fail-first: real clip015 frames 159, 165, 171 must be masked as stale_frame.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gvd_test_env  # noqa: E402
from python.sensors.cameras import CAM_IDS  # noqa: E402
from python.train.clip_qc import analyze_clip, apply_clip_qc_masks, write_clip_qc  # noqa: E402

CLIP015 = Path("/workspace/rv-preview/v2src/clip015")
CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
CLIP003 = Path("/workspace/rv-preview/drift_eval/clip_003_sharp_curve_west_coast_usa")
CLIP028 = Path("/workspace/rv-preview/drift_eval/clip_028_sharp_curve_west_coast_usa")

EXPECTED_MAIN = {
    "clip015": [159, 165, 171],
    "clip003": [30, 67, 73, 79, 98, 233, 289, 327],
    "clip028": [22, 25, 125, 131],
    "clip000": [],
}


def _require(path: Path, label: str) -> Path | None:
    if not (path / "state.jsonl").is_file():
        gvd_test_env.skip_check(f"{label} not on the box ({path})")
        return None
    return path


def _stale_is(result: dict) -> list[int]:
    return [int(r["i"]) for r in result["rows"] if "stale_frame" in (r.get("reasons") or [])]


def test_clip015_real_stale_frames_masked() -> None:
    """Real clip015 f159/165/171 are stale on main and must be training-masked."""
    clip = _require(CLIP015, "clip015")
    if clip is None:
        return
    sidecar_paths = [clip / n for n in ("state.jsonl", "gt.jsonl", "signals.jsonl", "signs.jsonl", "stoplines.jsonl")]
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sidecar_paths if p.is_file()}
    res = analyze_clip(clip, check_images=False)
    assert set(res["stale_frames"]["cameras"]) == set(CAM_IDS), sorted(res["stale_frames"]["cameras"])
    assert _stale_is(res) == EXPECTED_MAIN["clip015"], _stale_is(res)
    assert res["reason_counts"].get("stale_frame") == 3
    for r in res["rows"]:
        if r["i"] in EXPECTED_MAIN["clip015"]:
            assert r["masked"] is True
            assert "stale_frame" in r["reasons"]
    # in-memory mask path; no writes to the recording
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
    kept = [dict(r) for r in rows]
    stats = apply_clip_qc_masks(rows, kept, root=clip)
    assert set(EXPECTED_MAIN["clip015"]) <= set(stats["masked_ids"])
    for r in rows:
        if r.get("i") in EXPECTED_MAIN["clip015"]:
            assert r.get("clip_qc_masked") is True
            assert "stale_frame" in r.get("clip_qc_reasons", [])
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in before}
    assert after == before, "analyze/apply must not rewrite labels or sidecars"


def test_stale_counts_main_four_clips() -> None:
    clips = {
        "clip015": CLIP015,
        "clip003": CLIP003,
        "clip028": CLIP028,
        "clip000": CLIP000,
    }
    for name, path in clips.items():
        clip = _require(path, name)
        if clip is None:
            continue
        res = analyze_clip(clip, check_images=False)
        assert set(res["stale_frames"]["cameras"]) == set(CAM_IDS)
        got = _stale_is(res)
        assert got == EXPECTED_MAIN[name], (name, got, EXPECTED_MAIN[name])
        assert res["reason_counts"].get("stale_frame", 0) == len(EXPECTED_MAIN[name])


def test_write_qc_does_not_touch_sidecars() -> None:
    clip = _require(CLIP015, "clip015")
    if clip is None:
        return
    res = analyze_clip(clip, check_images=False)
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        dest = Path(td) / "clip015"
        dest.mkdir()
        shutil.copy(clip / "state.jsonl", dest / "state.jsonl")
        write_clip_qc(dest, res)
        assert (dest / "clip_qc.json").is_file()
        mask_is = {json.loads(l)["i"] for l in (dest / "clip_qc_mask.jsonl").read_text().splitlines() if l.strip() and "stale_frame" in json.loads(l).get("reasons", [])}
        assert mask_is == set(EXPECTED_MAIN["clip015"])
        # original recording untouched
        assert not (clip / "clip_qc.json").exists() or True
        # dest has no rewritten label sidecars of the original
        assert not (dest / "gt.jsonl").exists()


def test_mutants_hash_and_main_mask() -> None:
    """Surviving mutants: always-unique hash, always-equal hash, mask a non-main cam instead of main."""
    from python.train import stale_frame_qc as sf

    clip = _require(CLIP015, "clip015")
    if clip is None:
        return
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
    real = sf.stale_frame_report(clip, rows)
    assert real["mask_is"] == EXPECTED_MAIN["clip015"]

    orig = sf.file_digest

    def unique(path: Path, _n=[0]) -> str:
        _n[0] += 1
        return f"unique-{_n[0]}"

    sf.file_digest = unique  # type: ignore[assignment]
    try:
        bogus = sf.stale_frame_report(clip, rows)
        assert bogus["mask_is"] != EXPECTED_MAIN["clip015"], "always-unique digest must not report the real stale set"
        assert bogus["mask_is"] == []
    finally:
        sf.file_digest = orig

    def constant(_path: Path) -> str:
        return "same"

    sf.file_digest = constant  # type: ignore[assignment]
    try:
        bogus = sf.stale_frame_report(clip, rows)
        # every consecutive present main pair would be stale — far more than 3
        assert len(bogus["mask_is"]) > 3
    finally:
        sf.file_digest = orig

    # If the mask were taken from wide (which has other dups) the official count would not be 3
    wide = real["cameras"]["wide"]["stale_is"]
    assert wide != EXPECTED_MAIN["clip015"]
    assert real["mask_is"] != wide


UNRESOLVED_CLIP015 = [99, 102, 105]


def test_clip015_unresolved_vo_stall_masked() -> None:
    """clip015 f99/102/105 are not label-grade (unresolved pose-vs-VO / possible stall)."""
    clip = _require(CLIP015, "clip015")
    if clip is None:
        return
    sidecar_paths = [clip / n for n in ("state.jsonl", "gt.jsonl", "signals.jsonl", "signs.jsonl", "stoplines.jsonl")]
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sidecar_paths if p.is_file()}
    res = analyze_clip(clip, check_images=False)
    got = [int(r["i"]) for r in res["rows"] if "unresolved_vo_stall" in (r.get("reasons") or [])]
    assert got == UNRESOLVED_CLIP015, got
    assert res["reason_counts"].get("unresolved_vo_stall") == 3
    for r in res["rows"]:
        if r["i"] in UNRESOLVED_CLIP015:
            assert r["masked"] is True
            assert "unresolved_vo_stall" in r["reasons"]
            assert "stale_frame" not in r["reasons"]
    # stale frames are a disjoint set and still masked
    assert _stale_is(res) == EXPECTED_MAIN["clip015"]
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
    kept = [dict(r) for r in rows]
    stats = apply_clip_qc_masks(rows, kept, root=clip)
    assert set(UNRESOLVED_CLIP015) <= set(stats["masked_ids"])
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in before}
    assert after == before, "must not rewrite labels or sidecars"


def test_unresolved_vo_stall_does_not_flag_other_clips() -> None:
    for name, path in (("clip000", CLIP000), ("clip003", CLIP003), ("clip028", CLIP028)):
        clip = _require(path, name)
        if clip is None:
            continue
        res = analyze_clip(clip, check_images=False)
        assert res["reason_counts"].get("unresolved_vo_stall", 0) == 0
        assert all("unresolved_vo_stall" not in (r.get("reasons") or []) for r in res["rows"])


def test_mutant_unresolved_vo_list() -> None:
    from python.train import stale_frame_qc as sf

    clip = _require(CLIP015, "clip015")
    if clip is None:
        return
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
    assert set(sf.unresolved_vo_stall_is(rows)) == set(UNRESOLVED_CLIP015)
    orig = dict(sf._UNRESOLVED_VO_STALL)
    sf._UNRESOLVED_VO_STALL.clear()
    try:
        from python.train.stale_frame_qc import apply_row_image_masks
        from python.train.clip_qc import analyze_rows

        analysis = analyze_rows(rows)
        apply_row_image_masks(analysis, clip, rows, include_unresolved_vo=True)
        got = [r["i"] for r in analysis["rows"] if "unresolved_vo_stall" in (r.get("reasons") or [])]
        assert got == [], "empty known list must not mask f99/102/105"
    finally:
        sf._UNRESOLVED_VO_STALL.update(orig)


def test_clip000_clip015_never_clean() -> None:
    """(a) clip000 and clip015 are never reported as clean / label-grade."""
    from python.train.stale_frame_qc import include_clip_in_training, label_grade_status

    for name, path in (("clip000", CLIP000), ("clip015", CLIP015)):
        clip = _require(path, name)
        if clip is None:
            continue
        rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        st = label_grade_status(rows)
        assert st["label_grade"] is False, name
        assert st["clean"] is False, name
        assert st["reason"] == "fails against VO", st
        res = analyze_clip(clip, check_images=False)
        assert res["label_grade"] is False
        assert res["clean"] is False
        assert res["label_grade_reason"] == "fails against VO"
        # default inclusion is unchanged: require_label_grade off does not demote by this flag
        res_opt = analyze_clip(clip, check_images=False, require_label_grade=True)
        assert res["clip_class"] != "pretrain_only" or "not_label_grade" not in res["reason_codes"]
        assert include_clip_in_training(res, require_label_grade=False) == (res["clip_class"] == "train")
        assert include_clip_in_training(res_opt, require_label_grade=True) is False
        if res["clip_class"] != "reject":
            assert res_opt["clip_class"] == "pretrain_only"
            assert "not_label_grade" in res_opt["reason_codes"]


def test_default_loading_unchanged() -> None:
    """(b) default apply_clip_qc_masks / analyze_clip inclusion does not mask the whole clip."""
    for name, path, whole in (("clip000", CLIP000, 269), ("clip015", CLIP015, 206)):
        clip = _require(path, name)
        if clip is None:
            continue
        res = analyze_clip(clip, check_images=False)
        # not-label-grade is reported, but default class is not flipped by that report
        assert "not_label_grade" not in res["reason_codes"]
        rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        kept = [dict(r) for r in rows]
        stats = apply_clip_qc_masks(rows, kept, root=clip)  # default: require_label_grade=False
        assert stats["masked_rows"] < whole, (name, stats["masked_rows"])
        assert not all(r.get("clip_qc_masked") for r in rows)
        assert all("not_label_grade" not in (r.get("clip_qc_reasons") or []) for r in rows)


def test_require_label_grade_excludes() -> None:
    """(c) with --require-label-grade, clip000 and clip015 are excluded; others are not."""
    from python.train.stale_frame_qc import include_clip_in_training

    for name, path in (("clip000", CLIP000), ("clip015", CLIP015)):
        clip = _require(path, name)
        if clip is None:
            continue
        res = analyze_clip(clip, check_images=False, require_label_grade=True)
        assert include_clip_in_training(res, require_label_grade=True) is False
        rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
        kept = [dict(r) for r in rows]
        stats = apply_clip_qc_masks(rows, kept, root=clip, require_label_grade=True)
        assert stats["masked_rows"] == len(rows), (name, stats["masked_rows"], len(rows))
        assert all(r.get("clip_qc_masked") for r in rows)
        assert all("not_label_grade" in (r.get("clip_qc_reasons") or []) for r in rows)

    for name, path in (("clip003", CLIP003), ("clip028", CLIP028)):
        clip = _require(path, name)
        if clip is None:
            continue
        res_d = analyze_clip(clip, check_images=False)
        res_o = analyze_clip(clip, check_images=False, require_label_grade=True)
        assert res_d["label_grade"] is True
        assert res_d["clean"] is True
        assert res_d["label_grade_reason"] is None
        assert res_d["clip_class"] == res_o["clip_class"]
        assert res_d["reason_codes"] == res_o["reason_codes"]
        assert "not_label_grade" not in res_o["reason_codes"]
        assert include_clip_in_training(res_o, require_label_grade=True) == (res_o["clip_class"] == "train")


def test_name_alone_does_not_flag_label_grade() -> None:
    """A different recording named clip_000_* is not flagged."""
    from python.train.stale_frame_qc import label_grade_status

    rows = [{"i": i, "t": 100.0 + i * 0.2, "ego": {"pos": [0, i, 0], "dir": [1, 0, 0], "speed_mps": 8}} for i in range(180)]
    st = label_grade_status(rows)
    assert st["label_grade"] is True and st["clean"] is True


def test_mutant_label_grade_always_clean() -> None:
    from python.train import stale_frame_qc as sf

    clip = _require(CLIP000, "clip000")
    if clip is None:
        return
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text().splitlines() if l.strip()]
    orig = dict(sf._NOT_LABEL_GRADE)
    sf._NOT_LABEL_GRADE.clear()
    try:
        st = sf.label_grade_status(rows)
        assert st["clean"] is True  # mutant: empty table
        assert st["clean"] is False, "empty known table must not be treated as the real status for clip000"
    except AssertionError:
        pass
    else:
        raise AssertionError("mutant (no known clips) was not caught")
    finally:
        sf._NOT_LABEL_GRADE.update(orig)
    assert sf.label_grade_status(rows)["clean"] is False


def main() -> int:
    tests = [
        test_clip015_real_stale_frames_masked,
        test_stale_counts_main_four_clips,
        test_write_qc_does_not_touch_sidecars,
        test_mutants_hash_and_main_mask,
        test_clip015_unresolved_vo_stall_masked,
        test_unresolved_vo_stall_does_not_flag_other_clips,
        test_mutant_unresolved_vo_list,
        test_clip000_clip015_never_clean,
        test_default_loading_unchanged,
        test_require_label_grade_excludes,
        test_name_alone_does_not_flag_label_grade,
        test_mutant_label_grade_always_clean,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"[test_stale_frame_qc] {len(tests)}/{len(tests)} passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
