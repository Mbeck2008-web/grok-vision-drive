#!/usr/bin/env python3
"""Offline checks for scripts/rv_diffuse_make_pairs.py (RV render vs real camera frame pairs for the RV diffusion smoother).

P1 shapes / dtypes: rv HxWx3 uint8, valid HxW uint8 {0,1}, target HxWx3 uint8; H and W both divisible by 64 (default 256, option 512).
P2 exact time: the target frame must be stored at the render tick row; an off-by-one-row target is rejected, a target whose measured
   dt exceeds the pre-registered threshold is rejected, a missing target frame is skipped with a counted reason.
P3 split by clip, never by frame: no clip in both splits; a shard whose clip is on the wrong side is caught.
P4 meta json keys (clip, t, cam, source_cams, dt_s, ...), dt_s is the MEASURED mono-clock offset, not a string compare.
P5 held-out target camera: the target cam never feeds the render (contributing cams, world memory, files read); the runtime guard fires if it would.
P6 optional keys mem_valid / label and has_mem / has_label; frozen split manifest + sha256.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None

import rv_diffuse_make_pairs as MP  # noqa: E402
from test_rv_far_preview import CAMS, FAR_M, H, ROWS, W, build_clip  # noqa: E402

T_ROW0, T_STEP = 100.0, 0.5
MONO0 = 1000.0
CAM_MONO_OFFSET = {"narrow": 0.0, "main": 0.0, "wide": 0.0, "pillarL": 0.02, "pillarR": 0.02, "repeatL": 0.05, "repeatR": 0.05, "rear": 0.05, "chase": 0.04}


def build_mini(root: Path, name: str = "clipA") -> Path:
    """The test_rv_far_preview synthetic 8-cam clip + per-frame timing (t, mono_before/after) + a 'chase' camera that is not in the rig."""
    from python.viz.reality_view_c import camera_from_angles

    clip = build_clip(root / name)
    cj = json.loads((clip / "cameras.json").read_text())
    p = camera_from_angles("chase", (0.0, -6.0, 3.0), 0.0, -10.0, 50.0, W, H)
    cj["cameras"].append({"id": "chase", "pos_m": [0.0, -6.0, 3.0], "yaw_deg": 0.0, "pitch_deg": -10.0, "fov_v": 50.0, "far_m": FAR_M,
                          "resolution": [W, H], "direction": list(p.fwd), "up": list(p.up),
                          "intrinsics": {"model": "pinhole", "fx": p.fx, "fy": p.fy, "cx": p.cx, "cy": p.cy}})
    (clip / "cameras.json").write_text(json.dumps(cj))
    rgb = np.random.default_rng(3).integers(40, 220, (H, W, 3), dtype=np.uint8)
    rows = [json.loads(line) for line in (clip / "state.jsonl").open()]
    for r in rows:
        i = r["i"]
        if i % 2 == 0:
            for kind, arr in (("", rgb), ("_depth", np.full((H, W), 4000, np.uint16)), ("_sem", np.full((H, W), 2, np.uint8))):
                rel = f"raw/chase{kind}/000/{i:06d}.png"
                f = clip / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                assert cv2.imwrite(str(f), arr)
                r["cams"]["chase" + kind] = {"file": rel}
        for key, ent in r["cams"].items():
            base = key.split("_")[0]
            m = MONO0 + T_STEP * i - 0.1 + CAM_MONO_OFFSET[base]
            ent.update(t=T_ROW0 + T_STEP * i - 0.1 + CAM_MONO_OFFSET[base] + 0.003, mono_before=m - 0.001, mono_after=m + 0.001)
    (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return clip


def _build(root: Path, name="clipA", split="train", cams=("pillarR", "chase"), **kw):
    clip = root / name / "clip_synth"
    if not clip.exists():
        build_mini(root, name)
    out = root / "pairs"
    stats = MP.new_stats()
    paths = MP.build_clip_pairs(clip, name, split, out, list(cams), size=kw.pop("size", 64), tick_stride=kw.pop("tick_stride", 2),
                                warm=kw.pop("warm", 3), stats=stats, trace_path=root / f"trace_{name}.jsonl", **kw)
    return clip, out, paths, stats


def test_p1_shapes_dtypes_div64() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, _, paths, stats = _build(Path(d))
        assert len(paths) >= 4, (len(paths), stats)
        for p in paths:
            z = np.load(p, allow_pickle=False)
            assert z["rv"].shape == (64, 64, 3) and z["rv"].dtype == np.uint8, (z["rv"].shape, z["rv"].dtype)
            assert z["valid"].shape == (64, 64) and z["valid"].dtype == np.uint8 and set(np.unique(z["valid"])) <= {0, 1}
            assert z["target"].shape == (64, 64, 3) and z["target"].dtype == np.uint8
            assert z["rv"].shape[0] % 64 == 0 and z["rv"].shape[1] % 64 == 0
        for ok in (64, 256, 512):
            MP.check_size(ok)
        for bad in (0, 63, 100, 130, 250):
            try:
                MP.check_size(bad)
            except ValueError:
                continue
            raise AssertionError(f"size {bad} must be refused")
        assert MP.DEFAULT_SIZE == 256


def test_p2_exact_time_rejects_off_by_one() -> None:
    with tempfile.TemporaryDirectory() as d:
        clip = build_mini(Path(d))
        rows = [json.loads(line) for line in (clip / "state.jsonl").open()]
        used = {"main": 0, "narrow": 0, "wide": 0}
        ok = MP.evaluate_pair(rows, 4, "pillarR", used)
        assert ok["accepted"] and ok["reason"] is None, ok
        assert abs(ok["dt_s"] - 0.02) < 0.005, ok  # pillarR is 0.02 s after the front cams on the mono clock
        off = MP.evaluate_pair(rows, 4, "pillarR", used, target_row=5)  # the next ROW: injected off-by-one target
        assert not off["accepted"] and off["reason"] == "target_row_mismatch", off
        off2 = MP.evaluate_pair(rows, 4, "pillarR", used, target_row=6)  # the camera's own next frame: 0.5 s later
        assert not off2["accepted"] and off2["reason"] == "target_row_mismatch", off2
        # same row, but the target frame is 0.5 s late on the mono clock: dt gate, not a string compare
        rows2 = json.loads(json.dumps(rows))
        for k in ("mono_before", "mono_after", "t"):
            rows2[4]["cams"]["pillarR"][k] += 0.5
        late = MP.evaluate_pair(rows2, 4, "pillarR", used)
        assert not late["accepted"] and late["reason"] == "dt_over_threshold" and late["dt_s"] > MP.DT_MAX_S, late
        # equal t strings but a measured offset: still rejected (wall t unchanged)
        rows3 = json.loads(json.dumps(rows))
        for k in ("mono_before", "mono_after"):
            rows3[4]["cams"]["pillarR"][k] += 0.5
        assert MP.evaluate_pair(rows3, 4, "pillarR", used)["reason"] == "dt_over_threshold"
        # no target frame on this row (pillarR is stored every 2nd row)
        miss = MP.evaluate_pair(rows, 5, "pillarR", used)
        assert not miss["accepted"] and miss["reason"] == "no_target_frame_at_tick", miss
        none = MP.evaluate_pair(rows, 4, "pillarR", {"rear": 0})
        assert none["reason"] == "no_front_source", none


def test_p2b_builder_counts_skips() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, _, paths, stats = _build(Path(d), tick_stride=1)  # odd rows have no pillarR / chase frame
        assert stats["skipped"].get("no_target_frame_at_tick", 0) >= 4, stats
        assert stats["kept"] == len(paths)
        # a frame stored one row off is never accepted by the builder
        _, _, p2, s2 = _build(Path(d), name="clipB", tick_stride=1, target_row_offset=1)
        assert not p2 and s2["skipped"].get("target_row_mismatch", 0) > 0, s2


def test_p3_split_by_clip_no_leak() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _, out, pa, _ = _build(root, "clipA", "train")
        _, _, pb, _ = _build(root, "clipB", "val")
        man = root / "split.json"
        MP.write_split_manifest(man, train=["clipA"], val=["clipB"])
        assert MP.check_split_no_leak(out, man) == {"train": ["clipA"], "val": ["clipB"], "holdout": []}
        try:
            MP.write_split_manifest(root / "bad.json", train=["clipA"], val=["clipA"])
        except ValueError:
            pass
        else:
            raise AssertionError("a clip in both splits must be refused")
        # a train-clip shard that sits ONLY under val/ (manifest says train): caught by the manifest check, not only by the cross-split check
        import shutil
        solo = root / "pairs_solo"
        (solo / "val").mkdir(parents=True)
        shutil.copy(pa[0], solo / "val" / Path(pa[0]).name)
        try:
            MP.check_split_no_leak(solo, man)
        except ValueError as e:
            assert "leak" in str(e) and "manifest" in str(e), e
        else:
            raise AssertionError("a train clip under val/ must be caught")
        # move a train shard under val/: caught
        bad = out / "val" / Path(pa[0]).name
        shutil.copy(pa[0], bad)
        try:
            MP.check_split_no_leak(out, man)
        except ValueError as e:
            assert "leak" in str(e)
        else:
            raise AssertionError("clip leak across splits must be caught")


def test_p4_meta_keys_and_measured_dt() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, _, paths, _ = _build(Path(d))
        need = {"clip", "t", "cam", "row", "size", "source_cams", "memory_source_cams", "files_read_cams", "dt_s", "dt_wall_s", "dt_src_max_abs_s",
                "has_mem", "has_label", "crop"}
        seen = set()
        for p in paths:
            m = json.loads(str(np.load(p, allow_pickle=False)["meta"]))
            assert need <= set(m), need - set(m)
            seen.add(m["cam"])
            want = CAM_MONO_OFFSET[m["cam"]]  # all front cams sit at offset 0.0
            assert abs(m["dt_s"] - want) < 0.005, (m["cam"], m["dt_s"], want)
            assert abs(m["t"] - (T_ROW0 + T_STEP * m["row"])) < 1e-6
        assert seen == {"pillarR", "chase"}, seen


def test_p5_target_cam_never_feeds_render() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _, _, paths, _ = _build(root, cams=("pillarR", "pillarL", "chase", "main"))
        assert paths
        for p in paths:
            m = json.loads(str(np.load(p, allow_pickle=False)["meta"]))
            tc = m["cam"]
            assert tc not in m["source_cams"], (tc, m["source_cams"])
            assert tc not in m["memory_source_cams"], (tc, m["memory_source_cams"])
            assert tc not in m["files_read_cams"], (tc, m["files_read_cams"])
            assert len(m["source_cams"]) >= 3  # the other cams did feed it
        # trace file: one line per candidate, with the contributing cam ids
        tr = [json.loads(x) for x in (root / "trace_clipA.jsonl").read_text().splitlines()]
        assert tr and all("source_cams" in t and "target_cam" in t for t in tr)
        # the guard is a second layer: with the rig filter off, the render would read the target cam and the guard raises
        clip = root / "clipA" / "clip_synth"
        stats = MP.new_stats()
        try:
            MP.build_clip_pairs(clip, "clipA", "train", root / "pairs2", ["main"], size=64, tick_stride=2, warm=2, stats=stats, _break_holdout=True)
        except MP.HoldoutLeak:
            pass
        else:
            raise AssertionError("holdout guard must fire when the target cam would feed the render")


def test_p6_optional_keys_and_frozen_split() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        _, _, paths, _ = _build(root)
        for p in paths:
            z = np.load(p, allow_pickle=False)
            m = json.loads(str(z["meta"]))
            assert m["has_mem"] == ("mem_valid" in z.files) and m["has_label"] == ("label" in z.files)
            if m["has_mem"]:
                assert z["mem_valid"].shape == z["valid"].shape and z["mem_valid"].dtype == np.uint8
            if m["has_label"]:
                assert z["label"].shape == z["valid"].shape and z["label"].dtype == np.uint8
        assert any(json.loads(str(np.load(p, allow_pickle=False)["meta"]))["has_label"] for p in paths)  # fixture has sem for the target cam
        _, _, p2, _ = _build(root, "clipB", label_ok=False)
        for p in p2:
            z = np.load(p, allow_pickle=False)
            assert "label" not in z.files and json.loads(str(z["meta"]))["has_label"] is False
    # the committed split is frozen: disjoint, and its sha256 matches the committed sha file
    sp = ROOT / "data" / "rv_diffuse_split.json"
    sha = ROOT / "data" / "rv_diffuse_split.sha256"
    man = MP.load_split(sp)
    assert man["train"] and man["val"] and not set(man["train"]) & set(man["val"])
    assert MP.sha256_file(sp) == sha.read_text().split()[0], "data/rv_diffuse_split.json changed: the split is frozen"


def test_p7_max_pairs_cap() -> None:
    with tempfile.TemporaryDirectory() as d:
        _, _, paths, _ = _build(Path(d), max_pairs=2)
        assert len(paths) <= 2 * 2  # per (clip, cam)


def test_p8_builder_rejects_measured_offset() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        clip = build_mini(root, "clipL")
        rows = [json.loads(line) for line in (clip / "state.jsonl").open()]
        for r in rows:  # the pillarR frames were captured 0.5 s later than the front cams; their 't' strings are untouched
            if "pillarR" in r["cams"]:
                r["cams"]["pillarR"]["mono_before"] += 0.5
                r["cams"]["pillarR"]["mono_after"] += 0.5
        (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        stats = MP.new_stats()
        paths = MP.build_clip_pairs(clip, "clipL", "train", root / "pairs", ["pillarR"], size=64, tick_stride=2, warm=2, stats=stats)
        assert paths == [] and stats["kept"] == 0, (paths, stats["skipped"])
        assert stats["skipped"].get("dt_over_threshold", 0) >= 4 and min(abs(x) for x in stats["rejected_dt"]) > 0.4, stats
        assert not list((root / "pairs").rglob("*.npz"))


def test_p9_pairs_stream_to_disk_before_next_render() -> None:
    """No accumulation: every kept pair is on disk before the next render starts, and the builder returns / keeps only paths and scalars."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        clip = build_mini(root, "clipS")
        out = root / "pairs"
        orig = MP.P.render_tick
        seen = []

        def spy(*a, **k):
            seen.append((len(list(out.rglob("*.npz"))), stats["kept"]))
            return orig(*a, **k)

        MP.P.render_tick = spy
        stats = MP.new_stats()
        try:
            paths = MP.build_clip_pairs(clip, "clipS", "train", out, ["pillarR", "chase"], size=64, tick_stride=2, warm=2, stats=stats)
        finally:
            MP.P.render_tick = orig
        assert len(paths) >= 6 and len(seen) >= 6
        assert all(files == kept for files, kept in seen), seen  # on disk == counted, before every next render
        assert all(isinstance(p, str) for p in paths)

        def scalar_only(x):
            if isinstance(x, np.ndarray):
                return False
            if isinstance(x, dict):
                return all(scalar_only(v) for v in x.values())
            if isinstance(x, (list, tuple)):
                return len(x) <= 10000 and all(scalar_only(v) for v in x)
            return True

        assert scalar_only(stats)


def test_p10_amended_dt_rule() -> None:
    """GVD 2026-12-15 6:20 AM: drop (and count) |dt_s| > 0.05 s, median |dt_s| of the kept set <= 0.035 s. The original 0.02 is recorded, not used."""
    assert MP.DT_MAX_S == 0.05 and MP.DT_MEDIAN_MAX_S == 0.035
    with tempfile.TemporaryDirectory() as d:
        clip = build_mini(Path(d))
        rows = [json.loads(line) for line in (clip / "state.jsonl").open()]
        used = {"main": 0, "narrow": 0, "wide": 0}
        for off, want in ((0.04, True), (0.049, True), (0.06, False), (0.11, False)):
            r2 = json.loads(json.dumps(rows))
            for k in ("mono_before", "mono_after"):
                r2[4]["cams"]["pillarR"][k] += off - CAM_MONO_OFFSET["pillarR"]
            ev = MP.evaluate_pair(r2, 4, "pillarR", used)
            assert ev["accepted"] is want, (off, ev)
            assert want or ev["reason"] == "dt_over_threshold"
    assert MP.dt_median_gate([0.03, -0.034, 0.0, 0.05])["ok"] is True  # median |dt| 0.0315
    assert MP.dt_median_gate([0.04, 0.04, 0.05])["ok"] is False  # median 0.04 > 0.035
    assert MP.dt_median_gate([])["ok"] is False


def test_p11_holdout_manifest_and_builder() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # empty holdout is valid (blocked on a third clip) and checks clean
        man0 = root / "m0.json"
        MP.write_split_manifest(man0, train=["clipA"], val=["clipB"], holdout=[], holdout_status="BLOCKED")
        assert MP.load_split(man0)["holdout"] == []
        # three splits, one clip each, built and checked
        _, out, _, _ = _build(root, "clipA", "train")
        _build(root, "clipB", "val")
        _, _, ph, _ = _build(root, "clipH", "holdout")
        assert ph and all("/holdout/" in p for p in ph)
        man = root / "m3.json"
        MP.write_split_manifest(man, train=["clipA"], val=["clipB"], holdout=["clipH"])
        assert MP.check_split_no_leak(out, man) == {"train": ["clipA"], "val": ["clipB"], "holdout": ["clipH"]}
        for bad in (dict(train=["x"], val=["y"], holdout=["x"]), dict(train=["x"], val=["y"], holdout=["y"]), dict(train=["x"], val=["x"], holdout=[])):
            try:
                MP.write_split_manifest(root / "bad.json", **bad)
            except ValueError:
                continue
            raise AssertionError(f"clip shared across splits must be refused: {bad}")
        # a holdout clip's shard under train/ is a leak
        import shutil
        shutil.copy(ph[0], out / "train" / Path(ph[0]).name)
        try:
            MP.check_split_no_leak(out, man)
        except ValueError as e:
            assert "leak" in str(e)
        else:
            raise AssertionError("holdout clip under train/ must be caught")


def test_p12_split_v2_frozen_and_disjoint() -> None:
    v1, v2 = ROOT / "data" / "rv_diffuse_split.json", ROOT / "data" / "rv_diffuse_split_v2.json"
    m1, m2 = MP.load_split(v1), MP.load_split(v2)
    assert m2["version"] == 2 and m2["supersedes_sha256"] == MP.sha256_file(v1)  # v1 is kept, byte for byte
    assert m2["train"] == m1["train"] and m2["val"] == m1["val"]
    assert not (set(m2["train"]) & set(m2["val"])) and not (set(m2["train"]) & set(m2["holdout"])) and not (set(m2["val"]) & set(m2["holdout"]))
    assert MP.sha256_file(v2) == (ROOT / "data" / "rv_diffuse_split_v2.sha256").read_text().split()[0], "v2 split changed: it is frozen"
    if not m2["holdout"]:
        assert str(m2.get("holdout_status", "")).startswith("BLOCKED")  # an empty holdout must say why, never pass as a holdout


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("test_rv_diffuse_pairs: all passed")


if __name__ == "__main__":
    main()
