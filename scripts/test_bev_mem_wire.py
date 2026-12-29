"""Offline tests for P7 PR-2 backend wiring of GVD-BEVMem (opt-in, default off).

CPU-only, numpy-only. Real clip checks skip cleanly when the clips are absent.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.perception import bev_mem_wire as W  # noqa: E402
from python.perception.bev_memory import BevMemorySnapshotV2, GvdBevMem  # noqa: E402
from python.viz import rv_bundle_saver as S  # noqa: E402
from python.viz import rv_clip_bundle as CB  # noqa: E402

CLIP015 = Path(os.environ.get("GVD_P7_CLIP015", "/workspace/rv-preview-run/clips/clip015"))
CLIP000 = Path(os.environ.get("GVD_P7_CLIP000", "/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa"))
BASE_REV = "1b4ed0dae161927916f8a62b77de3a67a6e8f3db"
PINNED = {
    "python/planning/path_predictor.py": "22ca3f1158ec11b25396876e063ce8b1afdc2833d65660e6377becd09648db87",
    "python/perception/pipeline.py": "b49659341ef1a2d80be3d4f736381c02406e39d91bc9f6c2d333636d32f48d14",
    "python/control/actuate.py": "3d5edfcdb4d7d98bacb98c1f6b75cf0ce9f2d79caf08c75c2eb307aa5d446126",
    "python/perception/cipv.py": "ca743f45f4e385550255c0d3d0d1d522ba86b8efaeefb038c32cc42bf34fb9b3",
}


class _Skipped(Exception):
    pass


def _skip(reason: str):
    if "PYTEST_CURRENT_TEST" in os.environ:
        import pytest  # type: ignore
        pytest.skip(reason)
    raise _Skipped(reason)


def _tree_hashes(d: Path) -> dict[str, str]:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file()}


def _base_tree(tmp: Path) -> Path | None:
    """Export the base revision's sources so the flag-off output can be compared to the pre-PR bytes."""
    dst = tmp / "base_src"
    try:
        tar = subprocess.run(["git", "-C", str(ROOT), "archive", BASE_REV, "python", "gvd"],
                             capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if tar.returncode != 0:
        return None
    dst.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-x", "-C", str(dst)], input=tar.stdout, check=True, timeout=120)
    return dst


_BASE_EXPORT = r'''
import sys, json
src, clip, out, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
sys.path.insert(0, src)
from python.viz.rv_clip_bundle import export_beamng_clip_bundle
export_beamng_clip_bundle(clip, out, cam_id="main", start_frame=0, max_frames=n, stride=8)
'''

_BASE_LOAD = r'''
import sys, json, hashlib
import numpy as np
src, bundle = sys.argv[1], sys.argv[2]
sys.path.insert(0, src)
from python.viz.rv_clip_bundle import load_clip_bundle
b = load_clip_bundle(bundle, verify_checksums=True)
h = hashlib.sha256()
for fr in b.frames:
    bm = fr.bev_memory
    for name in ("track_id", "pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "class_id", "age_s", "visible", "confidence"):
        h.update(np.ascontiguousarray(getattr(bm, name)).tobytes())
print(json.dumps({"frames": len(b.frames), "bev_sha": h.hexdigest()}))
'''


def _run_base(src: Path, code: str, *args: str) -> str:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop(W.ENV_FLAG, None)
    p = subprocess.run([sys.executable, "-c", code, str(src), *args], capture_output=True, env=env, timeout=600)
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")[-2000:]
    return p.stdout.decode("utf-8", "replace")


def _bev_sha(frames) -> str:
    h = hashlib.sha256()
    for fr in frames:
        bm = fr.bev_memory
        for name in ("track_id", "pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "class_id", "age_s", "visible", "confidence"):
            h.update(np.ascontiguousarray(getattr(bm, name)).tobytes())
    return h.hexdigest()


class _Env:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = os.environ.get(W.ENV_FLAG)
        if self.value is None:
            os.environ.pop(W.ENV_FLAG, None)
        else:
            os.environ[W.ENV_FLAG] = self.value
        return self

    def __exit__(self, *a):
        if self.old is None:
            os.environ.pop(W.ENV_FLAG, None)
        else:
            os.environ[W.ENV_FLAG] = self.old


# ------------------------------------------------------------------ flag
def test_flag_defaults_off_and_parses_strictly():
    assert W.ENV_FLAG == "GVD_P7_BEV_MEMORY"
    with _Env(None):
        assert W.bev_memory_v2_enabled() is False
        assert W.bev_memory_v2_enabled(None) is False
    for v in ("", "0", "false", "off", "no", " OFF "):
        with _Env(v):
            assert W.bev_memory_v2_enabled() is False, v
    for v in ("1", "true", "on", "yes", "TRUE"):
        with _Env(v):
            assert W.bev_memory_v2_enabled() is True, v
    with _Env("maybe"):
        try:
            W.bev_memory_v2_enabled()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid env value must raise, not silently pick a path")
    with _Env("1"):
        assert W.bev_memory_v2_enabled(False) is False  # explicit arg wins
    with _Env(None):
        assert W.bev_memory_v2_enabled(True) is True
    for bad in (1, "1", 0):
        try:
            W.bev_memory_v2_enabled(bad)
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"non-bool flag {bad!r} accepted")


def test_pinned_and_safety_files_untouched():
    for rel, want in PINNED.items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == want, f"{rel} changed"
    for rel in ("python/viz/rv_far_view.py", "scripts/rv_far_preview.py", "python/run_vision.py"):
        base = subprocess.run(["git", "-C", str(ROOT), "show", f"{BASE_REV}:{rel}"], capture_output=True)
        if base.returncode == 0:
            assert base.stdout == (ROOT / rel).read_bytes(), rel


# ------------------------------------------------------------------ perception side channel
class _FakeTracker:
    def __init__(self):
        self.calls = []
        self.tracks = [{"id": 1}]

    def update(self, dets, now):
        self.calls.append((list(dets), now))
        return list(self.tracks)

    def as_dicts(self):
        return list(self.tracks)


def _rows(n=6):
    rows = []
    for k in range(n):
        traffic = [{"id": 7, "pos": [10.0 + 0.5 * k, 3.0, 0.0], "vel": [3.0, 0.0, 0.0],
                    "dir": [1.0, 0.0, 0.0], "length_m": 4.5, "width_m": 2.0, "height_m": 1.5}]
        if k >= 3:
            traffic = []  # seen-then-hidden
        rows.append({"i": k, "t": 1.7e9 + 0.1 * k, "ego": {"sim_t": 100.0 + 0.1 * k, "pos": [0.2 * k, 0.0, 0.0]},
                     "traffic": traffic})
    return rows


def test_tap_forwards_tracker_calls_unchanged():
    inner = _FakeTracker()
    tap = W.BevMemTrackerTap(inner)
    dets = [object(), object()]
    out = tap.update(dets, 123.5)
    assert out == [{"id": 1}] and inner.calls == [(dets, 123.5)]
    assert tap.as_dicts() == inner.as_dicts()
    assert tap.snapshot() is None  # nothing observed yet


def test_tap_observes_sim_clock_and_carries_hidden():
    tap = W.BevMemTrackerTap(_FakeTracker())
    snaps = [tap.observe_row(r) for r in _rows()]
    assert all(isinstance(s, BevMemorySnapshotV2) for s in snaps)
    assert [round(s.t_s, 3) for s in snaps] == [100.0, 100.1, 100.2, 100.3, 100.4, 100.5]
    last = snaps[-1]
    assert len(last) >= 1 and bool(np.any(~last.visible)), "hidden track must be carried"
    assert tap.snapshot().to_json() == last.to_json()


def test_tap_rejects_row_without_sim_t_and_keeps_state():
    tap = W.BevMemTrackerTap(_FakeTracker())
    rows = _rows(3)
    for r in rows:
        tap.observe_row(r)
    before = tap.snapshot().to_json()
    bad = {"i": 9, "t": 1.7e9, "ego": {"pos": [0.0, 0.0, 0.0]}, "traffic": []}
    try:
        tap.observe_row(bad)
    except W.BevMemWireError:
        pass
    else:
        raise AssertionError("row without ego.sim_t must be rejected (no wall-clock fallback)")
    assert tap.snapshot().to_json() == before


def test_attach_off_is_noop_on_is_tap_and_idempotent():
    class P:
        pass
    p = P()
    p.tracker = _FakeTracker()
    orig = p.tracker
    with _Env(None):
        assert W.attach_bev_memory(p) is p and p.tracker is orig
    assert W.attach_bev_memory(p, enabled=False) is p and p.tracker is orig
    W.attach_bev_memory(p, enabled=True)
    assert isinstance(p.tracker, W.BevMemTrackerTap) and p.tracker.inner is orig
    tap = p.tracker
    W.attach_bev_memory(p, enabled=True)
    assert p.tracker is tap
    with _Env("1"):
        q = P()
        q.tracker = _FakeTracker()
        W.attach_bev_memory(q)
        assert isinstance(q.tracker, W.BevMemTrackerTap)


def test_modular_perception_outputs_identical_with_tap_attached():
    from python.perception.pipeline import ModularPerception
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 255, size=(72, 128, 3), dtype=np.uint8) for _ in range(8)]

    def run(attach):
        p = ModularPerception(allow_synthetic=False, detector_id="empty")
        if attach:
            W.attach_bev_memory(p, enabled=True)
        outs = []
        for k, f in enumerate(frames):
            o = p.tick(f, ego_speed_mps=8.0, dt_s=0.05)
            d = dataclasses.asdict(o)
            d.pop("infer_ms", None)
            d.pop("detect_ms", None)
            d.pop("plan_ms", None)
            d.pop("frame_age_s", None)
            outs.append(json.dumps(d, sort_keys=True, default=str))
            if attach:
                p.tracker.observe_row(_rows(8)[k])
        return outs
    assert run(False) == run(True)


# ------------------------------------------------------------------ clip bundle
def _strip_clip_id(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k != "manifest.json"}


def _augmented_clip(clip: Path, dst: Path) -> Path:
    """Copy a clip and merge cameras.json calibration into each state.jsonl row's cam entries."""
    shutil.copytree(clip, dst, symlinks=True)
    cams = {c["id"]: c for c in json.loads((clip / "cameras.json").read_text(encoding="utf-8"))["cameras"]}
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in rows:
        for cid, meta in r.get("cams", {}).items():
            if cid in cams and "resolution" not in meta:
                m = dict(cams[cid])
                m.update(meta)
                r["cams"][cid] = m
    (dst / "state.jsonl").write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8")
    return dst


def _export_pair_check(clip: Path, n: int, augment: bool = False):
    tmp = Path(tempfile.mkdtemp(prefix="p7wire_"))
    try:
        if augment:
            clip = _augmented_clip(clip, tmp / "aug_clip")
        base = _base_tree(tmp)
        if base is None:
            _skip("base revision not available")
        _run_base(base, _BASE_EXPORT, str(clip), str(tmp / "base"), str(n))
        with _Env(None):
            CB.export_beamng_clip_bundle(clip, tmp / "off", cam_id="main", start_frame=0, max_frames=n, stride=8)
            CB.export_beamng_clip_bundle(clip, tmp / "off2", cam_id="main", start_frame=0, max_frames=n,
                                         stride=8, bev_memory_v2=False)
        hb, ho, ho2 = _tree_hashes(tmp / "base"), _tree_hashes(tmp / "off"), _tree_hashes(tmp / "off2")
        assert hb == ho, "flag off (default) bundle bytes differ from base revision"
        assert hb == ho2, "explicit bev_memory_v2=False bundle bytes differ from base revision"
        with _Env("1"):
            CB.export_beamng_clip_bundle(clip, tmp / "env_on", cam_id="main", start_frame=0, max_frames=n, stride=8)
        CB.export_beamng_clip_bundle(clip, tmp / "on", cam_id="main", start_frame=0, max_frames=n, stride=8,
                                     bev_memory_v2=True)
        assert _tree_hashes(tmp / "env_on") == _tree_hashes(tmp / "on")
        return tmp, base, clip
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def _check_on_bundle(tmp: Path, base: Path, clip: Path):
    on = tmp / "on"
    man = json.loads((on / "manifest.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == 1, "bundle schema_version must stay 1 so old readers load it"
    assert man["bev_memory_v2_schema_version"] == 2
    # new reader gets V2
    loaded = CB.load_clip_bundle(on, verify_checksums=True)
    v2 = CB.load_clip_bundle_bev_memory_v2(on)
    assert len(v2) == len(loaded.frames) > 0
    rows = [json.loads(l) for l in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for k, (fr, s) in enumerate(zip(loaded.frames, v2)):
        assert isinstance(s, BevMemorySnapshotV2)
        assert s.t_s == float(rows[k]["ego"]["sim_t"]), "V2 memory must run on ego.sim_t"
        assert fr.bev_memory.schema_version == 2
        for name in ("track_id", "pos_xyz", "vel_xy", "size_lwh", "yaw_rad", "class_id", "age_s", "visible",
                     "confidence"):
            a = np.asarray(getattr(fr.bev_memory, name))
            b = np.asarray(getattr(s, name))
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), name
        assert BevMemorySnapshotV2.from_json(s.to_json()).to_json() == s.to_json()
    # old reader loads the new bundle and sees the V1 fields
    old = json.loads(_run_base(base, _BASE_LOAD, str(on)))
    assert old["frames"] == len(loaded.frames)
    assert old["bev_sha"] == _bev_sha(loaded.frames)
    # new reader loads the old bundle: V1 only, no V2
    oldb = CB.load_clip_bundle(tmp / "base", verify_checksums=True)
    assert all(fr.bev_memory.schema_version == 1 and fr.bev_memory.cov_xy is None for fr in oldb.frames)
    assert CB.load_clip_bundle_bev_memory_v2(tmp / "base") is None
    return loaded, v2


def test_clip_bundle_flag_off_byte_identical_and_v2_roundtrip_clip015():
    if not (CLIP015 / "state.jsonl").is_file():
        _skip("clip015 not present")
    tmp, base, clip = _export_pair_check(CLIP015, 24, augment=True)
    try:
        _check_on_bundle(tmp, base, clip)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_clip_bundle_flag_off_byte_identical_clip000():
    if not (CLIP000 / "state.jsonl").is_file():
        _skip("clip_000 not present")
    tmp, base, clip = _export_pair_check(CLIP000, 16)
    try:
        _check_on_bundle(tmp, base, clip)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_clip_bundle_v2_partial_or_corrupt_fields_rejected():
    if not (CLIP015 / "state.jsonl").is_file():
        _skip("clip015 not present")
    tmp = Path(tempfile.mkdtemp(prefix="p7wire_bad_"))
    try:
        CB.export_beamng_clip_bundle(CLIP015, tmp / "on", cam_id="main", max_frames=4, stride=8, bev_memory_v2=True)
        f = tmp / "on" / "frames" / "f000000_bev_memory.npz"
        with np.load(f, allow_pickle=False) as z:
            arrays = {k: np.array(z[k]) for k in z.files}
        arrays.pop("mode_probs")
        CB._write_deterministic_npz(f, arrays)
        man_p = tmp / "on" / "manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        man["files"][f"frames/f000000_bev_memory.npz"] = CB._sha256_file(f)
        man_p.write_bytes(CB._canonical_json_bytes(man))
        try:
            CB.load_clip_bundle(tmp / "on", verify_checksums=True)
        except CB.RvBundleError:
            pass
        else:
            raise AssertionError("partial V2 field set must be rejected")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ rv bundle saver
def _sample_rv_bundle(extra=None):
    sys.path.insert(0, str(ROOT / "tests"))
    from test_rv_bundle_saver import _make_sample_bundle  # type: ignore
    b = _make_sample_bundle(n_points=64, bev_steps=4, n_cams=2)
    if extra is not None:
        b = dataclasses.replace(b, extra_meta=extra)
    return b


def _snaps():
    m = GvdBevMem()
    out = []
    for r in _rows():
        t, ego, dets = W.row_to_bev_inputs(r)
        out.append(m.update(t, ego, dets))
    return out


def test_saver_flag_off_bytes_identical_and_on_roundtrip():
    tmp = Path(tempfile.mkdtemp(prefix="p7wire_saver_"))
    try:
        b = _sample_rv_bundle()
        S.save_rv_bundle(b, tmp / "plain", compressed=False)
        with _Env(None):
            S.save_rv_bundle(W.with_bev_memory_v2(b, _snaps()), tmp / "off", compressed=False)
        assert _tree_hashes(tmp / "plain") == _tree_hashes(tmp / "off"), "saver flag off changed bytes"
        on = W.with_bev_memory_v2(b, _snaps(), enabled=True)
        meta_before = json.dumps(b.extra_meta, sort_keys=True)
        assert json.dumps(b.extra_meta, sort_keys=True) == meta_before and W.SAVER_META_KEY not in b.extra_meta, \
            "input bundle must not be mutated"
        S.save_rv_bundle(on, tmp / "on", compressed=False)
        man = json.loads((tmp / "on" / "manifest.json").read_text(encoding="utf-8"))
        assert man["schema_version"] == 1
        assert (tmp / "on" / "payload.npz").read_bytes() == (tmp / "plain" / "payload.npz").read_bytes()
        back = S.load_rv_bundle(tmp / "on")
        snaps = W.read_bev_memory_v2(back)
        assert [s.to_json() for s in snaps] == [s.to_json() for s in _snaps()]
        assert W.read_bev_memory_v2(S.load_rv_bundle(tmp / "plain")) is None
        # base reader loads the new saver bundle
        base = _base_tree(tmp)
        if base is not None:
            code = ("import sys\nsys.path.insert(0, sys.argv[1])\n"
                    "from python.viz.rv_bundle_saver import load_rv_bundle\n"
                    "b = load_rv_bundle(sys.argv[2])\nprint(sorted(b.extra_meta))\n")
            assert "bev_memory_v2" in _run_base(base, code, str(tmp / "on"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_saver_rejects_bad_v2_meta_and_key_collision():
    b = _sample_rv_bundle({"bev_memory_v2": {"schema_version": 3, "snapshots": []}})
    try:
        W.read_bev_memory_v2(b)
    except W.BevMemWireError:
        pass
    else:
        raise AssertionError("unknown V2 meta version accepted")
    b2 = _sample_rv_bundle({"bev_memory_v2": {"keep": 1}})
    try:
        W.with_bev_memory_v2(b2, _snaps(), enabled=True)
    except W.BevMemWireError:
        pass
    else:
        raise AssertionError("existing extra_meta key must not be overwritten")
    try:
        W.with_bev_memory_v2(_sample_rv_bundle(), [object()], enabled=True)
    except W.BevMemWireError:
        pass
    else:
        raise AssertionError("non-snapshot accepted")


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc:
        return
    raise AssertionError(f"{getattr(fn, '__name__', fn)} did not raise {exc.__name__}")


def test_row_conversion_values_and_rejections():
    row = {"ego": {"sim_t": 5, "pos": [1.0, 2.0, 3.0, 4.0]},
           "traffic": [
               {"pos": [10.0, 20.0, 1.5], "vel": [3.0, 4.0, 0.0], "dir": [0.0, 1.0, 0.0],
                "length_m": 0.2, "width_m": 2.0, "height_m": 1.5},
               {"pos": [30.0, 40.0, 2.5], "vel": [1.0], "heading_rad": 0.25},
               {"pos": [1.0, 2.0]},          # skipped: no z
               "junk",                       # skipped: not a mapping
           ]}
    t, ego, d = W.row_to_bev_inputs(row)
    assert t == 5.0
    assert ego.tolist() == [1.0, 2.0]
    assert d["pos_xy"].tolist() == [[10.0, 20.0], [30.0, 40.0]]
    assert "vel_xy" not in d, "a detection without vel makes the frame velocity-unknown (core R2)"
    assert d["pos_z"].tolist() == [1.5, 2.5]
    assert abs(d["yaw_rad"][0] - math.pi / 2) < 1e-12 and d["yaw_rad"][1] == 0.25
    assert d["lwh"][0].tolist() == [0.5, 2.0, 1.5]
    assert d["lwh"][1].tolist() == [4.5, 1.9, 1.5]
    assert d["class_id"].tolist() == [5, 5]
    t, ego, d = W.row_to_bev_inputs({"ego": {"sim_t": 1.0, "pos": [0.0, 0.0]}, "traffic": {"a": 1}})
    assert d["pos_xy"].shape == (0, 2)
    _raises(W.BevMemWireError, W.row_to_bev_inputs, [1, 2])
    _raises(W.BevMemWireError, W.row_to_bev_inputs, {"ego": {"sim_t": 1.0, "pos": [0.0]}})
    _raises(W.BevMemWireError, W.row_to_bev_inputs, {"ego": {"sim_t": 1.0, "pos": "01"}})
    for bad in (True, "1.0", None, float("nan"), float("inf")):
        _raises(W.BevMemWireError, W.row_to_bev_inputs, {"ego": {"sim_t": bad, "pos": [0.0, 0.0]}})
    _raises(W.BevMemWireError, W.row_to_bev_inputs,
            {"ego": {"sim_t": 1.0, "pos": [0.0, 0.0]}, "traffic": [{"pos": [float("nan"), 0.0, 0.0]}]})


def test_tap_getattr_forwards_and_guards_private():
    class Inner:
        gate_m = 4.0
    tap = W.BevMemTrackerTap(Inner())
    assert tap.gate_m == 4.0
    tap2 = W.BevMemTrackerTap.__new__(W.BevMemTrackerTap)
    _raises(AttributeError, getattr, tap2, "inner")
    obs = tap.observe(1.0, [0.0, 0.0], None)
    assert tap.snapshot().to_json() == obs.to_json()


def test_saver_meta_validation_paths():
    snaps = _snaps()
    b = _sample_rv_bundle()
    on = W.with_bev_memory_v2(b, snaps, enabled=True)
    assert W.read_bev_memory_v2(on) is not None and len(W.read_bev_memory_v2(on)) == len(snaps)
    for blob in ([1, 2], "x", {"schema_version": True, "snapshots": []}, {"schema_version": 2, "snapshots": {}},
                 {"schema_version": 2, "snapshots": [{"schema_version": 2}]}):
        _raises(W.BevMemWireError, W.read_bev_memory_v2, _sample_rv_bundle({"bev_memory_v2": blob}))
    _raises(W.BevMemWireError, W.with_bev_memory_v2, b, "abc", enabled=True)
    _raises(W.BevMemWireError, W.with_bev_memory_v2, b, b"abc", enabled=True)


def _v2_snapshot_obj(**over):
    s = _snaps()[1]
    kw = dict(t_s=s.t_s, horizon_s=s.horizon_s, track_id=s.track_id, pos_xyz=s.pos_xyz, vel_xy=s.vel_xy,
              size_lwh=s.size_lwh, yaw_rad=s.yaw_rad, class_id=s.class_id, age_s=s.age_s, visible=s.visible,
              confidence=s.confidence, cov_xy=s.cov_xy, p_exist=s.p_exist, vis_state=s.vis_state,
              mode_probs=s.mode_probs, schema_version=2)
    kw.update(over)
    assert len(s) >= 1
    return CB.BevMemorySnapshot(**kw)


def test_clip_bundle_v2_writer_validation():
    ok = CB._bev_v2_arrays(_v2_snapshot_obj())
    assert set(ok) == {"bev_memory_schema_version", "cov_xy", "p_exist", "vis_state", "mode_probs"}
    assert ok["vis_state"].dtype == np.int8
    assert CB._bev_v2_arrays(_v2_snapshot_obj(cov_xy=None, p_exist=None, vis_state=None, mode_probs=None)) is None
    m = len(_v2_snapshot_obj())
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(mode_probs=None))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(cov_xy=np.zeros((m, 2, 3), np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(p_exist=np.zeros(m + 1, np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(vis_state=np.zeros((m, 1), np.int8)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(mode_probs=np.zeros((m, 3), np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(vis_state=np.zeros(m, np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(cov_xy=np.full((m, 2, 2), np.nan, np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(p_exist=np.full(m, np.inf, np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(mode_probs=np.full((m, 2), np.nan, np.float32)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(vis_state=np.full(m, 3, np.int8)))
    _raises(CB.RvBundleError, CB._bev_v2_arrays, _v2_snapshot_obj(vis_state=np.full(m, -1, np.int8)))
    for bad in (1, "1", 0.0):
        _raises(CB.RvBundleError, CB._bev_memory_v2_enabled, bad)
    with _Env("maybe"):
        _raises(CB.RvBundleError, CB._bev_memory_v2_enabled, None)
    with _Env("off"):
        assert CB._bev_memory_v2_enabled(None) is False
    with _Env("on"):
        assert CB._bev_memory_v2_enabled(None) is True


def _rewrite_frame0(bundle: Path, mutate, tag: str = "f000000"):
    f = bundle / "frames" / f"{tag}_bev_memory.npz"
    with np.load(f, allow_pickle=False) as z:
        arrays = {k: np.array(z[k]) for k in z.files}
    mutate(arrays)
    CB._write_deterministic_npz(f, arrays)
    man_p = bundle / "manifest.json"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    man["files"][f"frames/{tag}_bev_memory.npz"] = CB._sha256_file(f)
    man_p.write_bytes(CB._canonical_json_bytes(man))


def test_clip_bundle_v2_reader_validation_paths():
    if not (CLIP000 / "state.jsonl").is_file() and not (CLIP015 / "state.jsonl").is_file():
        _skip("no clip present")
    if not (CLIP015 / "state.jsonl").is_file():
        _skip("clip015 not present")
    cases = {
        "version_float": lambda a: a.__setitem__("bev_memory_schema_version", np.array(2.0, np.float32)),
        "version_3": lambda a: a.__setitem__("bev_memory_schema_version", np.array(3, np.int32)),
        "vis_int32": lambda a: a.__setitem__("vis_state", a["vis_state"].astype(np.int32)),
        "cov_shape": lambda a: a.__setitem__("cov_xy", np.zeros(a["cov_xy"].shape + (1,), np.float32)),
        "p_exist_f64": lambda a: a.__setitem__("p_exist", a["p_exist"].astype(np.float64)),
        "cov_nan": lambda a: a.__setitem__("cov_xy", np.full(a["cov_xy"].shape, np.nan, np.float32)),
        "vis_3": lambda a: a.__setitem__("vis_state", np.full(a["vis_state"].shape, 3, np.int8)),
        "only_version": lambda a: [a.pop(k) for k in ("cov_xy", "p_exist", "vis_state", "mode_probs")],
        "no_version": lambda a: a.pop("bev_memory_schema_version"),
    }
    tmp = Path(tempfile.mkdtemp(prefix="p7wire_rd_"))
    try:
        clip = _augmented_clip(CLIP015, tmp / "aug_clip")  # clip015 rows need cameras.json calibration
        for name, mut in cases.items():
            out = tmp / name
            CB.export_beamng_clip_bundle(clip, out, cam_id="main", max_frames=12, stride=8, bev_memory_v2=True)
            _rewrite_frame0(out, mut, tag="f000008")  # a frame that has confirmed tracks
            _raises(CB.RvBundleError, CB.load_clip_bundle, out, verify_checksums=True)
        # mixed V1/V2 frames are rejected by the V2 reader
        out = tmp / "mixed"
        CB.export_beamng_clip_bundle(clip, out, cam_id="main", max_frames=12, stride=8, bev_memory_v2=True)
        _rewrite_frame0(out, lambda a: [a.pop(k) for k in ("cov_xy", "p_exist", "vis_state", "mode_probs",
                                                           "bev_memory_schema_version")])
        _raises(CB.RvBundleError, CB.load_clip_bundle_bev_memory_v2, out)
        # verify_checksums default is on
        out = tmp / "tamper"
        CB.export_beamng_clip_bundle(clip, out, cam_id="main", max_frames=3, stride=8, bev_memory_v2=True)
        f = out / "frames" / "f000000_bev_memory.npz"
        f.write_bytes(f.read_bytes() + b"x")
        _raises(CB.RvBundleError, CB.load_clip_bundle_bev_memory_v2, out)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_row_conversion_accepts_two_element_vel_and_dir():
    row = {"ego": {"sim_t": 1.0, "pos": [0.0, 0.0]},
           "traffic": [{"pos": [5.0, 6.0, 0.5], "vel": [1.5, -2.5], "dir": [0.0, -1.0]}]}
    _, _, d = W.row_to_bev_inputs(row)
    assert d["vel_xy"].tolist() == [[1.5, -2.5]]
    assert abs(d["yaw_rad"][0] + math.pi / 2) < 1e-12


def test_clip_bundle_export_rejects_partial_v2_snapshot():
    if not (CLIP015 / "state.jsonl").is_file():
        _skip("clip015 not present")
    tmp = Path(tempfile.mkdtemp(prefix="p7wire_partial_"))
    try:
        clip = _augmented_clip(CLIP015, tmp / "aug_clip")
        CB.export_beamng_clip_bundle(clip, tmp / "on", max_frames=12, stride=8, bev_memory_v2=True)
        loaded = CB.load_clip_bundle(tmp / "on")
        frames = []
        for k, fr in enumerate(loaded.frames):
            bm = fr.bev_memory
            if k == 8:
                bm = dataclasses.replace(bm, mode_probs=None)
            frames.append(dataclasses.replace(fr, bev_memory=bm))
        _raises(CB.RvBundleError, CB.export_clip_bundle, tmp / "partial", clip_id="p", frames=frames,
                sky=loaded.sky)
        CB.export_clip_bundle(tmp / "full", clip_id="p", frames=list(loaded.frames), sky=loaded.sky)
        assert CB.load_clip_bundle_bev_memory_v2(tmp / "full") is not None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_row_conversion_missing_vel_is_unknown_not_zero():
    base = {"ego": {"sim_t": 1.0, "pos": [0.0, 0.0]}}
    _, _, d = W.row_to_bev_inputs(dict(base, traffic=[{"pos": [5.0, 6.0, 0.0], "vel": [1.5, -2.5]},
                                                     {"pos": [8.0, 6.0, 0.0], "vel": [0.0, 0.0]}]))
    assert d["vel_xy"].tolist() == [[1.5, -2.5], [0.0, 0.0]], "explicit zero velocity stays a measurement"
    for bad in (None, [1.0], "12"):
        tr = [{"pos": [5.0, 6.0, 0.0], "vel": [1.5, -2.5]}, {"pos": [8.0, 6.0, 0.0]}]
        if bad is not None:
            tr[1]["vel"] = bad
        _, _, d = W.row_to_bev_inputs(dict(base, traffic=tr))
        assert "vel_xy" not in d, bad
    # through the core: unknown velocity keeps the motion estimate instead of braking to 0
    tap_known = W.BevMemTrackerTap(object())
    tap_unknown = W.BevMemTrackerTap(object())
    for k in range(8):
        x = 10.0 + 1.0 * k  # 10 m/s at 0.1 s steps
        known = {"ego": {"sim_t": 0.1 * k, "pos": [0.0, 0.0]}, "traffic": [{"pos": [x, 3.0, 0.0], "vel": [10.0, 0.0]}]}
        unknown = {"ego": {"sim_t": 0.1 * k, "pos": [0.0, 0.0]}, "traffic": [{"pos": [x, 3.0, 0.0]}]}
        sk = tap_known.observe_row(known)
        su = tap_unknown.observe_row(unknown)
    assert sk.vel_xy[0, 0] > 8.0
    assert su.vel_xy[0, 0] > 5.0, f"missing vel was treated as a 0 m/s measurement: {su.vel_xy}"


def _main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = skipped = 0
    for name, fn in tests:
        try:
            fn()
        except _Skipped as e:
            skipped += 1
            print(f"SKIP {name}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
        else:
            print(f"PASS {name}")
    print(f"{len(tests) - failed - skipped} passed, {failed} failed, {skipped} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
