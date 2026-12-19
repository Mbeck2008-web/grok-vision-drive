#!/usr/bin/env python3
"""Opt-in SPECTRA-format-reference depth support masks, static/moving split, frame validity (offline).

Reference (format only, no SPECTRA data): https://litis-spectra.univ-rouen.fr/format.html
* depth/support: 0 = measured, 1..254 = filled (px distance to nearest measured), 255 = no depth
* depth/moving: 255 = depth on a moving object, 0 = not
* depth/frames.csv: per-frame diagnostics; empty depth frames exist and must be gated

* pillar 1: observed / filled / invalid / border masks + float32 [0, 1] confidence, NaN/Inf-safe,
  confidence order observed > filled > invalid.
* pillar 2: static vs moving split from moving masks, semantic vehicle ids, 2D boxes, dilated margin,
  strict disjointness.
* pillar 3: per-frame validity diagnostics with named flags and JSON round trip.
* hooks: default OFF is bit-exact; safety path untouched.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from python.data import rv_support_mask as R  # noqa: E402

FAILS: list[str] = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print("FAIL:", msg)


def _scene(h=48, w=64):
    d = np.full((h, w), 20.0, np.float32)
    d[10:30, 20:40] = 8.0  # a car
    return d


# ---------------- pillar 1 ----------------
def test_support_native_spectra_encoding():
    d = _scene()
    sup = np.zeros(d.shape, np.uint8)
    sup[5:9, 5:50] = 3          # filled, 3 px from measured
    sup[40:44, 10:20] = 200     # filled, far
    sup[:, :2] = 255            # no depth
    d2 = d.copy()
    d2[:, :2] = 0.0
    s = R.depth_support(d2, support=sup, zero_is_invalid=True)
    check(s.confidence.dtype == np.float32, "confidence float32")
    check(float(s.confidence.min()) >= 0.0 and float(s.confidence.max()) <= 1.0, "confidence in [0,1]")
    check(bool(s.observed_mask[20, 30]) and not bool(s.filled_mask[20, 30]), "support 0 = observed")
    check(bool(s.filled_mask[6, 10]) and not bool(s.observed_mask[6, 10]), "support 1..254 = filled")
    check(not bool(s.valid_mask[10, 0]) and float(s.confidence[10, 0]) == 0.0, "support 255 = no depth")
    obs_min = float(s.confidence[s.observed_mask & ~s.border_mask].min())
    fill_max = float(s.confidence[s.filled_mask].max())
    check(obs_min > fill_max > 0.0, f"observed > filled > invalid ({obs_min} vs {fill_max})")
    check(float(s.confidence[6, 10]) > float(s.confidence[41, 12]), "near fill > far fill")
    check(not np.any(s.observed_mask & s.filled_mask), "observed and filled disjoint")
    check(np.array_equal(s.valid_mask, s.observed_mask | s.filled_mask), "valid = observed | filled")
    # support says 255 (no depth) but the dense depth is non-zero: never observed, confidence in the filled band
    s3 = R.depth_support(d, support=sup)
    check(not bool(s3.observed_mask[10, 0]) and bool(s3.filled_mask[10, 0]), "support 255 is never observed")
    check(0.0 < float(s3.confidence[10, 0]) <= R.FILLED_CONF_MAX, "support 255 confidence stays in the filled band")


def test_support_beamng_depth_is_observed():
    dcm = np.full((40, 60), 1500, np.uint16)
    dcm[0:5, :] = 0
    s = R.depth_support(dcm, zero_is_invalid=True)
    check(int(s.observed_mask.sum()) == int((dcm > 0).sum()), "integer cm depth: every valid pixel is observed")
    check(not s.filled_mask.any(), "no filled pixels without a support/sparse map")
    check(bool(s.border_mask[0, 30]) and bool(s.border_mask[39, 0]) and not bool(s.border_mask[20, 30]), "border band")
    check(float(s.confidence[20, 30]) == 1.0, "interior observed confidence 1")
    check(0.0 < float(s.confidence[39, 30]) < 1.0, "border observed attenuated but > 0")


def test_support_sparse_marks_filled():
    d = _scene()
    sparse = np.zeros_like(d)
    sparse[::4, ::4] = d[::4, ::4]
    s = R.depth_support(d, sparse=sparse)
    check(int(s.observed_mask.sum()) == int((sparse > 0).sum()), "sparse samples are the observed pixels")
    check(int(s.filled_mask.sum()) == int(d.size - (sparse > 0).sum()), "dense-only pixels are filled")
    check(float(s.confidence[s.observed_mask].min()) > float(s.confidence[s.filled_mask].max()), "observed > filled (sparse)")
    check(float(s.confidence[1, 1]) > float(s.confidence[2, 2]), "filled confidence falls with distance (1 px vs 2 px)")


def test_support_nan_inf_safe_and_deterministic():
    d = _scene()
    d[0, 0] = np.nan
    d[0, 1] = np.inf
    d[0, 2] = -np.inf
    d[0, 3] = -3.0
    with np.errstate(all="raise"):
        a = R.depth_support(d)
        b = R.depth_support(d)
    check(np.isfinite(a.confidence).all(), "confidence finite with NaN/Inf input")
    check(not a.valid_mask[0, :4].any() and not a.confidence[0, :4].any(), "NaN/Inf/negative are invalid, confidence 0")
    check(np.array_equal(a.confidence, b.confidence) and np.array_equal(a.valid_mask, b.valid_mask), "deterministic")
    e = R.depth_support(np.zeros((0, 0), np.float32))
    check(e.confidence.shape == (0, 0), "empty shape ok")
    try:
        R.depth_support(np.zeros((4, 4, 4)))
        check(False, "3-D depth refused")
    except ValueError:
        pass
    try:
        R.depth_support(d, support=np.zeros((3, 3), np.uint8))
        check(False, "support shape mismatch refused")
    except ValueError:
        pass


# ---------------- pillar 2 ----------------
def test_split_moving_mask_and_dilation():
    d = _scene()
    mv = np.zeros(d.shape, np.uint8)
    mv[10:30, 20:40] = 255
    sp0 = R.static_moving_split(d, moving=mv, dilate_px=0)
    sp = R.static_moving_split(d, moving=mv, dilate_px=2)
    check(bool(sp0.moving_mask[10, 20]) and not bool(sp0.moving_mask[9, 20]), "no dilation: exact mask")
    check(bool(sp.moving_mask[8, 20]) and bool(sp.moving_mask[9, 18]) and not bool(sp.moving_mask[7, 20]),
          "dilation margin 2 grows the moving mask by 2 px (bleed guard)")
    check(not np.any(sp.static_mask & sp.moving_mask), "static & moving disjoint")
    check(np.array_equal(sp.static_mask | (sp.moving_mask & sp.valid_mask), sp.valid_mask), "static = valid - moving")
    check(bool(sp.static_mask[40, 50]) and not bool(sp.static_mask[15, 25]), "road static, car moving")
    b = R.static_moving_split(d, moving=mv > 0, dilate_px=2)
    check(np.array_equal(b.moving_mask, sp.moving_mask), "bool moving mask == SPECTRA 255 mask")


def test_split_semantic_and_boxes():
    d = _scene()
    sem = np.zeros(d.shape, np.uint8)
    sem[10:30, 20:40] = 7
    sp = R.static_moving_split(d, sem=sem, dynamic_ids=(7,), dilate_px=1)
    check(bool(sp.moving_mask[9, 19]) and not bool(sp.static_mask[15, 25]), "semantic vehicle ids -> moving")
    sb = R.static_moving_split(d, boxes=[(20, 10, 40, 30)], dilate_px=0)
    check(bool(sb.moving_mask[10, 20]) and bool(sb.moving_mask[29, 39]) and not bool(sb.moving_mask[30, 40])
          and not bool(sb.moving_mask[9, 20]), "2D box (x0,y0,x1,y1) half-open -> moving")
    none = R.static_moving_split(d, sem=sem, dynamic_ids=(), dilate_px=3)
    check(not none.moving_mask.any() and np.array_equal(none.static_mask, none.valid_mask), "no source: nothing moving")
    dd = d.copy()
    dd[15, 25] = np.nan
    sn = R.static_moving_split(dd, moving=sem == 7, dilate_px=1)
    check(not sn.static_mask[15, 25] and not np.any(sn.static_mask & sn.moving_mask), "invalid never static")
    try:
        R.static_moving_split(d, boxes=[(20, 10, 40, 30)], dilate_px=-1)
        check(False, "negative dilation refused")
    except ValueError:
        pass


# ---------------- pillar 3 ----------------
def test_validity_flags():
    ok = R.frame_validity(_scene())
    check(ok.is_valid and not any(ok.flags.values()), f"normal frame valid: {ok.flags}")
    e = R.frame_validity(np.zeros((48, 64), np.uint16), zero_is_invalid=True)
    check(not e.is_valid and e.flags["empty_depth"], "all-zero depth -> empty_depth")
    n = R.frame_validity(np.full((48, 64), np.nan, np.float32))
    check(not n.is_valid and n.flags["empty_depth"] and n.flags["nonfinite_depth"], "all-NaN -> empty + nonfinite")
    d = _scene()
    d[5, 5] = np.inf
    f = R.frame_validity(d)
    check(f.flags["nonfinite_depth"] and f.n_nonfinite == 1, "Inf counted and flagged")
    hi = _scene()
    hi[:40, :] = 0.0
    g = R.frame_validity(hi, zero_is_invalid=True)
    check(g.flags["high_invalid_fraction"] and not g.is_valid, "high invalid fraction flagged")
    bo = np.zeros((48, 64), np.float32)
    bo[:3, :] = 10.0
    bo[-2:, 5:9] = 10.0
    b = R.frame_validity(bo, zero_is_invalid=True)
    check(b.flags["border_only_depth"] and not b.is_valid, "depth only in the border band -> border_only_depth")
    sup = np.full((48, 64), 30, np.uint8)
    sup[::8, ::8] = 0
    lo = R.frame_validity(_scene(), support=sup)
    check(lo.flags["low_observed_support"] and abs(lo.observed_frac_of_valid - 48 / 3072) < 1e-9,
          f"mostly filled depth -> low_observed_support ({lo.observed_frac_of_valid})")
    mv = np.zeros((48, 64), np.uint8)
    mv[:, :50] = 255
    m = R.frame_validity(_scene(), moving=mv)
    check(m.flags["excessive_moving"] and not m.is_valid, "moving covers most valid depth -> excessive_moving")
    js = json.loads(m.to_json())
    check(js == m.to_dict() and set(js["flags"]) == set(R.VALIDITY_FLAGS), "JSON round trip, all named flags present")
    check(abs(ok.valid_frac - 1.0) < 1e-12 and ok.n_valid == 48 * 64, "exact counts/fractions")


# ---------------- hooks, default OFF ----------------
def _rig():
    import yaml
    from python.perception.occ_geometry import rig_cams
    cfg = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))
    return {c.cam_id: c for c in rig_cams(cfg)}


def test_occ_labels_hook_default_off_and_on():
    from python.train import occ_labels as O
    geo = _rig()
    rng = np.random.default_rng(3)
    planes, sems, movs = {}, {}, {}
    for cid, cam in geo.items():
        d = rng.integers(200, 6000, size=(cam.height, cam.width)).astype(np.uint16)
        d[::7, ::5] = 0
        s = np.zeros(d.shape, np.uint8)
        s[d.shape[0] // 2:, :] = 1
        mv = np.zeros(d.shape, np.uint8)
        mv[10:40, 30:70] = 255
        planes[cid] = (d, s)
        movs[cid] = mv
    sem_classes = {"classes": {"1": "STREET"}}
    base = O.build_occ_labels(planes, geo, sem_classes=sem_classes, rng=np.random.default_rng(1))
    off = O.build_occ_labels(planes, geo, sem_classes=sem_classes, rng=np.random.default_rng(1),
                             support_ref=False, moving_masks=movs)
    for k in ("keys", "cls", "free"):
        check(base.as_arrays()[k].tobytes() == off.as_arrays()[k].tobytes(), f"occ default OFF bit-exact ({k})")
    check(base.cams == off.cams, "occ default OFF cams identical")
    diag: dict = {}
    on = O.build_occ_labels(planes, geo, sem_classes=sem_classes, rng=np.random.default_rng(1),
                            support_ref=True, moving_masks=movs, support_diag=diag)
    check(on.keys.size < base.keys.size, f"occ ON drops moving-object cells ({on.keys.size} < {base.keys.size})")
    check(set(diag) == set(planes) and all("flags" in v for v in diag.values()), "occ ON fills per-camera diagnostics")
    # ON without any moving source and a fully observed depth == OFF (support weighting off by default)
    same = O.build_occ_labels(planes, geo, sem_classes=sem_classes, rng=np.random.default_rng(1), support_ref=True)
    check(same.keys.tobytes() == base.keys.tobytes() and same.free.tobytes() == base.free.tobytes(),
          "occ ON with no moving pixels changes nothing")
    # min support drops filled pixels
    cid0 = next(iter(geo))
    d0, s0 = planes[cid0]
    sup = np.zeros(d0.shape, np.uint8)
    sup[:, d0.shape[1] // 2:] = 40
    filt = O.build_occ_labels({cid0: (d0, s0)}, geo, sem_classes=sem_classes, rng=np.random.default_rng(1),
                              support_ref=True, support_maps={cid0: sup}, min_support=0.5)
    full = O.build_occ_labels({cid0: (d0, s0)}, geo, sem_classes=sem_classes, rng=np.random.default_rng(1))
    check(filt.keys.size < full.keys.size, "occ ON min_support drops low-support (filled) cells")


def test_rv_unproject_hook_default_off_and_on():
    from python.viz import rv_far_view as F
    from python.viz.reality_view_c import CameraPose
    import inspect
    sig = inspect.signature(CameraPose)
    h, w = 36, 48
    cam = CameraPose("main", (0.0, 0.0, 1.5), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), w, h,
                     40.0, 40.0, w / 2.0, h / 2.0, 0.1, 1000.0)
    d = _scene(h, w).astype(np.float32)
    d[0, 0] = np.nan
    rgb = np.zeros((h, w, 3), np.uint8)
    sem = np.zeros((h, w), np.int32)
    mv = np.zeros((h, w), np.uint8)
    mv[10:30, 20:40] = 255
    v = F.SourceFrame(cam=cam, rgb=rgb, depth_m=d, labels=sem)
    p0, c0, f0 = F.unproject_unbounded(v)
    l0 = F.unproject_labels(v)
    p1, c1, f1 = F.unproject_unbounded(v, support_ref=False, moving_mask=mv)
    check(p0.tobytes() == p1.tobytes() and f0.tobytes() == f1.tobytes(), "rv unproject default OFF bit-exact")
    p2, c2, f2 = F.unproject_unbounded(v, support_ref=True, moving_mask=mv, moving_dilate_px=0)
    l2 = F.unproject_labels(v, support_ref=True, moving_mask=mv, moving_dilate_px=0)
    check(p2.shape[0] == p0.shape[0] - 20 * 20, f"rv ON removes the moving car pixels ({p2.shape[0]} vs {p0.shape[0]})")
    p3, _c3, _f3 = F.unproject_unbounded(v, support_ref=True, moving_mask=mv, moving_dilate_px=2)
    l3 = F.unproject_labels(v, support_ref=True, moving_mask=mv, moving_dilate_px=2)
    check(p3.shape[0] == p0.shape[0] - 24 * 24, f"rv ON dilation 2 removes car + 2 px margin ({p3.shape[0]} vs {p0.shape[0] - 24 * 24})")
    check(l3.shape[0] == p3.shape[0], "rv ON dilated labels aligned")
    check(l2.shape[0] == p2.shape[0], "rv ON labels stay aligned with points")
    check(l0.shape[0] == p0.shape[0], "rv labels aligned OFF")
    items = [("main", v, None)]
    m0 = F.merge_cameras(items)
    m1 = F.merge_cameras(items, support_ref=False)
    check(m0.pts.tobytes() == m1.pts.tobytes() and m0.labels.tobytes() == m1.labels.tobytes(), "merge_cameras OFF bit-exact")
    m2 = F.merge_cameras(items, support_ref=True, moving_masks={"main": mv})
    check(m2.pts.shape[0] < m0.pts.shape[0] and m2.labels.shape[0] == m2.pts.shape[0], "merge_cameras ON drops moving")


def test_shards_hook_default_off():
    import inspect
    from python.data import occ_shards
    sig = inspect.signature(occ_shards.recording_to_shards)
    check("support_ref" in sig.parameters and sig.parameters["support_ref"].default is False,
          "recording_to_shards has support_ref=False")
    src = inspect.getsource(occ_shards.main)
    check("--support-mask-ref" in src, "occ_shards CLI --support-mask-ref")


def test_shards_cli_opt_in_end_to_end():
    import tempfile
    import cv2
    import yaml
    from python.data import occ_shards
    from python.data.occ_shards import OccShardDataset, recording_to_shards
    from python.perception.occ_geometry import rig_cams
    sys.path.insert(0, str(ROOT / "tests"))
    from synthetic_occ import SEM_CLASSES, render
    cfg0 = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))
    cams = {c.cam_id: c.scaled(64) for c in rig_cams(cfg0)}
    cfg = dict(cfg0)
    cfg["cameras"] = [dict(c, live_res=[64, 48] if c.get("live_res", [0, 0])[1] == 480 else [64, 36])
                      for c in cfg0["cameras"]]
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        rec = tmp / "rec8"
        rows = []
        for i in range(3):
            files = {}
            for cid, cam in cams.items():
                d, s, bgr = render(cam)
                for kind, arr in (("", bgr), ("_depth", d), ("_sem", s)):
                    rel = f"raw/{cid}{kind}/{i:06d}.png"
                    (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(rec / rel), arr)
                    files[f"{cid}{kind}"] = {"file": rel}
            rows.append({"i": i, "t": 0.1 * i, "cams": files, "tags": {}, "ego": {"pos": [0, 0, 0], "dir": [0, 1, 0]}})
        rec.mkdir(parents=True, exist_ok=True)
        (rec / "state.jsonl").write_text("".join(json.dumps(r) + chr(10) for r in rows))
        (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))
        (tmp / "cams.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        recording_to_shards(rec, tmp / "api_default", cfg)
        check(occ_shards.main([str(rec), str(tmp / "cli_off"), "--cameras", str(tmp / "cams.yaml")]) == 0, "cli off runs")
        check(occ_shards.main([str(rec), str(tmp / "cli_on"), "--cameras", str(tmp / "cams.yaml"),
                               "--support-mask-ref"]) == 0, "cli on runs")
        names = lambda dd: sorted(p.name for p in dd.iterdir())
        check(names(tmp / "cli_off") == names(tmp / "api_default") and all(
            (tmp / "cli_off" / n).read_bytes() == (tmp / "api_default" / n).read_bytes() for n in names(tmp / "api_default")),
            "shards CLI default OFF byte-identical, no diagnostics file")
        check("support_ref_diagnostics.jsonl" in names(tmp / "cli_on"), "shards CLI --support-mask-ref writes diagnostics")
        a, b = OccShardDataset(tmp / "cli_off"), OccShardDataset(tmp / "cli_on")
        diff = any(x["keys"].tobytes() != y["keys"].tobytes() or x["cls"].tobytes() != y["cls"].tobytes()
                   for x, y in zip(a, b))
        a.close()
        b.close()
        veh_ids = [int(k) for k, v in dict(SEM_CLASSES.get("classes") or {}).items()
                   if v in ("CAR", "TRUCK", "TRUCK_TRAILERS")]
        print("synthetic sem vehicle ids:", veh_ids)
        if veh_ids:
            check(diff, "shards CLI --support-mask-ref changes labels (vehicle pixels dropped)")


def test_safety_untouched():
    base = subprocess.run(["git", "merge-base", "HEAD", "origin/main"], cwd=ROOT, capture_output=True, text=True)
    if base.returncode != 0:
        print("skip: no origin/main")
        return
    diff = subprocess.run(["git", "diff", "--name-only", base.stdout.strip(), "HEAD"], cwd=ROOT,
                          capture_output=True, text=True).stdout.split()
    bad = [p for p in diff if p.startswith(("python/control/", "python/runtime/")) or p == "python/run_vision.py"]
    check(not bad, f"safety path untouched: {bad}")
    allowed = {"python/data/rv_support_mask.py", "python/train/occ_labels.py", "python/viz/rv_far_view.py",
               "python/data/occ_shards.py", "scripts/test_rv_support_mask_ref.py"}
    check(set(diff) <= allowed, f"surgical diff, unexpected files: {sorted(set(diff) - allowed)}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        try:
            t()
        except Exception as exc:  # noqa: BLE001
            FAILS.append(f"{t.__name__}: {type(exc).__name__}: {exc}")
            print(f"FAIL: {t.__name__}: {type(exc).__name__}: {exc}")
    if FAILS:
        print(f"test_rv_support_mask_ref: {len(FAILS)} FAILED")
        return 1
    print(f"test_rv_support_mask_ref: all OK ({len(tests)} tests)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
