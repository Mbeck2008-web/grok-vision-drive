#!/usr/bin/env python3
"""B37 PR1: SharedStemDetHead scaffold (python/train/det_head.py), opt-in and off by default.

Checks:
  test_default_off_scene_identical   flag off: SceneNet outputs and state dict equal a plain SceneNet
  test_head_shapes_ranges            heatmap / size / offset / range shapes, dtypes and value ranges
  test_one_shared_stem               the head reads the SceneNet's own SharedStem, no second encoder
  test_targets_centernet             gaussian peak 1 at the centre cell, size, offset, contact range
  test_losses_terms                  focal heatmap, L1 size/offset, smooth-L1 range; unlabeled frames masked
  test_decode_recovers_planted_peak  decode returns the planted centre, size and range
  test_contact_point_geometry        clip015 f166 lead car contact-point GT is the #474 9.45 m bumper gap
  test_null_traffic_is_unlabeled     traffic null is unlabeled, never an empty frame
  test_eval_metrics                  recall, empty-frame FA, range MAE; FA None without empty frames
  test_train_step_reduces_loss       tiny CPU training lowers the loss; flag off refuses to train
  test_metadata_strict_json          metadata serialises with allow_nan=False and names yolox_nano live
Torch checks skip visibly without torch or numpy.
"""
# gvd-ci: requires torch
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from gvd_test_env import skip_check  # noqa: E402

_MISSING = []
for _name in ("numpy", "torch"):
    try:
        __import__(_name)
    except ImportError:
        _MISSING.append(_name)
np = sys.modules["numpy"] if "numpy" not in _MISSING else None

CLIP015 = Path(os.environ.get("GVD_B37_CLIP015", "/workspace/rv-preview-run/clips/clip015"))


def _torch():
    import torch

    torch.set_num_threads(1)
    return torch


def _scene():
    torch = _torch()
    from python.train.scene_net import SceneNet

    torch.manual_seed(0)
    return SceneNet(cams=("main",))


def test_default_off_scene_identical() -> None:
    torch = _torch()
    from python.train.det_head import DET_HEAD_DEFAULT, DetHeadModel

    assert DET_HEAD_DEFAULT is False
    a = _scene()
    b = _scene()
    off = DetHeadModel(b)
    assert off.enabled is False and off.det_head is None
    sa, sb = a.state_dict(), off.state_dict()
    assert list(sa.keys()) == list(sb.keys()), "state dict keys differ with the flag off"
    for k in sa:
        assert torch.equal(sa[k], sb[k]), k
    assert not any(k.startswith("det_head.") for k in sb)
    x = torch.rand(1, 3, a.canvas_h, a.canvas_w)
    dt = torch.zeros(1, 1)
    a.eval()
    b.eval()
    with torch.no_grad():
        pa, _ = a(x, dt, a.initial_state())
        pb, _ = off(x, dt, b.initial_state())
    for name in vars(pa):
        va, vb = getattr(pa, name), getattr(pb, name)
        if torch.is_tensor(va):
            assert torch.equal(va, vb), name
    try:
        off.detect_features(x)
    except RuntimeError:
        pass
    else:
        raise AssertionError("detect_features must refuse when the flag is off")
    on = DetHeadModel(_scene(), enabled=True)
    assert any(k.startswith("det_head.") for k in on.state_dict())
    print("default off: state dict keys/values and SceneNet outputs identical OK")


def test_head_shapes_ranges() -> None:
    torch = _torch()
    from python.train.det_head import DetHeadModel

    m = DetHeadModel(_scene(), enabled=True)
    x = torch.rand(2, 3, 192, 256)
    with torch.no_grad():
        out = m.detect_features(x)
    assert set(out) == {"heatmap", "size", "offset", "range"}, sorted(out)
    want = {"heatmap": (2, 1, 24, 32), "size": (2, 2, 24, 32), "offset": (2, 2, 24, 32), "range": (2, 1, 24, 32)}
    for k, shape in want.items():
        assert tuple(out[k].shape) == shape, (k, tuple(out[k].shape))
        assert out[k].dtype == torch.float32
    assert float(out["size"].min()) >= 0.0 and float(out["range"].min()) >= 0.0
    assert float(out["offset"].min()) >= 0.0 and float(out["offset"].max()) <= 1.0
    assert float(torch.sigmoid(out["heatmap"]).max()) < 0.2, "heatmap bias prior ~0.1"
    print("head shapes", {k: tuple(v.shape) for k, v in out.items()}, "ranges OK")


def test_one_shared_stem() -> None:
    torch = _torch()
    from python.train.det_head import DetHeadModel

    scene = _scene()
    m = DetHeadModel(scene, enabled=True)
    assert m.scene is scene and m.scene.stem is scene.stem
    names = [n for n, _ in m.det_head.named_modules()]
    assert not any("stem" in n for n in names), names
    convs = [mod for mod in m.det_head.modules() if mod.__class__.__name__ == "Conv2d"]
    assert all(c.stride == (1, 1) for c in convs), "head must not downsample like a backbone"
    x = torch.rand(1, 3, 192, 256)
    maps = m.stem_pyramid_main(x)
    with torch.no_grad():
        ref = scene.stem.features(x)
    assert torch.equal(maps[-1], ref), "pyramid last map differs from stem.features"
    assert [tuple(t.shape[-2:]) for t in maps] == [(96, 128), (48, 64), (24, 32), (12, 16)]
    print("one shared stem: pyramid strides 2/4/8/16, last map == stem.features OK")


def test_targets_centernet() -> None:
    from python.train.det_head import encode_targets

    lab = {"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 9.45}
    t = encode_targets([lab], 192, 256)
    cx, cy = 120.0 / 8, 75.0 / 8
    ix, iy = int(cx), int(cy)
    assert t["heatmap"].shape == (1, 24, 32)
    assert t["heatmap"][0, iy, ix] == 1.0 and int((t["heatmap"] == 1.0).sum()) == 1
    assert t["heatmap"].max() == 1.0 and t["heatmap"].min() >= 0.0
    assert t["index"][0] == iy * 32 + ix and t["reg_mask"][0] == 1.0 and t["reg_mask"][1:].sum() == 0
    assert np.allclose(t["size"][0], (40.0, 30.0))
    assert np.allclose(t["offset"][0], (cx - ix, cy - iy))
    assert abs(float(t["range"][0]) - 9.45) < 1e-6
    assert float(t["frame_mask"]) == 1.0
    u = encode_targets(None, 192, 256)
    assert float(u["frame_mask"]) == 0.0 and u["reg_mask"].sum() == 0
    e = encode_targets([], 192, 256)
    assert float(e["frame_mask"]) == 1.0 and e["heatmap"].sum() == 0
    print("targets: peak at centre cell, size/offset/range stored OK")


def test_losses_terms() -> None:
    torch = _torch()
    from python.train import det_head as D

    lab = {"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 9.45}
    tgt = D._collate([D.encode_targets([lab], 192, 256)])
    h, w = 24, 32
    idx = int(tgt["index"][0, 0])
    iy, ix = divmod(idx, w)
    perfect = {
        "heatmap": torch.where(tgt["heatmap"] == 1, torch.full((1, 1, h, w), 12.0), torch.full((1, 1, h, w), -12.0)),
        "size": torch.zeros(1, 2, h, w),
        "offset": torch.zeros(1, 2, h, w),
        "range": torch.zeros(1, 1, h, w),
    }
    perfect["size"][0, :, iy, ix] = tgt["size"][0, 0]
    perfect["offset"][0, :, iy, ix] = tgt["offset"][0, 0]
    perfect["range"][0, 0, iy, ix] = tgt["range"][0, 0]
    parts = D.det_head_loss(perfect, tgt)
    for k in ("heatmap", "size", "offset", "range"):
        assert float(parts[k]) < 1e-3, (k, float(parts[k]))
    wrong = {k: v.clone() for k, v in perfect.items()}
    wrong["range"][0, 0, iy, ix] += 5.0
    p2 = D.det_head_loss(wrong, tgt)
    assert abs(float(p2["range"]) - 4.5) < 1e-4, float(p2["range"])  # smooth-L1, beta 1, err 5 -> 4.5
    wrong["size"][0, 0, iy, ix] += 3.0
    p3 = D.det_head_loss(wrong, tgt)
    assert abs(float(p3["size"]) - 1.5) < 1e-4, float(p3["size"])  # L1 over 2 channels: 3/2
    wrong["offset"][0, 1, iy, ix] += 0.25
    p4 = D.det_head_loss(wrong, tgt)
    assert abs(float(p4["offset"]) - 0.125) < 1e-4, float(p4["offset"])
    flat = {k: torch.zeros_like(v) for k, v in perfect.items()}
    assert float(D.det_head_loss(flat, tgt)["heatmap"]) > 0.1
    # Unlabeled frame: every term is zero whatever the prediction.
    unl = D._collate([D.encode_targets(None, 192, 256)])
    pu = D.det_head_loss(flat, unl)
    assert all(float(pu[k]) == 0.0 for k in ("total", "heatmap", "size", "offset", "range")), pu
    # Empty labeled frame: negatives still count.
    emp = D._collate([D.encode_targets([], 192, 256)])
    assert float(D.det_head_loss(flat, emp)["heatmap"]) >= 0.0
    print("losses: perfect ~0, range smooth-L1 4.5, size L1 1.5, offset L1 0.125, unlabeled masked OK")


def test_decode_recovers_planted_peak() -> None:
    torch = _torch()
    from python.train.det_head import decode_detections

    h, w = 24, 32
    pred = {
        "heatmap": torch.full((1, 1, h, w), -10.0),
        "size": torch.zeros(1, 2, h, w),
        "offset": torch.zeros(1, 2, h, w),
        "range": torch.zeros(1, 1, h, w),
    }
    pred["heatmap"][0, 0, 9, 15] = 10.0
    pred["offset"][0, 0, 9, 15] = 0.25
    pred["offset"][0, 1, 9, 15] = 0.5
    pred["size"][0, 0, 9, 15] = 40.0
    pred["size"][0, 1, 9, 15] = 30.0
    pred["range"][0, 0, 9, 15] = 9.45
    dets = decode_detections(pred, thresh=0.3)[0]
    assert len(dets) == 1, dets
    d = dets[0]
    cx, cy = (15 + 0.25) * 8, (9 + 0.5) * 8
    assert np.allclose(d["box"], (cx - 20, cy - 15, cx + 20, cy + 15)), d
    assert abs(d["range_m"] - 9.45) < 1e-5 and d["score"] > 0.99
    print("decode: planted peak ->", tuple(round(v, 2) for v in d["box"]), "range", round(d["range_m"], 2), "OK")


def _clip015_rows():
    p = CLIP015 / "state.jsonl"
    if not p.exists():
        return None, None
    with open(p, encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh]
    with open(CLIP015 / "cameras.json", encoding="utf-8") as fh:
        rig = {c["id"]: c for c in json.load(fh)["cameras"]}["main"]
    return rows, rig


def test_contact_point_geometry() -> None:
    from python.train.det_head import traffic_box_labels

    rows, rig = _clip015_rows()
    if rows is None:
        skip_check("test_contact_point_geometry", "clip015 not present on this host")
        return
    labs = traffic_box_labels(rows[166], out_w=640, out_h=480, rig_main=rig)
    assert labs, "no visible traffic label at clip015 f166"
    lead = min(labs, key=lambda l: l["range_m"])
    assert abs(lead["range_m"] - 9.45) < 0.1, lead
    x1, y1, x2, y2 = lead["box"]
    assert 250 < x1 < 280 and 400 < x2 < 430 and 115 < y1 < 135 and 220 < y2 < 240, lead["box"]
    print("clip015 f166 lead contact-point GT", round(lead["range_m"], 2), "m (issue #474: 9.45 m), box",
          tuple(round(v, 1) for v in lead["box"]), "OK")


def test_null_traffic_is_unlabeled() -> None:
    from python.train.det_head import frame_label_status, traffic_box_labels

    assert frame_label_status({"traffic": None}) == "unlabeled"
    assert frame_label_status({}) == "unlabeled"
    assert frame_label_status({"traffic": []}) == "empty"
    assert frame_label_status({"traffic": [{"id": 1}]}) == "labeled"
    assert traffic_box_labels({"traffic": None}, out_w=256, out_h=192) is None
    rows, _ = _clip015_rows()
    if rows is not None:
        st = [frame_label_status(r) for r in rows]
        assert st.count("empty") == 0 and st.count("labeled") > 0
        print("clip015 status", {s: st.count(s) for s in ("labeled", "empty", "unlabeled")})
    print("null traffic is unlabeled OK")


def test_eval_metrics() -> None:
    from python.train.det_head import evaluate_detections

    gt = [{"cls": 0, "box": (10.0, 10.0, 50.0, 50.0), "range_m": 12.0},
          {"cls": 0, "box": (60.0, 10.0, 80.0, 30.0), "range_m": 45.0}]
    det = [{"cls": 0, "box": (11.0, 10.0, 50.0, 49.0), "range_m": 13.5, "score": 0.9}]
    frames = [
        ("labeled", gt, det),
        ("unlabeled", None, [{"cls": 0, "box": (0, 0, 5, 5), "range_m": 1.0}]),
    ]
    r = evaluate_detections(frames)
    assert r["gt"] == 2 and r["matched"] == 1 and abs(r["recall"] - 0.5) < 1e-9
    assert r["near_gt"] == 1 and r["near_matched"] == 1 and r["near_recall"] == 1.0
    assert abs(r["range_mae_m"] - 1.5) < 1e-9
    assert r["empty_frame_fa"] is None and r["unlabeled_skipped"] == 1
    r2 = evaluate_detections([("empty", [], det), ("empty", [], []), ("labeled", gt, det)])
    assert r2["empty_frames"] == 2 and abs(r2["empty_frame_fa"] - 0.5) < 1e-9
    print("eval metrics: recall 0.5, near 1.0, range MAE 1.5, FA None/0.5 OK")


def test_train_step_reduces_loss() -> None:
    torch = _torch()
    from python.train.det_head import DetHeadModel, train_det_head

    torch.manual_seed(0)
    img = np.random.default_rng(0).random((3, 192, 256)).astype(np.float32)
    img[:, 60:100, 100:150] = 1.0
    lab = [{"cls": 0, "box": (100.0, 60.0, 150.0, 100.0), "range_m": 12.0}]
    m = DetHeadModel(_scene(), enabled=True)
    hist = train_det_head(m, [(img, lab)], steps=30, lr=2e-3, batch=1)
    assert len(hist) == 30 and all(math.isfinite(v) for v in hist)
    assert np.mean(hist[-5:]) < np.mean(hist[:5]), (hist[:5], hist[-5:])
    try:
        train_det_head(DetHeadModel(_scene()), [(img, lab)], steps=1)
    except RuntimeError:
        pass
    else:
        raise AssertionError("training must refuse when the flag is off")
    print("train: loss", round(float(np.mean(hist[:5])), 4), "->", round(float(np.mean(hist[-5:])), 4), "OK")


def test_metadata_strict_json() -> None:
    from python.train.det_head import DetHeadModel, det_head_metadata

    meta = det_head_metadata(DetHeadModel(_scene(), enabled=True))
    s = json.dumps(meta, allow_nan=False)
    back = json.loads(s)
    assert back["enabled_default"] is False and back["live_detector"] == "yolox_nano"
    assert back["outputs"] == ["heatmap", "size", "offset", "range"]
    assert back["head_params"] > 0 and back["head_params"] * 4 <= 50 * 1024 * 1024
    print("metadata strict JSON OK, head params", back["head_params"])



def _good_pred(score_logit=10.0):
    torch = _torch()
    h, w = 24, 32
    pred = {
        "heatmap": torch.full((1, 1, h, w), -10.0),
        "size": torch.full((1, 2, h, w), 20.0),
        "offset": torch.full((1, 2, h, w), 0.5),
        "range": torch.full((1, 1, h, w), 12.0),
    }
    pred["heatmap"][0, 0, 9, 15] = score_logit
    return pred


def _flag_on_model(pred_override=None, raises=False):
    from python.train.det_head import DetHeadModel

    m = DetHeadModel(_scene(), enabled=True)
    if raises:
        def boom(_x):
            raise RuntimeError("head failed")
        m.detect_features = boom
    elif pred_override is not None:
        m.detect_features = lambda _x: pred_override
    return m


def test_runtime_rejects_bad_outputs_flag_on() -> None:
    torch = _torch()
    from python.train import det_head as D

    old = [{"cls": "vehicle", "src": "old"}]
    calls = []

    def fallback():
        calls.append(1)
        return old

    res = D.detect_with_fallback(_flag_on_model(_good_pred()), None, fallback)
    assert res["source"] == "det_head" and len(res["detections"][0]) == 1, res
    assert not calls

    cases = {}
    p = _good_pred(); p["heatmap"] = p["heatmap"][:, :, :0, :]; cases["empty"] = p
    p = _good_pred(); p["range"] = p["range"][:, :, :0, :]; cases["empty_range"] = p
    p = _good_pred(); p["heatmap"][0, 0, 0, 0] = float("nan"); cases["nan"] = p
    p = _good_pred(); p["size"][0, 0, 0, 0] = float("inf"); cases["inf"] = p
    p = _good_pred(); p["offset"][0, 1, 3, 3] = float("-inf"); cases["neg_inf"] = p
    p = _good_pred(); p["range"] = p["range"].to(torch.int32); cases["non_float_int"] = p
    p = _good_pred(); p["size"] = p["size"].to(torch.bool); cases["non_float_bool"] = p
    p = _good_pred(); p["heatmap"] = p["heatmap"].to(torch.complex64); cases["complex"] = p
    p = _good_pred(); p["size"][0, 1, 2, 2] = -0.5; cases["negative_size"] = p
    p = _good_pred(); p["range"][0, 0, 2, 2] = -1.0; cases["negative_range"] = p
    p = _good_pred(); p["offset"][0, 0, 2, 2] = 1.5; cases["offset_above_1"] = p
    p = _good_pred(); del p["range"]; cases["missing_key"] = p
    p = _good_pred(); p["size"] = p["size"][:, :, :12, :]; cases["shape_mismatch"] = p
    cases["not_mapping"] = None
    cases["empty_mapping"] = {}
    for name, bad in cases.items():
        n0 = len(calls)
        res = D.detect_with_fallback(_flag_on_model(bad), None, fallback)
        assert res["source"] == D.OLD_PATH, (name, res)
        assert res["detections"] is old and len(calls) == n0 + 1, (name, res)
    res = D.detect_with_fallback(_flag_on_model(raises=True), None, fallback)
    assert res["source"] == D.OLD_PATH and res["detections"] is old, res
    from python.train.det_head import DetHeadModel
    res = D.detect_with_fallback(DetHeadModel(_scene()), None, fallback)
    assert res["source"] == D.OLD_PATH and res["reason"] == "flag off"
    print("runtime rejects (flag on, fallback to yolox_nano):", ", ".join(cases), "+ head raised OK")


def test_heatmap_probability_range_guard() -> None:
    torch = _torch()
    from python.train import det_head as D

    p = _good_pred()
    assert D.head_output_problem(p) is None
    orig = torch.sigmoid
    try:
        torch.sigmoid = lambda t: orig(t) * 0 + 1.5  # a probability outside [0, 1]
        why = D.head_output_problem(p)
    finally:
        torch.sigmoid = orig
    assert why == "heatmap outside [0, 1]", why
    print("heatmap probability outside [0, 1] rejected OK")


def test_min_conf_term_alone() -> None:
    from python.train import det_head as D

    # sigmoid(0) = 0.5, sigmoid(-1) ~ 0.269, sigmoid(-2) ~ 0.119
    hi = _good_pred(0.0)
    lo = _good_pred(-2.0)
    mid = _good_pred(-1.0)
    assert len(D.decode_detections(hi, thresh=0.3)[0]) == 1
    assert len(D.decode_detections(mid, thresh=0.3)[0]) == 0, "score ~0.269 < 0.3 must be dropped"
    assert len(D.decode_detections(mid, thresh=0.2)[0]) == 1, "same peak passes a lower min_conf"
    assert len(D.decode_detections(lo, thresh=0.3)[0]) == 0
    logit = math.log(0.3 / 0.7)
    assert len(D.decode_detections(_good_pred(logit), thresh=0.3)[0]) == 1, "score == min_conf is kept"
    old = ["old"]
    res = D.detect_with_fallback(_flag_on_model(lo), None, lambda: old, min_conf=0.3)
    assert res["source"] == "det_head" and res["detections"] == [[]], res
    res = D.detect_with_fallback(_flag_on_model(mid), None, lambda: old, min_conf=0.2)
    assert res["source"] == "det_head" and len(res["detections"][0]) == 1
    print("min_conf: 0.269 dropped at 0.3, kept at 0.2, == 0.3 kept, valid empty stays on head OK")


def test_loss_rejects_nonfinite_and_bad_weights() -> None:
    torch = _torch()
    from python.train import det_head as D

    lab = {"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 9.45}
    tgt = D._collate([D.encode_targets([lab], 192, 256)])
    pred = _good_pred()
    assert math.isfinite(float(D.det_head_loss(pred, tgt)["total"]))

    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    for key in ("heatmap", "size", "offset", "range", "reg_mask"):
        for bad_v in (float("nan"), float("inf")):
            bad = {k: v.clone() for k, v in tgt.items()}
            bad[key].view(-1)[0] = bad_v
            assert raises(lambda: D.det_head_loss(pred, bad)), ("target", key, bad_v)
    for key in ("heatmap", "size", "offset", "range"):
        bad = {k: v.clone() for k, v in pred.items()}
        bad[key].view(-1)[5] = float("nan")
        assert raises(lambda: D.det_head_loss(bad, tgt)), ("pred nan", key)
    for wname in ("heatmap_weight", "size_weight", "offset_weight", "range_weight"):
        for bad_w in (-0.1, float("nan"), float("inf"), float("-inf")):
            assert raises(lambda: D.det_head_loss(pred, tgt, **{wname: bad_w})), (wname, bad_w)
        assert math.isfinite(float(D.det_head_loss(pred, tgt, **{wname: 0.0})["total"]))
    emp = D._collate([D.encode_targets([], 192, 256)])
    pe = D.det_head_loss(pred, emp)
    assert all(math.isfinite(float(pe[k])) for k in pe), pe
    assert float(pe["size"]) == 0.0 and float(pe["offset"]) == 0.0 and float(pe["range"]) == 0.0
    unl = D._collate([D.encode_targets(None, 192, 256)])
    pu = D.det_head_loss(pred, unl)
    assert all(float(pu[k]) == 0.0 for k in pu), pu
    for v in (1e4, -1e4, 1e30, -1e30):
        ex = {k: t.clone() for k, t in pred.items()}
        ex["heatmap"] = torch.full_like(ex["heatmap"], v)
        assert math.isfinite(float(D.det_head_loss(ex, tgt)["total"])), v
        assert math.isfinite(float(D.det_head_loss(ex, emp)["total"])), (v, "empty")
    print("loss: non-finite targets/preds and negative/non-finite weights raise; empty finite; extreme logits finite OK")


def test_warm_start_checkpoint() -> None:
    torch = _torch()
    from python.train.det_head import HEAD_PREFIX, DetHeadModel, warm_start_det_head

    old = _scene().state_dict()
    m = DetHeadModel(_scene(), enabled=True)
    head_before = {k: v.clone() for k, v in m.det_head.state_dict().items()}
    info = warm_start_det_head(m, old)
    non_head = [k for k in m.state_dict() if not k.startswith(HEAD_PREFIX)]
    assert info["copied"] == len(non_head) == info["expected"], (info, len(non_head))
    assert len(info["missing_optional"]) == len(head_before)
    after = m.scene.state_dict()
    for k in old:
        assert torch.equal(after[k], old[k]), k
    for k, v in head_before.items():
        assert torch.equal(m.det_head.state_dict()[k], v), "head changed on warm start"
    victim = next(k for k in old if k.startswith("stem."))
    partial = {k: v for k, v in old.items() if k != victim}
    try:
        warm_start_det_head(DetHeadModel(_scene(), enabled=True), partial)
    except KeyError:
        pass
    else:
        raise AssertionError("missing required key must raise KeyError")
    off = DetHeadModel(_scene())
    info2 = warm_start_det_head(off, old)
    assert info2["copied"] == len(old) and not info2["missing_optional"]
    for k in old:
        assert torch.equal(off.state_dict()[k], old[k])
    src = DetHeadModel(_scene(), enabled=True)
    dst = DetHeadModel(_scene(), enabled=True)
    info3 = warm_start_det_head(dst, src.state_dict())
    assert info3["copied"] == len(src.state_dict())
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v), k
    print(f"warm start: copied {info['copied']}/{len(non_head)} non-head keys, head kept init, missing key -> KeyError OK")


def test_strict_json_and_atomic_write() -> None:
    import os
    import tempfile

    from python.train import det_head as D

    obj = {"a": float("nan"), "b": float("inf"), "c": [1.0, float("-inf")], "d": np.float32("nan"), "e": 2}
    s = D.strict_json_dumps(obj)
    back = json.loads(s)
    assert back == {"a": None, "b": None, "c": [1.0, None], "d": None, "e": 2}, back
    assert "NaN" not in s and "Infinity" not in s
    src = Path(D.__file__).read_text(encoding="utf-8")
    assert "allow_nan=True" not in src.replace(" ", ""), "allow_nan=True is forbidden"
    assert src.count("allow_nan=False") >= 2
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "sub" / "meta.json"
        D.write_json_atomic(out, obj)
        assert json.loads(out.read_text(encoding="ascii")) == back
        assert [p.name for p in out.parent.iterdir()] == ["meta.json"], "temp file left behind"
        real_replace = os.replace

        def fail_replace(*_a, **_k):
            raise OSError("replace failed")
        os.replace = fail_replace
        try:
            D.write_json_atomic(out, {"x": 1})
        except OSError:
            pass
        finally:
            os.replace = real_replace
        assert json.loads(out.read_text(encoding="ascii")) == back, "failed write changed the old file"
        assert [p.name for p in out.parent.iterdir()] == ["meta.json"]
    print("strict JSON: non-finite -> null, allow_nan=False, atomic replace OK")


def test_eval_clip_allowlist() -> None:
    import os
    import shutil
    import tempfile

    from python.train.det_head import eval_clip_allowed

    assert not eval_clip_allowed("clip_005_rain"), "truncated rain name is not a real clip"
    for ok in ("clip015", "clip_003", "clip_005_rain_italy", "CLIP015", "Clip_003", "/some/where/clip015", "clip015/"):
        assert eval_clip_allowed(ok), ok
    for bad in ("clip_000", "CLIP_000", "raw", "raw/", "raw/main", "clip015/raw", "clip015/raw/main",
                "clip_000_copy", "renamed_clip", "clip_008", "clip_028", "", "..", "../clip015",
                "clip015/../clip_000", None, "clip015x"):
        assert not eval_clip_allowed(bad), bad
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "clip_000").mkdir()
        renamed = root / "my_copy"
        shutil.copytree(root / "clip_000", renamed)
        assert not eval_clip_allowed(renamed)
        link = root / "clip015"
        os.symlink(root / "clip_000", link)
        assert not eval_clip_allowed(link), "symlink named clip015 -> clip_000 must be rejected"
        (root / "real" / "clip_003").mkdir(parents=True)
        assert eval_clip_allowed(root / "real" / "clip_003")
    print("allowlist: clip015/clip_003/clip_005_rain_italy only, case-insensitive; clip_000, raw, raw/main, renamed copy, symlink rejected OK")


def test_cli_exit_codes() -> None:
    import subprocess

    from python.train.det_head import main

    assert main([]) == 2
    assert main(["clip015"]) == 0
    assert main(["clip015", "clip_003"]) == 0
    assert main(["clip_000"]) == 1
    assert main(["clip015", "clip_000"]) == 1, "any rejected clip -> non-zero"
    assert main(["clip_000", "raw/main"]) == 1
    mod = str(ROOT / "python" / "train" / "det_head.py")
    for args, want in (([], 2), (["clip_000"], 1), (["clip015", "raw/main"], 1), (["CLIP015"], 0)):
        rc = subprocess.run([sys.executable, "-B", mod, *args], capture_output=True, text=True, cwd=str(ROOT)).returncode
        assert rc == want, (args, rc, want)
    print("CLI: no args 2, any/all rejected 1, all allowed 0 OK")


def test_ascii_only() -> None:
    for rel in ("python/train/det_head.py", "scripts/test_det_head.py"):
        data = (ROOT / rel).read_bytes()
        assert all(b < 128 for b in data), rel
    print("ASCII only OK")



def test_loss_checks_full_target_and_masks() -> None:
    torch = _torch()
    from python.train import det_head as D

    lab = {"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 9.45}
    base_t = D.encode_targets([lab], 192, 256)
    pred = _good_pred()

    def raises(tgt):
        try:
            D.det_head_loss(pred, tgt)
        except ValueError:
            return True
        return False

    # NaN / inf in a regression slot whose reg_mask is 0 (masked out)
    for key in ("size", "offset", "range"):
        for bad_v in (float("nan"), float("inf")):
            t = {k: np.array(v, copy=True) for k, v in base_t.items()}
            slot = 5
            assert t["reg_mask"][slot] == 0.0
            t[key].reshape(t[key].shape[0], -1)[slot, 0] = bad_v
            assert raises(D._collate([t])), (key, bad_v, "masked-out cell")
    # NaN in a heatmap cell that is not a peak, and in an unlabeled frame
    t = {k: np.array(v, copy=True) for k, v in base_t.items()}
    t["heatmap"][0, 0, 0] = float("nan")
    assert raises(D._collate([t])), "heatmap non-peak cell"
    u = D.encode_targets(None, 192, 256)
    u["range"][3] = float("inf")
    assert raises(D._collate([u])), "unlabeled frame target"
    # non-finite masks
    for key in ("reg_mask", "frame_mask"):
        for bad_v in (float("nan"), float("inf")):
            t = {k: np.array(v, copy=True) for k, v in base_t.items()}
            if key == "frame_mask":
                t[key] = np.float32(bad_v)
            else:
                t[key][2] = bad_v
            assert raises(D._collate([t])), (key, bad_v)
    # finite full targets still pass
    assert math.isfinite(float(D.det_head_loss(pred, D._collate([base_t]))["total"]))
    print("loss checks full target, masked-out cells, unlabeled frames and masks for NaN/inf OK")


def test_cli_subprocess_rejected_rc() -> None:
    import subprocess

    mod = str(ROOT / "python" / "train" / "det_head.py")
    rc_bad = subprocess.run([sys.executable, "-B", mod, "clip_000"], capture_output=True, text=True, cwd=str(ROOT)).returncode
    rc_none = subprocess.run([sys.executable, "-B", mod], capture_output=True, text=True, cwd=str(ROOT)).returncode
    rc_ok = subprocess.run([sys.executable, "-B", mod, "clip015"], capture_output=True, text=True, cwd=str(ROOT)).returncode
    assert rc_bad == 1, rc_bad
    assert rc_none == 2, rc_none
    assert rc_ok == 0, rc_ok
    print(f"CLI subprocess rc: clip_000 -> {rc_bad}, no args -> {rc_none}, clip015 -> {rc_ok} OK")



def test_loss_nan_target_with_all_zero_mask_raises() -> None:
    from python.train import det_head as D

    pred = _good_pred()
    # unlabeled frame: frame_mask 0, reg_mask all zero, no supervised cell
    u = D.encode_targets(None, 192, 256)
    assert float(u["frame_mask"]) == 0.0 and float(u["reg_mask"].sum()) == 0.0
    assert float(D.det_head_loss(pred, D._collate([u]))["total"]) == 0.0
    for key in ("heatmap", "size", "offset", "range"):
        for bad_v in (float("nan"), float("inf")):
            t = {k: np.array(v, copy=True) for k, v in u.items()}
            t[key].reshape(-1)[0] = bad_v
            try:
                D.det_head_loss(pred, D._collate([t]))
            except ValueError:
                continue
            raise AssertionError(f"{key}={bad_v} with an all-zero mask must raise ValueError")
    # labeled frame whose only object is masked out (reg_mask all zero)
    z = D.encode_targets([{"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 9.45}], 192, 256)
    z["reg_mask"][:] = 0.0
    z["size"][0, 0] = float("nan")
    try:
        D.det_head_loss(pred, D._collate([z]))
    except ValueError:
        pass
    else:
        raise AssertionError("NaN size with reg_mask all zero must raise ValueError")
    print("NaN/inf target with zero supervised cells raises ValueError OK")


def test_decode_itself_rejects_bad_output() -> None:
    from python.train import det_head as D

    assert len(D.decode_detections(_good_pred())[0]) == 1
    for name, bad in (("nan", None), ("neg_size", None)):
        p = _good_pred()
        if name == "nan":
            p["heatmap"][0, 0, 0, 0] = float("nan")
        else:
            p["size"][0, 0, 1, 1] = -1.0
        assert D.decode_detections(p) == [[]], name
    print("decode_detections alone returns no detections for a bad output OK")



def test_flag_parsing() -> None:
    from python.train.det_head import DetHeadModel, parse_det_head_flag

    for off in (None, False, "", "  ", "false", "FALSE", "0", "off", "OFF", "Off"):
        assert parse_det_head_flag(off) is False, off
        m = DetHeadModel(_scene(), enabled=off)
        assert m.enabled is False and m.det_head is None, off
    assert DetHeadModel(_scene()).enabled is False, "unset default is OFF"
    for on in (True, "1", "on", "ON", "TRUE", "true", "True"):
        assert parse_det_head_flag(on) is True, on
        m = DetHeadModel(_scene(), enabled=on)
        assert m.enabled is True and m.det_head is not None, on
    for bad in ("maybe", "2", "enabled", 1, 0, 0.0, [], {}):
        try:
            parse_det_head_flag(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"unknown flag {bad!r} must raise ValueError")
        try:
            DetHeadModel(_scene(), enabled=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"constructor accepted unknown flag {bad!r}")
    print("flag parsing: false/0/off/''/unset OFF; 1/on/TRUE ON; unknown raises OK")


def test_loss_pinned_values() -> None:
    torch = _torch()
    from python.train import det_head as D

    h, w = 4, 4
    heat_t = torch.zeros(1, 1, h, w)
    heat_t[0, 0, 1, 2] = 1.0
    tgt = {
        "heatmap": heat_t,
        "size": torch.tensor([[[3.0, 5.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]),
        "offset": torch.tensor([[[0.25, 0.75], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]]),
        "range": torch.tensor([[10.0, 0.0, 0.0, 0.0]]),
        "index": torch.tensor([[1 * w + 2, 0, 0, 0]]),
        "reg_mask": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        "frame_mask": torch.tensor([1.0]),
    }
    pred = {
        "heatmap": torch.zeros(1, 1, h, w),
        "size": torch.zeros(1, 2, h, w),
        "offset": torch.zeros(1, 2, h, w),
        "range": torch.zeros(1, 1, h, w),
    }
    pred["size"][0, :, 1, 2] = torch.tensor([4.0, 5.5])
    pred["offset"][0, :, 1, 2] = torch.tensor([0.5, 0.25])
    pred["range"][0, 0, 1, 2] = 12.0
    out = D.det_head_loss(pred, tgt)
    # Hand values: logits 0 -> p 0.5. Positive cell: -log(0.5)*0.25 = 0.1732868.
    # 15 negative cells at target 0: each -log(0.5)*0.25 = 0.1732868. Sum / 1 positive = 16 * 0.1732868.
    expect = {
        "heatmap": 2.772588722239781,
        "size": 0.75,      # (|4-3| + |5.5-5|) / 2
        "offset": 0.375,   # (|0.5-0.25| + |0.25-0.75|) / 2
        "range": 1.5,      # smooth-L1, beta 1, err 2 -> 2 - 0.5
        "total": 2.772588722239781 + 0.1 * 0.75 + 0.375 + 1.5,
    }
    for k, v in expect.items():
        got = float(out[k])
        assert abs(got - v) < 1e-5, (k, got, v)
    print("pinned loss:", {k: round(float(out[k]), 6) for k in expect}, "OK")


def test_threshold_exact_boundaries() -> None:
    torch = _torch()
    from python.train import det_head as D

    logit = math.log(0.3 / 0.7)
    p = _good_pred(logit)
    score = float(torch.sigmoid(p["heatmap"][0, 0, 9, 15]))
    assert score == 0.3 or abs(score - 0.3) < 1e-7, score
    assert len(D.decode_detections(p, thresh=score)[0]) == 1, "score == min_conf must be kept"
    below = _good_pred(logit - 1e-3)
    assert len(D.decode_detections(below, thresh=score)[0]) == 0
    # peak threshold is the same min_conf on the heatmap peak
    res = D.detect_with_fallback(_flag_on_model(p), None, lambda: ["old"], min_conf=score)
    assert res["source"] == "det_head" and len(res["detections"][0]) == 1, res
    print("threshold boundary: score == min_conf kept, just below dropped OK")


def test_no_pretrained_or_download() -> None:
    import socket
    import tempfile

    from python.train import det_head as D

    src = Path(D.__file__).read_text(encoding="utf-8")
    for word in ("pretrained", "torch.hub", "load_state_dict_from_url", "urlopen", "download"):
        assert word not in src, word
    calls = []

    def boom(*_a, **_k):
        calls.append(1)
        raise RuntimeError("network disabled")

    saved = (socket.socket.connect, socket.create_connection)
    socket.socket.connect = boom
    socket.create_connection = boom
    old_home = os.environ.get("TORCH_HOME")
    try:
        with tempfile.TemporaryDirectory() as td:
            os.environ["TORCH_HOME"] = td
            m = D.DetHeadModel(_scene(), enabled=True)
            x = _torch().rand(1, 3, 192, 256)
            with _torch().no_grad():
                out = m.detect_features(x)
            assert tuple(out["heatmap"].shape) == (1, 1, 24, 32)
            assert os.listdir(td) == [], "something was written to TORCH_HOME"
    finally:
        socket.socket.connect, socket.create_connection = saved
        if old_home is None:
            os.environ.pop("TORCH_HOME", None)
        else:
            os.environ["TORCH_HOME"] = old_home
    assert not calls
    print("no pretrained backbone: no download hooks, TORCH_HOME untouched, sockets unused OK")



def _synth_row():
    """One labeled row: ego at origin facing +Y, main camera from clip015 if present, else the clip015 rig values."""
    rows, rig = _clip015_rows()
    if rows is not None:
        import copy
        row = copy.deepcopy(rows[166])
        return row, rig
    rig = {"pos_m": [0.0, 1.2, 1.26], "direction": [0.0, 0.9945218953682733, -0.10452846326765347],
           "up": [0.0, 0.10452846326765347, 0.9945218953682733], "resolution": [640, 480],
           "intrinsics": {"fx": 785.004628, "fy": 785.004628, "cx": 320.0, "cy": 240.0}}
    veh = {"id": 1, "pos": [0.38, 14.08, 0.0], "dir": [0.0, 1.0, 0.0], "length_m": 4.67, "width_m": 2.02, "height_m": 1.39}
    row = {"ego": {"pos": [0.0, 0.0, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]},
           "cams": {"main": dict(rig)}, "traffic": [veh]}
    return row, rig


def _labels(row, rig):
    from python.train.det_head import traffic_box_labels
    return traffic_box_labels(row, out_w=640, out_h=480, rig_main=rig)


def test_geometry_label_validation() -> None:
    import copy

    from python.train import det_head as D

    row, rig = _synth_row()
    base = _labels(row, rig)
    assert base, "baseline row must yield labels"
    n_base = len(base)

    # _vec3: non-sequence, short, non-numeric, non-finite
    assert D._vec3("abc") is None and D._vec3([1.0, 2.0]) is None
    assert D._vec3([1.0, "x", 2.0]) is None and D._vec3([1.0, float("nan"), 2.0]) is None
    assert D._vec3([1.0, 2.0, 3.0]) is not None

    # ego basis failures -> None (no labels invented)
    for bad_ego in ({"dir": [0, 1, 0], "up": [0, 0, 1]},
                    {"pos": [0, 0, 0], "dir": [0, 0, 0], "up": [0, 0, 1]},
                    {"pos": [0, 0, 0], "dir": [0, 1, 0], "up": [0, 2, 0]},
                    {"pos": [0, 0, 0], "dir": [0, 1, 0]}):
        r = copy.deepcopy(row); r["ego"] = bad_ego
        assert _labels(r, rig) is None, bad_ego
    assert D.frame_label_status(None) == "unlabeled" and D.frame_label_status(["traffic"]) == "unlabeled"

    # camera model: K list of 4 (clip_003 layout) equals intrinsics mapping
    r = copy.deepcopy(row)
    cam = dict(rig)
    intr = cam.pop("intrinsics", None)
    if intr is None:
        intr = {"fx": cam["K"][0], "fy": cam["K"][1], "cx": cam["K"][2], "cy": cam["K"][3]}
    cam.pop("K", None)
    cam["K"] = [intr["fx"], intr["fy"], intr["cx"], intr["cy"]]
    r["cams"] = {"main": cam}
    r_ref = copy.deepcopy(row); rc = dict(rig); rc.pop("K", None); rc["intrinsics"] = dict(intr); r_ref["cams"] = {"main": rc}
    got_k, got_i = _labels(r, None), _labels(r_ref, None)
    assert got_k and got_i and len(got_k) == len(got_i), (got_k, got_i)
    for a, b in zip(got_k, got_i):
        assert np.allclose(a["box"], b["box"]) and abs(a["range_m"] - b["range_m"]) < 1e-9
    # bad K shapes / missing camera fields / non-positive focal -> None
    for bad_cam in ({**cam, "K": [1.0, 2.0, 3.0]}, {**cam, "K": "x"},
                    {k: v for k, v in cam.items() if k != "direction"},
                    {**cam, "K": [0.0, intr["fy"], intr["cx"], intr["cy"]]},
                    {**cam, "K": [intr["fx"], -1.0, intr["cx"], intr["cy"]]},
                    {**cam, "K": ["a", intr["fy"], intr["cx"], intr["cy"]]}):
        r = copy.deepcopy(row); r["cams"] = {"main": bad_cam}
        assert _labels(r, None) is None, bad_cam

    # vehicle validation: non-mapping skipped, bad pos/dir/dims/heading skipped, others kept
    good = copy.deepcopy(row["traffic"][0])
    bads = ["junk",
            {**good, "pos": None},
            {**good, "dir": [float(v) for v in D._ego_basis(row["ego"])[1][:, 2]]},
            {**good, "length_m": 0.0},
            {**good, "width_m": float("nan")},
            {**good, "height_m": "tall"},
            {k: v for k, v in good.items() if k != "dir"}]
    for bad in bads:
        r = copy.deepcopy(row); r["traffic"] = [bad] + list(row["traffic"])
        got = _labels(r, rig)
        assert got is not None and len(got) == n_base, (bad, got)

    # behind the camera: dropped
    r = copy.deepcopy(row)
    behind = copy.deepcopy(good); behind["pos"] = [0.0, -20.0, 0.0]
    r["traffic"] = [behind]
    assert _labels(r, rig) == []

    # visibility: fully outside dropped; less than half inside dropped; more than half kept and clipped
    r = copy.deepcopy(row)
    far_side = copy.deepcopy(good); far_side["pos"] = [60.0, 12.0, 0.0]
    r["traffic"] = [far_side]
    assert _labels(r, rig) == [], "vehicle far outside the image must be dropped"
    # tiny box: area <= 1 px, fully inside the image, dropped
    origin, basis = D._ego_basis(row["ego"])
    def _place(fwd, lat=0.0):
        t = copy.deepcopy(good)
        t["pos"] = (np.asarray(origin) + np.asarray(basis) @ np.array([lat, fwd, 0.0])).tolist()
        return t
    r = copy.deepcopy(row)
    r["traffic"] = [_place(2500.0)]
    assert _labels(r, rig) == [], "sub-pixel box inside the image must be dropped"
    # partial visibility: under half inside dropped, over half inside kept
    r = copy.deepcopy(row); r["traffic"] = [_place(12.0, -4.0)]
    assert _labels(r, rig) == [], "less than half inside must be dropped"
    r = copy.deepcopy(row); r["traffic"] = [_place(12.0, -3.5)]
    assert len(_labels(r, rig) or []) == 1, "more than half inside must be kept"

    # unlabeled row -> None
    r = copy.deepcopy(row); r["traffic"] = None
    assert _labels(r, rig) is None
    print("geometry/label validation branches OK")


def test_encode_targets_edges() -> None:
    from python.train import det_head as D

    labs = [{"cls": 0, "box": (10.0 + 3 * i, 20.0, 20.0 + 3 * i, 30.0), "range_m": 5.0} for i in range(5)]
    t = D.encode_targets(labs, 192, 256, max_objects=3)
    assert int(t["reg_mask"].sum()) == 3, "max_objects caps the stored objects"
    bad = [{"cls": 0, "box": (50.0, 20.0, 40.0, 30.0), "range_m": 5.0},
           {"cls": 0, "box": (50.0, 30.0, 60.0, 30.0), "range_m": 5.0},
           {"cls": 0, "box": (300.0, 20.0, 320.0, 30.0), "range_m": 5.0},
           {"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 5.0}]
    t = D.encode_targets(bad, 192, 256)
    assert int(t["reg_mask"].sum()) == 1 and int((t["heatmap"] == 1).sum()) == 1
    # gaussian drawing at the grid edge and direct out-of-range guard
    h = np.zeros((6, 6), np.float32)
    D._draw_gaussian(h, 0, 0, 2)
    assert h[0, 0] > 0.9
    h2 = np.zeros((6, 6), np.float32)
    D._draw_gaussian(h2, 9, 2, 1)
    D._draw_gaussian(h2, 2, -3, 1)
    assert float(h2.sum()) == 0.0, "centres outside the grid draw nothing"
    print("encode_targets: max_objects, degenerate boxes, off-grid centres, edge gaussian OK")


def test_numpy_output_validation() -> None:
    torch = _torch()
    from python.train import det_head as D

    good = _good_pred()
    npd = {k: v.numpy().copy() for k, v in good.items()}
    assert D.head_output_problem(npd) is None, D.head_output_problem(npd)
    assert len(D.decode_detections(npd)[0]) == 1
    cases = {}
    p = dict(npd); p["range"] = None; cases["none"] = (p, "range is None")
    p = dict(npd); p["heatmap"] = npd["heatmap"].astype(np.complex64); cases["complex"] = (p, "heatmap is complex")
    p = dict(npd); p["size"] = npd["size"].astype(np.int32); cases["int"] = (p, "size is not floating point")
    p = dict(npd); p["offset"] = npd["offset"].astype(bool); cases["bool"] = (p, "offset is not floating point")
    p = dict(npd); p["range"] = npd["range"][:, :, :0, :]; cases["empty"] = (p, "range is empty")
    p = dict(npd); p["size"] = npd["size"].copy(); p["size"][0, 0, 0, 0] = np.nan; cases["nan"] = (p, "size has NaN or inf")
    p = dict(npd); p["range"] = npd["range"].copy(); p["range"][0, 0, 1, 1] = np.inf; cases["inf"] = (p, "range has NaN or inf")
    p = dict(npd); p["size"] = "not an array"; cases["string"] = (p, None)
    for name, (bad, why) in cases.items():
        got = D.head_output_problem(bad)
        assert got is not None, name
        if why is not None:
            assert got == why, (name, got, why)
        assert D.decode_detections(bad) == [[]], name
    # tensor branches: None and complex tensor reasons
    p = dict(good); p["offset"] = None
    assert D.head_output_problem(p) == "offset is None"
    p = dict(good); p["heatmap"] = good["heatmap"].to(torch.complex64)
    assert D.head_output_problem(p) == "heatmap is complex"
    p = {k: v[:, :, :0, :] for k, v in good.items()}
    assert D.head_output_problem(p) == "heatmap is empty", D.head_output_problem(p)
    assert D.head_output_problem(None) == "output is not a mapping"
    bf = {k: v.to(torch.bfloat16) for k, v in good.items()}
    assert D.head_output_problem(bf) is None, D.head_output_problem(bf)
    assert D.head_output_problem([good]) == "output is not a mapping"
    print("numpy output validation:", ", ".join(cases), "OK")


def test_output_shape_validation() -> None:
    torch = _torch()
    from python.train import det_head as D

    good = _good_pred()
    p = dict(good); p["range"] = good["range"][0]
    assert D.head_output_problem(p) == "outputs must be (B, C, H, W)"
    p = dict(good); p["heatmap"] = torch.cat([good["heatmap"], good["heatmap"]], dim=1)
    assert D.head_output_problem(p) == "heatmap class count"
    p = dict(good); p["offset"] = torch.zeros(1, 1, 24, 32)
    assert D.head_output_problem(p) == "output shapes disagree"
    p = dict(good); p["offset"] = good["offset"].clone(); p["offset"][0, 0, 0, 0] = -0.1
    assert D.head_output_problem(p) == "offset outside [0, 1]"
    print("shape/class/offset validation reasons OK")


def test_warm_start_rejects_extra_and_mismatch() -> None:
    torch = _torch()
    from python.train.det_head import HEAD_PREFIX, DetHeadModel, warm_start_det_head

    old = dict(_scene().state_dict())
    extra = dict(old); extra["not_a_key.weight"] = torch.zeros(1)
    m = DetHeadModel(_scene(), enabled=True)
    before = {k: v.clone() for k, v in m.state_dict().items()}
    try:
        warm_start_det_head(m, extra)
    except KeyError:
        pass
    else:
        raise AssertionError("unexpected checkpoint key must raise KeyError")
    victim = next(k for k in old if k.startswith("stem.") and old[k].dim() >= 1)
    mism = dict(old); mism[victim] = torch.zeros(tuple(old[victim].shape[:-1]) + (old[victim].shape[-1] + 1,))
    try:
        warm_start_det_head(m, mism)
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch must raise ValueError")
    # numpy weights are accepted
    npw = {k: v.numpy() for k, v in old.items()}
    info = warm_start_det_head(m, npw)
    assert info["copied"] == len(old)
    # head weights from a full checkpoint are copied into the head
    src = DetHeadModel(_scene(), enabled=True)
    with torch.no_grad():
        for p in src.det_head.parameters():
            p.add_(1.0)
    dst = DetHeadModel(_scene(), enabled=True)
    warm_start_det_head(dst, src.state_dict())
    for k, v in src.det_head.state_dict().items():
        assert torch.equal(dst.det_head.state_dict()[k], v), k
    # flag off: a checkpoint carrying head keys is unexpected
    off = DetHeadModel(_scene())
    try:
        warm_start_det_head(off, src.state_dict())
    except KeyError:
        pass
    else:
        raise AssertionError("head keys into a flag-off model must raise KeyError")
    print("warm start: unexpected key KeyError, shape mismatch ValueError, numpy ok, head copied OK")


def test_loss_optional_masks_and_missing_keys() -> None:
    torch = _torch()
    from python.train import det_head as D

    lab = {"cls": 0, "box": (100.0, 60.0, 140.0, 90.0), "range_m": 9.45}
    tgt = D._collate([D.encode_targets([lab], 192, 256)])
    pred = _good_pred()
    full = float(D.det_head_loss(pred, tgt)["total"])
    no_fm = {k: v for k, v in tgt.items() if k != "frame_mask"}
    assert abs(float(D.det_head_loss(pred, no_fm)["total"]) - full) < 1e-6, "missing frame_mask == frame_mask 1"
    zero_fm = dict(tgt); zero_fm["frame_mask"] = torch.zeros_like(tgt["frame_mask"])
    z = D.det_head_loss(pred, zero_fm)
    assert float(z["size"]) == 0.0 and float(z["offset"]) == 0.0 and float(z["range"]) == 0.0, "frame_mask 0 must drop regression"
    assert float(tgt["reg_mask"].sum()) > 0
    assert abs(float(D.focal_heatmap_loss(pred["heatmap"], tgt["heatmap"], None))
               - float(D.focal_heatmap_loss(pred["heatmap"], tgt["heatmap"], tgt["frame_mask"]))) < 1e-6
    partial = {k: v for k, v in tgt.items() if k != "reg_mask"}
    try:
        D.det_head_loss(pred, partial)
    except KeyError:
        pass
    else:
        raise AssertionError("missing reg_mask should surface as KeyError, not be skipped")
    print("optional frame_mask paths and missing reg_mask OK")


def test_eval_matching_rules() -> None:
    from python.train.det_head import evaluate_detections

    gt = [{"cls": 0, "box": (10.0, 10.0, 50.0, 50.0), "range_m": 12.0}]
    used_twice = [{"cls": 0, "box": (10.0, 10.0, 50.0, 50.0), "range_m": 12.0}]
    r = evaluate_detections([("labeled", gt + gt, used_twice)])
    assert r["matched"] == 1, "one detection cannot match two GT boxes"
    wrong_cls = [{"cls": 1, "box": (10.0, 10.0, 50.0, 50.0), "range_m": 12.0}]
    assert evaluate_detections([("labeled", gt, wrong_cls)])["matched"] == 0
    # IoU exactly 0.5 counts (>=): GT 40x40, det shifted so inter/union = 0.5 -> shift 40/3
    # GT (10,10)-(50,50); det (30,10)-(70,30): inter 20*20=400, union 1600+800-400=2000, IoU 0.2 exactly
    half = [{"cls": 0, "box": (30.0, 10.0, 70.0, 30.0), "range_m": 12.0}]
    iou = 0.2
    r_half = evaluate_detections([("labeled", gt, half)], iou_thr=iou)
    assert r_half["matched"] == 1, "IoU == thr matches"
    assert evaluate_detections([("labeled", gt, half)], iou_thr=iou + 1e-6)["matched"] == 0
    print("eval matching: used detections, class mismatch, IoU boundary OK")


def test_train_guards_and_stem_option() -> None:
    torch = _torch()
    from python.train.det_head import DetHeadModel, train_det_head

    img = np.random.default_rng(1).random((3, 192, 256)).astype(np.float32)
    lab = [{"cls": 0, "box": (100.0, 60.0, 150.0, 100.0), "range_m": 12.0}]
    try:
        train_det_head(DetHeadModel(_scene(), enabled=True), [], steps=1)
    except ValueError as exc:
        assert "no training samples" in str(exc), exc
    else:
        raise AssertionError("empty samples must raise ValueError")
    m = DetHeadModel(_scene(), enabled=True)
    stem_before = {k: v.clone() for k, v in m.scene.stem.state_dict().items()}
    head_before = {k: v.clone() for k, v in m.det_head.state_dict().items()}
    hist = train_det_head(m, [(img, lab)], steps=3, batch=1, train_stem=False)
    assert len(hist) == 3
    for k, v in stem_before.items():
        assert torch.equal(m.scene.stem.state_dict()[k], v), "train_stem=False must leave the stem unchanged"
    assert any(not torch.equal(m.det_head.state_dict()[k], v) for k, v in head_before.items())
    m2 = DetHeadModel(_scene(), enabled=True)
    train_det_head(m2, [(img, lab)], steps=3, batch=1, train_stem=True)
    assert any(not torch.equal(m2.scene.stem.state_dict()[k], v) for k, v in stem_before.items())
    print("train guards: empty samples raise; train_stem False/True OK")


def test_metadata_and_json_edges() -> None:
    from python.train import det_head as D

    assert "head_params" not in D.det_head_metadata(None)
    assert "head_params" not in D.det_head_metadata(D.DetHeadModel(_scene()))
    assert "head_params" in D.det_head_metadata(D.DetHeadModel(_scene(), enabled=True))
    s = D.strict_json_dumps({"z": complex(1, 2), "n": np.float64("inf"), "l": (1, None)})
    assert json.loads(s) == {"l": [1, None], "n": None, "z": None}, s
    print("metadata head_params only when flag on; complex -> null OK")


def test_clip_allowlist_edges() -> None:
    from python.train.det_head import EVAL_CLIP_ALLOWLIST, eval_clip_allowed

    assert "clip_005_rain_italy" in EVAL_CLIP_ALLOWLIST and "clip_005_rain" not in EVAL_CLIP_ALLOWLIST
    assert eval_clip_allowed("clip_005_rain_italy") and eval_clip_allowed("CLIP_005_RAIN_ITALY")
    assert not eval_clip_allowed("clip_005_rain")
    for bad in (None, "", "   ", 5, "/", "./", "clip015/.."):
        assert not eval_clip_allowed(bad), bad
    import os, tempfile
    with tempfile.TemporaryDirectory() as td:
        os.symlink(os.path.join(td, "clip015"), os.path.join(td, "clip_000"))
        assert not eval_clip_allowed(os.path.join(td, "clip_000")), "name outside the allowlist stays rejected even if it resolves to an allowed clip"
    print("allowlist edges: rain dir name kept, truncated rejected, None/blank/non-str rejected OK")


def test_stem_stage_guard() -> None:
    torch = _torch()
    import torch.nn as nn
    from python.train.det_head import DetHeadModel

    scene = _scene()
    m = DetHeadModel(scene, enabled=False)
    short = nn.Sequential(nn.Conv2d(3, 8, 3), nn.ReLU(), nn.Conv2d(8, 8, 3), nn.ReLU())
    orig = scene.stem.conv
    scene.stem.conv = short
    try:
        m.enabled = True
        DetHeadModel.__init__(m, scene, enabled=True)
    except ValueError:
        pass
    else:
        raise AssertionError("a stem with fewer than 4 stages must raise ValueError")
    finally:
        scene.stem.conv = orig
    print("stem stage guard OK")


def _skip_without_deps(fn):
    import functools

    @functools.wraps(fn)
    def wrapped():
        if _MISSING:
            skip_check(fn.__name__, " and ".join(_MISSING) + " not installed")
            return
        return fn()

    return wrapped


for _test_name, _test_fn in list(globals().items()):
    if _test_name.startswith("test_") and callable(_test_fn):
        globals()[_test_name] = _skip_without_deps(_test_fn)


TESTS = (
    test_default_off_scene_identical,
    test_head_shapes_ranges,
    test_one_shared_stem,
    test_targets_centernet,
    test_losses_terms,
    test_decode_recovers_planted_peak,
    test_contact_point_geometry,
    test_null_traffic_is_unlabeled,
    test_eval_metrics,
    test_train_step_reduces_loss,
    test_metadata_strict_json,
    test_runtime_rejects_bad_outputs_flag_on,
    test_heatmap_probability_range_guard,
    test_min_conf_term_alone,
    test_loss_rejects_nonfinite_and_bad_weights,
    test_warm_start_checkpoint,
    test_strict_json_and_atomic_write,
    test_eval_clip_allowlist,
    test_cli_exit_codes,
    test_ascii_only,
    test_loss_checks_full_target_and_masks,
    test_cli_subprocess_rejected_rc,
    test_loss_nan_target_with_all_zero_mask_raises,
    test_decode_itself_rejects_bad_output,
    test_flag_parsing,
    test_loss_pinned_values,
    test_threshold_exact_boundaries,
    test_no_pretrained_or_download,
    test_geometry_label_validation,
    test_encode_targets_edges,
    test_numpy_output_validation,
    test_output_shape_validation,
    test_warm_start_rejects_extra_and_mismatch,
    test_loss_optional_masks_and_missing_keys,
    test_eval_matching_rules,
    test_train_guards_and_stem_option,
    test_metadata_and_json_edges,
    test_clip_allowlist_edges,
    test_stem_stage_guard,
)


def main() -> int:
    failed = 0
    for fn in TESTS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
        else:
            if not _MISSING:
                print(f"PASS {fn.__name__}")
    if _MISSING:
        print(f"{len(TESTS)} checks skipped")
        return 1 if failed else 0
    print(f"{len(TESTS) - failed}/{len(TESTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
