#!/usr/bin/env python3
"""``lane_gt_from_record``: slots a short stored vector does not fill are NaN, not 0.0 m.

A zero in a lane-center slot reads as "the lane is under the bumper". Padding
with it made a short record look like a centered lane to every reader that
looks at the value instead of the mask. These checks pin:

* the pad: unfilled value slots NaN, mask 0; the filled prefix untouched; the
  confidence slot (index 13, not a position, a BCE target) stays a finite 0.0
  like ``pack_lane_gt``'s "no lane";
* the readers: eval centres, the lookahead table, the CSV rows, the contact-sheet
  label, ``val_summary`` and the head-bias constants never turn the pad into a 0 m;
* the train path (``labels_for_row`` -> ``scene_loss``) and the eval path
  (``val_summary``) of a NaN-padded record give a FINITE loss / metric.

Hypothesis is a dev-only dep; it runs derandomized so CI is not flaky.
"""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402
from python.debug.lane_targets import (  # noqa: E402
    LANE_GT_DIM,
    lane_center_is_valid,
    lane_gt_from_record,
    lane_x_from_vector,
    score_centers,
    tech_from_hit,
)

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep (requirements-dev.txt)
    given = None

SHORT = {"lane_gt": [0.4, -1.5, 2.3], "lane_gt_valid": [1, 1, 1]}


def check_short_vector_pads_nan() -> None:
    vals, valid = lane_gt_from_record(SHORT)
    assert vals.shape == (LANE_GT_DIM,) and valid.shape == (LANE_GT_DIM,)
    assert vals[:3].tolist() == [np.float32(0.4), np.float32(-1.5), np.float32(2.3)]
    assert valid[:3].tolist() == [1.0, 1.0, 1.0]
    # slot 3 is the 10 m center: it was 0.0 (a centered lane), now NaN.
    assert math.isnan(float(vals[3])), f"10 m center slot = {vals[3]}"
    assert np.isnan(vals[3:LANE_GT_DIM - 1]).all(), vals
    assert (valid[3:] == 0.0).all(), valid
    # The confidence slot is a BCE target, not a position: finite 0.0 = "no lane".
    assert float(vals[-1]) == 0.0
    # The 8 m center interpolates 5 m and 10 m: a missing 10 m makes it NaN, not 0.16.
    x8 = lane_x_from_vector(vals)
    assert x8 is None or math.isnan(x8), f"8 m center = {x8}"
    assert not lane_center_is_valid(valid)


def check_empty_and_mask_shorter_than_values() -> None:
    vals, valid = lane_gt_from_record({"lane_gt": [], "lane_gt_valid": []})
    assert np.isnan(vals[:-1]).all() and float(vals[-1]) == 0.0 and float(valid.sum()) == 0.0
    # Values longer than the mask: only the common prefix is a filled slot.
    vals, valid = lane_gt_from_record({"lane_gt": [1.0] * 6, "lane_gt_valid": [1, 1]})
    assert vals[:2].tolist() == [1.0, 1.0] and np.isnan(vals[2:-1]).all()
    assert valid.tolist() == [1.0, 1.0] + [0.0] * (LANE_GT_DIM - 2)


def check_full_and_overlong_vectors_unchanged() -> None:
    full = [float(k) for k in range(LANE_GT_DIM)]
    vals, valid = lane_gt_from_record({"lane_gt": full + [9.0, 9.0], "lane_gt_valid": [1.0] * (LANE_GT_DIM + 2)})
    assert vals.tolist() == full and valid.tolist() == [1.0] * LANE_GT_DIM
    # A stored NaN with mask 0 (painted rows) and a finite value with mask 0 both pass through.
    rec = tech_from_hit(None, None, None, True)
    vals, valid = lane_gt_from_record(rec)
    assert np.isnan(vals[:-1]).all() and float(valid.sum()) == 0.0
    vals, valid = lane_gt_from_record({"lane_gt": [0.0] * LANE_GT_DIM, "lane_gt_valid": [0.0] * LANE_GT_DIM})
    assert vals.tolist() == [0.0] * LANE_GT_DIM  # stored values are not rewritten, the mask speaks


def check_scalar_fallback_unchanged() -> None:
    vals, valid = lane_gt_from_record({"lane_offset_m": -0.4, "heading_err_rad": 0.2, "lane_width_m": 3.5, "off_road": False})
    assert float(valid.sum()) == LANE_GT_DIM and np.isfinite(vals).all()
    vals, valid = lane_gt_from_record(None)
    assert np.isnan(vals[:-1]).all() and float(valid.sum()) == 0.0 and float(vals[-1]) == 0.0
    # Only one of the two arrays present: not the stored-vector path.
    vals, valid = lane_gt_from_record({"lane_gt": [1.0] * LANE_GT_DIM})
    assert float(valid.sum()) == 0.0


# ----------------------------------------------------------------- readers

def check_eval_centers_are_nan_for_a_short_record() -> None:
    from scripts.eval_scene_lanes import _centers

    good = tech_from_hit(-0.4, 0.2, 3.5, False)
    masked_finite = {"lane_gt": [0.0] * LANE_GT_DIM, "lane_gt_valid": [0.0] * LANE_GT_DIM}
    got = _centers([{"tech": good}, {"tech": SHORT}, {"tech": masked_finite}, {"tech": {}}])
    assert math.isfinite(got[0])
    assert all(math.isnan(v) for v in got[1:]), f"short / masked / empty rows read as {got[1:]}"


def check_lookahead_table_and_csv_skip_the_pad() -> None:
    import csv
    import tempfile

    from python.debug.eval_report import lookahead_table, prediction_records, write_predictions_csv

    gt, _ = lane_gt_from_record(SHORT)
    pred = np.full((LANE_GT_DIM,), 0.5, dtype=np.float32)
    rows = [{"i": 1, "t": 1.0, "pred": pred, "gt": gt, "conf": 0.9}]
    table = lookahead_table(rows)
    # 5 m has a real GT (0.4); 10/20/30 m are padded: n must be 0, not a scored 0 m.
    assert [t["n"] for t in table[:4]] == [1, 0, 0, 0], table
    rec = prediction_records(rows)[0]
    assert rec["gt_c10"] is None and rec["gt_center_8m"] is None and rec["err_8m"] is None
    assert rec["abs_err_8m"] is None, rec["abs_err_8m"]
    # A NaN prediction against a real GT: no NaN error either (abs_err_8m is not routed through json_num).
    good_gt = lane_gt_from_record(tech_from_hit(-0.4, 0.2, 3.5, False))[0]
    rec_nan_pred = prediction_records([{"i": 2, "t": 2.0, "pred": np.full((LANE_GT_DIM,), np.nan), "gt": good_gt, "conf": 0.1}])[0]
    assert rec_nan_pred["pred_center_8m"] is None and rec_nan_pred["err_8m"] is None and rec_nan_pred["abs_err_8m"] is None
    assert rec_nan_pred["gt_center_8m"] is not None
    with tempfile.TemporaryDirectory() as tmp:
        path = write_predictions_csv(Path(tmp) / "p.csv", rows)
        text = path.read_text(encoding="utf-8").lower()
        assert "nan" not in text, text
        assert list(csv.DictReader(text.splitlines()))[0]["gt_c10"] == ""


def check_contact_sheet_label_has_no_nan_error() -> None:
    from lane_contact_sheet import label_for

    gt, _ = lane_gt_from_record(SHORT)
    text = label_for("rec", {"i": 3, "pred": [0.5] * LANE_GT_DIM, "gt": gt.tolist()})
    assert "nan" not in text.lower() and "err8" not in text, text


def check_huber_constants_ignore_the_pad() -> None:
    from python.train.train_scene import huber_slot_constants

    rows = [{"tech": SHORT}, {"tech": SHORT}, {"tech": tech_from_hit(-0.4, 0.2, 3.5, False)}]
    const = huber_slot_constants(rows)
    assert np.isfinite(const).all()
    only_short = huber_slot_constants([{"tech": SHORT}, {"tech": SHORT}])
    assert float(only_short[3]) == 0.0 and float(only_short[0]) != 0.0  # slot 3 has no valid value: left at the empty 0


# --------------------------------------------------- train and eval paths

def check_train_path_loss_is_finite() -> None:
    try:
        import torch
        from python.train.scene_net import SceneNet, labels_for_row, scene_loss
        from python.train.train_scene import _as_target
    except Exception:
        skip_check("train_path_loss_is_finite", "torch unavailable")
        return
    torch.manual_seed(0)
    net = SceneNet()
    x = torch.zeros(1, 3, net.canvas_h, net.canvas_w)
    pred, _ = net(x, torch.tensor([0.2]), net.initial_state())
    for name, tech in (("short", SHORT), ("empty", {"lane_gt": [], "lane_gt_valid": []}),
                       ("full", tech_from_hit(-0.4, 0.2, 3.5, False))):
        labels = labels_for_row({"tech": tech})
        assert np.isnan(labels["lane_gt"][:-1]).any() == (name != "full"), name
        step = scene_loss(pred, _as_target(labels, torch.device("cpu")), ("lane_gt",))
        for key in ("total", "lane_reg", "conf_bce"):
            val = float(step[key].detach())
            assert math.isfinite(val), f"{name}: {key} = {val}"
    # The short record supervises only its 3 valid slots: a different 10 m prediction does not move it.
    labels = labels_for_row({"tech": SHORT})
    t = _as_target(labels, torch.device("cpu"))
    a = float(scene_loss(pred, t, ("lane_gt",))["lane_reg"].detach())
    moved = pred.lane_gt.detach().clone()
    moved[..., 3:12] += 5.0
    pred2 = dataclasses.replace(pred, lane_gt=moved)
    b = float(scene_loss(pred2, t, ("lane_gt",))["lane_reg"].detach())
    assert abs(a - b) < 1e-6, (a, b)


def check_eval_path_metric_is_finite() -> None:
    from python.train.train_scene import val_summary

    gt_good = lane_x_from_vector(lane_gt_from_record(tech_from_hit(-0.4, 0.2, 3.5, False))[0])
    gt_short = lane_x_from_vector(lane_gt_from_record(SHORT)[0])
    nan = float("nan")
    pairs = [(gt_good + 0.1, gt_good), (nan if gt_short is None else gt_short, nan if gt_short is None else gt_short),
             (0.2, nan)]
    out = val_summary(pairs, None, {"n": 0})
    assert out["n"] == 1 and math.isfinite(out["rms"]) and abs(out["rms"] - 0.1) < 1e-6, out
    assert all(v is None or math.isfinite(v) for k, v in out.items() if isinstance(v, float))


CHECKS = [check_short_vector_pads_nan, check_empty_and_mask_shorter_than_values, check_full_and_overlong_vectors_unchanged,
          check_scalar_fallback_unchanged, check_eval_centers_are_nan_for_a_short_record,
          check_lookahead_table_and_csv_skip_the_pad, check_contact_sheet_label_has_no_nan_error,
          check_huber_constants_ignore_the_pad, check_train_path_loss_is_finite, check_eval_path_metric_is_finite]


def check_pad_property() -> None:
    if given is None:
        skip_check("pad_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    vec = st.lists(st.floats(-50, 50) | st.just(float("nan")), max_size=20)
    msk = st.lists(st.sampled_from([0.0, 1.0]), max_size=20)

    @settings(max_examples=200, deadline=None, derandomize=True, suppress_health_check=[HealthCheck.too_slow])
    @given(vec, msk)
    def prop(v, m):
        vals, valid = lane_gt_from_record({"lane_gt": v, "lane_gt_valid": m})
        n = min(LANE_GT_DIM, len(v), len(m))
        assert vals.shape == valid.shape == (LANE_GT_DIM,)
        np.testing.assert_array_equal(vals[:n].astype(np.float32), np.asarray(v[:n], dtype=np.float32))
        np.testing.assert_array_equal(valid[:n], np.asarray(m[:n], dtype=np.float32))
        assert (valid[n:] == 0.0).all()
        # No unfilled position slot is ever a finite number; the confidence slot is a finite 0.0.
        assert np.isnan(vals[n:LANE_GT_DIM - 1]).all()
        if n < LANE_GT_DIM:
            assert float(vals[-1]) == 0.0

    prop()


CHECKS.append(check_pad_property)


def main() -> None:
    for fn in CHECKS:
        fn()
        print(f"ok {fn.__name__}", flush=True)
    print("test_lane_gt_nan_pad: OK")


if __name__ == "__main__":
    main()
