#!/usr/bin/env python3
"""Adversarial properties of the data / eval pipeline, plus the five fixes they found.

Moved from the research branch (commit e779ecf, ``research_tests/test_data_eval_props.py``).
Each ``check_*`` names its invariant. Hypothesis is a dev-only dep
(``requirements-dev.txt``); the property checks run derandomized so CI is not flaky,
and are skipped visibly (``skip_check``) when it is not installed.

Fixed here (each check failed on main before its fix):

* ``lane_head_eval.score`` honours ``lane_gt_valid`` (an invalid-but-finite slot is not a boundary).
* ``time_holdout`` and ``eval_scene_lanes._rows``: a non-finite ``t`` is "time unknown":
  the row stays on the train side (as a missing ``t`` already did); both splits are never emptied.
* ``WorstFrames``: a NaN loss is not ranked. It is refused and counted (``nan_loss`` in the dump).
* ``score_centers``: finite but huge inputs (1e200) no longer raise OverflowError.
* ``photometric_jitter``: identity params are the identity on uint8; a uint8 frame is always 0..255.

The ``lane_gt_from_record`` short-vector pad is its own change (``test_lane_gt_nan_pad.py``).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402
from python.debug.lane_head_eval import score as lh_score  # noqa: E402
from python.debug.lane_targets import LANE_GT_DIM, pack_lane_gt, score_centers, time_holdout  # noqa: E402
from python.train.continual import holdout_mask  # noqa: E402
from python.train.cam_strip import photometric_jitter  # noqa: E402
from python.train.val_worst import WorstFrames  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep
    given = None

NAN = float("nan")


def _settings(n: int):
    return settings(max_examples=n, deadline=None, derandomize=True, database=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


class _FixedRng:
    def __init__(self, vals):
        self.vals = list(vals)

    def uniform(self, a, b):
        return self.vals.pop(0)


# --------------------------------------------------- I1 time_holdout / NaN t

def check_time_holdout_partitions_with_nan_t() -> None:
    rows = [{"t": NAN}, {"t": 0.0}, {"t": 1.0}, {"t": 2.0}]
    tr, ho = time_holdout(rows, 0.2)
    assert len(tr) + len(ho) == len(rows), f"train={tr} hold={ho}"
    assert ho and [r["t"] for r in ho] == [2.0], ho  # the NaN row neither empties nor joins the holdout
    assert rows[0] in tr
    # Two NaN rows and nothing else: one partition, both in train (no time span to cut).
    tr, ho = time_holdout([{"t": NAN}, {"t": NAN}], 0.2)
    assert len(tr) == 2 and ho == []
    # +/-inf is "unknown" too: it must not stretch the span so the holdout is empty.
    tr, ho = time_holdout([{"t": float("inf")}, {"t": 0.0}, {"t": 1.0}, {"t": 2.0}], 0.2)
    assert len(tr) + len(ho) == 4 and [r["t"] for r in ho] == [2.0]


def check_time_holdout_missing_t_unchanged() -> None:
    rows = [{"t": 0.0}, {}, {"t": None}, {"t": "x"}, {"t": 1.0}, {"t": 2.0}]
    tr, ho = time_holdout(rows, 0.2)
    assert len(tr) + len(ho) == len(rows) and [r.get("t") for r in ho] == [2.0]
    assert time_holdout([], 0.2) == ([], [])


def check_eval_scene_lanes_rows_survive_nan_t() -> None:
    import tempfile
    import json

    from scripts.eval_scene_lanes import _rows

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        lines = [json.dumps({"i": i, "t": float(i), "tech": {}}) for i in (3, 1, 2)]
        lines.append('{"i": 9, "t": NaN, "tech": {}}')
        (root / "state.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows = _rows(root)
    assert [r["i"] for r in rows] == [9, 1, 2, 3], [(r["i"], r["t"]) for r in rows]  # unknown t sorts first, the rest by time
    tr, ho = time_holdout(rows, 0.2)
    assert len(tr) + len(ho) == 4 and ho, (len(tr), len(ho))


def check_time_holdout_partition_property() -> None:
    if given is None:
        skip_check("time_holdout_partition_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    ts = st.lists(st.one_of(st.floats(0, 100), st.just(NAN), st.just(float("inf")), st.none()), min_size=0, max_size=10)

    @_settings(400)
    @given(ts, st.floats(0.05, 0.95))
    def prop(times, frac):
        rows = [{"t": t, "k": k} for k, t in enumerate(times)]
        tr, ho = time_holdout(rows, frac)
        assert sorted(r["k"] for r in tr + ho) == list(range(len(rows)))  # every row in exactly one side
        assert all(r["t"] is not None and math.isfinite(r["t"]) for r in ho)  # holdout only has known times
        known = [r["t"] for r in rows if r["t"] is not None and math.isfinite(r["t"])]
        if len(set(known)) >= 2:
            assert ho, (times, frac)  # a real time span always yields a holdout

    prop()


def check_holdout_mask_missing_t() -> None:
    base = 1.7963e9
    rows = [{"t": base + 0.1 * k, "session": "s"} for k in range(100)]
    clean = sum(holdout_mask(rows, 0.2))
    rows2 = [dict(r) for r in rows]
    rows2[50] = {"session": "s"}
    assert abs(sum(holdout_mask(rows2, 0.2)) - clean) <= 2


# ------------------------------------------------------ I4 score_centers

def check_score_centers_edges() -> None:
    assert score_centers([], [])["n"] == 0
    s = score_centers([1.0], [2.0])
    assert s["n"] == 1 and s["r"] is None and abs(s["rms"] - 1) < 1e-12
    assert score_centers([1, 1, 1], [0, 1, 2])["r"] is None
    assert score_centers([NAN, 1.0], [0.0, 1.0])["n"] == 1


def check_score_centers_huge_finite_inputs() -> None:
    s = score_centers([1e200, 0.0, 1.0], [-1e200, 0.0, 2.0])
    assert s["n"] == 3 and all(s[k] is not None and math.isfinite(s[k]) for k in ("rms", "bias", "rms_mean")), s
    assert abs(s["rms"] / 2e200 - math.sqrt(1.0 / 3.0)) < 1e-9, s["rms"]
    assert abs(s["bias"] / 1e200 - 2.0 / 3.0) < 1e-9, s["bias"]  # err = [2e200, 0, -1]
    assert abs(s["rms_mean"] / 1e200 - math.sqrt(2.0 / 9.0)) < 1e-9, s["rms_mean"]  # truth = [-1e200, 0, 2]
    # The 1e200 pair dominates and is anti-correlated: r is -1 to within the 1.0 vs 2.0 tail.
    assert s["r"] is not None and abs(s["r"] + 1.0) < 1e-6, s["r"]
    # r is scale-invariant: the same shape scaled by 1e200 gives the same r as at ordinary scale.
    base = score_centers([1.0, 0.0, 1e-200], [-1.0, 0.0, 2e-200])
    scaled = score_centers([1e200, 0.0, 1.0], [-1e200, 0.0, 2.0])
    assert abs(base["r"] - scaled["r"]) < 1e-9, (base["r"], scaled["r"])
    one = score_centers([1e300], [-1e300])
    assert one["n"] == 1 and math.isfinite(one["rms"])


def check_score_centers_normal_scale_is_bit_identical() -> None:
    p, t = [0.1, -0.2, 0.35, 1.2], [0.0, 0.1, 0.3, 1.0]
    s = score_centers(p, t)
    err = [a - b for a, b in zip(p, t)]
    assert s["rms"] == math.sqrt(sum(e * e for e in err) / 4)
    assert s["bias"] == sum(err) / 4


def check_score_centers_properties() -> None:
    if given is None:
        skip_check("score_centers_properties", "hypothesis not installed (dev-only dep; CI installs it)")
        return

    @_settings(300)
    @given(st.lists(st.tuples(st.floats(-50, 50), st.floats(-50, 50)), min_size=3, max_size=30))
    def prop(pairs):
        s = score_centers([a for a, _ in pairs], [b for _, b in pairs])
        assert s["rms"] >= 0 and math.isfinite(s["rms"])
        if s["r"] is not None:
            assert -1 - 1e-9 <= s["r"] <= 1 + 1e-9
        assert s["rms"] + 1e-9 >= abs(s["bias"])

    prop()

    big = st.floats(-1e300, 1e300, allow_nan=False, allow_infinity=False)

    @_settings(300)
    @given(st.lists(st.tuples(big, big), min_size=0, max_size=12))
    def prop_big(pairs):  # any finite input: no exception; finite rms unless the error itself exceeds float range
        s = score_centers([a for a, _ in pairs], [b for _, b in pairs])
        assert s["n"] == len(pairs)
        if s["rms"] is not None and all(math.isfinite(a - b) for a, b in pairs):
            assert math.isfinite(s["rms"])
            if s["r"] is not None:
                assert -1 - 1e-9 <= s["r"] <= 1 + 1e-9

    prop_big()


# ---------------------------------------------------- I5 WorstFrames NaN

def _worst(losses, n):
    w = WorstFrames(n)
    for k, v in enumerate(losses):
        w.note(v, {"i": k, "t": float(k)}, [0.0], [0.0], [1.0])
    return w


def check_worst_frames_nan_loss_is_refused_and_counted() -> None:
    w = _worst([5.0, NAN, 1.0, 9.0, 3.0, 7.0], 3)
    assert [it["i"] for it in w.ranked()] == [3, 5, 0], [it["i"] for it in w.ranked()]
    assert w.nan_loss == 1 and w._seen == 5
    # A leading NaN used to poison the heap root: every later frame was dropped or kept wrongly.
    w = _worst([NAN, 1.0, 2.0], 2)
    assert [it["i"] for it in w.ranked()] == [2, 1]
    w = _worst([NAN, NAN], 3)
    assert w.ranked() == [] and w.nan_loss == 2
    # inf is a legal worst (it compares); it stays ranked first.
    w = _worst([1.0, float("inf"), 2.0], 2)
    assert [it["i"] for it in w.ranked()] == [1, 2]


def check_worst_frames_dump_reports_nan_count() -> None:
    import json
    import tempfile

    w = _worst([5.0, NAN, NAN, 9.0], 2)
    with tempfile.TemporaryDirectory() as tmp:
        path = w.write(tmp, run="r", epoch=1, step=2, recording="rec", cams=None)
        dump = json.loads(path.read_text(encoding="utf-8"))
    assert dump["nan_loss"] == 2 and dump["scored"] == 2 and [f["i"] for f in dump["frames"]] == [3, 0]


def check_worst_frames_topn_property() -> None:
    if given is None:
        skip_check("worst_frames_topn_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    vals = st.one_of(st.floats(-1e6, 1e6), st.just(NAN), st.just(float("inf")), st.just(float("-inf")))

    @_settings(400)
    @given(st.lists(vals, max_size=40), st.integers(0, 10))
    def prop(losses, n):
        w = _worst(losses, n)
        got = [it["i"] for it in w.ranked()]
        real = [(v, k) for k, v in enumerate(losses) if not math.isnan(v)]
        want = [k for _v, k in sorted(real, key=lambda e: (-e[0], e[1]))[:n]]  # ties: the earlier frame
        assert got == want, (losses, n, got, want)
        assert w.nan_loss == (len(losses) - len(real) if n > 0 else 0)

    prop()


# ------------------------------------------------ I6 photometric_jitter

def check_jitter_shape_dtype_range() -> None:
    rng = np.random.RandomState(0)
    for dt in (np.uint8, np.float32):
        img = (rng.rand(12, 16, 3) * (255 if dt == np.uint8 else 1)).astype(dt)
        out = photometric_jitter(img, np.random.RandomState(1))
        assert out.shape == img.shape and out.dtype == img.dtype
        assert out.min() >= 0 and out.max() <= (255 if dt == np.uint8 else 1)


def check_jitter_identity_params_are_identity_on_uint8() -> None:
    img = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    out = photometric_jitter(img, _FixedRng([0.0, 1.0, 1.0]))
    bad = np.flatnonzero(out.astype(int) - img.astype(int))
    assert bad.size == 0, f"changed {bad.size}/256: {img.ravel()[bad[:5]].tolist()} -> {out.ravel()[bad[:5]].tolist()}"
    f = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8, 1)
    assert np.allclose(photometric_jitter(f, _FixedRng([0.0, 1.0, 1.0])), f, atol=1e-6)


def check_jitter_uint8_rounds_to_nearest() -> None:
    img = np.full((2, 2, 1), 100, np.uint8)
    up = photometric_jitter(img, _FixedRng([0.55 / 255.0, 1.0, 1.0]))  # +0.55 DN: nearest is 101
    down = photometric_jitter(img, _FixedRng([0.45 / 255.0, 1.0, 1.0]))  # +0.45 DN: nearest is 100
    assert int(up.min()) == int(up.max()) == 101 and int(down.min()) == int(down.max()) == 100, (up.ravel(), down.ravel())


def check_jitter_dark_uint8_frame_is_still_0_255() -> None:
    img = np.ones((4, 4, 3), np.uint8)  # max == 1: was misread as a [0, 1] float frame
    out = photometric_jitter(img, _FixedRng([0.08, 1.0, 1.0]))
    assert out.dtype == np.uint8 and int(out.max()) >= 20, int(out.max())  # +0.08 of 255 is ~20 DN
    black = np.zeros((4, 4, 3), np.uint8)  # an all-black frame: brightness +0.08 must still lift it
    assert int(photometric_jitter(black, _FixedRng([0.08, 1.0, 1.0])).max()) >= 20


def check_jitter_float_0_255_frame_keeps_its_scale() -> None:
    f = (np.arange(64, dtype=np.float32) * 4.0).reshape(8, 8, 1)  # a float frame in 0..252
    out = photometric_jitter(f, _FixedRng([0.0, 1.0, 1.0]))
    assert np.allclose(out, f, atol=1e-3), (out.max(), f.max())


def check_jitter_float_frame_scale_guess_boundary() -> None:
    f = np.full((2, 2, 1), 2.0, np.float32)  # max 2.0 > 1.5: a 0..255 float frame, +0.08 -> about +20
    out = photometric_jitter(f, _FixedRng([0.08, 1.0, 1.0]))
    assert float(out.max()) > 20.0, float(out.max())
    g = np.full((2, 2, 1), 1.0, np.float32)  # max 1.0 <= 1.5: a [0, 1] float frame, clipped to 1
    assert float(photometric_jitter(g, _FixedRng([0.08, 1.0, 1.0])).max()) <= 1.0


def check_jitter_uint8_monotone_and_bounded_property() -> None:
    if given is None:
        skip_check("jitter_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return

    @_settings(150)
    @given(st.integers(0, 255), st.floats(-0.08, 0.08), st.floats(0.85, 1.15), st.floats(0.8, 1.2))
    def prop(v, b, c, g):
        a = np.full((2, 2, 3), v, np.uint8)
        out = photometric_jitter(a, _FixedRng([b, c, g]))
        assert out.dtype == np.uint8 and out.shape == a.shape and len(set(out.ravel().tolist())) == 1
        # brightness 0 / contrast 1 / gamma 1 round-trips every level
        assert int(photometric_jitter(a, _FixedRng([0.0, 1.0, 1.0])).max()) == v

    prop()

    @_settings(100)
    @given(st.floats(-0.08, 0.08), st.floats(0.85, 1.15), st.floats(0.8, 1.2))
    def mono(b, c, g):  # the jitter is a monotone map of the grey level
        ramp = np.arange(256, dtype=np.uint8).reshape(1, 256, 1)
        out = photometric_jitter(ramp, _FixedRng([b, c, g])).ravel().astype(int)
        assert (np.diff(out) >= 0).all()

    mono()


# ------------------------------------------- I7 lane_head_eval valid mask

class _Res:
    lanes_bev = [[{"x": -1.8, "y": 0}, {"x": -1.8, "y": 40}], [{"x": 1.8, "y": 0}, {"x": 1.8, "y": 40}]]


def _lh(sample):
    return lh_score([sample], lambda s: _Res())


def check_lane_head_eval_respects_valid_mask() -> None:
    gt = np.zeros(LANE_GT_DIM)
    res = _lh({"lane_gt": gt, "lane_gt_valid": np.zeros(LANE_GT_DIM)})
    assert res["n_boundaries"] == 0 and res["mae_m"] is None and res["recall"] is None, res
    # Only the 10 m left boundary (slot 4) is valid: exactly that one is scored, |(-1.8) - 0.5|.
    gt = np.full(LANE_GT_DIM, 7.0)
    gt[4] = 0.5
    valid = np.zeros(LANE_GT_DIM)
    valid[4] = 1.0
    res = _lh({"lane_gt": gt, "lane_gt_valid": valid})
    assert res["n_boundaries"] == 1 and res["n_matched"] == 1 and abs(res["mae_m"] - 2.3) < 1e-9, res
    # A centre/heading/confidence slot being valid is not a boundary.
    valid = np.zeros(LANE_GT_DIM)
    valid[[0, 12, 13]] = 1.0
    assert _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": valid})["n_boundaries"] == 0
    # A mask shorter than the vector: the slots it does not cover are not valid.
    assert _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": [1.0]})["n_boundaries"] == 0
    assert _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": [1.0, 1.0]})["n_boundaries"] == 1  # slot 1 = 5 m left


def check_lane_head_eval_without_a_mask_is_unchanged() -> None:
    gt = np.full(LANE_GT_DIM, np.nan)
    gt[1], gt[2] = -1.8, 1.8  # the 5 m left / right, finite only
    res = _lh({"lane_gt": gt})
    assert res["n_boundaries"] == 2 and res["n_matched"] == 2 and res["mae_m"] == 0.0 and res["recall"] == 1.0, res
    # With a mask: NaN stays out even when the mask says valid (finite check kept).
    res = _lh({"lane_gt": gt, "lane_gt_valid": np.ones(LANE_GT_DIM)})
    assert res["n_boundaries"] == 2


def check_lane_head_eval_mask_property() -> None:
    if given is None:
        skip_check("lane_head_eval_mask_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    cell = st.floats(-5, 5) | st.just(NAN)

    @_settings(250)
    @given(st.lists(cell, min_size=LANE_GT_DIM, max_size=LANE_GT_DIM),
           st.lists(st.sampled_from([0.0, 1.0]), min_size=LANE_GT_DIM, max_size=LANE_GT_DIM))
    def prop(gt, valid):
        res = _lh({"lane_gt": gt, "lane_gt_valid": valid})
        want = sum(1 for k in range(4) for s in (1, 2)
                   if valid[3 * k + s] > 0.5 and math.isfinite(gt[3 * k + s]))
        assert res["n_boundaries"] == want, (gt, valid, res)

    prop()


# ------------------------------------------------------- I8 pack_lane_gt

def check_pack_lane_gt_properties() -> None:
    if given is None:
        skip_check("pack_lane_gt_properties", "hypothesis not installed (dev-only dep; CI installs it)")
        return

    @_settings(300)
    @given(st.floats(-5, 5), st.one_of(st.none(), st.floats(-0.5, 0.5)), st.floats(0.01, 8), st.one_of(st.none(), st.booleans()))
    def prop(off, he, w, offroad):
        v, m = pack_lane_gt(lane_offset_m=off, heading_err_rad=he, lane_width_m=w, off_road=offroad)
        assert v.shape == (LANE_GT_DIM,) and m.shape == (LANE_GT_DIM,)
        assert np.all(np.isfinite(v[m > 0.5]))
        for k in range(4):
            if m[3 * k] > 0.5:
                assert v[3 * k + 1] <= v[3 * k] <= v[3 * k + 2]
        assert 0 <= v[-1] <= 1

    prop()


CHECKS = [
    check_time_holdout_partitions_with_nan_t, check_time_holdout_missing_t_unchanged,
    check_eval_scene_lanes_rows_survive_nan_t, check_time_holdout_partition_property, check_holdout_mask_missing_t,
    check_score_centers_edges, check_score_centers_huge_finite_inputs, check_score_centers_normal_scale_is_bit_identical,
    check_score_centers_properties,
    check_worst_frames_nan_loss_is_refused_and_counted, check_worst_frames_dump_reports_nan_count,
    check_worst_frames_topn_property,
    check_jitter_shape_dtype_range, check_jitter_identity_params_are_identity_on_uint8,
    check_jitter_uint8_rounds_to_nearest, check_jitter_dark_uint8_frame_is_still_0_255, check_jitter_float_0_255_frame_keeps_its_scale, check_jitter_float_frame_scale_guess_boundary,
    check_jitter_uint8_monotone_and_bounded_property,
    check_lane_head_eval_respects_valid_mask, check_lane_head_eval_without_a_mask_is_unchanged,
    check_lane_head_eval_mask_property, check_pack_lane_gt_properties,
]


def main() -> None:
    for fn in CHECKS:
        fn()
        print(f"ok {fn.__name__}", flush=True)
    print("test_data_eval_props: OK")


if __name__ == "__main__":
    main()
