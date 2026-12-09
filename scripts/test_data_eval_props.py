#!/usr/bin/env python3
"""Adversarial properties of the data / eval pipeline, plus the fixes they found.

Jitter (photometric_jitter) checks moved to branch gvd/photometric-jitter-fix.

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
    assert [r["i"] for r in rows] == [9, 1, 2, 3], [(r["i"], r["t"]) for r in rows]  # unknown (NaN) t sorts as 0.0, i.e. after negative t and alongside t=0; here all other t are positive, so it comes first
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
    # A mask shorter than the vector is malformed: the whole sample is dropped,
    # the same policy as the Hough grader's _gt_arrays (which returns None). That side is pinned in the
    # Hough grader's own test (check_short_mask_drop_matches_lane_head_eval), kept there so its live-path
    # guard's allowlist stays unchanged.
    assert _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": [1.0]})["n_boundaries"] == 0
    assert _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": [1.0, 1.0]})["n_boundaries"] == 0
    assert _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": np.ones(LANE_GT_DIM - 1)})["n_boundaries"] == 0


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


# ------------------- round @97e1d5e survivors: D7, L2/L3/L5, S2, S3, C2

def check_short_mask_sample_is_not_counted_as_no_paint() -> None:
    """D7: a sample dropped for a malformed (short) mask leaves every counter alone."""
    for short in ([1.0], [1.0, 1.0], np.ones(LANE_GT_DIM - 1)):
        res = _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": short})
        assert res["n_no_paint"] == 0 and res["fp_rate"] is None, (short, res)
        assert res["n_boundaries"] == 0, (short, res)
    # Control: a real no-paint frame is still counted.
    res = _lh({"has_paint": False, "lane_gt": np.zeros(LANE_GT_DIM)})
    assert res["n_no_paint"] == 1, res


def check_mask_threshold_is_strictly_above_half() -> None:
    """L2/L3/L5: a mask value of 0.25, 0.5 or NaN is not a boundary (the test is ``> 0.5``)."""
    for v in (0.25, 0.5, NAN, -1.0, 0.0):
        valid = np.zeros(LANE_GT_DIM)
        valid[1] = v  # 5 m left boundary
        valid[4] = v
        res = _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": valid})
        assert res["n_boundaries"] == 0, (v, res)
    for v in (0.5000001, 0.75, 1.0):
        valid = np.zeros(LANE_GT_DIM)
        valid[1] = v
        res = _lh({"lane_gt": np.zeros(LANE_GT_DIM), "lane_gt_valid": valid})
        assert res["n_boundaries"] == 1, (v, res)


def _rows_order(lines: list[str]) -> list[int]:
    import json
    import tempfile

    from scripts.eval_scene_lanes import _rows

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "state.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return [r["i"] for r in _rows(root)]


def check_eval_scene_lanes_inf_t_sorts_as_zero() -> None:
    """S2: a +inf / -inf ``t`` is an unknown time and sorts as 0.0 (after negative t, before positive t)."""
    import json

    inf, ninf = json.dumps(float("inf")), json.dumps(float("-inf"))
    got = _rows_order(['{"i": 1, "t": %s}' % inf, '{"i": 2, "t": -5.0}', '{"i": 3, "t": 1.0}'])
    assert got == [2, 1, 3], got
    got = _rows_order(['{"i": 1, "t": %s}' % ninf, '{"i": 2, "t": -5.0}', '{"i": 3, "t": 1.0}'])
    assert got == [2, 1, 3], got
    # Same key as a missing t: stable order keeps the file order between them.
    got = _rows_order(['{"i": 1, "t": %s}' % inf, '{"i": 2}', '{"i": 3, "t": 0.0}'])
    assert got == [1, 2, 3], got


def check_eval_scene_lanes_unparseable_t_does_not_raise() -> None:
    """S3: an unparseable ``t`` string is an unknown time (sorts as 0.0), not an exception."""
    for bad in ('"abc"', '"1,5"', '"12s"'):
        got = _rows_order(['{"i": 1, "t": %s}' % bad, '{"i": 2, "t": -5.0}', '{"i": 3, "t": 1.0}'])
        assert got == [2, 1, 3], (bad, got)


def _direct_score(pred, truth) -> dict:
    """The direct (unrescaled) arithmetic of score_centers, written out here as the reference."""
    pairs = [(float(a), float(b)) for a, b in zip(pred, truth) if math.isfinite(float(a)) and math.isfinite(float(b))]
    n = len(pairs)
    if n == 0:
        return {"n": 0, "r": None, "rms": None, "rms_mean": None, "bias": None}
    err = [a - b for a, b in pairs]
    my = sum(b for _a, b in pairs) / n
    out = {"n": n, "r": None, "rms": math.sqrt(sum(e * e for e in err) / n), "bias": sum(err) / n,
           "rms_mean": math.sqrt(sum((b - my) ** 2 for _a, b in pairs) / n)}
    if n < 3:
        return out
    mx = sum(a for a, _b in pairs) / n
    vx = sum((a - mx) ** 2 for a, _b in pairs)
    vy = sum((b - my) ** 2 for _a, b in pairs)
    if vx < 1e-12 or vy < 1e-12:
        return out
    out["r"] = sum((a - mx) * (b - my) for a, b in pairs) / math.sqrt(vx * vy)
    return out


def _same_bits(a, b) -> bool:
    import struct

    if a is None or b is None:
        return a is None and b is None
    return struct.pack(">d", a) == struct.pack(">d", b)


def check_score_centers_below_1e100_is_bit_identical_to_direct() -> None:
    """C2: every input whose largest magnitude is <= 1e100 takes the direct path, bit for bit."""
    import random

    rng = random.Random(20261209)
    cases = [([2e10, 0.0, 1.0], [0.0, 1e10, 2.0]), ([1e10, 0, 1], [0, 1e10, 2]),
             ([1e11] * 3, [0, 0, 0]), ([1e100, -1e100], [1e100, 1e98]), ([1e10 + 1], [1e10])]
    for _ in range(400):
        k = rng.randint(1, 6)
        mag = 10 ** rng.uniform(9, 100)
        cases.append(([rng.uniform(-1, 1) * mag for _ in range(k)], [rng.uniform(-1, 1) * mag for _ in range(k)]))
    for p, t in cases:
        top = max(max(abs(a), abs(b)) for a, b in zip(p, t))
        if top > 1e100:
            continue
        got, want = score_centers(p, t), _direct_score(p, t)
        for key in ("n", "r", "rms", "rms_mean", "bias"):
            ok = got[key] == want[key] if key == "n" else _same_bits(got[key], want[key])
            assert ok, (key, p, t, got, want)


CHECKS = [
    check_time_holdout_partitions_with_nan_t, check_time_holdout_missing_t_unchanged,
    check_eval_scene_lanes_rows_survive_nan_t, check_time_holdout_partition_property, check_holdout_mask_missing_t,
    check_score_centers_edges, check_score_centers_huge_finite_inputs, check_score_centers_normal_scale_is_bit_identical,
    check_score_centers_properties,
    check_worst_frames_nan_loss_is_refused_and_counted, check_worst_frames_dump_reports_nan_count,
    check_worst_frames_topn_property,
    check_lane_head_eval_respects_valid_mask, check_lane_head_eval_without_a_mask_is_unchanged,
    check_lane_head_eval_mask_property, check_pack_lane_gt_properties,
    check_short_mask_sample_is_not_counted_as_no_paint, check_mask_threshold_is_strictly_above_half,
    check_eval_scene_lanes_inf_t_sorts_as_zero, check_eval_scene_lanes_unparseable_t_does_not_raise,
    check_score_centers_below_1e100_is_bit_identical_to_direct,
]


def main() -> None:
    for fn in CHECKS:
        fn()
        print(f"ok {fn.__name__}", flush=True)
    print("test_data_eval_props: OK")


if __name__ == "__main__":
    main()
