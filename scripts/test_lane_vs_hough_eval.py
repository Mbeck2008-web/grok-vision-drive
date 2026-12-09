#!/usr/bin/env python3
"""Offline learned-vs-Hough lane eval: analytic fixture, shared mask, misses, splits, determinism.

python/debug/lane_vs_hough_eval.py + scripts/eval_lane_vs_hough.py (CLI only).

Seam: ``evaluate(samples, predictors)`` takes the predictors. The analytic checks
stub both methods with exact polylines (learned = GT + 0.6 m, hough = GT - 0.2 m)
so rms / bias / ECE are known in closed form. The CLI checks run the real Hough
(``lanes_from_view``) on tiny synthetic painted frames (lane_fuzz_frames.painted)
and the real LearnedLaneSelector with no --onnx (a miss only if the default model path is missing).

On main before this change the import fails.

    py -3 scripts/test_lane_vs_hough_eval.py
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

from lane_fuzz_frames import painted  # noqa: E402
from python.debug import lane_vs_hough_eval as ev  # noqa: E402
from python.debug.lane_head_eval import score as lh_score  # noqa: E402
from python.debug.lane_targets import LANE_GT_DIM, LOOKAHEADS_M, lane_gt_from_record  # noqa: E402
from python.perception.lanes import LaneResult, lanes_from_view  # noqa: E402

HALF = 1.75
BRIGHT = np.full((24, 32, 3), 128, dtype=np.uint8)
DARK = np.full((24, 32, 3), 20, dtype=np.uint8)


def gt_vec(centers):
    v = np.full((LANE_GT_DIM,), np.nan, dtype=np.float64)
    for k, c in enumerate(centers):
        if c is None:
            continue
        v[3 * k: 3 * k + 3] = (c, c - HALF, c + HALF)
    v[-1] = 1.0
    return v


def straight(c=0.0):
    return [c] * len(LOOKAHEADS_M)


def curved(a=0.003):
    return [a * y * y for y in LOOKAHEADS_M]


def lines(centers, off, *, sides=("l", "r")):
    pts = [(y, c) for y, c in zip(LOOKAHEADS_M, centers) if c is not None]
    out = []
    if "l" in sides:
        out.append([{"x": c + off - HALF, "y": y, "z": 0.0} for y, c in pts])
    if "r" in sides:
        out.append([{"x": c + off + HALF, "y": y, "z": 0.0} for y, c in pts])
    return out


def fixture():
    """11 frames: f8 masked, f9 no paint; the other 9 are scored."""
    spec = [
        ("f00", straight(), BRIGHT, {}),
        ("f01", straight(0.3), BRIGHT, {}),
        ("f02", straight(), BRIGHT, {}),
        ("f03", straight(-0.3), BRIGHT, {}),
        ("f04", curved(0.003), BRIGHT, {}),
        ("f05", curved(-0.003), BRIGHT, {}),
        ("f06", straight(), DARK, {}),
        ("f07", straight(), BRIGHT, {"road_type": np.array("tunnel")}),
        ("f08", straight(), BRIGHT, {"mask": np.array("junction")}),
        ("f09", straight(), BRIGHT, {"has_paint": False}),
        ("f10", [0.1, 0.1, None, None], BRIGHT, {}),
    ]
    out = []
    for name, centers, img, extra in spec:
        s = {"_name": name, "main": img, "lane_gt": gt_vec(centers), "has_paint": True, "_centers": centers}
        s.update(extra)
        out.append(s)
    return out


def stub_predictors(calls=None):
    def learned(s):
        if calls is not None:
            calls.append(("learned", s["_name"]))
        if s["_name"] == "f03":
            return None, "fallback"
        sides = ("l",) if s["_name"] == "f02" else ("l", "r")
        return LaneResult(conf=0.9, lanes_bev=lines(s["_centers"], 0.6, sides=sides), curvature=0.0)

    def hough(s):
        if calls is not None:
            calls.append(("hough", s["_name"]))
        return LaneResult(conf=0.4, lanes_bev=lines(s["_centers"], -0.2), curvature=0.0)

    return {"learned": learned, "hough": hough}


def close(a, b, tol=1e-4):
    assert a is not None and abs(a - b) <= tol, (a, b)


def check_constant_offset_analytic() -> None:
    rep = ev.evaluate(fixture(), stub_predictors())
    L, H = rep["methods"]["learned"], rep["methods"]["hough"]
    a8, a20 = L["at_8m"], L["at_20m"]
    assert (a8["n_gt_valid"], a8["n_scored"], a8["n_miss"]) == (9, 7, 2), a8
    assert a8["miss"] == {"no_output:fallback": 1, "one_side": 1}, a8["miss"]
    close(a8["miss_rate"], 2 / 9)
    close(a8["rms_m"], 0.6)
    close(a8["bias_m"], 0.6)
    assert (a20["n_gt_valid"], a20["n_scored"]) == (8, 6), a20
    close(a20["rms_m"], 0.6)
    close(a20["bias_m"], 0.6)
    for k in ("at_8m", "at_20m"):
        close(H[k]["rms_m"], 0.2)
        close(H[k]["bias_m"], -0.2)
        assert H[k]["n_miss"] == 0 and H[k]["miss_rate"] == 0.0, H[k]
    close(H["at_8m"]["hit_rate"], 1.0)
    close(L["at_8m"]["hit_rate"], 0.0)
    print("constant offset: learned +0.6 -> rms 0.6 bias +0.6, hough -0.2 -> rms 0.2 bias -0.2 OK")


def check_calibration_analytic() -> None:
    rep = ev.evaluate(fixture(), stub_predictors())
    cl, ch = rep["methods"]["learned"]["calibration"], rep["methods"]["hough"]["calibration"]
    # learned: 7 frames at conf 0.9, all |err| 0.6 >= HIT_M: hit 0 -> ECE 0.9 (bin 9).
    assert cl["n"] == 7 and cl["bins"][9]["n"] == 7 and cl["bins"][9]["hit_rate"] == 0.0, cl
    close(cl["ece"], 0.9)
    close(cl["bins"][9]["mean_abs_err_m"], 0.6)
    # hough: 9 frames at conf 0.4, |err| 0.2: hit 1 -> ECE 0.6 (bin 4).
    assert ch["n"] == 9 and ch["bins"][4]["n"] == 9 and ch["bins"][4]["hit_rate"] == 1.0, ch
    close(ch["ece"], 0.6)
    assert ch["distinct_conf"] == 1 and ch["conf_abs_err_r"] is None
    assert "not a probability" in rep["methods"]["hough"]["conf_kind"]
    assert sum(b["n"] for b in cl["bins"]) == cl["n"]
    print("calibration: learned ECE 0.9, hough ECE 0.6 (heuristic conf flagged) OK")


def check_identical_frames_and_mask() -> None:
    calls: list = []
    rep = ev.evaluate(fixture(), stub_predictors(calls))
    fr = rep["frames"]
    all_names = [s["_name"] for s in fixture()]
    scored = ["f00", "f01", "f02", "f03", "f04", "f05", "f06", "f07", "f10"]
    assert fr["names"] == scored, fr["names"]
    assert [n for m, n in calls if m == "learned"] == all_names, calls
    assert [n for m, n in calls if m == "hough"] == all_names, calls
    assert fr["scored_indices"] == [0, 1, 2, 3, 4, 5, 6, 7, 10], fr["scored_indices"]
    assert fr["fed_indices"] == list(range(11)), fr["fed_indices"]
    sets = fr["per_method_scored_indices"]
    assert set(sets) == set(rep["methods"])
    assert len({tuple(v) for v in sets.values()}) == 1
    assert next(iter(sets.values())) == fr["scored_indices"]
    assert "per_method_frame_sha256" not in fr
    assert fr["counts"] == {"samples": 11, "masked": 1, "no_paint": 1, "no_gt_array": 0}, fr["counts"]
    assert fr["masked"] == {"junction": 1}, fr["masked"]
    # The mask is built from GT only: a predictor cannot move it.
    junk = {"learned": lambda s: None, "hough": lambda s: LaneResult(0.0, [], 0.0)}
    rep2 = ev.evaluate(fixture(), junk)
    assert rep2["frames"]["frames_sha256"] == fr["frames_sha256"]
    assert rep2["frames"]["scored_indices"] == fr["scored_indices"]
    assert rep2["methods"]["learned"]["at_8m"]["n_gt_valid"] == rep2["methods"]["hough"]["at_8m"]["n_gt_valid"] == 9
    assert rep2["methods"]["learned"]["at_8m"]["miss_rate"] == 1.0
    assert rep2["methods"]["learned"]["at_8m"]["rms_m"] is None
    print("identical frames: both methods fed all 11 samples in order, scored the same 9; mask independent of output OK")



def check_stateful_predictor_advances_on_masked_and_resets_on_clip() -> None:
    """Masked / no-paint frames advance recurrent state; a clip change resets it.

    A stub whose offset is 0.1 m times ticks-since-reset must be called on every
    sample in file order (including the masked and no-paint frames), and
    ``predictor.reset()`` must run at a name-prefix change or a wall-clock jump.
    """
    # clip a: a00 scored, a01 masked, a02 no-paint, a03 scored
    # clip c: c00 / c01 continuous walls (dt 0.20), c02 wall jump
    # clip d: name-prefix change
    spec = [
        ("a00", {}, {"wall": 1.00}),
        ("a01", {"mask": np.array("junction")}, {"wall": 1.05}),
        ("a02", {"has_paint": False}, {"wall": 1.10}),
        ("a03", {}, {"wall": 1.15}),
        ("c00", {}, {"wall": 10.00}),
        ("c01", {}, {"wall": 10.20}),
        ("c02", {}, {"wall": 25.00}),
        ("d00", {}, {"wall": 25.05}),
    ]
    samples = []
    for name, extra, more in spec:
        s = {"_name": name, "main": BRIGHT, "lane_gt": gt_vec(straight()), "has_paint": True, "_centers": straight()}
        s.update(extra)
        s.update(more)
        samples.append(s)

    log: list = []
    state = {"n": 0}

    def reset() -> None:
        state["n"] = 0
        log.append(("reset", None, None))

    def learned(s):
        state["n"] += 1
        log.append(("learned", s["_name"], {"n": state["n"], "dt": s.get("_dt_s"), "clip_reset": s.get("_clip_reset")}))
        return LaneResult(conf=0.9, lanes_bev=lines(s["_centers"], 0.1 * state["n"]), curvature=0.0)

    def hough(s):
        log.append(("hough", s["_name"], {"dt": s.get("_dt_s"), "clip_reset": s.get("_clip_reset")}))
        return LaneResult(conf=0.4, lanes_bev=lines(s["_centers"], -0.2), curvature=0.0)

    learned.reset = reset  # type: ignore[attr-defined]
    ev.evaluate(samples, {"learned": learned, "hough": hough})

    order = [name for kind, name, _info in log if kind == "learned"]
    names = [s["_name"] for s in samples]
    assert order == names, order
    assert [name for kind, name, _info in log if kind == "hough"] == names

    def info(name):
        hits = [i for kind, n, i in log if kind == "learned" and n == name]
        assert hits, name
        return hits[0]

    assert info("a00")["n"] == 1
    # Masked + no-paint must have advanced state: if they were skipped, a03 would be 2.
    assert info("a01")["n"] == 2 and info("a02")["n"] == 3
    assert info("a03")["n"] == 4
    # Prefix change a -> c resets.
    assert info("c00")["n"] == 1
    assert info("c01")["n"] == 2
    # Wall jump 10.20 -> 25.00 resets.
    assert info("c02")["n"] == 1
    # Prefix change c -> d resets.
    assert info("d00")["n"] == 1

    assert info("a00")["dt"] == ev.DEFAULT_DT_S and info("a00")["clip_reset"] is True
    close(info("a01")["dt"], 0.05)
    close(info("a02")["dt"], 0.05)
    close(info("a03")["dt"], 0.05)
    assert info("a01")["clip_reset"] is False and info("a03")["clip_reset"] is False
    assert info("c00")["clip_reset"] is True and info("c00")["dt"] == ev.DEFAULT_DT_S
    close(info("c01")["dt"], 0.20)
    assert info("c01")["clip_reset"] is False
    assert info("c02")["clip_reset"] is True and info("c02")["dt"] == ev.DEFAULT_DT_S
    assert info("d00")["clip_reset"] is True and info("d00")["dt"] == ev.DEFAULT_DT_S

    resets_before = []
    n_reset = 0
    for kind, name, _info in log:
        if kind == "reset":
            n_reset += 1
        elif kind == "learned":
            resets_before.append((name, n_reset))
    # reset() once before a00, c00, c02, d00 (not before in-clip frames).
    assert dict(resets_before) == {"a00": 1, "a01": 1, "a02": 1, "a03": 1, "c00": 2, "c01": 2, "c02": 3, "d00": 4}, resets_before

    assert ev.clip_prefix("a00") == "a" and ev.clip_prefix("c02") == "c"
    assert ev.clip_prefix("clip000_084.npz") == "clip000"
    assert ev.clip_prefix("s00.npz") == ev.clip_prefix("s99.npz") == "s"
    print("stateful stub: masked/no-paint advance state; prefix change and wall jump reset; dt from wall OK")



def check_reset_selector_state_and_cli_hook() -> None:
    """A dirty fake runtime is restored to cold start; the CLI hook does that work."""
    from types import SimpleNamespace

    from eval_lane_vs_hough import default_predictors
    from python.train.scene_lane_runtime import RESIDUAL_S

    fill = float(RESIDUAL_S) + 1.0

    def dirty():
        return SimpleNamespace(
            h=np.full((1, 1, 8), 7.0, dtype=np.float32),
            tokens=np.full((1, 4, 3), -2.0, dtype=np.float32),
            mask=np.zeros((1, 4), dtype=np.float32),
        )

    def assert_cold(rt, tag):
        assert np.array_equal(rt.h, np.zeros((1, 1, 8), dtype=np.float32)), (tag, rt.h)
        assert np.array_equal(rt.tokens, np.zeros((1, 4, 3), dtype=np.float32)), (tag, rt.tokens)
        assert np.array_equal(rt.mask, np.full((1, 4), fill, dtype=np.float32)), (tag, rt.mask, fill)
        assert rt.h.dtype == np.float32 and rt.h.shape == (1, 1, 8)

    rt = dirty()
    ev.reset_selector_state(SimpleNamespace(runtime=rt))
    assert_cold(rt, "helper")
    ev.reset_selector_state(SimpleNamespace(runtime=None))  # no-op, no throw

    preds, _model = default_predictors("")
    learned = preds["learned"]
    assert callable(getattr(learned, "reset", None)), "CLI learned predictor has no reset hook"
    selector = None
    for cell in learned.reset.__closure__ or ():
        val = cell.cell_contents
        if hasattr(val, "runtime"):
            selector = val
            break
    assert selector is not None, "CLI learned.reset does not close over the selector"

    rt = dirty()
    selector.runtime = rt
    learned.reset()
    assert_cold(rt, "cli-hook")

    # evaluate() must invoke that hook on a clip-prefix change, not only at the first frame.
    n = {"resets": 0}
    orig = learned.reset

    def counting():
        n["resets"] += 1
        if n["resets"] == 1:
            orig()
            rt.h[...] = 7.0
            rt.tokens[...] = -2.0
            rt.mask[...] = 0.0
        else:
            orig()

    learned.reset = counting
    selector.select = lambda *a, **k: SimpleNamespace(
        result=LaneResult(conf=0.9, lanes_bev=lines(straight(), 0.2), curvature=0.0),
        source="learned",
    )
    samples = [
        {"_name": "a00", "main": BRIGHT, "lane_gt": gt_vec(straight()), "has_paint": True, "_centers": straight(), "wall": 1.0},
        {"_name": "b00", "main": BRIGHT, "lane_gt": gt_vec(straight()), "has_paint": True, "_centers": straight(), "wall": 2.0},
    ]
    ev.evaluate(samples, {"learned": learned, "hough": stub_predictors()["hough"]})
    assert n["resets"] == 2, n  # first frame + prefix change a -> b
    assert_cold(rt, "clip-change")
    print("reset_selector_state: fake runtime returns to cold start; CLI hook runs on clip change OK")


def check_hit_boundary_is_strict_lt() -> None:
    """This module's hit is |err| < HIT_M, not <= (lane_head_eval uses <=)."""
    # 0.5 and 0.25 are dyadic and exactly representable; the midpoint stays exact.
    assert ev.HIT_M == 0.5
    assert ev.HIT_M == 0.25 + 0.25
    samples = [{
        "_name": "h00",
        "main": BRIGHT,
        "lane_gt": gt_vec(straight(0.0)),
        "has_paint": True,
        "_centers": straight(0.0),
    }]

    def learned(s):
        return LaneResult(conf=0.9, lanes_bev=lines(s["_centers"], ev.HIT_M), curvature=0.0)

    def hough(s):
        return LaneResult(conf=0.4, lanes_bev=lines(s["_centers"], 0.25), curvature=0.0)

    rep = ev.evaluate(samples, {"learned": learned, "hough": hough})
    L, H = rep["methods"]["learned"], rep["methods"]["hough"]
    close(L["at_8m"]["abs_err_median_m"], ev.HIT_M)
    close(L["at_8m"]["rms_m"], ev.HIT_M)
    close(L["at_8m"]["bias_m"], ev.HIT_M)
    assert L["at_8m"]["n_scored"] == 1
    # |err| == HIT_M is not a hit under the documented strict <.
    assert L["at_8m"]["hit_rate"] == 0.0, L["at_8m"]
    # conf 0.9 lands in bin 9; the |err| == HIT_M frame is a miss there too.
    assert L["calibration"]["n"] == 1 and L["calibration"]["bins"][9]["n"] == 1
    assert L["calibration"]["bins"][9]["hit_rate"] == 0.0, L["calibration"]
    close(H["at_8m"]["abs_err_median_m"], 0.25)
    assert H["at_8m"]["hit_rate"] == 1.0, H["at_8m"]
    assert "|err| <" in rep["definitions"]["hit"] and "|err| <=" not in rep["definitions"]["hit"]
    print("hit boundary: |err| == HIT_M (0.5, exact) is a miss under |err| < HIT_M OK")


def check_splits() -> None:
    rep = ev.evaluate(fixture(), stub_predictors())
    sp = rep["splits"]
    assert {k: v["n_frames"] for k, v in sp["curve"].items()} == {"curve": 2, "straight": 6, "unknown": 1}, sp["curve"]
    assert {k: v["n_frames"] for k, v in sp["tunnel"].items()} == {"open": 7, "tunnel": 2}, sp["tunnel"]
    assert {k: v["n_frames"] for k, v in sp["paint"].items()} == {"50_74": 1, "full": 8}, sp["paint"]
    assert rep["frames"]["tunnel_source"] == {"label": 1, "luma": 8}
    st = sp["curve"]["straight"]["methods"]["learned"]["at_8m"]
    assert (st["n_gt_valid"], st["n_miss"]) == (6, 2), st
    cv = sp["curve"]["curve"]["methods"]["hough"]["at_20m"]
    close(cv["rms_m"], 0.2)
    # kappa = 2c on exact quadratic data; threshold is |kappa| >= CURVE_KAPPA_1PM.
    g = ev._gt_arrays({"lane_gt": gt_vec(curved(0.003))})
    close(ev.gt_curvature(*g), 0.006, 1e-9)
    g = ev._gt_arrays({"lane_gt": gt_vec(curved(0.0019))})
    assert abs(ev.gt_curvature(*g)) < ev.CURVE_KAPPA_1PM
    assert ev.paint_bin(0.5) == "50_74" and ev.paint_bin(1.0) == "full" and ev.paint_bin(0.25) == "lt50"
    assert ev.tunnel_split({"main": DARK}) == ("tunnel", "luma")
    assert ev.tunnel_split({"main": DARK, "road_type": "city"}) == ("open", "label")
    assert ev.tunnel_split({}) == ("unknown", "none")
    print("splits: curve 2 / straight 6 / unknown 1, tunnel 2 (label 1, luma 1), paint 50_74 1 / full 8 OK")


def write_npz_fixture(d: Path) -> list[dict]:
    """Synthetic painted frames the real Hough path processes, GT straight at 0."""
    out = []
    shifts = (0.0, 0.05, -0.05, 0.1)
    for i, sh in enumerate(shifts):
        img = painted(240, 320, horizon=0.45, half_bottom=0.45, half_top=0.06, shift=sh, stripe_px=4, yellow_left=bool(i % 2))
        s = {"main": img, "lane_gt": gt_vec(straight()).astype(np.float32), "has_paint": np.array(True)}
        np.savez(d / f"s{i:02d}.npz", **s)
        out.append(s)
    np.savez(d / "s99.npz", main=DARK, lane_gt=gt_vec(straight()).astype(np.float32), has_paint=np.array(False))
    return out


def run_cli(npz: Path, prefix: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "eval_lane_vs_hough.py"), "--npz-dir", str(npz), "--out", str(prefix)],
        capture_output=True, text=True, env=env, timeout=240, cwd=str(ROOT),
    )


def check_cli_real_hough_deterministic() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        npz = td / "npz"
        npz.mkdir()
        samples = write_npz_fixture(npz)
        a = run_cli(npz, td / "a" / "rep")
        b = run_cli(npz, td / "b" / "rep")
        assert a.returncode == 0 and b.returncode == 0, (a.stdout, a.stderr, b.stderr)
        ja, jb = (td / "a" / "rep.json").read_bytes(), (td / "b" / "rep.json").read_bytes()
        ma, mb = (td / "a" / "rep.md").read_bytes(), (td / "b" / "rep.md").read_bytes()
        assert ja == jb, "json differs across runs"
        assert ma == mb, "md differs across runs"
        import json

        rep = json.loads(ja)
        assert rep["frames"]["n_scored_frames"] == 4 and rep["frames"]["counts"]["no_paint"] == 1
        # Hough was run on the pixels: recompute its 8 m centre independently.
        pred = []
        for s in samples:
            l, r = ev.boundaries_around(lanes_from_view(s["main"], None).lanes_bev, 8.0, 0.0)
            if l is not None and r is not None:
                pred.append(0.5 * (l + r))
        assert pred, "synthetic frames gave Hough no pair at 8 m"
        h8 = rep["methods"]["hough"]["at_8m"]
        assert h8["n_scored"] == len(pred), (h8, pred)
        close(h8["bias_m"], sum(pred) / len(pred))
        close(h8["rms_m"], math.sqrt(sum(p * p for p in pred) / len(pred)))
        # Default onnx path is missing here, so every learned frame is a miss, counted, not dropped.
        l8 = rep["methods"]["learned"]["at_8m"]
        assert l8["n_gt_valid"] == 4 and l8["n_scored"] == 0 and l8["miss_rate"] == 1.0, l8
        assert set(rep["methods"]) == {"learned", "hough", "hough_gated"}
        assert b"Learned lane head vs Hough" in ma and b"UNPROVEN" in ma
        for bad in (b"NaN", b"Infinity"):
            assert bad not in ja
        print(f"cli: real Hough on {len(samples)} synthetic frames, n={h8['n_scored']} bias={h8['bias_m']} "
              f"rms={h8['rms_m']}; json+md byte-identical across 2 runs OK")


# --- #339: overlong lane_gt / lane_gt_valid -------------------------------------
# Contract = truncate: read the first LANE_GT_DIM slots, the rule of the label
# schema reader lane_targets.lane_gt_from_record (e75a844 #94), which copies
# min(LANE_GT_DIM, size) slots and ignores any tail. Producers (pack_lane_gt,
# tech_from_painted) allocate exactly LANE_GT_DIM = 4 lookaheads x 3 + 2 = 14.
# On main 4661094 the Hough grader _gt_arrays raised ValueError (broadcast
# (14,) vs (15,)) when exactly one of the two was longer than 14.
# lane_head_eval.score on main does not read lane_gt_valid (that arrives with
# #327, which truncates an overlong mask too), so the head-grader checks only
# require no exception and the same boundary count as the 14-slot sample.
# Short masks (< 14) are #327's contract; pinned here only as "hough drops".


class _LenRes:
    lanes_bev: list = []


def _len_gt() -> np.ndarray:
    return np.full(LANE_GT_DIM, 0.5)


def _len_mask14() -> np.ndarray:
    # 10 m and 30 m triples masked off.
    m = np.ones(LANE_GT_DIM)
    m[3:6] = 0.0
    m[9:12] = 0.0
    return m


def _sample(gt, mask) -> dict:
    s = {"lane_gt": gt}
    if mask is not None:
        s["lane_gt_valid"] = mask
    return s


def _lh_n(sample: dict) -> int:
    return lh_score([sample], lambda s: _LenRes())["n_boundaries"]


def _hough(sample: dict):
    got = ev._gt_arrays(sample)
    assert got is not None, "hough grader dropped the sample"
    gt, valid = got
    return np.asarray(gt), np.asarray(valid)


def _tail(a: np.ndarray, tail) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float64), np.asarray(tail, dtype=np.float64)])


def check_mask_len_13() -> None:
    s = _sample(_len_gt(), _len_mask14()[:13])
    assert ev._gt_arrays(s) is None, "hough grader: short mask is dropped on main (unchanged)"
    _lh_n(s)  # no raise
    print("mask len 13: hough drops the sample (unchanged), lane_head_eval does not raise OK")


def check_mask_len_14() -> None:
    s = _sample(_len_gt(), _len_mask14())
    gt, valid = _hough(s)
    assert gt.shape == (LANE_GT_DIM,) and valid.tolist() == _len_mask14().tolist(), (gt.shape, valid)
    assert _lh_n(s) == 8, _lh_n(s)
    print("mask len 14: hough keeps the sample with the mask as given, lane_head_eval n_boundaries 8 OK")


def check_overlong_truncates_like_schema() -> None:
    base_gt, base_valid = _hough(_sample(_len_gt(), _len_mask14()))
    base_lh = _lh_n(_sample(_len_gt(), _len_mask14()))
    tails = ([1.0], [0.0], [1.0, 1.0], [np.nan], [7.0] * 6)
    combos = []
    for tail in tails:
        combos.append(("mask longer", _len_gt(), _tail(_len_mask14(), tail)))
        combos.append(("gt longer", _tail(_len_gt(), tail), _len_mask14()))
        combos.append(("both longer", _tail(_len_gt(), tail), _tail(_len_mask14(), [0.0])))
        combos.append(("no mask, gt longer", _tail(_len_gt(), tail), None))
    for tag, g, m in combos:
        s = _sample(g, m)
        gt, valid = _hough(s)
        assert gt.shape == (LANE_GT_DIM,), (tag, gt.shape)
        assert valid.shape == (LANE_GT_DIM,), (tag, valid.shape)
        if m is None:
            assert valid.tolist() == [1.0] * LANE_GT_DIM, (tag, valid)
        else:
            assert gt.tolist() == base_gt.tolist() and valid.tolist() == base_valid.tolist(), (tag, valid)
            # Same first-14 rule as the schema reader.
            sg, sv = lane_gt_from_record({"lane_gt": np.asarray(g).tolist(), "lane_gt_valid": np.asarray(m).tolist()})
            assert np.array_equal(sg, gt) and np.array_equal(sv, valid), (tag, sg, sv)
        assert _lh_n(s) == base_lh, (tag, _lh_n(s), base_lh)
    print(f"overlong (15..20) lane_gt / lane_gt_valid, {len(combos)} combos: both graders read the first 14, as lane_gt_from_record OK")


def check_nan_padded_len_gt() -> None:
    # The #325 NaN pad: slots past a short stored vector are NaN. Even under mask 1 a NaN
    # slot is not a boundary, in either grader, with a 14- or 15-long mask.
    g = _len_gt()
    g[3:LANE_GT_DIM - 1] = np.nan
    base_lh = None
    for m in (np.ones(LANE_GT_DIM), np.ones(LANE_GT_DIM + 1), _tail(np.ones(LANE_GT_DIM), [np.nan])):
        gt, valid = _hough(_sample(g, m))
        assert gt.shape == (LANE_GT_DIM,) and valid.shape == (LANE_GT_DIM,), (len(m), gt.shape, valid.shape)
        assert (valid[3:LANE_GT_DIM - 1] == 0.0).all() and (valid[:3] == 1.0).all(), (len(m), valid)
        assert ev.gt_center(gt, valid, 8.0) is None and ev.gt_center(gt, valid, 20.0) is None
        n = _lh_n(_sample(g, m))
        assert n == 2, (len(m), n)  # 5 m left/right only
        base_lh = n if base_lh is None else base_lh
    print("NaN-padded lane_gt, mask len 14/15: NaN slots are not boundaries in both graders OK")


def check_build_frames_overlong_no_raise() -> None:
    samples = [{"_name": f"a{n:02d}", "lane_gt": _len_gt(), "lane_gt_valid": np.ones(n)} for n in (14, 15, 16)]
    samples.append({"_name": "a17", "lane_gt": _tail(_len_gt(), [1.0]), "lane_gt_valid": np.ones(LANE_GT_DIM)})
    fr = ev.build_frames(samples)
    assert fr["counts"]["no_gt_array"] == 0 and len(fr["frames"]) == 4, fr["counts"]
    assert all(f["gt"] == fr["frames"][0]["gt"] for f in fr["frames"]), fr["frames"]
    print("build_frames: overlong mask / gt scored like the 14-slot sample OK")


def check_not_in_live_path() -> None:
    own = {"python/debug/lane_vs_hough_eval.py", "scripts/eval_lane_vs_hough.py", "scripts/test_lane_vs_hough_eval.py"}
    hits = []
    for base in ("python", "scripts", "tools"):
        for path in sorted((ROOT / base).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel in own:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "lane_vs_hough_eval" in text or "eval_lane_vs_hough" in text:
                hits.append(rel)
    assert not hits, f"eval imported outside its CLI/test: {hits}"
    src = (ROOT / "python/debug/lane_vs_hough_eval.py").read_text(encoding="utf-8")
    for live in ("run_vision", "supervisor", "actuate", "pipeline"):
        assert f"import {live}" not in src and f".{live} import" not in src, live
    code = ("import sys; sys.path.insert(0, %r); import python.run_vision; "
            "print('python.debug.lane_vs_hough_eval' in sys.modules)") % str(ROOT)
    got = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240, cwd=str(ROOT))
    assert got.returncode == 0 and got.stdout.strip().splitlines()[-1] == "False", (got.stdout, got.stderr[-2000:])
    print("live path: nothing imports the eval; run_vision import does not load it OK")


def main() -> None:
    check_constant_offset_analytic()
    check_calibration_analytic()
    check_identical_frames_and_mask()
    check_stateful_predictor_advances_on_masked_and_resets_on_clip()
    check_reset_selector_state_and_cli_hook()
    check_hit_boundary_is_strict_lt()
    check_splits()
    check_cli_real_hough_deterministic()
    check_mask_len_13()
    check_mask_len_14()
    check_overlong_truncates_like_schema()
    check_nan_padded_len_gt()
    check_build_frames_overlong_no_raise()
    check_not_in_live_path()
    print("test_lane_vs_hough_eval: OK")


if __name__ == "__main__":
    main()
