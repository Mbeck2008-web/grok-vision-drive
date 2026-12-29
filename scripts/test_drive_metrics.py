#!/usr/bin/env python3
"""Offline driving safety & comfort scorecard tests (synthetic, CI-safe).

Optional real-clip sanity: python scripts/test_drive_metrics.py --real-clip <clip_dir> [...]
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.eval import drive_metrics as dm  # noqa: E402


# ---------------------------------------------------------------- fixtures
def synth_rows(hz: float, dur: float = 12.0, phase: float = 0.0, nested: bool = True, traffic=None):
    """Smooth analytic trajectory: v = 12 + 3 sin(0.7 t), yaw_rate = 0.25 sin(0.5 t), steer = 0.2 sin(0.9 t)."""
    n = int(round(dur * hz)) + 1
    ts = phase + np.arange(n) / hz
    rows = []
    x = y = 0.0
    yaw = 0.3
    prev_t = None
    for k, t in enumerate(ts):
        v = 12.0 + 3.0 * math.sin(0.7 * t)
        yr = 0.25 * math.sin(0.5 * t)
        if prev_t is not None:
            tm = 0.5 * (t + prev_t)
            yaw += 0.25 * math.sin(0.5 * tm) * (t - prev_t)
            vm = 12.0 + 3.0 * math.sin(0.7 * tm)
            x += vm * math.cos(yaw) * (t - prev_t)
            y += vm * math.sin(yaw) * (t - prev_t)
        prev_t = t
        steer = 0.2 * math.sin(0.9 * t)
        if nested:
            row = {
                "i": k, "t": 1.7e9 + t, "segment": "m#0",
                "ego": {"sim_t": float(t), "speed_mps": v, "yaw_rate": yr,
                         "dir": [math.cos(yaw), math.sin(yaw), 0.0], "pos": [x, y, 0.0],
                         "vel": [v * math.cos(yaw), v * math.sin(yaw), 0.0], "damage": 0.0},
                "pedals": {"brake": 0.0, "throttle": 0.3},
                "wheel": {"steer": steer},
                "traffic": None,
            }
        else:
            row = {"frame": k, "sim_t": float(t), "speed": v, "yaw": yaw, "yaw_rate": yr, "steer": steer,
                   "brake": 0.0, "damage": 0.0, "pos": [x, y], "segment_id": 0}
        rows.append(row)
    return rows


def write_clip(d: Path, rows, gt=None) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "state.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if gt is not None:
        with open(d / "gt.jsonl", "w", encoding="utf-8") as f:
            for r in gt:
                f.write(json.dumps(r) + "\n")
    return d


def score(rows, gt=None, cfg=None):
    with tempfile.TemporaryDirectory() as td:
        p = write_clip(Path(td) / "clip", rows, gt)
        return dm.evaluate_clip(p, cfg)


def strict(obj) -> str:
    return json.dumps(obj, allow_nan=False, sort_keys=True)


def ego(row):
    return row["ego"]


# ---------------------------------------------------------------- tests
class ConfigTests(unittest.TestCase):
    def test_defaults_ok(self):
        c = dm.DriveMetricsConfig()
        self.assertEqual(c.max_gap_s, 0.5)
        self.assertEqual(c.hard_brake_decel_mps2, 4.5)

    def test_rejects_bad_values(self):
        bad = [
            {"max_gap_s": float("nan")}, {"max_gap_s": float("inf")}, {"max_gap_s": 0.0}, {"max_gap_s": -1.0},
            {"hard_brake_decel_mps2": -0.1}, {"hard_brake_decel_mps2": float("nan")},
            {"hard_brake_pedal_thresh": 1.5}, {"hard_brake_pedal_thresh": -0.1},
            {"spinout_yaw_rate_rps": 0.0}, {"yaw_spike_rps": float("inf")},
            {"severe_ttc_s": -1.0}, {"ttc_max_dist_m": 0.0}, {"ttc_lateral_corridor_m": float("nan")},
            {"off_road_lat_err_m": -2.0}, {"damage_eps": -1e-9}, {"regression_rel_tol": -0.1},
            {"regression_abs_tol": float("nan")}, {"max_gap_s": "abc"}, {"max_gap_s": True},
            {"regression_tol": {"no_such_metric": 1.0}}, {"regression_tol": {"a_lat_rms": -1.0}},
        ]
        for kw in bad:
            with self.subTest(kw=kw):
                with self.assertRaises(ValueError):
                    dm.DriveMetricsConfig(**kw)


class ComfortTests(unittest.TestCase):
    def test_multirate_invariance(self):
        ref = score(synth_rows(100.0))["comfort"]
        for hz in (10.0, 20.0, 60.0):
            c = score(synth_rows(hz))["comfort"]
            for key in ("a_lat", "a_lon", "j_lat", "j_lon", "steer_rate"):
                for stat in ("rms", "p95", "max"):
                    a, b = ref[key][stat], c[key][stat]
                    self.assertIsNotNone(a)
                    self.assertLessEqual(abs(a - b), 0.03 * abs(a) + 0.02, f"{hz}Hz {key}.{stat}: {a} vs {b}")

    def test_analytic_values(self):
        c = score(synth_rows(50.0))["comfort"]
        ts = np.arange(0, 12.0, 0.001)
        v = 12 + 3 * np.sin(0.7 * ts)
        yr = 0.25 * np.sin(0.5 * ts)
        a_lat = v * yr
        a_lon = 3 * 0.7 * np.cos(0.7 * ts)
        j_lat = np.gradient(a_lat, ts)
        j_lon = -3 * 0.49 * np.sin(0.7 * ts)
        sr = 0.2 * 0.9 * np.cos(0.9 * ts)
        for key, sig in (("a_lat", a_lat), ("a_lon", a_lon), ("j_lat", j_lat), ("j_lon", j_lon), ("steer_rate", sr)):
            s = np.abs(sig)
            self.assertAlmostEqual(c[key]["rms"], float(np.sqrt(np.mean(s ** 2))), delta=0.03 * float(np.sqrt(np.mean(s ** 2))) + 0.01, msg=key)
            self.assertAlmostEqual(c[key]["max"], float(s.max()), delta=0.03 * float(s.max()) + 0.02, msg=key)

    def test_flat_schema(self):
        a = score(synth_rows(20.0))["comfort"]
        b = score(synth_rows(20.0, nested=False))["comfort"]
        for key in ("a_lat", "a_lon", "steer_rate"):
            self.assertAlmostEqual(a[key]["rms"], b[key]["rms"], delta=0.05 * a[key]["rms"] + 0.01, msg=key)

    def test_yaw_rate_fallback_wrap(self):
        rows = synth_rows(20.0)
        ref = score(rows)["comfort"]["a_lat"]["rms"]
        for r in rows:
            ego(r)["yaw_rate"] = None
            # push heading across +pi so a naive dyaw would spike
        rows2 = synth_rows(20.0)
        for r in rows2:
            ego(r)["yaw_rate"] = float("nan")
        got = score(rows)["comfort"]["a_lat"]["rms"]
        got2 = score(rows2)["comfort"]["a_lat"]["rms"]
        self.assertAlmostEqual(got, ref, delta=0.05 * ref + 0.01)
        self.assertAlmostEqual(got2, ref, delta=0.05 * ref + 0.01)

    def test_wrap_pi_crossing(self):
        # constant turn rate 0.5 rad/s starting near +pi, crossing to -pi
        rows = []
        for k in range(101):
            t = k / 20.0
            yaw = dm.wrap_yaw(3.0 + 0.5 * t)
            rows.append({"sim_t": t, "speed": 10.0, "yaw": yaw, "steer": 0.0})
        sc = score(rows)
        self.assertAlmostEqual(sc["comfort"]["a_lat"]["max"], 5.0, delta=0.05)
        self.assertAlmostEqual(sc["safety"]["max_abs_yaw_rate_rps"], 0.5, delta=0.01)
        self.assertEqual(sc["safety"]["yaw_spike_event_count"], 0)

    def test_segment_and_gap_no_bleed(self):
        rows = synth_rows(20.0, dur=6.0)
        n = len(rows)
        # second segment: speed jumps by 30 m/s and time continues
        rows2 = synth_rows(20.0, dur=6.0)
        t_end = ego(rows[-1])["sim_t"]
        for r in rows2:
            r["segment"] = "m#1"
            ego(r)["sim_t"] += t_end + 0.05
            ego(r)["speed_mps"] += 30.0
        base = score(rows)["comfort"]["a_lon"]["max"]
        both = score(rows + rows2)["comfort"]["a_lon"]["max"]
        self.assertLess(both, base + 0.5)
        # gap of 2 s inside one segment with a speed jump
        rows3 = synth_rows(20.0, dur=6.0)
        for r in rows3:
            ego(r)["sim_t"] += t_end + 2.0
            ego(r)["speed_mps"] += 30.0
        g = score(rows + rows3)["comfort"]["a_lon"]["max"]
        self.assertLess(g, base + 0.5)
        # custom max_gap_s honoured: a 0.3 s gap is a break only if max_gap_s < 0.3
        rows4 = synth_rows(20.0, dur=6.0)
        for r in rows4:
            ego(r)["sim_t"] += t_end + 0.3
            ego(r)["speed_mps"] += 30.0
        loose = score(rows + rows4)["comfort"]["a_lon"]["max"]
        tight = score(rows + rows4, cfg=dm.DriveMetricsConfig(max_gap_s=0.2))["comfort"]["a_lon"]["max"]
        self.assertGreater(loose, 50.0)
        self.assertLess(tight, base + 0.5)

    def test_duplicate_and_backward_time(self):
        rows = synth_rows(20.0)
        base = score(rows)["comfort"]["a_lon"]["rms"]
        dup = json.loads(json.dumps(rows[10]))
        ego(dup)["speed_mps"] += 5.0
        rows2 = rows[:11] + [dup] + rows[11:]
        back = json.loads(json.dumps(rows[20]))
        ego(back)["sim_t"] -= 0.5
        ego(back)["speed_mps"] += 5.0
        rows3 = rows2[:22] + [back] + rows2[22:]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = score(rows3)["comfort"]["a_lon"]["rms"]
        self.assertLess(abs(got - base), 0.3)

    def test_nonfinite_inputs_no_warning(self):
        rows = synth_rows(20.0)
        ego(rows[5])["sim_t"] = float("nan")
        ego(rows[6])["sim_t"] = None
        rows[7]["t"] = float("inf")
        ego(rows[7])["sim_t"] = float("inf")
        ego(rows[30])["speed_mps"] = float("nan")
        ego(rows[31])["speed_mps"] = None
        ego(rows[40])["yaw_rate"] = float("inf")
        ego(rows[41])["dir"] = [float("nan"), 0.0, 0.0]
        rows[50]["wheel"]["steer"] = None
        rows[51]["wheel"]["steer"] = float("nan")
        ego(rows[60])["damage"] = float("nan")
        ego(rows[61])["pos"] = [None, 1.0, 0.0]
        rows[70]["traffic"] = [{"pos": [float("nan"), 0, 0], "vel": [0, 0, 0]}, {"pos": None}]
        rows[71]["traffic"] = "garbage"
        rows.insert(80, "not a row")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sc = score(rows)
        strict(sc)
        self.assertGreater(sc["comfort"]["a_lon"]["rms"], 0.0)

    def test_sim_t_preferred_over_wall_t(self):
        rows = synth_rows(20.0)
        for k, r in enumerate(rows):
            r["t"] = 1.7e9 + 3.0 * ego(r)["sim_t"]  # wall clock 3x slower
        a = score(rows)["comfort"]["a_lon"]["rms"]
        for r in rows:
            del ego(r)["sim_t"]
        b = score(rows)["comfort"]["a_lon"]["rms"]
        self.assertAlmostEqual(b, a / 3.0, delta=0.05 * a / 3.0 + 0.01)


def straight_rows(n=41, hz=10.0, v=10.0, actors=None):
    rows = []
    for k in range(n):
        t = k / hz
        rows.append({"i": k, "segment": "s", "ego": {"sim_t": t, "speed_mps": v, "yaw_rate": 0.0,
                     "dir": [1.0, 0.0, 0.0], "pos": [v * t, 0.0, 0.0], "vel": [v, 0.0, 0.0], "damage": 0.0},
                     "pedals": {"brake": 0.0}, "wheel": {"steer": 0.0},
                     "traffic": actors(t) if actors else None})
    return rows


class TTCTests(unittest.TestCase):
    def ttc(self, actors, cfg=None):
        return score(straight_rows(actors=actors), cfg=cfg)["safety"]

    def test_ahead_closing(self):
        # actor 30 m ahead at t=0 moving at 5 m/s, ego 10 m/s -> gap = 30 - 5t, closing 5 -> ttc = 6 - t
        s = self.ttc(lambda t: [{"pos": [30.0 + 5.0 * t, 0.0, 0.0], "vel": [5.0, 0.0, 0.0]}])
        self.assertAlmostEqual(s["min_ttc_s"], 6.0 - 4.0, delta=0.01)
        self.assertEqual(s["severe_ttc_count"], 0)

    def test_severe(self):
        s = self.ttc(lambda t: [{"pos": [10.0 * t + 4.0, 0.5, 0.0], "vel": [6.0, 0.0, 0.0]}])
        self.assertAlmostEqual(s["min_ttc_s"], 1.0, delta=0.01)
        self.assertEqual(s["severe_ttc_count"], 1)
        self.assertGreater(s["severe_ttc_duration_s"], 3.0)

    def test_receding_behind_lateral_far_nan(self):
        cases = {
            "receding": lambda t: [{"pos": [10 * t + 20.0, 0, 0], "vel": [15.0, 0, 0]}],
            "behind": lambda t: [{"pos": [10 * t - 10.0, 0, 0], "vel": [20.0, 0, 0]}],
            "lateral": lambda t: [{"pos": [10 * t + 20.0, 4.0, 0], "vel": [0.0, 0, 0]}],
            "far": lambda t: [{"pos": [10 * t + 120.0, 0, 0], "vel": [0.0, 0, 0]}],
            "same_speed": lambda t: [{"pos": [10 * t + 20.0, 0, 0], "vel": [10.0, 0, 0]}],
            "nan_actor": lambda t: [{"pos": [float("nan"), 0, 0], "vel": [0, 0, 0]}, {"pos": [10 * t + 20, 0, 0], "vel": [None, 0, 0]}],
            "none": lambda t: None,
        }
        for name, fn in cases.items():
            with self.subTest(name=name):
                s = self.ttc(fn)
                self.assertIsNone(s["min_ttc_s"], name)
                self.assertEqual(s["severe_ttc_count"], 0)

    def test_corridor_config(self):
        fn = lambda t: [{"pos": [10 * t + 20.0, 3.0, 0], "vel": [0.0, 0, 0]}]
        self.assertIsNone(self.ttc(fn)["min_ttc_s"])
        self.assertIsNotNone(self.ttc(fn, dm.DriveMetricsConfig(ttc_lateral_corridor_m=3.5))["min_ttc_s"])

    def test_rotated_ego_frame(self):
        # ego heading +90 deg (north), actor 20 m north, stopped
        rows = []
        for k in range(21):
            t = k / 10.0
            rows.append({"ego": {"sim_t": t, "speed_mps": 10.0, "dir": [0.0, 1.0, 0.0], "pos": [0.0, 10 * t, 0.0],
                                  "vel": [0.0, 10.0, 0.0]}, "traffic": [{"pos": [1.0, 30.0, 0.0], "vel": [0, 0, 0]}]})
        s = score(rows)["safety"]
        self.assertAlmostEqual(s["min_ttc_s"], 1.0, delta=0.01)


class EventTests(unittest.TestCase):
    def brake_rows(self, pattern, hz=10.0, segs=None, times=None):
        rows = []
        for k, b in enumerate(pattern):
            t = times[k] if times else k / hz
            rows.append({"segment": segs[k] if segs else "s", "ego": {"sim_t": t, "speed_mps": 10.0, "yaw_rate": 0.0,
                         "dir": [1, 0, 0], "damage": 0.0}, "pedals": {"brake": b}, "wheel": {"steer": 0.0}})
        return rows

    def test_episodes(self):
        p = [0] * 5 + [0.9] * 10 + [0] * 5 + [0.8] * 3 + [0] * 5 + [1.0] + [0] * 3
        s = score(self.brake_rows(p))["safety"]
        self.assertEqual(s["hard_brake_event_count"], 3)
        # durations = t_last - t_first per episode: 0.9 + 0.2 + 0.0
        self.assertAlmostEqual(s["hard_brake_duration_s"], 1.1, delta=1e-9)

    def test_rate_independent_duration(self):
        durs = []
        for hz in (10.0, 20.0, 50.0, 100.0):
            n = int(4 * hz) + 1
            p = [0.9 if 1.0 <= k / hz <= 2.5 else 0.0 for k in range(n)]
            durs.append(score(self.brake_rows(p, hz=hz))["safety"]["hard_brake_duration_s"])
        for d in durs:
            self.assertAlmostEqual(d, 1.5, delta=0.06, msg=str(durs))

    def test_gap_and_segment_split(self):
        p = [0.9] * 20
        times = [k / 10.0 if k < 10 else k / 10.0 + 2.0 for k in range(20)]
        s = score(self.brake_rows(p, times=times))["safety"]
        self.assertEqual(s["hard_brake_event_count"], 2)
        self.assertAlmostEqual(s["hard_brake_duration_s"], 1.8, delta=1e-9)
        segs = ["a"] * 10 + ["b"] * 10
        s2 = score(self.brake_rows(p, segs=segs))["safety"]
        self.assertEqual(s2["hard_brake_event_count"], 2)

    def test_decel_and_aeb(self):
        rows = []
        v = 20.0
        for k in range(60):
            t = k / 10.0
            a = -6.0 if 20 <= k < 30 else 0.0
            rows.append({"ego": {"sim_t": t, "speed_mps": v, "yaw_rate": 0.0, "dir": [1, 0, 0]},
                         "aeb_active": 35 <= k < 40})
            v += a * 0.1
        s = score(rows)["safety"]
        # AEB flag counts as a hard-brake episode too: decel episode + AEB episode
        self.assertEqual(s["hard_brake_event_count"], 2)
        self.assertAlmostEqual(s["hard_brake_duration_s"], 1.4, delta=1e-9)
        self.assertEqual(s["aeb_event_count"], 1)
        self.assertAlmostEqual(s["aeb_duration_s"], 0.4, delta=1e-9)

    def test_damage(self):
        rows = straight_rows(40)
        dmg = [0.0] * 40
        for k in range(10, 40):
            dmg[k] = 5.0
        for k in range(30, 40):
            dmg[k] = 8.0
        for k, r in enumerate(rows):
            ego(r)["damage"] = dmg[k]
        s = score(rows)["safety"]
        self.assertAlmostEqual(s["damage_delta"], 8.0)
        self.assertEqual(s["collision_event_count"], 2)
        # segment reset: damage drops to 0 and new segment starts at 100 -> no negative, no cross-segment jump
        rows2 = straight_rows(40)
        for k, r in enumerate(rows2):
            r["segment"] = "a" if k < 20 else "b"
            ego(r)["damage"] = 50.0 if k < 20 else (0.0 if k < 30 else 1.0)
        s2 = score(rows2)["safety"]
        self.assertAlmostEqual(s2["damage_delta"], 1.0)
        self.assertEqual(s2["collision_event_count"], 1)
        for r in rows2:
            ego(r)["damage"] = float("nan")
        s3 = score(rows2)["safety"]
        self.assertEqual(s3["damage_delta"], 0.0)

    def test_yaw_spikes_and_spinout(self):
        rows = straight_rows(60)
        for k, r in enumerate(rows):
            yr = 0.0
            if 10 <= k < 15 or 30 <= k < 33:
                yr = 0.9
            if 45 <= k < 50:
                yr = -1.5
            ego(r)["yaw_rate"] = yr
        s = score(rows)["safety"]
        self.assertAlmostEqual(s["max_abs_yaw_rate_rps"], 1.5)
        self.assertEqual(s["yaw_spike_event_count"], 3)
        self.assertEqual(s["spinout_event_count"], 1)
        self.assertAlmostEqual(s["spinout_duration_s"], 0.4, delta=1e-9)
        for r in rows:
            ego(r)["yaw_rate"] = None
        s2 = score(rows)["safety"]  # no yaw either -> fallback unavailable, no crash
        strict(s2)


def lane_gt_rows(n, errs, valid=None, off=None):
    out = []
    for k in range(n):
        e = errs[k]
        lg = [float("nan")] * 14
        lv = [0.0] * 14
        ok = valid[k] if valid is not None else (e is not None)
        if ok and e is not None:
            for j, y in enumerate((5.0, 10.0, 20.0, 30.0)):
                lg[3 * j] = -e
            lv = [1.0] * 14
        lg[13] = 1.0 if ok else 0.0
        out.append({"i": k, "t": 1.7e9 + k / 10.0, "tech": {"lane_gt": lg, "lane_gt_valid": lv,
                    "off_road": (off[k] if off is not None else False)}})
    return out


class LaneTests(unittest.TestCase):
    def test_absent(self):
        s = score(straight_rows(30))["lane"]
        self.assertFalse(s["has_gt"])
        self.assertIsNone(s["lane_center_rmse_m"])
        self.assertIsNone(s["off_road_event_count"])

    def test_vector_lane_gt(self):
        rows = straight_rows(30)
        errs = [0.5 * math.sin(k / 5.0) for k in range(30)]
        s = score(rows, lane_gt_rows(30, errs))["lane"]
        self.assertTrue(s["has_gt"])
        self.assertAlmostEqual(s["lane_center_rmse_m"], float(np.sqrt(np.mean(np.square(errs)))), delta=1e-6)
        self.assertAlmostEqual(s["lane_center_max_m"], max(abs(e) for e in errs), delta=1e-6)

    def test_heading_corrected_offset(self):
        # c(y) = -off + y sin(h): off = 0.4, h = 0.1 -> c5 = -0.4 + 5 sin .1, c10 = -0.4 + 10 sin .1
        rows = straight_rows(5)
        gt = []
        h = 0.1
        for k in range(5):
            lg = [0.0] * 14
            for j, y in enumerate((5.0, 10.0, 20.0, 30.0)):
                lg[3 * j] = -0.4 + y * math.sin(h)
            lg[12] = h
            gt.append({"i": k, "tech": {"lane_gt": lg, "lane_gt_valid": [1.0] * 14, "heading_err_rad": h}})
        s = score(rows, gt)["lane"]
        self.assertAlmostEqual(s["lane_center_max_m"], 0.4, delta=1e-6)

    def test_partial_valid_and_offroad(self):
        rows = straight_rows(40)
        errs = [0.2] * 40
        valid = [True] * 40
        for k in range(5):
            valid[k] = False
        off = [False] * 40
        for k in range(20, 25):
            off[k] = True
        errs[30] = 2.5
        gt = lane_gt_rows(40, errs, valid, off)
        gt[3]["tech"]["lane_gt_valid"] = None
        gt[4]["tech"]["lane_gt_valid"] = "junk"
        s = score(rows, gt)["lane"]
        self.assertEqual(s["lane_valid_samples"], 35)
        self.assertEqual(s["off_road_event_count"], 2)
        strict(s)

    def test_dict_lane_gt(self):
        rows = straight_rows(10)
        gt = [{"frame": k, "lane_gt": {"lateral_error_m": 0.3, "lane_valid": True, "off_road": False}} for k in range(10)]
        s = score(rows, gt)["lane"]
        self.assertAlmostEqual(s["lane_center_rmse_m"], 0.3, delta=1e-9)
        gt2 = [{"frame_idx": k, "lane_gt": {"center_x": -0.6, "lane_valid": None}} for k in range(10)]
        s2 = score(rows, gt2)["lane"]
        self.assertAlmostEqual(s2["lane_center_rmse_m"], 0.6, delta=1e-9)

    def test_gt_without_lane(self):
        rows = straight_rows(10)
        s = score(rows, [{"i": k, "t": k} for k in range(10)])["lane"]
        self.assertFalse(s["has_gt"])


class CompareTests(unittest.TestCase):
    def base(self):
        return score(synth_rows(20.0))

    def test_unchanged(self):
        b = self.base()
        c = dm.compare_scorecards(b, json.loads(json.dumps(b)))
        self.assertEqual(c["verdict"], "UNCHANGED")
        self.assertEqual(c["regressions"], [])
        strict(c)

    def test_regression_and_improvement(self):
        b = self.base()
        worse = json.loads(json.dumps(b))
        worse["comfort"]["a_lat"]["rms"] *= 2.0
        c = dm.compare_scorecards(b, worse)
        self.assertEqual(c["verdict"], "REGRESS")
        self.assertIn("comfort.a_lat.rms", [r["metric"] for r in c["regressions"]])
        better = json.loads(json.dumps(b))
        better["comfort"]["a_lat"]["rms"] *= 0.5
        c2 = dm.compare_scorecards(b, better)
        self.assertEqual(c2["verdict"], "PASS")
        self.assertIn("comfort.a_lat.rms", [r["metric"] for r in c2["improved"]])
        d = [m for m in c2["metrics"] if m["metric"] == "comfort.a_lat.rms"][0]
        self.assertAlmostEqual(d["pct_delta"], -50.0, delta=1e-6)

    def test_min_ttc_direction(self):
        b = self.base()
        b["safety"]["min_ttc_s"] = None
        c = json.loads(json.dumps(b))
        c["safety"]["min_ttc_s"] = 1.0
        self.assertEqual(dm.compare_scorecards(b, c)["verdict"], "REGRESS")
        self.assertEqual(dm.compare_scorecards(c, b)["verdict"], "PASS")
        c2 = json.loads(json.dumps(b))
        c2["safety"]["min_ttc_s"] = 3.0
        c3 = json.loads(json.dumps(b))
        c3["safety"]["min_ttc_s"] = 2.0
        self.assertEqual(dm.compare_scorecards(c2, c3)["verdict"], "REGRESS")
        self.assertEqual(dm.compare_scorecards(c3, c2)["verdict"], "PASS")

    def test_tolerance_and_determinism(self):
        b = self.base()
        c = json.loads(json.dumps(b))
        c["comfort"]["j_lat"]["rms"] *= 1.02
        self.assertEqual(dm.compare_scorecards(b, c)["verdict"], "UNCHANGED")
        cfg = dm.DriveMetricsConfig(regression_rel_tol=0.01)
        self.assertEqual(dm.compare_scorecards(b, c, cfg)["verdict"], "REGRESS")
        cfg2 = dm.DriveMetricsConfig(regression_tol={"comfort.j_lat.rms": 10.0})
        self.assertEqual(dm.compare_scorecards(b, c, cfg2)["verdict"], "UNCHANGED")
        w = json.loads(json.dumps(b))
        w["safety"]["damage_delta"] = 3.0
        w["comfort"]["a_lon"]["max"] *= 3
        r1 = strict(dm.compare_scorecards(b, w))
        r2 = strict(dm.compare_scorecards(b, w))
        self.assertEqual(r1, r2)
        names = [r["metric"] for r in dm.compare_scorecards(b, w)["regressions"]]
        self.assertEqual(names, sorted(names))

    def test_none_metrics_and_nan_inputs(self):
        b = self.base()
        c = json.loads(json.dumps(b))
        b["lane"]["lane_center_rmse_m"] = None
        c["lane"]["lane_center_rmse_m"] = 0.4
        c["comfort"]["a_lat"]["rms"] = float("nan")
        out = dm.compare_scorecards(b, c)
        strict(out)


class ExtraEdgeTests(unittest.TestCase):
    def test_nonmonotonic_dropped_counted(self):
        rows = synth_rows(20.0)
        dup = json.loads(json.dumps(rows[10]))
        sc = score(rows[:11] + [dup] + rows[11:])
        self.assertEqual(sc["clip"]["rows_nonmonotonic"], 1)

    def test_segment_revisit_not_dropped(self):
        a = synth_rows(20.0, dur=3.0)
        b = synth_rows(20.0, dur=3.0)
        for r in b:
            r["segment"] = "m#1"
        c = synth_rows(20.0, dur=3.0)
        for r in c:
            ego(r)["sim_t"] += 10.0
        sc = score(a + b + c)
        self.assertEqual(sc["clip"]["rows_nonmonotonic"], 0)

    def test_config_from_mapping(self):
        self.assertEqual(dm.DriveMetricsConfig.from_mapping({"max_gap_s": 0.2}).max_gap_s, 0.2)
        with self.assertRaises(ValueError):
            dm.DriveMetricsConfig.from_mapping({"bogus": 1})
        with self.assertRaises(ValueError):
            dm.DriveMetricsConfig(yaw_spike_rps=2.0)

    def test_atomic_write_and_strict(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "x.json"
            dm.atomic_write_json(p, {"a": float("nan"), "b": float("inf"), "c": np.float64(1.5)})
            self.assertEqual(json.loads(p.read_text()), {"a": None, "b": None, "c": 1.5})
            self.assertEqual([q.name for q in Path(td).iterdir()], ["x.json"])

    def test_regression_threshold_reported(self):
        b = score(synth_rows(20.0))
        c = json.loads(json.dumps(b))
        c["safety"]["damage_delta"] = 1.0
        out = dm.compare_scorecards(b, c, dm.DriveMetricsConfig(regression_tol={"safety.damage_delta": 0.5}))
        r = [x for x in out["regressions"] if x["metric"] == "safety.damage_delta"][0]
        self.assertEqual(r["threshold"], 0.5)
        self.assertAlmostEqual(r["delta"], 1.0)

    def test_time_fallback_row_sim_t(self):
        rows = synth_rows(20.0, nested=False)
        a = score(rows)["comfort"]["a_lon"]["rms"]
        for r in rows:
            r["t"] = r.pop("sim_t")
        b = score(rows)["comfort"]["a_lon"]["rms"]
        self.assertAlmostEqual(a, b, delta=1e-12)

    def test_empty_clip(self):
        sc = score([])
        strict(sc)
        self.assertIsNone(sc["comfort"]["a_lat"]["rms"])
        self.assertIsNone(sc["safety"]["min_ttc_s"])


class MutantKillers(unittest.TestCase):
    def test_gap_equal_max_gap_is_linked(self):
        rows = [{"sim_t": 0.0, "speed": 10.0}, {"sim_t": 0.5, "speed": 12.0}, {"sim_t": 1.0, "speed": 10.0}]
        c = score(rows)["comfort"]["a_lon"]
        self.assertEqual(c["n"], 2)
        self.assertAlmostEqual(c["max"], 4.0, delta=1e-9)

    def test_interval_means(self):
        # yaw_rate 0 -> 0.4, speed 10 -> 20 over 1 s: a_lat = 15 * 0.2 = 3.0 (endpoint forms give 0 or 4)
        rows = [{"sim_t": 0.0, "speed": 10.0, "yaw_rate": 0.0}, {"sim_t": 0.4, "speed": 20.0, "yaw_rate": 0.4}]
        self.assertAlmostEqual(score(rows)["comfort"]["a_lat"]["max"], 3.0, delta=1e-9)

    def test_jerk_not_across_gap_or_invalid(self):
        rows = []
        # accel 0 for 0..1 s, then gap, then accel 5 afterwards
        v = 0.0
        t = 0.0
        for k in range(11):
            rows.append({"sim_t": t, "speed": v})
            v += 0.0
            t += 0.1
        t += 2.0
        for k in range(11):
            rows.append({"sim_t": t, "speed": v})
            v += 0.5
            t += 0.1
        j = score(rows)["comfort"]["j_lon"]
        self.assertLess(j["max"], 1e-6)
        # invalid speed sample inside a segment breaks jerk across it
        rows2 = []
        v = 0.0
        for k in range(31):
            a = 0.0 if k < 15 else 3.0
            rows2.append({"sim_t": k / 10.0, "speed": v})
            v += a * 0.1
        base = score(rows2)["comfort"]["j_lon"]["max"]
        self.assertGreater(base, 20.0)
        rows2[15]["speed"] = None
        j2 = score(rows2)["comfort"]["j_lon"]["max"]
        self.assertLess(j2, 1e-6)

    def test_p95_value(self):
        rows = [{"sim_t": k / 10.0, "speed": float(k), "steer": 0.0} for k in range(21)]
        # steer rate: make steer ramp with varying slope
        for k, r in enumerate(rows):
            r["steer"] = 0.001 * k * k
        c = score(rows)["comfort"]["steer_rate"]
        vals = np.abs(np.diff([r["steer"] for r in rows]) / 0.1)
        self.assertAlmostEqual(c["p95"], float(np.percentile(vals, 95.0)), delta=1e-9)
        self.assertGreater(c["p95"], float(np.percentile(vals, 50.0)) * 1.2)

    def test_damage_edges(self):
        # across a segment boundary damage RISES 5 -> 9: must not count
        rows = straight_rows(20)
        for k, r in enumerate(rows):
            r["segment"] = "a" if k < 10 else "b"
            ego(r)["damage"] = 5.0 if k < 10 else 9.0
        s = score(rows)["safety"]
        self.assertEqual(s["damage_delta"], 0.0)
        self.assertEqual(s["collision_event_count"], 0)
        # across a gap inside one segment
        rows = straight_rows(20)
        for k, r in enumerate(rows):
            ego(r)["sim_t"] = k / 10.0 + (2.0 if k >= 10 else 0.0)
            ego(r)["damage"] = 1.0 if k < 10 else 4.0
        self.assertEqual(score(rows)["safety"]["damage_delta"], 0.0)
        # decrease within a segment is ignored, multi-step rise is one event
        rows = straight_rows(20)
        seq = [0, 1, 2, 3, 3, 1, 1, 2.5] + [2.5] * 12
        for k, r in enumerate(rows):
            ego(r)["damage"] = float(seq[k])
        s = score(rows)["safety"]
        self.assertAlmostEqual(s["damage_delta"], 4.5)
        self.assertEqual(s["collision_event_count"], 2)
        # NaN damage in the middle does not break the rise into two events
        rows = straight_rows(20)
        seq = [0, 1, None, 2, 3] + [3] * 15
        for k, r in enumerate(rows):
            ego(r)["damage"] = seq[k]
        s = score(rows)["safety"]
        self.assertAlmostEqual(s["damage_delta"], 3.0)
        self.assertEqual(s["collision_event_count"], 1)

    def test_lane_valid_mask_with_finite_values(self):
        rows = straight_rows(10)
        gt = []
        for k in range(10):
            lg = [-0.3, -2.0, 1.5] * 4 + [0.0, 1.0]
            lv = [1.0] * 14
            if k < 4:
                lv[0] = 0.0  # finite values but masked invalid
            gt.append({"i": k, "tech": {"lane_gt": lg, "lane_gt_valid": lv, "off_road": False}})
        s = score(rows, gt)["lane"]
        self.assertEqual(s["lane_valid_samples"], 6)
        gt2 = [{"i": k, "tech": {"lane_gt": [-0.3] * 14, "lane_gt_valid": [1.0, 1.0, 1.0, 0.0] + [1.0] * 10}} for k in range(10)]
        self.assertFalse(score(rows, gt2)["lane"]["has_gt"])

    def test_off_road_duration_and_fraction(self):
        rows = straight_rows(40)
        off = [False] * 40
        for k in range(10, 20):
            off[k] = True
        gt = lane_gt_rows(40, [0.1] * 40, None, off)
        s = score(rows, gt)["lane"]
        self.assertEqual(s["off_road_event_count"], 1)
        self.assertAlmostEqual(s["off_road_duration_s"], 0.9, delta=1e-9)
        self.assertAlmostEqual(s["off_road_fraction"], 0.25, delta=1e-9)


class R2ReviewTests(unittest.TestCase):
    """Skeptic 2 R1 fix list (PR #401)."""

    @staticmethod
    def state(n=10):
        return [{"i": i, "t": float(i) * 0.1, "ego": {"sim_t": float(i) * 0.1}} for i in range(n)]

    # item 1
    def test_off_road_fraction_bounded_mixed(self):
        gt = []
        for i in range(10):
            if i < 2:
                gt.append({"i": i, "tech": {"lane_gt": [0.0, -1.8, 1.8, 0.0], "lane_gt_valid": [1, 1, 1, 1], "off_road": False}})
            else:
                gt.append({"i": i, "tech": {"lane_gt": [float("nan")] * 4, "lane_gt_valid": [0, 0, 0, 0], "off_road": True}})
        ln = dm.evaluate_rows(self.state(), gt)["lane"]
        self.assertAlmostEqual(ln["off_road_fraction"], 0.8, delta=1e-12)
        self.assertEqual(ln["off_road_event_count"], 1)

    def test_off_road_fraction_flag_only(self):
        gt = [{"i": i, "tech": {"off_road": i >= 5}} for i in range(10)]
        ln = dm.evaluate_rows(self.state(), gt)["lane"]
        self.assertTrue(ln["has_gt"])
        self.assertAlmostEqual(ln["off_road_fraction"], 0.5, delta=1e-12)
        self.assertIsNone(ln["lane_center_rmse_m"])

    def test_off_road_fraction_err_only_and_bounds(self):
        rows = straight_rows(40)
        off = [False] * 40
        for k in range(10, 20):
            off[k] = True
        ln = score(rows, lane_gt_rows(40, [0.1] * 40, None, off))["lane"]
        self.assertAlmostEqual(ln["off_road_fraction"], 0.25, delta=1e-12)
        gt = lane_gt_rows(40, [0.1] * 40)
        for g in gt:
            g["tech"]["off_road"] = None
        ln2 = score(rows, gt)["lane"]
        self.assertEqual(ln2["off_road_fraction"], 0.0)

    # item 2
    def test_lane_gt_valid_bool_mask(self):
        state = [{"i": 0, "t": 0.0}, {"i": 1, "t": 0.1}]
        gt = [{"i": k, "tech": {"lane_gt": [0.5, -1.5, 2.5, 0.5], "lane_gt_valid": [True, True, True, True]}} for k in range(2)]
        ln = dm.evaluate_rows(state, gt)["lane"]
        self.assertTrue(ln["has_gt"])
        self.assertEqual(ln["lane_valid_samples"], 2)
        self.assertAlmostEqual(ln["lane_center_rmse_m"], 0.5, delta=1e-12)
        gt2 = [{"i": k, "tech": {"lane_gt": [0.5, -1.5, 2.5, 0.5], "lane_gt_valid": [False, True, True, True]}} for k in range(2)]
        self.assertFalse(dm.evaluate_rows(state, gt2)["lane"]["has_gt"])

    # item 3
    def test_unhashable_frame_keys(self):
        for bad in ([1, 2], {"a": 1}, True):
            with self.subTest(bad=bad):
                st = [{"i": bad, "t": k * 0.1} for k in range(3)]
                gt = [{"i": k, "tech": {"lane_gt": {"lateral_error_m": 0.1}}} for k in range(3)]
                ln = dm.evaluate_rows(st, gt)["lane"]  # falls back to index matching
                self.assertAlmostEqual(ln["lane_center_rmse_m"], 0.1, delta=1e-12)
                st2 = [{"i": k, "t": k * 0.1} for k in range(3)]
                gt2 = [{"i": bad, "tech": {"lane_gt": {"lateral_error_m": 0.2}}} for _ in range(3)]
                strict(dm.evaluate_rows(st2, gt2))

    # item 4
    def test_config_non_mapping(self):
        for m in (123, [["max_gap_s", 1.0]], ["max_gap_s"], "x"):
            with self.subTest(m=m):
                with self.assertRaises(ValueError):
                    dm.DriveMetricsConfig.from_mapping(m)
        with tempfile.TemporaryDirectory() as td:
            clip = write_clip(Path(td) / "clip", synth_rows(10.0, dur=1.0))
            for payload in ("123", '[["max_gap_s", 1.0]]', '["max_gap_s"]'):
                cfgp = Path(td) / "c.json"
                cfgp.write_text(payload)
                p = subprocess.run([sys.executable, "-m", "python.eval.drive_metrics", str(clip), "--config", str(cfgp)],
                                   cwd=str(ROOT), capture_output=True, timeout=60)
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertNotIn(b"Traceback", p.stderr)

    # item 5
    def test_rows_total_accounting(self):
        c = dm.evaluate_rows([{"t": 0.0}, "bad", 123])["clip"]
        self.assertEqual(c["rows_total"], 3)
        self.assertEqual(c["rows_used"] + c["rows_dropped"], c["rows_total"])
        with tempfile.TemporaryDirectory() as td:
            pth = Path(td) / "c"
            pth.mkdir()
            (pth / "state.jsonl").write_text('{"ego": {"sim_t": 0}}\nnot json\n[1,2]\n{"ego": {"sim_t": 0.1}}\n')
            c2 = dm.evaluate_clip(pth)["clip"]
            self.assertEqual(c2["rows_total"], 4)
            self.assertEqual(c2["rows_used"] + c2["rows_dropped"], 4)

    # item 6
    def test_overflow_safe_rms_and_hypot(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            r = dm.evaluate_rows([{"i": 0, "t": 0.0, "speed": 0.0}, {"i": 1, "t": 0.1, "speed": 1e200}],
                                 [{"i": 0, "tech": {"lane_gt": {"lateral_error_m": 1e200}}}])
            st = dm._stats([1e200, -1e200, 1e200])
        a = r["comfort"]["a_lon"]
        self.assertIsNotNone(a["rms"])
        self.assertAlmostEqual(a["rms"] / 1e201, 1.0, delta=1e-9)  # (1e200 - 0) / 0.1 s
        self.assertIsNotNone(r["lane"]["lane_center_rmse_m"])
        self.assertAlmostEqual(r["lane"]["lane_center_rmse_m"] / 1e200, 1.0, delta=1e-9)
        self.assertAlmostEqual(st["rms"] / 1e200, 1.0, delta=1e-9)
        strict(r)
        smp = dm._parse_state_row({"t": 0.0, "ego": {"sim_t": 0.0, "dir": [1.5e308, 1.5e308], "vel": [1.5e308, 1.5e308]}}, 0)
        # |vel| = 2.12e308 exceeds float max: must be treated as missing, never inf
        self.assertTrue(smp.speed is None or math.isfinite(smp.speed))
        smp2 = dm._parse_state_row({"t": 0.0, "ego": {"sim_t": 0.0, "vel": [1e308, 1e307]}}, 0)
        self.assertIsNotNone(smp2.speed)
        self.assertAlmostEqual(smp2.speed / 1e308, math.sqrt(1.01), delta=1e-9)
        self.assertAlmostEqual(smp.heading[0], math.sqrt(0.5), delta=1e-12)
        self.assertAlmostEqual(smp.heading[1], math.sqrt(0.5), delta=1e-12)

    def test_ttc_nonfinite_geometry_skipped(self):
        st = [
            {"t": 0.0, "ego": {"sim_t": 0.0, "pos": [-1e308, 1e308], "dir": [1.0, 1.0], "speed_mps": 10.0},
             "traffic": [{"pos": [1e308, -1e308], "vel": [0.0, 0.0]}]},
            {"t": 0.1, "ego": {"sim_t": 0.1, "pos": [0.0, 0.0], "dir": [0.0, 1.0], "speed_mps": 10.0},
             "traffic": [{"pos": [0.0, 10.0], "vel": [0.0, 0.0]}]},
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sf = dm.evaluate_rows(st)["safety"]
        self.assertAlmostEqual(sf["min_ttc_s"], 1.0, delta=1e-12)

    # items 7-15
    def test_wrap_yaw_minus_pi(self):
        self.assertEqual(dm.wrap_yaw(-math.pi), math.pi)
        self.assertEqual(dm.wrap_yaw(math.pi), math.pi)

    def test_num_rejects_bool(self):
        self.assertIsNone(dm._num(True))
        self.assertIsNone(dm._num(False))
        smp = dm._parse_state_row({"t": 0.0, "speed": True, "brake": True}, 0)
        self.assertIsNone(smp.speed)
        self.assertIsNone(smp.brake)
        sf = dm.evaluate_rows([{"t": k * 0.1, "brake": True} for k in range(5)])["safety"]
        self.assertEqual(sf["hard_brake_event_count"], 0)

    def test_flag_threshold(self):
        self.assertIs(dm._flag(0.2), False)
        self.assertIs(dm._flag(0.8), True)
        self.assertIs(dm._flag(0.5), False)

    def test_stats_magnitudes_all_negative(self):
        st = dm._stats([-5.0, -3.0, -5.0])
        self.assertEqual(st["max"], 5.0)
        self.assertEqual(st["p95"], 5.0)
        rows = [{"sim_t": k * 0.1, "speed": 20.0 - 0.2 * k} for k in range(20)]  # pure braking, a_lon = -2
        c = score(rows)["comfort"]
        for key in ("a_lon", "j_lon"):
            for s_ in ("rms", "p95", "max"):
                if c[key][s_] is not None:
                    self.assertGreaterEqual(c[key][s_], 0.0, f"{key}.{s_}")
        self.assertAlmostEqual(c["a_lon"]["max"], 2.0, delta=1e-9)
        self.assertAlmostEqual(c["a_lon"]["p95"], 2.0, delta=1e-9)

    def test_behind_slower_actor_ignored(self):
        rows = straight_rows(10, actors=lambda t: [{"pos": [10 * t - 10.0, 0.0, 0.0], "vel": [2.0, 0.0, 0.0]}])
        sf = score(rows)["safety"]
        self.assertIsNone(sf["min_ttc_s"])
        self.assertEqual(sf["severe_ttc_count"], 0)
        smp = dm._Sample(0, 0.0, None, 10.0, 0.0, 0.0, 0.0, 0.0, False, 0.0, (0.0, 0.0), (10.0, 0.0), (1.0, 0.0),
                         [{"pos": [-10.0, 0.0], "vel": [2.0, 0.0]}], 0, 0.0)
        self.assertIsNone(dm._ttc_frame(smp, dm.DriveMetricsConfig()))

    def test_two_actors_pick_min_ttc(self):
        rows = straight_rows(10, actors=lambda t: [{"pos": [10 * t + 50.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0]},
                                                  {"pos": [10 * t + 20.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0]}])
        self.assertAlmostEqual(score(rows)["safety"]["min_ttc_s"], 2.0, delta=1e-9)
        rows2 = straight_rows(10, actors=lambda t: [{"pos": [10 * t + 20.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0]},
                                                   {"pos": [10 * t + 50.0, 0.0, 0.0], "vel": [0.0, 0.0, 0.0]}])
        self.assertAlmostEqual(score(rows2)["safety"]["min_ttc_s"], 2.0, delta=1e-9)

    def test_exact_boundaries(self):
        cfg = dm.DriveMetricsConfig()
        sf = dm.evaluate_rows([{"t": 0.0, "brake": cfg.hard_brake_pedal_thresh}, {"t": 0.1, "brake": 0.0}])["safety"]
        self.assertEqual(sf["hard_brake_event_count"], 1)
        sf = dm.evaluate_rows([{"t": 0.0, "brake": cfg.hard_brake_pedal_thresh - 1e-6}, {"t": 0.1, "brake": 0.0}])["safety"]
        self.assertEqual(sf["hard_brake_event_count"], 0)
        # dv/dt = -1.125 / 0.25 = -4.5 exactly (all binary-exact values)
        self.assertEqual((8.875 - 10.0) / 0.25, -cfg.hard_brake_decel_mps2)
        sf = dm.evaluate_rows([{"t": 0.0, "speed": 10.0}, {"t": 0.25, "speed": 8.875}])["safety"]
        self.assertEqual(sf["hard_brake_event_count"], 1)
        sf = dm.evaluate_rows([{"t": 0.0, "ego": {"sim_t": 0.0, "pos": [0, 0], "dir": [1, 0], "speed_mps": 10.0},
                                "traffic": [{"pos": [15.0, 0.0], "vel": [0.0, 0.0]}]}])["safety"]
        self.assertEqual(sf["min_ttc_s"], 1.5)
        self.assertEqual(sf["severe_ttc_count"], 0)

    # item 16
    def test_utf8_bom(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "state.jsonl").write_bytes(b'\xef\xbb\xbf{"t": 0.0, "speed": 10.0}\n{"t": 0.1, "speed": 10.0}\n')
            c = dm.evaluate_clip(td)["clip"]
            self.assertEqual(c["rows_used"], 2)
            self.assertEqual(c["rows_dropped"], 0)


class R3ReviewTests(unittest.TestCase):
    """Skeptic 2 R2 fix list (PR #401)."""

    @staticmethod
    def ttc_rows(d, yaw=1.0):
        hx, hy = math.cos(1.0), math.sin(1.0)
        rows = []
        for k in range(3):
            ego = {"sim_t": k * 0.1, "pos": [hx * 10 * k * 0.1, hy * 10 * k * 0.1], "vel": [hx * 10, hy * 10]}
            if d is not None:
                ego["dir"] = d
            if yaw is not None:
                ego["yaw"] = yaw
            rows.append({"t": k * 0.1, "ego": ego, "traffic": [{"pos": [hx * 30, hy * 30], "vel": [0.0, 0.0]}]})
        return rows

    # minor 1 + minor 4
    def test_degenerate_dir_falls_back_to_yaw_ttc(self):
        for d in ([0.0, 0.0], [1e-12, 0.0], [1e-320, 1e-320], [-0.0, 0.0]):
            with self.subTest(d=d):
                smp = dm._parse_state_row(self.ttc_rows(d)[0], 0)
                self.assertAlmostEqual(smp.yaw, 1.0, delta=1e-12)
                self.assertIsNotNone(smp.heading)
                self.assertAlmostEqual(smp.heading[0], math.cos(1.0), delta=1e-12)
                self.assertAlmostEqual(smp.heading[1], math.sin(1.0), delta=1e-12)
                sf = dm.evaluate_rows(self.ttc_rows(d))["safety"]
                self.assertIsNotNone(sf["min_ttc_s"])
                self.assertAlmostEqual(sf["min_ttc_s"], 2.8, delta=1e-3)
                # same as having no dir at all
                self.assertEqual(sf["min_ttc_s"], dm.evaluate_rows(self.ttc_rows(None))["safety"]["min_ttc_s"])

    def test_degenerate_dir_heading_rad_fallback(self):
        rows = self.ttc_rows([0.0, 0.0], yaw=None)
        for r in rows:
            r["ego"]["heading_rad"] = 1.0
        smp = dm._parse_state_row(rows[0], 0)
        self.assertAlmostEqual(smp.yaw, 1.0, delta=1e-12)
        self.assertAlmostEqual(dm.evaluate_rows(rows)["safety"]["min_ttc_s"], 2.8, delta=1e-3)

    def test_degenerate_dir_yaw_rate_fallback_spinout(self):
        for d in ([0.0, 0.0], [1e-320, 1e-320]):
            with self.subTest(d=d):
                rows = [{"t": k * 0.1, "speed": 10.0, "dir": d, "yaw": 0.1 * k * 1.5} for k in range(5)]
                sc = dm.evaluate_rows(rows)
                self.assertAlmostEqual(sc["safety"]["max_abs_yaw_rate_rps"], 1.5, delta=1e-9)
                self.assertEqual(sc["safety"]["spinout_event_count"], 1)
                self.assertAlmostEqual(sc["comfort"]["a_lat"]["rms"], 15.0, delta=1e-9)

    def test_degenerate_dir_without_yaw_no_crash(self):
        for d in ([0.0, 0.0], [1e-320, 0.0], [0.0, -1e-320]):
            with self.subTest(d=d):
                rows = self.ttc_rows(d, yaw=None)
                smp = dm._parse_state_row(rows[0], 0)
                self.assertIsNone(smp.yaw)
                self.assertIsNone(smp.heading)
                sf = dm.evaluate_rows(rows)["safety"]
                self.assertIsNone(sf["min_ttc_s"])
                strict(dm.evaluate_rows(rows))

    def test_valid_dir_still_wins_over_yaw(self):
        rows = self.ttc_rows([3.0, 4.0], yaw=1.0)
        smp = dm._parse_state_row(rows[0], 0)
        self.assertAlmostEqual(smp.heading[0], 0.6, delta=1e-12)
        self.assertAlmostEqual(smp.heading[1], 0.8, delta=1e-12)

    # minor 2
    def test_bool_frame_keys_rejected(self):
        self.assertIsNone(dm._frame_key(True))
        self.assertIsNone(dm._frame_key(False))
        # no time fields in gt -> matching is by frame key, else by index when the state key is unusable.
        # state i=True/False must NOT match gt i=1/0 by key; index fallback picks gt[0].
        for b, other in ((True, 1), (False, 0)):
            with self.subTest(b=b):
                state = [{"i": b, "t": 0.0}]
                gt = [{"i": 5, "lane_gt": {"lateral_error_m": 0.2}}, {"i": other, "lane_gt": {"lateral_error_m": 0.9}}]
                ln = dm.evaluate_rows(state, gt)["lane"]
                self.assertEqual(ln["lane_valid_samples"], 1)
                self.assertAlmostEqual(ln["lane_center_rmse_m"], 0.2, delta=1e-12)
        # gt row keyed True must not be stored as key 1: state i=1 -> index fallback gt[0]
        state = [{"i": 1, "t": 0.0}]
        gt = [{"i": 5, "lane_gt": {"lateral_error_m": 0.2}}, {"i": True, "lane_gt": {"lateral_error_m": 0.9}}]
        ln = dm.evaluate_rows(state, gt)["lane"]
        self.assertIsNone(ln["lane_center_rmse_m"])  # mutant keying True as 1 would give 0.9
        # gt row keyed False must not be stored as key 0
        state = [{"i": 0, "t": 0.0}]
        gt = [{"i": 5, "lane_gt": {"lateral_error_m": 0.2}}, {"i": False, "lane_gt": {"lateral_error_m": 0.9}}]
        self.assertIsNone(dm.evaluate_rows(state, gt)["lane"]["lane_center_rmse_m"])

    # minor 3
    def test_nonintegral_float_frame_keys_rejected(self):
        self.assertIsNone(dm._frame_key(1.5))
        self.assertIsNone(dm._frame_key(-0.25))
        self.assertEqual(dm._frame_key(1.0), 1)
        # state i=1.5 must not match gt i=1.5 by key; index fallback -> gt[0]
        state = [{"i": 1.5, "t": 0.0}]
        gt = [{"i": 9, "lane_gt": {"lateral_error_m": 0.2}}, {"i": 1.5, "lane_gt": {"lateral_error_m": 0.7}}]
        ln = dm.evaluate_rows(state, gt)["lane"]
        self.assertEqual(ln["lane_valid_samples"], 1)
        self.assertAlmostEqual(ln["lane_center_rmse_m"], 0.2, delta=1e-12)
        # integral float 2.0 still matches int key 2
        state = [{"i": 2.0, "t": 0.0}]
        gt = [{"i": 9, "lane_gt": {"lateral_error_m": 0.2}}, {"i": 2, "lane_gt": {"lateral_error_m": 0.7}}]
        self.assertAlmostEqual(dm.evaluate_rows(state, gt)["lane"]["lane_center_rmse_m"], 0.7, delta=1e-12)


class IoCliTests(unittest.TestCase):
    def run_cli(self, args, enc=None):
        env = dict(os.environ, PYTHONNOUSERSITE="1")
        if enc:
            env["PYTHONIOENCODING"] = enc
        return subprocess.run([sys.executable, "-m", "python.eval.drive_metrics", *args], cwd=str(ROOT),
                              capture_output=True, env=env, timeout=120)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            a = write_clip(Path(td) / "a", synth_rows(20.0))
            rows = synth_rows(20.0)
            for r in rows:
                ego(r)["yaw_rate"] *= 3.0
            b = write_clip(Path(td) / "b", rows)
            out = Path(td) / "o.json"
            for enc in (None, "cp1252"):
                p = self.run_cli([str(a), "--json-out", str(out)], enc)
                self.assertEqual(p.returncode, 0, p.stderr)
                p.stdout.decode("ascii")
                json.loads(out.read_text(), parse_constant=lambda s: (_ for _ in ()).throw(ValueError(s)))
                p = self.run_cli(["--compare", str(a), str(b)], enc)
                self.assertEqual(p.returncode, 0, p.stderr)
                p.stdout.decode("ascii")
                self.assertIn(b"REGRESS", p.stdout)
            p = self.run_cli([str(Path(td) / "missing")])
            self.assertNotEqual(p.returncode, 0)

    def test_loader_bad_lines(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "c"
            p.mkdir()
            (p / "state.jsonl").write_text('{"ego": {"sim_t": 0}}\nnot json\n\n[1,2]\n{"ego": {"sim_t": 0.1}}\n')
            sc = dm.evaluate_clip(p)
            self.assertEqual(sc["clip"]["rows_used"], 2)
            self.assertEqual(sc["clip"]["rows_dropped"], 2)
            strict(sc)

    def test_determinism(self):
        rows = synth_rows(20.0)
        a, b = score(rows), score(rows)
        a["clip"]["path"] = b["clip"]["path"] = None
        self.assertEqual(strict(a), strict(b))

    def test_no_heavy_imports(self):
        code = ("import sys; import python.eval.drive_metrics; "
                "bad=[m for m in sys.modules if m.split('.')[0] in ('torch','beamngpy') or 'safety' in m or 'actuate' in m]; "
                "print(bad); sys.exit(1 if bad else 0)")
        p = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), capture_output=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)


def real_clip_main(paths):
    for p in paths:
        sc = dm.evaluate_clip(p)
        again = dm.evaluate_clip(p)
        print(p, "deterministic=", strict(sc) == strict(again))
        print(dm.format_summary(sc))
    return 0


if __name__ == "__main__":
    if "--real-clip" in sys.argv:
        idx = sys.argv.index("--real-clip")
        sys.exit(real_clip_main(sys.argv[idx + 1:]))
    unittest.main(verbosity=2)
