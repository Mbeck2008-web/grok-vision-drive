#!/usr/bin/env python3
"""End-to-end tests of scripts/rv_diffuse_temporal_eval.py on a tiny synthetic fixture (rv-diff-temporal, Tracer). Offline, numpy + OpenCV only.

The fixture is a synthetic clip (state.jsonl, cameras.json, collect.json, sem_classes.json), GT depth PNGs and pair NPZs rendered from an analytic textured
ground plane seen by a camera that moves forward 0.4 m per row. The runner is started as a subprocess, exactly as a user would.
R1 warp AC passes and the smoother equals raw: exit 0, judged, verdict PASS.
R2 warp AC fails (the frames move backwards while the recorded poses move forwards): exit nonzero, and no field named verdict anywhere in summary.json carries PASS.
R3 a non-prereg --max-gap-s / --block-s / --bootstrap-b / --bootstrap-seed is refused (exit 2); with --exploratory it runs but every verdict is NOT_JUDGED.
R4 raw mean flicker below 0.5 level: low_signal, verdict NOT_JUDGED.
R5 the exploratory trusted-subset block carries no verdict of any kind.
R6 warp AC n/a (the frames move, the recorded poses do not: unwarped residual 0, no ratio) is not usable either: exit nonzero, no PASS in any verdict field.
R7 the informational hole region is gated too: its verdict fields are NOT_JUDGED when the run is not judged.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "rv_diffuse_temporal_eval.py"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

S = 128  # pair side; 16384 px, well above the 1024 px minimum
N = 9
FX, PITCH = 100.0, math.radians(10.0)
STEP_M, DT_S = 0.4, 0.3


def _texture(X, Y):
    return 128.0 + 50.0 * np.sin(2 * np.pi * X / 12.0) + 40.0 * np.sin(2 * np.pi * Y / 12.0 + 1.0)


def _render(c2w):
    """ground plane Z=0 from the camera pose c2w (OpenCV axes: x right, y down, z forward): (RGB float, planar depth m, 0 = no hit)."""
    ys, xs = np.mgrid[0:S, 0:S]
    d_cam = np.stack([(xs + 0.5 - S / 2) / FX, (ys + 0.5 - S / 2) / FX, np.ones_like(xs, np.float64)], -1)
    d_w = d_cam @ c2w[:3, :3].T
    c = c2w[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -c[2] / d_w[..., 2]
    z = np.where(np.isfinite(s) & (s > 0), s, 0.0)
    z[z > 40.0] = 0.0
    P = c[None, None, :] + s[..., None] * d_w
    g = np.where(z > 0, _texture(P[..., 0], P[..., 1]), 0.0)
    return np.repeat(g[..., None], 3, -1).astype(np.float32), z.astype(np.float32)


def build_fixture(root: Path, frames_move: bool = True, flicker: float = 0.0, smooth_gain: float = 1.0, frames_back: bool = False, frozen_pose: bool = False,
                  hole_rows=None) -> dict:
    """writes clip/, gtd/, pairs/, method dirs. frames_move False: the poses move but every frame is the first one (the warp must then be wrong)."""
    clip, gtd, pairs = root / "clip", root / "gtd", root / "pairs"
    for p in (clip, gtd / "main_depth" / "000", pairs):
        p.mkdir(parents=True, exist_ok=True)
    cam = {"id": "main", "pos_m": [0.0, 0.0, 1.5], "direction": [0.0, math.cos(PITCH), -math.sin(PITCH)], "up": [0.0, math.sin(PITCH), math.cos(PITCH)],
           "intrinsics": {"fx": FX, "fy": FX, "cx": S / 2, "cy": S / 2}, "far_m": 100.0, "resolution": [S, S]}
    (clip / "cameras.json").write_text(json.dumps({"cameras": [cam]}))
    (clip / "collect.json").write_text(json.dumps({"ego": {"model": "sbr"}}))
    (clip / "sem_classes.json").write_text(json.dumps({"classes": {"5": "CAR", "21": "SKY"}}))
    rows = [{"i": i, "t": 100.0 + DT_S * i, "ego": {"pos": [0.0, 0.0 if frozen_pose else STEP_M * i, 0.0], "dir": [0.0, 1.0, 0.0], "up": [0.0, 0.0, 1.0]}, "cams": {"main": {"file": "x"}}, "traffic": []}
            for i in range(N)]
    (clip / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    import rv_far_preview as P  # noqa: E402  (only for the origin-frame reference point the runner's pose uses)
    from gvd.rv_diffuse import temporal as T  # noqa: E402
    import rv_diffuse_temporal_eval as E  # noqa: E402
    g = E.ClipGeo(clip, gtd)
    rng = np.random.default_rng(11)
    methods = {"same": root / "m_same", "noisy": root / "m_noisy"}
    for d in methods.values():
        d.mkdir(exist_ok=True)
    for i in range(N):
        j = i if frames_move else 0
        if frames_back:
            j = N - 1 - i  # the frames move backwards while the recorded poses move forwards: the warp is wrong and the frames differ, so the ratio exists
        img, depth = _render(g.c2w("main", j))  # the runner's own camera pose for row j (origin-frame reference point included)
        tgt = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        rv = tgt.copy()
        if flicker:
            rv = np.clip(rv.astype(np.int16) + np.where(rng.random((S, S, 1)) < 0.5, flicker, -flicker), 0, 255).astype(np.uint8)
        dcm = np.where(depth > 0, np.rint(depth * 100.0), 10000).astype(np.uint16)  # sentinel 10000 = far_m * 100
        cv2.imwrite(str(gtd / "main_depth" / "000" / f"{i:06d}.png"), dcm)
        meta = {"clip": "fx", "t": rows[i]["t"], "cam": "main", "row": i, "size": S, "crop": [0, 0, S, S]}
        name = f"fx__main__r{i:05d}.npz"
        valid = np.ones((S, S), np.uint8)
        if hole_rows is not None:
            valid[:, hole_rows[0]:hole_rows[1]] = 0  # a vertical band of holes: invalid in both frames
        np.savez_compressed(pairs / name, meta=np.array(json.dumps(meta)), rv=rv, valid=valid, target=tgt)
        np.savez_compressed(methods["same"] / name, meta=np.array(json.dumps(meta)), rv=rv, valid=valid, target=tgt, out=rv.copy())
        noisy = np.clip(rv.astype(np.int16) + rng.integers(-int(12 * smooth_gain) - 1, int(12 * smooth_gain) + 2, rv.shape), 0, 255).astype(np.uint8)
        np.savez_compressed(methods["noisy"] / name, meta=np.array(json.dumps(meta)), rv=rv, valid=valid, target=tgt, out=noisy)
    return {"clip": clip, "gtd": gtd, "pairs": pairs, **methods}


def run(fx: dict, out: Path, *extra) -> tuple:
    cmd = [sys.executable, str(RUNNER), "--pairs-dir", str(fx["pairs"]), "--clip", f"fx={fx['clip']}", "--gt-depth", f"fx={fx['gtd']}",
           "--method", f"same={fx['same']}", "--method", f"noisy={fx['noisy']}", "--out-dir", str(out), *extra]
    import os
    p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else None
    return p.returncode, summary, p.stdout + p.stderr


def verdict_strings(obj, path=""):
    """every (path, value) whose key contains 'verdict'."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if "verdict" in k.lower() and not isinstance(v, (dict, list)):
                found.append((path + "/" + k, v))
            found += verdict_strings(v, path + "/" + k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += verdict_strings(v, path + f"[{i}]")
    return found


def test_r1_warp_ok_and_same_output_passes() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_move=True, flicker=6.0)
        rc, s, log = run(fx, Path(td) / "out")
        assert rc == 0, (rc, log[-800:])
        assert s["warp_validation"]["verdict"] == "PASS", s["warp_validation"]
        assert s["judgement"]["judged"] is True and s["low_signal"] is False, s["judgement"]
        assert s["methods"]["same"]["valid_static"]["verdict"] == "PASS", s["methods"]["same"]["valid_static"]


def test_r2_failed_warp_ac_never_reads_as_pass() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_back=True, flicker=6.0)
        rc, s, log = run(fx, Path(td) / "out")
        assert s is not None, log[-800:]
        assert s["warp_validation"]["verdict"] == "FAIL", s["warp_validation"]
        assert rc == 3, f"warp AC failed: expected exit 3, got {rc}"
        bad = [(p, v) for p, v in verdict_strings(s) if isinstance(v, str) and "PASS" in v and p != "/warp_validation/verdict"]
        assert not bad, f"PASS survives a failed warp AC: {bad}"
        assert s["methods"]["same"]["valid_static"]["verdict"] == "NOT_JUDGED"


def test_r3_non_prereg_params_refused_or_not_judged() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_move=True, flicker=6.0)
        for flag in (["--max-gap-s", "1.3"], ["--block-s", "1.0"], ["--bootstrap-b", "200"], ["--bootstrap-seed", "7"]):
            rc, s, log = run(fx, Path(td) / ("o_" + flag[0][2:]), *flag)
            assert rc == 2 and s is None, (flag, rc, log[-400:])
        rc, s, log = run(fx, Path(td) / "o_expl", "--max-gap-s", "1.3", "--exploratory")
        assert rc == 3 and s is not None, (rc, log[-600:])  # exploratory is NOT_JUDGED, so exit 3
        assert s["judgement"]["judged"] is False
        bad = [(p, v) for p, v in verdict_strings(s) if isinstance(v, str) and v in ("PASS", "FAIL", "INDETERMINATE") and p != "/warp_validation/verdict"]
        assert not bad, f"exploratory run carries a verdict: {bad}"
        rc, s, log = run(fx, Path(td) / "o_prereg_expl", "--exploratory")  # exploratory flag alone: warp OK, not low-signal, prereg parameters, still not judged
        assert s is not None, log[-600:]
        assert s["judgement"]["judged"] is False
        assert s["judgement"]["reasons"] == ["exploratory (non-prereg parameters)"], s["judgement"]  # the ONLY reason is --exploratory
        assert s["low_signal"] is False and s["warp_validation"]["verdict"] == "within_limit", s["warp_validation"]
        assert rc == 3, f"--exploratory alone is NOT_JUDGED: expected exit 3, got {rc}"


def test_r4_low_signal_is_not_judged() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_move=True, flicker=0.0)  # rv == the noiseless render: raw flicker ~ interpolation error only
        rc, s, log = run(fx, Path(td) / "out")
        assert s is not None, log[-800:]
        assert s["warp_validation"]["verdict"] in ("PASS", "within_limit"), s["warp_validation"]  # warp AC met; a not-judged run spells it within_limit (r8 checks the no-PASS rule)
        assert s["raw"]["valid_static"]["mean"] < 0.5, s["raw"]["valid_static"]["mean"]
        assert s["low_signal"] is True
        assert rc == 3, f"low_signal is NOT_JUDGED: expected exit 3, got {rc}"
        assert s["methods"]["same"]["valid_static"]["verdict"] == "NOT_JUDGED", s["methods"]["same"]["valid_static"]["verdict"]
        bad = [(p, v) for p, v in verdict_strings(s) if isinstance(v, str) and "PASS" in v and p != "/warp_validation/verdict"]
        assert not bad, bad


def test_r5_exploratory_subset_has_no_verdict() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_move=True, flicker=6.0)
        rc, s, log = run(fx, Path(td) / "out")
        assert s is not None, log[-800:]
        assert s["trusted_pairs"]["n"] > 0, "fixture has no warp-trusted pair: the exploratory block is not exercised"
        for n, m in s["methods"].items():
            assert "exploratory_ratio" in m, f"{n}: no exploratory_ratio although trusted pairs exist"
            assert "trusted_subset_exploratory" not in m
            if "exploratory_ratio" in m:
                assert not verdict_strings(m["exploratory_ratio"]), verdict_strings(m["exploratory_ratio"])
                assert "PASS" not in json.dumps(m["exploratory_ratio"]) and "FAIL" not in json.dumps(m["exploratory_ratio"])


def test_r6_warp_ac_na_is_not_usable() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_move=True, flicker=6.0, frozen_pose=True)
        rc, s, log = run(fx, Path(td) / "out")
        assert s is not None, log[-800:]
        assert s["warp_validation"]["verdict"] == "n/a", s["warp_validation"]
        assert rc == 3, f"warp AC n/a: expected exit 3, got {rc}"
        bad = [(p, v) for p, v in verdict_strings(s) if isinstance(v, str) and "PASS" in v]
        assert not bad, bad


def test_r7_hole_region_is_gated() -> None:
    with tempfile.TemporaryDirectory() as td:
        fx = build_fixture(Path(td) / "f", frames_back=True, flicker=6.0, hole_rows=(40, 88))
        rc, s, log = run(fx, Path(td) / "out")
        assert s is not None, log[-800:]
        assert s["warp_validation"]["verdict"] == "FAIL"
        h = s["methods"]["same"]["hole_informational"]
        assert h["n_pairs_both_ok"] > 0, "the fixture must have hole pixels that are compared"
        assert h["mean"]["verdict"] == "NOT_JUDGED" and h["p95"]["verdict"] == "NOT_JUDGED", h


def _pass_hits(text: str) -> list:
    low = text.lower()
    return [low[max(0, i - 40):i + 44] for i in range(len(low)) if low.startswith("pass", i)]


def json_strings(obj, path=""):
    """every (path, string) in a JSON tree: dict KEYS and all string values, recursively."""
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            found.append((path + "/<key>", str(k)))
            found += json_strings(v, path + "/" + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += json_strings(v, path + f"[{i}]")
    elif isinstance(obj, str):
        found.append((path, obj))
    return found


def test_r8_not_judged_runs_contain_no_pass_string() -> None:
    """Skeptic rule: when the run is not judged (warp AC fail or n/a, low_signal, exploratory), no case-insensitive 'pass' anywhere in stdout + stderr + JSON."""
    cases = {
        "warp_fail": (dict(frames_back=True, flicker=6.0), ()),
        "warp_na": (dict(frames_move=True, flicker=6.0, frozen_pose=True), ()),
        "low_signal": (dict(frames_move=True, flicker=0.0), ()),
        "exploratory": (dict(frames_move=True, flicker=6.0), ("--exploratory",)),
        "exploratory_gap": (dict(frames_move=True, flicker=6.0), ("--max-gap-s", "1.3", "--exploratory")),
        "empty_pairs": (dict(frames_move=True, flicker=6.0), ()),
    }
    with tempfile.TemporaryDirectory() as td:
        for name, (kw, extra) in cases.items():
            fx = build_fixture(Path(td) / name, **kw)
            if name == "empty_pairs":
                for p in fx["pairs"].glob("*.npz"):
                    p.unlink()
                for d in (fx["same"], fx["noisy"]):
                    for p in d.glob("*.npz"):
                        p.unlink()
            out = Path(td) / ("out_" + name)
            rc, s, log = run(fx, out, *extra)
            assert s is not None, (name, log[-600:])
            assert rc == 3, (name, f"not-judged run: expected exit 3, got {rc}")  # empty pair set: warp AC n/a, so 3 (observed behaviour of the runner)
            assert s["judgement"]["judged"] is False, (name, s["judgement"])
            blob = log + (out / "summary.json").read_text() + (out / "pairs.jsonl").read_text()
            hits = _pass_hits(blob)
            assert not hits, (name, hits[:3])
            deep = [(p, v) for p, v in json_strings(s) if "pass" in v.lower()]  # every key and every string value, recursively
            assert not deep, (name, deep[:3])
            stray = [p for p, v in verdict_strings(s) if v != "NOT_JUDGED" and p != "/warp_validation/verdict"]
            assert not stray, (name, "verdict-named fields outside the warp check must be NOT_JUDGED:", stray)
            if (out / "trace_warp.json").exists():
                assert not [1 for p, v in json_strings(json.loads((out / "trace_warp.json").read_text())) if "pass" in v.lower()]
        # the refused-parameter message (exit 2, nothing judged) must not contain it either
        fx = build_fixture(Path(td) / "ref", frames_move=True, flicker=6.0)
        rc, s, log = run(fx, Path(td) / "out_ref", "--block-s", "1.0")
        assert rc == 2 and not _pass_hits(log), _pass_hits(log)


def main() -> None:
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("test_rv_diff_temporal_runner: all passed")


if __name__ == "__main__":
    main()
