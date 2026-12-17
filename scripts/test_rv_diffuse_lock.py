#!/usr/bin/env python3
"""Offline CPU checks for the valid-pixel lock (zero-shot runner call site; bars pre-registered in docs/rv_diffuse_lock_prereg.md).

Bug (GVD, #362 @ aaa1a13): sdxs zero-shot outputs repaint ~90 % of each frame although pair valid = 0.99. The runner built the tri-state from the
pair's layer codes (observed -> VALID only 6-9 % of px), so the smoother's low-band guard held only those and the rest of the DRAWN mask was free.
L1 REAL saved outputs of the unfixed run (3 GVD frames, tests/fixtures/rv_diffuse/zeroshot_old_*.npz) violate V1 -> counterexample on record
L2 the same frames replayed through run_zeroshot (current code path, no model needed) must meet V1/V2/V4/V5   <- FAILS on aaa1a13
L3 synthetic valid = 1.0 everywhere through the real RVSmoother (random-weight TinyBackbone): out ~ rv (V3)
L4 helper unit checks (gvd.rv_diffuse.lock): hard = exact on lock, off = untouched, bad shapes refused
L5 metric sanity: identical -> mad 0 / ssim 1 / ratio 1; a mush frame fails the same bars (the metrics can fail)
L6 REAL saved model output through apply_lock: hard meets V1/V2/V4/V5
(lock mode "low" was measured, failed the prereg bars, and was removed: notes/rv-diff-weights/lock_low_mode_measured.log)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

from gvd.rv_diffuse import lockmetrics as LM  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
FIX = ROOT / "tests" / "fixtures" / "rv_diffuse"
TAGS = ("r00076", "r00092", "r00168")
RES: list[bool] = []
# hand-built report.json fixtures follow the runner schema: status recorded for every model call, none fell back (Skeptic e01d919 finding 4)
OK_STATUS = {"fallback_calls": 0, "fallback_frames": 0, "fallback_by_reason": {}, "status_unavailable_calls": 0, "timeout_s": "none"}


def check(name: str, cond: bool, info: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    RES.append(bool(cond))


def fmt(r: dict) -> str:
    return " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())


def load(tag):
    z = np.load(FIX / f"zeroshot_old_{tag}.npz", allow_pickle=False)
    return {k: z[k] for k in ("rv", "valid", "layer", "out_old")}


class Replay:
    """Stands in for the real SDXS: returns the saved real model output for the matching rv (keyed by rv hash)."""

    def __init__(self, table):
        self.table, self.calls = table, 0
        self.backbone = None

    def smooth(self, rv, tri, steps=1, **kw):
        self.calls += 1
        return self.table[hashlib.sha1(np.ascontiguousarray(rv).tobytes()).hexdigest()].copy()


def l1_counterexample():
    for tag in TAGS:
        d = load(tag)
        L = d["valid"] == 1
        rep = LM.report(d["out_old"], d["rv"], L)
        check(f"L1 {tag}: saved UNFIXED output violates the low-band bar on valid px (counterexample)", not LM.meets_v1(rep) and rep["lowpass_mad"] > 5.0, fmt(rep))
        check(f"L1 {tag}: pair valid >= 0.9 of px, layer-VALID < 0.2 (the mask mismatch)", L.mean() >= 0.9 and (d["layer"] == 1).mean() < 0.2,
              f"valid {L.mean():.3f} layer1 {(d['layer'] == 1).mean():.3f}")


def l2_runner_path():
    if not HAVE_TORCH:
        skip_check("L2 runner path", "torch not installed (run_zeroshot imports the model stack)")
        return
    import rv_diffuse_zeroshot as ZS
    from gvd.rv_diffuse.data import iter_split  # noqa: F401

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd = td / "pairs"
        pd.mkdir()
        table, frames = {}, {}
        for k, tag in enumerate(TAGS):
            d = load(tag)
            meta = {"clip": "v1", "t": float(k), "cam": "pillarL", "row": k, "size": 256}
            np.savez_compressed(pd / f"v1__pillarL__r{k:05d}.npz", rv=d["rv"], valid=d["valid"], target=255 - d["rv"], meta=np.array(json.dumps(meta)), layer=d["layer"])
            table[hashlib.sha1(np.ascontiguousarray(d["rv"]).tobytes()).hexdigest()] = d["out_old"]
            frames[f"v1__pillarL__r{k:05d}"] = (tag, d)
        man = td / "split.json"
        man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
        msha = hashlib.sha256(man.read_bytes()).hexdigest()
        # shipped default config (crop on): V5 is judged here, not on a switched-off config (GVD ruling 11:28 AM CT, docs/rv_diffuse_crop_prereg.md
        # amendment). These 3 real frames have no layer 0/2 px, so the model is not called (prereg item 7): they are COUNTED AND NAMED in report.json
        # (frames_no_hole), never silently skipped, and V5 is computed over the remaining frames (none here; V5 on frames with holes: test_rv_diffuse_crop_r4.py).
        rp = Replay(table)
        out = td / "out"
        rep_c = ZS.run_zeroshot(pd, out, 256, rp, man, msha, backend="replay", threads=2, warmup=0)
        same = all(np.array_equal(np.load(out / f"{n}.npz")["out"], d["rv"]) for n, (_t, d) in frames.items())
        check("L2 default (crop on): these frames have no layer 0/2 px -> model never called, out == rv (shadow not repainted; prereg item 7)",
              rp.calls == 0 and same and rep_c["crop_modes"] == {"skip": 3})
        nh = rep_c.get("frames_no_hole") or {}
        check("L2 frames without {0,2} px are counted and named in report.json (not silently skipped); V5 frames = the rest",
              nh.get("count") == 3 and sorted(nh.get("names", [])) == sorted(frames) and nh.get("v5_frames") == 0, str(nh))
        if nh.get("v5_frames") == 0:  # Skeptic 1f5fea0 nit 3: say it out loud instead of silently checking nothing
            check("L2 V5 over 0 frames: every L2 frame has no {0,2} px, so V5 is not computed here (V5 on the default config: test_rv_diffuse_crop_r4.py R5)", True,
                  f"v5_frames 0, no-hole frames named: {sorted(nh.get('names', []))}")
        for name, (tag, d) in frames.items():
            z = np.load(out / f"{name}.npz", allow_pickle=False)
            L = d["valid"] == 1
            rep = LM.report(z["out"], d["rv"], L)
            check(f"L2 {tag}: V1 low-pass MAD <= {LM.BAR_MAD} and max <= {LM.BAR_MAX} on valid px", LM.meets_v1(rep), fmt(rep))
            check(f"L2 {tag}: V2 ssim >= {LM.BAR_SSIM}, grad ratio in {LM.BAR_GRAD}", LM.meets_v2(rep), fmt(rep))
            check(f"L2 {tag}: V4 valid px bit-exact", rep["exact"])
            if name not in nh.get("names", []):  # V5 only over frames that have {0,2} hole px
                check(f"L2 {tag}: V5 model not disabled (>= {LM.BAR_HOLE:.0%} of hole px differ from rv)", rep["hole_changed"] >= LM.BAR_HOLE, f"{rep['hole_changed']:.3f}")


def _synth(size=128, hole_frac=0.0, seed=3):
    from gvd.rv_diffuse.data import synth_scene

    rng = np.random.default_rng(seed)
    rv = synth_scene(rng, size, size)
    valid = np.ones((size, size), np.uint8)
    if hole_frac:
        valid[rng.random((size // 8, size // 8)).repeat(8, 0).repeat(8, 1) < hole_frac] = 0
    return rv, valid


def _run_pair(ZS, sm, rv, valid, mode):
    return _run_pair_crop(ZS, sm, rv, valid, rv.shape[0], mode)


def _run_pair_crop(ZS, sm, rv, valid, crop, mode="hard"):
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        pd = td / "pairs"
        pd.mkdir()
        np.savez_compressed(pd / "v1__pillarL__r00000.npz", rv=rv, valid=valid, target=255 - rv, meta=np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "pillarL", "row": 0})))
        man = td / "split.json"
        man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
        ZS.run_zeroshot(pd, td / "o", crop, sm, man, hashlib.sha256(man.read_bytes()).hexdigest(), backend="tiny", threads=2, warmup=0, lock=mode)
        rep_json = json.loads((td / "o" / "report.json").read_text())
        if rep_json.get("lock") != mode:
            print("  report.json lock", rep_json.get("lock"), "!=", mode)
            RES.append(False)
        return np.load(td / "o" / "v1__pillarL__r00000.npz")["out"]


def l3_synthetic():
    if not HAVE_TORCH:
        skip_check("L3 synthetic through the real RVSmoother", "torch not installed")
        return
    import rv_diffuse_zeroshot as ZS
    from gvd.rv_diffuse.data import tri_from_pair
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone

    sm = RVSmoother(TinyBackbone(), strength=1.0)  # random weights: worst case, the output is not close to rv by itself
    rv, valid = _synth(128, 0.0)
    tri = tri_from_pair({"rv": rv, "valid": valid})
    legacy = sm.smooth(rv, tri, steps=1, strict=False)  # the pre-7cac405 default: only the VALID low band is held
    d_raw = int(np.abs(legacy.astype(int) - rv).max())
    check(f"L3 valid=1.0: the LEGACY (strict=False) model output is far from rv (counterexample, max abs {d_raw})", d_raw > 8)
    strict = sm.smooth(rv, tri, steps=1)
    check("L3 valid=1.0: #361 strict default (7cac405) already restores every non-hole px by itself", int(np.abs(strict.astype(int) - rv).max()) == 0)
    off = _run_pair(ZS, sm, rv, valid, "off")
    check("L3 valid=1.0 lock=off: output equals the strict-default model output (lock adds nothing here)", np.array_equal(off, strict))
    hard = _run_pair(ZS, sm, rv, valid, "hard")
    check(f"L3 valid=1.0 lock=hard: V3 max abs(out - rv) <= {LM.BAR_SYN_MAXABS}", int(np.abs(hard.astype(int) - rv).max()) <= LM.BAR_SYN_MAXABS)
    rv, valid = _synth(128, 0.25)
    L = valid == 1
    for mode in ("hard",):
        out = _run_pair(ZS, sm, rv, valid, mode)
        rep = LM.report(out, rv, L)
        check(f"L3 holes lock={mode}: V1 on the drawn px, V5 holes still filled by the model", LM.meets_v1(rep) and rep["hole_changed"] >= LM.BAR_HOLE, fmt(rep))
        if mode == "hard":
            check("L3 holes lock=hard: V4 drawn px bit-exact", rep["exact"])


def l3c_resize():
    if not HAVE_TORCH:
        skip_check("L3c crop != pair size", "torch not installed")
        return
    import rv_diffuse_zeroshot as ZS
    from gvd.rv_diffuse.model import RVSmoother, TinyBackbone

    sm = RVSmoother(TinyBackbone(), strength=1.0)
    rv, valid = _synth(96, 0.25)
    out = _run_pair_crop(ZS, sm, rv, valid, 192)
    q = ZS.resize_pair({"rv": rv, "valid": valid, "target": 255 - rv, "meta": {}}, 192)
    rep = LM.report(out, q["rv"], q["valid"] == 1)
    check("L3c crop 192 from a 96 pair: the mask is resized with the frame, drawn px bit-exact vs the resized rv, holes filled", rep["exact"] and rep["hole_changed"] >= LM.BAR_HOLE and (q["valid"] == 0).any(), fmt(rep))


def l7_cli_defaults():
    import rv_diffuse_zeroshot as ZS

    a = ZS.build_parser().parse_args(["--out", "x"])
    check("L7 CLI --lock defaults to hard; off is selectable, 'low' is refused", a.lock == "hard" and ZS.build_parser().parse_args(["--out", "x", "--lock", "off"]).lock == "off")
    try:
        import contextlib
        import io

        with contextlib.redirect_stderr(io.StringIO()):
            ZS.build_parser().parse_args(["--out", "x", "--lock", "low"])
        ok = False
    except SystemExit:
        ok = True
    check("L7 --lock low refused", ok)
    import inspect

    check("L7 run_zeroshot(lock=) defaults to hard", inspect.signature(ZS.run_zeroshot).parameters["lock"].default == "hard")


def _raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def l4_helper():
    from gvd.rv_diffuse import lock as LK

    rng = np.random.default_rng(5)
    rv = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    lock = np.zeros((64, 64), bool)
    lock[8:56, 8:56] = True
    h = LK.apply_lock(out, rv, lock, "hard")
    check("L4 hard: exact on lock, model output outside", h.dtype == np.uint8 and np.array_equal(h[lock], rv[lock]) and np.array_equal(h[~lock], out[~lock]))
    check("L4 off: returns the output object as is", LK.apply_lock(out, rv, lock, "off") is out)
    check("L4 empty lock: nothing to hold, output returned", LK.apply_lock(out, rv, np.zeros_like(lock), "hard") is out)
    for name, fn in (("bad mode (low was removed)", lambda: LK.apply_lock(out, rv, lock, "low")), ("shape", lambda: LK.apply_lock(out[:-1], rv, lock)),
                     ("mask shape", lambda: LK.apply_lock(out, rv, lock[:-1])), ("float out", lambda: LK.apply_lock(out.astype(np.float32), rv, lock))):
        check(f"L4 {name} refused", _raises(fn))
    v = np.array([[0, 1], [2, 0]], np.uint8)
    check("L4 drawn_mask(valid) fallback: valid > 0 (binary and tri-state)", LK.drawn_mask(valid=v).tolist() == [[False, True], [True, False]])
    check("L4 drawn_mask / hole_mask need a mask", _raises(lambda: LK.drawn_mask()) and _raises(lambda: LK.hole_mask()))
    check("L4 hole_mask(valid) fallback == valid == 0; the removed second definition lock_mask is gone", LK.hole_mask(valid=v).tolist() == [[True, False], [False, True]] and not hasattr(LK, "lock_mask"))


def l5_metrics():
    import cv2

    check("L5 bars are the pre-registered ones", (LM.BAR_MAD, LM.BAR_MAX, LM.BAR_SSIM, LM.BAR_GRAD, LM.BAR_SYN_MAXABS, LM.BAR_SYN_MAD, LM.BAR_HOLE)
          == (1.0, 2.0, 0.90, (0.80, 1.25), 1, 0.5, 0.5))

    d = load("r00076")
    rv, L = d["rv"], d["valid"] == 1
    same = LM.report(rv, rv, L)
    check("L5 identical -> mad 0, ssim 1, ratio 1, exact", same["lowpass_mad"] == 0 and abs(same["ssim"] - 1) < 1e-9 and abs(same["grad_ratio"] - 1) < 1e-9 and same["exact"])
    mush = cv2.GaussianBlur(rv, (0, 0), 12)
    m = LM.report(mush, rv, L)
    check("L5 a blurred frame fails the structure bar (grad ratio < 0.5, ssim < 0.9) and is not exact", not LM.meets_v2(m) and m["grad_ratio"] < 0.5 and m["ssim"] < 0.9 and not m["exact"], fmt(m))
    shifted = np.clip(rv.astype(int) + 12, 0, 255).astype(np.uint8)
    s = LM.report(shifted, rv, L)
    check("L5 a +12 colour shift fails the low-band bar", not LM.meets_v1(s) and s["lowpass_mad"] > 4, fmt(s))
    noise = np.clip(rv.astype(int) + np.random.default_rng(0).integers(-3, 4, rv.shape), 0, 255).astype(np.uint8)
    n = LM.report(noise, rv, L)
    check("L5 +-3 noise keeps the low band (mad < 1) but is not bit-exact", n["lowpass_mad"] < 0.3 and not n["exact"], fmt(n))


def l6_real_replay():
    from gvd.rv_diffuse.lock import apply_lock

    for tag in TAGS:
        d = load(tag)
        L = d["valid"] == 1
        rh = LM.report(apply_lock(d["out_old"], d["rv"], L, "hard"), d["rv"], L)
        check(f"L6 {tag}: lock=hard on the REAL saved output: V1+V2+V4+V5", LM.meets_v1(rh) and LM.meets_v2(rh) and rh["exact"] and rh["hole_changed"] >= LM.BAR_HOLE, fmt(rh))


def l8_broadcast_shapes():
    from gvd.rv_diffuse import lock as LK

    rng = np.random.default_rng(9)
    rv = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    out = rng.integers(0, 256, (32, 48, 3), dtype=np.uint8)
    for name, bad in (("(W,)", np.ones(48, bool)), ("(H,1)", np.ones((32, 1), bool)), ("(1,W)", np.ones((1, 48), bool)), ("(H,W,1)", np.ones((32, 48, 1), bool))):
        check(f"L8 broadcastable lock {name} refused", _raises(lambda: LK.apply_lock(out, rv, bad, "hard")))
    check("L8 a correct HxW lock is accepted", LK.apply_lock(out, rv, np.ones((32, 48), bool), "hard").shape == rv.shape)


def l9_judge():
    """Hole-only judge: passes on a good synthetic case, fails when holes are left as rv / differ from the pre-fix holes, NOT JUDGED without references."""
    import rv_diffuse_judge as J

    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dirs = {k: td / k for k in ("run", "base", "pre")}
        for d in dirs.values():
            d.mkdir()
        for i in range(4):
            rv = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            target = rv.copy()
            valid = np.ones((32, 32), np.uint8)
            valid[10:20, 10:20] = 0
            target[10:20, 10:20] = 100
            good = rv.copy()
            good[10:20, 10:20] = 100 + rng.integers(-4, 5, (10, 10, 3))
            base = rv.copy()
            base[10:20, 10:20] = 100 + rng.integers(-8, 9, (10, 10, 3))
            meta = np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "c", "row": i}))
            for k, o in (("run", good), ("base", base), ("pre", good)):
                np.savez_compressed(dirs[k] / f"p{i}.npz", rv=rv, valid=valid, target=target, out=o.astype(np.uint8), meta=meta)
            for k in dirs:
                (dirs[k] / "report.json").write_text(json.dumps({"crop": 256, "lock": "hard", "p50_s": 0.5, "p95_s": 1.0, "peak_rss_mb": 1000.0, "load_start": 1, "load_end": 1, **OK_STATUS}))
        r = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=0.5)
        check("L9 judge: good holes + references -> PASS, exit-relevant verdict PASS", r["verdict"] == "PASS" and r["holes"]["verdict"] == "PASS", str(r["holes"]["checks"]))
        r2 = J.judge(dirs["run"], None, dirs["pre"], old_p50=0.5)
        check("L9 judge: missing baseline -> NOT JUDGED (never a pass)", r2["verdict"] == "NOT JUDGED" and r2["holes"]["checks"]["HQ2"]["result"] == "NOT JUDGED")
        # holes left as rv: HQ1 fails
        for i in range(4):
            z = dict(np.load(dirs["run"] / f"p{i}.npz"))
            z["out"] = z["rv"].copy()
            np.savez_compressed(dirs["run"] / f"p{i}.npz", **z)
        r3 = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=0.5)
        check("L9 judge: holes left unfilled -> HQ1 FAIL, HQ4' only REPORTED (not a gate, GVD 10:26)", r3["verdict"] == "FAIL" and r3["holes"]["checks"]["HQ1"]["result"] == "FAIL"
              and r3["holes"]["checks"]["HQ4'"]["result"] == "REPORTED", str(r3["holes"]["checks"]))
        # latency miss is a FAIL
        rep = json.loads((dirs["run"] / "report.json").read_text())
        rep["p50_s"] = 0.7
        (dirs["run"] / "report.json").write_text(json.dumps(rep))
        r4 = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=0.5)
        check("L9 judge: p50 ratio 1.4 > 1.25 -> V6 FAIL", r4["latency"]["V6_p50_ratio"]["result"] == "FAIL" and r4["verdict"] == "FAIL")
        check("L9 judge: p50 ratio miss is worded UNMET AC", "UNMET AC" in r4["latency"]["V6_p50_ratio"].get("note", ""))
        rep["p50_s"], rep["p95_s"] = 0.5, 11.0
        (dirs["run"] / "report.json").write_text(json.dumps(rep))
        r5 = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=0.5)
        check("L9 judge: 256 p95 11 s > 10 s -> W_p95 FAIL", r5["latency"]["W_p95"]["result"] == "FAIL")
        check("L9 judge: 256 p95 miss is worded MISS", r5["latency"]["W_p95"].get("note", "").startswith("MISS"))


def l10_baseline_lock():
    if not HAVE_TORCH:
        skip_check("L10 baseline honours --lock", "torch not installed")
        return
    import rv_diffuse_zeroshot as ZS

    try:
        import rv_diffuse_baselines  # noqa: F401
    except ImportError:
        skip_check("L10 baseline honours --lock", "baseline module missing")
        return
    rv, valid = _synth(96, 0.25)
    L = valid == 1
    outs = {}
    for mode in ("hard", "off"):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            pd = td / "pairs"
            pd.mkdir()
            np.savez_compressed(pd / "v1__pillarL__r00000.npz", rv=rv, valid=valid, target=255 - rv, meta=np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "pillarL", "row": 0})))
            man = td / "split.json"
            man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
            rep = ZS.run_zeroshot(pd, td / "o", 96, None, man, hashlib.sha256(man.read_bytes()).hexdigest(), backend="baseline", threads=2, warmup=0, lock=mode)
            outs[mode] = np.load(td / "o" / "v1__pillarL__r00000.npz")["out"]
            check(f"L10 baseline report records lock={mode}", rep.get("lock") == mode, str(rep.get("lock")))
    check("L10 baseline lock=hard: drawn px bit-exact", np.array_equal(outs["hard"][L], rv[L]))
    check("L10 baseline lock=off: drawn px are the baseline's own (differs from rv somewhere)", not np.array_equal(outs["off"][L], rv[L]))


def l11_locked_set_134():
    """GVD ruling 9:24 AM CT: locked bit-exact = layers {1 observed, 3 memory, 4 sky}; free = {0 unfilled, 2 hole fill, 5 shadow}."""
    from gvd.rv_diffuse import lock as LK

    lay = np.array([[0, 1, 2], [3, 4, 5]], np.uint8)
    check("L11 locked set is exactly {1,3,4}", LK.drawn_mask(layer=lay).tolist() == [[False, True, False], [True, True, False]] and tuple(LK.LOCKED_LAYERS) == (1, 3, 4))
    check("L11 hole region is exactly {0,2}", LK.hole_mask(lay).tolist() == [[True, False, True], [False, False, False]])
    rng = np.random.default_rng(11)
    rv = rng.integers(0, 256, (2, 3, 3), dtype=np.uint8)
    paint = np.full_like(rv, (50, 60, 70))
    out = LK.apply_lock(paint, rv, LK.drawn_mask(layer=lay), "hard")
    locked = np.isin(lay, (1, 3, 4))
    check("L11 layers 1,3,4 restored bit-exact; layers 0,2,5 keep the model output (layer 2 stays free)", np.array_equal(out[locked], rv[locked]) and np.array_equal(out[~locked], paint[~locked]))
    # real saved frames through the runner: layer codes present
    if HAVE_TORCH:
        import rv_diffuse_zeroshot as ZS

        class Rep:
            backbone = None

            def smooth(self, rv, tri, steps=1, **kw):
                return np.full_like(rv, (50, 60, 70))

        for tag in TAGS:
            if tag != TAGS[-1]:
                continue
            d = {k: np.load(FIX / "val_layer2_r00018.npz")[k] for k in ("rv", "valid", "layer")}
            tag = "layer2_r00018"
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                pd = td / "pairs"
                pd.mkdir()
                np.savez_compressed(pd / "v1__pillarL__r00000.npz", rv=d["rv"], valid=d["valid"], target=255 - d["rv"], layer=d["layer"],
                                    meta=np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "pillarL", "row": 0})))
                man = td / "split.json"
                man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
                ZS.run_zeroshot(pd, td / "o", d["rv"].shape[0], Rep(), man, hashlib.sha256(man.read_bytes()).hexdigest(), backend="replay", threads=2, warmup=0)
                o = np.load(td / "o" / "v1__pillarL__r00000.npz")["out"]
            lay2 = d["layer"]
            lk = np.isin(lay2, (1, 3, 4))
            l2 = lay2 == 2
            check(f"L11 {tag}: runner restores layers 1,3,4 bit-exact", lk.any() and np.array_equal(o[lk], d["rv"][lk]), f"locked frac {lk.mean():.3f}")
            check(f"L11 {tag}: runner leaves layer 2 (hole fill) free", l2.any() and np.array_equal(o[l2], np.full_like(o[l2], (50, 60, 70))), f"layer2 px {int(l2.sum())}")


def l12_judge_layer_masks():
    """Judge under the GVD ruling: locked = layers {1,3,4} (K1), holes = layers {0,2}; layer 2 counts as a hole even when valid > 0; layer 5 reported separately."""
    import rv_diffuse_judge as J

    rng = np.random.default_rng(12)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dirs = {k: td / k for k in ("run", "base", "pre")}
        for d in dirs.values():
            d.mkdir()
        for i in range(4):
            rv = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            layer = np.full((32, 32), 3, np.uint8)
            layer[0:4] = 4
            layer[10:20, 10:12] = 0
            layer[10:20, 12:20] = 2
            layer[26:30, 4:12] = 5
            valid = np.where(np.isin(layer, (0, 5)), 0, 1).astype(np.uint8)  # layer 2 is drawn (valid 1) but a TRUE hole
            target = rv.copy()
            holes = np.isin(layer, (0, 2))
            target[holes] = 100
            good = rv.copy()
            good[holes] = 100
            good[layer == 5] = 100
            locked_bad = good.copy()
            locked_bad[layer == 2] = rv[layer == 2]  # layer 2 locked -> half of the hole region unfilled
            mem_bad = good.copy()
            mem_bad[20, 24] = 255 - rv[20, 24]  # a layer 3 (memory) px not restored
            meta = np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "c", "row": i}))
            for k, o in (("run", good), ("base", good), ("pre", good)):
                np.savez_compressed(dirs[k] / f"p{i}.npz", rv=rv, valid=valid, target=target, out=o.astype(np.uint8), meta=meta, layer=layer)
            np.savez_compressed(td / f"lb{i}.npz", rv=rv, valid=valid, target=target, out=locked_bad.astype(np.uint8), meta=meta, layer=layer)
            np.savez_compressed(td / f"mb{i}.npz", rv=rv, valid=valid, target=target, out=mem_bad.astype(np.uint8), meta=meta, layer=layer)
            for k in dirs:
                (dirs[k] / "report.json").write_text(json.dumps({"crop": 256, "lock": "hard", "p50_s": 0.5, "p95_s": 1.0, "peak_rss_mb": 1000.0, "load_start": 1, "load_end": 1, **OK_STATUS}))
        r = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=0.5)
        check("L12 judge uses layer codes", r["mask_source"].startswith("layer codes") and r["holes"]["mask"] == "layers {0,2}", r["mask_source"])
        check("L12 good output: holes {0,2} filled -> HQ1' PASS, K1 PASS", r["holes"]["checks"]["HQ1"]["result"] == "PASS" and r["drawn_px"]["result"] == "PASS", str(r["holes"]["checks"]))
        check("L12 shadow layer 5 reported separately", r["shadow_layer5"]["frames"] == 4 and abs(r["shadow_layer5"]["px_frac_mean"] - 32 / 1024) < 1e-3, str(r.get("shadow_layer5")))
        for sub in ("lb", "mb"):
            dd = td / sub
            dd.mkdir()
            for i in range(4):
                (dd / f"p{i}.npz").write_bytes((td / f"{sub}{i}.npz").read_bytes())
            (dd / "report.json").write_text((dirs["run"] / "report.json").read_text())
        r2 = J.judge(td / "lb", dirs["base"], dirs["pre"], old_p50=0.5)
        check("L12 layer 2 locked (left as rv) -> HQ1' FAIL on holes {0,2}", r2["holes"]["checks"]["HQ1"]["result"] == "FAIL", str(r2["holes"]["checks"]["HQ1"]))
        r3 = J.judge(td / "mb", dirs["base"], dirs["pre"], old_p50=0.5)
        check("L12 memory px not restored -> K1 FAIL", r3["drawn_px"]["result"] == "FAIL" and r3["drawn_px"]["V4"] == "0/4", str(r3["drawn_px"]))


def l13_judge_cli_and_rules():
    """GVD 10:26 AM CT + Skeptic: missing HQ4 prefix -> NOT JUDGED (never overwritten); no PASS words under FAIL / NOT JUDGED; CLI exit codes; W3 512 bar; mask source."""
    import contextlib
    import io

    import rv_diffuse_judge as J

    rng = np.random.default_rng(13)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        dirs = {k: td / k for k in ("run", "base", "pre")}
        for d in dirs.values():
            d.mkdir()
        for i in range(4):
            rv = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            layer = np.full((32, 32), 3, np.uint8)
            layer[10:20, 10:20] = 0
            layer[12:16, 12:16] = 2
            valid = (layer != 0).astype(np.uint8)
            target = rv.copy()
            hole = np.isin(layer, (0, 2))
            target[hole] = 100
            good = rv.copy()
            good[hole] = 100
            meta = np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "c", "row": i}))
            for k in dirs:
                np.savez_compressed(dirs[k] / f"p{i}.npz", rv=rv, valid=valid, target=target, out=good, meta=meta, layer=layer)
        rep = {"crop": 512, "lock": "hard", "p50_s": 1.0, "p95_s": 39.0, "peak_rss_mb": 1000.0, "load_start": 1, "load_end": 1, **OK_STATUS}
        for k in dirs:
            (dirs[k] / "report.json").write_text(json.dumps(rep))
        r = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=1.0)
        check("L13 all bars met (512 p95 39 s <= 40 s) -> PASS, HQ4' REPORTED", r["verdict"] == "PASS" and r["holes"]["checks"]["HQ4'"]["result"] == "REPORTED", str(r["holes"]["checks"]["HQ4'"]))
        r_np = J.judge(dirs["run"], dirs["base"], None, old_p50=1.0)
        check("L13 missing prefix dir -> HQ4' NOT JUDGED and the verdict is NOT JUDGED (the row is never overwritten)",
              r_np["holes"]["checks"]["HQ4'"]["result"] == "NOT JUDGED" and r_np["verdict"] == "NOT JUDGED", str(r_np["holes"]["checks"]["HQ4'"]))
        rep["p95_s"] = 41.0
        (dirs["run"] / "report.json").write_text(json.dumps(rep))
        r_w3 = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=1.0)
        check("L13 512 p95 41 s > 40 s -> W3 FAIL worded MISS, verdict FAIL", r_w3["latency"]["W_p95"]["result"] == "FAIL" and r_w3["latency"]["W_p95"]["note"].startswith("MISS") and r_w3["verdict"] == "FAIL")
        check("L13 mask source reported", r["mask_source"].startswith("layer codes") and r["holes"]["mask"] == "layers {0,2}")
        # console output through the real CLI entry point
        (dirs["run"] / "report.json").write_text(json.dumps({**rep, "p95_s": 39.0}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_ok = J.main(["--out", str(dirs["run"]), "--baseline", str(dirs["base"]), "--prefix", str(dirs["pre"]), "--old-p50", "1.0"])
        check("L13 CLI exit 0 on PASS and the PASS run prints its bars", rc_ok == 0 and "JUDGE PASS" in buf.getvalue() and buf.getvalue().count("PASS") >= 2, buf.getvalue()[-200:])
        (dirs["run"] / "report.json").write_text(json.dumps({**rep, "p95_s": 41.0}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_f = J.main(["--out", str(dirs["run"]), "--baseline", str(dirs["base"]), "--prefix", str(dirs["pre"]), "--old-p50", "1.0"])
        out_f = buf.getvalue()
        check("L13 CLI exit 1 on FAIL; no 'PASS' word anywhere in a FAIL run's output; MISS line present", rc_f == 1 and "PASS" not in out_f and "MISS W_p95" in out_f and "JUDGE FAIL" in out_f, out_f[-400:])
        (dirs["run"] / "report.json").write_text(json.dumps({**rep, "p95_s": 39.0}))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc_n = J.main(["--out", str(dirs["run"]), "--baseline", str(dirs["base"]), "--old-p50", "1.0"])
        out_n = buf.getvalue()
        check("L13 CLI exit 1 on NOT JUDGED (no prefix); no 'PASS' word in its output; NOT JUDGED line present", rc_n == 1 and "PASS" not in out_n and "NOT JUDGED HQ4'" in out_n and "JUDGE NOT JUDGED" in out_n, out_n[-400:])
        # Skeptic afbccad #3: a FAIL whose only failing bar is K1 (or a single hole bar) must name that bar, never print PASS, and not count it as met
        import copy

        r_ok = J.judge(dirs["run"], dirs["base"], dirs["pre"], old_p50=1.0)
        r_k1 = copy.deepcopy(r_ok)
        r_k1["drawn_px"]["result"] = "FAIL"
        r_k1["verdict"] = "FAIL"
        lk1 = J.render_lines(r_k1, "x")
        met_ok = sum(1 for c in list(r_ok["holes"]["checks"].values()) + [c for c in r_ok["latency"].values() if isinstance(c, dict)] if c.get("result") == "PASS")
        check("L13b K1-only FAIL: a 'MISS K1' line is printed, no 'PASS' word, K1 not counted as met",
              r_ok["verdict"] == "PASS" and any(x.startswith("MISS K1") for x in lk1) and "PASS" not in "\n".join(lk1) and f"bars met: {met_ok} " in "\n".join(lk1), "\n".join(lk1)[-500:])
        r_h = copy.deepcopy(r_ok)
        hk = sorted(k for k, c in r_h["holes"]["checks"].items() if c.get("result") == "PASS")[0]
        r_h["holes"]["checks"][hk]["result"] = "FAIL"
        r_h["holes"]["verdict"] = "FAIL"
        r_h["verdict"] = "FAIL"
        lh = J.render_lines(r_h, "x")
        check(f"L13b single hole-bar FAIL ({hk}): 'MISS {hk}' printed, no 'PASS' word", any(x.startswith(f"MISS {hk}") for x in lh) and "PASS" not in "\n".join(lh), "\n".join(lh)[-500:])
        # the runner's judge printer is the same function
        lines = "\n".join(J.render_lines(J.judge(dirs["run"], dirs["base"], None, old_p50=1.0), "x"))
        check("L13 render_lines (also used by zeroshot --judge) has no PASS under NOT JUDGED", "PASS" not in lines)


def l14_pinned_sets_and_holdout():
    """One source of truth for the locked set (pinned to data.tri_from_pair) and the holdout id-overlap refusal."""
    from gvd.rv_diffuse import lock as LK
    from gvd.rv_diffuse.data import load_split_manifest
    from gvd.rv_diffuse import MEMORY, UNKNOWN, VALID
    from gvd.rv_diffuse.data import tri_from_pair

    layer = np.tile(np.arange(6, dtype=np.uint8), (2, 1))
    tri = tri_from_pair({"rv": None, "valid": np.ones_like(layer), "layer": layer})
    pinned = tuple(int(k) for k in range(6) if bool((tri[0, k] != UNKNOWN)))
    check("L14 lock.LOCKED_LAYERS == the layers tri_from_pair does not leave UNKNOWN (one truth, pinned)", pinned == tuple(LK.LOCKED_LAYERS) == (1, 3, 4), str(pinned))
    check("L14 tri_from_pair: layer 1 VALID, 3 and 4 MEMORY, 0 / 2 / 5 UNKNOWN", [int(x) for x in tri[0]] == [UNKNOWN, VALID, UNKNOWN, MEMORY, MEMORY, UNKNOWN])
    with tempfile.TemporaryDirectory() as td:
        def man(**kw):
            p = Path(td) / "m.json"
            p.write_text(json.dumps({"version": 2, **kw}))
            return p, hashlib.sha256(p.read_bytes()).hexdigest()

        p, sha = man(train=["t1"], val=["v1"], holdout=["h1"])
        check("L14 disjoint holdout ids are accepted", load_split_manifest(p, sha)["val"] == {"v1"})
        p, sha = man(train=["t1"], val=["v1"], holdout=[])
        check("L14 empty holdout (v2) is accepted", load_split_manifest(p, sha)["train"] == {"t1"})
        p, sha = man(train=["t1"], val=["v1"])
        check("L14 no holdout key is accepted", load_split_manifest(p, sha)["val"] == {"v1"})
        for name, kw in (("val", dict(train=["t1"], val=["v1", "h1"], holdout=["h1"])), ("train", dict(train=["t1", "h1"], val=["v1"], holdout=["h1"])),
                         ("val (train None)", dict(val=["v1", "h1"], holdout=["h1"]))):
            p, sha = man(**kw)
            msg = ""
            try:
                load_split_manifest(p, sha)
            except ValueError as e:
                msg = str(e)
            check(f"L14 holdout id also in {name} -> refused (ids only)", "holdout" in msg and "h1" in msg, msg)


def _boxes_ok(boxes, H, W):
    return all(y0 % 8 == 0 and y1 % 8 == 0 and x0 % 8 == 0 and x1 % 8 == 0 and 0 <= y0 < y1 <= H and 0 <= x0 < x1 <= W for y0, y1, x0, x1 in boxes)


def _touch(a, b):
    return a[0] <= b[1] and b[0] <= a[1] and a[2] <= b[3] and b[2] <= a[3]


def l15_hole_crops():
    """docs/rv_diffuse_crop_prereg.md: SDXS only on padded, 64-snapped (/8) crops around the layer {0,2} holes, merged when touching,
    full frame above X = 50 % crop area, no model call when there are no holes; C2 PSNR delta on hole px only."""
    try:
        from gvd.rv_diffuse import lock as LK
        from gvd.rv_diffuse import holemetrics as HM
        plan_fn, run_fn, delta_fn = LK.crop_plan, LK.smooth_crops, HM.hole_psnr_delta
    except (ImportError, AttributeError) as e:
        for nm in ("L15a locked px {1,3,4} byte-identical to the full-frame lock output", "L15b crops /8-aligned and inside the frame",
                   "L15c boxes merge as specified", "L15d full-frame fallback above X", "L15e no holes -> model skipped, input returned",
                   "L15f PSNR delta on hole px only"):
            check(nm, False, f"crop API missing: {e!r}")
        return
    check("L15 prereg constants: pad 32, snap 64 (/8), X = 0.5", (LK.CROP_PAD, LK.CROP_SNAP, LK.CROP_FULL_FRAC) == (32, 64, 0.5) and LK.CROP_SNAP % 8 == 0)
    rng = np.random.default_rng(15)
    # (b) /8-aligned, inside the frame, covering every hole px with >= pad context (clipped at the frame edge)
    ok_al, ok_cov = True, True
    for H, W in ((512, 512), (256, 256), (200, 328), (512, 904)):
        for _ in range(12):
            hole = np.zeros((H, W), bool)
            for _k in range(int(rng.integers(1, 6))):
                y, x = int(rng.integers(0, H)), int(rng.integers(0, W))
                hole[y: y + int(rng.integers(1, 20)), x: x + int(rng.integers(1, 20))] = True
            pl = plan_fn(hole)
            if pl["mode"] != "crops":
                continue
            ok_al &= _boxes_ok(pl["boxes"], H, W)
            cov = np.zeros((H, W), bool)
            for y0, y1, x0, x1 in pl["boxes"]:
                cov[y0:y1, x0:x1] = True
            ys, xs = np.nonzero(hole)
            for y, x in zip(ys, xs):
                if not cov[max(0, y - 32): y + 33, max(0, x - 32): x + 33].all():
                    ok_cov = False
                    break
    check("L15b crops are /8-aligned (64-snapped) and stay inside the frame", ok_al)
    check("L15b crops cover every hole px with >= 32 px context (clipped at the frame edge)", ok_cov)
    odd = np.zeros((203, 300), bool)
    odd[50:60, 50:60] = True
    check("L15b frame not a multiple of 8 -> full-frame path (no aligned crop exists)", plan_fn(odd)["mode"] == "full")
    # (c) merge rule: overlap or touch after pad+snap -> union; far apart -> separate; no final pair overlaps/touches
    two_near = np.zeros((512, 512), bool)
    two_near[100:110, 100:110] = True
    two_near[100:110, 125:135] = True
    pn = plan_fn(two_near)
    check("L15c two holes 15 px apart merge into one box", pn["mode"] == "crops" and pn["boxes"] == [(64, 192, 64, 192)], str(pn["boxes"]))
    far = np.zeros((512, 512), bool)
    far[40:50, 40:50] = True
    far[440:450, 440:450] = True
    pf = plan_fn(far)
    check("L15c two far holes stay two boxes", pf["mode"] == "crops" and sorted(pf["boxes"]) == [(0, 128, 0, 128), (384, 512, 384, 512)], str(pf["boxes"]))
    chain = np.zeros((512, 512), bool)
    chain[40:44, 40:44] = True    # -> (0,128,0,128)
    chain[150:154, 140:144] = True  # -> (64,192,64,192): overlaps the first -> union (0,192,0,192)
    chain[220:224, 220:224] = True  # -> (128,256,128,256): overlaps the union -> (0,256,0,256)
    pc = plan_fn(chain)
    check("L15c merging repeats until stable (chain of overlapping boxes -> one union)", pc["mode"] == "crops" and pc["boxes"] == [(0, 256, 0, 256)], str(pc["boxes"]))
    corner = np.zeros((512, 512), bool)
    corner[40:50, 40:50] = True     # -> (0,128,0,128)
    corner[170:180, 170:180] = True  # -> (128,256,128,256): touches at the corner only -> merge
    pk = plan_fn(corner)
    check("L15c boxes touching at an edge/corner (gap 0) merge", pk["mode"] == "crops" and pk["boxes"] == [(0, 256, 0, 256)], str(pk["boxes"]))
    ok_sep = True
    for _ in range(40):
        hole = rng.random((64, 64)) < 0.004
        hole = hole.repeat(8, 0).repeat(8, 1)
        pl = plan_fn(hole)
        if pl["mode"] == "crops":
            b = pl["boxes"]
            ok_sep &= all(not _touch(b[i], b[j]) for i in range(len(b)) for j in range(i + 1, len(b)))
    check("L15c no two final boxes overlap or touch", ok_sep)
    # (d) full-frame fallback above X = 50 % of the frame
    big = np.zeros((512, 512), bool)
    big[0:300, 0:300] = True  # pad+snap -> 384x384 = 56.25 % > 50 %
    mid = np.zeros((512, 512), bool)
    mid[0:250, 0:250] = True  # -> 320x320 = 39.06 % <= 50 %
    pb, pm = plan_fn(big), plan_fn(mid)
    check("L15d crop area 56 % > X -> full frame", pb["mode"] == "full" and abs(pb["area_frac"] - 0.5625) < 1e-9, f"{pb['mode']} {pb['area_frac']}")
    check("L15d crop area 39 % <= X -> crops", pm["mode"] == "crops" and pm["boxes"] == [(0, 320, 0, 320)], f"{pm['mode']} {pm['boxes']}")
    calls = []

    def paint(r, t):
        calls.append(r.shape[:2])
        return (255 - r).astype(np.uint8)

    rv = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
    tri = np.full((512, 512), 2, np.uint8)
    o_full, plf = run_fn(paint, rv, tri, big)
    check("L15d full mode: one model call on the full frame", calls == [(512, 512)] and plf["mode"] == "full" and np.array_equal(o_full, 255 - rv), str(calls))
    # (e) no holes -> the model is never called and the input comes back
    calls.clear()
    o_none, pln = run_fn(paint, rv, tri, np.zeros((512, 512), bool))
    check("L15e no hole px -> model skipped, output == input rv", calls == [] and pln["mode"] == "skip" and np.array_equal(o_none, rv) and o_none is not rv)
    calls.clear()
    o_c, plc = run_fn(paint, rv, tri, far)
    exp = rv.copy()
    for y0, y1, x0, x1 in plc["boxes"]:
        exp[y0:y1, x0:x1] = 255 - rv[y0:y1, x0:x1]
    check("L15 crops mode: one call per box, each on its crop, pasted back; rest of the frame = rv", sorted(calls) == [(128, 128), (128, 128)] and np.array_equal(o_c, exp))
    # (a) runner: locked px {1,3,4} byte-identical to the full-frame lock output; (e) through the runner too
    if HAVE_TORCH:
        import rv_diffuse_zeroshot as ZS

        class Paint:
            backbone = None

            def __init__(self):
                self.shapes = []

            def smooth(self, rv, tri, steps=1, **kw):
                self.shapes.append(rv.shape[:2])
                return (255 - rv).astype(np.uint8)

        d = {k: np.load(FIX / "val_layer2_r00018.npz")[k] for k in ("rv", "valid", "layer")}

        def run(layer, crop_holes, sm):
            with tempfile.TemporaryDirectory() as td:
                td = Path(td)
                pd = td / "pairs"
                pd.mkdir()
                np.savez_compressed(pd / "v1__pillarL__r00000.npz", rv=d["rv"], valid=d["valid"], target=255 - d["rv"], layer=layer,
                                    meta=np.array(json.dumps({"clip": "v1", "t": 0.0, "cam": "pillarL", "row": 0})))
                man = td / "split.json"
                man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
                rep = ZS.run_zeroshot(pd, td / "o", 512, sm, man, hashlib.sha256(man.read_bytes()).hexdigest(), backend="replay", threads=2, warmup=0,
                                      crop_holes=crop_holes)
                z = np.load(td / "o" / "v1__pillarL__r00000.npz")
                return z["out"], z["layer"], z["rv"], rep

        sc, sf = Paint(), Paint()
        oc, lay, rv5, repc = run(d["layer"], True, sc)
        of, _, _, repf = run(d["layer"], False, sf)
        lk = np.isin(lay, (1, 3, 4))
        hl = np.isin(lay, (0, 2))
        check("L15a runner: locked px {1,3,4} of the crop output byte-identical to the full-frame lock output (and = rv)",
              lk.any() and np.array_equal(oc[lk], of[lk]) and np.array_equal(oc[lk], rv5[lk]))
        check("L15a runner: crop path ran on crops smaller than the frame; full path on the frame",
              bool(sc.shapes) and all(h * w < 512 * 512 for h, w in sc.shapes) and sf.shapes == [(512, 512)], f"{sc.shapes} vs {sf.shapes}")
        check("L15a runner: hole px {0,2} identical for a pixelwise smoother (crops cover the holes)", hl.any() and np.array_equal(oc[hl], of[hl]))
        check("L15 report.json records the crop plan", repc.get("crop_holes") is True and repf.get("crop_holes") is False and repc.get("crop_modes", {}).get("crops") == 1, str({k: repc.get(k) for k in ("crop_holes", "crop_modes")}))
        nolay = np.where(np.isin(d["layer"], (0, 2)), 1, d["layer"]).astype(d["layer"].dtype)
        sn = Paint()
        on, _, rvn, repn = run(nolay, True, sn)
        check("L15e runner: frame without layer 0/2 px -> smoother never called, out == rv", sn.shapes == [] and np.array_equal(on, rvn) and repn.get("crop_modes", {}).get("skip") == 1)
    else:
        skip_check("L15a runner crop path", "torch missing")
    # (f) C2 PSNR delta on hole px only
    tg = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    hole = np.zeros((64, 64), bool)
    hole[10:20, 10:20] = True
    a = tg.copy()
    a[hole] = np.clip(tg[hole].astype(int) + 10, 0, 255).astype(np.uint8)
    b = a.copy()
    b[~hole] = 0  # wildly different OUTSIDE the hole only
    r0 = delta_fn([{"name": "f", "out": b, "full": a, "target": tg, "hole": hole}])
    check("L15f delta ignores non-hole px (identical holes -> 0 dB)", r0["n"] == 1 and abs(r0["delta_db"]) < 1e-9, str(r0.get("delta_db")))
    c = a.copy()
    c[hole] = np.clip(tg[hole].astype(int) + 20, 0, 255).astype(np.uint8)
    r1 = delta_fn([{"name": "f", "out": c, "full": a, "target": tg, "hole": hole}, {"name": "g", "out": c, "full": a, "target": tg, "hole": np.zeros((64, 64), bool)}])
    want = HM.hole_psnr(c, tg, hole) - HM.hole_psnr(a, tg, hole)
    check("L15f delta = mean of per-frame hole PSNR(crop) - hole PSNR(full); frames without holes skipped", r1["n"] == 1 and abs(r1["delta_db"] - want) < 1e-9 and want < 0, f"{r1.get('delta_db')} vs {want}")


def main() -> None:
    for fn in (l1_counterexample, l2_runner_path, l3_synthetic, l3c_resize, l7_cli_defaults, l4_helper, l5_metrics, l6_real_replay, l8_broadcast_shapes, l9_judge, l10_baseline_lock, l11_locked_set_134, l12_judge_layer_masks, l13_judge_cli_and_rules, l14_pinned_sets_and_holdout, l15_hole_crops):
        fn()
    nf = RES.count(False)
    print(f"test_rv_diffuse_lock: {len(RES) - nf} passed, {nf} failed", flush=True)
    if nf:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
