#!/usr/bin/env python3
"""Offline CPU checks for the round-4 findings on #362 (Skeptic e01d919; GVD ruling 11:28 AM CT, docs/rv_diffuse_crop_prereg.md amendment).

R1  runner records per-frame / per-crop smoother status (return_status first, then last_smooth_status / last_status) in report.json   (finding 4)
R2  judge: a run whose input had a fallback (or no recorded status) is NOT JUDGED on the hole and latency bars, never PASS / FAIL         (finding 4)
R3  runner --timeout-s / run_zeroshot(timeout_s=): default unchanged, "none" disables, recorded in report.json                             (finding 4)
R4  crop verdict (scripts/rv_diffuse_crop_verdict.py): NOT JUDGED on any fallback, C1 labelled VACUOUS, timeout setting stated           (findings 4, 5)
R5  V5 on the shipped default config (crop on) over frames with {0,2} px; frames without are counted and named                           (finding 2)
R6  layer-5 px outside every crop stay rv, and the share is reported                                                                     (finding 8)
R7  lock.py: crop_plan without OpenCV raises a clear RuntimeError; the "crops:" docstring line sits after the modes list                (finding 7)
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

from gvd.rv_diffuse import holemetrics as HM  # noqa: E402
from gvd.rv_diffuse import lock as LK  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None
FIX = ROOT / "tests" / "fixtures" / "rv_diffuse"
RES: list[bool] = []


def check(name: str, cond: bool, info: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    RES.append(bool(cond))


class Paint:
    """Pixelwise stand-in: no status of any kind."""
    backbone = None

    def __init__(self):
        self.kw, self.shapes = [], []

    def smooth(self, rv, tri, steps=1, **kw):
        self.kw.append(kw)
        self.shapes.append(rv.shape[:2])
        return (255 - rv).astype(np.uint8)


class StatusPaint:
    """Stand-in with the #361 contract: smooth(..., return_status=True) -> (out, status); also keeps last_smooth_status.
    fallback(i) -> reason or None for the i-th call: a fallback returns rv unchanged, like RVSmoother does."""
    backbone = None

    def __init__(self, fallback=lambda i: None):
        self.fallback, self.i, self.kw, self.last_smooth_status = fallback, 0, [], None

    def smooth(self, rv, tri, steps=1, *, return_status=False, timeout_s="default", **kw):
        self.kw.append({"timeout_s": timeout_s})
        reason = self.fallback(self.i)
        self.i += 1
        out = rv.copy() if reason else (255 - rv).astype(np.uint8)
        st = {"applied": not reason, "fallback": bool(reason), "reason": reason, "error": reason and "injected"}
        self.last_smooth_status = st
        return (out, st) if return_status else out


class LastOnly:
    """No return_status parameter; the status is only on last_smooth_status (plain call)."""
    backbone = None

    def __init__(self, reason=None):
        self.reason, self.last_smooth_status = reason, None

    def smooth(self, rv, tri, steps=1):
        self.last_smooth_status = {"applied": not self.reason, "fallback": bool(self.reason), "reason": self.reason, "error": self.reason}
        return rv.copy() if self.reason else (255 - rv).astype(np.uint8)


def _frame(size=512, hole=((100, 110, 100, 110),), l5=(), seed=0):
    rng = np.random.default_rng(seed)
    rv = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    layer = np.full((size, size), 3, np.uint8)
    for y0, y1, x0, x1 in hole:
        layer[y0:y1, x0:x1] = 0
    for y0, y1, x0, x1 in l5:
        layer[y0:y1, x0:x1] = 5
    valid = (layer == 1).astype(np.uint8)
    return {"rv": rv, "layer": layer, "valid": valid}


def _run(sm, frames, root, name="o", crop=512, **kw):
    import rv_diffuse_zeroshot as ZS

    pd = root / f"{name}_pairs"
    pd.mkdir()
    for i, f in enumerate(frames):
        np.savez_compressed(pd / f"v1__pillarL__r{i:05d}.npz", rv=f["rv"], valid=f["valid"], target=(255 - f["rv"]).astype(np.uint8), layer=f["layer"],
                            meta=np.array(json.dumps({"clip": "v1", "t": float(i), "cam": "pillarL", "row": i})))
    man = root / f"{name}_split.json"
    man.write_text(json.dumps({"version": 1, "train": ["t1"], "val": ["v1"]}))
    out = root / name
    kw.setdefault("backend", "replay")
    rep = ZS.run_zeroshot(pd, out, crop, sm, man, hashlib.sha256(man.read_bytes()).hexdigest(), threads=2, warmup=0, **kw)
    return rep, out


def r1_status_recorded():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        frames = [_frame(seed=s) for s in range(3)]
        # call 1 (frame 1) falls back on timeout; frames 0 and 2 are healthy
        sm = StatusPaint(lambda i: "timeout" if i == 1 else None)
        rep, _ = _run(sm, frames, td, "a")
        pfs = rep.get("per_frame_status")
        check("R1 report.json has one status record per frame", isinstance(pfs, list) and len(pfs) == 3, str(pfs)[:200])
        check("R1 fallback counted per call, frame and reason", rep.get("fallback_calls") == 1 and rep.get("fallback_frames") == 1 and rep.get("fallback_by_reason") == {"timeout": 1}
              and rep.get("status_unavailable_calls") == 0, str({k: rep.get(k) for k in ("fallback_calls", "fallback_frames", "fallback_by_reason", "status_unavailable_calls")}))
        check("R1 per-crop status carries the box", bool(pfs) and pfs[1]["calls"][0]["fallback"] is True and pfs[1]["calls"][0]["reason"] == "timeout"
              and pfs[1]["calls"][0]["box"] == [64, 192, 64, 192] and pfs[0]["calls"][0]["fallback"] is False, str(pfs)[:300])
        # status via last_smooth_status when the smoother has no return_status parameter
        rep2, _ = _run(LastOnly("rss"), [_frame(seed=1)], td, "b")
        check("R1 falls back to last_smooth_status when return_status is absent", rep2.get("fallback_calls") == 1 and rep2.get("fallback_by_reason") == {"rss": 1}, str(rep2.get("fallback_by_reason")))
        # no status at all -> unknown, counted as unavailable (a caller cannot claim "no fallback")
        rep3, _ = _run(Paint(), [_frame(seed=1)], td, "c")
        check("R1 a smoother with no status is counted status_unavailable, not silently healthy", rep3.get("status_unavailable_calls") == 1 and rep3.get("fallback_calls") == 0, str(rep3.get("status_unavailable_calls")))
        # a frame that is skipped (no hole) makes no call and has no fallback
        nohole = _frame(hole=(), seed=2)
        rep4, _ = _run(StatusPaint(), [nohole], td, "d")
        check("R1 skipped frame: no call, empty status", rep4["per_frame_status"][0]["calls"] == [] and rep4["fallback_calls"] == 0)


def r2_judge_not_judged():
    import rv_diffuse_judge as J

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        frames = [_frame(seed=s) for s in range(3)]
        rep_f, out_f = _run(StatusPaint(lambda i: "timeout"), frames, td, "fb")
        r = J.judge(out_f, None, None, old_p50=1.0)
        hq1 = [c for k, c in r["holes"].get("checks", {}).items() if k.startswith("HQ1")]
        check("R2 all-fallback run: hole bar HQ1 is NOT JUDGED (not FAIL on rv-unchanged output)", bool(hq1) and all(c["result"] == "NOT JUDGED" for c in hq1), str([c["result"] for c in hq1]))
        check("R2 all-fallback run: latency bars W_p95 / V6 are NOT JUDGED", r["latency"]["W_p95"]["result"] == "NOT JUDGED" and r["latency"]["V6_p50_ratio"]["result"] == "NOT JUDGED",
              str({k: v.get("result") for k, v in r["latency"].items() if isinstance(v, dict)}))
        check("R2 judge verdict is NOT JUDGED and names the fallback", r["verdict"] == "NOT JUDGED" and r.get("fallback", {}).get("state") == "fallback", str(r.get("fallback")))
        lines = "\n".join(J.render_lines(r, "x"))
        check("R2 console output says NOT JUDGED with the fallback counts", "NOT JUDGED" in lines and "fallback" in lines.lower() and "timeout" in lines, lines[-400:])
        # a healthy run is not touched by the rule
        rep_h, out_h = _run(StatusPaint(), frames, td, "ok")
        rh = J.judge(out_h, None, None, old_p50=1.0)
        hq1h = [c for k, c in rh["holes"].get("checks", {}).items() if k.startswith("HQ1")]
        check("R2 healthy run: state ok, HQ1 and W_p95 are judged normally", rh.get("fallback", {}).get("state") == "ok" and hq1h and hq1h[0]["result"] == "PASS" and rh["latency"]["W_p95"]["result"] == "PASS",
              str((rh.get("fallback"), [c["result"] for c in hq1h])))
        # no recorded status (legacy report) -> unrecorded -> NOT JUDGED
        rep = json.loads((out_h / "report.json").read_text())
        for k in ("per_frame_status", "fallback_calls", "fallback_frames", "fallback_by_reason", "status_unavailable_calls"):
            rep.pop(k, None)
        (out_h / "report.json").write_text(json.dumps(rep))
        ru = J.judge(out_h, None, None, old_p50=1.0)
        check("R2 report without recorded status -> NOT JUDGED (cannot show there was no fallback)", ru.get("fallback", {}).get("state") == "unrecorded" and ru["latency"]["W_p95"]["result"] == "NOT JUDGED", str(ru.get("fallback")))


def r3_timeout_flag():
    import rv_diffuse_zeroshot as ZS

    check("R3 CLI --timeout-s defaults to 'default' (behaviour unchanged)", ZS.build_parser().parse_args(["--out", "x"]).timeout_s == "default")
    check("R3 CLI --timeout-s none / 12.5 parse", ZS.build_parser().parse_args(["--out", "x", "--timeout-s", "none"]).timeout_s == "none" and ZS.build_parser().parse_args(["--out", "x", "--timeout-s", "12.5"]).timeout_s == "12.5")
    check("R3 parse_timeout: default -> sentinel, none -> None, number -> float", ZS.parse_timeout("default") == "default" and ZS.parse_timeout("none") is None and ZS.parse_timeout("12.5") == 12.5)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        s0, s1, s2 = StatusPaint(), StatusPaint(), StatusPaint()
        r0, _ = _run(s0, [_frame()], td, "a")
        r1, _ = _run(s1, [_frame()], td, "b", timeout_s=None)
        r2, _ = _run(s2, [_frame()], td, "c", timeout_s=7.0)
        check("R3 default: timeout_s is not passed to the smoother (its own default stays)", s0.kw and all(k["timeout_s"] == "default" for k in s0.kw) and r0.get("timeout_s") == "default", str((s0.kw, r0.get("timeout_s"))))
        check("R3 none: smoother gets timeout_s=None and report.json says so", s1.kw and all(k["timeout_s"] is None for k in s1.kw) and r1.get("timeout_s") == "none", str((s1.kw, r1.get("timeout_s"))))
        check("R3 number: smoother gets timeout_s=7.0", s2.kw and all(k["timeout_s"] == 7.0 for k in s2.kw) and r2.get("timeout_s") == 7.0, str(s2.kw))


def r4_crop_verdict():
    import rv_diffuse_crop_verdict as CV

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        frames = [_frame(seed=s) for s in range(2)]

        def build(root, fb_b=None, fb_f=None, tmo=None):
            root.mkdir()
            for k, sm, ch in (("a1", Paint(), False), ("a2", Paint(), False), ("b1", StatusPaint(fb_b or (lambda i: None)), True), ("b2", StatusPaint(), True),
                              ("f", StatusPaint(fb_f or (lambda i: None)), False)):
                _rep, out = _run(sm, frames, td, f"{root.name}_{k}", crop_holes=ch, timeout_s=tmo)
                out.rename(root / k)

        build(td / "ok", tmo=None)
        res = CV.verdicts(td / "ok", expected_n=2)
        text = "\n".join(res["lines"])
        c1 = [l for l in res["lines"] if l.startswith("C1")]
        check("R4 C1 is labelled VACUOUS (never PASS)", bool(c1) and "VACUOUS" in c1[0] and "PASS" not in c1[0], str(c1))
        check("R4 healthy run: C2 is judged (PASS or MISS), not NOT JUDGED", res["C2"] in ("PASS", "MISS"), res["C2"])
        check("R4 output states the timeout setting of the runs", "timeout_s: none" in text, text[:300])
        build(td / "fb1", fb_b=lambda i: "timeout")
        r1 = CV.verdicts(td / "fb1", expected_n=2)
        check("R4 fallback in a crop run (b1): LAT1, W3 and C2 are NOT JUDGED", r1["LAT1"] == "NOT JUDGED" and r1["W3"] == "NOT JUDGED" and r1["C2"] == "NOT JUDGED", str({k: r1[k] for k in ("LAT1", "W3", "C2")}))
        build(td / "fb2", fb_f=lambda i: "exception")
        r2 = CV.verdicts(td / "fb2", expected_n=2)
        check("R4 fallback in the full-frame reference (f): C2 is NOT JUDGED (the Skeptic finding-4 case)", r2["C2"] == "NOT JUDGED" and r2["LAT1"] in ("PASS", "UNMET AC"), str({k: r2[k] for k in ("LAT1", "C2")}))
        check("R4 NOT JUDGED line names the fallback count", any("NOT JUDGED" in l and "fallback" in l.lower() for l in r2["lines"] if l.startswith("C2")), str([l for l in r2["lines"] if l.startswith("C2")]))
        build(td / "dflt", tmo="default")
        r3 = CV.verdicts(td / "dflt", expected_n=2)
        check("R4 default timeout setting is printed as default (10 s fallback active)", "timeout_s: default" in "\n".join(r3["lines"]))


def r5_v5_default_config():
    if not HAVE_TORCH:
        skip_check("R5", "torch not installed")
        return
    import rv_diffuse_zeroshot as ZS

    check("R5 run_zeroshot default is crop_holes=True and CLI default is on (V5 and the runner run the shipped config)",
          __import__("inspect").signature(ZS.run_zeroshot).parameters["crop_holes"].default is True and ZS.build_parser().parse_args(["--out", "x"]).crop_holes == "on")
    z = np.load(FIX / "val_layer2_r00018.npz")
    f = {k: z[k] for k in ("rv", "valid", "layer")}
    nohole = _frame(hole=(), seed=4)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rep, out = _run(Paint(), [f, nohole], td, "o", crop=512)
        names = sorted(p.stem for p in out.glob("*.npz"))
        nh = rep.get("frames_no_hole", {})
        check("R5 frames with no {0,2} px are counted and named; V5 is computed over the rest", nh.get("count") == 1 and nh.get("names") == [names[1]] and nh.get("v5_frames") == 1, str(nh))
        zz = np.load(out / f"{names[0]}.npz")
        hl = LK.hole_mask(layer=zz["layer"])
        v5 = HM.hole_changed(zz["out"], zz["rv"], hl)
        check("R5 V5 on the DEFAULT (crop on) config: >= 50 % of {0,2} px differ from rv (stand-in smoother; real-model V5 = judge HQ1)", hl.any() and v5 is not None and v5 >= 0.5 and rep["crop_modes"].get("crops", 0) + rep["crop_modes"].get("full", 0) >= 1, f"{v5}")


def r6_layer5_outside_crops():
    if not HAVE_TORCH:
        skip_check("R6", "torch not installed")
        return
    l5_in, l5_out = (80, 90, 120, 130), (400, 420, 400, 420)
    f = _frame(hole=((100, 110, 100, 110),), l5=(l5_in, l5_out), seed=5)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        rep, out = _run(StatusPaint(), [f], td, "o", crop=512)
        z = np.load(next(out.glob("*.npz")))
        plan = LK.crop_plan(LK.hole_mask(layer=f["layer"]))
        cov = np.zeros((512, 512), bool)
        for y0, y1, x0, x1 in plan["boxes"]:
            cov[y0:y1, x0:x1] = True
        l5 = f["layer"] == 5
        outside = l5 & ~cov
        inside = l5 & cov
        check("R6 setup: one layer-5 patch inside a crop, one outside every crop", plan["mode"] == "crops" and outside.sum() == 400 and inside.sum() == 100, f"{plan['mode']} out {outside.sum()} in {inside.sum()}")
        check("R6 layer-5 px outside every crop equal rv (diffusion changes only true holes: GVD 11:28 AM CT)", np.array_equal(z["out"][outside], f["rv"][outside]))
        check("R6 layer-5 px inside a crop are free (model may repaint them)", (z["out"][inside] != f["rv"][inside]).any())
        l5r = rep.get("layer5", {})
        check("R6 report.json gives the share of layer-5 px left at rv (outside every crop)", l5r.get("px") == 500 and l5r.get("outside_crops_px") == 400 and abs(l5r.get("outside_crops_frac", -1) - 0.8) < 1e-9
              and l5r.get("equal_rv_px", -1) >= 400, str(l5r))
        # crop off: nothing is outside the model's input
        rep_off, _ = _run(StatusPaint(), [f], td, "off", crop=512, crop_holes=False)
        check("R6 crop off: layer-5 outside-crops share is 0", rep_off.get("layer5", {}).get("outside_crops_px") == 0, str(rep_off.get("layer5")))


def r7_lock_module():
    import re

    doc = LK.__doc__
    check("R7 lock.py docstring: the 'crops:' line comes after the modes list and the removed-'low' note", doc.index("crops:") > doc.index('"low"') and doc.index("crops:") > doc.index("off  "), "")
    saved = LK.cv2
    LK.cv2 = None
    try:
        err = None
        try:
            LK.crop_plan(np.ones((64, 64), bool))
        except RuntimeError as e:
            err = str(e)
        except Exception as e:  # noqa: BLE001
            err = "WRONG " + type(e).__name__
    finally:
        LK.cv2 = saved
    check("R7 crop_plan without OpenCV raises a clear RuntimeError", bool(err) and not err.startswith("WRONG") and "OpenCV" in err, str(err))


def main() -> None:
    fns = (r1_status_recorded, r2_judge_not_judged, r3_timeout_flag, r4_crop_verdict, r5_v5_default_config, r6_layer5_outside_crops, r7_lock_module)
    for fn in fns:
        if not HAVE_TORCH and fn in (r1_status_recorded, r2_judge_not_judged, r3_timeout_flag, r4_crop_verdict):
            skip_check(fn.__name__, "torch not installed (run_zeroshot imports the model stack)")
            continue
        try:
            fn()
        except (Exception, SystemExit) as e:  # noqa: BLE001  a crash is a FAIL, printed
            import traceback

            traceback.print_exc()
            check(f"{fn.__name__} ran without raising {type(e).__name__}", False, str(e)[:200])
    nf = RES.count(False)
    print(f"test_rv_diffuse_crop_r4: {len(RES) - nf} passed, {nf} failed", flush=True)
    if nf:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
