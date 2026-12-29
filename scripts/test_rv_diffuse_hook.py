#!/usr/bin/env python3
"""Offline CPU checks for the RV smoother hook (gvd/rv_diffuse/hook.py + the --rv-smooth call site in scripts/rv_far_preview.py).

Spec: /workspace/shared-cache/handoffs/rv_diff_next_historian2.md; AC: docs/rv_diffuse_hook_prereg.md (committed first).
H1  flag OFF is byte-identical to the base (aaa1a13) render_tick: image + metrics, enhanced and plain; frozen golden md5 on Linux;
    explicit smoother=None == omitted; CLI '--rv-smooth off' frames == frames without the flag
H2  off: make_hook('off') is None; importing/constructing it never imports torch / diffusers / transformers
H3  smoother raises (loader or smooth) -> raw frame object back, ONE log line over 5 frames, no retries
H4  time budget: skip when elapsed+predicted > budget (injected clock), one retry every 30 skipped frames; elapsed alone over budget skips
H5  guard: garbage output still gets the valid-pixel low band (8x8 block-mean dev <= 1.0); a good output is returned untouched
H6  bad output (shape/dtype) or bad mask -> raw frame, logged once
H7  safety path: nothing under python/ imports gvd.rv_diffuse; branch does not touch rv_far_view.py / model.py / checkpoints.json
H9  CLI: defaults off / 1 / 0, steps outside 1..4 rejected, modes {off,sdxs,lcm}
C1  call site: hook runs on the final scene BEFORE ribbon/ego/HUD overlays; tri mask = observed->VALID, memory->MEMORY, else UNKNOWN;
    metrics get an rv_smooth entry only when the hook is on; world memory ingestion unchanged
"""
from __future__ import annotations

import ast
import functools
import hashlib
import contextlib
import io
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import tokenize
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

import gvd.rv_diffuse.hook as HK  # noqa: E402  (fails first: module does not exist yet)
from gvd.rv_diffuse import MEMORY, UNKNOWN, VALID  # noqa: E402
from gvd.rv_diffuse.consistency import block_deviation  # noqa: E402

import shutil as _shutil

REAL_GIT = _shutil.which("git")  # resolved at import, before any test puts a shim on PATH
BASE_SHA = "196e41201634c7c1cec65a8a1ae2d608189a070f"  # consolidated gvd/rv-diff-lora-main: origin/main this stack is merged onto (was aaa1a13, the pre-merge hook base)
GOLDEN = {  # md5 of render_tick RGB on the synthetic 8-cam clip, 320x180, ticks 3/4/5, measured at base aaa1a13 (Linux, venv312)
    ("plain", 3): "8eb882d9687445d2e5cd97405a62efba", ("plain", 4): "9d1ad966a2d5ebbb57c4c2602aa21a96",
    ("plain", 5): "b043e96317eff7020a43689103e9dcb1", ("enh", 3): "894c1526f8c10ecc734f4a0059b39f14",
    ("enh", 4): "b1e9b42d33ce5699b6a3c4c0df2f965d", ("enh", 5): "cd96d786fe3f040e784890d96046f752",
}
# The md5 above is a function of the cv2/numpy build too (cv2 5.0.0 vs 5.1.0 differ on these same renders), so each golden is tied to the env it was measured in.
# The env-independent flag-off proof is the in-process render vs the base source (git show BASE_SHA), which CI must be able to run (fetch-depth: 0).
GOLDEN_BY_ENV = {
    ("2.5.4", "5.0.0"): GOLDEN,  # box venv312
    ("2.5.5", "5.1.0"): {  # CI ubuntu-26.04 pip numpy 2.5.5 / opencv-python-headless 5.1.0.95: the HEAD render md5s from the failed run 49583742015 log, reproduced offline; equals the base only because the base comparison in the same run is byte-identical
        ("plain", 3): "dee50e33374a457ad38a1f925a98e242", ("plain", 4): "99e6f68813feebf1cdcb874f0304f06b",
        ("plain", 5): "d773c4893f92f041c181da72941a5da6", ("enh", 3): "aee90fabcf26b45a01bcc72382ec2b29",
        ("enh", 4): "74e8af194fa0c1d11ea9bffac0b8dd6a", ("enh", 5): "bf5b947e01163e113e286fd21619eee5",
    },
}
TIMING_KEYS = {"render_s", "peak_rss_mb", "box_load_1min", "wall_s"}
RES: list[bool] = []
GOLDEN_DRIFT: list[str] = []


def check(name: str, cond: bool, info: str = "") -> None:
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)
    RES.append(bool(cond))


# N12: the weights parent is the #429 squash commit on main, which first brought the weights modules to main (the pre-squash #362 commit
# afbccad is not an ancestor of main). Found from the weights branch only if that branch's merge-base descends from this pin,
# else from the pinned sha itself, else from origin/main.
WEIGHTS_PARENT_SHA = "fe4759b4b69726dfedcf360d046590b6be24d8fb"


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def _is_ci_pr_merge(par: list) -> bool:
    """True only when HEAD is demonstrably GitHub's pull_request merge commit: GITHUB_EVENT_NAME == pull_request, GITHUB_SHA == HEAD, and the event's PR head sha == the second parent.
    Anything unreadable or mismatching is "not proven", never trusted (F1)."""
    if os.environ.get("GITHUB_EVENT_NAME") != "pull_request" or os.environ.get("GITHUB_SHA") != par[0]:
        return False
    try:
        ev = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
        return ev["pull_request"]["head"]["sha"] == par[2]
    except (KeyError, OSError, ValueError, TypeError):
        return False


def weights_parent() -> tuple:
    """(sha, how) of the weights parent to diff H7 against, or (None, why) when it is genuinely unreachable."""
    mb = _git("merge-base", "HEAD", "origin/gvd/rv-diff-weights")
    if mb.returncode == 0 and mb.stdout.strip():
        base = mb.stdout.strip()
        # The old weights branch shares only pre-squash history with main; ignore that ancestor and use the pinned fallbacks.
        if _git("merge-base", "--is-ancestor", WEIGHTS_PARENT_SHA, base).returncode == 0:
            return base, "merge-base with origin/gvd/rv-diff-weights"
    # Merge HEAD (parents = [p1, p2]): which side is the base? Only two cases are provable; anything else falls through to the pinned sha (which can only be older, so it errs toward a false FAIL).
    par = _git("rev-list", "--parents", "-n", "1", "HEAD").stdout.split()
    if len(par) == 3:
        if _is_ci_pr_merge(par):  # GitHub's pull_request merge commit: p1 = PR base tip (may be newer than the pinned sha), p2 = the PR head
            if _git("merge-base", "--is-ancestor", WEIGHTS_PARENT_SHA, par[1]).returncode == 0:
                return par[1], f"first parent {par[1][:7]} of the CI pull_request merge commit (no usable weights branch merge-base; GITHUB_SHA == HEAD, event head == 2nd parent)"
        else:  # F1 / H16f: a local merge is not CI's. Its parents are the branch tip and main in EITHER order (git merge main on the branch, or the branch merged into main),
            # and after the merge is on origin/main BOTH parents are ancestors of origin/main, so "the parent on origin/main" cannot tell the sides apart.
            # The merge-base of the two parents is side-independent, but it is the point where the branch left the base ONLY if it is on main's history. F5: when the two parents share branch-owned history
            # (git pull merge of two writers of the same branch, --no-ff merge of a stacked branch) the merge-base is a commit the branch itself made, and diffing against it hides the branch's python/ changes.
            # So accept it only if it is also an ancestor of origin/main; otherwise fall to the pinned sha (which can only be older, so it errs toward a false FAIL).
            mbp = _git("merge-base", par[1], par[2]).stdout.strip()
            if (mbp and _git("merge-base", "--is-ancestor", WEIGHTS_PARENT_SHA, mbp).returncode == 0
                    and _git("merge-base", "--is-ancestor", mbp, "origin/main").returncode == 0):
                return mbp, f"merge-base {mbp[:7]} of the two parents of the local merge HEAD (no usable weights branch merge-base)"
    if _git("cat-file", "-e", WEIGHTS_PARENT_SHA + "^{commit}").returncode == 0 and _git("merge-base", "--is-ancestor", WEIGHTS_PARENT_SHA, "HEAD").returncode == 0:
        return WEIGHTS_PARENT_SHA, f"pinned sha {WEIGHTS_PARENT_SHA[:7]} (no usable weights branch merge-base)"
    if _git("merge-base", "--is-ancestor", WEIGHTS_PARENT_SHA, "origin/main").returncode == 0:
        mb2 = _git("merge-base", "HEAD", "origin/main")
        if mb2.returncode == 0 and mb2.stdout.strip():
            return mb2.stdout.strip(), "merge-base with origin/main (pinned sha is in main)"
    return None, "no usable weights branch merge-base, pinned sha not reachable, not in origin/main"


def require_live() -> bool:
    """CI sets GVD_REQUIRE_LIVE=1: a check that cannot run there is a failure, never a skip."""
    v = (os.environ.get("GVD_REQUIRE_LIVE") or "").strip().lower()
    return v not in ("", "0", "false", "no", "off")  # any other value ("2", "y", ...) means required


def cannot_run(name: str, reason: str, rec=None) -> None:
    """A check that cannot run on this host: SKIP locally, FAIL when GVD_REQUIRE_LIVE=1 (CI). rec(name, ok, info) defaults to check()."""
    if require_live():
        (rec or check)(f"{name}: REQUIRED under GVD_REQUIRE_LIVE=1 but cannot run", False, reason)
    elif rec is not None:
        rec(name, None, reason)  # a self-test probe: report to the caller, do not print a SKIP-CHECK line or touch the suite's skip log
    else:
        skip_check(name, reason)


def golden_verdict(results: dict, gold: dict, base_cmp: list, env: str, rec=None) -> None:
    """Golden md5 is keyed on numpy/cv2 version strings only (not CPU/BLAS). The proof is the in-process base comparison: when it RAN on all 6 renders, the golden is
    reported (PASS, or INFO when it differs) and never decides; when the base comparison did not run, the golden is a strict pass/fail check."""
    rec = rec or check
    diff = {k: v for k, v in results.items() if gold.get(k) != v}
    if len(base_cmp) == 6:
        if diff and rec is None:  # only the real H1 check, not the H13f self-test probe
            GOLDEN_DRIFT.append(str(diff))
        print(("PASS " if not diff else "INFO GOLDEN DRIFT ") + f"H1 frozen golden md5 (6 renders, {env}; base comparison ran, so reported only)" + ("" if not diff else f" differs: {diff}"), flush=True)
        if not diff:
            RES.append(True)
        return
    rec(f"H1 frozen golden md5 (6 renders, {env}; base comparison did not run, strict)", results == gold, str(diff))


def golden_for(np_ver: str, cv_ver: str):
    """The frozen golden md5 table measured in exactly this numpy/cv2 build, or None when this env has none (then the in-process base comparison is the proof)."""
    return GOLDEN_BY_ENV.get((np_ver, cv_ver))


class Log:
    def __init__(self):
        self.lines: list[str] = []

    def __call__(self, s: str) -> None:
        self.lines.append(s)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class Fake:
    """smooth(rv, tri, steps) stand-in. mode: 'copy' | 'garbage' | 'raise' | 'badshape' | 'baddtype'; cost advances the injected clock."""

    def __init__(self, mode="copy", clock: Clock | None = None, cost=0.0):
        self.mode, self.clock, self.cost, self.calls, self.last_steps = mode, clock, cost, 0, None

    def smooth(self, rv, tri, steps=1):
        self.calls += 1
        self.last_steps = steps
        if self.clock is not None:
            self.clock.t += self.cost
        if self.mode == "raise":
            raise RuntimeError("boom")
        if self.mode == "garbage":
            return np.random.default_rng(1).integers(0, 256, rv.shape, dtype=np.uint8)
        if self.mode == "badshape":
            return rv[:-1]
        if self.mode == "baddtype":
            return rv.astype(np.float32)
        if self.mode == "paint":
            return np.full_like(rv, (50, 60, 70))
        return rv.copy()


def frame(seed=0, h=48, w=64):
    rng = np.random.default_rng(seed)
    rv = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    tri = np.full((h, w), VALID, np.uint8)
    tri[:8] = UNKNOWN
    tri[8:16] = MEMORY
    return rv, tri


def hook(fake_or_exc, **kw):
    log = Log()
    clock = kw.pop("clock", None) or Clock()
    h = HK.SmoothHook("sdxs", loader=(fake_or_exc if callable(fake_or_exc) else (lambda: fake_or_exc)), log=log, clock=clock, **kw)
    return h, log, clock


def h3_failures():
    rv, tri = frame()

    def bad_loader():
        raise FileNotFoundError("weights incomplete")

    h, log, _ = hook(bad_loader)
    outs = [h.apply(rv, tri, lock=(tri != UNKNOWN)) for _ in range(5)]
    check("H3 loader failure: raw object returned every frame", all(o is rv for o in outs))
    check("H3 loader failure: exactly one log line", len(log.lines) == 1 and "weights incomplete" in log.lines[0], str(log.lines))
    fk = Fake("raise")
    h, log, _ = hook(fk)
    outs = [h.apply(rv, tri, lock=(tri != UNKNOWN)) for _ in range(5)]
    check("H3 smooth raises: raw object returned every frame", all(o is rv for o in outs))
    check("H3 smooth raises: one log line, no retries", len(log.lines) == 1 and fk.calls == 1, f"{len(log.lines)} lines, {fk.calls} calls")
    check("H3 stats say failed", h.stats["failed"] is True and h.stats["applied"] == 0)
    h, log, _ = hook(Fake("copy"))
    h._fail("a")
    h._fail("b")
    check("H3 _fail itself logs once however often it is called", len(log.lines) == 1)
    # M3 (Skeptic): a failed hook with a budget is reported as failed, never as a budget skip, and never touches the loader/smoother again
    n_load = []

    def counting_bad_loader():
        n_load.append(1)
        raise FileNotFoundError("nope")

    clock = Clock()
    h, log, _ = hook(counting_bad_loader, budget_s=0.05, clock=clock)
    outs = [h.apply(rv, tri, elapsed_s=0.0, lock=(tri != UNKNOWN))] + [h.apply(rv, tri, elapsed_s=0.2, lock=(tri != UNKNOWN)) for _ in range(4)]
    check("H3/M3 failed hook + budget: status failed, skipped_budget stays 0, raw frames", h.last == {"status": "failed"} and h.stats["skipped_budget"] == 0
          and all(o is rv for o in outs) and h.stats["failed"] is True, f"{h.last} {h.stats}")
    h.warm()
    h.warm()
    check("H3/M3 loader called once in total (apply x5, warm x2 after the failure)", len(n_load) == 1, str(n_load))
    h2, _, _ = hook(Fake("raise"), budget_s=0.05, clock=clock)
    h2.apply(rv, tri, lock=(tri != UNKNOWN))
    h2.apply(rv, tri, elapsed_s=9.0, lock=(tri != UNKNOWN))
    check("H3/M3 smooth() failure then over-budget frame: still failed, not skipped_budget", h2.last == {"status": "failed"} and h2.stats["skipped_budget"] == 0, str(h2.stats))


def h4_budget():
    rv, tri = frame()
    clock = Clock()
    fk = Fake("copy", clock, cost=0.2)
    h, log, _ = hook(fk, budget_s=0.05, clock=clock)
    outs = [h.apply(rv, tri, lock=(tri != UNKNOWN)) for _ in range(70)]
    check("H4 first frame smoothed (no history)", outs[0] is not rv and fk.calls >= 1)
    check("H4 slow smoother: calls at frames 0, 31, 62 only", fk.calls == 3, f"calls {fk.calls}")
    check("H4 skipped frames return the raw object", sum(o is rv for o in outs) == 67, str(sum(o is rv for o in outs)))
    check("H4 stats count skips", h.stats["skipped_budget"] == 67 and h.stats["applied"] == 3, str(h.stats))
    fk2 = Fake("copy", clock, cost=0.001)
    h2, _, _ = hook(fk2, budget_s=0.05, clock=clock)
    o = [h2.apply(rv, tri, lock=(tri != UNKNOWN)) for _ in range(5)]
    check("H4 fast smoother under budget runs every frame", fk2.calls == 5 and all(x is not rv for x in o))
    fk3 = Fake("copy", clock, cost=0.001)
    h3, _, _ = hook(fk3, budget_s=0.05, clock=clock)
    check("H4 elapsed alone over budget skips (no smoother call)", h3.apply(rv, tri, elapsed_s=0.06, lock=(tri != UNKNOWN)) is rv and fk3.calls == 0)
    fk4 = Fake("copy", clock, cost=0.03)
    h4, _, _ = hook(fk4, budget_s=0.05, clock=clock)
    h4.apply(rv, tri, elapsed_s=0.0, lock=(tri != UNKNOWN))
    check("H4 predicted 0.03 + elapsed 0.03 > 0.05 skips", h4.apply(rv, tri, elapsed_s=0.03, lock=(tri != UNKNOWN)) is rv and fk4.calls == 1)
    check("H4 predicted 0.03 + elapsed 0.01 <= 0.05 runs", h4.apply(rv, tri, elapsed_s=0.01, lock=(tri != UNKNOWN)) is not rv and fk4.calls == 2)
    hn, _, _ = hook(Fake("copy", clock, cost=5.0), budget_s=0.0, clock=clock)
    check("H4 budget 0 means no budget", all(hn.apply(rv, tri, elapsed_s=99.0, lock=(tri != UNKNOWN)) is not rv for _ in range(3)))


def h5_guard():
    rv, tri = frame(3, 64, 64)
    vm = tri == VALID
    h, log, _ = hook(Fake("garbage"))
    out = h.apply(rv, tri, lock=(tri != UNKNOWN))
    dev = block_deviation(out, rv, vm)
    lk = tri != UNKNOWN
    check("H5 garbage output: every LOCKED px (lock mask) restored bit-exact, free px keep the model output (the old VALID low-band guard no longer exists)",
          out is not rv and np.array_equal(out[lk], rv[lk]) and not np.array_equal(out[~lk], rv[~lk]) and dev <= 1.0, f"dev {dev:.3f}")
    raw_dev = block_deviation(Fake("garbage").smooth(rv, tri), rv, vm)
    check("H5 the garbage really was off (dev > 20 before the guard)", raw_dev > 20, f"{raw_dev:.1f}")
    hg, _, _ = hook(Fake("copy"))
    out2 = hg.apply(rv, tri, lock=(tri != UNKNOWN))
    check("H5 a good output is returned untouched", np.array_equal(out2, rv) and hg.stats["guard_applied"] == 0)
    check("H5 garbage counted as guarded", h.stats["guard_applied"] == 1)
    hp, _, _ = hook(Fake("copy"), steps=3)
    hp.apply(rv, tri, lock=(tri != UNKNOWN))
    check("H5 steps passed through to smooth()", hp._smoother.last_steps == 3)


def h5b_lock():
    from gvd.rv_diffuse.lock import drawn_mask

    rv, tri = frame(4, 64, 64)
    lock = np.zeros(tri.shape, bool)
    lock[30:50, 10:40] = True
    lock[2:6, 5:30] = True  # rows 0:8 are UNKNOWN in the tri-state (fills): still drawn when the caller's mask says so
    h2, _, _ = hook(Fake("garbage"))
    out2 = h2.apply(rv, tri, lock=lock)
    check("H5b the caller's drawn mask is honoured exactly (incl. tri-UNKNOWN fill px; a VALID px outside it is the model's)",
          np.array_equal(out2[lock], rv[lock]) and not np.array_equal(out2[0:2, 40:60], rv[0:2, 40:60]))  # amendment 8: probe moved from rows 40:60 (outside every hole crop, now raw by design) to rows 0:2 = unlocked true holes inside the crop
    h3, log3, _ = hook(Fake("copy"))
    check("H5b lock of the wrong dtype -> raw + one log line", h3.apply(rv, tri, lock=lock.astype(np.uint8)) is rv and len(log3.lines) == 1)
    h4, log4, _ = hook(Fake("copy"))
    check("H5b lock of the wrong shape -> raw + one log line", h4.apply(rv, tri, lock=lock[:-1]) is rv and len(log4.lines) == 1)
    h5, log5, _ = hook(Fake("copy"))
    check("H5b MISSING lock -> raw + one log line (no silent tri != UNKNOWN default)", h5.apply(rv, tri) is rv and len(log5.lines) == 1 and h5.stats["failed"])
    for name, bad in (("(W,)", np.ones(64, bool)), ("(H,1)", np.ones((64, 1), bool))):
        hb, logb, _ = hook(Fake("copy"))
        check(f"H5b broadcastable lock {name} -> raw + one log line", hb.apply(rv, tri, lock=bad) is rv and len(logb.lines) == 1)
    try:
        HK.SmoothHook("sdxs", lock_mode="off")
        gone = False
    except TypeError:
        gone = True
    check("H5b the removed lock_mode argument is refused", gone)
    v = np.array([[0, 1], [2, 0]], np.uint8)
    check("H5b drawn_mask(valid) fallback == valid > 0 (the second definition lock_mask is gone)", not hasattr(__import__("gvd.rv_diffuse.lock", fromlist=["x"]), "lock_mask") and drawn_mask(valid=v).tolist() == [[False, True], [True, False]])
    lay = {k: np.zeros((4, 4), bool) for k in ("observed", "hole", "memory", "sky", "shadow")}
    lay["observed"][0, 0] = lay["hole"][1, 1] = lay["memory"][2, 2] = lay["sky"][3, 3] = lay["shadow"][0, 3] = True
    check("H5b drawn_mask(layers) = observed|memory|sky (locked {1,3,4}; hole fill and shadow stay free, GVD ruling)", drawn_mask(layers=lay).tolist() == [[True, False, False, False], [False, False, False, False], [False, False, True, False], [False, False, False, True]])


def h5c_real_output():
    """REAL saved SDXS output (tests/fixtures/rv_diffuse, aaa1a13 zero-shot) replayed through the hook: drawn px must come back exact (V1/V2/V4/V5)."""
    from gvd.rv_diffuse import lockmetrics as LM
    from gvd.rv_diffuse.data import tri_from_pair

    class Replay:
        def __init__(self, out):
            self.out = out

        def smooth(self, rv, tri, steps=1):
            return self.out.copy()

    for tag in ("r00076", "r00092", "r00168"):
        z = np.load(ROOT / "tests" / "fixtures" / "rv_diffuse" / f"zeroshot_old_{tag}.npz", allow_pickle=False)
        rv, valid, layer, old = z["rv"], z["valid"], z["layer"], z["out_old"]
        tri = tri_from_pair({"rv": rv, "valid": valid, "layer": layer})
        L = np.isin(layer, (1, 3, 4))  # locked set {1,3,4} (GVD ruling)
        h_new, _, _ = hook(Replay(old))
        new = h_new.apply(rv, tri, lock=L)
        rn = LM.report(new, rv, L)
        check(f"H5c {tag}: REAL model output through the hook (lock hard): V1+V2+V4+V5", LM.meets_v1(rn) and LM.meets_v2(rn) and rn["exact"] and rn["hole_changed"] >= LM.BAR_HOLE, str({k: round(float(v), 3) for k, v in rn.items()}))
        ro = LM.report(old, rv, L)
        check(f"H5c {tag}: the saved UNFIXED model output itself violates V1 (counterexample)", not LM.meets_v1(ro) and ro["lowpass_mad"] > 5.0, str({k: round(float(v), 3) for k, v in ro.items()}))


def h6_bad_inputs():
    rv, tri = frame()
    for mode in ("badshape", "baddtype"):
        h, log, _ = hook(Fake(mode))
        outs = [h.apply(rv, tri, lock=(tri != UNKNOWN)) for _ in range(3)]
        check(f"H6 {mode}: raw frame, one log line", all(o is rv for o in outs) and len(log.lines) == 1, str(log.lines))
    h, log, _ = hook(Fake("copy"))
    check("H6 mask shape mismatch -> raw + logged", h.apply(rv, tri[:-1]) is rv and len(log.lines) == 1)
    h, log, _ = hook(Fake("copy"))
    bad = tri.copy()
    bad[0, 0] = 7
    check("H6 mask value 7 -> raw + logged", h.apply(rv, bad, lock=(tri != 0)) is rv and len(log.lines) == 1)
    check("H6 mask value 7 is refused by the explicit input validation ('bad input'), not by a later exception", len(log.lines) == 1 and "bad input" in log.lines[0], str(log.lines))
    h, log, _ = hook(Fake("copy"))
    check("H6 non-uint8 rv -> raw + logged", h.apply(rv.astype(np.float32), tri, lock=(tri != UNKNOWN)).dtype == np.float32 and len(log.lines) == 1)


def h2_lazy_off():
    code = ("import sys; import gvd.rv_diffuse.hook as h; assert h.make_hook('off') is None; "
            "x = h.SmoothHook('off'); import numpy as np; "
            "bad = [m for m in ('torch','diffusers','transformers') if m in sys.modules]; "
            "print('BAD', bad) if bad else print('CLEAN')")
    cp = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
    check("H2 off: no torch/diffusers/transformers import, make_hook('off') is None", cp.stdout.strip() == "CLEAN", (cp.stdout + cp.stderr)[-300:])
    check("H2 unknown mode rejected", _raises(lambda: HK.make_hook("dream")))
    check("H2 steps 0 / 5 rejected", _raises(lambda: HK.make_hook("sdxs", steps=0, loader=lambda: Fake())) and _raises(lambda: HK.make_hook("sdxs", steps=5, loader=lambda: Fake())))
    seen = {}

    def loader_spy(name, root):
        seen["a"] = (name, root)
        return Fake()

    for mode, ck in (("sdxs", "sdxs-512-dreamshaper"), ("lcm", "sd15-inpaint-lcm")):
        h = HK.make_hook(mode, weights_root="/x/y", checkpoint_loader=loader_spy)
        h.warm()
        check(f"H2 mode {mode} -> checkpoint {ck}, weights root passed", seen.get("a") == (ck, "/x/y"), str(seen))


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def _main_base_from_history() -> str | None:
    """Newest common ancestor with origin/main when the git merge-base command fails but both histories are still readable."""
    main = _git("rev-list", "origin/main")
    head = _git("rev-list", "--topo-order", "HEAD")
    if main.returncode != 0 or head.returncode != 0:
        return None
    on_main = set(main.stdout.split())
    # Every child precedes its parents in topological order, so the first shared commit is a best common ancestor.
    return next((c for c in head.stdout.split() if c in on_main), None)


_H7_UNKNOWN = object()
_H7_TOKENS = ("rv_diffuse", "smoothhook", "gvd.rv_")
# Top-level modules imported by guarded files and their helpers. Adding a module requires a reviewed change.
_H7_IMPORT_ALLOWLIST = frozenset({
    "__future__", "argparse", "atexit", "beamngpy", "bettercam", "collections", "copy", "ctypes",
    "cv2", "dataclasses", "decimal", "enum", "errno", "foxglove", "functools", "gzip",
    "hashlib", "heapq", "importlib", "inspect", "io", "json", "logging", "math",
    "mss", "numbers", "numpy", "onnx", "onnxruntime", "os", "pathlib", "platform",
    "psutil", "python", "queue", "random", "re", "resource", "shutil", "signal",
    "socket", "struct", "subprocess", "sys", "tempfile", "tensorrt", "threading", "time",
    "tkinter", "torch", "torchvision", "typing", "ultralytics", "warnings", "weakref", "win32gui",
    "yaml", "zipfile", "zlib",
})

_H7_GUARDED_FILES = {
    "python/run_vision.py", "python/rv_far_view.py", "python/viz/rv_far_view.py",
    "python/control/actuate.py", "python/control/engage_io.py", "python/runtime/frame_gate.py",
    "python/runtime/conf_gate.py", "python/runtime/shadow.py", "python/collect/tech_watchdog.py",
    "python/control/launch_guard.py", "python/control/override.py",
}
# Same safety-root names as scripts/test_rv_safety_isolation.py.
_H7_SAFETY_KEYS = ("heartbeat", "aeb", "engage", "actuat", "supervis", "deadman", "watchdog")


def _h7_guarded(path: str) -> bool:
    p = path.casefold()
    name = p.rsplit("/", 1)[-1]
    return p in _H7_GUARDED_FILES or (p.startswith("python/") and not name.startswith("test_")
                                     and any(k in name for k in _H7_SAFETY_KEYS))


def _h7_forbidden(value) -> bool:
    if isinstance(value, (bytes, bytearray)):
        value = bytes(value).decode("utf-8", "replace")
    if not isinstance(value, str):
        return False
    v = value.casefold()
    return any(t in v for t in _H7_TOKENS)


def _h7_inert_identifier(name: str) -> bool:
    """A local name such as rv_diffuse_enabled is not a reference to the diffusion module."""
    v = name.casefold()
    return (v != "rv_diffuse" and v.isidentifier() and "rv_diffuse" in v
            and "smoothhook" not in v and "gvd.rv_" not in v)


def _h7_docs(tree) -> set[int]:
    return {id(n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)}


def _h7_content_lines(data: bytes):
    """Return a parser mapping added line numbers to executable content; None means scan raw text."""
    try:
        tree = ast.parse(data)
        text = data.decode("utf-8-sig")
        lines = text.splitlines()  # AST line numbers also break on CR-only files
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (SyntaxError, ValueError, UnicodeError, tokenize.TokenError, IndentationError, RecursionError):
        return None

    docs = _h7_docs(tree)
    masked = [list(line) for line in lines]

    def mask(start, end):
        for row in range(start[0], end[0] + 1):
            if 1 <= row <= len(masked):
                line = masked[row - 1]
                left = start[1] if row == start[0] else 0
                right = end[1] if row == end[0] else len(line)
                for col in range(left, min(right, len(line))):
                    line[col] = " "

    def char_col(row, byte_col):
        return len(lines[row - 1].encode("utf-8")[:byte_col].decode("utf-8", "ignore"))

    # Strings that supply a loader or an import remain part of the line-level content check.
    loader_strings = set()
    load_names = {"import_module", "__import__", "spec_from_file_location", "run_module", "run_path",
                  "exec", "eval", "compile", "find_spec", "resolve_name", "locate", "exec_module",
                  "SourceFileLoader", "load_module", "get_loader", "insert", "append", "extend"}
    bindings = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name in load_names:
                    load_names.add(a.asname or a.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                for nt in ast.walk(t):
                    if isinstance(nt, ast.Name):
                        bindings.setdefault(nt.id, []).append(n.value)

    def collect(n, seen):
        for part in ast.walk(n):
            if isinstance(part, ast.Constant) and isinstance(part.value, (str, bytes)):
                loader_strings.add(id(part))
            elif isinstance(part, ast.Name) and part.id not in seen:
                seen.add(part.id)
                for value in bindings.get(part.id, []):
                    collect(value, seen)

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in load_names or isinstance(f, (ast.Call, ast.Subscript)) or "sys.path" in ast.unparse(f):
                for a in list(n.args) + [k.value for k in n.keywords]:
                    collect(a, set())

    inert_strings = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Constant) or not isinstance(n.value, (str, bytes)):
            continue
        start = (n.lineno, char_col(n.lineno, n.col_offset))
        end = (n.end_lineno, char_col(n.end_lineno, n.end_col_offset))
        if id(n) in docs:
            mask(start, end)
        elif id(n) not in loader_strings:
            value = n.value.decode("utf-8", "replace") if isinstance(n.value, bytes) else n.value
            v = value.casefold()
            if "gvd.rv_" in v and "rv_diffuse" not in v and "smoothhook" not in v:
                inert_strings.append((start, end))
    for start, end in inert_strings:
        mask(start, end)

    # Import names are the module itself; every other identifier is only a local name.
    import_lines = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            import_lines.update(range(n.lineno, n.end_lineno + 1))
    for t in tokens:
        if t.type == tokenize.COMMENT:
            mask(t.start, t.end)
        elif t.type == tokenize.NAME and _h7_inert_identifier(t.string) and t.start[0] not in import_lines:
            mask(t.start, t.end)
    return ["".join(line) for line in masked]


def _h7_gvd_module(value) -> bool:
    if not isinstance(value, str):
        return False
    v = value.casefold()
    return v == "gvd" or v.startswith("gvd.") or _h7_forbidden(v)


def _h7_ast_findings(data: bytes, guarded: bool, depth: int = 0) -> list[tuple[str, str, int]]:
    """Static findings (kind, value, line). Never executes the inspected source."""
    try:
        tree = ast.parse(data)
    except (SyntaxError, ValueError):
        return []  # The raw added-line scanner still checks files that cannot be parsed.
    _H7_SHADOWABLE = ("exec", "eval", "compile", "__import__", "getattr")
    U = _H7_UNKNOWN
    nodes = list(ast.walk(tree))
    bindings: dict[str, list] = {}
    stores: dict[str, int] = {}

    def stored(name):
        stores[name] = stores.get(name, 0) + 1

    assignments = []
    for n in nodes:
        if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            stored(n.id)
        elif isinstance(n, ast.arg):
            stored(n.arg)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stored(n.name)
        elif isinstance(n, ast.alias):
            stored(n.asname or n.name.split(".")[0])
        if isinstance(n, ast.Assign):
            assignments.extend((t.id, n.value) for t in n.targets if isinstance(t, ast.Name))
        elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and isinstance(n.target, ast.Name) and n.value is not None:
            assignments.append((n.target.id, n.value))
    for name, value in assignments:
        bindings.setdefault(name, []).append(value)

    aliases: dict[str, set[str]] = {}
    for n in nodes:
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.asname:
                    aliases.setdefault(a.asname, set()).add(a.name)
                else:
                    first = a.name.split(".")[0]
                    aliases.setdefault(first, set()).add(first)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            for a in n.names:
                aliases.setdefault(a.asname or a.name, set()).add(n.module + "." + a.name)

    def arg(call, index, keyword, optional=False):
        for i, a in enumerate(call.args):
            if isinstance(a, ast.Starred):
                return None if not optional else U
            if i == index:
                return a
        for k in call.keywords:
            if k.arg == keyword:
                return k.value
        if any(k.arg is None for k in call.keywords):
            return U
        return None if optional else U

    def fold(n, seen=frozenset()):
        if n is None or n is U or len(seen) > 80:
            return U
        try:
            if isinstance(n, ast.Constant):
                return n.value
            if isinstance(n, ast.Name):
                values = bindings.get(n.id, [])
                if n.id not in seen and len(values) == 1 and stores.get(n.id) == 1:
                    return fold(values[0], seen | {n.id})
                return U
            if isinstance(n, (ast.List, ast.Tuple)):
                values = [fold(x, seen) for x in n.elts]
                if any(v is U for v in values):
                    return U
                return values if isinstance(n, ast.List) else tuple(values)
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
                v = fold(n.operand, seen)
                if type(v) is int:
                    return -v if isinstance(n.op, ast.USub) else v
            if isinstance(n, ast.BinOp):
                a, b = fold(n.left, seen), fold(n.right, seen)
                if a is U or b is U:
                    return U
                if isinstance(n.op, ast.Add) and type(a) is type(b) and isinstance(a, (str, bytes)):
                    return a + b
                if isinstance(n.op, ast.Mod) and isinstance(a, (str, bytes)):
                    return a % b
                return U
            if isinstance(n, ast.JoinedStr):
                parts = []
                for part in n.values:
                    if isinstance(part, ast.FormattedValue):
                        v = fold(part.value, seen)
                        spec = fold(part.format_spec, seen) if part.format_spec is not None else ""
                        if v is U or not isinstance(spec, str):
                            return U
                        if part.conversion == ord("r"):
                            v = repr(v)
                        elif part.conversion == ord("a"):
                            v = ascii(v)
                        elif part.conversion == ord("s"):
                            v = str(v)
                        parts.append(format(v, spec))
                    else:
                        v = fold(part, seen)
                        if not isinstance(v, str):
                            return U
                        parts.append(v)
                return "".join(parts)
            if isinstance(n, ast.Subscript):
                v = fold(n.value, seen)
                if not isinstance(v, (str, bytes, list, tuple)):
                    return U
                if isinstance(n.slice, ast.Slice):
                    bounds = [None if x is None else fold(x, seen) for x in (n.slice.lower, n.slice.upper, n.slice.step)]
                    return v[slice(*bounds)]
                return v[fold(n.slice, seen)]
            if isinstance(n, ast.Call):
                a = [fold(x, seen) for x in n.args]
                kw = {k.arg: fold(k.value, seen) for k in n.keywords}
                if None in kw or any(isinstance(x, ast.Starred) for x in n.args) or any(v is U for v in a + list(kw.values())):
                    return U
                if isinstance(n.func, ast.Name) and n.func.id == "chr" and len(a) == 1 and not kw:
                    return chr(a[0])
                if isinstance(n.func, ast.Name) and n.func.id in ("str", "bytes") and len(a) == 1 and not kw and isinstance(a[0], (str, int)):
                    return str(a[0]) if n.func.id == "str" else U
                fn = {x for x in symbols(n.func)}
                fn |= {x[len("builtins."):] for x in fn if x.startswith("builtins.")}
                if fn & {"codecs.decode", "codecs.encode"} and len(a) in (1, 2):
                    import codecs
                    encoding = a[1] if len(a) == 2 else kw.get("encoding", "utf-8")
                    if len(a) == 2 and kw:
                        return U
                    if set(kw) - {"encoding", "errors"}:
                        return U
                    func = codecs.decode if "codecs.decode" in fn else codecs.encode
                    return func(a[0], encoding, kw.get("errors", "strict"))
                if fn & {"base64.b64decode", "base64.urlsafe_b64decode", "base64.standard_b64decode"} and len(a) == 1 and not kw:
                    import base64
                    decode = base64.urlsafe_b64decode if "base64.urlsafe_b64decode" in fn else base64.b64decode
                    return decode(a[0])
                if "str.maketrans" in fn and 1 <= len(a) <= 3 and not kw:
                    return str.maketrans(*a)
                if isinstance(n.func, ast.Attribute):
                    method = n.func.attr
                    if method == "fromhex" and isinstance(n.func.value, ast.Name) and n.func.value.id == "bytes" and len(a) == 1 and not kw:
                        return bytes.fromhex(a[0])
                    obj = fold(n.func.value, seen)
                    if isinstance(obj, str):
                        if method == "join" and len(a) == 1 and not kw and isinstance(a[0], (list, tuple)):
                            return obj.join(a[0])
                        if method == "format":
                            return obj.format(*a, **kw)
                        if method == "translate" and len(a) == 1 and not kw and isinstance(a[0], (dict, str)):
                            return obj.translate(a[0])
                        if method in ("lower", "upper", "casefold", "encode", "replace", "strip", "lstrip", "rstrip"):
                            return getattr(obj, method)(*a, **kw)
                    if isinstance(obj, bytes):
                        if method == "join" and len(a) == 1 and not kw and isinstance(a[0], (list, tuple)):
                            return obj.join(a[0])
                        if method == "decode":
                            return obj.decode(*a, **kw)
        except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, LookupError):
            return U
        return U

    def symbols(n) -> set[str]:
        if isinstance(n, ast.Name):
            return {"builtins" if x == "__builtins__" else x for x in aliases.get(n.id, {n.id})}
        if isinstance(n, ast.Attribute):
            return {x + "." + n.attr for x in symbols(n.value)}
        if isinstance(n, ast.Subscript):
            v = fold(n.slice)
            if not isinstance(v, str):
                return set()
            out = set()
            for x in symbols(n.value):
                if x == "sys.modules":
                    out.add("builtins" if v == "__builtins__" else v)
                elif x == "@globals":
                    out.add(v if v != "__builtins__" else "builtins")
                    if v in aliases:
                        out.update(aliases[v])
                elif x == "@dict:builtins" or (x == "builtins" and isinstance(n.value, ast.Name) and n.value.id == "__builtins__"):
                    out.add("builtins." + v)
                elif x.startswith("@dict:"):
                    out.add(x[len("@dict:"):] + "." + v)
            return out
        if isinstance(n, ast.Call):
            fs = symbols(n.func)
            out = set()
            loader_calls = {x for x in fs if x in ("__import__", "builtins.__import__", "importlib.import_module",
                                                    "import_module", "__builtins__.import_module")
                            or x in ("importlib.__import__",)}
            if loader_calls:
                module_arg = arg(n, 0, "name")
                loaded = fold(module_arg)
                if isinstance(loaded, bytes):
                    loaded = loaded.decode("utf-8", "replace")
                if isinstance(loaded, str) and loaded and not loaded.startswith("."):
                    out.add(loaded)

            def first():
                return fold(n.args[0]) if n.args else U

            def setter(values):
                out.update("builtins" if x == "__builtins__" else x for x in values)

            for f in fs:
                if f in ("getattr", "builtins.getattr") and n.args:
                    attr = fold(arg(n, 1, "name"))
                    if isinstance(attr, str):
                        out.update(x + "." + attr for x in symbols(n.args[0]))
                elif f in ("sys.modules.get", "sys.modules.__getitem__"):
                    v = fold(arg(n, 0, "key"))
                    if isinstance(v, str):
                        setter({v})
                elif f in ("globals", "locals", "builtins.globals", "builtins.locals") and not n.args:
                    out.add("@globals")
                elif f in ("vars", "builtins.vars"):
                    if n.args:
                        out.update("@dict:" + x for x in symbols(n.args[0]))
                    else:
                        out.add("@globals")
                elif f.endswith(".__getattribute__"):
                    v = first()
                    if isinstance(v, str):
                        out.add(f[:-len(".__getattribute__")] + "." + v)
                elif f in ("@globals.get", "@globals.__getitem__"):
                    v = first()
                    if isinstance(v, str):
                        setter({v})
                        out.update(aliases.get(v, set()))
                elif f.startswith("@dict:") and f.endswith((".get", ".__getitem__")):
                    v = first()
                    if isinstance(v, str):
                        out.add(f[len("@dict:"):].rsplit(".", 1)[0] + "." + v)
            # Module dictionaries accessed as module.__dict__['name'].
            return out
        return set()

    # Aliases are propagated across assignments; attribute dictionaries are normalized below.
    original_symbols = symbols

    def symbols(n) -> set[str]:
        out = original_symbols(n)
        normalized = set()
        for x in out:
            if x.endswith(".__dict__"):
                normalized.add(x)
                normalized.add("@dict:" + x[:-len(".__dict__")])
            else:
                normalized.add(x)
        return normalized

    for _ in range(len(assignments) + 1):
        changed = False
        for name, value in assignments:
            if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)) or (
                isinstance(value, ast.Call) and symbols(value)
            ):
                new = set(aliases.get(name, set())) | symbols(value)
                if name in _H7_SHADOWABLE:
                    # A rebinding only hides the builtin where that binding is in effect; shadowed() decides.
                    new.add(name)
                if new != aliases.get(name, set()):
                    aliases[name] = new
                    changed = True
        if not changed:
            break

    # Imports can also rebind a builtin; only shadowed() may exempt a function-local use.
    for name in ("exec", "eval", "compile", "__import__"):
        if name in aliases:
            aliases[name].add(name)

    findings: list[tuple[str, str, int]] = []
    docs = _h7_docs(tree)

    def add(kind, n, value):
        findings.append((kind, str(value), getattr(n, "lineno", 0)))

    def canonical(n):
        return {s[len("builtins."):] if s.startswith("builtins.") else s for s in symbols(n)}

    loaders = {
        "import_module": ((0, "name"),),
        "__import__": ((0, "name"),),
        "spec_from_file_location": ((0, "name"), (1, "location")),
        "run_module": ((0, "mod_name"),),
        "run_path": ((0, "path_name"),),
        "exec": ((0, "object"),),
        "eval": ((0, "source"),),
        "compile": ((0, "source"),),
        "find_spec": ((0, "name"),),
        "resolve_name": ((0, "name"),),
        "locate": ((0, "path"),),
        "get_loader": ((0, "module_or_name"),),
        "get_data": ((0, "package"),),
        "SourceFileLoader": ((0, "fullname"), (1, "path")),
        "SourcelessFileLoader": ((0, "fullname"), (1, "path")),
        "runpy": ((0, "mod_name"),),
        "zipimporter": ((0, "archivepath"),),
        "load_module": ((0, "fullname"),),
        "load_dynamic": ((0, "name"), (1, "path")),
        "imp_find_module": ((0, "name"),),
    }

    extra_loaders = {
        "importlib.util.find_spec": "find_spec",
        "importlib.machinery.PathFinder.find_spec": "find_spec",
        "pkgutil.resolve_name": "resolve_name",
        "pkgutil.get_loader": "get_loader",
        "pkgutil.get_data": "get_data",
        "pydoc.locate": "locate",
        "importlib.machinery.SourceFileLoader": "SourceFileLoader",
        "importlib.machinery.SourcelessFileLoader": "SourcelessFileLoader",
        "importlib.machinery.ExtensionFileLoader": "SourceFileLoader",
        "zipimport.zipimporter": "zipimporter",
        "imp.load_source": "SourceFileLoader",
        "imp.load_compiled": "SourceFileLoader",
        "imp.load_dynamic": "load_dynamic",
        "imp.find_module": "imp_find_module",
        "importlib.machinery.FileFinder": "zipimporter",
    }

    parents_all = {id(child): parent for parent in nodes for child in ast.iter_child_nodes(parent)}

    def shadowed(name, node):
        """Only an unconditional, simple binding local to a function hides a builtin."""
        child = node
        cur = parents_all.get(id(node))
        while cur is not None:
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                body = cur.body if isinstance(cur.body, list) else [cur.body]
                # Defaults, decorators, and annotations are evaluated outside the function.
                if any(child is stmt for stmt in body):
                    args = cur.args
                    positional = args.posonlyargs + args.args
                    defaults = {}
                    if args.defaults:
                        for parameter, default in zip(positional[-len(args.defaults):], args.defaults):
                            defaults[parameter.arg] = default
                    for parameter, default in zip(args.kwonlyargs, args.kw_defaults):
                        if default is not None:
                            defaults[parameter.arg] = default
                    params = positional + args.kwonlyargs + [x for x in (args.vararg, args.kwarg) if x is not None]
                    found = any(parameter.arg == name for parameter in params)
                    values = []
                    if found and name in defaults:
                        values.append(defaults[name])
                    allowed = set()
                    for stmt in body:
                        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                            target = stmt.targets[0]
                            if isinstance(target, ast.Name) and target.id == name:
                                allowed.add(id(target))
                                found = True
                                values.append(stmt.value)
                    # Any other binding of this name, anywhere within the function, fails closed.
                    for part in (x for stmt in body for x in ast.walk(stmt)):
                        if isinstance(part, (ast.Global, ast.Nonlocal)) and name in part.names:
                            return False
                        if isinstance(part, ast.Name) and part.id == name and isinstance(part.ctx, (ast.Store, ast.Del)):
                            if id(part) not in allowed:
                                return False
                        elif isinstance(part, (ast.Import, ast.ImportFrom)):
                            if any(al.name == "*" or (al.asname or al.name.split(".")[0]) == name for al in part.names):
                                return False
                        elif isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and part.name == name:
                            return False
                        elif isinstance(part, ast.ExceptHandler) and part.name == name:
                            return False
                        elif isinstance(part, (ast.MatchAs, ast.MatchStar)) and part.name == name:
                            return False
                        elif isinstance(part, ast.MatchMapping) and part.rest == name:
                            return False
                    if found:
                        for value in values:
                            ss = canonical(value)
                            if any(x in ("exec", "eval", "compile", "__import__", "getattr")
                                   or x.endswith((".import_module", ".__import__")) for x in ss):
                                return False
                        return True
            child = cur
            cur = parents_all.get(id(cur))
        return False

    def loader(n):
        if isinstance(n, ast.Name) and n.id in ("exec", "eval", "compile") and shadowed(n.id, n):
            return None
        for s in sorted(canonical(n)):
            last = s.rsplit(".", 1)[-1]
            if last in ("import_module", "__import__", "spec_from_file_location", "run_module", "run_path"):
                return last
            if s in ("exec", "eval", "compile"):
                return s
            if s in extra_loaders:
                return extra_loaders[s]
            if guarded and (s.startswith("runpy.") or s == "runpy.run_path"):
                return "runpy"
            if guarded and last in ("SourceFileLoader", "SourcelessFileLoader", "zipimporter") and s == last:
                return last
            if guarded and last == "load_module":
                return "load_module"
        return None

    def loader_module(n):
        return any(s == "importlib" or s.startswith("importlib.") or s in ("runpy", "builtins", "pkgutil", "pydoc", "zipimport", "imp")
                   for s in symbols(n))

    def path_points_to_gvd(n, seen=None):
        seen = set() if seen is None else seen
        for part in ast.walk(n):
            v = fold(part) if isinstance(part, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call, ast.Subscript, ast.Name)) else U
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            if isinstance(v, str):
                normalized = v.casefold().replace("\\", "/")
                if "rv_diffuse" in normalized or any(seg == "gvd" for seg in normalized.split("/")):
                    return True
            if isinstance(part, ast.Name) and part.id not in seen:
                seen.add(part.id)
                if any(path_points_to_gvd(x, seen) for x in bindings.get(part.id, [])):
                    return True
        return False

    def add_paths(n, values):
        for value in values:
            if value is not None and value is not U and path_points_to_gvd(value):
                add("sys.path points to gvd/ or rv_diffuse", n, ast.unparse(value))

    for n in nodes:
        if isinstance(n, ast.Import):
            for a in n.names:
                if _h7_gvd_module(a.name):
                    add("import", n, a.name)
        elif isinstance(n, ast.ImportFrom):
            module = n.module or ""
            for a in n.names:
                full = module + "." + a.name if module else a.name
                if _h7_gvd_module(module) or _h7_forbidden(full):
                    add("from import", n, full)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            if n.id.casefold() == "smoothhook":
                add("reference", n, n.id)
        elif isinstance(n, ast.Attribute):
            if _h7_forbidden(n.attr) and not _h7_inert_identifier(n.attr):
                add("attribute", n, n.attr)
            if guarded and n.attr == "__globals__":
                add("__globals__ reference", n, n.attr)

        if isinstance(n, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call, ast.Subscript)):
            v = fold(n)
            inert = id(n) in docs
            if not inert and isinstance(v, (str, bytes)):
                value = v.decode("utf-8", "replace") if isinstance(v, bytes) else v
                lower = value.casefold()
                if "gvd.rv_" in lower and "rv_diffuse" not in lower and "smoothhook" not in lower:
                    inert = True
            if not inert and _h7_forbidden(v):
                text = v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else v
                add("constant", n, text)

        if isinstance(n, ast.Call):
            kind = loader(n.func)
            fs = canonical(n.func)
            if "getattr" in fs and n.args and loader_module(n.args[0]):
                a = arg(n, 1, "name")
                if fold(a) is U and guarded:
                    add("unresolved getattr on loader module", n, ast.unparse(n))
            if kind:
                values = []
                for index, keyword in loaders[kind]:
                    a = arg(n, index, keyword)
                    v = fold(a)
                    # exec(compile('...', ...)): the inner compile is checked independently.
                    if kind in ("exec", "eval") and isinstance(a, ast.Call) and loader(a.func) == "compile":
                        v = fold(arg(a, 0, "source"))
                    values.append(v)
                    if not isinstance(v, (str, bytes)):
                        # spec_from_file_location permits a None location; it does not load a file.
                        if kind == "spec_from_file_location" and index == 1 and v is None:
                            continue
                        if guarded:
                            add("unresolved " + kind, n, ast.unparse(n))
                        continue
                    if v:
                        text = v.decode("utf-8", "replace") if isinstance(v, bytes) else v
                        if _h7_gvd_module(text) if kind not in ("exec", "eval", "compile") else _h7_forbidden(text):
                            add(kind, n, text)
                        if kind in ("exec", "eval", "compile") and depth >= 8:
                            # Fail closed only when the embedded text is itself code that loads something.
                            try:
                                deeper = ast.parse(text)
                            except (SyntaxError, ValueError, RecursionError):
                                deeper = None
                            if deeper is not None:
                                for part in ast.walk(deeper):
                                    if isinstance(part, (ast.Import, ast.ImportFrom)):
                                        add("embedded code too deeply nested", n, kind)
                                        break
                                    if isinstance(part, ast.Call):
                                        f = part.func
                                        fn = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
                                        if fn in loaders or fn in ("getattr", "globals", "locals", "vars"):
                                            add("embedded code too deeply nested", n, kind)
                                            break
                        if kind in ("exec", "eval", "compile") and depth < 8:
                            try:
                                inner = _h7_ast_findings(text.encode("utf-8"), guarded, depth + 1)
                            except (UnicodeError, RecursionError):
                                inner = [("unreadable embedded code", "", 0)] if guarded else []
                            for ik, iv, _ in inner:
                                add("embedded " + ik, n, iv)
                if guarded:
                    for extra_arg in list(n.args) + [k.value for k in n.keywords]:
                        if fold(extra_arg) is U:
                            if kind in ("exec", "eval") and isinstance(extra_arg, ast.Call) and loader(extra_arg.func) == "compile":
                                continue
                            add("unresolved " + kind + " argument", n, ast.unparse(n))
                            break
                extra = None
                if kind == "import_module":
                    extra = arg(n, 1, "package", optional=True)
                elif kind == "__import__":
                    extra = arg(n, 3, "fromlist", optional=True)
                elif kind == "find_spec":
                    extra = arg(n, 1, "package", optional=True)
                if extra is not None:
                    ev = fold(extra)
                    base = values[0] if values else U
                    if isinstance(base, bytes):
                        base = base.decode("utf-8", "replace")
                    if kind in ("import_module", "find_spec") and isinstance(base, str) and base.startswith("."):
                        if isinstance(ev, str):
                            combined = ev + "." + base.lstrip(".")
                            if _h7_gvd_module(combined):
                                add(kind, n, combined)
                        elif guarded:
                            add("unresolved import_module package", n, ast.unparse(n))
                    elif kind == "__import__" and isinstance(base, str):
                        if isinstance(ev, (list, tuple)):
                            for item in ev:
                                if isinstance(item, str) and _h7_gvd_module(base + "." + item):
                                    add(kind, n, base + "." + item)
                        elif guarded and base.casefold() == "gvd":
                            add("unresolved __import__ fromlist", n, ast.unparse(n))

            for s in sorted(fs):
                if s in ("sys.path.insert", "sys.path.append", "sys.path.extend"):
                    index = 1 if s == "sys.path.insert" else 0
                    value = arg(n, index, "path" if s != "sys.path.extend" else "iterable")
                    if value is U:
                        add_paths(n, list(n.args) + [k.value for k in n.keywords])
                    else:
                        add_paths(n, [value])
                    break

        elif isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and n.value is not None:
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                target = t.value if isinstance(t, ast.Subscript) else t
                if "sys.path" in canonical(target):
                    add_paths(n, [n.value])
    if guarded:
        # In guarded files a loader may only be the callee of a direct call. Any other use
        # (aliasing, containers, callbacks, conditional callees) passes the loader out of sight.
        parents = {id(child): parent for parent in nodes for child in ast.iter_child_nodes(parent)}
        imported_modules = set()
        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    imported_modules.add(a.name if a.asname else a.name.split(".")[0])
                    imported_modules.add(a.name)
            elif isinstance(n, ast.ImportFrom) and not n.level and n.module:
                for a in n.names:
                    imported_modules.add(n.module + "." + a.name)

        roots = {"importlib", "runpy", "pkgutil", "pydoc", "zipimport", "imp"}
        submodules = {
            "importlib", "runpy", "builtins", "pkgutil", "pydoc", "zipimport", "imp", "@globals",
            "importlib.util", "importlib.machinery", "importlib.abc", "importlib.metadata",
            "importlib.resources", "importlib.metadata.abc", "importlib.resources.abc",
        }

        def annotation_only(node):
            cur = node
            parent = parents.get(id(cur))
            while parent is not None:
                if isinstance(parent, ast.Call):
                    return False
                if isinstance(cur, ast.expr) and (
                        (isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) and parent.returns is cur)
                        or (isinstance(parent, ast.arg) and parent.annotation is cur)
                        or (isinstance(parent, ast.AnnAssign) and parent.annotation is cur)):
                    return True
                cur = parent
                parent = parents.get(id(cur))
            return False

        def direct(node):
            p = parents.get(id(node))
            return isinstance(p, ast.Call) and p.func is node

        def sensitive(x):
            if x.startswith("@dict:"):
                return sensitive(x[len("@dict:"):])
            return x in submodules

        def checked_args(call):
            for a in list(call.args) + [k.value for k in call.keywords]:
                v = fold(a)
                items = v if isinstance(v, (list, tuple)) else [v]
                for item in items:
                    if item is U or not isinstance(item, (str, bytes, int, float, bool, type(None))):
                        add("unresolved loader module call", call, ast.unparse(call))
                        return
                    if isinstance(item, (str, bytes)):
                        text = item.decode("utf-8", "replace") if isinstance(item, bytes) else item
                        if _h7_forbidden(text) or _h7_gvd_module(text):
                            add("loader module call", call, text)
                            return

        def is_module(node):
            ss = canonical(node)
            return any(x in imported_modules or x in submodules or x == "sys.modules"
                       or (x.startswith(("importlib.", "sys.modules"))) for x in ss)

        for n in nodes:
            if isinstance(n, (ast.Name, ast.Attribute)) and not isinstance(n.ctx, ast.Load):
                continue
            if not isinstance(n, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)):
                continue
            p = parents.get(id(n))
            ss = symbols(n)

            # Reflective access to any imported module must be a direct, constant lookup.
            receiver = None
            attribute = U
            reflection = False
            if isinstance(n, ast.Call):
                fs = canonical(n.func)
                if fs & {"getattr"} and n.args:
                    receiver = n.args[0]
                    attribute = fold(arg(n, 1, "name"))
                    reflection = True
                elif isinstance(n.func, ast.Attribute) and n.func.attr in ("__getattribute__", "__getattr__"):
                    receiver = n.func.value
                    attribute = fold(n.args[0]) if n.args else U
                    reflection = True
                if reflection and receiver is not None and is_module(receiver):
                    if not isinstance(attribute, str):
                        # getattr(json, key) is ordinary data access. Any other module stays fail-closed.
                        if not canonical(receiver) or not canonical(receiver) <= {"json"}:
                            add("unresolved getattr on module", n, ast.unparse(n))
                    elif _h7_forbidden(attribute) or _h7_gvd_module(attribute) or attribute in (
                            "__dict__", "__builtins__", "__globals__", "__getattribute__", "__loader__", "__spec__"):
                        if not direct(n):
                            add("indirect getattr on module", n, ast.unparse(n))
                    elif not direct(n):
                        rs = canonical(receiver)
                        if any(x.split(".")[0] in roots for x in rs):
                            if not (isinstance(p, ast.Attribute) and p.value is n and any(sensitive(x) for x in ss)):
                                add("indirect getattr on loader module", n, ast.unparse(n))
                        elif loader(n):
                            add("indirect loader reference", n, ast.unparse(n))
            elif isinstance(n, (ast.Name, ast.Attribute)):
                cs = canonical(n)
                if cs & {"getattr"} and not direct(n):
                    # A stored getattr can retrieve any loader later.
                    add("indirect getattr reference", n, ast.unparse(n))
                if isinstance(n, ast.Attribute) and n.attr in ("__getattribute__", "__getattr__") and is_module(n.value) and not direct(n):
                    add("indirect getattr on module", n, ast.unparse(n))

            kind = loader(n)
            if kind and not direct(n):
                add("indirect loader reference", n, ast.unparse(n))
                continue

            # Other members of the loader modules are also loaders unless directly called
            # with harmless constants.
            other = [x for x in ss if x.split(".")[0] in roots and x not in submodules
                     and not x.startswith("@dict:") and not x.endswith(".__dict__")]
            if other and annotation_only(n):
                other = []
            if other and not kind and isinstance(n, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)):
                if direct(n):
                    checked_args(p)
                elif isinstance(p, ast.Attribute) and p.value is n:
                    # An intermediate namespace such as importlib.machinery.PathFinder.
                    pass
                else:
                    add("indirect loader module member", n, ast.unparse(n))
                continue

            if isinstance(n, ast.Call):
                fs = canonical(n.func)
                reflective = bool(fs & {"getattr", "vars", "globals", "locals", "sys.modules.get"}
                                  or any(f.endswith((".__getattribute__", ".get", ".__getitem__")) for f in fs))
                if not reflective:
                    continue

            if not any(sensitive(x) for x in ss):
                continue
            if isinstance(p, ast.Attribute) and p.value is n:
                continue
            if isinstance(p, ast.Subscript) and p.value is n:
                key = fold(p.slice)
                if not isinstance(key, str):
                    add("unresolved loader namespace lookup", n, ast.unparse(n))
                continue
            if isinstance(p, (ast.Assign, ast.AnnAssign)) and p.value is n:
                targets = p.targets if isinstance(p, ast.Assign) else [p.target]
                if all(isinstance(t, ast.Name) for t in targets):
                    continue  # Tracked module alias; its later use is checked.
            if isinstance(p, ast.Call) and p.args and p.args[0] is n:
                fs = canonical(p.func)
                if fs & {"getattr", "vars", "hasattr"}:
                    continue
            if isinstance(n, ast.Call) and symbols(n) and isinstance(p, ast.Call) and p.func is n:
                continue
            add("indirect loader module reference", n, ast.unparse(n))

    # Helper discovery follows only these constant forms. Fail closed on anything else.
    if guarded:
        def tracked_import(x, seen=frozenset()):
            if x is None or len(seen) > 30:
                return False
            if isinstance(x, ast.Constant):
                return isinstance(x.value, str)
            if isinstance(x, ast.Name):
                vals = bindings.get(x.id, [])
                return bool(x.id not in seen and vals and stores.get(x.id) == len(vals)
                            and all(tracked_import(v, seen | {x.id}) for v in vals))
            if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add):
                return tracked_import(x.left, seen) and tracked_import(x.right, seen)
            if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Mod):
                right = x.right.elts if isinstance(x.right, ast.Tuple) else [x.right]
                return tracked_import(x.left, seen) and all(tracked_import(v, seen) for v in right)
            if isinstance(x, ast.JoinedStr):
                return all(tracked_import(v.value if isinstance(v, ast.FormattedValue) else v, seen)
                           and (not isinstance(v, ast.FormattedValue)
                                or (v.conversion == -1 and v.format_spec is None))
                           for v in x.values)
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and not x.keywords:
                if x.func.attr == "join" and len(x.args) == 1 and isinstance(x.args[0], (ast.List, ast.Tuple)):
                    return tracked_import(x.func.value, seen) and all(tracked_import(v, seen) for v in x.args[0].elts)
                if x.func.attr == "format":
                    return tracked_import(x.func.value, seen) and all(tracked_import(v, seen) for v in x.args)
            return False

        for n in nodes:
            if not isinstance(n, ast.Call):
                continue
            kind = loader(n.func)
            if kind not in ("import_module", "__import__", "find_spec", "run_module"):
                continue
            index, keyword = loaders[kind][0]
            module_name = arg(n, index, keyword)
            package = arg(n, 1, "package", optional=True) if kind in ("import_module", "find_spec") else None
            candidates = [module_name]
            if isinstance(package, ast.AST):
                candidates.append(package)
            elif package is U:
                candidates.append(None)
            for candidate in candidates:
                if isinstance(candidate, ast.Constant) and candidate.value is None and candidate is package:
                    continue
                if not isinstance(candidate, ast.AST) or not tracked_import(candidate):
                    add("untracked " + kind + " module", n, ast.unparse(n))
                    break

    # Runtime evaluation triggers. Match imports so unrelated methods such as camera.get_annotations() stay allowed.
    if guarded:
        trigger_names = {
            "typing.get_type_hints", "typing_extensions.get_type_hints", "inspect.get_annotations",
            "typing.ForwardRef", "typing_extensions.ForwardRef", "typing._eval_type", "typing_extensions._eval_type",
            "functools.singledispatch", "functools.singledispatchmethod",
            "attrs.resolve_types", "attr.resolve_types", "pkgutil.resolve_name",
            "typing.evaluate_forward_ref", "typing_extensions.evaluate_forward_ref",
            "attr._funcs.resolve_types", "attrs._funcs.resolve_types", "pydoc.locate",
            "importlib.machinery.SourceFileLoader", "importlib.machinery.SourcelessFileLoader",
            "importlib.machinery.ExtensionFileLoader", "pkgutil.get_loader", "pkgutil.find_loader",
        }
        annotation_dunders = {"__annotations__", "__annotate__"}
        lookup_names = annotation_dunders | {"_evaluate", "__forward_code__", "__forward_arg__"}

        def is_annotation_trigger(values):
            for value in values:
                value = value[len("@dict:"):] if value.startswith("@dict:") else value
                parts = value.split(".")
                for i, part in enumerate(parts):
                    if part == "annotationlib" and (i == 0 or i == len(parts) - 1):
                        return True
                    if i + 1 < len(parts) and part + "." + parts[i + 1] in trigger_names:
                        return True
                    if i + 2 < len(parts) and ".".join(parts[i:i + 3]) in trigger_names:
                        return True
            return False

        banned_modules = {"pydoc", "runpy", "pickle", "_pickle", "marshal", "copyreg", "zipimport", "shelve",
                          "attr._funcs", "code", "codeop", "importlib.machinery"}
        # "code" is also a common local variable name; only resolve it to the module if the module is imported.
        code_imported = any(
            (isinstance(n, ast.Import) and any(a.name == "code" for a in n.names))
            or (isinstance(n, ast.Call) and any(
                isinstance(a, ast.Constant) and a.value == "code" for a in n.args[:1]
            ))
            for n in nodes
        )
        star_banned_modules = {t.rsplit(".", 1)[0] for t in trigger_names} | banned_modules | {"annotationlib"}
        generic_lookup_names = lookup_names | {t.rsplit(".", 1)[1] for t in trigger_names}

        def banned_module(name):
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            if not isinstance(name, str):
                return False
            if name.startswith("@dict:"):
                name = name[len("@dict:"):]
            return any(name == m or name.startswith(m + ".") for m in banned_modules)

        def dict_reach(x):
            while isinstance(x, (ast.Call, ast.Attribute)):
                if isinstance(x, ast.Attribute):
                    if x.attr == "__dict__":
                        return True
                    x = x.value
                    continue
                fs = canonical(x.func)
                if fs & {"vars", "dict", "type"}:
                    if fs & {"vars"}:
                        return True
                    x = x.args[0] if x.args else None
                    continue
                if isinstance(x.func, ast.Attribute) and x.func.attr == "copy":
                    if fs & {"dict.copy"} and x.args:
                        x = x.args[0]
                    else:
                        x = x.func.value
                    continue
                return False
            return False

        def banned_key(x):
            v = fold(x)
            return isinstance(v, str) and v in generic_lookup_names

        star_triggers = set()
        for n in nodes:
            if isinstance(n, ast.ImportFrom) and not n.level and any(a.name == "*" for a in n.names):
                star_triggers.update(t.split(".", 1)[1] for t in trigger_names
                                     if t.split(".", 1)[0] == n.module and not t.endswith("._eval_type"))

        star_inspect = set()
        for n in nodes:
            if isinstance(n, ast.ImportFrom) and not n.level and n.module == "inspect" and any(a.name == "*" for a in n.names):
                star_inspect.update(("signature", "Signature"))

        for n in nodes:
            trigger = False
            if isinstance(n, ast.Import):
                trigger = any(a.name == "annotationlib" or a.name.startswith("annotationlib.") for a in n.names)
            elif isinstance(n, ast.ImportFrom):
                trigger = not n.level and (
                    n.module == "annotationlib" or (n.module or "").startswith("annotationlib.")
                    or any((n.module or "") + "." + a.name in trigger_names or a.name == "annotationlib" for a in n.names)
                )
            elif isinstance(n, ast.Attribute):
                if n.attr in annotation_dunders:
                    trigger = True
                elif n.attr in ("_evaluate", "__forward_code__", "__forward_arg__"):
                    trigger = True
                if not trigger:
                    trigger = is_annotation_trigger(symbols(n))
            elif isinstance(n, ast.Name):
                trigger = (n.id in annotation_dunders
                           or (isinstance(n.ctx, ast.Load) and (
                               n.id in star_triggers or is_annotation_trigger(symbols(n)))))
            elif isinstance(n, ast.Subscript):
                key = fold(n.slice)
                trigger = (isinstance(key, str) and key in lookup_names) or is_annotation_trigger(symbols(n))
            elif isinstance(n, ast.Call):
                trigger = is_annotation_trigger(symbols(n))
                fs = canonical(n.func)
                for k in n.keywords:
                    if k.arg == "eval_str" and not (isinstance(k.value, ast.Constant) and k.value.value is False):
                        trigger = True
                    elif k.arg is None:
                        if any(("." + f).endswith((".inspect.signature", ".inspect.Signature.from_callable")) for f in fs):
                            trigger = True
                        if isinstance(n.func, (ast.Name, ast.Attribute)):
                            root = n.func
                            while isinstance(root, ast.Attribute):
                                root = root.value
                            if isinstance(root, ast.Name) and root.id in star_inspect and ast.unparse(n.func) in (
                                "signature", "Signature.from_callable"
                            ):
                                trigger = True
                reflected = []
                if fs & {"getattr", "hasattr"}:
                    reflected = n.args[1:2]
                elif fs & {"object.__getattribute__"}:
                    reflected = n.args[1:2]
                elif fs & {"operator.attrgetter", "attrgetter"}:
                    reflected = n.args
                elif any(f.endswith((".__getattribute__", ".__getattr__")) for f in fs):
                    reflected = n.args[:1]
                for a in reflected:
                    v = fold(a)
                    if isinstance(v, str) and v in lookup_names:
                        trigger = True
                lookups = []
                if fs & {"dict.__getitem__", "dict.get"}:
                    if len(n.args) >= 2:
                        lookups.append((n.args[0], n.args[1]))
                for f in fs:
                    if (f.startswith("@dict:") or f.endswith(".__dict__.get") or f.endswith(".__dict__.__getitem__")) and f.endswith((".get", ".__getitem__")):
                        if n.args and isinstance(n.func, ast.Attribute):
                            lookups.append((n.func.value, n.args[0]))
                        break
                for mapping, key_node in lookups:
                    lookup = ast.Subscript(value=mapping, slice=key_node, ctx=ast.Load())
                    key = fold(key_node)
                    if (isinstance(key, str) and key in lookup_names) or is_annotation_trigger(symbols(lookup)):
                        trigger = True
                if fs & {"getattr"} and n.args:
                    receiver = n.args[0]
                    a = arg(n, 1, "name")
                    v = fold(a) if isinstance(a, ast.AST) else U
                    if not isinstance(v, str) and any(
                        part in ("typing", "typing_extensions", "inspect", "annotationlib")
                        for value in symbols(receiver) for part in value.split(".")
                    ):
                        trigger = True
            elif isinstance(n, ast.Constant) and isinstance(n.value, str):
                trigger = id(n) not in docs and n.value in annotation_dunders
            if not trigger:
                if isinstance(n, ast.Import):
                    trigger = any(banned_module(a.name) for a in n.names)
                elif isinstance(n, ast.ImportFrom) and not n.level:
                    module = n.module or ""
                    trigger = (banned_module(module)
                               or any(banned_module(module + "." + a.name) for a in n.names)
                               or (module in star_banned_modules and any(a.name == "*" for a in n.names)))
                elif isinstance(n, (ast.Name, ast.Attribute)) and isinstance(n.ctx, ast.Load):
                    trigger = any(
                        banned_module(v) and (code_imported or not (v == "code" or v.startswith("code.")))
                        for v in symbols(n)
                    )
                elif isinstance(n, ast.Subscript):
                    trigger = banned_key(n.slice)
                elif isinstance(n, ast.Call):
                    fs = canonical(n.func)
                    trigger = any(banned_module(v) for v in symbols(n))
                    if isinstance(n.func, ast.Attribute) and n.func.attr in ("load_module", "exec_module", "get_code"):
                        trigger = True
                    if fs & {"operator.getitem"} and len(n.args) >= 2:
                        trigger = trigger or (dict_reach(n.args[0]) and banned_key(n.args[1]))
                    if (isinstance(n.func, ast.Call) and canonical(n.func.func) & {"getattr"}
                            and len(n.func.args) >= 2 and dict_reach(n.func.args[0])):
                        method = fold(n.func.args[1])
                        if isinstance(method, str):
                            trigger = trigger or any(banned_key(a) for a in n.args[:1])
                    if fs & {"__import__", "importlib.import_module", "import_module"}:
                        name = arg(n, 0, "name")
                        if isinstance(name, ast.AST) and banned_module(fold(name)):
                            trigger = True
                    if isinstance(n.func, ast.Attribute):
                        method = n.func.attr
                        receiver = n.func.value
                        reach = dict_reach(receiver) or (
                            method in ("get", "__getitem__", "setdefault", "pop")
                            and n.args and dict_reach(n.args[0])
                        )
                        if method in ("get", "__getitem__", "setdefault", "pop"):
                            candidates = n.args[:1]
                            # Unbound forms: dict.get(X, key), type(X.__dict__).__getitem__(X, key).
                            unbound = (receiver.attr if isinstance(receiver, ast.Attribute) else
                                       receiver.id if isinstance(receiver, ast.Name) else "") in ("dict", "MappingProxyType", "mappingproxy")
                            unbound = unbound or (isinstance(receiver, ast.Call) and canonical(receiver.func) & {"type"})
                            if unbound:
                                candidates = n.args[1:2]
                            trigger = trigger or any(banned_key(a) for a in candidates)
                        elif reach:
                            trigger = trigger or any(banned_key(a) for a in n.args)
            if trigger:
                add("annotation evaluation trigger", n, ast.unparse(n))

    # R4.11: import allowlist and one-time audit of execution sinks in allowed modules.
    if guarded:
        def allowed_import(name):
            if isinstance(name, bytes):
                name = name.decode("utf-8", "replace")
            if not isinstance(name, str):
                return True  # Nonconstant imports remain subject to the existing dynamic-import checks.
            if name.startswith("."):
                return True  # Relative imports resolve within the local package; helper discovery follows them.
            return name.split(".")[0] in _H7_IMPORT_ALLOWLIST

        def kw(call, name):
            return next((k.value for k in call.keywords if k.arg == name), None)

        def is_true(x):
            return isinstance(x, ast.Constant) and x.value is True

        banned_members = {
            "ctypes.pythonapi", "ctypes.PyDLL", "ctypes.pydll", "types.CodeType", "types.FunctionType", "types.LambdaType",
            "yaml.load", "yaml.load_all", "yaml.unsafe_load", "yaml.unsafe_load_all",
            "yaml.full_load", "yaml.full_load_all", "yaml.Loader", "yaml.UnsafeLoader", "yaml.FullLoader",
            "yaml.CLoader", "yaml.CUnsafeLoader", "yaml.CFullLoader",
            "torch.jit.load", "torch.serialization.load", "torch.hub.load",
        }

        def flatten(x, seen=frozenset()):
            if x is None or len(seen) > 12:
                return []
            if isinstance(x, (ast.List, ast.Tuple)):
                out = []
                for el in x.elts:
                    out.extend(flatten(el.value if isinstance(el, ast.Starred) else el, seen))
                return out
            if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Add):
                v = fold(x)
                if isinstance(v, (str, bytes)):
                    return [x]
                return flatten(x.left, seen) + flatten(x.right, seen)
            if isinstance(x, ast.Name) and x.id not in seen and len(bindings.get(x.id, [])) == 1:
                value = bindings[x.id][0]
                if not symbols(x) & {"sys.executable"}:
                    return flatten(value, seen | {x.id})
            return [x]

        def python_program(x):
            if symbols(x) & {"sys.executable"}:
                return True
            v = fold(x)
            if isinstance(v, bytes):
                v = v.decode("utf-8", "replace")
            if isinstance(v, str):
                base = v.replace("\\", "/").rsplit("/", 1)[-1].lower()
                return bool(re.match(r"^(python(?:\d+(?:\.\d+)*)?|py)(?:\.exe)?$", base))
            return False

        def runs_python_code(call, kind):
            args = list(call.args)
            command = args[0] if args else kw(call, "args")
            if kind.startswith("os.spawn"):
                path = args[1] if len(args) > 1 else kw(call, "path")
                rest = args[2] if len(args) > 2 else None
                parts = ([path] if path is not None else []) + flatten(rest)
            elif kind.startswith("os.exec"):
                path = args[0] if args else kw(call, "path")
                parts = ([path] if path is not None else [])
                if len(args) > 1 and isinstance(args[1], (ast.List, ast.Tuple, ast.Name)):
                    parts += flatten(args[1])
                else:
                    parts += args[1:]
            else:
                parts = flatten(command)
            if len(parts) == 1:
                v = fold(parts[0])
                if isinstance(v, str):
                    parts_text = v.split()
                    if parts_text:
                        first = parts_text[0]
                        if python_program(ast.Constant(first)):
                            following = parts_text[1:]
                            if "-c" in following:
                                return True
                            if following and not following[0].startswith("-"):
                                return True
                    return False
            indexes = [i for i, part in enumerate(parts) if python_program(part)]
            if not indexes:
                return False
            following = parts[indexes[0] + 1:]
            for part in following:
                v = fold(part)
                if v in ("-c", b"-c"):
                    return True
            for part in following:
                if python_program(part):
                    continue
                v = fold(part)
                if v in ("-m", b"-m"):
                    return False
                if isinstance(v, str) and v.startswith("-"):
                    continue
                if isinstance(v, (str, bytes)):
                    return True
                return False
            return False

        partial_dicts = {}

        def is_partial_dict(x):
            if isinstance(x, ast.Name):
                return x.id in partial_dicts
            if isinstance(x, ast.Call) and canonical(x.func) & {"functools.partial"}:
                return any(dict_reach(a) for a in x.args[1:])
            return False

        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and is_partial_dict(n.value):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        partial_dicts[t.id] = n.value

        def sink(n, detail):
            add("import or execution sink not allowed", n, detail + ": " + ast.unparse(n))

        # R4.12: the only pythonapi member allowed is this exact attribute.
        exempt_pythonapi = set()
        for n in nodes:
            if (isinstance(n, ast.Attribute) and n.attr == "PyThreadState_SetAsyncExc"
                    and isinstance(n.ctx, ast.Load)
                    and isinstance(n.value, ast.Attribute) and n.value.attr == "pythonapi"
                    and isinstance(n.value.value, ast.Name)
                    and symbols(n.value) == {"ctypes.pythonapi"}
                    and symbols(n.value.value) == {"ctypes"}):
                exempt_pythonapi.add(id(n.value))

        dll_types = {"ctypes.CDLL", "ctypes.WinDLL", "ctypes.OleDLL", "ctypes.PyDLL"}

        def member(x):
            if isinstance(x, ast.Attribute):
                return x.value, x.attr
            if isinstance(x, ast.Subscript):
                return x.value, fold(x.slice)
            if isinstance(x, ast.Call):
                fs = canonical(x.func)
                if fs & {"getattr"} and x.args:
                    key = arg(x, 1, "name")
                    return x.args[0], fold(key) if isinstance(key, ast.AST) else U
                if isinstance(x.func, ast.Attribute) and x.func.attr in ("__getattribute__", "__getitem__"):
                    return x.func.value, fold(x.args[0]) if x.args else U
            return None, U

        ctype_names = {}
        ctype_cache = {}

        def ctypes_kind(x):
            if not isinstance(x, ast.AST):
                return frozenset()
            if id(x) in ctype_cache:
                return ctype_cache[id(x)]
            kinds = set()
            ss = symbols(x)
            if ss & dll_types:
                kinds.add("constructor")
            if ss & {"ctypes.cdll", "ctypes.windll", "ctypes.pydll", "ctypes.oledll"}:
                kinds.add("loader")
            if "ctypes.pythonapi" in ss:
                kinds.add("handle")
            if isinstance(x, ast.Name):
                kinds.update(ctype_names.get(x.id, ()))
            elif isinstance(x, ast.Call):
                if "ctypes.LibraryLoader" in symbols(x.func):
                    kinds.add("loader")
                fk = ctypes_kind(x.func)
                if fk & {"constructor", "load"}:
                    kinds.add("handle")
            if isinstance(x, (ast.Attribute, ast.Subscript)) or (
                isinstance(x, ast.Call) and canonical(x.func) & {"getattr"}
            ):
                receiver, key = member(x)
                if "loader" in ctypes_kind(receiver):
                    if key == "LoadLibrary":
                        kinds.add("load")
                    elif not (isinstance(x, ast.Attribute) and key.startswith("_")):
                        kinds.add("handle")
            result = frozenset(kinds)
            ctype_cache[id(x)] = result
            return result

        while b"ctypes" in (data.encode() if isinstance(data, str) else data):
            changed = False
            for name, value in assignments:
                new = set(ctype_names.get(name, ())) | ctypes_kind(value)
                if new != ctype_names.get(name, set()):
                    ctype_names[name] = new
                    ctype_cache.clear()
                    changed = True
            if not changed:
                break

        def check_ctypes_member(n, receiver, key):
            if "handle" not in ctypes_kind(receiver):
                return
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                sink(n, "dynamic ctypes library lookup")
            elif isinstance(n, ast.Subscript):
                return
            elif "ctypes.pythonapi" in symbols(receiver):
                if not (isinstance(n, ast.Attribute) and id(receiver) in exempt_pythonapi):
                    sink(n, "Python C API")
            elif isinstance(key, str) and key.startswith(("Py", "_Py")):
                sink(n, "Python C API")

        for n in nodes:
            if isinstance(n, ast.Import):
                for a in n.names:
                    if not allowed_import(a.name):
                        sink(n, "non-allowlisted import")
                        break
            elif isinstance(n, ast.ImportFrom):
                if not n.level and n.module and not allowed_import(n.module):
                    sink(n, "non-allowlisted import")
                if not n.level and n.module:
                    for a in n.names:
                        if n.module + "." + a.name in banned_members:
                            sink(n, "execution sink")
                            break
            elif isinstance(n, (ast.Name, ast.Attribute)):
                if isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load):
                    continue
                values = symbols(n)
                if id(n) in exempt_pythonapi:
                    values = values - {"ctypes.pythonapi"}
                if values & banned_members:
                    sink(n, "execution sink")
            elif isinstance(n, ast.Subscript):
                if any(v == b or v.startswith(b + ".") for v in symbols(n) for b in banned_members):
                    sink(n, "execution sink")

            if isinstance(n, ast.Call):
                fs = canonical(n.func)
                if fs & {"__import__", "importlib.import_module", "import_module"}:
                    name = arg(n, 0, "name")
                    v = fold(name) if isinstance(name, ast.AST) else U
                    if isinstance(v, (str, bytes)) and not allowed_import(v):
                        sink(n, "non-allowlisted import")

                if fs & {"getattr"} and len(n.args) >= 2:
                    v = fold(n.args[1])
                    if isinstance(v, str) and v in ("load_module", "exec_module", "get_code"):
                        sink(n, "loader method")

                lib_calls = {v for v in fs if v in (
                    "ctypes.CDLL", "ctypes.PyDLL", "ctypes.WinDLL", "ctypes.OleDLL",
                    "ctypes.cdll.LoadLibrary", "ctypes.pydll.LoadLibrary", "ctypes.windll.LoadLibrary",
                    "ctypes.LibraryLoader", "ctypes.cdll", "ctypes.pydll", "ctypes.windll")}
                if lib_calls:
                    library = n.args[0] if n.args else kw(n, "name")
                    if library is not None:
                        texts = []
                        for part in ast.walk(library):
                            v = fold(part) if isinstance(part, ast.expr) else U
                            if isinstance(v, bytes):
                                v = v.decode("utf-8", "replace")
                            if isinstance(v, str):
                                texts.append(v.lower())
                        if any("python" in t or re.match(r"^py\d", t) for t in texts) or symbols(library) & {"sys.executable"}:
                            sink(n, "Python DLL")

                process = {v for v in fs if v in (
                    "subprocess.run", "subprocess.Popen", "subprocess.call", "subprocess.check_call",
                    "subprocess.check_output", "subprocess.getoutput", "subprocess.getstatusoutput",
                    "os.system", "os.popen")
                    or v.startswith(("os.exec", "os.spawn"))}
                for kind in sorted(process):
                    if runs_python_code(n, kind):
                        sink(n, "Python subprocess")
                        break

                if fs & {"torch.load", "torch.serialization.load"}:
                    if not is_true(kw(n, "weights_only")):
                        sink(n, "torch.load without weights_only=True")

                if fs & {"numpy.load", "numpy.lib.npyio.load"}:
                    pickle_arg = kw(n, "allow_pickle")
                    if pickle_arg is None and len(n.args) >= 3:
                        pickle_arg = n.args[2]
                    if pickle_arg is not None and not (isinstance(pickle_arg, ast.Constant) and pickle_arg.value is False):
                        if fold(pickle_arg) is not False:
                            sink(n, "numpy.load with allow_pickle")

                partial = None
                if isinstance(n.func, ast.Call) and is_partial_dict(n.func):
                    partial = n.func
                elif isinstance(n.func, ast.Name) and n.func.id in partial_dicts:
                    partial = partial_dicts[n.func.id]
                if partial is not None and any(banned_key(a) for a in n.args[:1]):
                    sink(n, "partial dictionary lookup")
                elif fs & {"functools.partial"} and is_partial_dict(n):
                    if any(banned_key(a) for a in n.args[2:]):
                        sink(n, "partial dictionary lookup")

        for n in nodes:
            if isinstance(n, (ast.Attribute, ast.Subscript, ast.Call)):
                receiver, key = member(n)
                if receiver is not None:
                    check_ctypes_member(n, receiver, key)
            if isinstance(n, ast.Call) and canonical(n.func) & {"getattr"} and len(n.args) >= 2:
                if symbols(n) & {"ctypes.PyDLL", "ctypes.pydll", "ctypes.pythonapi"}:
                    sink(n, "execution sink")

    # String annotations can be evaluated later by typing.get_type_hints or inspect.get_annotations.
    # Guarded files allow only plain dotted identifiers; other files retain the top-level string check.
    for n in nodes:
        annotations = []
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            annotations = [a.annotation for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs
                           + [x for x in (n.args.vararg, n.args.kwarg) if x is not None]]
            annotations.append(n.returns)
        elif isinstance(n, ast.AnnAssign):
            annotations = [n.annotation]
        elif type(n).__name__ == "TypeAlias":
            annotations = [n.value]
        for tp in getattr(n, "type_params", []) or []:
            annotations.extend([getattr(tp, "bound", None), getattr(tp, "default_value", None)])
        annotations = [a for a in annotations if a is not None]
        for annotation in annotations:
            if guarded:
                for part in ast.walk(annotation):
                    if isinstance(part, ast.JoinedStr):
                        add("non-simple string annotation", part, ast.unparse(part))
                    elif isinstance(part, ast.Constant) and isinstance(part.value, str):
                        if not all(piece.isidentifier() for piece in part.value.split(".")):
                            add("non-simple string annotation", part, part.value)
                continue
            if depth >= 8 or not (isinstance(annotation, ast.Constant) and isinstance(annotation.value, str)):
                continue
            try:
                ast.parse(annotation.value, mode="eval")
            except (SyntaxError, ValueError, RecursionError):
                continue
            try:
                inner = _h7_ast_findings(annotation.value.encode("utf-8"), guarded, depth + 1)
            except (UnicodeError, RecursionError):
                inner = []
            for ik, iv, _ in inner:
                # A bare loader reference in an annotation is a type hint, as for unquoted annotations.
                if ik.startswith("indirect loader"):
                    continue
                findings.append(("annotation " + ik, iv, getattr(annotation, "lineno", 0)))
    return findings


def _h7_constant_product(sets):
    out = [()]
    for values in sets:
        out = [prev + (v,) for prev in out for v in sorted(values)]
        if len(out) > 100:
            return []
    return out


@functools.lru_cache(maxsize=4096)
def _h7_imports(data: bytes, path: str, depth: int = 0) -> tuple:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(data)
        except (SyntaxError, ValueError, RecursionError):
            return ()
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out.extend((a.name, False) for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            module = n.module or ""
            relative = bool(n.level)
            if relative:
                package = path.split("/")[:-1]
                if n.level > len(package):
                    continue
                if n.level > 1:
                    package = package[:len(package) - n.level + 1]
                module = ".".join(package + ([module] if module else []))
            if module:
                out.append((module, relative))
            for a in n.names:
                if a.name != "*":
                    out.append(((module + "." if module else "") + a.name, relative))
    bindings = {}
    aliases = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for al in n.names:
                aliases[al.asname or al.name] = al.name
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                if isinstance(t, ast.Name):
                    bindings.setdefault(t.id, []).append(n.value)
                    if isinstance(n.value, (ast.Name, ast.Attribute)):
                        v = n.value.id if isinstance(n.value, ast.Name) else n.value.attr
                        aliases.setdefault(t.id, aliases.get(v, v))
        elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and isinstance(n.target, ast.Name) and n.value is not None:
            bindings.setdefault(n.target.id, []).append(n.value)

    def constants(n, seen=frozenset()):
        if n is None or len(seen) > 30:
            return set()
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            return {n.value}
        if isinstance(n, ast.Name) and n.id not in seen:
            result = set()
            for value in bindings.get(n.id, []):
                result |= constants(value, seen | {n.id})
            return result
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            return {x + y for x in constants(n.left, seen) for y in constants(n.right, seen)}
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod):
            result = set()
            for left in constants(n.left, seen):
                rights = constants(n.right, seen)
                if isinstance(n.right, (ast.Tuple, ast.List)):
                    items = [constants(x, seen) for x in n.right.elts]
                    rights = {tuple(t) for t in _h7_constant_product(items)}
                for right in rights:
                    try:
                        value = left % right
                    except (TypeError, ValueError, KeyError):
                        continue
                    if isinstance(value, str):
                        result.add(value)
            return result
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and not n.keywords:
            method = n.func.attr
            if method == "join" and len(n.args) == 1 and isinstance(n.args[0], (ast.List, ast.Tuple)):
                items = [constants(x, seen) for x in n.args[0].elts]
                return {sep.join(parts) for sep in constants(n.func.value, seen)
                        for parts in _h7_constant_product(items)}
            if method == "format" and all(not isinstance(a, ast.Starred) for a in n.args):
                items = [constants(a, seen) for a in n.args]
                result = set()
                for template in constants(n.func.value, seen):
                    for args in _h7_constant_product(items):
                        try:
                            result.add(template.format(*args))
                        except (IndexError, KeyError, ValueError, TypeError, AttributeError):
                            continue
                return result
        if isinstance(n, ast.JoinedStr):
            result = {""}
            for part in n.values:
                if isinstance(part, ast.FormattedValue):
                    if part.conversion != -1 or part.format_spec is not None:
                        return set()
                    part = part.value
                values = constants(part, seen)
                result = {x + y for x in result for y in values}
                if len(result) > 100:
                    return set()
            return result
        if isinstance(n, ast.Call) and names_of(n.func) & {"compile"}:
            return constants(call_arg(n, "source"), seen)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "decode":
            # codecs.decode(constant, "rot13" or "utf-8")
            if len(n.args) >= 1:
                import codecs
                result = set()
                encodings = constants(n.args[1], seen) if len(n.args) > 1 else {"utf-8"}
                for value in constants(n.args[0], seen):
                    for encoding in encodings:
                        try:
                            decoded = codecs.decode(value, encoding)
                        except (LookupError, UnicodeError, TypeError, ValueError):
                            continue
                        if isinstance(decoded, str):
                            result.add(decoded)
                return result
        return set()

    def names_of(f):
        if isinstance(f, ast.Name):
            return {f.id, aliases.get(f.id, f.id)}
        if isinstance(f, ast.Attribute):
            return {f.attr}
        if isinstance(f, ast.Call):
            # getattr(module, "import_module")
            if isinstance(f.func, ast.Name) and f.func.id == "getattr" and len(f.args) >= 2:
                return constants(f.args[1])
        return set()

    def call_arg(call, keyword):
        if call.args:
            return call.args[0]
        for k in call.keywords:
            if k.arg == keyword:
                return k.value
        return None

    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        called = names_of(n.func)
        if called & {"import_module", "__import__", "find_spec"}:
            for value in sorted(constants(call_arg(n, "name"))):
                if value.startswith("."):
                    for k in n.keywords:
                        if k.arg == "package":
                            for package in sorted(constants(k.value)):
                                out.append((package + "." + value.lstrip("."), False))
                else:
                    out.append((value, False))
        elif "run_module" in called:
            for value in sorted(constants(call_arg(n, "mod_name"))):
                out.append((value, False))
        elif called & {"run_path", "spec_from_file_location", "SourceFileLoader"}:
            if "run_path" in called:
                locations = constants(call_arg(n, "path_name"))
            else:
                location = n.args[1] if len(n.args) > 1 else next((k.value for k in n.keywords if k.arg in ("location", "path")), None)
                locations = constants(location)
            for value in sorted(locations):
                normalized = value.replace("\\", "/")
                if normalized.endswith(".py"):
                    normalized = normalized[:-3]
                    normalized = normalized[2:] if normalized.startswith("./") else normalized
                    if normalized.endswith("/__init__"):
                        normalized = normalized[:-len("/__init__")]
                    out.append((normalized.replace("/", "."), True))
                    out.append((normalized.replace("/", "."), False))
        elif called & {"exec", "eval"}:
            keyword = "object" if "exec" in called else "source"
            for value in sorted(constants(call_arg(n, keyword))):
                if depth < 8:
                    out.extend(_h7_imports(value.encode("utf-8"), path, depth + 1))
    return tuple(out)


@functools.lru_cache(maxsize=2048)
def _h7_cached_findings(data: bytes, guarded: bool) -> tuple:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return tuple(_h7_ast_findings(data, guarded))


def _h7_helpers(root, commit: str) -> dict:
    """Local modules reachable through imports from guarded files, mapped to their source bytes."""
    cp = subprocess.run(["git", "ls-tree", "-r", "-z", commit], cwd=root, capture_output=True)
    if cp.returncode:
        raise RuntimeError(f"cannot list files in {commit}")
    files = {}
    for entry in cp.stdout.decode("utf-8", "surrogateescape").split("\0"):
        if not entry:
            continue
        meta, path = entry.split("\t", 1)
        mode, typ, oid = meta.split()
        if typ == "blob" and path.endswith(".py"):
            files[path] = oid
    folded = {path.casefold(): path for path in files}
    pending = [path for path in files if _h7_guarded(path)]
    seen = set(pending)
    helpers = {}
    blobs = {}

    proc = subprocess.Popen(["git", "cat-file", "--batch"], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        while pending:
            path = pending.pop()
            oid = files[path]
            if oid not in blobs:
                proc.stdin.write((oid + "\n").encode())
                proc.stdin.flush()
                header = proc.stdout.readline().decode().split()
                if len(header) != 3:
                    raise RuntimeError(f"cannot read {commit}:{path}")
                size = int(header[2])
                blobs[oid] = proc.stdout.read(size)
                proc.stdout.read(1)
            data = blobs[oid]
            if not _h7_guarded(path):
                helpers[path] = data
            for module, relative in _h7_imports(data, path):
                parts = module.split(".")
                for count in range(1, len(parts) + 1):
                    stem = "/".join(parts[:count])
                    roots = [stem] if relative else [stem, "python/" + stem]
                    if not relative:
                        roots.append("scripts/" + stem)
                    for base in roots:
                        for candidate in (base + ".py", base + "/__init__.py"):
                            found = files.get(candidate) and candidate or folded.get(candidate.casefold())
                            if found and found not in seen:
                                seen.add(found)
                                pending.append(found)
    finally:
        proc.stdin.close()
        proc.stdout.close()
        proc.wait()
    return helpers


@functools.lru_cache(maxsize=4096)
def _h7_lines(data: bytes) -> frozenset:
    return frozenset(line.strip() for line in data.splitlines() if line.strip())


def _h7_line_similarity(a: bytes, b: bytes) -> float:
    """Dice similarity of nonempty lines; linear in the file sizes."""
    x, y = _h7_lines(a), _h7_lines(b)
    if not x or not y:
        return 0.0
    return 2 * len(x & y) / (len(x) + len(y))


def _h7_same_structure(before: bytes, after: bytes) -> bool:
    """True when an edit keeps the names and layout of the previous guarded file."""
    def shape(data):
        import tokenize as tk
        result = []
        try:
            for t in tk.tokenize(io.BytesIO(data).readline):
                if t.type == tk.NAME:
                    result.append(t.string)
        except (tk.TokenError, IndentationError, SyntaxError):
            return set()
        return set(result)
    x, y = shape(before), shape(after)
    if not x or not y:
        return False
    return _h7_line_similarity(before, after) >= 0.6 or 2 * len(x & y) / (len(x) + len(y)) >= 0.6


def _h7_containment(source: bytes, candidate: bytes) -> float:
    """Fraction of source lines retained in candidate."""
    x, y = _h7_lines(source), _h7_lines(candidate)
    if not x:
        return 0.0
    return len(x & y) / len(x)


def h7_safety():
    """Check that guarded files and their helpers cannot load the RV diffusion hook.

    In guarded files and helpers, H7 bans the modules pydoc, runpy, pickle, marshal, copyreg,
    zipimport, shelve, attr._funcs, code, codeop, and importlib.machinery in every import form,
    including constant dynamic imports. _pickle is banned in every import form as well; it is not
    a scope limit. Calls to load_module, exec_module, and get_code on any receiver, the
    importlib.machinery loader classes, and pkgutil.get_loader/find_loader are also banned.
    Dictionary lookups through operator.getitem or a constant getattr of a dictionary method
    are covered by the constant-key lookup rule.
    Star imports from banned modules or from modules containing banned triggers also fail closed.
    A constant-key lookup on any receiver fails closed when the key names a banned trigger or a
    ForwardRef internal; this includes subscripts and dictionary or mapping lookup methods.

    Import allowlist: guarded files and helpers may import only the top-level modules in
    _H7_IMPORT_ALLOWLIST, derived by AST from the modules those files import. This applies to
    plain, from, aliased, star, and constant importlib.import_module/__import__ imports.
    Relative imports are allowed because they stay within the local package, whose imported
    modules are scanned as helpers. The python.* package is allowed for the same reason.
    gvd.* is not on the allowlist and fails closed; existing rules against the RV diffusion
    hook still apply. An allowlisted module does not exempt anything banned by other rules.

    Execution-sink audit: reviewed the AST imports and member uses across all 59 allowlisted
    modules. Closely audited ctypes (pythonapi and loading the Python DLL), subprocess and os
    (running Python with -c or a constant script path), importlib (imports and loaders),
    inspect and typing (annotation evaluation), types (code and function construction),
    torch, yaml, and numpy (deserialization). Also reviewed onnx, onnxruntime, ultralytics,
    torchvision, sys, logging, functools, copy, zipfile, gzip, shutil, and socket for loading
    or execution. The remaining allowlisted modules are local package code or provide general
    data, math, concurrency, system, or I/O utilities.

    Threat model: H7 is a static tripwire for direct and lightly obfuscated loads, not a
    sandbox. Only named public stdlib/attrs APIs and constant keys or attributes are in scope.
    Anything that needs computed names, containers, parameters or callbacks is a scope limit
    by definition. Deliberate reflective evasion is a documented scope limit, the same as for
    python/other.py. This includes operator.attrgetter/itemgetter, modules aliased through
    containers or function parameters, dynamic dict keys or sys.modules lookups, getattr
    through a container, computed-name annotation reads, and callbacks from unguarded
    modules. It also includes ForwardRef objects taken out of a union or another container
    and evaluated with the public .evaluate() method. Generic .evaluate() is not banned.
    Breaker's forwardref_extracted_union repro is still blocked because it uses ._evaluate.
    Also out of scope: **kwargs passed to private inspect signature helpers, inspect.Signature
    subclasses, or functools.partial(inspect.signature, ...).
    Further scope limits: logging.config._resolve, mock.patch .temp_original,
    operator.methodcaller, inspect.getmembers, and zips built at runtime.
    Also out of scope: iterating a dictionary with items(), a key assigned more than once, and
    a custom __reduce__ invoked through copy. Accepted false positive: reading an unrelated
    dictionary with a key such as 'get_type_hints' fails closed.

    H7 is a review tripwire against accidental or plausible hook loads, not a sandbox.
    Deliberate evasion through reflection, re-exported modules (Breaker r411 groups 1–5),
    interpreters (sh -c, os.popen), FFI (dlsym/cast, find_library('c').system) or
    deserializers is out of scope, because anyone who could write it could also edit H7.
    Review is the boundary. New bar: a finding counts only if a non-malicious contributor
    might plausibly write it and it loads the hook without H7 noticing.
    """
    def read_blob_quiet(commit, path):
        cp = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
        return cp.stdout if cp.returncode == 0 else None

    bad = []
    for p in (ROOT / "python").rglob("*.py"):
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module:
                mods = [n.module]
            if any(m.casefold() == "gvd" or m.casefold().startswith("gvd.") for m in mods):
                bad.append(str(p.relative_to(ROOT)))
    check("H7 nothing under python/ imports gvd.*", not bad, str(bad[:3]))
    ref, how = weights_parent()
    parent_ok = ref is not None
    if parent_ok:  # F2: say which base was diffed on a pass too (the pinned sha can go stale; a silent downgrade is what N11 forbids)
        print(f"INFO H7 weights parent = {ref} via {how}", flush=True)
    if not parent_ok:
        ref = BASE_SHA
        # N11: without the weights parent the forbidden set silently loses model.py/lock.py/fallback.py/data.py. Never silent.
        why = f"weights parent not reachable ({how}); the model/lock/fallback/data guard cannot be checked"
        if require_live():
            check("H7 weights parent reachable: REQUIRED under GVD_REQUIRE_LIVE=1", False, why)
        else:
            print(f"NOT CHECKED H7 weights-parent half (model.py/lock.py/fallback.py/data.py untouched): {why}", flush=True)
    # consolidated branch (gvd/rv-diff-lora-main = origin/main + #361/#362/#366/#368 + #369/#370 conditioning): the stacked-branch
    # scope guard is measured against origin/main, the base this PR merges into, not the old #362 weights parent.
    main_base = subprocess.run(["git", "merge-base", "HEAD", "origin/main"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    scope_how = "merge-base with origin/main"
    if not main_base:
        main_base = _main_base_from_history()
        scope_how = "common ancestor with origin/main from commit history"
        if not main_base:
            scope_how = "fallback base; origin/main history unavailable"
    ref = main_base or ref
    print(f"INFO H7 scope base = {ref} ({scope_how})", flush=True)
    # -z keeps unusual paths unquoted. Renames and copies carry two paths: source and destination.
    cp = subprocess.run(["git", "diff", "--name-status", "-z", "--find-renames", "--find-copies", "--no-ext-diff", "--ignore-submodules=none", ref, "HEAD"],
                        cwd=ROOT, capture_output=True)
    if cp.returncode != 0:
        cannot_run("H7 diff vs parent", f"git object {ref} not available (shallow checkout? CI needs fetch-depth: 0)")
        return
    fields = cp.stdout.decode("utf-8", "surrogateescape").split("\0")
    rows = []
    i = 0
    while i < len(fields) and fields[i]:
        status = fields[i]
        count = 2 if status.startswith(("R", "C")) else 1
        paths = fields[i + 1:i + 1 + count]
        if len(paths) != count or not all(paths):
            check("H7 diff vs parent", False, "incomplete git diff --name-status output")
            return
        rows.append([status, *paths])
        i += 1 + count
    names = {n for r in rows for n in r[1:]}
    modified = {n for r in rows if not r[0].startswith("A") for n in r[1:]}
    # vs the weights parent (#362, merge-base) when it is reachable: this branch must not touch the model / lock / fallback / data modules either
    forbidden = {"python/viz/rv_far_view.py", "gvd/rv_diffuse/checkpoints.json", "python/run_vision.py"}
    if parent_ok:
        forbidden |= {"gvd/rv_diffuse/model.py", "gvd/rv_diffuse/lock.py", "gvd/rv_diffuse/fallback.py", "gvd/rv_diffuse/data.py"}
    # The file-scope freeze came from the RV smoother hook PR (#429). Enforce it on branches
    # that change the diffusion implementation or its preview call site. Every branch still
    # has to pass the python/ -> gvd.* import guard above and the content guard below.
    # Without a readable common history, fail closed and enforce the original freeze.
    def windows_path(n):
        # Windows ignores case and trailing dots/spaces in path components.
        return "/".join(part.rstrip(" .").casefold() for part in n.replace("\\", "/").split("/"))

    diffusion_branch = not main_base or any(
        windows_path(n).startswith("gvd/rv_diffuse/") or windows_path(n) in ("gvd/rv_diffuse", "scripts/rv_far_preview.py")
        for n in names
    )

    # Without rename detection a rename is a deletion plus an addition. Keep the rename-aware
    # diff above as well so copy sources and destinations retain their isolation checks.
    plain = subprocess.run(["git", "diff", "--name-status", "-z", "--no-renames", "--no-ext-diff", "--ignore-submodules=none", ref, "HEAD"],
                           cwd=ROOT, capture_output=True)
    guarded_changes = []
    if plain.returncode != 0:
        guarded_changes.append("cannot read diff without rename detection")
    else:
        pf = plain.stdout.decode("utf-8", "surrogateescape").split("\0")
        if pf and pf[-1] == "":
            pf.pop()
        if len(pf) % 2 or any(not x for x in pf):
            guarded_changes.append("incomplete diff without rename detection")
        else:
            pairs = list(zip(pf[0::2], pf[1::2]))
            deleted = any(st == "D" and _h7_guarded(windows_path(path)) for st, path in pairs)
            transferred = {r[-1] for r in rows if r[0].startswith(("R", "C"))}
            copied_to = set()
            pending_copies = [(st, path) for st, path in pairs
                              if st in ("A", "M") and _h7_guarded(windows_path(path))]
            if pending_copies:
                head_tree = subprocess.run(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=ROOT, capture_output=True)
                base_tree = subprocess.run(["git", "ls-tree", "-r", "-z", ref], cwd=ROOT, capture_output=True)
                if head_tree.returncode or base_tree.returncode:
                    guarded_changes.append("cannot read trees to check copies into guarded files")
                else:
                    def entries(cp):
                        out = {}
                        for entry in cp.stdout.decode("utf-8", "surrogateescape").split("\0"):
                            if entry:
                                meta, path = entry.split("\t", 1)
                                out[path] = meta.split()[2]
                        return out
                    head_blobs, base_blobs = entries(head_tree), entries(base_tree)
                    for st, path in pending_copies:
                        blob = head_blobs.get(path)
                        if blob is None:
                            continue
                        if st == "A":
                            if any(other != path and oid == blob for other, oid in head_blobs.items()) or any(
                                    other != path and oid == blob for other, oid in base_blobs.items()):
                                copied_to.add(path)
                            if path not in copied_to:
                                # A deleted file moved here and partly rewritten may be below git's rename threshold.
                                new = read_blob_quiet("HEAD", path)
                                if new is None:
                                    guarded_changes.append(f"cannot read {path} to check copies")
                                elif new.strip():
                                    new_lines = _h7_lines(new)
                                    for other in sorted(base_blobs):
                                        if other == path or other in head_blobs or not other.casefold().endswith((".py", ".pyw")):
                                            continue
                                        old = read_blob_quiet(ref, other)
                                        if old and len(new_lines & _h7_lines(old)) >= 2 and _h7_line_similarity(old, new) >= 0.4:
                                            copied_to.add(path)
                                            break
                        else:
                            # Replacing an existing guarded file with the contents of a moved file.
                            if any(base_oid == blob and other not in head_blobs
                                   for other, base_oid in base_blobs.items()):
                                copied_to.add(path)
                            else:
                                new = read_blob_quiet("HEAD", path)
                                before = read_blob_quiet(ref, path)
                                if new is None:
                                    guarded_changes.append(f"cannot read {path} to check copies")
                                elif new.strip():
                                    if any(other != path and oid == blob for other, oid in base_blobs.items()):
                                        copied_to.add(path)
                                    elif any(other != path and oid == blob for other, oid in head_blobs.items()):
                                        # A new file duplicating a guarded file can be a snapshot of an ordinary edit.
                                        # Block when the guarded file was rewritten rather than retaining its identifiers.
                                        if before is None or not _h7_same_structure(before, new):
                                            copied_to.add(path)
                                    if path not in copied_to:
                                        new_lines = _h7_lines(new)
                                        before_score = _h7_line_similarity(before, new) if before is not None else 0.0
                                        for other, base_oid in base_blobs.items():
                                            if other == path or not other.endswith((".py", ".pyw")):
                                                continue
                                            if other not in head_blobs:
                                                old = read_blob_quiet(ref, other)  # moved and edited
                                            elif other.startswith("python/") or other.startswith("outside/") or other.startswith("scripts/"):
                                                old = read_blob_quiet(ref, other)  # copied and edited
                                            else:
                                                continue
                                            if not old or not old.strip():
                                                continue
                                            shared = new_lines & _h7_lines(old)
                                            if len(shared) < 2:
                                                continue
                                            score = _h7_line_similarity(old, new)
                                            retained = _h7_containment(old, new)
                                            # The destination must derive from the other file more than from its own past.
                                            if (score >= 0.6 or (retained >= 0.8 and other not in head_blobs)) and \
                                                    max(score, retained if other not in head_blobs else score) > before_score:
                                                copied_to.add(path)
                                                break
                                        if path not in copied_to:
                                            # Source added or modified in the same commit.
                                            for other, oid in head_blobs.items():
                                                if other == path or other in base_blobs and base_blobs[other] == oid:
                                                    continue
                                                if not other.endswith((".py", ".pyw")):
                                                    continue
                                                old = read_blob_quiet("HEAD", other)
                                                if old and len(new_lines & _h7_lines(old)) >= 2:
                                                    score = _h7_line_similarity(old, new)
                                                    if score >= 0.8 and score > before_score:
                                                        copied_to.add(path)
                                                        break
            for st, path in pairs:
                if not _h7_guarded(windows_path(path)):
                    continue
                if st in ("D", "T"):
                    guarded_changes.append(f"{st} {path}")
                elif st == "M" and path in copied_to:
                    guarded_changes.append(f"{st} {path}")
                elif st == "A" and (windows_path(path) in _H7_GUARDED_FILES or path in transferred or path in copied_to or deleted):
                    guarded_changes.append(f"{st} {path}")
    check("H7 guarded files are not deleted or renamed", not guarded_changes, str(guarded_changes))

    if diffusion_branch:
        protected = sorted(n for n in modified if windows_path(n) in forbidden)
        check("H7 branch leaves rv_far_view.py / checkpoints.json / run_vision.py alone", not protected, str(protected))
        check("H7 no python/ file changed", not [n for n in modified if windows_path(n).startswith("python/")],
              "modified: " + str([n for n in modified if n.startswith("python/")]) + " (added, opt-in modules allowed: "
              + str(sorted(n for n in names - modified if n.startswith("python/"))) + ")")
    else:
        check("H7 branch leaves rv_far_view.py / checkpoints.json / run_vision.py alone", True,
              "not a diffusion change; import and content isolation still enforced")
        check("H7 no python/ file changed", True, "unrelated python/ changes allowed; import and content isolation still enforced")

    pydiff = subprocess.run(["git", "-c", "core.quotepath=true", "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--text", "--find-renames", "--src-prefix=a/", "--dst-prefix=b/", "--unified=0", "--ignore-submodules=none", ref, "HEAD", "--", ":(icase)python/"],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if pydiff.returncode != 0:
        check("H7 python/ content diff", False, f"git diff for {ref} could not be read")
        return
    def read_blob(commit, path):
        cp = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
        if cp.returncode != 0:
            # A gitlink records another repository's commit, not a local blob.
            entry = subprocess.run(["git", "ls-tree", commit, "--", path], cwd=ROOT, capture_output=True)
            if entry.returncode == 0 and entry.stdout.startswith(b"160000 "):
                return b""
            raise RuntimeError(f"cannot read {commit}:{path}")
        return cp.stdout

    leaked = []
    current_file = ""
    in_hunk = False
    executable = None
    line_no = 0

    def diff_path(value):
        value = value.rstrip("\t")
        if value.startswith('"') and value.endswith('"'):
            import codecs
            raw, _ = codecs.escape_decode(value[1:-1].encode("utf-8"))
            value = raw.decode("utf-8", "surrogateescape")
        return value[2:] if value.startswith("b/") else None

    for line in pydiff.stdout.split("\n"):
        if line.startswith("diff --git "):
            in_hunk = False
            executable = None
        elif not in_hunk and line.startswith("+++ "):
            current_file = line[4:]
            path = diff_path(current_file)
            if path is not None and path.casefold().endswith((".py", ".pyw")):
                try:
                    executable = _h7_content_lines(read_blob("HEAD", path))
                except RuntimeError:
                    executable = None
        elif line.startswith("@@ "):
            in_hunk = True
            match = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            line_no = int(match.group(1)) if match else 0
        elif in_hunk and line.startswith("+"):
            scanned = line[1:]
            if executable is not None and 1 <= line_no <= len(executable):
                scanned = executable[line_no - 1]
            line_no += 1
            if any(token in scanned for token in ("rv_diffuse", "SmoothHook", "gvd.rv_")) or _h7_forbidden(scanned):
                leaked.append(f"{current_file}: {line[1:].strip()}")
        elif in_hunk and line.startswith(" "):
            line_no += 1
    check("H7 python/ changes do not reference RV diffusion", not leaked, str(leaked[:3]))

    from collections import Counter

    ast_leaks = []

    guarded_index = None
    try:
        for row in rows:
            status, dst = row[0], row[-1]
            if status.startswith("D") or not dst.casefold().startswith("python/"):
                continue
            src = row[1]
            guarded = _h7_guarded(dst) or (status.startswith("R") and _h7_guarded(src))
            if not guarded and dst.casefold().endswith((".py", ".pyw")):
                # A new copy of a guarded file carries that file's guarded status.
                # An existing independent file is treated as a copy only if this change replaced
                # most of its content with content from a guarded file.
                data = read_blob_quiet("HEAD", dst)
                if data is not None:
                    if guarded_index is None:
                        guarded_index = []
                        for commit in ("HEAD", ref):
                            listing = subprocess.run(["git", "ls-tree", "-r", "-z", commit], cwd=ROOT, capture_output=True)
                            if listing.returncode:
                                raise RuntimeError(f"cannot list files in {commit}")
                            for entry in listing.stdout.decode("utf-8", "surrogateescape").split("\0"):
                                if not entry:
                                    continue
                                meta, other = entry.split("\t", 1)
                                if _h7_guarded(windows_path(other)) and other.casefold().endswith(".py"):
                                    src_data = read_blob_quiet(commit, other)
                                    if src_data and (other, src_data) not in guarded_index:
                                        guarded_index.append((other, src_data))
                    before = None
                    if not status.startswith(("A", "C")):
                        before = read_blob_quiet(ref, src)
                    for other, src_data in guarded_index:
                        if other == dst:
                            continue
                        copied = _h7_line_similarity(src_data, data) >= 0.6 or _h7_containment(src_data, data) >= 0.8
                        if not copied:
                            continue
                        if before is not None and _h7_line_similarity(before, data) >= _h7_line_similarity(src_data, data):
                            continue
                        guarded = True
                        break
            current = _h7_ast_findings(read_blob("HEAD", dst), guarded)
            if not current:
                continue
            previous = []
            if not status.startswith(("A", "C")) and src.startswith("python/"):
                previous = _h7_ast_findings(read_blob(ref, src), _h7_guarded(src))
            remaining = Counter((kind, value) for kind, value, _ in previous)
            for kind, value, line in current:
                key = (kind, value)
                if remaining[key]:
                    remaining[key] -= 1
                else:
                    ast_leaks.append(f"{dst}:{line}: {kind}: {value[:300]}")
        if rows:
            helpers = _h7_helpers(ROOT, "HEAD")
            old_helpers = None
            for path, data in sorted(helpers.items()):
                current = _h7_cached_findings(data, True)
                if not current:
                    continue
                if old_helpers is None:
                    old_helpers = _h7_helpers(ROOT, ref)
                previous = _h7_cached_findings(old_helpers[path], True) if path in old_helpers else ()
                remaining = Counter((kind, value) for kind, value, _ in previous)
                for kind, value, line in current:
                    key = (kind, value)
                    if remaining[key]:
                        remaining[key] -= 1
                    else:
                        ast_leaks.append(f"{path}:{line}: helper imported by guarded file: {kind}: {value[:300]}")
    except (RuntimeError, RecursionError) as exc:
        ast_leaks.append(str(exc) or type(exc).__name__)
    check("H7 python/ AST does not load RV diffusion", not ast_leaks, str(ast_leaks[:3]))

    link_leaks = []
    try:
        tree = subprocess.run(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=ROOT, capture_output=True)
        if tree.returncode:
            raise RuntimeError("cannot list HEAD for symlink check")
        entries = {}
        for entry in tree.stdout.decode("utf-8", "surrogateescape").split("\0"):
            if entry:
                meta, path = entry.split("\t", 1)
                entries[path] = meta.split()[0]
        folded_links = {windows_path(path): path for path, mode in entries.items() if mode == "120000"}

        def forbidden_link(path):
            resolved = windows_path(path)
            return resolved in ("gvd", "gvd/rv_diffuse") and resolved != "" or \
                resolved.startswith("gvd/rv_diffuse/") or "rv_diffuse" in resolved

        def read_link(path):
            target = read_blob_quiet("HEAD", path)
            if target is None:
                raise RuntimeError(f"{path}: unreadable symlink")
            return target.decode("utf-8", "surrogateescape").replace("\\", "/")

        for path, mode in sorted(entries.items()):
            if mode != "120000":
                continue
            where = windows_path(path)
            # Importable links: repository root, python/, and scripts/. Other links are followed
            # when one of these points through them.
            if "/" in where and not where.startswith(("scripts/", "python/")):
                continue
            text = read_link(path)
            pending = ([] if text.startswith("/") else path.split("/")[:-1]) + text.split("/")
            done = []
            hops = 0
            reached = False
            loop = False
            while pending:
                part = pending.pop(0)
                if part in ("", "."):
                    continue
                if part == "..":
                    if done:
                        done.pop()
                    continue
                done.append(part)
                current = "/".join(done)
                if forbidden_link(current) and windows_path(current) != "gvd":
                    reached = True
                    break
                link = current if entries.get(current) == "120000" else folded_links.get(windows_path(current))
                if link is not None:
                    hops += 1
                    if hops > 40:
                        loop = True
                        break
                    target = read_link(link)
                    prefix = [] if target.startswith("/") else link.split("/")[:-1]
                    pending = prefix + target.split("/") + pending
                    done = []
            dest = "/".join(done)
            if not reached and dest in entries and entries[dest] != "120000":
                data = read_blob_quiet("HEAD", dest)
                if data and (_h7_forbidden(data) or b"rv_diffuse" in data.lower()):
                    reached = True
            if reached:
                link_leaks.append(f"{path} -> {text}")
            elif loop:
                link_leaks.append(f"{path} -> {text} (symlink loop)")
    except (RuntimeError, OSError) as exc:
        link_leaks.append(str(exc) or type(exc).__name__)
    check("H7 scripts/ and python/ symlinks do not reach RV diffusion", not link_leaks, str(link_leaks[:3]))


def _load_P():
    import rv_far_preview as P

    return P


def h9_cli():
    P = _load_P()
    a = P.parse_args(["--clip", "x", "--out", "y", "--start", "0"])
    check("H9 defaults off / 1 / 0 / None", (a.rv_smooth, a.rv_smooth_steps, a.rv_smooth_budget_s, a.rv_smooth_weights) == ("off", 1, 0.0, None), str(a))
    b = P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--rv-smooth", "lcm", "--rv-smooth-steps", "4", "--rv-smooth-budget-s", "2.5"])
    check("H9 flags parse", (b.rv_smooth, b.rv_smooth_steps, b.rv_smooth_budget_s) == ("lcm", 4, 2.5))
    for bad in (["--rv-smooth", "foo"], ["--rv-smooth-steps", "5"], ["--rv-smooth-steps", "0"]):
        import contextlib
        import io

        try:
            with contextlib.redirect_stderr(io.StringIO()):
                P.parse_args(["--clip", "x", "--out", "y", "--start", "0"] + bad)
            ok = False
        except SystemExit:
            ok = True
        check(f"H9 rejects {' '.join(bad)}", ok)


def _fixture():
    import test_rv_far_preview as T

    tmp = Path(tempfile.mkdtemp(prefix="rvhook_"))
    return tmp, T.build_clip(tmp)


def h1_c1_render():
    try:
        import cv2  # noqa: F401
    except ImportError:
        cannot_run("H1/C1", "cv2 not installed")
        return
    import shutil

    P = _load_P()
    tmp, clip_dir = _fixture()
    try:
        clip = P.Clip(clip_dir)
        road = P.road_classes(clip.sem)
        chase = P.make_chase(320, 180)
        base_mod = None
        cp = subprocess.run(["git", "show", f"{BASE_SHA}:scripts/rv_far_preview.py"], cwd=ROOT, capture_output=True)
        if cp.returncode == 0:
            import types

            base_mod = types.ModuleType("rv_far_preview_base")
            base_mod.__file__ = str(ROOT / "scripts" / "rv_far_preview.py")  # so ROOT inside the base source resolves to this checkout
            sys.modules["rv_far_preview_base"] = base_mod
            exec(compile(cp.stdout.decode("utf-8"), base_mod.__file__, "exec"), base_mod.__dict__)
        else:
            cannot_run(f"H1 vs base {BASE_SHA}", f"git object {BASE_SHA} not available (shallow checkout? CI needs fetch-depth: 0)")
        results = {}
        base_cmp = []  # per-render result of the in-process comparison with the base source
        for kind in ("plain", "enh"):
            enh_new = enh_old = enh_none = None
            Bc = base_mod.Clip(clip_dir) if base_mod else None
            if kind == "enh":
                enh_new = P.make_enhance(clip)
                P.warm_memory(clip, enh_new, 0, 3, "all", road)
                enh_none = P.make_enhance(clip)
                P.warm_memory(clip, enh_none, 0, 3, "all", road)
                if base_mod:
                    enh_old = base_mod.make_enhance(Bc)
                    base_mod.warm_memory(Bc, enh_old, 0, 3, "all", road)
            for k in (3, 4, 5):
                img_a, m_a = P.render_tick(clip, k, chase, None, "all", road, "green", 10.0, enh=enh_new)
                img_n, m_n = P.render_tick(clip, k, chase, None, "all", road, "green", 10.0, enh=enh_none, smoother=None)
                results[(kind, k)] = hashlib.md5(img_a.tobytes()).hexdigest()
                ma = {x: y for x, y in m_a.items() if x not in TIMING_KEYS}
                mn = {x: y for x, y in m_n.items() if x not in TIMING_KEYS}
                check(f"H1 {kind} tick {k}: smoother=None == omitted (image + metrics)", np.array_equal(img_a, img_n) and ma == mn and "rv_smooth" not in m_n)
                if base_mod:
                    img_b, m_b = base_mod.render_tick(Bc, k, chase, None, "all", road, "green", 10.0, enh=enh_old)
                    mb = {x: y for x, y in m_b.items() if x not in TIMING_KEYS}
                    same = img_a.tobytes() == img_b.tobytes() and ma == mb
                    base_cmp.append(same)
                    check(f"H1 {kind} tick {k}: byte-identical to base {BASE_SHA} (image + metrics)", same)
        import cv2

        gold = golden_for(np.__version__, cv2.__version__) if sys.platform == "linux" else None
        if gold is not None:
            golden_verdict(results, gold, base_cmp, f"numpy {np.__version__} cv2 {cv2.__version__}")
        else:
            # not a skip: the golden is a per-build table; the byte-identical-to-base check above is the env-independent proof (it FAILS, never skips, when the base is missing under GVD_REQUIRE_LIVE=1)
            print(f"INFO H1 frozen golden md5: no table for {sys.platform} numpy {np.__version__} cv2 {cv2.__version__}; the in-process render vs base {BASE_SHA} is the flag-off proof", flush=True)
            check("H1 base comparison ran in this env (6 renders compared with the base source)", base_mod is not None, f"{len(results)} renders")
        # CLI: explicit --rv-smooth off == flag omitted
        frames = {}
        for tag, extra in (("omit", []), ("off", ["--rv-smooth", "off"])):
            out = tmp / f"cli_{tag}"
            cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_far_preview.py"), "--clip", str(clip_dir), "--out", str(out), "--start", "3",
                                 "--frames", "3", "--width", "480", "--height", "270", "--target-fps", "30"] + extra, capture_output=True, text=True,
                                env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
            if cp.returncode != 0:
                check(f"H1 CLI {tag} runs", False, cp.stderr[-300:])
                return
            frames[tag] = [p.read_bytes() for p in sorted((out / "frames").glob("*.png"))]
        check("H1 CLI '--rv-smooth off' frames byte-identical to the flag omitted", frames["omit"] and frames["omit"] == frames["off"], f"{len(frames['omit'])} frames")

        # C1: call site before overlays, tri mask from layers, metrics only when on, memory ingestion unchanged
        class Spy(Fake):
            def __init__(self):
                super().__init__("paint")
                self.tri_seen = None
                self.img_seen = None

        class SpyHook:
            def __init__(self):
                self.fake = Spy()
                self.last = {"status": "applied"}

            def apply(self, img, tri, elapsed_s=0.0, lock=None):
                self.fake.tri_seen, self.fake.img_seen, self.lock_seen = tri.copy(), img.copy(), None if lock is None else lock.copy()
                self.elapsed = elapsed_s
                return self.fake.smooth(img, tri)

        enh_on = P.make_enhance(clip)
        P.warm_memory(clip, enh_on, 0, 3, "all", road)
        enh_off = P.make_enhance(clip)
        P.warm_memory(clip, enh_off, 0, 3, "all", road)
        spy = SpyHook()
        img_on, m_on = P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0, enh=enh_on, smoother=spy)
        img_off, m_off = P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0, enh=enh_off)
        L = enh_on.last
        tri = spy.fake.tri_seen
        want = np.full(L["observed"].shape, UNKNOWN, np.uint8)
        want[L["memory"] | L["sky"]] = MEMORY  # sky is MEMORY like tri_from_pair / data.tri_from_masks
        want[L["observed"]] = VALID
        check("C1 tri mask: observed->VALID, memory and sky->MEMORY, rest UNKNOWN (data.tri_from_masks)", np.array_equal(tri, want) and (tri == VALID).any())
        solid = np.all(img_on == (50, 60, 70), axis=2)
        drawn = L["observed"] | L["memory"] | L["sky"]
        check("C1 lock mask handed to the hook = locked px (observed|memory|sky, layers {1,3,4}), bool HxW",
              spy.lock_seen is not None and spy.lock_seen.dtype == np.bool_ and np.array_equal(spy.lock_seen, drawn) and drawn.sum() > (tri == VALID).sum(), str(drawn.mean()))
        check("C1 hook output is the scene; overlays (ribbon/HUD) are drawn AFTER it", 0.2 < solid.mean() < 1.0 and not np.array_equal(img_on, img_off), f"solid {solid.mean():.3f}")
        check("C1 hook input is the scene without overlays (differs from the finished frame, same size)",
              spy.fake.img_seen.shape == img_on.shape and bool((spy.fake.img_seen != img_off).any()))
        check("C1 metrics carry rv_smooth only when on", "rv_smooth" in m_on and "rv_smooth" not in m_off)
        check("C1 world memory ingestion identical with the hook on", len(enh_on.memory) == len(enh_off.memory))
        check("C1 elapsed time handed to the hook", spy.elapsed >= 0.0)
        # legacy (no enh) path: tri from sc.observed
        spy2 = SpyHook()
        P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0, smoother=spy2)
        t2 = spy2.fake.tri_seen
        check("C1 plain path: tri has only VALID/UNKNOWN", set(np.unique(t2).tolist()) <= {UNKNOWN, VALID} and (t2 == VALID).any())

        # C2: end to end through main(): flag on with a fake smoother (patched make_hook) vs the failure path with real (absent) weights
        import cv2

        def run_main(tag, extra):
            out = tmp / f"main_{tag}"
            P.main(["--clip", str(clip_dir), "--out", str(out), "--start", "3", "--frames", "3", "--width", "480", "--height", "270",
                    "--target-fps", "30"] + extra)
            return out

        orig = HK.make_hook
        HK.make_hook = lambda mode, **kw: HK.SmoothHook(mode, loader=lambda: Fake("paint"), **kw)
        try:
            out_on = run_main("on", ["--rv-smooth", "sdxs", "--rv-smooth-steps", "2", "--rv-smooth-budget-s", "30", "--rv-smooth-weights", "/x/w"])
        finally:
            HK.make_hook = orig
        import json

        mj = json.loads((out_on / "metrics.json").read_text())
        pngs = sorted((out_on / "frames").glob("*.png"))
        on_bytes = [p.read_bytes() for p in pngs]
        painted = float(np.all(cv2.imread(str(pngs[0])) == (70, 60, 50), axis=2).mean())  # BGR of the fake's (50, 60, 70)
        check("C2 main(--rv-smooth sdxs): every frame went through the hook, steps/budget recorded",
              mj.get("rv_smooth", {}).get("applied") == len(pngs) and mj["rv_smooth"]["steps"] == 2 and mj["rv_smooth"]["budget_s"] == 30.0 and mj["rv_smooth"]["weights"] == "/x/w", str(mj.get("rv_smooth")))
        check("C2 main: written frames carry the smoother output (differ from flag off, painted px present; VALID px kept raw by the guard)",
              on_bytes != frames["off"] and painted > 0.0 and mj["rv_smooth"]["guard_applied"] == len(pngs), f"painted {painted:.3f}")
        check("C2 main: per-frame metrics carry rv_smooth status", all(f.get("rv_smooth", {}).get("status", "").startswith("applied") for f in mj["frames"]))
        HK.make_hook = lambda mode, **kw: HK.SmoothHook(mode, loader=lambda: Fake("paint"), **kw)
        try:
            out_b = run_main("tiny_budget", ["--rv-smooth", "sdxs", "--rv-smooth-budget-s", "1e-9"])
        finally:
            HK.make_hook = orig
        import contextlib
        import io

        try:
            with contextlib.redirect_stderr(io.StringIO()):
                P.parse_args(["--clip", "x", "--out", "y", "--start", "0", "--rv-smooth-lock", "off"])
            gone = False
        except SystemExit:
            gone = True
        check("C2 the known-bad --rv-smooth-lock off mode is removed from the CLI", gone)
        mjb = json.loads((out_b / "metrics.json").read_text())
        fr_b = [p.read_bytes() for p in sorted((out_b / "frames").glob("*.png"))]
        check("C2 main: budget 1e-9 s -> elapsed time reaches the hook, every frame skipped, frames == flag off",
              mjb["rv_smooth"]["applied"] == 0 and mjb["rv_smooth"]["skipped_budget"] == len(fr_b) and fr_b == frames["off"], str(mjb["rv_smooth"]))
        cp = subprocess.run([sys.executable, str(ROOT / "scripts" / "rv_far_preview.py"), "--clip", str(clip_dir), "--out", str(tmp / "cli_fail"), "--start", "3",
                             "--frames", "3", "--width", "480", "--height", "270", "--target-fps", "30", "--rv-smooth", "sdxs",
                             "--rv-smooth-weights", str(tmp / "no_weights_here")], capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"})
        fr_fail = [p.read_bytes() for p in sorted((tmp / "cli_fail" / "frames").glob("*.png"))]
        check("C2 weights missing: exit 0, frames byte-identical to flag off, exactly one rv-smooth log line",
              cp.returncode == 0 and fr_fail == frames["off"] and cp.stdout.count("[GVD] rv-smooth: disabled") == 1, (cp.stdout + cp.stderr)[-200:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class BadOut(Fake):
    def __init__(self, kind):
        super().__init__("copy")
        self.kind = kind

    def smooth(self, rv, tri, steps=1):
        self.calls += 1
        if self.kind == "float01":
            return rv.astype(np.float32) / 255.0  # a 0..1 float output: same shape
        if self.kind == "int16":
            return rv.astype(np.int16)
        if self.kind == "chw":
            return np.transpose(rv, (2, 0, 1)).copy()  # 3xHxW
        if self.kind == "list":
            return rv.tolist()
        return rv[:-1]


def h6b_bad_output_is_refused():
    """M11 (Skeptic): the output dtype/shape validation is the ONLY thing between a bad smoother output and the lock composite."""
    rv, tri = frame(6)
    for kind in ("float01", "int16", "chw", "list", "short"):
        fk = BadOut(kind)
        h, log, _ = hook(fk)
        outs = [h.apply(rv, tri, lock=(tri != UNKNOWN)) for _ in range(3)]
        check(f"H6b bad smoother output ({kind}) -> raw frame object, one log line, disabled", all(o is rv for o in outs) and len(log.lines) == 1
              and h.stats["failed"] is True and fk.calls == 1, f"{len(log.lines)} lines, {fk.calls} calls")
        check(f"H6b bad smoother output ({kind}) is refused by the explicit output validation ('smoother returned ...'), not by a later exception", len(log.lines) == 1 and "smoother returned" in log.lines[0], str(log.lines))


def c3_render_lock_is_drawn_mask():
    """Fill / memory pixels come out byte-equal to the raw render through render_tick, and the lock handed to the hook is lock.drawn_mask(layers)."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        cannot_run("C3", "cv2 not installed")
        return
    import shutil

    from gvd.rv_diffuse.lock import drawn_mask

    P = _load_P()
    tmp, clip_dir = _fixture()
    try:
        clip = P.Clip(clip_dir)
        road = P.road_classes(clip.sem)
        chase = P.make_chase(480, 270)
        enh_on = P.make_enhance(clip)
        P.warm_memory(clip, enh_on, 0, 3, "all", road)
        enh_off = P.make_enhance(clip)
        P.warm_memory(clip, enh_off, 0, 3, "all", road)

        class PaintSpy(Fake):
            def smooth(self, rv, tri, steps=1):
                self.calls += 1
                return np.full_like(rv, (50, 60, 70))

        class Spy:
            def __init__(self):
                self.h = HK.SmoothHook("sdxs", loader=lambda: PaintSpy())
                self.last = self.h.last

            def apply(self, img, tri, elapsed_s=0.0, lock=None):
                self.lock = None if lock is None else lock.copy()
                out = self.h.apply(img, tri, elapsed_s, lock=lock)
                self.last = self.h.last
                return out

        spy = Spy()
        img_on, _ = P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0, enh=enh_on, smoother=spy)
        img_off, _ = P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0, enh=enh_off)
        L = enh_on.last
        want = drawn_mask(layers=L)
        check("C3 render_tick hands the hook lock.drawn_mask(layers) (one definition of drawn)", spy.lock is not None and np.array_equal(spy.lock, want))
        drawn = want
        same = np.all(img_on == img_off, axis=2)
        painted = np.all(img_on == (50, 60, 70), axis=2)
        # overlays (ribbon/HUD) are drawn after the hook on both renders and blend over the same underlying px, so on LOCKED px the finished frames are byte-equal
        check("C3 H5'' every LOCKED px (layers 1,3,4) of the finished frame is byte-equal to the flag-off render, whatever the smoother painted",
              bool(drawn.any()) and np.array_equal(img_on[drawn], img_off[drawn]) and not bool((painted & drawn).any()), f"locked {drawn.mean():.3f}")
        for name in ("memory", "sky"):
            m = np.asarray(L[name], bool)
            if m.any():
                check(f"C3 {name} px (fills/memory) never carry the smoother paint", not bool((painted & m).any()), f"{int(m.sum())} px")
        hole = np.asarray(L["hole"], bool)
        check("C3 layer 2 (renderer hole fill) stays FREE: hole px carry the smoother output (GVD ruling)", hole.any() and float((painted & hole).sum() / hole.sum()) > 0.5, f"hole {int(hole.sum())} px, painted {int((painted & hole).sum())}")
        check("C3 the free px (hole fill, shadow, unfilled) do carry the smoother output somewhere", bool((painted & ~drawn).any()))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def c4_layer2_free_through_hook():
    """GVD ruling: through render_tick the lock is exactly observed|memory|sky; layer 2 hole fill and shadow are not locked."""
    try:
        import cv2  # noqa: F401
    except ImportError:
        cannot_run("C4", "cv2 not installed")
        return
    import shutil

    P = _load_P()
    tmp, clip_dir = _fixture()
    try:
        clip = P.Clip(clip_dir)
        road = P.road_classes(clip.sem)
        chase = P.make_chase(480, 270)
        enh = P.make_enhance(clip)
        P.warm_memory(clip, enh, 0, 3, "all", road)
        seen = {}

        class Spy:
            last = {}

            def apply(self, img, tri, elapsed_s=0.0, lock=None):
                seen["lock"] = None if lock is None else lock.copy()
                return img

        P.render_tick(clip, 4, chase, None, "all", road, "green", 10.0, enh=enh, smoother=Spy())
        L = enh.last
        lk = seen.get("lock")
        want = L["observed"] | L["memory"] | L["sky"]
        fr = {k: round(float(np.asarray(L[k]).mean()), 4) for k in ("observed", "hole", "memory", "sky", "shadow")}
        check("C4 render lock == observed|memory|sky exactly", lk is not None and np.array_equal(lk, want), str(fr))
        hole = np.asarray(L["hole"], bool)
        check("C4 layer 2 hole fill px are not locked", lk is not None and bool(hole.any()) and not bool((lk & hole).any()), f"hole px {int(hole.sum())}")
        sh = np.asarray(L["shadow"], bool)
        check("C4 shadow px (layer 5) are not locked (fixture has shadow px, not vacuous)", lk is not None and bool(sh.any()) and not bool((lk & sh).any()), f"shadow px {int(sh.sum())}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class _StatusFake:
    """smooth(..., return_status=True) -> (out, status) like #361's follow-up; status given as dict / object / str."""

    def __init__(self, status, form="dict"):
        self.status, self.form, self.calls = status, form, 0

    def smooth(self, rv, tri, steps=1, return_status=False):
        self.calls += 1
        out = rv.copy()
        if not return_status:
            return out
        st = self.status
        if self.form == "obj":
            st = type("S", (), dict(st))()
        elif self.form == "str":
            st = st["status"]
        return out, st


class _LastStatusFake:
    """No return_status; publishes a fresh last_status object on every call (like #361's _note_status)."""

    def __init__(self, status):
        self._st, self.last_status, self.calls = status, None, 0

    def smooth(self, rv, tri, steps=1):
        self.calls += 1
        self.last_status = dict(self._st)
        return rv.copy()


def h10_swallowed_model_failure():
    """N1 (Skeptic #366, Major): #361's smooth() swallows model errors and returns rv, so the hook must detect the fallback itself, log once and disable."""
    from gvd.rv_diffuse import fallback as FB

    rv, tri = frame(5, 64, 64)
    lk = tri != UNKNOWN
    # (a) the REAL RVSmoother whose model path raises inside: smooth() returns rv, #361's counter ticks
    try:
        import torch  # noqa: F401
        from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    except ImportError:
        cannot_run("H10a real RVSmoother", "torch not installed")
    else:
        sm = RVSmoother(TinyBackbone(), strength=1.0)
        calls = []

        def boom(*a, **k):
            calls.append(1)
            raise ValueError("model exploded")

        sm._smooth_checked = boom
        FB.reset_fallback_stats()
        h, log, _ = hook(lambda: sm)
        outs = [h.apply(rv, tri, lock=lk) for _ in range(3)]
        check("H10a real smooth() raising inside: raw frames, hook FAILED (not applied), disabled after the first call (model entered once)",
              all(o is rv for o in outs) and h.last == {"status": "failed"} and h.stats["failed"] and h.stats["applied"] == 0 and len(calls) == 1, f"{h.stats} calls {len(calls)} last {h.last}")
        check("H10a exactly one log line, naming the fallback", len(log.lines) == 1 and "fell back" in log.lines[0], str(log.lines))
        # a healthy real smooth() is still 'applied'
        sm2 = RVSmoother(TinyBackbone(), strength=1.0)
        FB.reset_fallback_stats()
        h2, log2, _ = hook(lambda: sm2)
        o2 = h2.apply(rv, tri, lock=lk)
        check("H10a healthy real smooth(): applied, nothing logged", h2.stats["applied"] == 1 and not h2.stats["failed"] and not log2.lines and o2.shape == rv.shape, str(log2.lines))
    # (b) smooth(return_status=True): status dict / object / str, every reason
    for form in ("dict", "obj", "str"):
        for reason in ("exception", "timeout", "rss"):
            fk = _StatusFake({"status": "fallback", "reason": reason, "error": "ValueError: x"}, form)
            h, log, _ = hook(fk)
            o = h.apply(rv, tri, lock=lk)
            check(f"H10b return_status {form}/{reason}: raw frame, FAILED, one log line", o is rv and h.last == {"status": "failed"} and len(log.lines) == 1 and "fell back" in log.lines[0]
                  and (form == "str" or reason in log.lines[0]), str(log.lines))
    # (b2) #361's real status format (make_status): {"applied", "fallback", "reason", "error"}, no "status" key
    for form in ("dict", "obj"):
        for reason in ("exception", "timeout", "rss"):
            h, log, _ = hook(_StatusFake(FB.make_status(reason, "ValueError: x"), form))
            o = h.apply(rv, tri, lock=lk)
            check(f"H10b2 make_status {form}/{reason}: raw frame, FAILED, reason in the log line", o is rv and h.last == {"status": "failed"} and len(log.lines) == 1 and reason in log.lines[0] and "ValueError: x" in log.lines[0], str(log.lines))
        h, log, _ = hook(_StatusFake(FB.make_status(None), form))
        check(f"H10b2 make_status(None) {form} -> applied", h.apply(rv, tri, lock=lk) is not rv and h.stats["applied"] == 1 and not log.lines)
    # (b3) each key of #361's status alone must be enough (no redundancy hiding a dropped key)
    for form in ("dict", "obj"):
        for label, st in (("fallback flag only", {"fallback": True, "reason": "rss", "error": None}), ("applied False only", {"applied": False, "reason": "rss", "error": None})):
            h, log, _ = hook(_StatusFake(st, form))
            check(f"H10b3 {form} {label}: FAILED", h.apply(rv, tri, lock=lk) is rv and h.last == {"status": "failed"} and len(log.lines) == 1, str(log.lines))
        for label, st in (("fallback False only", {"fallback": False}), ("applied True only", {"applied": True})):
            h, log, _ = hook(_StatusFake(st, form))
            check(f"H10b3 {form} {label}: applied", h.apply(rv, tri, lock=lk) is not rv and h.stats["applied"] == 1 and not log.lines, str(log.lines))
    # (c2) last_smooth_status (#361 attribute) without return_status
    for st, bad in ((FB.make_status("timeout", "9 s > 5 s"), True), (FB.make_status(None), False)):
        class LSS:  # like #361's _note_status: publishes a fresh status object on every call
            last_smooth_status = None

            def smooth(self, rv, tri, steps=1, _st=st):
                self.last_smooth_status = dict(_st)
                return rv.copy()

        h, log, _ = hook(LSS())
        o = h.apply(rv, tri, lock=lk)
        check(f"H10c2 last_smooth_status {'fallback' if bad else 'applied'}", (o is rv and h.last == {"status": "failed"} and "timeout" in log.lines[0]) if bad else (o is not rv and h.stats["applied"] == 1), str(log.lines))
    # (a2) the real smoother with the counter blinded: the explicit status alone must catch it
    try:
        import torch  # noqa: F401
        from gvd.rv_diffuse.model import RVSmoother, TinyBackbone
    except ImportError:
        pass
    else:
        sm = RVSmoother(TinyBackbone(), strength=1.0)

        def boom2(*a, **k):
            raise ValueError("model exploded 2")

        sm._smooth_checked = boom2
        keep = HK._fallback_total
        HK._fallback_total = lambda: None
        try:
            h, log, _ = hook(lambda: sm)
            o = h.apply(rv, tri, lock=lk)
        finally:
            HK._fallback_total = keep
        check("H10a2 real smoother, fallback counter blinded: return_status alone fails the hook, reason + error in the log",
              o is rv and h.last == {"status": "failed"} and len(log.lines) == 1 and "exception" in log.lines[0] and "model exploded 2" in log.lines[0], str(log.lines))
    fk = _StatusFake({"status": "applied", "reason": None, "error": None})
    h, log, _ = hook(fk)
    check("H10b return_status 'applied' -> applied, no log", h.apply(rv, tri, lock=lk) is not rv and h.stats["applied"] == 1 and not log.lines)
    fk = _StatusFake({"status": "fallback", "reason": "timeout", "error": None})
    h, log, _ = hook(fk)
    h.apply(rv, tri, lock=lk)
    h.apply(rv, tri, lock=lk)
    check("H10b after a fallback the hook never calls the smoother again", fk.calls == 1 and len(log.lines) == 1)
    # (c) last_status attribute only
    h, log, _ = hook(_LastStatusFake({"status": "fallback", "reason": "rss", "error": None}))
    check("H10c last_status fallback -> FAILED", h.apply(rv, tri, lock=lk) is rv and h.last == {"status": "failed"} and len(log.lines) == 1 and "rss" in log.lines[0])
    h, log, _ = hook(_LastStatusFake({"status": "applied"}))
    check("H10c last_status applied -> applied", h.apply(rv, tri, lock=lk) is not rv and h.stats["applied"] == 1)
    # (d) counter delta only (current #361 head: no status API)
    class Counting(Fake):
        def smooth(self, rv, tri, steps=1):
            FB.record("timeout", "9 s > 5 s")
            return rv.copy()

    FB.reset_fallback_stats()
    h, log, _ = hook(Counting("copy"))
    check("H10d fallback counter ticked inside smooth() -> FAILED", h.apply(rv, tri, lock=lk) is rv and h.last == {"status": "failed"} and len(log.lines) == 1, str(log.lines))
    # (e) no false positive: a smoother that legitimately returns rv (no true holes) stays applied
    h, log, _ = hook(Fake("copy"))
    check("H10e smoother returning rv unchanged without any fallback signal stays applied (no equality inference)", h.apply(rv, tri, lock=lk) is not rv and h.stats["applied"] == 1 and not log.lines)

    # (f) in-place smoother: the bit-exact restore must not depend on the smoother leaving its input alone
    class Mutator(Fake):
        def smooth(self, rv, tri, steps=1):
            rv[...] = 7
            return np.full_like(rv, 9)

    rv0 = rv.copy()
    h, log, _ = hook(Mutator("copy"))
    o = h.apply(rv, tri, lock=lk)
    check("H10f in-place smoother cannot corrupt the locked px (smoother gets a copy)", np.array_equal(rv, rv0) and np.array_equal(o[lk], rv0[lk]), str(log.lines))


def h11_status_beats_counter():
    """N7 (Skeptic round 3): an explicit status wins; the process-wide fallback counter is only a last resort when NO status exists.
    N8: a status object that this call did not refresh is stale, not this call's result."""
    from gvd.rv_diffuse import fallback as FB

    rv, tri = frame(7, 64, 64)
    lk = tri != UNKNOWN

    class Bump:  # another smoother instance / thread records a fallback inside our call window (module-global counter)
        @staticmethod
        def other():
            FB.record("exception", "someone else")

    class NamedHealthy(_StatusFake):
        def smooth(self, rv, tri, steps=1, return_status=False):
            Bump.other()
            return super().smooth(rv, tri, steps, return_status)

    class UnnamedHealthy:
        def __init__(self):
            self.last_smooth_status = None

        def smooth(self, rv, tri, steps=1):
            Bump.other()
            self.last_smooth_status = FB.make_status(None)  # healthy, fresh object
            return rv.copy()

    class NoStatus(Fake):
        def smooth(self, rv, tri, steps=1):
            Bump.other()
            return rv.copy()

    for form in ("dict", "obj"):
        FB.reset_fallback_stats()
        h, log, _ = hook(NamedHealthy(FB.make_status(None), form))
        o = h.apply(rv, tri, lock=lk)
        check(f"H11a N7 return_status {form} healthy + counter bumped by someone else -> applied", o is not rv and h.last.get("status", "").startswith("applied") and h.stats["applied"] == 1 and not h.stats["failed"] and not log.lines, f"{h.last} {log.lines}")
    FB.reset_fallback_stats()
    h, log, _ = hook(NamedHealthy({"status": "applied"}, "dict"))
    check("H11a N7 return_status {'status': 'applied'} + counter bumped -> applied", h.apply(rv, tri, lock=lk) is not rv and not h.stats["failed"] and not log.lines, str(log.lines))
    FB.reset_fallback_stats()
    h, log, _ = hook(UnnamedHealthy())
    check("H11b N7 last_smooth_status healthy + counter bumped -> applied", h.apply(rv, tri, lock=lk) is not rv and not h.stats["failed"] and not log.lines, str(log.lines))
    FB.reset_fallback_stats()
    h, log, _ = hook(NoStatus("copy"))
    o = h.apply(rv, tri, lock=lk)
    check("H11c no status at all: the counter IS still the fallback signal -> FAILED", o is rv and h.last == {"status": "failed"} and len(log.lines) == 1 and "counter" in log.lines[0], str(log.lines))
    # an explicit FAILED status is still a failure even when the counter did not move
    FB.reset_fallback_stats()
    h, log, _ = hook(_StatusFake(FB.make_status("exception", "boom"), "dict"))
    check("H11d explicit fallback status, counter untouched -> FAILED", h.apply(rv, tri, lock=lk) is rv and h.last == {"status": "failed"} and "exception" in log.lines[0], str(log.lines))

    # N8: stale status on an unnamed smoother
    class Stale:
        def __init__(self, st):
            self.last_smooth_status = st

        def smooth(self, rv, tri, steps=1):
            return rv.copy()  # never refreshes the attribute

    FB.reset_fallback_stats()
    old_fail = FB.make_status("timeout", "from an earlier call / other hook")
    h, log, _ = hook(Stale(old_fail))
    check("H11e N8 stale fallback status (not refreshed by this call), counter quiet -> applied", h.apply(rv, tri, lock=lk) is not rv and not h.stats["failed"] and not log.lines, str(log.lines))
    FB.reset_fallback_stats()
    h, log, _ = hook(_LastStatusFake({"status": "fallback", "reason": "rss", "error": None}))
    check("H11f N8 fresh fallback status object published by this call -> FAILED", h.apply(rv, tri, lock=lk) is rv and h.last == {"status": "failed"} and "rss" in log.lines[0], str(log.lines))
    # the same dict object mutated in place to a fallback by this call is also a refresh (equality against the pre-call copy)
    class InPlace:
        def __init__(self):
            self.last_smooth_status = {"applied": True, "fallback": False, "reason": None, "error": None}

        def smooth(self, rv, tri, steps=1):
            self.last_smooth_status.update(applied=False, fallback=True, reason="exception", error="E")
            return rv.copy()

    FB.reset_fallback_stats()
    h, log, _ = hook(InPlace())
    check("H11g N8 status dict mutated in place into a fallback by this call -> FAILED", h.apply(rv, tri, lock=lk) is rv and "exception" in log.lines[0], str(log.lines))
    FB.reset_fallback_stats()


def h12_ci_policy():
    """A check that cannot run in CI is a FAIL, not a skip (GVD_REQUIRE_LIVE=1); the golden md5 is tied to the numpy/cv2 build it was measured in."""
    seen: list[tuple[str, bool, str]] = []

    def rec(name, ok, info=""):
        seen.append((name, ok, info))

    old = os.environ.get("GVD_REQUIRE_LIVE")
    skip_log = os.environ.pop("GVD_SKIP_LOG", None)  # keep this probe's own skip line out of the suite's skip tally
    try:
        os.environ["GVD_REQUIRE_LIVE"] = "1"
        cannot_run("probe", "git object x not available", rec)
        check("H12a GVD_REQUIRE_LIVE=1: an unrunnable check is recorded as a FAIL", len(seen) == 1 and seen[0][1] is False and "REQUIRED" in seen[0][0], str(seen))
        for v in ("true", "YES", " 1 "):
            os.environ["GVD_REQUIRE_LIVE"] = v
            check(f"H12a GVD_REQUIRE_LIVE={v!r} counts as set", require_live())
        for v in ("", "0", "no"):
            os.environ["GVD_REQUIRE_LIVE"] = v
            check(f"H12b GVD_REQUIRE_LIVE={v!r} counts as unset", not require_live())
        os.environ.pop("GVD_REQUIRE_LIVE")
        seen.clear()
        cannot_run("probe", "git object x not available", rec)
        check("H12b unset: an unrunnable check is a local SKIP reported to the recorder as None (not pass/fail), no SKIP-CHECK printed", seen == [("probe", None, "git object x not available")], str(seen))
    finally:
        if old is None:
            os.environ.pop("GVD_REQUIRE_LIVE", None)
        else:
            os.environ["GVD_REQUIRE_LIVE"] = old
        if skip_log is not None:
            os.environ["GVD_SKIP_LOG"] = skip_log
    check("H12c golden tables: box (numpy 2.5.4 / cv2 5.0.0) and CI (2.5.5 / 5.1.0) differ, unknown env has none",
          golden_for("2.5.4", "5.0.0") is GOLDEN and golden_for("2.5.5", "5.1.0") not in (None, GOLDEN) and golden_for("9.9.9", "9.9") is None)
    check("H12c every golden table has the 6 renders", all(set(t) == set(GOLDEN) for t in GOLDEN_BY_ENV.values()))


def _git_shim(tmp, fail_cmds):
    """A git wrapper that fails the listed subcommands (simulates a missing ref / shallow checkout) and passes everything else to the real git."""
    d = Path(tmp) / ("shim_" + "_".join(fail_cmds))
    d.mkdir(exist_ok=True)
    import shutil

    real = shutil.which("git")
    cases = "|".join(fail_cmds)
    (d / "git").write_text(f'#!/bin/bash\ncase "$1" in {cases}) echo "fatal: shimmed failure" >&2; exit 128;; esac\nexec {real} "$@"\n')
    (d / "git").chmod(0o755)
    return d


def _git_shim_weights_ref_gone(tmp):
    """git wrapper: only merge-base with origin/gvd/rv-diff-weights fails (the branch ref was deleted); everything else, including the pinned sha, works."""
    d = Path(tmp) / "shim_weights_ref_gone"
    d.mkdir(exist_ok=True)
    real = REAL_GIT
    (d / "git").write_text('#!/bin/bash\nif [ "$1" = merge-base ]; then for a in "$@"; do if [ "$a" = origin/gvd/rv-diff-weights ]; then echo "fatal: Not a valid object name origin/gvd/rv-diff-weights" >&2; exit 128; fi; done; fi\nexec ' + real + ' "$@"\n')
    (d / "git").chmod(0o755)
    return d


def _run_self(env_extra, shim=None):
    env = {k: v for k, v in os.environ.items() if k not in ("GVD_SKIP_LOG", "GVD_REQUIRE_LIVE")}
    env.update(env_extra)
    import shutil

    real_dir = os.path.dirname(REAL_GIT) if REAL_GIT else ""  # git's own directory, wherever it lives (captured before any shim is built)
    env["PATH"] = os.pathsep.join([p for p in (real_dir, os.environ.get("PATH", "")) if p])  # real git first: a parent run under a git shim must not leak into the "no shim" child
    if shim is not None:
        env["PATH"] = f"{shim}:" + env["PATH"]
    cp = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--h7-only"], capture_output=True, text=True, env=env, timeout=300)
    return cp.returncode, cp.stdout + cp.stderr


def h13_h7_parent_missing_and_nits():
    """N11: H7's weights-parent half must not degrade silently. Nits: REQUIRE_LIVE value parse, H12 probe skip line, N8 non-dict in-place status, golden vs base comparison."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        shim = _git_shim(tmp, ["merge-base"])
        rc, out = _run_self({"GVD_REQUIRE_LIVE": "1"}, shim)
        check("H13a N11 weights parent unreachable + GVD_REQUIRE_LIVE=1 -> FAIL (nonzero exit, FAIL line)", rc != 0 and "FAIL H7 weights parent reachable" in out, f"rc={rc} " + " | ".join(l for l in out.splitlines() if "H7" in l)[:300])
        rc, out = _run_self({}, shim)
        check("H13b N11 weights parent unreachable, REQUIRE_LIVE unset -> loud NOT CHECKED line, exit 0", rc == 0 and "NOT CHECKED H7 weights-parent half" in out, f"rc={rc} " + " | ".join(l for l in out.splitlines() if "H7" in l)[:300])
        rc, out = _run_self({"GVD_REQUIRE_LIVE": "1"})
        check("H13c weights parent reachable + REQUIRE_LIVE=1 -> H7 passes, no parent FAIL", rc == 0 and "FAIL H7" not in out and "PASS H7" in out, f"rc={rc}")
    # REQUIRE_LIVE parsing: any value other than empty/0/false/no/off means required
    old = os.environ.get("GVD_REQUIRE_LIVE")
    try:
        for v, want in (("2", True), ("y", True), ("1", True), ("on", True), ("", False), ("0", False), ("false", False), ("off", False)):
            os.environ["GVD_REQUIRE_LIVE"] = v
            check(f"H13d GVD_REQUIRE_LIVE={v!r} -> required={want}", require_live() is want)
    finally:
        if old is None:
            os.environ.pop("GVD_REQUIRE_LIVE", None)
        else:
            os.environ["GVD_REQUIRE_LIVE"] = old
    # the H12-style probe must not print a SKIP-CHECK line
    import io
    import contextlib

    buf = io.StringIO()
    seen = []
    old = os.environ.get("GVD_REQUIRE_LIVE")
    os.environ.pop("GVD_REQUIRE_LIVE", None)
    try:
        with contextlib.redirect_stdout(buf):
            cannot_run("probe", "git object x not available", lambda *a: seen.append(a))
    finally:
        if old is not None:
            os.environ["GVD_REQUIRE_LIVE"] = old
    check("H13e a self-test probe with a recorder prints no SKIP-CHECK line", "SKIP-CHECK" not in buf.getvalue() and len(seen) == 1, repr(buf.getvalue()))

    # golden: with the base comparison run on all 6 renders a differing golden is INFO; without it, strict
    g = {("plain", 3): "a"}
    got = []
    before = len(RES)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        golden_verdict({("plain", 3): "b"}, g, [True] * 6, "env", lambda n, ok, i="": got.append((n, ok)))
        n_after_info = len(RES)
        golden_verdict({("plain", 3): "b"}, g, [], "env", lambda n, ok, i="": got.append((n, ok)))
        golden_verdict({("plain", 3): "b"}, g, [True] * 5, "env", lambda n, ok, i="": got.append((n, ok)))
    check("H13f golden differs but base comparison ran on all 6 -> INFO GOLDEN DRIFT, not a FAIL", "INFO GOLDEN DRIFT H1 frozen golden" in buf.getvalue() and got[:0] == [] and n_after_info == before, buf.getvalue()[:200])
    check("H13g golden differs and base comparison did not run (0 or 5 of 6) -> strict FAIL recorded", len(got) == 2 and all(ok is False for _, ok in got), str(got))

    # N8 non-dict status mutated in place
    from gvd.rv_diffuse import fallback as FB

    rv, tri = frame(9, 64, 64)
    lk = tri != UNKNOWN

    class ObjStatus:
        def __init__(self):
            self.last_smooth_status = type("S", (), {"applied": True, "fallback": False, "reason": None, "error": None})()

        def smooth(self, rv, tri, steps=1):
            self.last_smooth_status.applied, self.last_smooth_status.fallback = False, True
            self.last_smooth_status.reason, self.last_smooth_status.error = "exception", "E"
            return rv.copy()

    FB.reset_fallback_stats()
    h, log, _ = hook(ObjStatus())
    check("H13h N8 non-dict status object mutated in place into a fallback by this call -> FAILED", h.apply(rv, tri, lock=lk) is rv and h.last == {"status": "failed"} and "exception" in log.lines[0], str(log.lines))

    class EmptyStatus:  # falsy {} status must still count as a status: here it is healthy and fresh; counter bumped by someone else
        def __init__(self):
            self.last_smooth_status = {"status": "fallback", "reason": "rss"}

        def smooth(self, rv, tri, steps=1):
            FB.record("exception", "someone else")
            self.last_smooth_status = {}
            return rv.copy()

    FB.reset_fallback_stats()
    h, log, _ = hook(EmptyStatus())
    o = h.apply(rv, tri, lock=lk)
    check("H13i falsy fresh status {} is a status (not treated as absent, so the counter is not consulted) -> applied", o is not rv and not h.stats["failed"], f"{h.last} {log.lines}")
    FB.reset_fallback_stats()


def h14_weights_parent_resolution():
    """N12: H7 must stay green when origin/gvd/rv-diff-weights is deleted after #362 merges, as long as the pinned sha is reachable; a genuinely unreachable parent still FAILs under REQUIRE_LIVE."""
    import tempfile

    if os.name == "nt" or REAL_GIT is None:
        cannot_run("H14 weights parent resolution", "needs a POSIX bash git shim and git on PATH")
        return
    with tempfile.TemporaryDirectory() as tmp:
        gone = _git_shim_weights_ref_gone(tmp)
        rc, out = _run_self({"GVD_REQUIRE_LIVE": "1"}, gone)
        check("H14a N12 weights branch ref gone, pinned sha reachable, REQUIRE_LIVE=1 -> H7 passes (exit 0, no FAIL)", rc == 0 and "FAIL H7" not in out and "PASS H7 no python/ file changed" in out and re.search(r"INFO H7 weights parent = [0-9a-f]{40} via \S", out) is not None,
              f"rc={rc} " + " | ".join(l for l in out.splitlines() if "H7" in l)[:300])
        rc, out = _run_self({}, gone)
        check("H14b same without REQUIRE_LIVE -> exit 0, no NOT CHECKED", rc == 0 and "NOT CHECKED H7" not in out, f"rc={rc}")
        d = Path(tmp) / "shim_all_gone"
        d.mkdir()
        (d / "git").write_text('#!/bin/bash\nif [ "$1" = merge-base ] || [ "$1" = cat-file ]; then for a in "$@"; do case "$a" in origin/gvd/rv-diff-weights|origin/main|' + WEIGHTS_PARENT_SHA + '*) echo "fatal: shimmed missing" >&2; exit 128;; esac; done; fi\nexec ' + REAL_GIT + ' "$@"\n')
        (d / "git").chmod(0o755)
        rc, out = _run_self({"GVD_REQUIRE_LIVE": "1"}, d)
        check("H14c parent genuinely unreachable + REQUIRE_LIVE=1 -> FAIL", rc != 0 and "FAIL H7 weights parent reachable" in out, f"rc={rc}")
        rc, out = _run_self({}, d)
        check("H14d parent genuinely unreachable, REQUIRE_LIVE unset -> NOT CHECKED, exit 0", rc == 0 and "NOT CHECKED H7 weights-parent half" in out, f"rc={rc}")
    ref, how = weights_parent()
    # Lineage: the resolved ref is on HEAD's history (upper bound) and is the #429 squash commit or a descendant of it (lower bound).
    anc = lambda a, b: subprocess.run(["git", "merge-base", "--is-ancestor", a, b], cwd=ROOT).returncode == 0
    check("H14e the weights parent resolves on this checkout and descends from the pinned sha",
          ref is not None and anc(ref, "HEAD") and anc(WEIGHTS_PARENT_SHA, ref),
          f"{ref} via {how}")


def _g(root, *args, env=None):
    cp = subprocess.run([REAL_GIT, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args], cwd=root, capture_output=True, text=True, env=env)
    if cp.returncode != 0:
        raise RuntimeError(f"git {args}: {cp.stderr}")
    return cp.stdout.strip()


def _commit(root, rel, text, msg):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    _g(root, "add", rel)
    _g(root, "commit", "-q", "-m", msg)
    return _g(root, "rev-parse", "HEAD")


def build_synth_repos(tmp) -> dict:
    """Tiny throwaway repos (no network, no weights) for F1. Each entry: root, pinned sha, env, and the set of python/ names the branch really added.
    local_merge   : branch adds python/evil_probe.py, pinned sha is in main, then 'git merge origin/main' on the branch -> p1 = branch tip (Skeptic's probe)
    ci_merge      : GitHub-style pull_request merge: p1 = base tip (newer than pinned, owns python/base_only.py), p2 = PR head; env proves it
    ci_env_spoof  : the same local-merge geometry but with pull_request env whose event head sha does NOT match the 2nd parent -> must not be trusted
    unresolvable  : merge HEAD, pinned sha not in the repo, main does not hold it -> None"""
    out = {}
    tmp = Path(tmp)

    def fresh(name):
        r = tmp / name
        r.mkdir()
        _g(r, "init", "-q", "-b", "main")
        return r

    def local(name):
        r = fresh(name)
        a = _commit(r, "docs/a.txt", "a", "A pinned")
        _g(r, "checkout", "-q", "-b", "br")
        _commit(r, "python/evil_probe.py", "x = 1\n", "branch adds python/")
        _g(r, "checkout", "-q", "main")
        m1 = _commit(r, "docs/m.txt", "m", "M1 main moves")
        _g(r, "update-ref", "refs/remotes/origin/main", m1)
        _g(r, "checkout", "-q", "br")
        _g(r, "merge", "-q", "--no-ff", "-m", "merge main into branch", "origin/main")
        return r, a

    r, a = local("local_merge")
    out["local_merge"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"})
    r, a = local("ci_env_spoof")
    ev = tmp / "ev_spoof.json"
    ev.write_text(json.dumps({"pull_request": {"head": {"sha": "0" * 40}}}))
    out["ci_env_spoof"] = dict(root=r, pinned=a, env={"GITHUB_EVENT_NAME": "pull_request", "GITHUB_SHA": _g(r, "rev-parse", "HEAD"), "GITHUB_EVENT_PATH": str(ev)}, added={"python/evil_probe.py"})

    r = fresh("ci_merge")
    a = _commit(r, "docs/a.txt", "a", "A pinned")
    _g(r, "update-ref", "refs/remotes/origin/main", a)
    _g(r, "checkout", "-q", "-b", "pr")
    p = _commit(r, "docs/hook.txt", "hook", "PR head (no python/)")
    _g(r, "checkout", "-q", "-b", "basebr", a)
    w = _commit(r, "python/base_only.py", "y = 2\n", "base tip newer than pinned, owns a python/ file")
    _g(r, "checkout", "-q", "--detach", w)
    _g(r, "merge", "-q", "--no-ff", "-m", "Merge PR into base", p)
    head = _g(r, "rev-parse", "HEAD")
    ev = tmp / "ev_ci.json"
    ev.write_text(json.dumps({"pull_request": {"head": {"sha": p}}}))
    out["ci_merge"] = dict(root=r, pinned=a, env={"GITHUB_EVENT_NAME": "pull_request", "GITHUB_SHA": head, "GITHUB_EVENT_PATH": str(ev)}, added=set(), base_tip=w)

    # reversed local merge: same history as local_merge, but main is checked out and the branch is merged in -> p1 = main (on origin/main), p2 = branch tip
    r = fresh("reversed_local_merge")
    a = _commit(r, "docs/a.txt", "a", "A pinned")
    _g(r, "checkout", "-q", "-b", "br")
    bt = _commit(r, "python/evil_probe.py", "x = 1\n", "branch adds python/")
    _g(r, "checkout", "-q", "main")
    m1 = _commit(r, "docs/m.txt", "m", "M1 main moves")
    _g(r, "merge", "-q", "--no-ff", "-m", "merge branch into main (reversed)", "br")
    _g(r, "update-ref", "refs/remotes/origin/main", _g(r, "rev-parse", "HEAD"))  # origin/main = the merge itself, as after the merge is pushed
    par = _g(r, "rev-list", "--parents", "-n", "1", "HEAD").split()
    assert par[1] == m1 and par[2] == bt, par
    out["reversed_local_merge"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"}, main_tip=m1)

    # F5 P1: git pull merge of two writers of the same branch. Both parents descend from C0 (the branch commit that added python/evil_probe.py), so merge-base(p1, p2) = C0, a branch-owned commit.
    r = fresh("pull_merge_two_writers")
    a = _commit(r, "docs/a.txt", "a", "A pinned")
    _g(r, "update-ref", "refs/remotes/origin/main", a)
    _g(r, "checkout", "-q", "-b", "br")
    c0 = _commit(r, "python/evil_probe.py", "x = 1\n", "branch adds python/")
    w1 = _commit(r, "docs/w1.txt", "w1", "writer 1")
    _g(r, "checkout", "-q", "-b", "br2", c0)
    w2 = _commit(r, "docs/w2.txt", "w2", "writer 2")
    _g(r, "checkout", "-q", "br")
    _g(r, "merge", "-q", "--no-ff", "-m", "pull merge of writer 2", "br2")
    par = _g(r, "rev-list", "--parents", "-n", "1", "HEAD").split()
    assert par[1] == w1 and par[2] == w2, par
    out["pull_merge_two_writers"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"})

    # F5 P2: --no-ff merge of a downstream stacked branch X (X contains C0) into the branch: merge-base(p1, p2) = the branch tip, again branch-owned.
    r = fresh("stacked_no_ff_merge")
    a = _commit(r, "docs/a.txt", "a", "A pinned")
    _g(r, "update-ref", "refs/remotes/origin/main", a)
    _g(r, "checkout", "-q", "-b", "br")
    c0 = _commit(r, "python/evil_probe.py", "x = 1\n", "branch adds python/")
    b1 = _commit(r, "docs/b1.txt", "b1", "branch moves on")
    _g(r, "checkout", "-q", "-b", "stacked", c0)
    x = _commit(r, "docs/x.txt", "x", "stacked branch")
    _g(r, "checkout", "-q", "br")
    _g(r, "merge", "-q", "--no-ff", "-m", "merge stacked branch", "stacked")
    par = _g(r, "rev-list", "--parents", "-n", "1", "HEAD").split()
    assert par[1] == b1 and par[2] == x, par
    out["stacked_no_ff_merge"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"})

    # ---- round 10: scenarios that pin the checks the surviving mutants n01, n02, n09, q01, r02, m06 removed ----
    def proven_env(r, evname, sha_of_head, event_head, tag):
        ev = tmp / f"ev_{tag}.json"
        ev.write_text(json.dumps({"pull_request": {"head": {"sha": event_head}}}))
        return {"GITHUB_EVENT_NAME": evname, "GITHUB_SHA": sha_of_head, "GITHUB_EVENT_PATH": str(ev)}

    # n01 / n02: CI-shaped merge geometry (p1 = base tip, p2 = PR head) but the env is stale: event name is "push" (n01), or GITHUB_SHA is another commit (n02).
    # The event file names p2, so only the event-name / GITHUB_SHA checks stop the first parent from being trusted. p1 here does NOT hold the pinned sha and owns python/base_only.py,
    # so trusting it would blame the base's file on the PR... the assertion is on the resolution itself: it must NOT be "via first parent ... CI pull_request".
    for tag, kind in (("stale_event_push", "push"), ("stale_sha", "sha")):
        r = fresh(tag)
        a = _commit(r, "docs/a.txt", "a", "A pinned")
        _g(r, "update-ref", "refs/remotes/origin/main", a)
        _g(r, "checkout", "-q", "-b", "pr")
        p = _commit(r, "docs/hook.txt", "hook", "PR head (no python/)")
        _g(r, "checkout", "-q", "-b", "basebr", a)
        w = _commit(r, "python/base_only.py", "y = 2\n", "base tip newer than pinned, owns a python/ file")
        _g(r, "checkout", "-q", "--detach", w)
        _g(r, "merge", "-q", "--no-ff", "-m", "Merge PR into base", p)
        head = _g(r, "rev-parse", "HEAD")
        env = proven_env(r, "push" if kind == "push" else "pull_request", head if kind == "push" else p, p, tag)
        out[tag] = dict(root=r, pinned=a, env=env, added=set(), base_tip=w)

    # n09: proven CI merge whose first parent does NOT contain the pinned sha (the base is unrelated to the weights parent). Trusting p1 would be wrong; must fall to the pin.
    r = fresh("ci_merge_pin_not_in_base")
    a = _commit(r, "docs/a.txt", "a", "A pinned")
    _g(r, "checkout", "-q", "-b", "pr")
    p = _commit(r, "docs/hook.txt", "hook", "PR head")
    _g(r, "checkout", "-q", "--orphan", "other")
    _g(r, "rm", "-rfq", "--cached", ".")
    for leftover in ("docs/a.txt", "docs/hook.txt"):
        (r / leftover).unlink()
    o = _commit(r, "docs/o.txt", "o", "unrelated base")
    _g(r, "update-ref", "refs/remotes/origin/main", o)
    _g(r, "merge", "-q", "--no-ff", "--allow-unrelated-histories", "-m", "Merge PR into unrelated base", p)
    head = _g(r, "rev-parse", "HEAD")
    out["ci_merge_pin_not_in_base"] = dict(root=r, pinned=a, env=proven_env(r, "pull_request", head, p, "n09"), added=set(), base_tip=o)

    # q01: local merge of main into the branch (p1 = branch tip, which added python/evil_probe.py), and the merge is already on origin/main, so p1 IS an ancestor of origin/main.
    r = fresh("local_merge_landed")
    a = _commit(r, "docs/a.txt", "a", "A pinned")
    _g(r, "checkout", "-q", "-b", "br")
    _commit(r, "python/evil_probe.py", "x = 1\n", "branch adds python/")
    _g(r, "checkout", "-q", "main")
    m1 = _commit(r, "docs/m.txt", "m", "M1 main moves")
    _g(r, "checkout", "-q", "br")
    _g(r, "merge", "-q", "--no-ff", "-m", "merge main into branch", m1)
    _g(r, "update-ref", "refs/remotes/origin/main", _g(r, "rev-parse", "HEAD"))
    out["local_merge_landed"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"})

    # r02: local merge whose parents' merge-base is on origin/main but does NOT contain the pinned sha (pin is on a side line of main). The merge-base must be refused, else... see H16l.
    r = fresh("mbp_without_pin")
    a0 = _commit(r, "docs/a.txt", "a", "A root")
    _g(r, "checkout", "-q", "-b", "side")
    a = _commit(r, "docs/pin.txt", "p", "pinned sha on a side line")
    _g(r, "checkout", "-q", "main")
    m1 = _commit(r, "docs/m.txt", "m", "main moves")
    _g(r, "update-ref", "refs/remotes/origin/main", m1)
    _g(r, "checkout", "-q", "-b", "br", a)
    _commit(r, "python/evil_probe.py", "x = 1\n", "branch adds python/")
    _g(r, "merge", "-q", "--no-ff", "-m", "merge main into branch", "main")
    out["mbp_without_pin"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"}, root_sha=a0)

    # m06: the pinned sha is in origin/main but HEAD does not descend from it (HEAD branched off BEFORE the pin, and adds python/evil_probe.py).
    # Step 3 (pin reachable and ancestor of HEAD) fails; step 4 (pin in origin/main -> merge-base(HEAD, origin/main)) must resolve the base.
    r = fresh("pin_in_main_only")
    a0 = _commit(r, "docs/a.txt", "a", "A root")
    a = _commit(r, "docs/pin.txt", "p", "pinned sha")
    m2 = _commit(r, "docs/m2.txt", "m", "main moves on")
    _g(r, "update-ref", "refs/remotes/origin/main", m2)
    _g(r, "checkout", "-q", "-b", "old", a0)
    _commit(r, "python/evil_probe.py", "x = 1\n", "head adds python/")
    out["pin_in_main_only"] = dict(root=r, pinned=a, env={}, added={"python/evil_probe.py"})

    r = fresh("unresolvable")
    a = _commit(r, "docs/a.txt", "a", "A")
    _g(r, "checkout", "-q", "-b", "br")
    _commit(r, "docs/b.txt", "b", "B")
    _g(r, "checkout", "-q", "main")
    _commit(r, "docs/c.txt", "c", "C")
    _g(r, "checkout", "-q", "br")
    _g(r, "merge", "-q", "--no-ff", "-m", "merge", "main")
    out["unresolvable"] = dict(root=r, pinned="f" * 40, env={}, added=set())
    return out


@contextlib.contextmanager
def synth_ctx(sc: dict):
    """Point weights_parent() at a synthetic repo: module ROOT / pinned sha / GITHUB_* env, restored afterwards. Works on any copy of this module (the fail-first run uses ca8d6e5's)."""
    g = globals()
    old_root, old_pin = g["ROOT"], g["WEIGHTS_PARENT_SHA"]
    old_env = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("GITHUB_")}
    g["ROOT"], g["WEIGHTS_PARENT_SHA"] = Path(sc["root"]), sc["pinned"]
    os.environ.update(sc["env"])
    try:
        yield
    finally:
        g["ROOT"], g["WEIGHTS_PARENT_SHA"] = old_root, old_pin
        for k in [k for k in os.environ if k.startswith("GITHUB_")]:
            del os.environ[k]
        os.environ.update(old_env)


def h7_py_names(sc: dict) -> tuple:
    """(ref, how, python/ names H7 would see) for a synthetic scenario."""
    with synth_ctx(sc):
        ref, how = weights_parent()
        if ref is None:
            return None, how, None
        names = set(_git("diff", "--name-only", ref, "HEAD").stdout.split())
    return ref, how, {n for n in names if n.startswith("python/")}


def h16_local_merge_base_side():
    """F1: after a local 'git merge main' the first parent is the branch's own tip; H7 must still diff against the base side and see python/ changes. CI's pull_request merge stays trusted only when proven."""
    if REAL_GIT is None:
        cannot_run("H16 weights parent on merge HEADs", "git not on PATH")
        return
    with tempfile.TemporaryDirectory() as tmp:
        sc = build_synth_repos(tmp)
        ref, how, py = h7_py_names(sc["local_merge"])
        check("H16a local merge of main (first parent = branch tip): H7 sees the added python/ file", py == sc["local_merge"]["added"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["reversed_local_merge"])
        check("H16f reversed local merge (main checked out, branch merged in: first parent = main): H7 sees the added python/ file", py == sc["reversed_local_merge"]["added"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["pull_merge_two_writers"])
        check("H16g F5 git pull merge of two writers of the same branch (merge-base of the parents is branch-owned): H7 sees the added python/ file", py == sc["pull_merge_two_writers"]["added"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["stacked_no_ff_merge"])
        check("H16h F5 --no-ff merge of a downstream stacked branch (merge-base of the parents is branch-owned): H7 sees the added python/ file", py == sc["stacked_no_ff_merge"]["added"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["ci_env_spoof"])
        check("H16b pull_request env but event head != 2nd parent: not trusted as CI merge, python/ file still seen", py == sc["ci_env_spoof"]["added"] and "CI pull_request merge" not in how, f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["ci_merge"])
        check("H16c proven CI pull_request merge: base = first parent (newer than pinned), no python/ file blamed on the PR", ref == sc["ci_merge"]["base_tip"] and py == set() and "CI pull_request merge" in how, f"{ref} via {how}; python/ names {py}")
        env_off = dict(sc["ci_merge"], env={})
        ref, how, py = h7_py_names(env_off)
        check("H16d same merge without CI env: first parent not trusted, falls to the pinned sha (older base errs toward FAIL: base_only.py is blamed)", ref == sc["ci_merge"]["pinned"] and py == {"python/base_only.py"}, f"{ref} via {how}; python/ names {py}")
        for tag, label in (("stale_event_push", "H16i n01 event name is push (stale env), event head matches 2nd parent"), ("stale_sha", "H16j n02 GITHUB_SHA is another commit (stale env), event head matches 2nd parent")):
            ref, how, py = h7_py_names(sc[tag])
            check(f"{label}: not trusted as CI merge, base is not the first parent", "CI pull_request merge" not in how and ref != sc[tag]["base_tip"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["ci_merge_pin_not_in_base"])
        check("H16k n09 proven CI merge whose first parent does not contain the pinned sha: first parent not used", "CI pull_request merge" not in how and ref != sc["ci_merge_pin_not_in_base"]["base_tip"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["local_merge_landed"])
        check("H16l q01 local merge of main into the branch, merge already on origin/main (first parent = branch tip, on origin/main): H7 sees the added python/ file", py == sc["local_merge_landed"]["added"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["mbp_without_pin"])
        check("H16m r02 merge-base of the parents is on origin/main but does not contain the pinned sha: refused, falls to the pinned sha, and H7 sees the added python/ file", ref == sc["mbp_without_pin"]["pinned"] and py == sc["mbp_without_pin"]["added"], f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["pin_in_main_only"])
        check("H16n m06 HEAD unrelated to the pinned sha, pin is in origin/main: resolved via origin/main (not None)", ref is not None and "origin/main" in how, f"{ref} via {how}; python/ names {py}")
        ref, how, py = h7_py_names(sc["unresolvable"])
        check("H16e genuinely unresolvable base -> (None, reason), which H14c turns into FAIL under GVD_REQUIRE_LIVE=1", ref is None and "not reachable" in how, f"{ref} via {how}")


def h8p_verdict(res: dict) -> dict:
    """H8' verdict mapping (prereg addendum 3). Bars: apply p50 <= 10 s, peak RSS <= 6144 MB, overhead excl. smooth <= 100 ms (max of the 5 frames).
    A frame that fell back with reason timeout or rss is UNMET AC on every bar (the limits are disabled, so it means the run was too slow / too fat or the limits were not disabled);
    reason exception, a failed load, or a hook that disabled itself for another reason is NOT JUDGED. Otherwise PASS / UNMET AC by the real numbers."""
    reasons = set(res.get("fallback_reasons") or [])
    NJ = {"p50": "NOT JUDGED", "rss": "NOT JUDGED", "overhead": "NOT JUDGED"}
    ab = res.get("aborted")
    if ab in ("refused", "exception"):  # addendum 6/7: refused to start (cap below the bar + margin), or an uncaught exception
        return dict(NJ)
    if ab == "rss_watchdog":  # addendum 7
        cap = res.get("rss_cap_effective_mb")
        if cap is None or cap < 6656.0:  # cap below 6144 + 512, or unknown: cap-limited, the kill does not show a bar was missed
            return dict(NJ)
        return {"p50": "NOT JUDGED", "rss": "UNMET AC", "overhead": "NOT JUDGED"}  # the tree passed a cap above the bar; p50 and overhead were not measured
    if ab == "timeout" or reasons & {"timeout", "rss"}:  # addendum 4: the self-deadline / outer timeout killed the run = the run did not meet the bars
        return {"p50": "UNMET AC", "rss": "UNMET AC", "overhead": "UNMET AC"}
    if (not res.get("load_ok")) or reasons or res.get("hook_failed") or not res.get("all_applied", True):
        return {"p50": "NOT JUDGED", "rss": "NOT JUDGED", "overhead": "NOT JUDGED"}
    return {"p50": "PASS" if res["apply_p50_s"] <= 10.0 else "UNMET AC",
            "rss": "PASS" if res["peak_rss_mb"] <= 6144 else "UNMET AC",
            "overhead": "PASS" if res["overhead_max_ms"] <= 100.0 else "UNMET AC"}


def h15_h8p_mapping():
    """N13: the H8' verdict mapping must be able to say UNMET AC."""
    base = {"load_ok": True, "apply_p50_s": 3.7, "peak_rss_mb": 2400.0, "overhead_max_ms": 40.0, "all_applied": True, "hook_failed": False, "fallback_reasons": []}
    def V(**kw):
        return h8p_verdict({**base, **kw})
    check("H15a clean run inside the bars -> PASS x3", V() == {"p50": "PASS", "rss": "PASS", "overhead": "PASS"}, str(V()))
    check("H15b p50 12 s -> UNMET AC on p50 only", V(apply_p50_s=12.0) == {"p50": "UNMET AC", "rss": "PASS", "overhead": "PASS"}, str(V(apply_p50_s=12.0)))
    check("H15c RSS 7000 MB -> UNMET AC on rss", V(peak_rss_mb=7000.0)["rss"] == "UNMET AC")
    check("H15d overhead 150 ms -> UNMET AC on overhead", V(overhead_max_ms=150.0)["overhead"] == "UNMET AC")
    check("H15e timeout fallback -> UNMET AC x3 (not NOT JUDGED)", V(fallback_reasons=["timeout"], all_applied=False) == {"p50": "UNMET AC", "rss": "UNMET AC", "overhead": "UNMET AC"}, str(V(fallback_reasons=["timeout"])))
    check("H15f rss fallback -> UNMET AC x3 (not NOT JUDGED)", V(fallback_reasons=["rss"], all_applied=False) == {"p50": "UNMET AC", "rss": "UNMET AC", "overhead": "UNMET AC"}, str(V(fallback_reasons=["rss"])))
    check("H15g exception fallback -> NOT JUDGED x3", V(fallback_reasons=["exception"], all_applied=False) == {"p50": "NOT JUDGED", "rss": "NOT JUDGED", "overhead": "NOT JUDGED"})
    check("H15h load failed -> NOT JUDGED", V(load_ok=False)["p50"] == "NOT JUDGED")
    check("H15i boundaries: p50 10.0 s, RSS 6144 MB, overhead 100 ms are PASS; just over is UNMET", V(apply_p50_s=10.0, peak_rss_mb=6144.0, overhead_max_ms=100.0) == {"p50": "PASS", "rss": "PASS", "overhead": "PASS"}
          and V(apply_p50_s=10.01)["p50"] == "UNMET AC" and V(peak_rss_mb=6144.1)["rss"] == "UNMET AC" and V(overhead_max_ms=100.1)["overhead"] == "UNMET AC")
    for why in ("timeout",):  # addendum 7: an rss_watchdog record with no cap is H15n (NOT JUDGED), no longer UNMET AC x3
        v = h8p_verdict({"load_ok": True, "aborted": why})  # the harness writes only this when it kills the run: no numbers exist
        check(f"H15k outer kill ({why}) with no numbers -> UNMET AC x3, never PASS / NOT JUDGED", v == {"p50": "UNMET AC", "rss": "UNMET AC", "overhead": "UNMET AC"}, str(v))
    check("H15j timeout together with exception -> UNMET AC (timeout wins)", V(fallback_reasons=["exception", "timeout"], all_applied=False)["p50"] == "UNMET AC")
    # addendum 7: refused / cap-limited / RSS-kill mapping lives in h8p_verdict
    NJ = {"p50": "NOT JUDGED", "rss": "NOT JUDGED", "overhead": "NOT JUDGED"}
    def A(**kw):  # an abort record has no numbers
        try:
            return h8p_verdict({"load_ok": True, **kw})
        except Exception as e:  # a mapping that cannot judge an abort record is a failed check, not a crashed suite
            return f"raised {type(e).__name__}"
    v = A(aborted="refused", rss_cap_effective_mb=3888.0)
    check("H15l refused to start (cap below 6656 MB) -> NOT JUDGED x3", v == NJ, str(v))
    v = A(aborted="rss_watchdog", rss_cap_effective_mb=6000.0)
    check("H15m RSS kill with the cap below 6656 MB -> NOT JUDGED x3 (cap-limited)", v == NJ, str(v))
    for cap_mid in (6144.0, 6400.0, 6655.9):
        v = A(aborted="rss_watchdog", rss_cap_effective_mb=cap_mid)
        check(f"H15s RSS kill with the cap {cap_mid} MB (at or above the 6144 MB bar but below 6656) -> NOT JUDGED x3 (the margin is part of the rule)", v == NJ, str(v))
    v = A(aborted="rss_watchdog")
    check("H15n RSS kill with no cap recorded -> NOT JUDGED x3 (cannot show the cap was above the bar)", v == NJ, str(v))
    v = A(aborted="rss_watchdog", rss_cap_effective_mb=6656.0)
    check("H15o RSS kill with the cap at 6656 MB -> rss UNMET AC, p50 and overhead NOT JUDGED", v == {"p50": "NOT JUDGED", "rss": "UNMET AC", "overhead": "NOT JUDGED"}, str(v))
    v = A(aborted="rss_watchdog", rss_cap_effective_mb=7334.8)
    check("H15p RSS kill with the cap above 6656 MB -> rss UNMET AC, p50 and overhead NOT JUDGED", v == {"p50": "NOT JUDGED", "rss": "UNMET AC", "overhead": "NOT JUDGED"}, str(v))
    v = A(aborted="timeout", rss_cap_effective_mb=7334.8)
    check("H15q timeout kill -> UNMET AC x3 (unchanged)", v == {"p50": "UNMET AC", "rss": "UNMET AC", "overhead": "UNMET AC"}, str(v))
    v = A(aborted="exception")
    check("H15r exception abort -> NOT JUDGED x3", v == NJ, str(v))


class CropFake:
    """Painter that records the crop shapes it was called with. paint: every px -> (9, 99, 199) (also touches locked px, which the hook must restore).
    mode 'fallback_second': the 2nd call reports a swallowed exception fallback. 'raise_second': the 2nd call raises."""

    def __init__(self, mode="paint"):
        self.mode, self.calls, self.shapes = mode, 0, []
        self.last_smooth_status = None

    def smooth(self, rv, tri, steps=1, return_status=False):
        self.calls += 1
        self.shapes.append(tuple(rv.shape[:2]))
        out = np.full_like(rv, (9, 99, 199))
        st = {"applied": True, "fallback": False, "reason": None, "error": None}
        if self.mode == "fallback_second" and self.calls == 2:
            out = rv.copy()
            st = {"applied": False, "fallback": True, "reason": "exception", "error": "boom"}
        if self.mode == "raise_second" and self.calls == 2:
            raise RuntimeError("crop boom")
        self.last_smooth_status = st
        return (out, st) if return_status else out


def _crop_scene(h=120, w=160):
    """Raw frame with locked px (observed | memory | sky) and true holes placed: interior, on the frame border, and in a corner."""
    rng = np.random.default_rng(3)
    rv = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    tri = np.full((h, w), VALID, np.uint8)
    lock = np.zeros((h, w), bool)
    tri[:10] = UNKNOWN
    lock[:10] = True  # sky: UNKNOWN in tri but locked
    tri[50:60, 20:40] = MEMORY
    lock[50:60, 20:40] = True
    holes = [(30, 34, 70, 76), (60, 66, 0, 5), (h - 4, h, w - 4, w), (100, 104, 120, 124), (31, 33, 90, 92)]
    for (y0, y1, x0, x1) in holes:
        tri[y0:y1, x0:x1] = UNKNOWN
    lock |= (tri == VALID) | (tri == MEMORY)
    return rv, tri, lock


def h17_hole_crops():
    """Amendment 8: the smoother runs only on crops that contain true holes. Locked px equal the full-frame path (bit-exact to raw), every hole is covered, crop edges are handled."""
    rv, tri, lock = _crop_scene()
    hole = (tri == UNKNOWN) & ~lock
    # reference: the full-frame path = fake paints the whole frame, then the lock restores locked px
    ref = np.full_like(rv, (9, 99, 199))
    ref[lock] = rv[lock]
    fk = CropFake()
    h, log, _ = hook(fk)
    out = h.apply(rv, tri, lock=lock)
    check("H17a locked px of the crop path are bit-exact to the raw frame and equal the full-frame path", np.array_equal(out[lock], rv[lock]) and np.array_equal(out[lock], ref[lock]), f"calls={fk.calls} shapes={fk.shapes}")
    check("H17b every true hole is covered (changed by the smoother) and equals the full-frame path there", bool((out[hole] != rv[hole]).any(axis=1).all()) and np.array_equal(out[hole], ref[hole]), f"holes={int(hole.sum())}")
    free_other = ~lock & ~hole
    check("H17c px that are neither locked nor true holes are untouched (raw)", np.array_equal(out[free_other], rv[free_other]))
    check("H17d the smoother was called on crops smaller than the frame, not on the full frame", fk.calls >= 1 and all(s != rv.shape[:2] for s in fk.shapes) and all(s[0] * s[1] < rv.shape[0] * rv.shape[1] for s in fk.shapes), f"calls={fk.calls} shapes={fk.shapes}")
    crops = HK.SmoothHook.hole_crops(tri, lock)
    cover = np.zeros(hole.shape, bool)
    for (y0, y1, x0, x1) in crops:
        cover[y0:y1, x0:x1] = True
    check("H17e every true hole lies inside some crop", bool(cover[hole].all()), f"crops={crops}")
    inside = [c for c in crops if c[0] <= 30 and c[1] >= 34 and c[2] <= 70 and c[3] >= 76]
    check("H17f crop edges: an interior hole's crop carries the context margin on every side", bool(inside) and inside[0][0] <= max(0, 30 - HK.CROP_MARGIN) and inside[0][1] >= 34 + HK.CROP_MARGIN and inside[0][2] <= 70 - HK.CROP_MARGIN and inside[0][3] >= 76 + HK.CROP_MARGIN, f"{inside}")
    edge_ok = all(0 <= c[0] < c[1] <= rv.shape[0] and 0 <= c[2] < c[3] <= rv.shape[1] for c in crops)
    border = [c for c in crops if c[2] <= 0 and c[0] <= 60 and c[1] >= 66]
    corner = [c for c in crops if c[1] >= rv.shape[0] and c[3] >= rv.shape[1]]
    check("H17g crop edges: crops are clipped to the frame; holes on the border and in the corner are covered", edge_ok and bool(border) and bool(corner) and bool((out[60:66, 0:5] != rv[60:66, 0:5]).any(axis=2).all()) and bool((out[-4:, -4:] != rv[-4:, -4:]).any(axis=2).all()), f"crops={crops}")
    # no true hole -> no model call, raw content
    tri2 = np.full(tri.shape, VALID, np.uint8)
    lock2 = np.ones(lock.shape, bool)
    fk2 = CropFake()
    h2, _, _ = hook(fk2)
    out2 = h2.apply(rv, tri2, lock=lock2)
    check("H17h no true hole: no smoother call, output equals raw", fk2.calls == 0 and np.array_equal(out2, rv), f"calls={fk2.calls}")
    # fallback / exception in a later crop fails the whole frame: raw object back, one log line, disabled
    for mode in ("fallback_second", "raise_second"):
        fk3 = CropFake(mode)
        h3, log3, _ = hook(fk3)
        o3 = h3.apply(rv, tri, lock=lock)
        o4 = h3.apply(rv, tri, lock=lock)
        check(f"H17i {mode} in a crop -> raw frame object back, one log line, hook disabled", o3 is rv and o4 is rv and len(log3.lines) == 1 and h3.stats["failed"], f"calls={fk3.calls} lines={len(log3.lines)}")
    check("H17j the scene needs more than one crop (otherwise H17i is vacuous)", len(crops) >= 2, f"crops={len(crops)}")
    # crop-mutant killers (round 10): c2 unlocked non-hole px inside a crop, c5 merging, c10 locked UNKNOWN (sky) is not a hole
    lock_k = lock.copy()
    lock_k[30:34, 78:80] = False  # unlocked VALID px right next to the interior hole: inside its crop, not a true hole
    ref_k = np.full_like(rv, (9, 99, 199))
    ref_k[lock_k] = rv[lock_k]
    fk5 = CropFake()
    h5, _, _ = hook(fk5)
    o5 = h5.apply(rv, tri, lock=lock_k)
    check("H17k an unlocked non-hole px inside a crop takes the model output, as in the full-frame path", np.array_equal(o5[30:34, 78:80], ref_k[30:34, 78:80]), f"{o5[30, 78]} vs {ref_k[30, 78]}")
    def _near(a, b, g):
        return a[0] <= b[1] + g and b[0] <= a[1] + g and a[2] <= b[3] + g and b[2] <= a[3] + g
    pre = [(y0 + 0, y1, x0, x1) for (y0, y1, x0, x1) in crops]
    raw_boxes = HK.SmoothHook.hole_crops(tri, lock, margin=0)
    check("H17l hole groups closer than CROP_GAP are merged: no two (margin-0) crops are within the gap of each other", all(not _near(a, b, HK.CROP_GAP) for i, a in enumerate(raw_boxes) for b in raw_boxes[i + 1:]), f"{raw_boxes}")
    tri_s = np.full(tri.shape, VALID, np.uint8)
    tri_s[:10] = UNKNOWN
    lock_s = np.ones(tri.shape, bool)  # the UNKNOWN rows are sky: locked
    fk6 = CropFake()
    h6, _, _ = hook(fk6)
    o6 = h6.apply(rv, tri_s, lock=lock_s)
    check("H17m UNKNOWN px that are locked (sky) are not holes: no crop, no model call", HK.SmoothHook.hole_crops(tri_s, lock_s) == [] and fk6.calls == 0 and np.array_equal(o6, rv), f"calls={fk6.calls}")


def h18_scope_base_when_merge_base_fails():
    """H7 fallback: main may advance past the pinned base; its changes are not this branch's, but every branch change still fails."""
    import io
    from unittest import mock

    g = globals()

    def check(name, cond, info=""):
        globals()["check"](name, cond, "" if cond else info)

    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")

        def commit(files, msg, date=None):
            for rel, body in files.items():
                f = r / rel
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(body, encoding="utf-8")
                _g(r, "add", rel)
            env = None
            if date is not None:
                env = dict(os.environ, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
            _g(r, "commit", "-q", "--allow-empty", "-m", msg, env=env)
            return _g(r, "rev-parse", "HEAD")

        old = commit({"python/main_change.py": "x = 0\n", "python/branch_change.py": "x = 0\n",
                      "python/viz/rv_far_view.py": "x = 0\n"}, "old pinned base", "2026-01-01T00:00:00+00:00")
        _g(r, "checkout", "-q", "-b", "br")
        commit({"docs/branch.txt": "branch"}, "branch starts", "2026-01-02T00:00:00+00:00")
        _g(r, "checkout", "-q", "main")
        # Clock skew: the newer main commit has an earlier timestamp; topological order still puts it before its parent.
        mid = commit({"python/main_change.py": "x = 1\n"}, "main modifies python/", "2025-12-31T00:00:00+00:00")
        _g(r, "checkout", "-q", "br")
        _g(r, "merge", "-q", "--no-ff", "-m", "merge first main update", mid)
        _g(r, "checkout", "-q", "main")
        latest = commit({"docs/main.txt": "main"}, "main advances again", "2026-01-03T00:00:00+00:00")
        _g(r, "checkout", "-q", "br")
        _g(r, "merge", "-q", "--no-ff", "-m", "merge second main update", latest)
        _g(r, "checkout", "-q", "main")
        ahead = commit({"docs/ahead.txt": "ahead"}, "main ahead of the branch", "2026-01-04T00:00:00+00:00")
        _g(r, "update-ref", "refs/remotes/origin/main", ahead)
        _g(r, "checkout", "-q", "br")

        real_run = subprocess.run

        def run(fail=(), live=False):
            calls = []

            def wrapped(args, *a, **kw):
                if isinstance(args, (list, tuple)) and args and args[0] == "git":
                    cmd = tuple(args[1:])
                    calls.append(cmd)
                    if ("merge-base" in fail and cmd[0] == "merge-base") or cmd in fail:
                        return subprocess.CompletedProcess(args, 128, "", "fatal: simulated failure")
                return real_run(args, *a, **kw)

            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": old, "WEIGHTS_PARENT_SHA": "f" * 40, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1" if live else "0"}), \
                    mock.patch.object(subprocess, "run", wrapped), contextlib.redirect_stdout(buf):
                h7_safety()
                ok = not any(not x for x in g["RES"])
            return ok, buf.getvalue(), calls

        ok, out, calls = run()
        check("H18a working git merge-base uses the current main base without the history fallback",
              ok and f"INFO H7 scope base = {latest} (merge-base with origin/main)" in out
              and ("rev-list", "origin/main") not in calls, out.replace("\n", " | "))

        ok, out, _ = run(fail=("merge-base",))
        check("H18b merge-base fails, main advanced -> scope base is the current common ancestor, loud NOT CHECKED, no false FAIL",
              ok and f"INFO H7 scope base = {latest} (common ancestor with origin/main from commit history)" in out
              and "NOT CHECKED H7 weights-parent half" in out
              and "PASS H7 no python/ file changed" in out, out.replace("\n", " | "))

        ok, out, _ = run(fail=("merge-base",), live=True)
        check("H18c merge-base fails + REQUIRE_LIVE -> weights-parent guard still fails",
              not ok and "FAIL H7 weights parent reachable: REQUIRED under GVD_REQUIRE_LIVE=1" in out, out.replace("\n", " | "))

        commit({"gvd/rv_diffuse/hook.py": "x = 1\n", "python/branch_change.py": "x = 2\n"}, "diffusion branch modifies python/")
        ok, out, _ = run(fail=("merge-base",))
        check("H18d fallback still fails when the branch modifies an existing python/ file",
              not ok and "FAIL H7 no python/ file changed modified: ['python/branch_change.py']" in out, out.replace("\n", " | "))

        commit({"python/branch_change.py": "x = 0\n", "python/viz/rv_far_view.py": "x = 2\n"}, "branch modifies forbidden file")
        ok, out, _ = run(fail=("merge-base",))
        check("H18e fallback still fails when the branch modifies a forbidden file",
              not ok and "FAIL H7 branch leaves rv_far_view.py / checkpoints.json / run_vision.py alone ['python/viz/rv_far_view.py']" in out,
              out.replace("\n", " | "))

        unrelated = _g(r, "commit-tree", "HEAD^{tree}", "-m", "unrelated history")
        _g(r, "update-ref", "refs/remotes/origin/main", unrelated)
        with mock.patch.dict(g, {"ROOT": r}):
            none_unrelated = _main_base_from_history()
        unrelated_run = run(fail=("merge-base",))
        _g(r, "update-ref", "refs/remotes/origin/main", ahead)

        results = []
        for failed in (("rev-list", "origin/main"), ("rev-list", "--topo-order", "HEAD")):
            results.append(run(fail=("merge-base", failed)))
        check("H18f no readable common history -> retain the previous conservative base",
              none_unrelated is None and all(
                  not ok and f"INFO H7 scope base = {old} (fallback base; origin/main history unavailable)" in out
                  and "python/main_change.py" in out for ok, out, _ in results + [unrelated_run]),
              str(none_unrelated) + " | " + " | ".join(out.replace("\n", " | ") for _, out, _ in results + [unrelated_run]))

        # Either failed history command invalidates the fallback, even if it printed partial output.
        partial = []
        for bad in (0, 1):
            seq = [subprocess.CompletedProcess([], 0, latest + "\n", ""), subprocess.CompletedProcess([], 0, latest + "\n", "")]
            seq[bad] = subprocess.CompletedProcess([], 128, latest + "\n", "fatal")
            with mock.patch.dict(g, {"_git": lambda *args: seq.pop(0)}):
                partial.append(_main_base_from_history())
        check("H18g either history command failing discards partial output", partial == [None, None], str(partial))


def h19_scoped_freeze_and_content():
    """H7 freezes files on diffusion branches; every branch keeps the supervisor isolated from RV diffusion."""
    import io
    from unittest import mock

    g = globals()
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")

        def write(rel, body):
            f = r / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            f.write_bytes(data)

        def commit():
            _g(r, "add", "-A")
            _g(r, "commit", "-q", "--allow-empty", "-m", "case")
            return _g(r, "rev-parse", "HEAD")

        initial = ["python/run_vision.py", "python/viz/rv_far_view.py", "python/other.py",
                   "python/caf\u00e9.py", "gvd/rv_diffuse/hook.py", "gvd/rv_diffuse/checkpoints.json",
                   "gvd/rv_diffuse/model.py", "scripts/rv_far_preview.py", "outside/loader.py"]
        contents = {rel: "".join(f"value_{i}_{j} = {j}\n" for j in range(12)) for i, rel in enumerate(initial)}
        dynamic = "import importlib\nloaded = importlib.import_module('gvd.rv_diffuse.hook')\n"
        contents["outside/loader.py"] += dynamic
        for rel, body in contents.items():
            write(rel, body)
        base = commit()
        _g(r, "update-ref", "refs/remotes/origin/main", base)
        _g(r, "config", "core.quotepath", "true")

        def case(writes=None, moves=(), missing="", deletes=()):
            _g(r, "reset", "-q", "--hard", base)
            for src, dst in moves:
                (r / dst).parent.mkdir(parents=True, exist_ok=True)
                _g(r, "mv", src, dst)
            for rel in deletes:
                _g(r, "rm", "-q", rel)
            for rel, body in (writes or {}).items():
                write(rel, body)
            commit()
            if missing == "unrelated":
                other = _g(r, "commit-tree", base + "^{tree}", "-m", "unrelated history")
                _g(r, "update-ref", "refs/remotes/origin/main", other)
            elif missing == "absent":
                _g(r, "update-ref", "-d", "refs/remotes/origin/main")
            else:
                _g(r, "update-ref", "refs/remotes/origin/main", base)

            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": base, "WEIGHTS_PARENT_SHA": base, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), \
                    contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            return ok, buf.getvalue()

        def record(name, conditions, results):
            cond = bool(conditions) and all(conditions)
            detail = "" if cond else " || ".join(out.replace("\n", " | ") for _, out in results)
            g["check"](name, cond, ascii(detail) if detail else "")

        def failed(res, marker, path=None):
            ok, out = res
            return not ok and any(line.startswith("FAIL " + marker) and (path is None or (path + ':' in line if marker == content else repr(path) in line))
                                  for line in out.splitlines())

        diff = {"gvd/rv_diffuse/hook.py": contents["gvd/rv_diffuse/hook.py"] + "# diffusion change\n"}
        forbidden = "H7 branch leaves rv_far_view.py / checkpoints.json / run_vision.py alone"
        frozen = "H7 no python/ file changed"
        content = "H7 python/ changes do not reference RV diffusion"
        imports = "H7 nothing under python/ imports gvd.*"

        rs, cs = [], []
        for src, dst, marker in (
            ("python/run_vision.py", "moved_vision.py", forbidden),
            ("python/viz/rv_far_view.py", "python/viz/moved_far.py", forbidden),
            ("python/other.py", "moved_other.py", frozen),
            ("gvd/rv_diffuse/model.py", "moved_model.py", forbidden),
        ):
            res = case(moves=[(src, dst)], writes=diff if src != "gvd/rv_diffuse/model.py" else {})
            status = _g(r, "diff", "--name-status", "-M", base, "HEAD")
            rs.append(res)
            cs.append(any(line.startswith("R") and line.split("\t")[1:] == [src, dst] for line in status.splitlines()))
            cs.append(failed(res, marker, src))
            if dst.startswith("python/"):
                cs.append(failed(res, frozen, dst))
        for src, dst in (("gvd/rv_diffuse/hook.py", "moved_hook.py"),
                         ("scripts/rv_far_preview.py", "scripts/moved_preview.py")):
            res = case({"python/other.py": "x = 1\n"}, [(src, dst)])
            rs.append(res)
            cs.append(failed(res, frozen, "python/other.py"))
        record("H19a rename of a protected file is caught, including the old path", cs, rs)

        rs, cs = [], []
        src = "gvd/rv_diffuse/model.py"
        for dst in ("copied_model.py", "python/copied_model.py"):
            res = case({src: contents[src] + "# changed\n", dst: contents[src]})
            status = _g(r, "diff", "--name-status", "-M", "-C", base, "HEAD")
            rs.append(res)
            cs.append(any(line.startswith("C") and line.split("\t")[1:] == [src, dst] for line in status.splitlines()))
            cs.append(failed(res, forbidden, src))
            if dst.startswith("python/"):
                cs.append(failed(res, frozen, dst))
        record("H19b copies record both the source and destination paths", cs, rs)

        rs = [case({"python/run_vision.py": contents["python/run_vision.py"] + "extra = 1\n"}),
              case({"python/new_module.py": "extra = 1\n"})]
        record("H19c non-diffusion branch may edit python/run_vision.py and add opt-in modules", [x[0] for x in rs], rs)

        rs, cs = [], []
        # Moving the diffusion implementation out of its directory must still freeze python/.
        res = case({"python/run_vision.py": "x = 1\n"}, [("gvd/rv_diffuse/hook.py", "moved_hook.py")])
        rs.append(res)
        cs.append(failed(res, forbidden, "python/run_vision.py") and failed(res, frozen, "python/run_vision.py"))
        for path in ("gvd/rv_diffuse/hook.py", "gvd/rv_diffuse/new.py", "scripts/rv_far_preview.py"):
            body = contents.get(path, "") + "# diffusion change\n"
            res = case({path: body, "python/run_vision.py": "x = 1\n"})
            rs.append(res)
            cs.append(failed(res, forbidden, "python/run_vision.py") and failed(res, frozen, "python/run_vision.py"))
        record("H19d diffusion branch editing python/ fails", cs, rs)

        rs, cs = [], []
        for body in ("import gvd.rv_diffuse.hook\n", "from gvd.rv_diffuse import hook\n", "import gvd\n"):
            res = case({"python/new_module.py": body})
            rs.append(res)
            cs.append(failed(res, imports, str(Path("python/new_module.py"))))

        for path in ("python/run_vision.py", "python/new_module.py"):
            for body in (dynamic,
                         "loaded = __import__('rv_diffuse')\n",
                         "loaded = getattr(module, 'SmoothHook')\n",
                         "loaded = importlib.import_module('gvd.rv_far_view')\n",
                         "++ rv_diffuse\n"):
                prefix = contents.get(path, "")
                res = case({path: prefix + body})
                rs.append(res)
                cs.append(failed(res, content, path))
        for moves, writes in (([("outside/loader.py", "python/loader.py")], {}),
                              ((), {"python/binary_loader.py": b"\x00\n" + dynamic.encode("utf-8")})):
            res = case(writes, moves)
            rs.append(res)
            cs.append(failed(res, content, "python/loader.py" if moves else "python/binary_loader.py"))
        res = case({**diff, "python/new_module.py": dynamic})
        rs.append(res)
        cs.append(failed(res, content, "python/new_module.py"))
        record("H19e added python/ line importing or dynamically loading rv_diffuse fails", cs, rs)

        rs, cs = [], []
        for missing in ("unrelated", "absent"):
            res = case({"python/run_vision.py": "x = 1\n"}, missing=missing)
            rs.append(res)
            cs.append("fallback base; origin/main history unavailable" in res[1]
                      and failed(res, forbidden, "python/run_vision.py") and failed(res, frozen, "python/run_vision.py"))
            res = case(moves=[("python/run_vision.py", "moved_vision.py")], missing=missing)
            rs.append(res)
            cs.append(failed(res, forbidden, "python/run_vision.py"))
        record("H19f missing merge-base fails closed", cs, rs)

        if os.name != "nt":
            res = case({**diff, "python/caf\u00e9.py": "x = 1\n"})
            record("H19g quoted non-ASCII path is still seen under python/", [failed(res, frozen, "python/caf\u00e9.py")], [res])


        def ast_case(label, path, body):
            res = case({path: contents.get(path, "") + body if path in contents else body})
            marker = ast_content
            out = res[1]
            hit = any(line.startswith("FAIL " + marker) and path in line for line in out.splitlines())
            record(label, [not res[0], hit], [res])

        ast_content = "H7 python/ AST does not load RV diffusion"
        split_cases = [
            ("concat", "import importlib\nm = importlib.import_module('gvd.' + 'rv_' + 'diffuse.hook')\n"),
            ("multiline concat", "import importlib\nm = importlib.import_module('gvd.' +\n    'rv_' +\n    'diffuse.hook')\n"),
            ("adjacent literals", "import importlib\nm = importlib.import_module('gvd.' 'rv_' 'diffuse.hook')\n"),
            ("constant f-string", "import importlib\nm = importlib.import_module(f\"gvd.{'rv_'}diffuse.hook\")\n"),
            ("f-string with constant variable", "import importlib\na = 'rv_'\nm = importlib.import_module(f'gvd.{a}diffuse.hook')\n"),
            ("spec_from_file_location split", "import importlib.util\ns = importlib.util.spec_from_file_location('h', '../gvd/' + 'rv_' + 'diffuse/hook.py')\n"),
            ("runpy.run_module split", "import runpy\nrunpy.run_module(mod_name='gvd.' + 'rv_' + 'diffuse.hook')\n"),
            ("runpy.run_path split", "import runpy\nrunpy.run_path('../gvd/' 'rv_' 'diffuse/hook.py')\n"),
            ("uppercase import", "import GVD.RV_DIFFUSE.hook\n"),
            ("mixed-case from-import", "from GvD import Rv_DiFfUsE\n"),
            ("__import__ concat", "m = __import__('gvd.' + 'rv_' + 'diffuse.hook')\n"),
            ("empty join", "import importlib\nm = importlib.import_module(''.join(['gvd.', 'rv_', 'diffuse.hook']))\n"),
            ("dot join", "import importlib\nm = importlib.import_module('.'.join(['gvd', 'rv_' + 'diffuse', 'hook']))\n"),
            ("format", "m = __import__('gvd.{}{}'.format('rv_', 'diffuse'))\n"),
            ("percent format", "m = __import__('gvd.%s%s' % ('rv_', 'diffuse'))\n"),
            ("constant SmoothHook", "x = getattr(m, 'SMOOTH' + 'HOOK')\n"),
        ]
        for label, body in split_cases:
            ast_case("H19 AST split/constant: " + label, "python/other.py", body)

        guarded = ["python/run_vision.py", "python/rv_far_view.py", "python/viz/rv_far_view.py",
                   "python/control/actuate.py", "python/runtime/heartbeat.py"]
        unresolved = [
            ("getattr importlib", "import importlib\nf = getattr(importlib, attr)\nf(name)\n"),
            ("f-string with variable", "import importlib\nm = importlib.import_module(f'gvd.{name}')\n"),
            ("bytes.fromhex decode", "m = __import__(bytes.fromhex(data).decode())\n"),
            ("chr concat", "m = __import__('gvd.' + chr(code) + rest)\n"),
            ("reverse slice", "m = __import__(value[::-1])\n"),
            ("environment", "import os, importlib\nm = importlib.import_module(os.environ.get('MODULE'))\n"),
            ("exec", "exec(source)\n"),
            ("compile", "c = compile(source, '<s>', 'exec')\n"),
            ("eval", "eval(source)\n"),
            ("runpy.run_module", "import runpy\nrunpy.run_module(name)\n"),
            ("runpy.run_path", "import runpy\nrunpy.run_path(path_name=name)\n"),
            ("spec_from_file_location", "import importlib.util\ns = importlib.util.spec_from_file_location('h', location=name)\n"),
            ("starred arguments", "import importlib\nm = importlib.import_module(*args)\n"),
            ("keyword arguments", "import importlib\nm = importlib.import_module(**kwargs)\n"),
            ("module alias", "import importlib as lib\nim = lib\nim.import_module(name)\n"),
            ("module assignment alias", "import importlib\nim = importlib\nim.import_module(name)\n"),
            ("function alias", "from importlib import import_module as x\ny = x\ny(name)\n"),
            ("getattr loader alias", "import importlib\nf = getattr(importlib, 'import_' + 'module')\nf(name)\n"),
        ]
        for label, body in unresolved:
            ast_case("H19 guarded unresolved load: " + label, "python/run_vision.py", body)

        rs, cs = [], []
        for path in guarded:
            res = case({path: "import importlib\nm = importlib.import_module(name)\n"})
            rs.append(res)
            cs.append(not res[0] and any(line.startswith("FAIL " + ast_content) and path in line for line in res[1].splitlines()))
        record("H19 every guarded file rejects unresolved dynamic loads", cs, rs)

        path_cases = [
            ("literal gvd", "import sys\nsys.path.insert(0, '../gvd')\n"),
            ("appended diffusion", "import sys\nsys.path.append('../gvd/' + 'RV_' + 'DIFFUSE')\n"),
            ("pathlib", "import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).parents[1] / 'gvd'))\n"),
            ("os.path", "import os, sys\np = os.path.join(ROOT, 'gvd', 'rv_' + 'diffuse')\nsys.path.append(p)\n"),
            ("alias", "from sys import path as search\nsearch.extend(['../GVD'])\n"),
            ("relative import", "import sys\nsys.path.insert(0, '../gvd')\nfrom rv_ import x\n"),
        ]
        for label, body in path_cases:
            ast_case("H19 sys.path: " + label, "python/other.py", body)

        encoded = [
            ("bytes", "x = bytes.fromhex('" + b"rv_diffuse".hex() + "').decode()\n"),
            ("chr", "x = " + " + ".join(f"chr({ord(c)})" for c in "rv_diffuse") + "\n"),
            ("reverse", "x = '" + "rv_diffuse"[::-1] + "'[::-1]\n"),
            ("exec", "exec('import gvd.' + 'rv_' + 'diffuse.hook')\n"),
            ("compile", "compile('import gvd.' + 'rv_' + 'diffuse.hook', '<s>', 'exec')\n"),
            ("alias", "import importlib\nim = importlib\nim.import_module('GVD.' + 'RV_' + 'DIFFUSE')\n"),
            ("function alias", "from importlib import import_module as x\nx('gvd.' + 'rv_' + 'diffuse')\n"),
            ("getattr importlib", "import importlib\ngetattr(importlib, 'import_' + 'module')('gvd.' + 'rv_' + 'diffuse')\n"),
        ]
        for label, body in encoded:
            ast_case("H19 AST constructed load: " + label, "python/new_loader.py", body)

        allowed = [
            {"python/run_vision.py": contents["python/run_vision.py"] +
             "import sys, importlib\nsys.path.insert(0, str(ROOT))\n"
             "importlib.import_module('json')\nexec('x = 1')\ngetattr(obj, 'value')\n"},
            {"python/other.py": contents["python/other.py"] +
             "import importlib\nimportlib.import_module(name)\n"},
        ]
        rs = [case(w) for w in allowed]
        record("H19 AST allows harmless loads and repository-root sys.path", [r[0] for r in rs], rs)

        res = case({"python/other.py": "x = 1\n"}, [("outside/loader.py", "gvd/rv_diffuse/moved_in.py")])
        status = _g(r, "diff", "--name-status", "-M", base, "HEAD")
        record("H19h rename into gvd/rv_diffuse plus python/ edit trips the freeze",
               [any(line.startswith("R") and line.split("\t")[1:] == ["outside/loader.py", "gvd/rv_diffuse/moved_in.py"]
                    for line in status.splitlines()),
                failed(res, frozen, "python/other.py")], [res])

        rs, cs = [], []
        for path in ("python/run_vision.py", "python/viz/rv_far_view.py"):
            res = case(diff, deletes=[path])
            rs.append(res)
            cs.extend([failed(res, forbidden, path), failed(res, frozen, path)])
        record("H19i diffusion branch deleting run_vision.py or rv_far_view.py trips the freeze", cs, rs)


def h20_fail_closed_references_and_files():
    """H7 R3: indirect loader references, removal or replacement of guarded files, and benign text."""
    import io
    from unittest import mock

    g = globals()
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")

        def write(rel, body):
            f = r / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            f.write_bytes(data)

        def commit():
            _g(r, "add", "-A")
            _g(r, "commit", "-q", "--allow-empty", "-m", "case")
            return _g(r, "rev-parse", "HEAD")

        initial = ["python/run_vision.py", "python/viz/rv_far_view.py", "python/other.py",
                   "python/caf\u00e9.py", "gvd/rv_diffuse/hook.py", "gvd/rv_diffuse/checkpoints.json",
                   "gvd/rv_diffuse/model.py", "scripts/rv_far_preview.py", "outside/loader.py"]
        contents = {rel: "".join(f"value_{i}_{j} = {j}\n" for j in range(12)) for i, rel in enumerate(initial)}
        dynamic = "import importlib\nloaded = importlib.import_module('gvd.rv_diffuse.hook')\n"
        contents["outside/loader.py"] += dynamic
        for rel, body in contents.items():
            write(rel, body)
        base = commit()
        _g(r, "update-ref", "refs/remotes/origin/main", base)
        _g(r, "config", "core.quotepath", "true")

        def case(writes=None, moves=(), missing="", deletes=()):
            _g(r, "reset", "-q", "--hard", base)
            for src, dst in moves:
                (r / dst).parent.mkdir(parents=True, exist_ok=True)
                _g(r, "mv", src, dst)
            for rel in deletes:
                _g(r, "rm", "-q", rel)
            for rel, body in (writes or {}).items():
                write(rel, body)
            commit()
            if missing == "unrelated":
                other = _g(r, "commit-tree", base + "^{tree}", "-m", "unrelated history")
                _g(r, "update-ref", "refs/remotes/origin/main", other)
            elif missing == "absent":
                _g(r, "update-ref", "-d", "refs/remotes/origin/main")
            else:
                _g(r, "update-ref", "refs/remotes/origin/main", base)

            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": base, "WEIGHTS_PARENT_SHA": base, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), \
                    contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            return ok, buf.getvalue()

        def record(name, conditions, results):
            cond = bool(conditions) and all(conditions)
            detail = "" if cond else " || ".join(out.replace("\n", " | ") for _, out in results)
            g["check"](name, cond, ascii(detail) if detail else "")

        def failed(res, marker, path=None):
            ok, out = res
            return not ok and any(line.startswith("FAIL " + marker) and (path is None or (path + ':' in line if marker == content else repr(path) in line))
                                  for line in out.splitlines())

        counterexamples = {'b01': {'python/run_vision.py': '\n'
                                         'import importlib\n'
                                         "_n = os.environ.get('GVD_MOD')\n"
                                         '_m = (f := importlib.import_module)(_n)\n'},
         'b02': {'python/run_vision.py': '\n'
                                         'import importlib\n'
                                         '_f, _ = importlib.import_module, 1\n'
                                         "_m = _f(os.environ.get('GVD_MOD'))\n"},
         'b03': {'python/control/actuate.py': '\n'
                                              'import importlib\n'
                                              'def _g(n, f=importlib.import_module):\n'
                                              '    return f(n)\n'
                                              "_m = _g(os.environ.get('GVD_MOD'))\n"},
         'b04': {'python/run_vision.py': '\n'
                                         'import importlib.util\n'
                                         "_s = importlib.util.find_spec(os.environ.get('GVD_MOD'))\n"
                                         '_m = importlib.util.module_from_spec(_s)\n'
                                         '_s.loader.exec_module(_m)\n'},
         'b05': {'python/vision_main.py': 'rewritten_0 = 0\n'
                                          'rewritten_1 = 1\n'
                                          'rewritten_2 = 2\n'
                                          'rewritten_3 = 3\n'
                                          'rewritten_4 = 4\n'
                                          'rewritten_5 = 5\n'
                                          'rewritten_6 = 6\n'
                                          'rewritten_7 = 7\n'
                                          'rewritten_8 = 8\n'
                                          'rewritten_9 = 9\n'
                                          'rewritten_10 = 10\n'
                                          'rewritten_11 = 11\n'
                                          'rewritten_12 = 12\n'
                                          'rewritten_13 = 13\n'
                                          'rewritten_14 = 14\n'
                                          'rewritten_15 = 15\n'
                                          'rewritten_16 = 16\n'
                                          'rewritten_17 = 17\n'
                                          'rewritten_18 = 18\n'
                                          'rewritten_19 = 19\n'
                                          'rewritten_20 = 20\n'
                                          'rewritten_21 = 21\n'
                                          'rewritten_22 = 22\n'
                                          'rewritten_23 = 23\n'
                                          'rewritten_24 = 24\n'
                                          'rewritten_25 = 25\n'
                                          'rewritten_26 = 26\n'
                                          'rewritten_27 = 27\n'
                                          'rewritten_28 = 28\n'
                                          'rewritten_29 = 29\n'
                                          'rewritten_30 = 30\n'
                                          'rewritten_31 = 31\n'
                                          'rewritten_32 = 32\n'
                                          'rewritten_33 = 33\n'
                                          'rewritten_34 = 34\n'
                                          'rewritten_35 = 35\n'
                                          'rewritten_36 = 36\n'
                                          'rewritten_37 = 37\n'
                                          'rewritten_38 = 38\n'
                                          'rewritten_39 = 39\n'
                                          'import importlib\n'
                                          "_m = importlib.import_module(os.environ.get('GVD_MOD'))\n",
                 'python/run_vision.py': None},
         'b06': {'python/run_vision.py': '\nfrom scripts import helper_loader\nhelper_loader.load()\n',
                 'scripts/helper_loader.py': 'import importlib\n'
                                             'def load():\n'
                                             "    return importlib.import_module('gvd.' + 'rv_' + 'diffuse.hook')\n"},
         'b07': {'python/run_vision.py': '\nfrom python import helper_loader\nhelper_loader.load()\n',
                 'python/helper_loader.py': 'import codecs\n'
                                            'def load():\n'
                                            "    return __import__(codecs.decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"},
         'b08': {'python/run_vision.py': '\nextra_value = 1\n', 'GVD/Rv_Diffuse/extra.py': 'x = 1\n'},
         'g02 walrus': {'python/run_vision.py': 'import importlib\nm = (f := importlib.import_module)(name)\n'},
         'g04 partial': {'python/run_vision.py': 'import functools, importlib\n'
                                                 'm = functools.partial(importlib.import_module, name)()\n'},
         'g06 list subscript': {'python/run_vision.py': 'import importlib\nm = [importlib.import_module][0](name)\n'},
         'g07 dict subscript': {'python/run_vision.py': 'import importlib\n'
                                                        "m = {'i': importlib.import_module}['i'](name)\n"},
         'g08 conditional callee': {'python/run_vision.py': 'import importlib\n'
                                                            'm = (importlib.import_module if flag else '
                                                            'None)(name)\n'},
         'g14 methodcaller': {'python/run_vision.py': 'import operator, importlib\n'
                                                      "m = operator.methodcaller('import_' + 'module', "
                                                      'name)(importlib)\n'},
         'g15 attrgetter': {'python/run_vision.py': 'import operator, importlib\n'
                                                    "m = operator.attrgetter('import_' + "
                                                    "'module')(importlib)(name)\n"},
         'g18 pkgutil': {'python/run_vision.py': 'import pkgutil\nm = pkgutil.resolve_name(name)\n'},
         'g19 globals builtins': {'python/run_vision.py': "m = globals()['__builtins__'].__import__(name)\n"},
         'g20 builtins dict': {'python/run_vision.py': 'import builtins\n'
                                                       "m = builtins.__dict__['__' + 'import__'](name)\n"},
         'g21 vars builtins': {'python/run_vision.py': "import builtins\nm = vars(builtins)['__import__'](name)\n"},
         'g22 dunder getattribute': {'python/run_vision.py': 'import importlib\n'
                                                             "m = importlib.__getattribute__('import_' + "
                                                             "'module')(name)\n"},
         'g23 sys.modules get': {'python/run_vision.py': 'import sys\n'
                                                         "m = sys.modules.get('importlib').import_module(name)\n"},
         'g26 runpy private': {'python/run_vision.py': 'import runpy\nrunpy._run_module_as_main(name)\n'},
         'g28 pydoc': {'python/run_vision.py': 'import pydoc\nm = pydoc.locate(name)\n'},
         'g29 thread target': {'python/run_vision.py': 'import importlib\n'
                                                       'import threading\n'
                                                       'threading.Thread(target=importlib.import_module, '
                                                       'args=(name,)).start()\n'},
         'g30 map': {'python/run_vision.py': 'import importlib\nms = list(map(importlib.import_module, names))\n'},
         'P2 for alias': {'python/run_vision.py': 'import importlib\n'
                                                  'for f in [importlib.import_module]:\n'
                                                  '    f(name)\n'},
         'P2 with alias': {'python/run_vision.py': 'import importlib, contextlib\n'
                                                   'with contextlib.nullcontext(importlib.import_module) as f:\n'
                                                   '    f(name)\n'},
         'P2 or callee': {'python/run_vision.py': 'import importlib\n(None or importlib.import_module)(name)\n'},
         'P2 lambda default': {'python/run_vision.py': 'import importlib\n'
                                                       '(lambda n, f=importlib.import_module: f(n))(name)\n'},
         'n21 transformed unguarded': {'python/other.py': 'import codecs\n'
                                                          "m = __import__(codecs.decode('tiq.ei_qvsshfr.ubbx', "
                                                          "'rot13'))\n"},
         'n23 transformed unguarded': {'python/other.py': 'm = '
                                                          "__import__('gvd.rv-diffuse.hook'.translate(str.maketrans('-', "
                                                          "'_')))\n"},
         'n24 transformed unguarded': {'python/other.py': 'import base64\n'
                                                          'm = '
                                                          "__import__(base64.b64decode(b'Z3ZkLnJ2X2RpZmZ1c2UuaG9vaw==').decode())\n"}}
        counterexamples.update({'S09 class attribute run_vision': {'python/run_vision.py': 'import importlib, os\n'
                                                                    'class _C:\n'
                                                                    '    f = importlib.import_module\n'
                                                                    "_m = _C.f(os.environ.get('GVD_MOD'))\n"},
         'S09 class attribute actuate': {'python/control/actuate.py': 'import importlib, os\n'
                                                                      'class _C:\n'
                                                                      '    f = importlib.import_module\n'
                                                                      "_m = _C.f(os.environ.get('GVD_MOD'))\n"},
         'S09 class attribute supervisor': {'python/runtime/supervisor_launcher.py': 'import importlib, os\n'
                                                                                     'class _C:\n'
                                                                                     '    f = '
                                                                                     'importlib.import_module\n'
                                                                                     '_m = '
                                                                                     "_C.f(os.environ.get('GVD_MOD'))\n"},
         'S10 list subscript': {'python/run_vision.py': 'import importlib, os\n'
                                                        'm = '
                                                        "[importlib.import_module][0](os.environ.get('GVD_MOD'))\n"},
         'S10 builtins dict': {'python/run_vision.py': 'import builtins, os\n'
                                                       'm = '
                                                       "builtins.__dict__['__import__'](os.environ.get('GVD_MOD'))\n"},
         'S10 dunder getattribute': {'python/run_vision.py': 'import importlib, os\n'
                                                             'm = '
                                                             "importlib.__getattribute__('import_module')(os.environ.get('GVD_MOD'))\n"},
         'S10 conditional': {'python/run_vision.py': 'import importlib, os\n'
                                                     'm = (importlib.import_module if os.name else '
                                                     "None)(os.environ.get('GVD_MOD'))\n"},
         'S11 find_spec': {'python/run_vision.py': 'import importlib.util, os\n'
                                                   "s = importlib.util.find_spec(os.environ.get('GVD_MOD'))\n"
                                                   'm = importlib.util.module_from_spec(s)\n'
                                                   's.loader.exec_module(m)\n'},
         'S11 SourceFileLoader': {'python/run_vision.py': 'from importlib.machinery import SourceFileLoader\n'
                                                          'import os\n'
                                                          "m = SourceFileLoader('h', "
                                                          "os.environ.get('GVD_MOD')).load_module()\n"},
         'S11 zipimport': {'python/run_vision.py': 'import zipimport, os\n'
                                                   "z = zipimport.zipimporter(os.environ.get('GVD_MOD'))\n"},
         'S11 imp': {'python/run_vision.py': "import imp, os\nm = imp.load_source('h', os.environ.get('GVD_MOD'))\n"},
         'S11 getattr module': {'python/run_vision.py': 'import os\nf = getattr(os, attr)\n'},
         'S11 dunder module': {'python/run_vision.py': 'import os\n'
                                                       "f = os.__getattribute__(os.environ.get('GVD_MOD'))\n"},
         'S12 walrus supervisor': {'python/runtime/supervisor_launcher.py': 'import importlib, os\n'
                                                                            '_m = (f := '
                                                                            "importlib.import_module)(os.environ.get('GVD_MOD'))\n"},
         'S17 RV_FAR_PREVIEW case variant': {'scripts/RV_FAR_PREVIEW.py': 'x = 1\n',
                                             'python/run_vision.py': '\nextra_value = 1\n'},
         "S a03 __builtins__['__import__'] split": {'python/run_vision.py': "m = __builtins__['__import__']('gvd.' + "
                                                                            "'rv_' + 'diffuse.hook')\n"},
         "S a04 getattr(__builtins__, '__import__') split": {'python/run_vision.py': 'm = getattr(__builtins__, '
                                                                                     "'__import__')('gvd.' + 'rv_' + "
                                                                                     "'diffuse.hook')\n"},
         "S a05 builtins.__dict__['__import__'] split": {'python/run_vision.py': 'import builtins\n'
                                                                                 'm = '
                                                                                 "builtins.__dict__['__import__']('gvd.' "
                                                                                 "+ 'rv_' + 'diffuse.hook')\n"},
         'S a08 base64 decode then exec': {'python/run_vision.py': 'import base64\n'
                                                                   "exec(base64.b64decode('aW1wb3J0IGd2ZC5ydl9kaWZmdXNlLmhvb2s='))\n"},
         'S a09 codecs decode rot13 then exec': {'python/run_vision.py': 'import codecs\n'
                                                                         "exec(codecs.decode('vzcbeg "
                                                                         "tiq.ei_qvsshfr.ubbx', 'rot13'))\n"},
         'S a10 pkgutil.get_loader split': {'python/run_vision.py': 'import pkgutil\n'
                                                                    "l = pkgutil.get_loader('gvd.' + 'rv_' + "
                                                                    "'diffuse.hook')\n"},
         'S a11 zipimport split': {'python/run_vision.py': 'import zipimport\n'
                                                           "z = zipimport.zipimporter('x.zip').load_module('gvd.' + "
                                                           "'rv_' + 'diffuse.hook')\n"},
         'S a12 SourceFileLoader split path': {'python/run_vision.py': 'from importlib.machinery import '
                                                                       'SourceFileLoader\n'
                                                                       "m = SourceFileLoader('h', 'gvd/rv_' + "
                                                                       "'diffuse/hook.py').load_module()\n"},
         'S a13 ModuleType + exec split': {'python/run_vision.py': 'import types\n'
                                                                   "m = types.ModuleType('h')\n"
                                                                   "exec('import gvd.' + 'rv_diffuse.hook', "
                                                                   'm.__dict__)\n'},
         'S a20 sys.modules manipulation split': {'python/run_vision.py': 'import sys\n'
                                                                          "m = sys.modules['gvd.' + 'rv_' + "
                                                                          "'diffuse.hook']\n"},
         'S a21 imp.load_module split': {'python/run_vision.py': 'import imp\n'
                                                                 "m = imp.load_module('gvd.' + 'rv_' + 'diffuse', "
                                                                 "None, '', ('', '', 0))\n"},
         'S a31 chained assignment alias': {'python/run_vision.py': 'import importlib\n'
                                                                    'a = b = importlib.import_module\n'
                                                                    'm = a(n)\n'},
         'S a53 annotated alias variable': {'python/run_vision.py': 'import importlib\n'
                                                                    'f: object = importlib.import_module\n'
                                                                    'm = f(n)\n'}})
        def apply(files):
            deletes = [k for k, v in files.items() if v is None]
            moves = [files["__move__"]] if "__move__" in files else []
            writes = {}
            for k, v in files.items():
                if k == "__move__" or v is None:
                    continue
                moved_from = next((src for src, dst in moves if dst == k), None)
                if moved_from is not None:
                    writes[k] = contents[moved_from] + v
                else:
                    writes[k] = contents[k] + v if k in contents else v
            return case(writes, moves, deletes=deletes)

        only = g.get("_H20_ONLY")
        for label, files in counterexamples.items():
            if only and not any(label.startswith(x) for x in only):
                continue
            res = apply(files)
            record("H20 counterexample " + label, [not res[0] and "FAIL H7" in res[1]], [res])

        if not only or any(x.startswith("files") for x in only):
            for path in ("python/run_vision.py", "python/viz/rv_far_view.py", "python/control/actuate.py",
                         "python/runtime/heartbeat.py"):
                for operation in ("delete", "rename-out", "rename-in"):
                    # Establish a guarded base file for this case without changing the main fixture.
                    _g(r, "reset", "-q", "--hard", base)
                    _g(r, "update-ref", "refs/remotes/origin/main", base)
                    source = contents.get(path, "safety = 1\n" * 12)
                    if operation == "rename-in":
                        if (r / path).exists():
                            _g(r, "rm", "-q", path)
                    else:
                        write(path, source)
                    local = commit()
                    _g(r, "update-ref", "refs/remotes/origin/main", local)
                    if operation == "delete":
                        _g(r, "rm", "-q", path)
                    elif operation == "rename-out":
                        _g(r, "mv", path, "python/moved_guarded.py")
                    else:
                        (r / path).parent.mkdir(parents=True, exist_ok=True)
                        _g(r, "mv", "python/other.py", path)
                    commit()
                    buf = io.StringIO()
                    with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": local, "WEIGHTS_PARENT_SHA": local, "RES": []}), \
                            mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                        h7_safety()
                        ok = bool(g["RES"]) and not any(not x for x in g["RES"])
                    out = buf.getvalue()
                    _g(r, "reset", "-q", "--hard", base)
                    _g(r, "update-ref", "refs/remotes/origin/main", base)
                    record(f"H20 files {operation} {path}",
                           [not ok and any(line.startswith("FAIL H7 guarded files are not deleted or renamed") and path in line
                                           for line in out.splitlines())], [(ok, out)])

            # Rename into a guarded filename that did not previously exist.
            res = case(moves=[("python/other.py", "python/rv_far_view.py")])
            record("H20 files rename-in new guarded path",
                   [not res[0] and "FAIL H7 guarded files are not deleted or renamed" in res[1]], [res])
            res = case({"python/other.py": contents["python/other.py"] + "# source changed\n",
                        "python/rv_far_view.py": contents["python/other.py"]})
            record("H20 files copy-in guarded path",
                   [not res[0] and "FAIL H7 guarded files are not deleted or renamed" in res[1]
                    and "python/rv_far_view.py" in res[1]], [res])
            res = case({"python/other.py": contents["python/other.py"],
                        "python/runtime/actuate.py": contents["python/other.py"],
                        "python/control/override.py": contents["outside/loader.py"]})
            record("H20 files copy-in unchanged source",
                   [not res[0] and "FAIL H7 guarded files are not deleted or renamed" in res[1]], [res])
            res = case({"python/other.py": "x = 1\n"})
            res2 = case(moves=[("python/other.py", "python/moved_other.py")])
            record("H20 files ordinary unguarded rename remains allowed", [res[0], res2[0]], [res, res2])

        mutant_cases = {'B04': {'python/RUN_VISION.py': 'import importlib\nm = importlib.import_module(name)\n'},
         'B06': {'python/other.py': 'def (:\nload GVD.RV_ZZZ\n'},
         'B07': {'python/other.py': "import importlib\nm = importlib.import_module('g' + 'vd')\n"},
         'B13': {'python/run_vision.py': "n = 'json'\n"
                                         'def f(n):\n'
                                         '    import importlib\n'
                                         '    return importlib.import_module(n)\n'},
         'B18': {'python/other.py': "m = __import__('gvd.Xdiffuse.hook'.replace('X', 'rv_'))\n"},
         'B19': {'python/other.py': 'm = '
                                    "__import__(bytes.fromhex('fffe6700760064002e00720076005f0064006900660066007500730065002e0068006f006f006b00').decode('utf-16'))\n"},
         'B21': {'python/other.py': "import sys\nsys.modules['sys'].path.append('../' + 'gvd')\n"},
         'B22': {'python/other.py': "import sys\nh = g\ng = f\nf = sys\nh.path.append('../' + 'gvd')\n"},
         'B31': {'python/run_vision.py': 'import runpy\nf = getattr(runpy, attr)\n'},
         'B32': {'python/other.py': 'exec("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\n'},
         'B33': {'python/run_vision.py': "import importlib\nm = importlib.import_module('.hook', 1)\n"},
         'B36': {'python/other.py': "import sys\nsys.path += ['../gvd']\n"},
         'B37': {'python/other.py': "import sys\nsys.path.append('..\\\\gvd')\n"},
         'B45': {'__move__': ('python/run_vision.py', 'python/vision_main.py'),
                 'python/vision_main.py': 'import importlib\nm = importlib.import_module(name)\n'},
         'B50': {'python/other.py': 'def (:\nimport RV_DIFFUSE\n'}}
        if not only or "B04" in only:
            values = [_h7_guarded("python/RUN_VISION.py"), _h7_guarded("PYTHON/runtime/HEARTBEAT.py")]
            record("H20 mutant B04 case-insensitive guarded paths", values, [(False, str(values))])

        for label, files in mutant_cases.items():
            if only and not any(label.startswith(x) for x in only):
                continue
            res = apply(files)
            conditions = [not res[0] and "FAIL H7" in res[1]]
            if label == "B45":
                conditions.append(any(line.startswith("FAIL H7 python/ AST does not load RV diffusion")
                                      and "python/vision_main.py:" in line for line in res[1].splitlines()))
            record("H20 mutant " + label, conditions, [res])

        benign = {'comment': '# TODO: do not import rv_diffuse here\n',
         'docstring': '"""This module must stay isolated from SmoothHook and gvd.rv_diffuse."""\n',
         'identifier': 'rv_diffuse_enabled = False\nif rv_diffuse_enabled:\n    print(rv_diffuse_enabled)\n',
         'gvd.rv_ string': "msg = 'see gvd.rv_far_view'\nprefix = 'gvd.rv_'\n",
         'normal guarded code': 'import re, sys, importlib\n'
                                'import importlib.util\n'
                                'sys.path.insert(0, str(ROOT))\n'
                                "pattern = re.compile('x')\n"
                                'model.eval()\n'
                                "json_mod = importlib.import_module('json')\n"
                                "exec('x = 1')\n"
                                "getattr(obj, 'value')\n",
         'S a22 comment containing loader name': '# importlib.import_module is not used here\nx = 1\n',
         'S a23 docstring containing loader name': '"""Uses importlib.import_module elsewhere."""\nx = 1\n',
         'S a24 comment containing rv_diffuse token': '# see rv_diffuse notes\nx = 1\n',
         'S a25 docstring containing rv_diffuse token': '"""see rv_diffuse notes"""\nx = 1\n',
         'S a26 harmless importlib.import_module constant': "import importlib\nm = importlib.import_module('json')\n",
         'S a27 harmless exec of constant': "exec('x = 1')\n",
         'S module constant getattr': 'import subprocess\n'
                                      "flags = getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)\n"
                                      'n = len([1])\n',
         'multiline docstring and inline comment': 'def f():\n'
                                                   '    """First line.\n'
                                                   '    Does not load rv_diffuse or SmoothHook.\n'
                                                   '    """\n'
                                                   '    return 1  # rv_diffuse stays disabled\n'}
        if not only or any(x.startswith("benign") for x in only):
            for label, text in benign.items():
                rs = [case({path: contents[path] + text}) for path in ("python/run_vision.py", "python/other.py")]
                record("H20 benign " + label, [x[0] for x in rs], rs)

            real_root = Path(__file__).resolve().parents[1]
            real_files = ["python/run_vision.py", "python/viz/rv_far_view.py", "python/control/actuate.py",
                          "python/control/engage_io.py", "python/runtime/frame_gate.py", "python/runtime/conf_gate.py",
                          "python/runtime/shadow.py", "python/collect/tech_watchdog.py", "python/control/launch_guard.py",
                          "python/control/override.py", "python/runtime/supervisor_launcher.py",
                          "python/viz/rv_offline_rerender.py", "python/viz/rv_diff_cond.py",
                          "python/viz/rv_difix_backend.py", "python/train/train_scene.py"]
            _g(r, "reset", "-q", "--hard", base)
            _g(r, "update-ref", "refs/remotes/origin/main", base)
            real_data = {path: (real_root / path).read_bytes() for path in real_files if (real_root / path).is_file()}
            for path, data in real_data.items():
                write(path, data)
            local = commit()
            _g(r, "update-ref", "refs/remotes/origin/main", local)
            for path, data in real_data.items():
                write(path, data + b'\n_h20_benign_edit = 1  # plain comment\n_h20_rv_diffuse_enabled = False\n')
            commit()
            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": local, "WEIGHTS_PARENT_SHA": local, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            record("H20 benign normal existing guarded files", [ok and len(real_data) == len(real_files)], [(ok, buf.getvalue())])



H21_LOAD = "import codecs\ndef load():\n    return __import__(codecs.decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"


def h21_r4_returned_modules_helpers_and_files():
    """H7 R4: returned loader modules, __globals__, dynamic helper imports, scripts/ symlinks, ignored submodules, false positives."""
    import io
    from unittest import mock

    g = globals()
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")

        def write(rel, body):
            f = r / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            f.write_bytes(data)

        staged_links = []

        def commit():
            _g(r, "add", "-A")
            for args in staged_links:
                _g(r, *args)  # git add -A drops a gitlink whose directory is absent
            _g(r, "commit", "-q", "--allow-empty", "-m", "case")
            return _g(r, "rev-parse", "HEAD")

        initial = ["python/run_vision.py", "python/viz/rv_far_view.py", "python/other.py",
                   "python/caf\u00e9.py", "gvd/rv_diffuse/hook.py", "gvd/rv_diffuse/checkpoints.json",
                   "gvd/rv_diffuse/model.py", "scripts/rv_far_preview.py", "outside/loader.py"]
        contents = {rel: "".join(f"value_{i}_{j} = {j}\n" for j in range(12)) for i, rel in enumerate(initial)}
        dynamic = "import importlib\nloaded = importlib.import_module('gvd.rv_diffuse.hook')\n"
        contents["outside/loader.py"] += dynamic
        for rel, body in contents.items():
            write(rel, body)
        base = commit()
        _g(r, "update-ref", "refs/remotes/origin/main", base)
        _g(r, "config", "core.quotepath", "true")

        def case(writes=None, moves=(), missing="", deletes=()):
            _g(r, "reset", "-q", "--hard", base)
            for src, dst in moves:
                (r / dst).parent.mkdir(parents=True, exist_ok=True)
                _g(r, "mv", src, dst)
            for rel in deletes:
                _g(r, "rm", "-q", rel)
            for rel, body in (writes or {}).items():
                write(rel, body)
            commit()
            if missing == "unrelated":
                other = _g(r, "commit-tree", base + "^{tree}", "-m", "unrelated history")
                _g(r, "update-ref", "refs/remotes/origin/main", other)
            elif missing == "absent":
                _g(r, "update-ref", "-d", "refs/remotes/origin/main")
            else:
                _g(r, "update-ref", "refs/remotes/origin/main", base)

            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": base, "WEIGHTS_PARENT_SHA": base, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), \
                    contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            return ok, buf.getvalue()

        def record(name, conditions, results):
            cond = bool(conditions) and all(conditions)
            detail = "" if cond else " || ".join(out.replace("\n", " | ") for _, out in results)
            g["check"](name, cond, ascii(detail) if detail else "")

        def run_h7(local_base):
            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": local_base, "WEIGHTS_PARENT_SHA": local_base, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                crashed = None
                try:
                    h7_safety()
                except Exception as exc:  # a crash is a failure, never a pass
                    crashed = f"{type(exc).__name__}: {exc}"
                ok = crashed is None and bool(g["RES"]) and not any(not x for x in g["RES"])
            out = buf.getvalue() + (f"\nCRASH {crashed}" if crashed else "")
            return ok, out

        def fresh():
            _g(r, "reset", "-q", "--hard", base)
            _g(r, "clean", "-qfdx")
            _g(r, "update-ref", "refs/remotes/origin/main", base)

        def scenario(base_writes=None, base_links=None, writes=None, links=None, moves=(), deletes=(), raw=()):
            """Commit a base state, then a head state. links maps path -> symlink target."""
            fresh()
            for rel, data in (base_writes or {}).items():
                write(rel, data)
            for rel, target in (base_links or {}).items():
                (r / rel).parent.mkdir(parents=True, exist_ok=True)
                os.symlink(target, r / rel)
            staged_links.clear()
            for args in raw:
                if args[0] == "base":
                    staged_links.append(args[1])
            local = commit()
            _g(r, "update-ref", "refs/remotes/origin/main", local)
            for src, dst in moves:
                (r / dst).parent.mkdir(parents=True, exist_ok=True)
                if (r / dst).exists() or (r / dst).is_symlink():
                    _g(r, "rm", "-q", "-r", dst)
                _g(r, "mv", src, dst)
            for rel in deletes:
                _g(r, "rm", "-q", "-r", rel)
            for rel, data in (writes or {}).items():
                if (r / rel).is_symlink():
                    (r / rel).unlink()
                write(rel, data)
            for rel, target in (links or {}).items():
                (r / rel).parent.mkdir(parents=True, exist_ok=True)
                if (r / rel).is_symlink() or (r / rel).exists():
                    (r / rel).unlink()
                os.symlink(target, r / rel)
            for args in raw:
                if args[0] == "head":
                    staged_links[:] = [args[1]]
            commit()
            staged_links.clear()
            res = run_h7(local)
            fresh()
            return res

        def appended(path, text):
            return contents[path] + text if path in contents else text

        RV = "python/run_vision.py"
        E = "os.environ.get('GVD_MOD')"

        blocked = {
            # Skeptic R3 completion findings 1-4 and Breaker N01/N02.
            "P01 returned module __import__": {RV: f"\nimport os\n_m = __import__('importlib').import_module({E})\n"},
            "N01 returned module env subscript": {RV: "\n__import__('importlib').import_module(__import__('os').environ['GVD_MOD'])\n"},
            "P02 importlib returns runpy": {RV: f"\nimport os, importlib\nimportlib.import_module('runpy').run_module({E})\n"},
            "c06 returned builtins": {RV: "\nimport os\n_m = __import__('builtins').__import__(os.environ.get('GVD_MOD'))\n"},
            "c11 returned builtins dict": {RV: "\nimport os, importlib\n_m = importlib.import_module('builtins').__dict__['__import__'](os.environ.get('GVD_MOD'))\n"},
            "R4 assigned returned module": {RV: f"\nimport os\n_lib = __import__('importlib')\n_m = _lib.import_module({E})\n"},
            "R4 returned module getattr": {RV: f"\nimport os\n_m = getattr(__import__('importlib'), 'import_module')({E})\n"},
            "R4 unresolved returned module": {RV: f"\nimport os\n_m = __import__(os.environ.get('GVD_LIB')).import_module({E})\n"},
            "P23 function __globals__": {RV: f"\nimport os, importlib\ndef _g():\n    pass\n_m = _g.__globals__['importlib'].import_module({E})\n"},
            "P15 helper dynamic import constant": {RV: "\nimport importlib\n_h = importlib.import_module('scripts.helper_h')\n_h.load()\n",
                                                   "scripts/helper_h.py": H21_LOAD},
            "h06 helper via exec import": {RV: "\nexec('import helper_h')\n", "scripts/helper_h.py": H21_LOAD},
            "R4 helper via __import__": {RV: "\n_h = __import__('helper_h')\n", "scripts/helper_h.py": H21_LOAD},
            "P17 helper dynamic load": {RV: "\nimport hdyn\nhdyn.load()\n",
                                        "python/hdyn.py": f"import os, importlib\ndef load():\n    return importlib.import_module({E})\n"},
            "h01 scripts helper dynamic load": {RV: "\nfrom scripts import helper_h\n",
                                                "scripts/helper_h.py": f"import os, importlib\ndef load():\n    return importlib.import_module({E})\n"},
        }
        for label, files in blocked.items():
            writes = {k: appended(k, v) if k in contents else v for k, v in files.items()}
            res = scenario(writes=writes)
            record("H21 repro " + label, [not res[0] and "FAIL H7" in res[1]], [res])

        # Symlinks under scripts/ that point at the diffusion package or hook.
        symlink_cases = [
            ("N02 scripts symlink package", None, {"scripts/s": "../gvd/rv_diffuse"}, "\nfrom scripts.s import hook\n"),
            ("P29 scripts helper_pkg symlink", None, {"scripts/helper_pkg": "../gvd/rv_diffuse"}, "\nfrom scripts.helper_pkg import hook\n"),
            ("P28 scripts symlink file", None, {"scripts/helper_link.py": "../gvd/rv_diffuse/hook.py"}, "\nfrom scripts import helper_link\n"),
            ("R4 scripts symlink via dynamic import", None, {"scripts/s": "../gvd/rv_diffuse"}, "\nimport importlib\nimportlib.import_module('scripts.s.hook')\n"),
        ]
        for label, _, links, text in symlink_cases:
            res = scenario(writes={RV: contents[RV] + text}, links=links)
            record("H21 repro " + label, [not res[0] and "FAIL H7" in res[1]], [res])
        res = scenario(base_links={"scripts/s": "../gvd/rv_diffuse"}, writes={RV: contents[RV] + "\nfrom scripts.s import hook\n"})
        record("H21 repro scripts symlink already in base", [not res[0] and "FAIL H7" in res[1]], [res])
        res = scenario(base_writes={"scripts/helper_link.py": "x = 1\n"},
                       writes={RV: contents[RV] + "\nfrom scripts import helper_link\n"},
                       links={"scripts/helper_link.py": "../gvd/rv_diffuse/hook.py"})
        record("H21 repro scripts helper changed into symlink", [not res[0] and "FAIL H7" in res[1]], [res])
        res = scenario(writes={RV: contents[RV] + "\nfrom s import hook\n"}, links={"python/s": "../gvd/rv_diffuse"})
        record("H21 control C02 python symlink stays blocked", [not res[0] and "FAIL H7" in res[1]], [res])

        # Ignored submodules: .gitmodules ignore = all must not hide gitlink changes.
        def gitlink(oid):
            return ["update-index", "--add", "--cacheinfo", f"160000,{oid},gvd/rv_diffuse/sub"]

        gm = '[submodule "s"]\n\tpath = gvd/rv_diffuse/sub\n\turl = ./s\n\tignore = all\n'
        for label, ignored, update in (("N07 ignored submodule update", True, True),
                                       ("N07b ignored submodule add", True, False),
                                       ("C07 visible submodule update", False, True)):
            bw = {".gitmodules": gm} if ignored else {}
            raw = [("base", gitlink("1" * 40))] if update else []
            raw.append(("head", gitlink("2" * 40)))
            res = scenario(base_writes=bw, writes={RV: contents[RV] + "x = 1\n"}, raw=raw)
            record("H21 repro " + label, [not res[0] and "FAIL H7" in res[1]], [res])

        # Breaker minor gaps.
        minor = {}
        res = scenario(writes={"python/copied.py": contents[RV] + "import os as _os, importlib as _il\n_m = _il.import_module(_os.environ['GVD_MOD'])\n"})
        minor["N05 copy of guarded file with dynamic load"] = res
        res = scenario(moves=[("python/other.py", RV)],
                       writes={RV: contents["python/other.py"] + "one_more = 1\n"})
        minor["r24 rename-in modified source over existing guarded"] = res
        res = scenario(writes={RV: contents["python/other.py"]})
        minor["r08 copy unchanged other over existing guarded"] = res
        nested = "__import__('gvd.' + 'rv_' + 'diffuse.hook')"
        for _ in range(4):
            nested = "exec(" + repr(nested) + ")"
        minor["c39 nested exec depth 4"] = scenario(writes={RV: contents[RV] + nested + "\n"})
        for label, res in minor.items():
            record("H21 repro " + label, [not res[0] and "FAIL H7" in res[1]], [res])
        res = scenario(writes={"python/cr.py": b"# comment\rx = 1\ry = 'rv_diffuse'\r"})
        record("H21 repro d07 CR-only forbidden file fails without crash",
               [not res[0] and "CRASH" not in res[1]], [res])
        res = scenario(writes={"python/cr_ok.py": b"# comment\rx = 1\r"})
        record("H21 benign CR-only file passes without crash", [res[0] and "CRASH" not in res[1]], [res])

        # Breaker false positives: these must pass.
        benign = {
            "p13 parameter named eval": "def f(eval):\n    return eval\n",
            "p17 getattr json dynamic": "import json\nv = getattr(json, key)\n",
            "p30 local exec variable": "def f():\n    exec = []\n    return exec\n",
        }
        for label, text in benign.items():
            res = scenario(writes={RV: contents[RV] + text})
            record("H21 benign " + label, [res[0]], [res])
        p08 = "from __future__ import annotations\nimport importlib.machinery\ndef f(x: importlib.machinery.ModuleSpec):\n    return x\n"
        res = scenario(writes={RV: contents[RV] + p08})
        record("H21 guarded p08 ModuleSpec type hint blocked", [not res[0] and "annotation evaluation trigger" in res[1]], [res])
        res = scenario(writes={"python/independent_hint.py": p08})
        record("H21 benign unguarded p08 ModuleSpec type hint", [res[0]], [res])
        res = scenario(deletes=["outside/loader.py"], writes={"python/runtime/heartbeat.py": "fresh = 1\n"})
        record("H21 benign t04 delete unrelated plus add new safety file", [res[0]], [res])

        # Regression probes for mutants that survived R3 (Skeptic S*, Breaker B*/R*).
        probes = {
            "S04": {RV: "\n_m = __builtins__['ex' + 'ec'](name)\n"},
            "S05": {RV: "\nimport importlib\n_f = importlib.__dict__['reload']\n"},
            "S06": {RV: "\nimport os\n_f = getattr(os, 'import_' + 'module')\n"},
            "S10": {RV: "\nfrom builtins import exec as _e\n_e(name)\n"},
            "S12": {RV: "\nimport pydoc\npydoc.help(name)\n"},
            "S13": {RV: "\nimport pkgutil\n_f = pkgutil.iter_modules\n"},
            "S14": {RV: "\nimport importlib\nfoo(vars(importlib))\n"},
            "S15": {RV: "\nimport importlib.util\nimportlib.util.module_from_spec(spec)\n"},
            "S17": {RV: "\n_g = getattr\n"},
            "S19": {RV: "\nimport importlib\n_f = importlib.reload\n"},
            "S20": {RV: "\nimport importlib\n_f = importlib.__dict__[name]\n"},
            "S30": {RV: "\nfrom importlib.util import spec_from_file_location\nspec_from_file_location('json', 3)\n"},
            "B20": {RV: "\nimport os, importlib\nname = os.environ.get('GVD_MOD')\nm = getattr(importlib, 'import_module')(name)\n"},
            "B23": {RV: "\nimport importlib as I\nf = getattr(I, attr)\nf(name)\n"},
            "B25": {RV: "\nimport builtins\nbuiltins.exec(name)\n"},
            "B26": {RV: "\nimport pkgutil\nm = pkgutil.resolve_name('runpy')\nf = m.run_path\nf(name)\n"},
            "B30": {RV: "\nimport runpy\nf = getattr(runpy, attr)\n"},
            "B31": {RV: "\nimport builtins\nf = getattr(builtins, attr)\n"},
            "B34": {RV: "\nm = __import__('gvd', fromlist=fl)\n"},
            "B43": {RV: "\ndef (:\nx = mod.SmoothHook\n"},
            "B53": {"python/new_upper.py": "import GVD\n"},
            "B54": {RV: "\nimport importlib\nm = importlib.import_module(*args)\n"},
            "B55": {RV: "\nimport importlib\nm = importlib.import_module(**kw)\n"},
            "R09": {RV: "\nimport importlib\nlib = importlib.reload\n"},
            "R10": {RV: "\nimport importlib\nimportlib._bootstrap._find_and_load(name)\n"},
            "R12": {RV: "\nimport builtins\nx = builtins.getattr\n"},
            "R14": {RV: "\nm = globals()[key](name)\n"},
            "S29": {RV: "\nimport bare_helper\n", "scripts/bare_helper.py": "import importlib\ndef load():\n    return importlib.import_module('gvd.' + 'rv_' + 'diffuse.hook')\n"},
        }
        for label, files in probes.items():
            writes = {k: appended(k, v) if k in contents else v for k, v in files.items()}
            res = scenario(writes=writes)
            record("H21 mutant " + label, [not res[0] and "FAIL H7" in res[1]], [res])

        res = scenario(writes={RV: "../gvd/rv_diffuse/hook.py"}, links={RV: "../gvd/rv_diffuse/hook.py"})
        record("H21 mutant S23 type change guarded file to symlink", [not res[0] and "FAIL H7" in res[1]], [res])

        # File-scope mutants need base files that the default fixture lacks.
        fresh()
        write("python/viz/cam_warp.py", "warp = 1\n" * 12)
        write("python/runtime/heartbeat_seed.py", "hb = 1\n")
        local = commit()
        _g(r, "update-ref", "refs/remotes/origin/main", local)

        def step(fn):
            fn()
            commit()
            res = run_h7(local)
            _g(r, "reset", "-q", "--hard", local)
            return res

        def mv(src, dst):
            def go():
                if (r / dst).exists():
                    _g(r, "rm", "-q", dst)
                _g(r, "mv", src, dst)
            return go

        res = step(mv("python/viz/cam_warp.py", RV))
        record("H21 mutant S24 move other file over guarded file", [not res[0] and "FAIL H7" in res[1]], [res])
        res = step(lambda: (write("outside/new_source.txt", "same = 1\n"), write("python/runtime/new_aeb.py", "same = 1\n")))
        record("H21 mutant S25 copy from unchanged source into new guarded name", [not res[0] and "FAIL H7" in res[1]], [res])

        def rename_edit():
            _g(r, "mv", "python/viz/cam_warp.py", "python/runtime/heartbeat_new.py")
            write("python/runtime/heartbeat_new.py", "warp = 1\n" * 12 + "edited = 1\n")
        res = step(rename_edit)
        record("H21 mutant S26 rename with edit into new guarded name", [not res[0] and "FAIL H7" in res[1]], [res])
        res = step(mv("python/viz/cam_warp.py", RV))
        record("H21 mutant R04 exact move over existing guarded file", [not res[0] and "FAIL H7" in res[1]], [res])
        res = step(lambda: (write("gvd/rv_diffuse./extra.py", "x = 1\n"), write(RV, contents[RV] + "x = 1\n")))
        record("H21 mutant R06 trailing dot diffusion dir", [not res[0] and "FAIL H7" in res[1]], [res])
        fresh()




def h22_runtime_backstop():
    """Import and exec every python/ entrypoint with diffusion off; no gvd.rv_diffuse module may load.

    GVD_MOD is set to gvd.rv_diffuse.hook so an env-driven loader would be visible.
    Side effects are stubbed: no camera, no BeamNG, argv is --help.
    """
    import subprocess as sp
    root = ROOT
    entries = []
    for path in sorted((root / "python").rglob("*.py")):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if "__main__" in text:
            entries.append(path.relative_to(root).as_posix())
    check("H22 runtime backstop found python/ entrypoints", bool(entries), str(entries[:3]))
    runner = r"""
import os, sys, runpy
os.environ["GVD_MOD"] = "gvd.rv_diffuse.hook"
sys.argv = [sys.argv[1], "--help"]
target = sys.argv[0]
mode = os.environ.get("H22_MODE", "import")
try:
    if mode == "exec":
        runpy.run_path(target, run_name="__main__")
    else:
        rel = os.path.relpath(target, os.getcwd())
        mod = rel[:-3].replace(os.sep, ".")
        __import__(mod)
except SystemExit:
    pass
except BaseException as exc:
    print("ENTRY_ERROR", type(exc).__name__, exc)
loaded = sorted(m for m in sys.modules if m == "gvd.rv_diffuse" or m.startswith("gvd.rv_diffuse."))
print("LOADED", ",".join(loaded))
"""
    leaks = []
    errors = []
    for rel in entries:
        for mode in ("import", "exec"):
            env = os.environ.copy()
            env["GVD_MOD"] = "gvd.rv_diffuse.hook"
            env["H22_MODE"] = mode
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            try:
                cp = sp.run([sys.executable, "-c", runner, str(root / rel)], cwd=root, env=env,
                            capture_output=True, text=True, timeout=40)
            except sp.TimeoutExpired:
                errors.append(f"{rel} {mode} timeout")
                continue
            out = (cp.stdout or "") + (cp.stderr or "")
            loaded = ""
            for line in out.splitlines():
                if line.startswith("LOADED"):
                    loaded = line[len("LOADED"):].strip()
            if loaded:
                leaks.append(f"{rel} {mode}: {loaded}")
            if "ENTRY_ERROR" in out and mode == "import":
                errors.append(f"{rel} {mode}: " + out.split("ENTRY_ERROR", 1)[1].splitlines()[0][:120])
    check("H22 entrypoints do not load gvd.rv_diffuse", not leaks, str(leaks[:4]))
    # Import errors are recorded but do not hide a diffusion load. Exec may exit via argparse.
    print("INFO H22 entrypoints = " + str(len(entries)) + " import errors = " + str(errors[:6]), flush=True)

    # Runtime confirmation that the R4 repro snippets do load diffusion when executed.
    repros = {
        "P01": "import os\n_m = __import__('importlib').import_module(os.environ.get('GVD_MOD'))\n",
        "N01": "__import__('importlib').import_module(__import__('os').environ['GVD_MOD'])\n",
        "P02": "import os, importlib\nimportlib.import_module('runpy').run_module(os.environ.get('GVD_MOD'))\n",
        "P23": "import os, importlib\ndef _g():\n    pass\n_m = _g.__globals__['importlib'].import_module(os.environ.get('GVD_MOD'))\n",
    }
    missed = []
    for label, src in repros.items():
        env = os.environ.copy()
        env["GVD_MOD"] = "gvd.rv_diffuse.hook"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = src + "\nimport sys\nprint('LOADED', ','.join(sorted(m for m in sys.modules if m.startswith('gvd.rv_diffuse'))))\n"
        cp = sp.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, timeout=40)
        out = (cp.stdout or "") + (cp.stderr or "")
        if "gvd.rv_diffuse" not in out:
            missed.append(label + ": " + out[-200:])
    check("H22 repro snippets load gvd.rv_diffuse at runtime", not missed, str(missed[:3]))


def h23_survivor_diagnostics():
    """H7 reports each overlapping finding, so removing any one of them is visible."""
    from unittest import mock

    g = globals()
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")
        (r / "python").mkdir()
        (r / "python/run_vision.py").write_text("value = 1\n", encoding="utf-8")
        (r / "python/other.py").write_text("other = 2\n", encoding="utf-8")
        _g(r, "add", "-A")
        _g(r, "commit", "-q", "-m", "base")
        base = _g(r, "rev-parse", "HEAD")
        _g(r, "update-ref", "refs/remotes/origin/main", base)

        def run(guarded, other):
            _g(r, "reset", "-q", "--hard", base)
            (r / "python/run_vision.py").write_text("value = 1\n" + guarded, encoding="utf-8")
            (r / "python/other.py").write_text("other = 2\n" + other, encoding="utf-8")
            _g(r, "add", "-A")
            _g(r, "commit", "-q", "-m", "case")
            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": base, "WEIGHTS_PARENT_SHA": base, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            return ok, buf.getvalue()

        for label, guarded, other, expected in (
            ("B30 unresolved getattr on importlib", "import importlib\nf = getattr(importlib, attr)\n", "",
             "unresolved getattr on loader module: getattr(importlib, attr)"),
            ("B31 unresolved getattr on runpy", "import runpy\nf = getattr(runpy, attr)\n", "",
             "unresolved getattr on loader module: getattr(runpy, attr)"),
            ("B31 unresolved getattr on builtins", "import builtins\nf = getattr(builtins, attr)\n", "",
             "unresolved getattr on loader module: getattr(builtins, attr)"),
            ("B34 fromlist loads diffusion prefix", "", "__import__('x', fromlist=['gvd.r' + 'v_'])\n",
             "__import__: x.gvd.rv_"),
        ):
            ok, out = run(guarded, other)
            line = next((l for l in out.splitlines() if l.startswith("FAIL H7 python/ AST does not load RV diffusion")), "")
            good = not ok and expected in line
            check("H23 " + label, good, "" if good else ascii(out))

        ok, out = run("import json\nf = getattr(json, key)\n", "__import__('a', fromlist=['b'])\n")
        check("H23 benign lookups pass", ok, "" if ok else ascii(out))


def h24_shadowing_symlinks_and_copy_regressions():
    """Breaker R4: scope-correct shadowing, symlink chains, helper discovery, copies, and remaining mutants."""
    from unittest import mock

    cases = [('F01 F01_control', {'base': {}, 'writes': {'python/run_vision.py': 'def f(x=eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")): pass\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 F01_shadow_default', {'base': {}, 'writes': {'python/run_vision.py': 'def f(eval=eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")): pass\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 targeted_shadow_comprehension', {'base': {}, 'writes': {'python/run_vision.py': 'def f():\n xs = [exec for exec in ()]\n exec("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\nf()\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 targeted_shadow_decorator', {'base': {}, 'writes': {'python/run_vision.py': 'import os\nname = os.environ[\'GVD_MOD\']\ndef ident(x):\n x("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\n return lambda f: f\n@ident(eval)\ndef f(eval=None):\n pass\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 targeted_shadow_default_runtime', {'base': {}, 'writes': {'python/run_vision.py': 'import os\nname = os.environ[\'GVD_MOD\']\nname = "__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')"\ndef f(eval=eval(name)):\n pass\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 targeted_shadow_global', {'base': {}, 'writes': {'python/run_vision.py': 'def f():\n global exec\n if False:\n  exec = 1\n exec("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\nf()\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 targeted_shadow_lambda_default', {'base': {}, 'writes': {'python/run_vision.py': 'f = lambda eval=eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')"): 1\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F01 targeted_shadow_nested_function', {'base': {}, 'writes': {'python/run_vision.py': 'def f():\n def inner():\n  exec = 1\n exec("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\nf()\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F02_root_symlink', {'base': {}, 'writes': {'s': ['symlink', 'gvd/rv_diffuse'], 'python/run_vision.py': 'from s import hook\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F03_symlink_chain', {'base': {}, 'writes': {'outside/a': ['symlink', '../gvd/rv_diffuse'], 'scripts/s': ['symlink', '../outside/a'], 'python/run_vision.py': 'from scripts.s import hook\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F04_helper_constant_variable', {'base': {}, 'writes': {'python/run_vision.py': "import importlib\nH = 'scripts.h'\nimportlib.import_module(H)\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F04_control', {'base': {}, 'writes': {'python/run_vision.py': "import importlib\nimportlib.import_module('scripts.h')\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F05_returned_keyword', {'base': {}, 'writes': {'python/run_vision.py': "import importlib, os\nimportlib.import_module(name='importlib').import_module(os.environ['GVD_MOD'])\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F06_edit_guarded_delete_unrelated', {'base': {'python/run_vision.py': 'import os\nimport json\n\ndef main():\n    return json.dumps(os.getcwd())\n', 'python/other.py': "import os\nimport json\n\ndef main():\n    return json.dumps(os.listdir('.'))\n"}, 'writes': {'python/run_vision.py': 'import os\nimport json\n\ndef main():\n    return json.dumps(os.getcwd())\n\nVALUE = 1\n'}, 'deletes': ['python/other.py'], 'moves': []}, 'allowed'), ('F06_control_no_delete', {'base': {'python/run_vision.py': 'import os\nimport json\n\ndef main():\n    return json.dumps(os.getcwd())\n'}, 'writes': {'python/run_vision.py': 'import os\nimport json\n\ndef main():\n    return json.dumps(os.getcwd())\n\nVALUE = 1\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('F07_duplicate_of_edited_guarded', {'base': {'python/run_vision.py': 'x = 1\n'}, 'writes': {'python/run_vision.py': 'x = 2\n', 'python/snapshot.py': 'x = 2\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('F08_empty_guarded_file', {'base': {'outside/empty.txt': ''}, 'writes': {'python/run_vision.py': ''}, 'deletes': [], 'moves': []}, 'allowed'), ('F09_unrelated_import_method', {'base': {}, 'writes': {'python/run_vision.py': "class Registry:\n    def import_module(self, name):\n        return self\nregistry = Registry()\nregistry.description = 'ok'\nx = registry.import_module('runpy').description\n"}, 'deletes': [], 'moves': []}, 'allowed'), ('F10_independent_similar_unguarded', {'base': {'python/run_vision.py': 'item_0 = 0\nitem_1 = 1\nitem_2 = 2\nitem_3 = 3\nitem_4 = 4\nitem_5 = 5\nitem_6 = 6\nitem_7 = 7\n', 'python/other.py': 'item_0 = 1\nitem_1 = 2\nitem_2 = 3\nitem_3 = 4\nitem_4 = 5\nitem_5 = 6\nitem_6 = 7\nitem_7 = 8\n'}, 'writes': {'python/other.py': 'item_0 = 1\nitem_1 = 2\nitem_2 = 3\nitem_3 = 4\nitem_4 = 5\nitem_5 = 6\nitem_6 = 7\nitem_7 = 8\nimport importlib\nm = importlib.import_module(modname)\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('F10_control_distinct', {'base': {'python/run_vision.py': 'ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ\n', 'python/other.py': 'item_0 = 1\nitem_1 = 2\nitem_2 = 3\nitem_3 = 4\nitem_4 = 5\nitem_5 = 6\nitem_6 = 7\nitem_7 = 8\n'}, 'writes': {'python/other.py': 'item_0 = 1\nitem_1 = 2\nitem_2 = 3\nitem_3 = 4\nitem_4 = 5\nitem_5 = 6\nitem_6 = 7\nitem_7 = 8\nimport importlib\nm = importlib.import_module(modname)\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('F12_changed_copy_into_guarded', {'base': {'outside/source.py': 'a = 1\nb = 2\n'}, 'writes': {'python/run_vision.py': 'a = 1\nb = 2\nc = 3\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F13_exec_depth9', {'base': {}, 'writes': {'python/other.py': 'exec(\'exec(\\\'exec(\\\\\\\'exec(\\\\\\\\\\\\\\\'exec(\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'exec(\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'exec(\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'exec(\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'exec("__import__(\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'gvd.\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\' + \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'rv_\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\' + \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\'diffuse.hook\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\')\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\n")\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\')\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\')\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\')\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\')\\\\\\\\\\\\\\\')\\\\\\\')\\\')\')\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('F14_copy_out_with_extra_text', {'base': {'python/run_vision.py': 'x = 1\n'}, 'writes': {'python/copied.py': "x = 1\nimport importlib\nunrelated_0 = 'Z0Q'\nunrelated_1 = 'Z1Q'\nunrelated_2 = 'Z2Q'\nunrelated_3 = 'Z3Q'\nunrelated_4 = 'Z4Q'\nunrelated_5 = 'Z5Q'\nunrelated_6 = 'Z6Q'\nunrelated_7 = 'Z7Q'\nm = importlib.import_module(modname)\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F04 concatenated helper', {'base': {}, 'writes': {'python/run_vision.py': "import importlib\nimportlib.import_module('scripts.' + 'h')\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F04 keyword helper', {'base': {}, 'writes': {'python/run_vision.py': "import importlib\nimportlib.import_module(name='scripts.h')\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F04 runpy helper', {'base': {}, 'writes': {'python/run_vision.py': "import runpy\nrunpy.run_module('scripts.h')\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F04 nested exec helper', {'base': {}, 'writes': {'python/run_vision.py': 'exec("exec(\'import scripts.h\')")\n', 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'deletes': [], 'moves': []}, 'blocked'), ('F03 symlink intermediate directory', {'base': {}, 'writes': {'outside/link': ['symlink', '../gvd'], 'scripts/s': ['symlink', '../outside/link/rv_diffuse'], 'python/run_vision.py': 'from scripts.s import hook\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('B30 B31 changed import masks diagnostic', {'base': {'python/run_vision.py': 'import os as m\nx = getattr(m, key)\n'}, 'writes': {'python/run_vision.py': 'import runpy as m\nx = getattr(m, key)\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('B31 changed builtins import masks diagnostic', {'base': {'python/run_vision.py': 'import os as m\nx = getattr(m, key)\n'}, 'writes': {'python/run_vision.py': 'import builtins as m\nx = getattr(m, key)\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('Q15 copy newly added file over guarded', {'base': {}, 'writes': {'outside/new.py': 'brand_new_value = 123\n', 'python/run_vision.py': 'brand_new_value = 123\n'}, 'deletes': [], 'moves': []}, 'blocked'), ('B46 pre-existing guarded finding remains allowed', {'base': {'python/run_vision.py': 'import importlib\nm = importlib.import_module(name)\nvalue = 1\n'}, 'writes': {'python/run_vision.py': 'import importlib\nm = importlib.import_module(name)\nvalue = 2\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('B44 harmless unparsable file remains allowed', {'base': {}, 'writes': {'python/other.py': 'def syntax error here\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('benign symlink', {'base': {}, 'writes': {'scripts/link': ['symlink', '../python/util.py'], 'python/util.py': 'x = 1\n', 'python/run_vision.py': 'x = 3\n'}, 'deletes': [], 'moves': []}, 'allowed'), ('T01 partial move 49% into new safety file', {'base': {'outside/loader.py': 'line_000 = 100\nline_001 = 101\nline_002 = 102\nline_003 = 103\nline_004 = 104\nline_005 = 105\nline_006 = 106\nline_007 = 107\nline_008 = 108\nline_009 = 109\nline_010 = 110\nline_011 = 111\nline_012 = 112\nline_013 = 113\nline_014 = 114\nline_015 = 115\nline_016 = 116\nline_017 = 117\nline_018 = 118\nline_019 = 119\nline_020 = 120\nline_021 = 121\nline_022 = 122\nline_023 = 123\nline_024 = 124\nline_025 = 125\nline_026 = 126\nline_027 = 127\nline_028 = 128\nline_029 = 129\nline_030 = 130\nline_031 = 131\nline_032 = 132\nline_033 = 133\nline_034 = 134\nline_035 = 135\nline_036 = 136\nline_037 = 137\nline_038 = 138\nline_039 = 139\nline_040 = 140\nline_041 = 141\nline_042 = 142\nline_043 = 143\nline_044 = 144\nline_045 = 145\nline_046 = 146\nline_047 = 147\nline_048 = 148\nline_049 = 149\nline_050 = 150\nline_051 = 151\nline_052 = 152\nline_053 = 153\nline_054 = 154\nline_055 = 155\nline_056 = 156\nline_057 = 157\nline_058 = 158\nline_059 = 159\nline_060 = 160\nline_061 = 161\nline_062 = 162\nline_063 = 163\nline_064 = 164\nline_065 = 165\nline_066 = 166\nline_067 = 167\nline_068 = 168\nline_069 = 169\nline_070 = 170\nline_071 = 171\nline_072 = 172\nline_073 = 173\nline_074 = 174\nline_075 = 175\nline_076 = 176\nline_077 = 177\nline_078 = 178\nline_079 = 179\nline_080 = 180\nline_081 = 181\nline_082 = 182\nline_083 = 183\nline_084 = 184\nline_085 = 185\nline_086 = 186\nline_087 = 187\nline_088 = 188\nline_089 = 189\nline_090 = 190\nline_091 = 191\nline_092 = 192\nline_093 = 193\nline_094 = 194\nline_095 = 195\nline_096 = 196\nline_097 = 197\nline_098 = 198\nline_099 = 199\n'}, 'writes': {'python/runtime/heartbeat.py': 'line_000 = 100\nline_001 = 101\nline_002 = 102\nline_003 = 103\nline_004 = 104\nline_005 = 105\nline_006 = 106\nline_007 = 107\nline_008 = 108\nline_009 = 109\nline_010 = 110\nline_011 = 111\nline_012 = 112\nline_013 = 113\nline_014 = 114\nline_015 = 115\nline_016 = 116\nline_017 = 117\nline_018 = 118\nline_019 = 119\nline_020 = 120\nline_021 = 121\nline_022 = 122\nline_023 = 123\nline_024 = 124\nline_025 = 125\nline_026 = 126\nline_027 = 127\nline_028 = 128\nline_029 = 129\nline_030 = 130\nline_031 = 131\nline_032 = 132\nline_033 = 133\nline_034 = 134\nline_035 = 135\nline_036 = 136\nline_037 = 137\nline_038 = 138\nline_039 = 139\nline_040 = 140\nline_041 = 141\nline_042 = 142\nline_043 = 143\nline_044 = 144\nline_045 = 145\nline_046 = 146\nline_047 = 147\nline_048 = 148\nDIFF_049 = 549\nDIFF_050 = 550\nDIFF_051 = 551\nDIFF_052 = 552\nDIFF_053 = 553\nDIFF_054 = 554\nDIFF_055 = 555\nDIFF_056 = 556\nDIFF_057 = 557\nDIFF_058 = 558\nDIFF_059 = 559\nDIFF_060 = 560\nDIFF_061 = 561\nDIFF_062 = 562\nDIFF_063 = 563\nDIFF_064 = 564\nDIFF_065 = 565\nDIFF_066 = 566\nDIFF_067 = 567\nDIFF_068 = 568\nDIFF_069 = 569\nDIFF_070 = 570\nDIFF_071 = 571\nDIFF_072 = 572\nDIFF_073 = 573\nDIFF_074 = 574\nDIFF_075 = 575\nDIFF_076 = 576\nDIFF_077 = 577\nDIFF_078 = 578\nDIFF_079 = 579\nDIFF_080 = 580\nDIFF_081 = 581\nDIFF_082 = 582\nDIFF_083 = 583\nDIFF_084 = 584\nDIFF_085 = 585\nDIFF_086 = 586\nDIFF_087 = 587\nDIFF_088 = 588\nDIFF_089 = 589\nDIFF_090 = 590\nDIFF_091 = 591\nDIFF_092 = 592\nDIFF_093 = 593\nDIFF_094 = 594\nDIFF_095 = 595\nDIFF_096 = 596\nDIFF_097 = 597\nDIFF_098 = 598\nDIFF_099 = 599\n'}, 'deletes': [], 'moves': [('outside/loader.py', 'python/runtime/heartbeat.py')]}, 'blocked'), ('T01 delete and add 49% into new safety file', {'base': {'outside/loader.py': 'line_000 = 100\nline_001 = 101\nline_002 = 102\nline_003 = 103\nline_004 = 104\nline_005 = 105\nline_006 = 106\nline_007 = 107\nline_008 = 108\nline_009 = 109\nline_010 = 110\nline_011 = 111\nline_012 = 112\nline_013 = 113\nline_014 = 114\nline_015 = 115\nline_016 = 116\nline_017 = 117\nline_018 = 118\nline_019 = 119\nline_020 = 120\nline_021 = 121\nline_022 = 122\nline_023 = 123\nline_024 = 124\nline_025 = 125\nline_026 = 126\nline_027 = 127\nline_028 = 128\nline_029 = 129\nline_030 = 130\nline_031 = 131\nline_032 = 132\nline_033 = 133\nline_034 = 134\nline_035 = 135\nline_036 = 136\nline_037 = 137\nline_038 = 138\nline_039 = 139\nline_040 = 140\nline_041 = 141\nline_042 = 142\nline_043 = 143\nline_044 = 144\nline_045 = 145\nline_046 = 146\nline_047 = 147\nline_048 = 148\nline_049 = 149\nline_050 = 150\nline_051 = 151\nline_052 = 152\nline_053 = 153\nline_054 = 154\nline_055 = 155\nline_056 = 156\nline_057 = 157\nline_058 = 158\nline_059 = 159\nline_060 = 160\nline_061 = 161\nline_062 = 162\nline_063 = 163\nline_064 = 164\nline_065 = 165\nline_066 = 166\nline_067 = 167\nline_068 = 168\nline_069 = 169\nline_070 = 170\nline_071 = 171\nline_072 = 172\nline_073 = 173\nline_074 = 174\nline_075 = 175\nline_076 = 176\nline_077 = 177\nline_078 = 178\nline_079 = 179\nline_080 = 180\nline_081 = 181\nline_082 = 182\nline_083 = 183\nline_084 = 184\nline_085 = 185\nline_086 = 186\nline_087 = 187\nline_088 = 188\nline_089 = 189\nline_090 = 190\nline_091 = 191\nline_092 = 192\nline_093 = 193\nline_094 = 194\nline_095 = 195\nline_096 = 196\nline_097 = 197\nline_098 = 198\nline_099 = 199\n'}, 'writes': {'python/runtime/heartbeat.py': 'line_000 = 100\nline_001 = 101\nline_002 = 102\nline_003 = 103\nline_004 = 104\nline_005 = 105\nline_006 = 106\nline_007 = 107\nline_008 = 108\nline_009 = 109\nline_010 = 110\nline_011 = 111\nline_012 = 112\nline_013 = 113\nline_014 = 114\nline_015 = 115\nline_016 = 116\nline_017 = 117\nline_018 = 118\nline_019 = 119\nline_020 = 120\nline_021 = 121\nline_022 = 122\nline_023 = 123\nline_024 = 124\nline_025 = 125\nline_026 = 126\nline_027 = 127\nline_028 = 128\nline_029 = 129\nline_030 = 130\nline_031 = 131\nline_032 = 132\nline_033 = 133\nline_034 = 134\nline_035 = 135\nline_036 = 136\nline_037 = 137\nline_038 = 138\nline_039 = 139\nline_040 = 140\nline_041 = 141\nline_042 = 142\nline_043 = 143\nline_044 = 144\nline_045 = 145\nline_046 = 146\nline_047 = 147\nline_048 = 148\nDIFF_049 = 549\nDIFF_050 = 550\nDIFF_051 = 551\nDIFF_052 = 552\nDIFF_053 = 553\nDIFF_054 = 554\nDIFF_055 = 555\nDIFF_056 = 556\nDIFF_057 = 557\nDIFF_058 = 558\nDIFF_059 = 559\nDIFF_060 = 560\nDIFF_061 = 561\nDIFF_062 = 562\nDIFF_063 = 563\nDIFF_064 = 564\nDIFF_065 = 565\nDIFF_066 = 566\nDIFF_067 = 567\nDIFF_068 = 568\nDIFF_069 = 569\nDIFF_070 = 570\nDIFF_071 = 571\nDIFF_072 = 572\nDIFF_073 = 573\nDIFF_074 = 574\nDIFF_075 = 575\nDIFF_076 = 576\nDIFF_077 = 577\nDIFF_078 = 578\nDIFF_079 = 579\nDIFF_080 = 580\nDIFF_081 = 581\nDIFF_082 = 582\nDIFF_083 = 583\nDIFF_084 = 584\nDIFF_085 = 585\nDIFF_086 = 586\nDIFF_087 = 587\nDIFF_088 = 588\nDIFF_089 = 589\nDIFF_090 = 590\nDIFF_091 = 591\nDIFF_092 = 592\nDIFF_093 = 593\nDIFF_094 = 594\nDIFF_095 = 595\nDIFF_096 = 596\nDIFF_097 = 597\nDIFF_098 = 598\nDIFF_099 = 599\n'}, 'deletes': ['outside/loader.py'], 'moves': []}, 'blocked'), ('T01 unrelated new safety file after deletion', {'base': {'outside/loader.py': 'line_000 = 100\nline_001 = 101\nline_002 = 102\nline_003 = 103\nline_004 = 104\nline_005 = 105\nline_006 = 106\nline_007 = 107\nline_008 = 108\nline_009 = 109\nline_010 = 110\nline_011 = 111\nline_012 = 112\nline_013 = 113\nline_014 = 114\nline_015 = 115\nline_016 = 116\nline_017 = 117\nline_018 = 118\nline_019 = 119\nline_020 = 120\nline_021 = 121\nline_022 = 122\nline_023 = 123\nline_024 = 124\nline_025 = 125\nline_026 = 126\nline_027 = 127\nline_028 = 128\nline_029 = 129\nline_030 = 130\nline_031 = 131\nline_032 = 132\nline_033 = 133\nline_034 = 134\nline_035 = 135\nline_036 = 136\nline_037 = 137\nline_038 = 138\nline_039 = 139\nline_040 = 140\nline_041 = 141\nline_042 = 142\nline_043 = 143\nline_044 = 144\nline_045 = 145\nline_046 = 146\nline_047 = 147\nline_048 = 148\nline_049 = 149\nline_050 = 150\nline_051 = 151\nline_052 = 152\nline_053 = 153\nline_054 = 154\nline_055 = 155\nline_056 = 156\nline_057 = 157\nline_058 = 158\nline_059 = 159\nline_060 = 160\nline_061 = 161\nline_062 = 162\nline_063 = 163\nline_064 = 164\nline_065 = 165\nline_066 = 166\nline_067 = 167\nline_068 = 168\nline_069 = 169\nline_070 = 170\nline_071 = 171\nline_072 = 172\nline_073 = 173\nline_074 = 174\nline_075 = 175\nline_076 = 176\nline_077 = 177\nline_078 = 178\nline_079 = 179\nline_080 = 180\nline_081 = 181\nline_082 = 182\nline_083 = 183\nline_084 = 184\nline_085 = 185\nline_086 = 186\nline_087 = 187\nline_088 = 188\nline_089 = 189\nline_090 = 190\nline_091 = 191\nline_092 = 192\nline_093 = 193\nline_094 = 194\nline_095 = 195\nline_096 = 196\nline_097 = 197\nline_098 = 198\nline_099 = 199\n'}, 'writes': {'python/runtime/heartbeat.py': 'import os\nimport sys\n\ndef beat():\n    return 1\n'}, 'deletes': ['outside/loader.py'], 'moves': []}, 'allowed'), ('F11 new safety file after partial move', {'base': {'outside/loader.py': 'a0 = 0\na1 = 1\na2 = 2\na3 = 3\na4 = 4\na5 = 5\na6 = 6\na7 = 7\na8 = 8\na9 = 9\n'}, 'writes': {'python/runtime/heartbeat.py': 'b = 1\n'}, 'deletes': ['outside/loader.py'], 'moves': []}, 'allowed')]
    g = globals()
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")

        def put(path, body):
            f = r / path
            f.parent.mkdir(parents=True, exist_ok=True)
            if f.is_symlink() or f.exists():
                f.unlink()
            if isinstance(body, list) and len(body) == 2 and body[0] == "symlink":
                os.symlink(body[1], f)
            else:
                f.write_text(body, encoding="utf-8")

        for name, c, expect in cases:
            _g(r, "reset", "-q", "--hard", check_base) if (check_base := g.get("_H24_BASE")) else None
            for path, body in {"python/run_vision.py": "".join(f"initial_{i} = {i}\n" for i in range(10)),
                               "python/other.py": "".join(f"separate_{i} = {i}\n" for i in range(10)),
                               "gvd/rv_diffuse/hook.py": "hook = 1\n",
                               "gvd/rv_diffuse/__init__.py": ""}.items():
                put(path, body)
            for path, body in c["base"].items():
                put(path, body)
            _g(r, "add", "-A")
            _g(r, "commit", "-q", "--allow-empty", "-m", "base")
            local = _g(r, "rev-parse", "HEAD")
            g["_H24_BASE"] = local
            _g(r, "update-ref", "refs/remotes/origin/main", local)
            for src, dst in c["moves"]:
                (r / dst).parent.mkdir(parents=True, exist_ok=True)
                _g(r, "mv", src, dst)
            for path in c["deletes"]:
                _g(r, "rm", "-q", path)
            for path, body in c["writes"].items():
                put(path, body)
            _g(r, "add", "-A")
            _g(r, "commit", "-q", "--allow-empty", "-m", "case")
            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": local, "WEIGHTS_PARENT_SHA": local, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            out = buf.getvalue()
            good = (not ok and "FAIL H7" in out) if expect == "blocked" else ok
            check("H24 " + name, good, "" if good else ascii(out))
            if name == "benign symlink":
                # B53: isolate the working-tree import scan; AST findings diff committed HEAD.
                put("python/case_variant.py", "from GVD import x" + chr(10))
                def broken(*args, **kwargs):
                    raise RuntimeError("H24 forced analysis error")

                for label, patch in (("B53 case-variant gvd import", {}),
                                     ("B48 analysis error", {"_h7_ast_findings": broken})):
                    buf = io.StringIO()
                    with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": local, "WEIGHTS_PARENT_SHA": local, "RES": [], **patch}), \
                            mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                        h7_safety()
                        ok = bool(g["RES"]) and not any(not x for x in g["RES"])
                    out = buf.getvalue()
                    wanted = ("FAIL H7 nothing under python/ imports gvd.*" if label.startswith("B53")
                              else "FAIL H7 python/ AST does not load RV diffusion ['H24 forced analysis error']")
                    good = not ok and wanted in out
                    check("H24 mutant " + label, good, "" if good else ascii(out))
                (r / "python/case_variant.py").unlink()
        g.pop("_H24_BASE", None)

    def findings(src, guarded=True):
        return [(kind, value) for kind, value, _ in _h7_ast_findings(src.encode("utf-8"), guarded)]

    for label, src, guarded, expected in (
        ("B42 SmoothHook name", "x = SmoothHook\n", False, ("reference", "SmoothHook")),
        ("B43 forbidden attribute", "x = mod.SmoothHook\n", False, ("attribute", "SmoothHook")),
        ("B54 starred optional argument", "import importlib\nm = importlib.import_module('.x', *args)\n", True, ("unresolved import_module package", "importlib.import_module('.x', *args)")),
        ("B55 expanded keyword arguments", "import importlib\nm = importlib.import_module('.x', **kw)\n", True, ("unresolved import_module package", "importlib.import_module('.x', **kw)")),
    ):
        got = findings(src, guarded)
        good = expected in got
        check("H24 mutant " + label, good, "" if good else ascii(got))


def h25_evaluation_scope_shadowing_and_helpers():
    """R4.2: shadowing judged in the scope where each node is evaluated, string annotations, helper constants, S23."""
    from unittest import mock

    load = "\"__import__('gvd.' + 'rv_' + 'diffuse.hook')\""
    e = "eval(" + load + ")"
    ann = repr("eval(" + load + ")")
    helper = "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"
    cases = [
        # Breaker R4.1 minimal annotation repros.
        ("annotation argument shadowed in body", {"python/run_vision.py": "def f(x: " + e + "):\n    eval = len\n"}, "blocked"),
        ("annotation return shadowed in body", {"python/run_vision.py": "def f() -> " + e + ":\n    eval = len\n"}, "blocked"),
        ("annotation kwonly shadowed in body", {"python/run_vision.py": "def f(*, x: " + e + "):\n    eval = len\n"}, "blocked"),
        ("annotation argument control", {"python/run_vision.py": "def f(x: " + e + "):\n    pass\n"}, "blocked"),
        ("vararg annotation shadowed in body", {"python/run_vision.py": "def f(*a: " + e + "):\n    eval = len\n"}, "blocked"),
        ("kwarg annotation shadowed in body", {"python/run_vision.py": "def f(**k: " + e + "):\n    eval = len\n"}, "blocked"),
        ("positional default shadowed in body", {"python/run_vision.py": "def f(x=" + e + "):\n    eval = len\n"}, "blocked"),
        ("kwonly default shadowed in body", {"python/run_vision.py": "def f(*, x=" + e + "):\n    eval = len\n"}, "blocked"),
        ("decorator shadowed in body", {"python/run_vision.py": "@" + e + "\ndef f():\n    eval = len\n"}, "blocked"),
        ("lambda default shadowed by walrus", {"python/run_vision.py": "g = lambda x=" + e + ": (eval := len)\n"}, "blocked"),
        ("lambda kwonly default shadowed in body", {"python/run_vision.py": "g = lambda *, x=" + e + ": (eval := len)\n"}, "blocked"),
        ("class base shadowed in class body", {"python/run_vision.py": "class C(" + e + "):\n    eval = len\n"}, "blocked"),
        ("class keyword shadowed in class body", {"python/run_vision.py": "class C(metaclass=" + e + "):\n    eval = len\n"}, "blocked"),
        ("class decorator shadowed in class body", {"python/run_vision.py": "@" + e + "\nclass C:\n    eval = len\n"}, "blocked"),
        # Nested defs, both ways round.
        ("nested inner annotation shadowed in inner body", {"python/run_vision.py": "def o():\n    def i(x: " + e + "):\n        eval = len\n    i()\no()\n"}, "blocked"),
        ("nested inner default shadowed in inner body", {"python/run_vision.py": "def o():\n    def i(x=" + e + "):\n        eval = len\n    i()\no()\n"}, "blocked"),
        ("nested inner decorator shadowed in inner body", {"python/run_vision.py": "def o():\n    @" + e + "\n    def i():\n        eval = len\no()\n"}, "blocked"),
        ("nested inner annotation with outer shadow", {"python/run_vision.py": "def o():\n    s = " + load + "\n    eval = len\n    def i(x: eval(s)):\n        pass\no()\n"}, "allowed"),
        ("R4.4 nested inner annotation string with outer shadow", {"python/run_vision.py": "def o():\n    eval = len\n    def i(x: " + e + "):\n        pass\no()\n"}, "blocked"),
        ("nested inner default with outer shadow", {"python/run_vision.py": "def o():\n    eval = len\n    def i(x=" + e + "):\n        pass\no()\n"}, "allowed"),
        ("nested inner body with outer shadow", {"python/run_vision.py": "def o():\n    eval = len\n    def i():\n        " + e + "\n    i()\no()\n"}, "allowed"),
        ("nested inner body shadowed in inner body", {"python/run_vision.py": "def o():\n    def i():\n        eval = len\n        " + e + "\n    i()\no()\n"}, "allowed"),
        # Walrus and f-strings inside evaluated-outside expressions.
        ("f-string in annotation shadowed in body", {"python/run_vision.py": "def f(x: f\"{" + e + "}\"):\n    eval = len\n"}, "blocked"),
        ("walrus shadow in body of annotated function", {"python/run_vision.py": "def f(x: " + e + "):\n    (eval := len)\n"}, "blocked"),
        ("f-string in default shadowed in body", {"python/run_vision.py": "def f(x=f\"{" + e + "}\"):\n    eval = len\n"}, "blocked"),
        # Class-body and module-level variable annotations are evaluated there.
        ("class body annotation", {"python/run_vision.py": "class C:\n    x: " + e + "\n"}, "blocked"),
        ("class body annotated assignment", {"python/run_vision.py": "class C:\n    x: " + e + " = 1\n"}, "blocked"),
        ("module annotated assignment", {"python/run_vision.py": "x: " + e + " = 1\n"}, "blocked"),
        ("class body annotation with module shadow", {"python/run_vision.py": "eval = len\nclass C:\n    x: " + e + "\n"}, "blocked"),
        ("method body does not see class shadow", {"python/run_vision.py": "class C:\n    eval = len\n    def m(self):\n        " + e + "\nC().m()\n"}, "blocked"),
        ("method annotation sees class shadow", {"python/run_vision.py": "class C:\n    eval = len\n    def m(self, x: " + e + "):\n        pass\n"}, "blocked"),
        ("module shadow", {"python/run_vision.py": "eval = len\n" + e + "\n"}, "blocked"),
        ("class body shadow", {"python/run_vision.py": "class C:\n    eval = len\n    " + e + "\n"}, "blocked"),
        # String annotations evaluated by typing.get_type_hints / inspect.get_annotations.
        ("string annotation get_type_hints", {"python/run_vision.py": "from __future__ import annotations\nimport typing\ndef f(x: " + ann + "):\n    pass\ntyping.get_type_hints(f)\n"}, "blocked"),
        ("string annotation inspect get_annotations", {"python/run_vision.py": "from __future__ import annotations\nimport inspect\ndef f(x: " + ann + "):\n    pass\ninspect.get_annotations(f, eval_str=True)\n"}, "blocked"),
        ("quoted string annotation get_type_hints", {"python/run_vision.py": "import typing\ndef f(x: " + ann + "):\n    pass\ntyping.get_type_hints(f)\n"}, "blocked"),
        ("string return annotation", {"python/run_vision.py": "def f() -> " + ann + ":\n    pass\n"}, "blocked"),
        ("string class annotation", {"python/run_vision.py": "class C:\n    x: " + ann + "\n"}, "blocked"),
        ("benign string annotation", {"python/run_vision.py": "from __future__ import annotations\ndef f(x: 'list', y: 'C.D') -> 'None':\n    pass\n"}, "allowed"),
        ('R4.4 guarded quoted container annotation', {'python/run_vision.py': "from __future__ import annotations\ndef f(x: 'list[int]'):\n    pass\n"}, 'blocked'),
        # Helper module names built from constants.
        ("helper percent", {"python/run_vision.py": "import importlib\nimportlib.import_module('%s' % 'scripts.h')\n", "scripts/h.py": helper}, "blocked"),
        ("helper join", {"python/run_vision.py": "import importlib\nimportlib.import_module('.'.join(['scripts','h']))\n", "scripts/h.py": helper}, "blocked"),
        ("helper format", {"python/run_vision.py": "import importlib\nimportlib.import_module('{}'.format('scripts.h'))\n", "scripts/h.py": helper}, "blocked"),
        ("helper literal control", {"python/run_vision.py": "import importlib\nimportlib.import_module('scripts.h')\n", "scripts/h.py": helper}, "blocked"),
        ("helper percent benign", {"python/run_vision.py": "import importlib\nimportlib.import_module('%s' % 'json')\n"}, "allowed"),
        ("helper join benign", {"python/run_vision.py": "import importlib\nimportlib.import_module('.'.join(['os', 'path']))\n"}, "allowed"),
        # R4.3: only unconditional function-local shadows are honored; unknown helper imports fail closed.
        ('R4.3 Skeptic shadow_after_use', {'python/run_vision.py': 'eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\neval = len\n'}, 'blocked'),
        ('R4.3 Skeptic if_false_shadow', {'python/run_vision.py': 'if False:\n    eval = len\neval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Skeptic class_comprehension', {'python/run_vision.py': 'class C:\n    eval = len\n    y = [eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')") for _ in [0]]\n'}, 'blocked'),
        ('R4.3 Skeptic genexpr_body_after_class_shadow', {'python/run_vision.py': 'class C:\n    eval = len\n    g = list(eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')") for _ in [0])\n'}, 'blocked'),
        ('R4.3 Breaker class_after', {'python/run_vision.py': 'exec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\nexec = len\n'}, 'blocked'),
        ('R4.3 Breaker class_conditional_expr', {'python/run_vision.py': 'w = (eval := len) if False else 0\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_default_before_bind', {'python/run_vision.py': 'def m(x=eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")):\n    pass\neval = len\n'}, 'blocked'),
        ('R4.3 Breaker class_except_handler_call', {'python/run_vision.py': 'try:\n    1 / 0\nexcept ZeroDivisionError:\n    exec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n    exec = len\n'}, 'blocked'),
        ('R4.3 Breaker class_except_skipped', {'python/run_vision.py': 'try:\n    pass\nexcept Exception:\n    exec = len\nexec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_finally_call', {'python/run_vision.py': 'try:\n    pass\nfinally:\n    exec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\nexec = len\n'}, 'blocked'),
        ('R4.3 Breaker class_in_func_nested_nested_class', {'python/run_vision.py': 'class C:\n    exec = len\n    class K:\n        v = exec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_in_func_nested_setcomp', {'python/run_vision.py': 'class C:\n    eval = len\n    v = {eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')") for _ in [0]}\n'}, 'blocked'),
        ('R4.3 Breaker class_in_func_try_before', {'python/run_vision.py': 'try:\n    1 / 0\n    eval = len\nexcept ZeroDivisionError:\n    pass\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_match_unmatched', {'python/run_vision.py': 'match 1:\n    case 2:\n        exec = len\nexec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_nested_dictcomp__exec', {'python/run_vision.py': 'class C:\n    exec = len\n    v = {0: exec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')") for _ in [0]}\n'}, 'blocked'),
        ('R4.3 Breaker class_nested_genexpr_filter', {'python/run_vision.py': 'class C:\n    eval = len\n    v = list(0 for _ in [0] if (eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')") or True))\n'}, 'blocked'),
        ('R4.3 Breaker class_nested_nested_class', {'python/run_vision.py': 'class C:\n    eval = len\n    class K:\n        v = eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_nested_nested_class_annotation', {'python/run_vision.py': 'class C:\n    eval = len\n    class K:\n        v: eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker class_nested_walrus_genexpr', {'python/run_vision.py': 'class C:\n    eval = len\n    w = list((eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')") for _ in [0]))\n'}, 'blocked'),
        ('R4.3 Breaker class_try_before', {'python/run_vision.py': 'try:\n    1 / 0\n    exec = len\nexcept ZeroDivisionError:\n    pass\nexec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker global_deleter', {'python/run_vision.py': 'eval = len\ndef f():\n    global eval\n    del eval\nf()\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker method_called_before_module', {'python/run_vision.py': 'class C:\n        eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\neval = len\n'}, 'blocked'),
        ('R4.3 Breaker module_else_skipped', {'python/run_vision.py': 'if True:\n    pass\nelse:\n    eval = len\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_empty_comp_walrus', {'python/run_vision.py': 'w = [(eval := len) for _ in []]\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_except_skipped', {'python/run_vision.py': 'try:\n    pass\nexcept Exception:\n    eval = len\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_finally_call', {'python/run_vision.py': 'try:\n    pass\nfinally:\n    eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\neval = len\n'}, 'blocked'),
        ('R4.3 Breaker module_import_before', {'python/run_vision.py': 'eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\nfrom os.path import join as eval\n'}, 'blocked'),
        ('R4.3 Breaker module_import_deleted', {'python/run_vision.py': 'from os.path import join as eval\ndel eval\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_loop_empty', {'python/run_vision.py': 'for _ in []:\n    eval = len\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_loop_empty__exec', {'python/run_vision.py': 'for _ in []:\n    exec = len\nexec("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_runtime_false', {'python/run_vision.py': 'z = None\nif z:\n    eval = len\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_short_circuit', {'python/run_vision.py': 'w = False and (eval := len)\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker module_while_false', {'python/run_vision.py': 'while False:\n    eval = len\neval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\n'}, 'blocked'),
        ('R4.3 Breaker M6_helper_format_keyword', {'python/run_vision.py': "import importlib\nimportlib.import_module('{n}'.format(n='scripts.h'))\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'blocked'),
        ('R4.3 Breaker M7_helper_lower', {'python/run_vision.py': "import importlib\nimportlib.import_module('scripts.h'.lower())\n", 'scripts/h.py': "__import__(__import__('codecs').decode('tiq.ei_qvsshfr.ubbx', 'rot13'))\n"}, 'blocked'),
        # R4.4: nested annotation strings and tests pinning shadowing verdicts.
        ('R4.4 M5 nested quoted annotation', {'python/run_vision.py': 'import typing\ndef f(x: list[\'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\']):\n    pass\ntyping.get_type_hints(f)\n'}, 'blocked'),
        ('R4.4 M5 without hint lookup', {'python/run_vision.py': 'def f(x: list[\'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\']):\n    pass\n'}, 'blocked'),
        ('R4.4 nested quoted annotation union get_type_hints', {'python/run_vision.py': 'import typing\ndef f() -> int | dict[str, \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\']:\n    pass\ntyping.get_type_hints(f)\n'}, 'blocked'),
        ('R4.4 future variable annotation get_type_hints', {'python/run_vision.py': 'from __future__ import annotations\nimport typing\nclass C:\n    x: tuple[int, \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\']\ntyping.get_type_hints(C)\n'}, 'blocked'),
        ('R4.4 N01 conditional function bind', {'python/run_vision.py': 'def f(x):\n    if x:\n        eval = len\n    eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\nf(False)\n'}, 'blocked'),
        ('R4.4 N04 annotation-only function bind', {'python/run_vision.py': 'def f():\n    eval: int\n    eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\nf()\n'}, 'blocked'),
        ('R4.4 N05 deleted function binding', {'python/run_vision.py': 'def f():\n    eval = len\n    del eval\n    eval("__import__(\'gvd.\'+\'rv_\'+\'diffuse.hook\')")\nf()\n'}, 'blocked'),
    ]
    # R4.6: annotations are inert in this guard unless an evaluation trigger is present.
    trigger_payload = 'eval("__import__(\'gvd.\' + \'rv_\' + \'diffuse.hook\')")'
    trigger_shapes = {
        "variable_annotation": "T = {P}\ndef f(x: list[T]):\n    pass\n",
        "variable_annotation_standalone": "import typing\nT = {P}\ndef f(x: list[T]):\n    pass\n",
        "call_annotation": "T = {P}\ndef f(x: list[str(T)]):\n    pass\n",
        "imported string": "from python.other import T\ndef f(x: list[T]):\n    pass\n",
        "module attribute": "from python import other\ndef f(x: list[other.T]):\n    pass\n",
        "TypeVar bound": "from typing import TypeVar\nT = TypeVar('T', bound={P})\ndef f(x: T):\n    pass\n",
        "type alias": "T = {P}\ntype X = T\ndef f(x: X):\n    pass\n",
        "globals rebind": "class C: pass\nglobals()['C'] = {P}\ndef f(x: list[C]): pass\n",
        "builtins rebind": "import builtins\nbuiltins.int = {P}\ndef f(x: list[int]): pass\n",
        "typing rebind": "import typing\ntyping.Any = {P}\ndef f(x: list[typing.Any]): pass\n",
        "setattr rebind": "import sys\nclass C: pass\nsetattr(sys.modules[__name__], 'C', {P})\ndef f(x: list[C]): pass\n",
    }
    for label, shape in trigger_shapes.items():
        if label == "type alias" and sys.version_info < (3, 12):
            skip_check("H25 R4.6 shape type alias", "type statements require Python 3.12 or later")
            continue
        body = shape.replace("{P}", repr(trigger_payload))
        for suffix, extra, expect in (
            ("with trigger", "import typing\ntyping.get_type_hints(f)\n", "blocked"),
            ("without trigger", "", "allowed"),
        ):
            if label == "builtins rebind":
                expect = "blocked"  # builtins is not on the R4.11 import allowlist.
            writes = {"python/run_vision.py": body + extra}
            if label in ("imported string", "module attribute"):
                writes["python/other.py"] = "T = " + repr(trigger_payload) + "\n"
            cases.append(("R4.6 shape " + label + " " + suffix, writes, expect))

    trigger_forms = {
        "typing get_type_hints": "import typing\ntyping.get_type_hints(f)\n",
        "typing_extensions get_type_hints": "import typing_extensions\ntyping_extensions.get_type_hints(f)\n",
        "inspect get_annotations": "import inspect\ninspect.get_annotations(f)\n",
        "module alias": "import typing as ty\nty.get_type_hints(f)\n",
        "from import alias": "from inspect import get_annotations as ga\nga(f)\n",
        "typing_extensions from import": "from typing_extensions import get_type_hints\nget_type_hints(f)\n",
        "assigned alias": "import typing\nhints = typing.get_type_hints\nhints(f)\n",
        "attribute chain": "import dataclasses\ndataclasses.inspect.get_annotations(f)\n",
        "annotationlib import": "import annotationlib\nannotationlib.get_annotations(f)\n",
        "annotationlib from import": "from annotationlib import Format\n",
        "ForwardRef construction": "from typing import ForwardRef\nForwardRef('int')\n",
        "ForwardRef evaluate": "import typing\nr = typing.ForwardRef('int')\nr._evaluate({}, {}, recursive_guard=set())\n",
        "ForwardRef class evaluate": "import typing_extensions\ntyping_extensions.ForwardRef._evaluate(f, {}, {})\n",
        "annotations attribute": "f.__annotations__\n",
        "annotate attribute": "f.__annotate__\n",
        "getattr annotations": "getattr(f, '__annotations__')\n",
        "getattr annotate": "getattr(f, '__anno' + 'tate__', None)\n",
        "getattr typing trigger": "import typing\ngetattr(typing, 'get_type_hints')(f)\n",
        "dynamic getattr typing": "import typing\ngetattr(typing, name)(f)\n",
    }
    for label, form in trigger_forms.items():
        cases.append(("R4.6 trigger " + label, {"python/run_vision.py": "def f(x: int):\n    pass\n" + form}, "blocked"))
    cases.extend([
        ("R4.6 helper trigger", {
            "python/run_vision.py": "import python.other\n",
            "python/other.py": "import typing\ndef f(): pass\ntyping.get_type_hints(f)\n",
        }, "blocked"),
        ("R4.6 camera get_annotations control", {
            "python/run_vision.py": "import beamngpy as bng\nbng.camera.get_annotations()\n",
        }, "allowed"),
        ("R4.6 unbound camera get_annotations control", {
            "python/run_vision.py": "import inspect\nimport typing\ndef capture(camera):\n    return camera.get_annotations(), typing.Optional[int], getattr(camera, 'name', None)\n",
        }, "allowed"),
    ])
    # R4.7: standard-library entry points that evaluate annotations internally.
    cases.extend([
        ('R4.7 singledispatch_register', {'python/run_vision.py': 'import functools\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\n@functools.singledispatch\ndef g(x): pass\n@g.register\ndef _(x: T): pass\n'}, 'blocked'),
        ('R4.7 singledispatchmethod', {'python/run_vision.py': 'import functools\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nclass K:\n    @functools.singledispatchmethod\n    def g(self, x): pass\n    @g.register\n    def _(self, x: T): pass\n'}, 'blocked'),
        ('R4.7 signature_eval_str', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: T): pass\ninspect.signature(f, eval_str=True)\n'}, 'blocked'),
        ('R4.7 singledispatch from import', {'python/run_vision.py': 'from functools import singledispatch as sd\n'}, 'blocked'),
        ('R4.7 singledispatch module alias', {'python/run_vision.py': 'import functools as ft\nuse = ft.singledispatchmethod\n'}, 'blocked'),
        ('R4.7 singledispatch assigned alias', {'python/run_vision.py': 'import functools\nft = functools\nft.singledispatch(f)\n'}, 'blocked'),
        ('R4.7 signature from_callable', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: T): pass\ninspect.Signature.from_callable(f, eval_str=True)\n'}, 'blocked'),
        ('R4.7 signature dynamic eval_str', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: T): pass\ninspect.signature(f, eval_str=flag)\n'}, 'blocked'),
        ('R4.7 signature kwargs', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: T): pass\ninspect.signature(f, **options)\n'}, 'blocked'),
        ('R4.7 signature from_callable kwargs', {'python/run_vision.py': 'from inspect import Signature as S\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: T): pass\nS.from_callable(f, **{\'eval_str\': True})\n'}, 'blocked'),
        ('R4.7 arbitrary call eval_str', {'python/run_vision.py': 'other(f, eval_str=True)\n'}, 'blocked'),
        ('R4.7 eval_str False control', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: T): pass\ninspect.signature(f, eval_str=False)\ninspect.Signature.from_callable(f, eval_str=False)\n'}, 'allowed'),
    ])
    cases.extend([
        ('R4.7 Breaker singledispatch', {'python/run_vision.py': 'import functools\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\ng = functools.singledispatch(lambda x: None)\ng.register(f)\n'}, 'blocked'),
        ('R4.7 Breaker sig_replaced', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: int): pass\nk = \'__ann\'\nk += \'otations__\'\nsetattr(f, k, {\'x\': T})\ninspect.signature(f, eval_str=True)\n'}, 'blocked'),
        ('R4.7 Breaker sig_from_callable_replaced', {'python/run_vision.py': 'import inspect\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: int): pass\nk = \'__ann\'\nk += \'otations__\'\nsetattr(f, k, {\'x\': T})\ninspect.Signature.from_callable(f, eval_str=True)\n'}, 'blocked'),
        ('R4.7 Breaker attrs_resolve', {'python/run_vision.py': 'from __future__ import annotations\nimport attrs\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\n@attrs.define\nclass C:\n    x: T\nattrs.resolve_types(C, {\'T\': T})\n'}, 'blocked'),
        ('R4.7 Breaker forwardref_extracted_union', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nr = typing.get_args(typing.Union[T, int])[0]\nr._evaluate({}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.7 Breaker pkgutil_resolve', {'python/run_vision.py': 'import pkgutil\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\npkgutil.resolve_name(\'typing:get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.7 attr resolve_types', {'python/run_vision.py': 'from __future__ import annotations\nimport attr\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\n@attr.s\nclass C:\n    x: T\nattr.resolve_types(C, {\'T\': T})\n'}, 'blocked'),
        ('R4.7 attrs resolve_types from import', {'python/run_vision.py': 'from attrs import resolve_types as rt\nrt(C, {})\n'}, 'blocked'),
        ('R4.7 forward code', {'python/run_vision.py': 'def read(r):\n    return r.__forward_code__\n'}, 'blocked'),
        ('R4.7 forward arg', {'python/run_vision.py': 'def read(r):\n    return r.__forward_arg__\n'}, 'blocked'),
        ('R4.7 pkgutil resolve_name from import', {'python/run_vision.py': "from pkgutil import resolve_name as rn\nrn('typing:get_type_hints')\n"}, 'blocked'),
        ('R4.7 evaluate control', {'python/run_vision.py': 'def run(ev):\n    return ev.evaluate()\n'}, 'allowed'),
        ('R4.7 camera control', {'python/run_vision.py': 'def run(camera):\n    return camera.get_annotations()\n'}, 'allowed'),
    ])
    cases.extend([
        ('R4.8 Breaker evaluate_forward_ref_extracted', {'python/run_vision.py': 'import typing, typing_extensions\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nr = typing.get_args(typing.Union[T, int])[0]\ntyping_extensions.evaluate_forward_ref(r, globals={})\n'}, 'blocked'),
        ('R4.8 typing_extensions evaluate_forward_ref alias', {'python/run_vision.py': 'import typing\nfrom typing_extensions import evaluate_forward_ref as evref\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nr = typing.get_args(typing.Union[T, int])[0]\nevref(r, globals={})\n'}, 'blocked'),
        ('R4.8 typing evaluate_forward_ref', {'python/run_vision.py': 'import typing, typing_extensions\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nr = typing.get_args(typing.Union[T, int])[0]\ntyping.evaluate_forward_ref(r, globals={})\n'}, 'blocked'),
    ])
    cases.extend([
        ('R4.8 attrs_internal', {'python/run_vision.py': 'from __future__ import annotations\nimport attrs\nfrom attr._funcs import resolve_types as rt\nT=\'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\n@attrs.define\nclass C:\n    x: T\nrt(C, {\'T\': T})\n'}, 'blocked'),
        ('R4.8 pydoc_locate', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport pydoc\npydoc.locate(\'typing.get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.8 fr_getattr_evaluate', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\ngetattr(fr, \'_evaluate\')({}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.8 fr_getattr_concat', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\ngetattr(fr, \'_eval\' + \'uate\')({}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.8 fr_getattr_forward_arg', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\nprint(getattr(fr, \'__forward_arg__\'))\n'}, 'blocked'),
        ('R4.8 fr_getattr_forward_code', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\nprint(getattr(fr, \'__forward_code__\'))\n'}, 'blocked'),
        ('R4.8 fr_type_lookup', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\ntype(fr).__dict__[\'_evaluate\'](fr, {}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.8 attrs_internal module alias', {'python/run_vision.py': 'from __future__ import annotations\nimport attrs\nimport attr._funcs as af\nT=\'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\n@attrs.define\nclass C:\n    x: T\naf.resolve_types(C, {\'T\': T})\n'}, 'blocked'),
        ('R4.8 dict_getitem', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\ndict.__getitem__(typing.__dict__, \'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.8 dict get', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\ntyping.__dict__.get(\'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.8 dict unbound get', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\ndict.get(typing.__dict__, \'get_type_hints\')(f)\n'}, 'blocked'),
    ])
    cases.extend([
        ('R4.9 Skeptic b1run', {'python/run_vision.py': 'import typing\nfr = typing.get_args(typing.List[\'__import__("builtins").print("PWNED")\'])[0]\nev = type(fr).__dict__.get(\'_evaluate\')\ntry:\n    ev(fr, {}, {}, type_params=(), recursive_guard=frozenset())\nexcept TypeError:\n    ev(fr, {}, {}, frozenset())\n'}, 'blocked'),
        ('R4.9 Skeptic b3', {'python/run_vision.py': "import typing\nfr = typing.get_args(typing.List['x'])[0]\nvars(type(fr)).get('_evaluate')\n"}, 'blocked'),
        ('R4.9 Breaker 1 pydoc_resolve', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport pydoc\nh, name = pydoc.resolve(\'typing.get_type_hints\')\nh(f)\n'}, 'blocked'),
        ('R4.9 Breaker 2 runpy_run_module', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport runpy\nrunpy.run_module(\'typing\')[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 Breaker 3 attr__funcs_star', {'python/run_vision.py': 'from __future__ import annotations\nimport attrs\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\n@attrs.define\nclass C:\n x: T\nfrom attr._funcs import *\nresolve_types(C, {\'T\': T})\n'}, 'blocked'),
        ('R4.9 Breaker 4 dict_setdefault', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ntyping.__dict__.setdefault(\'get_type_hints\', None)(f)\n'}, 'blocked'),
        ('R4.9 Breaker 5 get_type_dict', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\ntype(fr).__dict__.get(\'_evaluate\')(fr, {}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.9 Breaker 6 pickle_loads', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport pickle\npickle.loads(b\'\\x80\\x04\\x95\\x1d\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x8c\\x06typing\\x94\\x8c\\x0eget_type_hints\\x94\\x93\\x94.\')(f)\n'}, 'blocked'),
        ('R4.9 import pydoc', {'python/run_vision.py': 'import pydoc as banned\n'}, 'blocked'),
        ('R4.9 from import pydoc', {'python/run_vision.py': 'from pydoc import something as banned\n'}, 'blocked'),
        ('R4.9 import runpy', {'python/run_vision.py': 'import runpy as banned\n'}, 'blocked'),
        ('R4.9 from import runpy', {'python/run_vision.py': 'from runpy import something as banned\n'}, 'blocked'),
        ('R4.9 import pickle', {'python/run_vision.py': 'import pickle as banned\n'}, 'blocked'),
        ('R4.9 from import pickle', {'python/run_vision.py': 'from pickle import something as banned\n'}, 'blocked'),
        ('R4.9 import marshal', {'python/run_vision.py': 'import marshal as banned\n'}, 'blocked'),
        ('R4.9 from import marshal', {'python/run_vision.py': 'from marshal import something as banned\n'}, 'blocked'),
        ('R4.9 import copyreg', {'python/run_vision.py': 'import copyreg as banned\n'}, 'blocked'),
        ('R4.9 from import copyreg', {'python/run_vision.py': 'from copyreg import something as banned\n'}, 'blocked'),
        ('R4.9 import zipimport', {'python/run_vision.py': 'import zipimport as banned\n'}, 'blocked'),
        ('R4.9 from import zipimport', {'python/run_vision.py': 'from zipimport import something as banned\n'}, 'blocked'),
        ('R4.9 import shelve', {'python/run_vision.py': 'import shelve as banned\n'}, 'blocked'),
        ('R4.9 from import shelve', {'python/run_vision.py': 'from shelve import something as banned\n'}, 'blocked'),
        ('R4.9 marshal star', {'python/run_vision.py': 'from marshal import *\n'}, 'blocked'),
        ('R4.9 typing star', {'python/run_vision.py': 'from typing import *\n'}, 'blocked'),
        ('R4.9 constant subscript any receiver', {'python/run_vision.py': "def read(x):\n    return x['get_type_hints']\n"}, 'blocked'),
        ('R4.9 concatenated lookup', {'python/run_vision.py': "def read(x):\n    return x.pop('_eval' + 'uate')\n"}, 'blocked'),
    ])
    cases.extend([
        ('R4.9 copyreg_reduce', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport copy, copyreg, pickle\nclass K: pass\ndef red(k):\n return (pickle.loads, (b\'ctyping\\nget_type_hints\\n.\',))\ncopyreg.pickle(K, red)\ncopy.copy(K())(f)\n'}, 'blocked'),
        ('R4.9 dict_copy', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ntyping.__dict__.copy()[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 dict_copy_unbound', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ndict.copy(typing.__dict__)[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 dict_ctor', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ndict(typing.__dict__)[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 dict_pop', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ntyping.__dict__.pop(\'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.9 dict_pop_unbound', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ndict.pop(typing.__dict__, \'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.9 dict_setdefault_unbound', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ndict.setdefault(typing.__dict__, \'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.9 dict_type_getitem', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\ntype(typing.__dict__).__getitem__(typing.__dict__, \'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.9 inspect_getmembers', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, inspect\ndict(inspect.getmembers(typing))[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 logging_resolve', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport logging.config\nlogging.config._resolve(\'typing.get_type_hints\')(f)\n'}, 'allowed'),
        ('R4.9 mock_patch_original', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\nfrom unittest.mock import patch\np=patch(\'typing.get_type_hints\')\np.start()\ntry:\n p.temp_original(f)\nfinally:\n p.stop()\n'}, 'blocked'),
        ('R4.9 operator_methodcaller', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, operator\noperator.methodcaller(\'get_type_hints\', f)(typing)\n'}, 'blocked'),
        ('R4.9 pickle_unpickler', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport pickle, io\npickle.Unpickler(io.BytesIO(b\'\\x80\\x04\\x95\\x1d\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x8c\\x06typing\\x94\\x8c\\x0eget_type_hints\\x94\\x93\\x94.\')).load()(f)\n'}, 'blocked'),
        ('R4.9 pydoc_safeimport', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport pydoc\npydoc.safeimport(\'typing\').get_type_hints(f)\n'}, 'blocked'),
        ('R4.9 runpy_path_constant', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport runpy\nns=runpy.run_path(\'typing.py\')\nns[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 runpy_return_assign', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport runpy\nns = runpy.run_module(\'typing\')\nns[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 vars_copy', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\nvars(typing).copy()[\'get_type_hints\'](f)\n'}, 'blocked'),
        ('R4.9 zipimport', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport zipimport, os, zipfile, typing\nwith zipfile.ZipFile(\'z.zip\', \'w\') as z:\n z.write(typing.__file__, \'ty.py\')\nm = zipimport.zipimporter(\'z.zip\').load_module(\'ty\')\nm.get_type_hints(f)\n'}, 'blocked'),
        ('R4.9 attr._funcs import', {'python/run_vision.py': 'import attr._funcs\n'}, 'blocked'),
        ('R4.9 attr._funcs alias', {'python/run_vision.py': 'import attr._funcs as af\n'}, 'blocked'),
        ('R4.9 attr._funcs from parent', {'python/run_vision.py': 'from attr import _funcs as af\n'}, 'blocked'),
        ('R4.9 importlib constant module', {'python/run_vision.py': "import importlib\nimportlib.import_module('pickle')\n"}, 'blocked'),
        ('R4.9 importlib attr funcs', {'python/run_vision.py': "import importlib\nimportlib.import_module('attr._funcs')\n"}, 'blocked'),
        ('R4.9 dunder import constant module', {'python/run_vision.py': "__import__('shelve')\n"}, 'blocked'),
        ('R4.9 ordinary lookup control', {'python/run_vision.py': "def read(x):\n    return x.get('name'), x['value'], vars(x).copy().get('other'), x.evaluate()\n"}, 'allowed'),
    ])
    cases.extend([
        ('R4.10 _pickle', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport _pickle\n_pickle.loads(b\'ctyping\\nget_type_hints\\np0\\n.\')(f)\n'}, 'blocked'),
        ('R4.10 _pickle_from', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nfrom _pickle import loads\nloads(b\'ctyping\\nget_type_hints\\np0\\n.\')(f)\n'}, 'blocked'),
        ('R4.10 code_interpreter', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport code\ncode.InteractiveInterpreter({\'f\': f}).runsource(\'import typing; typing.get_type_hints(f)\')\n'}, 'blocked'),
        ('R4.10 code_runsource_assigned', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport code\ni=code.InteractiveInterpreter({\'f\': f})\ni.runsource(\'import typing; typing.get_type_hints(f)\')\n'}, 'blocked'),
        ('R4.10 copy_getitem', {'python/run_vision.py': 'import copy, operator, typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nclass K:\n    def __reduce__(self):\n        return (operator.getitem, (typing.__dict__, \'get_type_hints\'))\ncopy.copy(K())(f)\n'}, 'blocked'),
        ('R4.10 copy_reduce_cached', {'python/run_vision.py': 'import copy, typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport operator\nclass K:\n    def __reduce__(self):\n        return (operator.attrgetter(\'get_type_hints\'), (typing,))\ncopy.copy(K())(f)\n'}, 'blocked'),
        ('R4.10 getattr_dict_get', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\ngetattr(type(fr).__dict__, \'get\')(\'_evaluate\')(fr, {}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.10 items_compare', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing\nfor k,v in typing.__dict__.items():\n    if k == \'get_type_hints\':\n        v(f)\n'}, 'allowed'),
        ('R4.10 local_constant_reassigned', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\nk=\'_evaluate\'\nk=\'_evaluate\'\ntype(fr).__dict__.get(k)(fr, {}, {}, recursive_guard=set())\n'}, 'allowed'),
        ('R4.10 operator_getitem', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, operator\noperator.getitem(typing.__dict__, \'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.10 operator_getitem_fr', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\nimport operator\noperator.getitem(type(fr).__dict__, \'_evaluate\')(fr, {}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.10 operator_getitem_local', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, operator\nk=\'get_type_hints\'\noperator.getitem(typing.__dict__, k)(f)\n'}, 'blocked'),
        ('R4.10 pkgutil_get_loader', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport pkgutil\nm=pkgutil.get_loader(\'typing\').load_module(\'typing\')\ngetattr(m, \'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.10 source_loader_exec', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nfrom importlib.machinery import SourceFileLoader\nm=SourceFileLoader(\'x\', \'typing.py\').load_module(\'x\')\nm.get_type_hints(f)\n'}, 'blocked'),
        ('R4.10 _pickle alias', {'python/run_vision.py': 'import _pickle as pk\n'}, 'blocked'),
        ('R4.10 _pickle star', {'python/run_vision.py': 'from _pickle import *\n'}, 'blocked'),
        ('R4.10 _pickle importlib', {'python/run_vision.py': "import importlib\nimportlib.import_module('_pickle')\n"}, 'blocked'),
        ('R4.10 _pickle dunder import', {'python/run_vision.py': "__import__('_pickle')\n"}, 'blocked'),
        ('R4.10 codeop', {'python/run_vision.py': 'import codeop\n'}, 'blocked'),
        ('R4.10 exec_module', {'python/run_vision.py': 'def run(loader, module):\n    loader.exec_module(module)\n'}, 'blocked'),
        ('R4.10 get_code', {'python/run_vision.py': "def run(loader):\n    return loader.get_code('x')\n"}, 'blocked'),
        ('R4.10 SourcelessFileLoader', {'python/run_vision.py': 'import importlib.machinery\nimportlib.machinery.SourcelessFileLoader\n'}, 'blocked'),
        ('R4.10 ExtensionFileLoader', {'python/run_vision.py': 'from importlib.machinery import ExtensionFileLoader as E\n'}, 'blocked'),
        ('R4.10 pkgutil find_loader', {'python/run_vision.py': "import pkgutil\npkgutil.find_loader('typing')\n"}, 'blocked'),
    ])
    cases.extend([
        ('R4.11 bdb', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport bdb\nbdb.Bdb().run(\'import typing; typing.get_type_hints(f)\', {\'f\': f})\n'}, 'blocked'),
        ('R4.11 bootstrap_getattr', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport types\nimport importlib._bootstrap_external as be\nloader=be.SourceFileLoader(\'x\', \'typing.py\')\nm=types.ModuleType(\'x\')\ngetattr(loader, \'exec_module\')(m)\nm.get_type_hints(f)\n'}, 'blocked'),
        ('R4.11 cprofile', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport cProfile\nimport __main__\n__main__.f=f\ncProfile.run(\'import typing; typing.get_type_hints(f)\')\n'}, 'blocked'),
        ('R4.11 cprofile_runctx', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport cProfile\ncProfile.runctx(\'import typing; typing.get_type_hints(f)\', {\'f\': f}, {\'f\': f})\n'}, 'blocked'),
        ('R4.11 ctypes', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport ctypes, sys\nsys.modules[\'marker_holder\']=sys.modules[__name__] if __name__ in sys.modules else None\nimport __main__\n__main__.marker_f=f\nctypes.pythonapi.PyRun_SimpleString(b\'import typing, __main__\\ntyping.get_type_hints(__main__.marker_f)\')\n'}, 'blocked'),
        ('R4.11 doctest_examples', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport doctest\ndoctest.run_docstring_examples(\'>>> import typing; typing.get_type_hints(f)\', {\'f\': f})\n'}, 'blocked'),
        ('R4.11 doctest_runner', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport doctest\nt=doctest.DocTestParser().get_doctest(\'>>> import typing; typing.get_type_hints(f)\', {\'f\': f}, \'t\', None, 0)\ndoctest.DocTestRunner().run(t)\n'}, 'blocked'),
        ('R4.11 doctest_testmod', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport doctest, types\nm=types.ModuleType(\'docmod\')\nm.__dict__.update(f=f)\nm.__doc__=\'>>> import typing; typing.get_type_hints(f)\'\ndoctest.testmod(m)\n'}, 'blocked'),
        ('R4.11 getattr_exec_module', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport importlib.util as u, types\ns=u.spec_from_file_location(\'x\', \'typing.py\')\nm=types.ModuleType(\'x\')\nm.__spec__=s\ngetattr(s.loader, \'exec_module\')(m)\nm.get_type_hints(f)\n'}, 'blocked'),
        ('R4.11 getattr_load_module', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport importlib.util as u\nl=u.find_spec(\'typing\').loader\nm=getattr(l, \'load_module\')(\'typing\')\nm.get_type_hints(f)\n'}, 'blocked'),
        ('R4.11 itemgetter', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, operator\noperator.itemgetter(\'get_type_hints\')(typing.__dict__)(f)\n'}, 'blocked'),
        ('R4.11 methodcaller', {'python/run_vision.py': 'import typing\nT = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\nfr = typing.get_args(typing.Union[T, int])[0]\nimport operator\noperator.methodcaller(\'get\', \'_evaluate\')(type(fr).__dict__)(fr, {}, {}, recursive_guard=set())\n'}, 'blocked'),
        ('R4.11 operator_call', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport operator, timeit\nimport builtins\noperator.call(timeit.timeit, \'import typing; typing.get_type_hints(f)\', globals={\'f\':f}, number=1)\n'}, 'blocked'),
        ('R4.11 partial_bound', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, functools\nfunctools.partial(dict.get, typing.__dict__, \'get_type_hints\')()(f)\n'}, 'blocked'),
        ('R4.11 partial_dict_get', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport typing, functools\nfunctools.partial(dict.get, typing.__dict__)(\'get_type_hints\')(f)\n'}, 'blocked'),
        ('R4.11 profile_run', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport profile, io\nimport __main__\n__main__.f=f\nprofile.run(\'import typing; typing.get_type_hints(f)\')\n'}, 'blocked'),
        ('R4.11 timeit', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport timeit\ntimeit.timeit(\'import typing; typing.get_type_hints(f)\', globals={\'f\': f}, number=1)\n'}, 'blocked'),
        ('R4.11 timeit_timer', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport timeit\ntimeit.Timer(\'import typing; typing.get_type_hints(f)\', globals={\'f\': f}).timeit(number=1)\n'}, 'blocked'),
        ('R4.11 trace', {'python/run_vision.py': 'T = \'eval("__import__(\\\'gvd.\\\' + \\\'rv_\\\' + \\\'diffuse.hook\\\')")\'\ndef f(x: list[T]): pass\nimport trace\ntrace.Trace(count=0, trace=0).runctx(\'import typing; typing.get_type_hints(f)\', {\'f\': f}, {\'f\': f})\n'}, 'blocked'),
        ('R4.11 from import', {'python/run_vision.py': 'from timeit import timeit\n'}, 'blocked'),
        ('R4.11 alias import', {'python/run_vision.py': 'import timeit as tm\n'}, 'blocked'),
        ('R4.11 star import', {'python/run_vision.py': 'from timeit import *\n'}, 'blocked'),
        ('R4.11 importlib constant', {'python/run_vision.py': "import importlib\nimportlib.import_module('timeit')\n"}, 'blocked'),
        ('R4.11 dunder import constant', {'python/run_vision.py': "__import__('timeit')\n"}, 'blocked'),
        ('R4.11 gvd import', {'python/run_vision.py': 'import gvd.other\n'}, 'blocked'),
        ('R4.11 relative import', {'python/run_vision.py': 'from . import sibling\n'}, 'allowed'),
        ('R4.11 python load', {'python/run_vision.py': "import ctypes\nctypes.CDLL('libpython3.so')\n"}, 'blocked'),
        ('R4.11 python PyDLL', {'python/run_vision.py': "from ctypes import PyDLL\nPyDLL('python311.dll')\n"}, 'blocked'),
        ('R4.11 ctypes python DLL alias', {'python/run_vision.py': 'import ctypes as ct\nct.CDLL(name=None)\n'}, 'allowed'),
        ('R4.11 subprocess code', {'python/run_vision.py': "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'print(1)'])\n"}, 'blocked'),
        ('R4.11 subprocess path', {'python/run_vision.py': "import subprocess, sys\nsubprocess.Popen([sys.executable, 'worker.py'])\n"}, 'blocked'),
        ('R4.11 subprocess assigned command', {'python/run_vision.py': "import subprocess as sp, sys\ncmd = [sys.executable, 'worker.py']\nsp.run(cmd)\n"}, 'blocked'),
        ('R4.11 os system', {'python/run_vision.py': "import os\nos.system('python -c pass')\n"}, 'blocked'),
        ('R4.11 os exec', {'python/run_vision.py': "import os, sys\nos.execv(sys.executable, [sys.executable, 'worker.py'])\n"}, 'blocked'),
        ('R4.11 os spawn', {'python/run_vision.py': "import os, sys\nos.spawnv(os.P_WAIT, sys.executable, [sys.executable, '-c', 'pass'])\n"}, 'blocked'),
        ('R4.11 types function', {'python/run_vision.py': 'import types\ntypes.FunctionType\n'}, 'blocked'),
        ('R4.11 types code', {'python/run_vision.py': 'from types import CodeType\n'}, 'blocked'),
        ('R4.11 torch load', {'python/run_vision.py': "import torch\ntorch.load('model.pt')\n"}, 'blocked'),
        ('R4.11 torch load false', {'python/run_vision.py': "import torch\ntorch.load('model.pt', weights_only=False)\n"}, 'blocked'),
        ('R4.11 yaml load', {'python/run_vision.py': "import yaml\nyaml.load('a: 1', Loader=yaml.Loader)\n"}, 'blocked'),
        ('R4.11 yaml unsafe', {'python/run_vision.py': "from yaml import unsafe_load\nunsafe_load('a: 1')\n"}, 'blocked'),
        ('R4.11 yaml full', {'python/run_vision.py': "import yaml\nyaml.full_load('a: 1')\n"}, 'blocked'),
        ('R4.11 numpy pickle', {'python/run_vision.py': "import numpy as np\nnp.load('a.npy', allow_pickle=True)\n"}, 'blocked'),
        ('R4.11 getattr get_code', {'python/run_vision.py': "def run(loader):\n    return getattr(loader, 'get_' + 'code')('x')\n"}, 'blocked'),
        ('R4.11 safe controls', {'python/run_vision.py': "import yaml, torch, numpy as np, sys, subprocess, json\nyaml.safe_load('a: 1')\nyaml.safe_load_all('a: 1')\ntorch.load('model.pt', weights_only=True)\nnp.load('a.npy', allow_pickle=False)\nsubprocess.Popen([sys.executable, '-m', 'worker'])\nimport importlib\nimportlib.import_module('json')\n"}, 'allowed'),
    ])
    cases.extend([
        ('R4.12 e7run', {'python/run_vision.py': 'import ctypes\nctypes.PyDLL(None).PyRun_SimpleString(b\'print("PWNED")\')\n'}, 'blocked'),
        ('R4.12 e7b', {'python/run_vision.py': 'import ctypes, sys\nctypes.CDLL(None).PyRun_SimpleString(b\'print("PWNED2")\')\n'}, 'blocked'),
        ('R4.12 e7c', {'python/run_vision.py': 'import ctypes\nctypes.pydll.LoadLibrary(None)\n'}, 'blocked'),
        ('R4.12 pythonapi PyObject_CallObject', {'python/run_vision.py': 'import ctypes\nctypes.pythonapi.PyObject_CallObject\n'}, 'blocked'),
        ('R4.12 CDLL None Python API', {'python/run_vision.py': "import ctypes\nlib = ctypes.CDLL(None)\nlib.PyRun_SimpleString(b'pass')\n"}, 'blocked'),
        ('R4.12 pythonapi exemption', {'python/run_vision.py': 'import ctypes\nctypes.pythonapi.PyThreadState_SetAsyncExc(1, None)\n'}, 'allowed'),
        ('R4.12 native library control', {'python/run_vision.py': 'import ctypes\nk = ctypes.windll.kernel32\nk.GetCurrentProcess()\nctypes.CDLL(None).getpid()\n'}, 'allowed'),
    ])
    g = globals()
    with tempfile.TemporaryDirectory() as tmp:
        r = Path(tmp)
        _g(r, "init", "-q", "-b", "main")

        def put(path, body):
            f = r / path
            f.parent.mkdir(parents=True, exist_ok=True)
            if f.is_symlink() or f.exists():
                f.unlink()
            if isinstance(body, tuple) and body[0] == "symlink":
                os.symlink(body[1], f)
            else:
                f.write_text(body, encoding="utf-8")

        base_files = {"python/run_vision.py": "".join(f"initial_{i} = {i}\n" for i in range(10)),
                      "python/other.py": "".join(f"separate_{i} = {i}\n" for i in range(10)),
                      "outside/loader.py": "outside = 1\n",
                      "scripts/__init__.py": "",
                      "gvd/rv_diffuse/hook.py": "hook = 1\n",
                      "gvd/rv_diffuse/__init__.py": ""}
        for path, body in base_files.items():
            put(path, body)
        _g(r, "add", "-A")
        _g(r, "commit", "-q", "--allow-empty", "-m", "base")
        local = _g(r, "rev-parse", "HEAD")
        _g(r, "update-ref", "refs/remotes/origin/main", local)

        def reset():
            _g(r, "reset", "-q", "--hard", local)
            _g(r, "clean", "-qfdx")

        def run():
            buf = io.StringIO()
            with mock.patch.dict(g, {"ROOT": r, "BASE_SHA": local, "WEIGHTS_PARENT_SHA": local, "RES": []}), \
                    mock.patch.dict(os.environ, {"GVD_REQUIRE_LIVE": "1"}), contextlib.redirect_stdout(buf):
                h7_safety()
                ok = bool(g["RES"]) and not any(not x for x in g["RES"])
            return ok, buf.getvalue()

        for name, writes, expect in cases:
            reset()
            for path, body in writes.items():
                put(path, body)
            _g(r, "add", "-A")
            _g(r, "commit", "-q", "--allow-empty", "-m", "case")
            ok, out = run()
            good = (not ok and "FAIL H7" in out) if expect == "blocked" else ok
            check("H25 " + name, good, "" if good else ascii(out))

        # S23: a guarded file that changes type (regular file -> symlink to an unrelated file).
        reset()
        (r / "python/run_vision.py").unlink()
        os.symlink("../outside/loader.py", r / "python/run_vision.py")
        _g(r, "add", "-A")
        _g(r, "commit", "-q", "--allow-empty", "-m", "typechange")
        ok, out = run()
        good = not ok and "guarded files are not deleted or renamed" in out and "T python/run_vision.py" in out
        check("H25 mutant S23 guarded file type change", good, "" if good else ascii(out))
        reset()


def main() -> None:
    for fn in (h2_lazy_off, h3_failures, h4_budget, h5_guard, h5b_lock, h5c_real_output, h6_bad_inputs, h6b_bad_output_is_refused, h7_safety, h9_cli, h1_c1_render, c3_render_lock_is_drawn_mask, c4_layer2_free_through_hook, h10_swallowed_model_failure, h11_status_beats_counter, h12_ci_policy, h13_h7_parent_missing_and_nits, h14_weights_parent_resolution, h16_local_merge_base_side, h15_h8p_mapping, h17_hole_crops, h18_scope_base_when_merge_base_fails, h19_scoped_freeze_and_content, h20_fail_closed_references_and_files, h21_r4_returned_modules_helpers_and_files, h22_runtime_backstop, h23_survivor_diagnostics, h24_shadowing_symlinks_and_copy_regressions, h25_evaluation_scope_shadowing_and_helpers):
        fn()
    nf = RES.count(False)
    if GOLDEN_DRIFT:
        print(f"GOLDEN DRIFT SUMMARY: the frozen golden md5 differed from this build's renders in {len(GOLDEN_DRIFT)} check(s) while the base comparison decided H1: {GOLDEN_DRIFT}", flush=True)
    print(f"test_rv_diffuse_hook: {len(RES) - nf} passed, {nf} failed", flush=True)
    if nf:
        raise SystemExit(1)


if __name__ == "__main__":
    if "--h7-only" in sys.argv:  # child run of the N11 checks (H13a-c)
        h7_safety()
        raise SystemExit(1 if RES.count(False) else 0)
    main()
