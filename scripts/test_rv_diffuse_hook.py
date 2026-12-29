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
import hashlib
import contextlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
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
            return set(aliases.get(n.id, {n.id}))
        if isinstance(n, ast.Attribute):
            return {s + "." + n.attr for s in symbols(n.value)}
        if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Attribute):
            if "sys.modules" in symbols(n.value):
                v = fold(n.slice)
                if isinstance(v, str):
                    return {v}
        if isinstance(n, ast.Call):
            fs = symbols_no_nested(n.func)
            if fs & {"getattr", "builtins.getattr"}:
                obj = n.args[0] if n.args else None
                attr = fold(arg(n, 1, "name"))
                if obj is not None and isinstance(attr, str):
                    return {s + "." + attr for s in symbols(obj)}
        return set()

    def symbols_no_nested(n):
        if isinstance(n, ast.Call):
            return set()
        return symbols(n)

    for _ in range(len(assignments) + 1):
        changed = False
        for name, value in assignments:
            if isinstance(value, (ast.Name, ast.Attribute, ast.Subscript)) or (
                isinstance(value, ast.Call) and symbols_no_nested(value.func) & {"getattr", "builtins.getattr"}
            ):
                new = set(aliases.get(name, set())) | symbols(value)
                if new != aliases.get(name, set()):
                    aliases[name] = new
                    changed = True
        if not changed:
            break

    findings: list[tuple[str, str, int]] = []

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
    }

    def loader(n):
        for s in sorted(canonical(n)):
            last = s.rsplit(".", 1)[-1]
            if last in ("import_module", "__import__", "spec_from_file_location", "run_module", "run_path"):
                return last
            if s in ("exec", "eval", "compile"):
                return s
        return None

    def loader_module(n):
        return any(s == "importlib" or s.startswith("importlib.") or s in ("runpy", "builtins")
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
            if _h7_forbidden(n.attr):
                add("attribute", n, n.attr)

        if isinstance(n, (ast.Constant, ast.BinOp, ast.JoinedStr, ast.Call, ast.Subscript)):
            v = fold(n)
            if _h7_forbidden(v):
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
                        if kind in ("exec", "eval", "compile") and depth < 3:
                            try:
                                inner = _h7_ast_findings(text.encode("utf-8"), guarded, depth + 1)
                            except (UnicodeError, RecursionError):
                                inner = [("unreadable embedded code", "", 0)] if guarded else []
                            for ik, iv, _ in inner:
                                add("embedded " + ik, n, iv)
                extra = None
                if kind == "import_module":
                    extra = arg(n, 1, "package", optional=True)
                elif kind == "__import__":
                    extra = arg(n, 3, "fromlist", optional=True)
                if extra is not None:
                    ev = fold(extra)
                    base = values[0] if values else U
                    if isinstance(base, bytes):
                        base = base.decode("utf-8", "replace")
                    if kind == "import_module" and isinstance(base, str) and base.startswith("."):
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
    return findings


def h7_safety():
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
    cp = subprocess.run(["git", "diff", "--name-status", "-z", "--find-renames", "--find-copies", "--no-ext-diff", ref, "HEAD"],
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
    diffusion_branch = not main_base or any(
        n.startswith("gvd/rv_diffuse/") or n == "scripts/rv_far_preview.py"
        for n in names
    )
    if diffusion_branch:
        check("H7 branch leaves rv_far_view.py / checkpoints.json / run_vision.py alone", not (modified & forbidden), str(sorted(modified & forbidden)))
        check("H7 no python/ file changed", not [n for n in modified if n.startswith("python/")],
              "modified: " + str([n for n in modified if n.startswith("python/")]) + " (added, opt-in modules allowed: "
              + str(sorted(n for n in names - modified if n.startswith("python/"))) + ")")
    else:
        check("H7 branch leaves rv_far_view.py / checkpoints.json / run_vision.py alone", True,
              "not a diffusion change; import and content isolation still enforced")
        check("H7 no python/ file changed", True, "unrelated python/ changes allowed; import and content isolation still enforced")

    pydiff = subprocess.run(["git", "diff", "--no-ext-diff", "--no-textconv", "--no-color", "--text", "--find-renames", "--unified=0", ref, "HEAD", "--", "python/"],
                            cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if pydiff.returncode != 0:
        check("H7 python/ content diff", False, f"git diff for {ref} could not be read")
        return
    leaked = []
    current_file = ""
    in_hunk = False
    for line in pydiff.stdout.split("\n"):
        if line.startswith("diff --git "):
            in_hunk = False
        elif not in_hunk and line.startswith("+++ "):
            current_file = line[4:]
        elif line.startswith("@@ "):
            in_hunk = True
        elif in_hunk and line.startswith("+") and (any(token in line for token in ("rv_diffuse", "SmoothHook", "gvd.rv_")) or _h7_forbidden(line[1:])):
            leaked.append(f"{current_file}: {line[1:].strip()}")
    check("H7 python/ changes do not reference RV diffusion", not leaked, str(leaked[:3]))

    from collections import Counter

    ast_leaks = []

    def read_blob(commit, path):
        cp = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
        if cp.returncode != 0:
            # A gitlink records another repository's commit, not a local blob.
            entry = subprocess.run(["git", "ls-tree", commit, "--", path], cwd=ROOT, capture_output=True)
            if entry.returncode == 0 and entry.stdout.startswith(b"160000 "):
                return b""
            raise RuntimeError(f"cannot read {commit}:{path}")
        return cp.stdout

    try:
        for row in rows:
            status, dst = row[0], row[-1]
            if status.startswith("D") or not dst.startswith("python/"):
                continue
            src = row[1]
            guarded = _h7_guarded(dst) or (status.startswith("R") and _h7_guarded(src))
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
    except (RuntimeError, RecursionError) as exc:
        ast_leaks.append(str(exc) or type(exc).__name__)
    check("H7 python/ AST does not load RV diffusion", not ast_leaks, str(ast_leaks[:3]))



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


def main() -> None:
    for fn in (h2_lazy_off, h3_failures, h4_budget, h5_guard, h5b_lock, h5c_real_output, h6_bad_inputs, h6b_bad_output_is_refused, h7_safety, h9_cli, h1_c1_render, c3_render_lock_is_drawn_mask, c4_layer2_free_through_hook, h10_swallowed_model_failure, h11_status_beats_counter, h12_ci_policy, h13_h7_parent_missing_and_nits, h14_weights_parent_resolution, h16_local_merge_base_side, h15_h8p_mapping, h17_hole_crops, h18_scope_base_when_merge_base_fails, h19_scoped_freeze_and_content):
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
