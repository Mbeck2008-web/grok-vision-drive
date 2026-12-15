#!/usr/bin/env python3
"""c017 W1 warp checker: NOT JUDGED (exit 3) until every gate holds; PASS/FAIL only on a real summary. Offline: synthetic clip dirs."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scripts.c017_warp_check as W  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "clip015_rows40.jsonl"


def _head() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _stamped_rows(n: int = 10, how: str = "read") -> list[dict]:
    rows = []
    for i in range(n):
        cams = {"main": {"file": "m%d" % i}}
        for c in ("pillarL", "pillarR"):
            cams[c] = {"file": "%s%d" % (c, i), "sim_clock": "sim_state", "sim_est": 10.0 + 0.1 * i, "sim_how": how, "sim_unc_s": 0.01}
        rows.append({"t": 1.0 + i, "segment": 0, "ego": {"sim_t": 10.0 + 0.1 * i, "pos": [0, i, 0], "dir": [0, 1, 0]}, "cams": cams})
    return rows


def _clip(root: Path, rows, pin=True, sha=None, dirty=False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if pin:
        (root / "collect.json").write_text(json.dumps({"code_sha": sha or _head(), "code_dirty": dirty}), encoding="utf-8")
    return root


def _module_sha(sha: str) -> str:
    return hashlib.sha256(subprocess.run(["git", "-C", str(ROOT), "show", f"{sha}:python/data/sim_stamp.py"], capture_output=True, check=True).stdout).hexdigest()


def _bound(clip: Path, ratio, n=40, **over) -> dict:
    """A summary bound to this clip (Amendment 4 B2): clip sha256, pose source, module sha at the clip's code pin, usable share, per-pair ratios."""
    rows = [json.loads(x) for x in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    side = [(k, c) for k, r in enumerate(rows) for c in (r.get("cams") or {}) if c in W.SIDE_CAMS]
    usable = sum(W.sim_stamp.cam_sim_t(rows[k], c) is not None for k, c in side)
    pin = json.loads((clip / "collect.json").read_text(encoding="utf-8")) if (clip / "collect.json").is_file() else {}
    d = {"clip_state_sha256": hashlib.sha256((clip / "state.jsonl").read_bytes()).hexdigest(), "pose_source": "sim_stamp",
         "sim_stamp_module_sha256": _module_sha(pin.get("code_sha") or _head()), "usable_share": usable / len(side) if side else 0.0,
         "warp_validation": {"median_ratio_warped_over_unwarped": ratio, "n_pairs_ratio": n, "pair_ratios": [ratio] * n}}
    for k, v in over.items():
        if k.startswith("wv_"):
            d["warp_validation"][k[3:]] = v
        else:
            d[k] = v
    return d


def _summary(path: Path, ratio, n=40, clip: Path | None = None, **over) -> Path:
    """Without a clip: the OLD unbound shape (a hand-written file). With a clip: a bound summary."""
    if clip is None:
        path.write_text(json.dumps({"warp_validation": {"median_ratio_warped_over_unwarped": ratio, "n_pairs_ratio": n}}), encoding="utf-8")
    else:
        path.write_text(json.dumps(_bound(clip, ratio, n, **over)), encoding="utf-8")
    return path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="c017warp-") as td:
        td = Path(td)
        good = _clip(td / "good", _stamped_rows())
        n_ = [0]

        def s(r, n=40, clip=None, **over):
            n_[0] += 1
            return _summary(td / f"s{n_[0]}.json", r, n, clip if clip is not None else good, **over)

        def u(r, n=40):  # unbound / hand-written
            n_[0] += 1
            return _summary(td / f"u{n_[0]}.json", r, n, None)

        def judged(clip, summ, word):
            code, why, info = W.judge(clip, summ)
            assert code == 3 and any(word in x for x in why), (code, why, word)

        # gates: each alone gives NOT JUDGED (exit 3)
        code, why, _ = W.judge(td / "missing", u(0.3)); assert code == 3 and any("no recording" in x for x in why), why
        code, why, _ = W.judge(good, None); assert code == 3 and any("no temporal warp summary" in x for x in why), why
        code, why, _ = W.judge(good, td / "nope.json"); assert code == 3, why
        judged(good, s(None), "numeric")
        judged(good, s(0.3, n=5), "pairs")
        judged(_clip(td / "nopin", _stamped_rows(), pin=False), s(0.3, clip=td / "nopin"), "collect.json missing")
        judged(_clip(td / "dirty", _stamped_rows(), dirty=True), s(0.3, clip=td / "dirty"), "dirty")
        judged(_clip(td / "oldsha", _stamped_rows(), sha="0" * 40), u(0.3), "sim_stamp.py")
        judged(_clip(td / "wide", _stamped_rows(how="wide")), s(0.3, clip=td / "wide"), "usable sim stamps")
        judged(_clip(td / "nostamp", _stamped_rows(how=None)), s(0.3, clip=td / "nostamp"), "usable sim stamps")
        # clip015-format rows: never a pass
        old = [json.loads(x) for x in FIXTURE.read_text(encoding="utf-8").splitlines() if x.strip()]
        code, why, info = W.judge(_clip(td / "old", old, pin=False), u(0.1))
        assert code == 3 and info["usable"] == 0 and info["side_frames"] > 0, (code, why, info)
        # Major 2: a hand-written (unbound) summary is NOT judged, even with a perfect clip and a passing ratio
        judged(good, u(0.2), "not bound")
        # Major 2: each binding is checked
        judged(good, s(0.2, clip_state_sha256="0" * 64), "state.jsonl")
        judged(good, s(0.2, pose_source="row"), "pose_source")
        judged(good, s(0.2, sim_stamp_module_sha256="0" * 64), "module")
        judged(good, s(0.2, usable_share=0.2), "usable_share")
        judged(good, s(0.2, wv_n_pairs_ratio=41), "pair_ratios")
        judged(good, s(0.2, wv_median_ratio_warped_over_unwarped=0.3), "median")
        for bad, word in ((-1.0, "not > 0"), (0.0, "not > 0"), (float("nan"), "not finite"), (float("inf"), "not finite")):
            judged(good, s(bad), word)
        judged(good, s(0.2, wv_pair_ratios=[0.2] * 39 + [-0.1], wv_median_ratio_warped_over_unwarped=0.2), "ratio")
        # a clip edited after the summary was made no longer matches it
        edited = _clip(td / "edited", _stamped_rows())
        sm = s(0.2, clip=edited)
        (edited / "state.jsonl").write_text((edited / "state.jsonl").read_text(encoding="utf-8") + json.dumps(_stamped_rows(1)[0]) + "\n", encoding="utf-8")
        judged(edited, sm, "state.jsonl")
        # Minor: unreadable files are NOT JUDGED (exit 3), never an uncaught exception (exit 1 = FAIL)
        corrupt = _clip(td / "corrupt", _stamped_rows()); (corrupt / "state.jsonl").write_text("{not json\n", encoding="utf-8")
        judged(corrupt, u(0.2), "unreadable")
        nondict = _clip(td / "nondict", _stamped_rows()); (nondict / "state.jsonl").write_text("[1, 2]\n", encoding="utf-8")
        judged(nondict, u(0.2), "unreadable")
        bs = td / "badsummary.json"; bs.write_text("{oops", encoding="utf-8")
        judged(good, bs, "summary")
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(corrupt), "--summary", str(bs)], capture_output=True, text=True)
        assert r.returncode == 3 and "Traceback" not in r.stderr and "NOT JUDGED" in r.stdout, (r.returncode, r.stdout, r.stderr[-300:])
        # an internal error is NOT JUDGED (3), never FAIL (1)
        orig = W.judge
        W.judge = lambda *a_, **k_: 1 // 0  # type: ignore[assignment]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                assert W.main([str(good)]) == 3
        finally:
            W.judge = orig
        # only a fully gated clip with a bound summary is judged: <= 0.50 passes, above fails (boundary exact)
        for ratio, want in ((0.4999, 0), (0.50, 0), (0.5001, 1), (0.6629, 1)):
            code, why, _ = W.judge(good, s(ratio)); assert code == want, (ratio, code, want, why)
        # CLI exit codes
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(td / "missing")], capture_output=True, text=True)
        assert r.returncode == 3 and "NOT JUDGED" in r.stdout, (r.returncode, r.stdout)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(good), "--summary", str(s(0.2))], capture_output=True, text=True)
        assert r.returncode == 0 and "PASS" in r.stdout, (r.returncode, r.stdout)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(good), "--summary", str(u(0.2))], capture_output=True, text=True)
        assert r.returncode == 3 and "PASS" not in r.stdout.replace("NOT JUDGED", ""), (r.returncode, r.stdout)
        # the old-clip checker: missing, empty, unreadable -> 3; real old rows -> PASS; a stamped row -> FAIL
        def clip15(d):
            return subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_clip015_check.py"), str(d)], capture_output=True, text=True)
        assert clip15(td / "none").returncode == 3
        empty = td / "empty"; empty.mkdir(); (empty / "state.jsonl").write_text("", encoding="utf-8")
        r = clip15(empty); assert r.returncode == 3 and "PASS" not in r.stdout.replace("NOT JUDGED", ""), (r.returncode, r.stdout)
        blank = td / "blank"; blank.mkdir(); (blank / "state.jsonl").write_text("\n\n", encoding="utf-8")
        assert clip15(blank).returncode == 3
        norows = td / "norows"; norows.mkdir(); (norows / "state.jsonl").write_text(json.dumps({"t": 1, "ego": {}, "cams": {}}) + "\n", encoding="utf-8")
        assert clip15(norows).returncode == 3  # rows but zero frames: nothing was judged
        assert clip15(corrupt).returncode == 3
        assert clip15(nondict).returncode == 3
        oldc = td / "oldc"; oldc.mkdir(); (oldc / "state.jsonl").write_text("\n".join(json.dumps(x) for x in old) + "\n", encoding="utf-8")
        r = clip15(oldc); assert r.returncode == 0 and "PASS" in r.stdout, (r.returncode, r.stdout)
        r = clip15(good); assert r.returncode == 1, (r.returncode, r.stdout)
        # the live stamped-share row (GVD ruling 10:22 AM CT): >= 0.90 on a fresh stamped recording, otherwise NOT JUDGED (3) / FAIL (1)
        import scripts.c017_stamp_share_check as S

        def share_rows(n_usable, n=100):
            rows = []
            for i in range(n + 1):
                cams = {"main": {"file": "m%d" % i, "sim_clock": "sim_state", "sim_est": 10.0 + 0.1 * i, "sim_unc_s": 0.01,
                                 "sim_state_age_s": 0.0, "sim_render_age_s": 0.0, "sim_how": "read" if i - 1 < n_usable else "wide"}}
                rows.append({"t": 1.0 + i, "segment": 0, "ego": {"sim_t": 10.0 + 0.1 * i, "pos": [0, i, 0], "dir": [0, 1, 0]}, "cams": cams})
            rows[0]["cams"]["main"].update(sim_how="none", sim_est=None, sim_clock=None)  # the first tick never has a stamp: it is not counted
            return rows

        for usable, want in ((100, 0), (90, 0), (89, 1), (0, 1)):
            clip = _clip(td / f"share{usable}", share_rows(usable))
            code, why, info = S.judge(clip)
            assert code == want, (usable, code, why, info)
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_stamp_share_check.py"), str(clip)], capture_output=True, text=True)
            assert r.returncode == want and ("PASS" in r.stdout) == (want == 0), (usable, r.returncode, r.stdout)
        assert S.judge(td / "missing_share")[0] == 3
        assert S.judge(_clip(td / "share_nopin", share_rows(100), pin=False))[0] == 3
        assert S.judge(_clip(td / "share_dirty", share_rows(100), dirty=True))[0] == 3
        assert S.judge(_clip(td / "share_oldsha", share_rows(100), sha="0" * 40))[0] == 3
        assert S.judge(_clip(td / "share_old015", old, pin=True))[0] == 3  # clip015 format: no stamps at all
        assert S.judge(corrupt)[0] == 3 and S.judge(empty)[0] == 3
        code, why, info = S.judge(_clip(td / "share_def", [dict(r_, cams={c: dict(m, sim_state_age_s=0.1, sim_render_age_s=0.1, sim_how="wide") for c, m in r_["cams"].items()}) for r_ in share_rows(0)]))
        assert code == 1 and [0.1, 0.1] in info["declared_ages_state_render"], (code, info)  # defaults: a measured FAIL that names the declared ages
        orig_j = S.judge
        S.judge = lambda *a_, **k_: 1 // 0  # type: ignore[assignment]
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                assert S.main([str(good)]) == 3
        finally:
            S.judge = orig_j
    print("OK test_c017_warp_check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
