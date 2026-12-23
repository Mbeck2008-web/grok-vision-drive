#!/usr/bin/env python3
"""c017 live checkers (W1 warp, stamped share, old-clip): NOT JUDGED (exit 3) until every gate holds. W1 never exits 0/1 from a supplied ratio
(Amendment 5 F4); both live rows need a verified probe reference for the declared ages (F1). Offline: synthetic clip dirs."""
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


PROBE: dict = {}  # path/sha of the probe-results file the verified clips reference (set in main)
PROBE_OK = {"schema": "c017_probe_v1", "source": "IQU45", "probes": {"P-A": {"state_age_max_s": 0.015, "n": 100}, "P-B": {"render_age_max_s": 0.015, "n": 100},
                                                                                                "P-R": {"sim_rate_max": 1.0, "n": 100}}}


def _write_probe(path: Path, doc=None) -> dict:
    path.write_text(json.dumps(PROBE_OK if doc is None else doc), encoding="utf-8")
    return {"sim_probe_ref": str(path), "sim_probe_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _age_fields(state=0.02, render=0.02, probe=True, rate=1.1) -> dict:
    """The declared ages (and the probe reference) every stamp of a recording carries."""
    d = {"sim_state_age_s": state, "sim_render_age_s": render, "sim_rate_max_s": rate, "sim_probe_ref": None, "sim_probe_sha256": None}
    if probe:
        d.update(PROBE)
    return d


def _stamped_rows(n: int = 10, how: str = "read", **ages) -> list[dict]:
    rows = []
    for i in range(n):
        cams = {"main": {"file": "m%d" % i}}
        for c in ("pillarL", "pillarR"):
            cams[c] = {"file": "%s%d" % (c, i), "sim_clock": "sim_state", "sim_est": 10.0 + 0.1 * i, "sim_how": how, "sim_unc_s": 0.01, **_age_fields(**ages)}
        rows.append({"t": 1.0 + i, "segment": 0, "ego": {"sim_t": 10.0 + 0.1 * i, "sim_pc": 100.0 + 0.2 * i, "pos": [0, i, 0], "dir": [0, 1, 0]}, "cams": cams})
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


def check_age_gate(td: Path, share_rows, S) -> None:
    """F1: declared ages need a verified probe reference, for BOTH live checkers; below-floor or probe-less -> 3 (never 0/1)."""
    def with_ages(rows, **kw):
        return [dict(r_, cams={c: dict(m, **_age_fields(**kw)) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in rows]

    def both(name, rows, want_word, share_want=3):
        clip = _clip(td / name, rows)
        # the summary is NOT named name.json: probe_<tag>.json is a probe file (this overwrote it once and made the probe cases pass for the wrong reason)
        why = W.judge(clip, _summary(td / (name + ".summary.json"), 0.3, 40, clip))[1]
        assert any(want_word in x for x in why), (name, want_word, why)
        c2, w2, i2 = S.judge(clip)
        assert c2 == share_want and (share_want != 3 or any(want_word in x for x in w2)), (name, c2, w2, i2)
        return why, w2

    stamped = share_rows(100)
    both("ages0", with_ages(stamped, state=0.0, render=0.0, probe=False), "refused")          # below the 0.1 s floor, no probe results
    both("ages_floor", with_ages(stamped, state=0.1, render=0.1, rate=3.0, probe=False), "unproven")    # the defaults: unproven
    both("ages_above_floor", with_ages(stamped, state=0.3, render=0.3, rate=5.0, probe=False), "unproven")
    both("ages_state_low", with_ages(stamped, state=0.0, render=0.2, rate=3.0, probe=False), "refused")
    both("rate_low_no_probe", with_ages(stamped, state=0.1, render=0.1, rate=1.1, probe=False), "refused")  # a ceiling below the 3.0 default needs results too
    # no ages at all on a stamped frame (an older recording): unknown -> 3
    noage = [dict(r_, cams={c: {k: v for k, v in m.items() if k not in ("sim_state_age_s", "sim_render_age_s")} for c, m in r_["cams"].items()}) for r_ in stamped]
    both("ages_missing", noage, "valid declared ages")
    norate = [dict(r_, cams={c: {k: v for k, v in m.items() if k != "sim_rate_max_s"} for c, m in r_["cams"].items()}) for r_ in stamped]
    both("rate_missing", norate, "valid declared sim_rate_max_s")
    # a reference that verifies: judged on its merits (share row PASS; W1 only the re-measure reason)
    ok = _clip(td / "age_ok", with_ages(stamped, state=0.02, render=0.02))
    code, why, _ = S.judge(ok); assert code == 3 and len(why) == 1 and "critic" in why[0], (code, why)  # N4: share row never exits 0/1
    code, why, _ = W.judge(ok, _summary(td / "age_ok.json", 0.3, 40, ok)); assert code == 3 and len(why) == 1 and "re-measure" in why[0], why
    # declared below what the probe measured -> 3
    both("age_below_probe", with_ages(stamped, state=0.01, render=0.02), "measured")
    both("age_below_probe_r", with_ages(stamped, state=0.02, render=0.01), "measured")
    both("rate_below_probe", with_ages(stamped, rate=0.9), "measured")  # probe measured 1.0
    # reference problems -> 3
    bad = td / "probe_bad_sha.json"; fields = _write_probe(bad); bad.write_text(bad.read_text(encoding="utf-8") + " ", encoding="utf-8")  # edited after the recording
    both("probe_sha", [dict(r_, cams={c: dict(m, sim_probe_ref=fields["sim_probe_ref"], sim_probe_sha256=fields["sim_probe_sha256"]) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(stamped)], "sha256")
    gone = dict(sim_probe_ref=str(td / "no_such_probe.json"), sim_probe_sha256="0" * 64)
    both("probe_gone", [dict(r_, cams={c: dict(m, **gone) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(stamped)], "not found")
    def probes(a=("state_age_max_s", 0.015, 100), b=("render_age_max_s", 0.015, 100), r=("sim_rate_max", 1.0, 100)):
        d = {}
        for name, spec in (("P-A", a), ("P-B", b), ("P-R", r)):
            if spec is not None:
                d[name] = {spec[0]: spec[1], "n": spec[2]}
        return {**PROBE_OK, "probes": d}

    for tag, doc, word in (("few", probes(a=("state_age_max_s", 0.015, 99)), "n >= 100"), ("fewr", probes(r=("sim_rate_max", 1.0, 99)), "n >= 100"),
                           ("schema", {**PROBE_OK, "schema": "v0"}, "c017_probe_v1"), ("nan", probes(a=("state_age_max_s", float("nan"), 100)), "needs a finite"),
                           ("nop_b", probes(b=None), "needs a finite"), ("norate", probes(r=None), "needs a finite"),
                           ("neg", probes(a=("state_age_max_s", -0.1, 100)), "needs a finite"), ("zerorate", probes(r=("sim_rate_max", 0.0, 100)), "needs a finite")):
        f = _write_probe(td / f"probe_{tag}.json", doc)
        both("probe_" + tag, [dict(r_, cams={c: dict(m, **f) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(stamped)], word)
    # two different references in one recording -> 3
    f2 = _write_probe(td / "probe_other.json", {**PROBE_OK, "source": "IQU45", "note": "other"})
    mixed = with_ages(stamped)
    mixed[5] = dict(mixed[5], cams={c: dict(m, **f2) if "sim_how" in m else m for c, m in mixed[5]["cams"].items()})
    both("probe_mixed", mixed, "more than one probe")
    # relative path (to the clip dir) resolves
    rel = td / "age_rel"; rel.mkdir(); _write_probe(rel / "probe.json")
    relf = {"sim_probe_ref": "probe.json", "sim_probe_sha256": hashlib.sha256((rel / "probe.json").read_bytes()).hexdigest()}
    relclip = _clip(rel, [dict(r_, cams={c: dict(m, **relf) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(stamped)])
    assert S.judge(relclip)[0] == 3 and any("critic" in x for x in S.judge(relclip)[1])
    print("  age gate: floor / probe reference cases ok")



def check_ruling_1135_edges(td: Path, share_rows, S) -> None:
    """GVD ruling 11:35 (Amendment 6): both sides of the floor (0.1 s), the ceiling (3.0) and PROBE_MIN_N (100), for BOTH checkers; never clamped;
    an observed local sim rate over the declared ceiling -> NOT JUDGED (3)."""
    def with_ages(rows, state=0.02, render=0.02, probe=True, rate=1.1):
        return [dict(r_, cams={c: dict(m, **_age_fields(state, render, probe, rate)) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in rows]

    def run(name, rows):
        clip = _clip(td / name, rows)
        wc, ww, wi = W.judge(clip, _summary(td / (name + ".summary.json"), 0.3, 40, clip))
        sc, sw, si = S.judge(clip)
        return clip, (wc, ww), (sc, sw)

    def not_judged(name, rows, word):
        clip, (wc, ww), (sc, sw) = run(name, rows)
        assert wc == 3 and any(word in x for x in ww), (name, wc, ww)
        assert sc == 3 and any(word in x for x in sw), (name, sc, sw)
        after = [json.loads(x) for x in (clip / "state.jsonl").read_text(encoding="utf-8").splitlines()]
        assert after == rows, (name, "judging changed the recorded rows (clamped?)")

    def on_merits(name, rows):
        clip, (wc, ww), (sc, sw) = run(name, rows)
        assert sc == 3 and len(sw) == 1 and "critic" in sw[0], (name, sc, sw)  # N4: judged on merits = only the critic-recompute reason remains
        assert wc == 3 and len(ww) == 1 and "re-measure" in ww[0], (name, wc, ww)  # W1 never exits 0/1 (F4)

    base = share_rows(100)
    for key in ("state", "render"):
        for v, word in ((0.1, "unproven"), (0.1001, "unproven"), (0.0999, "refused")):
            kw = {"state": 0.1, "render": 0.1, key: v}
            not_judged("edge_%s_%s" % (key, v), with_ages(base, probe=False, rate=3.0, **kw), word)
    for v, word in ((3.0, "unproven"), (3.001, "unproven"), (2.999, "refused")):
        not_judged("edge_rate_%s" % v, with_ages(base, state=0.1, render=0.1, probe=False, rate=v), word)
    on_merits("edge_state_probe", with_ages(base, state=0.0999, render=0.1, rate=3.0))
    on_merits("edge_render_probe", with_ages(base, state=0.1, render=0.0999, rate=3.0))
    on_merits("edge_rate_probe", with_ages(base, state=0.1, render=0.1, rate=2.999))
    on_merits("edge_all_low_probe", with_ages(base, state=0.0999, render=0.0999, rate=2.999))
    f = _write_probe(td / "probe_edge_hi.json", {**PROBE_OK, "probes": {**PROBE_OK["probes"], "P-A": {"state_age_max_s": 0.09995, "n": 100}}})
    not_judged("edge_state_probe_hi", [dict(r_, cams={c: dict(m, **f) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(base, state=0.0999)], "measured")
    for tag, probes_, ok in (("n99a", {"P-A": {"state_age_max_s": 0.015, "n": 99}}, False), ("n100a", {"P-A": {"state_age_max_s": 0.015, "n": 100}}, True),
                             ("n99b", {"P-B": {"render_age_max_s": 0.015, "n": 99}}, False), ("n100b", {"P-B": {"render_age_max_s": 0.015, "n": 100}}, True),
                             ("n99r", {"P-R": {"sim_rate_max": 1.0, "n": 99}}, False), ("n100r", {"P-R": {"sim_rate_max": 1.0, "n": 100}}, True)):
        f = _write_probe(td / ("probe_%s.json" % tag), {**PROBE_OK, "probes": {**PROBE_OK["probes"], **probes_}})
        rows = [dict(r_, cams={c: dict(m, **f) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(base)]
        on_merits("edge_" + tag, rows) if ok else not_judged("edge_" + tag, rows, "n >= 100")

    def with_jump(rows, ds, at=50):
        return [dict(r_, ego=dict(r_["ego"], sim_t=r_["ego"]["sim_t"] + (ds if i >= at else 0.0))) for i, r_ in enumerate(rows)]
    ok_rows = with_ages(base)
    on_merits("rate_obs_ok", ok_rows)
    eq_rows = with_jump(ok_rows, 0.12)  # jump interval 0.22 sim s / 0.2 perf s; declare exactly that float as the ceiling
    kj = ((10.0 + 0.1 * 50 + 0.12) - (10.0 + 0.1 * 49 + 0.0)) / ((100.0 + 0.2 * 50) - (100.0 + 0.2 * 49))
    eq_rows = [dict(r_, cams={c: dict(m, sim_rate_max_s=kj) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in eq_rows]
    on_merits("rate_obs_equal", eq_rows)
    not_judged("rate_obs_over", with_jump(ok_rows, 1.1001 * 0.2 - 0.1), "over the declared")
    not_judged("rate_obs_way_over", with_jump(ok_rows, 0.5), "over the declared")
    nopc = [dict(r_, ego={k: v for k, v in r_["ego"].items() if k != "sim_pc"}) for r_ in ok_rows]
    not_judged("rate_obs_nopc", nopc, "cannot be computed")
    onepc = [dict(r_, ego={k: v for k, v in r_["ego"].items() if k != "sim_pc"}) if i == 30 else r_ for i, r_ in enumerate(ok_rows)]
    not_judged("rate_obs_one_nopc", onepc, "cannot be computed")
    # survivor checks (mutants6): equality at the declared-vs-measured edge, mixed declared ceilings, no usable interval, sim time going backwards
    fe = _write_probe(td / "probe_eq.json", {**PROBE_OK, "probes": {"P-A": {"state_age_max_s": 0.02, "n": 100}, "P-B": {"render_age_max_s": 0.02, "n": 100}, "P-R": {"sim_rate_max": 1.1, "n": 100}}})
    on_merits("edge_declared_equals_measured", [dict(r_, cams={c: dict(m, **fe) if "sim_how" in m else m for c, m in r_["cams"].items()}) for r_ in with_ages(base)])
    mixed_rate = [dict(r_, cams={c: dict(m, sim_rate_max_s=(1.1 if i % 2 else 0.3)) if "sim_how" in m else m for c, m in r_["cams"].items()}) for i, r_ in enumerate(ok_rows)]
    not_judged("rate_obs_mixed_ceiling", with_jump(mixed_rate, 0.5 * 0.2 - 0.1), "over the declared")  # observed 0.5 > the lower declared ceiling 0.3
    flat = [dict(r_, ego=dict(r_["ego"], sim_pc=100.0)) for r_ in ok_rows]
    not_judged("rate_obs_no_interval", flat, "cannot be computed")
    back = [dict(r_, ego=dict(r_["ego"], sim_t=r_["ego"]["sim_t"] - (1.0 if i >= 50 else 0.0))) for i, r_ in enumerate(ok_rows)]
    back = [dict(r_, ego=dict(r_["ego"], sim_t=r_["ego"]["sim_t"] - (0.15 if i >= 50 else 0.0))) for i, r_ in enumerate(ok_rows)]
    not_judged("rate_obs_backwards", back, "backwards")  # sim time going back 0.05 s net (0.15 s step back after a 0.1 s rise): not a valid anchor pair, fail closed
    print("  survivor checks ok")
    print("  ruling 11:35 edges: floor / ceiling / probe n / observed rate over ceiling ok")


def check_n4_share_never_passes(td: Path, share_rows, S) -> None:
    """N4: the stamped-share row never exits 0/1 by itself; a share PASS needs a critic recompute from the raw frames (like W1)."""
    clip = _clip(td / "n4_share", share_rows(100))
    code, why, info = S.judge(clip)
    assert code == 3 and any("critic" in x for x in why), (code, why)
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_stamp_share_check.py"), str(clip)], capture_output=True, text=True)
    assert r.returncode == 3 and "NOT JUDGED" in r.stdout, (r.returncode, r.stdout)
    print("  N4 share row: verified clip -> NOT JUDGED (critic recompute needed)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="c017warp-") as td:
        td = Path(td)
        PROBE.update(_write_probe(td / "probe_ok.json"))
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
        judged(good, s(0.2, wv_median_ratio_warped_over_unwarped=0.3), "median of pair_ratios")
        for bad, word in ((-1.0, "not > 0"), (0.0, "not > 0"), (float("nan"), "not finite"), (float("inf"), "not finite")):
            judged(good, s(bad), word)
        judged(good, s(0.2, wv_pair_ratios=[0.2] * 39 + [-0.1], wv_median_ratio_warped_over_unwarped=0.2), "finite ratios")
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
        # (Amendment 5 F4) the ratio is not re-measured here: even a clip that passes every gate with a bound summary is NOT JUDGED, whatever the supplied ratio.
        for ratio in (0.4999, 0.50, 0.5001, 0.6629):
            code, why, info = W.judge(good, s(ratio))
            assert code == 3 and len(why) == 1 and "re-measure" in why[0] and "UNVERIFIED" in why[0], (ratio, code, why)
            assert info["supplied_ratio_unverified"] == ratio, info
        # CLI exit codes
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(td / "missing")], capture_output=True, text=True)
        assert r.returncode == 3 and "NOT JUDGED" in r.stdout, (r.returncode, r.stdout)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(good), "--summary", str(s(0.2))], capture_output=True, text=True)
        assert r.returncode == 3 and "re-measure" in r.stdout and "PASS" not in r.stdout.replace("NOT JUDGED", ""), (r.returncode, r.stdout)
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
                cams = {"pillarL": {"file": "m%d" % i, "sim_clock": "sim_state", "sim_est": 10.0 + 0.1 * i, "sim_unc_s": 0.01,
                                 **_age_fields(), "sim_how": "read" if i - 1 < n_usable else "wide"}}
                rows.append({"t": 1.0 + i, "segment": 0, "ego": {"sim_t": 10.0 + 0.1 * i, "sim_pc": 100.0 + 0.2 * i, "pos": [0, i, 0], "dir": [0, 1, 0]}, "cams": cams})
            rows[0]["cams"]["pillarL"].update(sim_how="none", sim_est=None, sim_clock=None)  # the first tick never has a stamp: it is not counted
            return rows

        for usable, want in ((100, 3), (90, 3), (89, 3), (0, 3)):  # N4: never 0/1
            clip = _clip(td / f"share{usable}", share_rows(usable))
            code, why, info = S.judge(clip)
            assert code == want and any("critic" in x for x in why), (usable, code, why, info)
            r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_stamp_share_check.py"), str(clip)], capture_output=True, text=True)
            assert r.returncode == want and ": PASS" not in r.stdout and "NOT JUDGED" in r.stdout, (usable, r.returncode, r.stdout)
        assert S.judge(td / "missing_share")[0] == 3
        assert S.judge(_clip(td / "share_nopin", share_rows(100), pin=False))[0] == 3
        assert S.judge(_clip(td / "share_dirty", share_rows(100), dirty=True))[0] == 3
        assert S.judge(_clip(td / "share_oldsha", share_rows(100), sha="0" * 40))[0] == 3
        assert S.judge(_clip(td / "share_old015", old, pin=True))[0] == 3  # clip015 format: no stamps at all
        assert S.judge(corrupt)[0] == 3 and S.judge(empty)[0] == 3
        # F2: the recorder's default ages (0.1 + 0.1, every stamp wide) are unproven -> NOT JUDGED, not FAIL
        code, why, info = S.judge(_clip(td / "share_def", [dict(r_, cams={c: dict(m, **_age_fields(0.1, 0.1, probe=False, rate=3.0), sim_how="wide") for c, m in r_["cams"].items()}) for r_ in share_rows(0)]))
        assert code == 3 and any("unproven" in x for x in why) and (0.1, 0.1) in info["declared_ages_state_render"], (code, why, info)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_stamp_share_check.py"), str(td / "share_def")], capture_output=True, text=True)
        assert r.returncode == 3 and "NOT JUDGED" in r.stdout, (r.returncode, r.stdout)
        check_age_gate(td, share_rows, S)
        check_ruling_1135_edges(td, share_rows, S)
        check_n4_share_never_passes(td, share_rows, S)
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
