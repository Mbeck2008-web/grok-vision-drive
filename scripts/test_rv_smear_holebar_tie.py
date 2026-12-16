#!/usr/bin/env python3
"""Offline checks for the clip000 judging ruling (coordinator, 2026-12-16 06:45 CT, rv_smear_clip000_ruling.md).

R1 hole bar: explicit --hole-bar-pt on score / compare, default 1.0 (clip015 output byte-identical to 6379d01 / d479011). The C prereg's
   +0.0 pt is applied with --hole-bar-pt 0.0: a candidate whose hole-delta CI upper bound is > 0 pt is ineligible.
R2 tie rule (post-hoc, clip000 C judging): if the judged edge numbers tie or differ by less than the paired block-bootstrap noise, the
   candidate with the smaller diff (fewest changed non-test lines) wins, so a single (C1, C2') beats C1+C2'; if both singles still tie,
   no winner. Pass/fail against the >= 20% edge bar is unchanged.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None

import test_rv_smear_clip000 as T0  # noqa: E402  (fixture helpers + the 6379d01 clip015 golden hashes)

H, W = T0.H, T0.W


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()



LABEL_FLAGS = {"C1": (True, False), "C2'": (False, True), "C1+C2'": (True, True)}


def tag_meta(src: Path, dst: Path, label) -> Path:
    """Give a fixture score the render flag metadata (smear_flags.json sidecar content) that its arm label requires.
    clip000 compare refuses C arms without it or with flags that do not match the label (C-flag ruling)."""
    j = json.loads(Path(src).read_text())
    ell, sz = (False, False) if label is None else LABEL_FLAGS[label]
    j["smear_flags"] = {cam: {"head": "fixture", "smear_flags": {"smear_cap_px": None, "smear_edge": None, "smear_ellipse": ell,
                        "smear_softz": sz}, "preview_args": [], "ticks_checked": len(j["cams"][cam]["ticks"])} for cam in j["cams"]}
    Path(dst).write_text(json.dumps(j))
    return Path(dst)


def test_r1_hole_bar_flag() -> None:
    if cv2 is None:
        skip_check("test_r1_hole_bar_flag", "cv2 missing")
        return
    import rv_smear_score as CLI
    from python.viz import rv_smear_score as C
    tmp = Path(tempfile.mkdtemp(prefix="smear_hb_"))
    try:
        # default flag: clip015 outputs byte-identical to the pre-change harness (6379d01, unchanged at d479011)
        got = T0.run_clip015_fixture(CLI, tmp / "d015")
        assert got == T0.GOLDEN_6379D01, f"clip015 default output changed: {got}"
        orig = CLI.main
        CLI.main = lambda argv: orig([argv[0], "--hole-bar-pt", "1.0", *list(argv)[1:]])
        try:
            got = T0.run_clip015_fixture(CLI, tmp / "e015")
        finally:
            CLI.main = orig
        assert got == T0.GOLDEN_6379D01, f"clip015 --hole-bar-pt 1.0 output changed: {got}"

        # clip000 far fixture: baseline blocky; candidate = GT everywhere except a vertical strip of G pixels left undrawn
        # (holes on a share of G that varies per frame -> hole delta > 0 with CI upper > 0, but under 1 pt)
        frames = {c: T0.PREREG_S5[c] for c in T0.PREREG_S5}
        fx = T0.Fixture(tmp, frames, "hb")
        gt = fx.gt_img
        FULL = fx.masks["FULL"]
        rng = np.random.default_rng(7)
        strip_w = {}
        for cam in frames:
            strip_w[cam] = {t: 1 if rng.random() < 0.5 else 0 for t in frames[cam]}  # 0..1 column of 48 rows

        def render(name, cam, kind):
            d = tmp / name / cam / cam
            d.mkdir(parents=True)
            ticks = frames[cam]
            rs = {}
            for i, t in enumerate(ticks):
                if kind == "base":
                    img, drawn = T0._blocky(gt), FULL
                else:
                    drawn = FULL.copy()
                    w = strip_w[cam][t] if kind == "holes" else 0
                    drawn[:, 10:10 + w] = False
                    img = gt.copy()
                cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(d / f"t{t:06d}_drawn.png"), np.where(drawn, 255, 0).astype(np.uint8))
                cv2.imwrite(str(d / f"t{t:06d}_obs.png"), np.where(drawn, 255, 0).astype(np.uint8))
                rs[str(t)] = 1.0
            (tmp / name / cam / "render_meta.json").write_text(json.dumps({"cam": cam, "path": "far", "ticks": ticks, "render_s": rs,
                "load_start": 0.4, "load_end": 0.4, "head": "fixture", "flags": []}))
            return tmp / name / cam

        dirs = {k: {cam: render(f"hb_{k}", cam, k) for cam in frames} for k in ("base", "holes", "clean")}
        for k in dirs:
            rc = CLI.main(["score", "--clip", "clip000", "--render", f"pillarL={dirs[k]['pillarL']}", "--render", f"main={dirs[k]['main']}",
                           "--path", "far", "--gt", str(fx.gt), "--frozen", str(fx.frozen), "--out", str(tmp / f"{k}.json")])
            assert rc == 0, (k, rc)
        # score accepts the flag; default score output unchanged, and the flag is recorded on the score only when given
        assert "hole_bar_pt" not in json.loads((tmp / "holes.json").read_text())
        rc = CLI.main(["score", "--clip", "clip000", "--render", f"pillarL={dirs['holes']['pillarL']}", "--render", f"main={dirs['holes']['main']}",
                       "--path", "far", "--gt", str(fx.gt), "--frozen", str(fx.frozen), "--out", str(tmp / "holes_hb0.json"), "--hole-bar-pt", "0.0"])
        assert rc == 0 and json.loads((tmp / "holes_hb0.json").read_text())["hole_bar_pt"] == 0.0

        def cmp(cands, out, extra=()):
            args = ["compare", "--clip", "clip000", "--base", str(tmp / "base.json")]
            for n, k in cands.items():
                args += ["--cand", f"{n}={tmp / (k + '.json')}"]
            rc = CLI.main([*args, "--out", str(out), *extra])
            return rc, (json.loads(Path(out).read_text()) if Path(out).exists() else None)

        # render flag metadata (C-flag ruling): baseline flags-off, C1 candidates ellipse on / softz off
        tag_meta(tmp / "base.json", tmp / "base.json", None)
        for k in ("holes", "clean", "holes_hb0"):
            tag_meta(tmp / f"{k}.json", tmp / f"{k}.json", "C1")

        rc, j = cmp({"C1": "holes"}, tmp / "d.json")
        a = j["rows"]["gt_valid_drawn"]["candidates"]["C1"]["assessment"]
        hu = a["gates"]["hole"]["delta"]["ci"][1]
        hp = a["gates"]["hole"]["delta"]["point"]
        assert rc == 0 and hp > 0 and hu > 0, (hp, hu)
        assert hu <= 0.01, f"fixture hole CI upper {hu} must stay within the default 1 pt bar"
        assert a["status"] == "eligible", a["status"]
        assert a["gates"]["hole"]["bar_ci_upper"] == 0.01
        rc, j0 = cmp({"C1": "holes"}, tmp / "z.json", ["--hole-bar-pt", "0.0"])
        a0 = j0["rows"]["gt_valid_drawn"]["candidates"]["C1"]["assessment"]
        assert rc == 0 and a0["status"] == "ineligible", a0["status"]
        assert a0["gates"]["hole"]["pass"] is False and a0["gates"]["hole"]["bar_ci_upper"] == 0.0
        assert j0["hole_bar_pt"] == 0.0 and j0["decision"]["winner"] is None
        # a candidate with no new holes passes the 0.0 bar
        rc, jc = cmp({"C1": "clean"}, tmp / "c.json", ["--hole-bar-pt", "0.0"])
        ac = jc["rows"]["gt_valid_drawn"]["candidates"]["C1"]["assessment"]
        assert rc == 0 and ac["gates"]["hole"]["delta"]["ci"][1] <= 0 and ac["status"] == "eligible", ac["status"]
        # explicit 1.0 == default
        rc, j1 = cmp({"C1": "holes"}, tmp / "o.json", ["--hole-bar-pt", "1.0"])
        assert (tmp / "o.json").read_bytes() == (tmp / "d.json").read_bytes()
        # bad values refused
        for bad in ("-1", "nan", "abc"):
            assert cmp({"C1": "holes"}, tmp / "b.json", ["--hole-bar-pt", bad])[0] == 2, bad
        # a score made with --hole-bar-pt 0.0 cannot be compared under the default 1.0 bar, and vice versa
        assert CLI.main(["compare", "--clip", "clip000", "--base", str(tmp / "base.json"), "--cand", "C1=" + str(tmp / "holes_hb0.json"),
                         "--out", str(tmp / "m.json")]) == 2
        assert CLI.main(["compare", "--clip", "clip000", "--base", str(tmp / "base.json"), "--cand", "C1=" + str(tmp / "holes_hb0.json"),
                         "--out", str(tmp / "m.json"), "--hole-bar-pt", "0.0"]) == 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("R1 --hole-bar-pt: default byte-identical, 0.0 rejects hole CI upper > 0: OK")


def _pool(edge_by_slot, n_slots=30):
    e = np.asarray(edge_by_slot, np.float64)
    return {"edge_num": e, "ssim_num": np.ones(n_slots), "hole_num": np.zeros(n_slots), "den_S": np.ones(n_slots), "den_G": np.ones(n_slots),
            "n_pillarL": 30, "n_main": 30}


def test_r2_tie_rule_posthoc() -> None:
    from python.viz import rv_smear_score as C
    assert hasattr(C, "pick_winner_smaller_diff"), "post-hoc tie rule missing"
    n = 30
    plan = C.make_plan([0.6 * i for i in range(n)])
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.3, n)
    base = _pool(np.full(n, 10.0))

    def entry(level, jitter=0.0, status="eligible"):
        return {"assessment": {"status": status}, "pool": _pool(np.full(n, level) + jitter)}

    # three candidates at the same edge level up to bootstrap noise: all tie within noise
    tie3 = {"C1": entry(5.0, noise), "C2'": entry(5.0, -noise), "C1+C2'": entry(5.0)}
    sizes = {"C1": 120, "C2'": 80, "C1+C2'": 200}
    r = C.pick_winner_smaller_diff(tie3, plan, sizes)
    assert r["winner"] == "C2'" and r["best_edge"] is not None, r
    # single vs combo tied: the single wins even if (wrongly) given a larger size? No: sizes decide; with the ruling's premise
    # (single = fewer changed lines) the single wins. Check the premise case only:
    r = C.pick_winner_smaller_diff({"C1": tie3["C1"], "C1+C2'": tie3["C1+C2'"]}, plan, {"C1": 120, "C1+C2'": 200})
    assert r["winner"] == "C1", r
    r = C.pick_winner_smaller_diff({"C2'": tie3["C2'"], "C1+C2'": tie3["C1+C2'"]}, plan, {"C2'": 80, "C1+C2'": 200})
    assert r["winner"] == "C2'", r
    # both singles tie within noise and have the same diff size -> no winner
    r = C.pick_winner_smaller_diff({"C1": tie3["C1"], "C2'": tie3["C2'"]}, plan, {"C1": 90, "C2'": 90})
    assert r["winner"] is None and "tie" in r["reason"], r
    # both singles tie, diff sizes not supplied -> no winner (conservative)
    r = C.pick_winner_smaller_diff({"C1": tie3["C1"], "C2'": tie3["C2'"]}, plan, {})
    assert r["winner"] is None, r
    # a single tied with the combo, sizes not supplied -> single wins (ruling: a single beats C1+C2')
    r = C.pick_winner_smaller_diff({"C1+C2'": tie3["C1+C2'"], "C2'": tie3["C2'"]}, plan, {})
    assert r["winner"] == "C2'", r
    # combo tied with both singles, sizes not supplied -> both singles tie -> no winner
    r = C.pick_winner_smaller_diff(tie3, plan, {})
    assert r["winner"] is None, r
    # clearly separated: C1 much lower edge than the others -> C1 wins regardless of diff size
    sep = {"C1": entry(3.0), "C2'": entry(5.0), "C1+C2'": entry(6.0)}
    r = C.pick_winner_smaller_diff(sep, plan, {"C1": 500, "C2'": 10, "C1+C2'": 510})
    assert r["winner"] == "C1", r
    # ineligible candidates never win; pending latency -> provisional only
    inel = {"C1": entry(3.0, status="ineligible"), "C2'": entry(5.0), "C1+C2'": entry(6.0)}
    assert C.pick_winner_smaller_diff(inel, plan, sizes)["winner"] == "C2'"
    pend = {k: entry(v, status="pending-latency") for k, v in (("C1", 3.0), ("C2'", 5.0))}
    rp = C.pick_winner_smaller_diff(pend, plan, sizes)
    assert rp["winner"] is None and rp["provisional"] == "C1", rp
    none = {k: entry(v, status="ineligible") for k, v in (("C1", 3.0), ("C2'", 5.0))}
    assert C.pick_winner_smaller_diff(none, plan, sizes)["winner"] is None
    print("R2 post-hoc tie rule (smaller diff; both singles tie -> no winner): OK")


def main() -> None:
    test_r1_hole_bar_flag()
    test_r2_tie_rule_posthoc()
    print("test_rv_smear_holebar_tie: OK")


if __name__ == "__main__":
    main()
