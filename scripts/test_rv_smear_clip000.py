#!/usr/bin/env python3
"""Offline checks for clip000 support in the rv-smear scoring harness (DATA ONLY: no metric / rule / bar / bootstrap change).

Spec: Breaker C prereg s5 (/workspace/shared-cache/handoffs/rv_smear_C_prereg.md, committed copy docs/prereg/rv_smear_C_prereg.md on
gvd/rv-smear @ 8a9ba7a): clip000 judged frame lists = for each camera and each slot k = 0, 5, ..., 265, the tick with a recorded frame
for that camera nearest to k within +-2 ticks; ties -> earlier tick; a tick never used twice. GVD ruling on the C amendment
(/workspace/shared-cache/handoffs/rv_smear_C_amend_ruling.md, condition 2): judged conditions are exactly C1, C2', C1+C2'.

C1 the clip000 lists equal the s5 rule applied to clip000's recorded frame availability (availability hard-coded below, read with
   rv_far_preview.Clip avail on /workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa), and equal the lists written in s5.
C2 --clip on score / compare: default clip015; clip015 output byte-identical to the pre-change harness (6379d01) on a synthetic fixture
   and on the committed clip015 frozen set; clip000 uses the clip000 lists, frozen dir and C conditions.
C3 committed clip000 GT + frozen G / BO masks exist, cover exactly the clip000 lists and match their manifest sha256.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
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

# clip000 recorded frame availability (rv_far_preview.Clip(clip).avail), 269 ticks
CLIP000_AVAIL = {
    "pillarL": [2, 6, 10, 15, 19, 23, 28, 32, 37, 41, 45, 49, 53, 57, 61, 66, 70, 74, 78, 83, 87, 91, 95, 100, 104, 109, 113, 118, 123,
                127, 132, 136, 141, 145, 149, 154, 158, 163, 167, 171, 175, 180, 185, 190, 195, 199, 204, 209, 213, 218, 223, 228, 233,
                237, 242, 246, 250, 256, 261, 266],
    "main": list(range(0, 269, 2)),
}
# the lists as written in Breaker C prereg s5
PREREG_S5 = {
    "pillarL": [2, 6, 10, 15, 19, 23, 28, 37, 41, 45, 49, 53, 61, 66, 70, 74, 78, 83, 91, 95, 100, 104, 109, 113, 118, 123, 132, 136,
                141, 145, 149, 154, 158, 163, 171, 175, 180, 185, 190, 195, 199, 204, 209, 213, 218, 223, 228, 233, 242, 246, 250, 256,
                261, 266],
    "main": [0, 4, 10, 14, 20, 24, 30, 34, 40, 44, 50, 54, 60, 64, 70, 74, 80, 84, 90, 94, 100, 104, 110, 114, 120, 124, 130, 134, 140,
             144, 150, 154, 160, 164, 170, 174, 180, 184, 190, 194, 200, 204, 210, 214, 220, 224, 230, 234, 240, 244, 250, 254, 260, 264],
}
CLIP015 = {"pillarL": [15, 50, 65, 80, 110, 115, 120, 125, 140, 155, 160, 165, 175, 180, 190, 200, 205], "main": list(range(0, 210, 5))}


def s5_rule(avail, slots=range(0, 266, 5), win=2):
    """Independent transcription of s5: nearest available tick within +-win of each slot, ties -> earlier, no tick twice."""
    avail, used, out = set(int(t) for t in avail), set(), []
    for k in slots:
        cands = [t for t in avail if abs(t - k) <= win and t not in used]
        if not cands:
            continue
        best = sorted(cands, key=lambda t: (abs(t - k), t))[0]
        used.add(best)
        out.append(best)
    return out


def test_c1_clip000_lists_follow_s5() -> None:
    from python.viz import rv_smear_score as C
    # the rule itself, checked by hand on small cases
    assert s5_rule([1, 4, 9], slots=[0, 5, 10]) == [1, 4, 9]
    assert s5_rule([3, 7], slots=[5]) == [3]  # tie at distance 2 -> earlier tick
    assert s5_rule([2, 6], slots=[0, 5]) == [2, 6]  # slot 0 takes 2, slot 5 takes 6
    assert s5_rule([8], slots=[5]) == []  # outside +-2
    for cam in ("pillarL", "main"):
        exp = s5_rule(CLIP000_AVAIL[cam])
        assert exp == PREREG_S5[cam], f"{cam}: s5 rule on the availability differs from the s5 text"
        assert len(exp) == 54
        assert C.frames_for("clip000")[cam] == exp, f"{cam}: harness clip000 list differs from the s5 rule"
        assert all(t in CLIP000_AVAIL[cam] for t in C.frames_for("clip000")[cam])
        assert C.frames_for("clip015")[cam] == CLIP015[cam] and C.FRAMES[cam] == CLIP015[cam]
        C.check_ticks(cam, exp, clip="clip000")
        for bad in (exp[:-1], CLIP015[cam], list(reversed(exp))):
            try:
                C.check_ticks(cam, bad, clip="clip000")
                raise AssertionError(f"{cam}: wrong clip000 tick list accepted")
            except ValueError:
                pass
        try:
            C.check_ticks(cam, exp)  # default clip = clip015: the clip000 list is not the clip015 list
            raise AssertionError("clip000 list accepted as clip015")
        except ValueError:
            pass
    try:
        C.frames_for("clip999")
        raise AssertionError("unknown clip accepted")
    except ValueError:
        pass
    print("C1 clip000 lists follow s5: OK")


# ---- synthetic clip015 fixture; sha256 of the outputs written by the harness at 6379d01 (before clip000 support) ----
H, W = 48, 64
GOLDEN_6379D01 = {
    "far_base.json": (0, "d08a05b2e4919c045107597bd2b361e60e153898f6d57856eb0a9cc39d350b56"),
    "far_cand.json": (0, "0c6301781e21fc3a8fc2d9dc0579dd1d8f4d2dd8b13b5447e5f4b866c924c943"),
    "far_cmp.json": (0, "80a7e7166b67a55535bb41866b7cb309f91be0f8ccd974734758bc7872ede7bc"),
    "l1_base.json": (0, "7353b3f5b88c60bacf88fec1923cdeeb3e303580a220c9e96f3cc95dfc9ed43d"),
    "l1_cand.json": (0, "25a4079da75ae26bd661e1edba4d6fc48b9c5cc8ad8df052c959f965f563d771"),
    "l1_cmp.json": (0, "b4070b57e12e2354ce9e203cb12eab7f6d92f1732a48f2cf5d108aa37349f108"),
    "l1_drop.json": (0, "50e481a63f559c0618762e174fbf2df58e2a8cf6ea436a869d85b96c7cdf61f4"),
    "l1p_base.json": (3, "eee589b9c04fd0a3ac166dffdcd4b8e124bb3e494cde1143a240e35d9cfd2381"),
}


def _scene():
    y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    return np.clip(np.stack([40 + 2.0 * x + 1.1 * y, 30 + 1.3 * x + 2.2 * y, 90 + 0.7 * x + 0.9 * y + 6.0 * np.sin(x / 3.0)], -1), 0, 255).astype(np.uint8)


def _blocky(img, k=6):
    out = img.copy()
    for yy in range(0, H, k):
        for xx in range(0, W, k):
            out[yy:yy + k, xx:xx + k] = img[yy, xx]
    return out


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Fixture:
    """GT + frozen masks + renders for a frame-list dict, synthetic 48x64 images."""

    def __init__(self, tmp: Path, frames: dict, tag: str):
        from python.viz import rv_smear_score as C
        self.C, self.frames = C, frames
        self.gt, self.frozen = tmp / f"gt_{tag}", tmp / f"frozen_{tag}"
        self.tmp = tmp
        gt = _scene()
        self.gt_img = gt
        FULL = np.ones((H, W), bool)
        Sm = np.zeros((H, W), bool)
        Sm[6:42, 6:58] = True
        half = np.zeros((H, W), bool)
        half[:, : W // 2] = True
        self.masks = {"FULL": FULL, "Sm": Sm, "half": half}
        times = {}
        for cam, ticks in frames.items():
            (self.gt / cam).mkdir(parents=True)
            for t in ticks:
                times[str(t)] = 100.0 + 0.2 * t
                cv2.imwrite(str(self.gt / cam / f"t{t:06d}_rgb.png"), cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
            for kind, m in (("G", FULL), ("BO_layer1", Sm), ("BO_far", half)):
                C.save_frozen(self.frozen, {(cam, t): m for t in ticks}, kind=kind)
        (self.gt / "times.json").write_text(json.dumps(times))

    def render(self, name, cam, img, drawn, obs, path):
        d = self.tmp / name / cam / cam
        d.mkdir(parents=True)
        for t in self.frames[cam]:
            cv2.imwrite(str(d / f"t{t:06d}_rgb.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / f"t{t:06d}_drawn.png"), np.where(drawn, 255, 0).astype(np.uint8))
            cv2.imwrite(str(d / f"t{t:06d}_obs.png"), np.where(obs, 255, 0).astype(np.uint8))
        (self.tmp / name / cam / "render_meta.json").write_text(json.dumps({"cam": cam, "path": path, "ticks": self.frames[cam],
            "render_s": {str(t): 1.0 for t in self.frames[cam]}, "load_start": 0.4, "load_end": 0.4, "head": "fixture", "flags": []}))
        return self.tmp / name / cam


def run_clip015_fixture(CLI, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="smear_c015_"))
    try:
        fx = Fixture(tmp, CLIP015, "015")
        gt, blk = fx.gt_img, _blocky(_scene())
        FULL, Sm, half = fx.masks["FULL"], fx.masks["Sm"], fx.masks["half"]
        cases = {"l1": ("layer1", ("pillarL", "main"), {"base": (blk, FULL, FULL), "cand": (gt, FULL, FULL), "drop": (gt, ~Sm, ~Sm)}),
                 "far": ("far", ("pillarL", "main"), {"base": (blk, FULL, half), "cand": (gt, FULL, half)}),
                 "l1p": ("layer1", ("pillarL",), {"base": (blk, FULL, FULL)})}
        res = {}
        for grp, (path, cams, rends) in cases.items():
            for rn, (img, dr, ob) in rends.items():
                dirs = [fx.render(f"{grp}_{rn}", cam, img, dr, ob, path) for cam in cams]
                o = out / f"{grp}_{rn}.json"
                rc = CLI.main(["score", *sum([["--render", f"{cam}={d}"] for cam, d in zip(cams, dirs)], []), "--path", path,
                               "--gt", str(fx.gt), "--frozen", str(fx.frozen), "--out", str(o)])
                res[o.name] = (rc, _sha(o))
        for grp in ("l1", "far"):
            o = out / f"{grp}_cmp.json"
            rc = CLI.main(["compare", "--base", str(out / f"{grp}_base.json"), "--cand", "A'=" + str(out / f"{grp}_cand.json"), "--out", str(o)])
            res[o.name] = (rc, _sha(o))
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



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


def test_c2_clip_flag_and_clip015_byte_identical() -> None:
    if cv2 is None:
        skip_check("test_c2_clip_flag_and_clip015_byte_identical", "cv2 missing")
        return
    import rv_smear_score as CLI
    from python.viz import rv_smear_score as C
    tmp = Path(tempfile.mkdtemp(prefix="smear_clip_"))
    try:
        # clip015: default and --clip clip015 both reproduce the pre-change (6379d01) outputs byte for byte
        base = run_clip015_fixture(CLI, tmp / "default")
        assert base == GOLDEN_6379D01, f"clip015 default output changed vs 6379d01: {base}"
        orig = CLI.main

        def with_clip(argv):
            argv = list(argv)
            return orig([argv[0], "--clip", "clip015", *argv[1:]])
        CLI.main = with_clip
        try:
            expl = run_clip015_fixture(CLI, tmp / "explicit")
        finally:
            CLI.main = orig
        assert expl == GOLDEN_6379D01, f"--clip clip015 output changed vs 6379d01: {expl}"

        # clip000: fixture on the clip000 lists
        fx = Fixture(tmp, {c: PREREG_S5[c] for c in PREREG_S5}, "000")
        gt, blk = fx.gt_img, _blocky(_scene())
        FULL, half = fx.masks["FULL"], fx.masks["half"]
        dirs = {}
        for rn, img in (("base", blk), ("c1", gt)):
            dirs[rn] = {cam: fx.render(f"c000_{rn}", cam, img, FULL, half, "far") for cam in ("pillarL", "main")}

        def score(rn, out, extra=()):
            return CLI.main(["score", "--render", f"pillarL={dirs[rn]['pillarL']}", "--render", f"main={dirs[rn]['main']}", "--path", "far",
                             "--gt", str(fx.gt), "--frozen", str(fx.frozen), "--out", str(out), *extra])
        assert score("base", tmp / "c000_default.json") == 2  # clip000 ticks are not the clip015 list
        assert score("base", tmp / "c000_as015.json", ["--clip", "clip015"]) == 2
        assert score("base", tmp / "c000_base.json", ["--clip", "clip000"]) == 0
        j = json.loads((tmp / "c000_base.json").read_text())
        assert j["clip"] == "clip000" and j["cams"]["pillarL"]["ticks"] == PREREG_S5["pillarL"] and j["cams"]["main"]["ticks"] == PREREG_S5["main"]
        assert len(j["slots"]) == len(set(PREREG_S5["pillarL"]) | set(PREREG_S5["main"]))
        assert j["boot"] == {"B": 2000, "seed": 20261215, "block_s": 3.0}  # bootstrap unchanged
        assert j["rows"]["gt_valid_drawn"]["gated"] is True
        assert score("c1", tmp / "c000_c1.json", ["--clip", "clip000"]) == 0
        assert score("base", tmp / "bad.json", ["--clip", "clip999"]) == 2

        # render flag metadata per arm label (C-flag ruling): baseline flags-off, each C label with its own flags
        tag_meta(tmp / "c000_base.json", tmp / "c000_base.json", None)
        lab = {n: tag_meta(tmp / "c000_c1.json", tmp / ("c000_c1_" + n.replace("'", "p").replace("+", "_") + ".json"), n) for n in LABEL_FLAGS}

        def cmp(names, out, extra=()):
            return CLI.main(["compare", "--base", str(tmp / "c000_base.json"),
                             *sum([["--cand", f"{n}={lab.get(n, tmp / 'c000_c1.json')}"] for n in names], []),
                             "--out", str(out), *extra])
        # judged conditions for C on clip000: exactly C1, C2', C1+C2'
        assert C.CLIP_CONDITIONS["clip000"] == ("C1", "C2'", "C1+C2'")
        assert cmp(["C1", "C2'", "C1+C2'"], tmp / "c000_cmp_ok.json", ["--clip", "clip000"]) == 0
        cj = json.loads((tmp / "c000_cmp_ok.json").read_text())
        assert cj["clip"] == "clip000" and cj["decision"]["row"] == "gt_valid_drawn"
        for bad in (["C2"], ["A'"], ["C1", "B"], ["C1+C2"], ["C"]):
            assert cmp(bad, tmp / "c000_cmp_bad.json", ["--clip", "clip000"]) == 2, f"clip000 compare accepted {bad}"
        # a clip000 score cannot be compared as clip015, and a clip015 score cannot be compared as clip000
        assert cmp(["C1"], tmp / "c000_cmp_noclip.json") == 2
        assert CLI.main(["compare", "--base", str(tmp / "default" / "far_base.json"), "--cand", "C1=" + str(tmp / "default" / "far_cand.json"),
                         "--out", str(tmp / "x.json"), "--clip", "clip000"]) == 2
        # a clip000 C arm whose score has no render flag metadata, or metadata of another label, is refused
        assert CLI.main(["compare", "--clip", "clip000", "--base", str(tmp / "c000_base.json"), "--cand", "C1=" + str(tmp / "c000_c1.json"),
                         "--out", str(tmp / "nometa.json")]) == 2
        assert CLI.main(["compare", "--clip", "clip000", "--base", str(tmp / "c000_base.json"), "--cand", "C2'=" + str(lab["C1"]),
                         "--out", str(tmp / "wronglabel.json")]) == 2
        # render / extract-gt: --clip is the clip DIRECTORY there, so the list selector is --frames-clip (default clip015)
        import rv_smear_render as R
        assert R.frames_clip_of([]) == "clip015"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("C2 --clip flag, clip015 byte-identical to 6379d01, clip000 conditions: OK")


def test_c3_clip000_gt_and_frozen_committed() -> None:
    if cv2 is None:
        skip_check("test_c3_clip000_gt_and_frozen_committed", "cv2 missing")
        return
    from python.viz import rv_smear_score as C
    spec = ROOT / "docs" / "specs" / "rv_smear_score"
    fz, gt = spec / "frozen_clip000", spec / "gt_clip000"
    man = json.loads((fz / "frozen_manifest.json").read_text())
    for kind in ("G", "BO_layer1", "BO_far"):
        assert kind in man, f"clip000 frozen set lacks {kind}"
        for cam in ("pillarL", "main"):
            ticks = C.frames_for("clip000")[cam]
            assert sorted(int(t) for t in man[kind][cam]) == sorted(ticks), f"{kind} {cam}: frozen ticks differ from the clip000 list"
            loaded = C.load_frozen(fz, cam, ticks, kind=kind)  # sha256 + px verified
            assert len(loaded) == 54
    times = {int(k): float(v) for k, v in json.loads((gt / "times.json").read_text()).items()}
    for cam in ("pillarL", "main"):
        files = sorted(p.name for p in (gt / cam).glob("t*_rgb.png"))
        assert files == sorted(f"t{t:06d}_rgb.png" for t in C.frames_for("clip000")[cam]), f"clip000 GT {cam} files differ from the list"
        for t in C.frames_for("clip000")[cam]:
            assert t in times, f"clip000 times.json lacks tick {t}"
            g = cv2.imread(str(gt / cam / f"t{t:06d}_rgb.png"), cv2.IMREAD_COLOR)
            G = C.load_frozen(fz, cam, [t], kind="G")[t]
            assert g is not None and g.shape[:2] == G.shape, f"clip000 GT {cam} t{t} shape differs from its G mask"
    # clip015 frozen set untouched: manifest still the 59 G + 59 BO_layer1 + 59 BO_far masks of clip015
    man15 = json.loads((spec / "frozen" / "frozen_manifest.json").read_text())
    for kind in ("G", "BO_layer1", "BO_far"):
        for cam in ("pillarL", "main"):
            assert sorted(int(t) for t in man15[kind][cam]) == CLIP015[cam]
    print("C3 clip000 GT + frozen masks committed and consistent: OK")


def main() -> None:
    test_c1_clip000_lists_follow_s5()
    test_c2_clip_flag_and_clip015_byte_identical()
    test_c3_clip000_gt_and_frozen_committed()
    print("test_rv_smear_clip000: OK")


if __name__ == "__main__":
    main()
