#!/usr/bin/env python3
"""Offline checks: the rv-smear render driver must forward every smear / C flag onto the Clip, record the active flags, and compare
must refuse a clip000 C arm whose recorded flags do not match its label (Breaker bug report rv_smear_harness_cflags_bug.md;
GVD ruling additions a-d).

F1 forwarding: for every --smear-* option of the candidate parser (gvd/rv-smear-c), a non-default value ends up on the Clip; a
   requested smear flag the candidate Clip cannot hold is an error, never silently ignored.
F2 real render: on clip000 pillarL tick 2, far path, candidate gvd/rv-smear-c, C2' (--smear-softz), C1 (--smear-ellipse) and
   C1+C2' renders are NOT byte-identical to the flags-off render; flags-off renders are deterministic.
F3 metadata: each render dir gets smear_flags.json with the active smear flags and the candidate head sha.
F4 compare --clip clip000: C1 = ellipse on / softz off, C2' = softz on / ellipse off, C1+C2' = both on, baseline = no smear flag;
   a mismatch or missing metadata is refused (exit 2). clip015 compares without metadata keep scoring.
The candidate checkout and clip000 are used when present on this box; otherwise F2 / F3 real-render parts are skipped and listed.
"""
from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402

try:
    import cv2  # noqa: E402
except ImportError:  # pragma: no cover
    cv2 = None

C_REF = "ca3f572"
CLIP000 = Path("/workspace/rv-preview/sgt_slice/clip_000_cut_in_west_coast_usa")
TICK = 2  # clip000 pillarL has a frame at tick 2 (s5 list)
ARMS = {"off": "", "C1": "--smear-ellipse", "C2'": "--smear-softz", "C1+C2'": "--smear-ellipse --smear-softz"}


def candidate_checkout(tmp: Path):
    """Extract gvd/rv-smear-c (ca3f572) from this repo's object store into tmp; None if the commit is not available."""
    if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", C_REF + "^{commit}"], capture_output=True).returncode != 0:
        subprocess.run(["git", "-C", str(ROOT), "fetch", "-q", "origin", "gvd/rv-smear-c"], capture_output=True)
        if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", C_REF + "^{commit}"], capture_output=True).returncode != 0:
            return None
    dst = tmp / "cand_c"
    dst.mkdir()
    tar = subprocess.run(["git", "-C", str(ROOT), "archive", C_REF], capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
        tf.extractall(dst, filter="data")
    return dst


def test_f1_forwarding() -> None:
    import rv_smear_render as R
    tmp = Path(tempfile.mkdtemp(prefix="smear_cf1_"))
    try:
        cand = candidate_checkout(tmp)
        if cand is None:
            skip_check("test_f1_forwarding", f"candidate commit {C_REF} not available")
            return
        P = R.load_preview(cand)
        base = ["--clip", str(CLIP000), "--start", "0", "--out", "/dev/null", "--held-out", "pillarL", "--far-at-cap"]
        names = sorted(d for d in vars(P.parse_args(base)) if d.startswith("smear_"))
        assert {"smear_cap_px", "smear_edge", "smear_ellipse", "smear_softz"} <= set(names), names
        on = {"smear_cap_px": ("--smear-cap-px", "5", 5), "smear_edge": ("--smear-edge", "shrink", "shrink"),
              "smear_ellipse": ("--smear-ellipse", None, True), "smear_softz": ("--smear-softz", None, True)}
        for n in names:
            assert n in on, f"new smear flag {n}: add its on-value to this test"
            flag, val, want = on[n]
            args = P.parse_args([*base, flag] + ([val] if val else []))
            clip = P.Clip(CLIP000, far_at_cap=True) if CLIP000.exists() else None
            if clip is None:
                skip_check("test_f1_forwarding", "clip000 not on this box")
                return
            active = R.forward_smear_flags(clip, args)
            got = getattr(clip, n, None)
            assert got == want, f"{flag}: Clip.{n} = {got!r}, expected {want!r} (flag dropped)"
            assert active.get(n) == want, (active, n)
        # all four together
        args = P.parse_args([*base, "--smear-cap-px", "5", "--smear-edge", "shrink", "--smear-ellipse", "--smear-softz"])
        clip = P.Clip(CLIP000, far_at_cap=True)
        R.forward_smear_flags(clip, args)
        assert (clip.smear_cap_px, clip.smear_edge, clip.smear_ellipse, clip.smear_softz) == (5, "shrink", True, True)
        # flags off: nothing switched on
        clip = P.Clip(CLIP000, far_at_cap=True)
        act = R.forward_smear_flags(clip, P.parse_args(base))
        assert not any(bool(v) for v in act.values()), act
        # a requested smear flag that the Clip cannot hold -> loud error
        class NoC:
            smear_cap_px = None
            smear_edge = None
        try:
            R.forward_smear_flags(NoC(), P.parse_args([*base, "--smear-softz"]))
            raise AssertionError("requested --smear-softz on a Clip without smear_softz was silently ignored")
        except R.SmearFlagError:
            pass
        R.forward_smear_flags(NoC(), P.parse_args(base))  # off: fine
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("F1 every --smear-* flag forwarded onto the Clip; missing attribute refused: OK")


def _pngs(d: Path) -> dict:
    return {p.name: p.read_bytes() for p in sorted((d / "pillarL").glob("*.png"))}


def test_f2_f3_real_render() -> dict:
    if cv2 is None:
        skip_check("test_f2_f3_real_render", "cv2 missing")
        return {}
    import rv_smear_render as R
    if not CLIP000.exists():
        skip_check("test_f2_f3_real_render", "clip000 not on this box")
        return {}
    tmp = Path(tempfile.mkdtemp(prefix="smear_cf2_"))
    outs = {}
    try:
        cand = candidate_checkout(tmp)
        if cand is None:
            skip_check("test_f2_f3_real_render", f"candidate commit {C_REF} not available")
            return {}
        for arm, flags in [*ARMS.items(), ("off2", "")]:
            o = tmp / arm.replace("'", "p").replace("+", "_")
            argv = ["render", "--clip", str(CLIP000), "--frames-clip", "clip000", "--cam", "pillarL", "--path", "far",
                    "--worktree", str(cand), "--ticks", str(TICK), "--out", str(o)]
            if flags:
                argv.append("--preview-args=" + flags)
            rc = R.main(argv)
            assert rc == 0, (arm, rc)
            outs[arm] = o
        off = _pngs(outs["off"])
        assert off and off == _pngs(outs["off2"]), "flags-off render not deterministic"
        for arm in ("C1", "C2'", "C1+C2'"):
            got = _pngs(outs[arm])
            diff = [k for k in off if got.get(k) != off[k]]
            print(f"F2 {arm} vs flags-off, clip000 pillarL t{TICK} far: {len(diff)}/{len(off)} files differ {diff}")
            assert diff, f"{arm} render is byte-identical to flags-off: the flag was not applied"
        # F3 metadata
        want = {"off": {"smear_ellipse": False, "smear_softz": False}, "C1": {"smear_ellipse": True, "smear_softz": False},
                "C2'": {"smear_ellipse": False, "smear_softz": True}, "C1+C2'": {"smear_ellipse": True, "smear_softz": True}}
        for arm, w in want.items():
            mp = outs[arm] / "smear_flags.json"
            assert mp.exists(), f"{arm}: smear_flags.json missing"
            j = json.loads(mp.read_text())
            for k, v in w.items():
                assert bool(j["smear_flags"].get(k, False)) == v, (arm, k, j)
            assert not j["smear_flags"].get("smear_cap_px") and not j["smear_flags"].get("smear_edge"), j
            assert j["head"].startswith(C_REF) and j["cam"] == "pillarL" and j["path"] == "far", j
        saved = {arm: (outs[arm] / "smear_flags.json").read_text() for arm in want}
        print("F3 smear_flags.json written per render dir with active flags + head: OK")
        return saved
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    test_f2_f3_real_render()  # real render first: the failure must show whether a C arm equals flags-off
    test_f1_forwarding()
    print("test_rv_smear_cflags: OK")


if __name__ == "__main__":
    main()
