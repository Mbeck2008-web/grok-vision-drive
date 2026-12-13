#!/usr/bin/env python3
"""Offline checks for the Reality View pixel-state mask (python/viz/rv_valid_mask.py + scripts/rv_far_preview.py).

Spec (gvd_rv_round_2026-12-13.md, swarm-3): every warped / rendered RV pixel carries valid / filled-from-memory / unknown;
the mask is exported per frame; the review sheet shows it as an overlay; RGB is bit-identical with the overlay off.

Guarantees the tests are written from (not from the implementation):
G1 closed set: exactly three states, uint8, no other value ever appears.
G2 total + exclusive: every pixel has exactly one state; the three counts sum to the frame and the % to 100.
G3 precedence valid > memory > unknown, independent of the order the layers are marked in; a state never goes down.
G4 which step sets what: the splat render's observed pixels are VALID; fill_unobserved's filled pixels are MEMORY;
   hole fill / sky fill / shadow and never-drawn pixels are UNKNOWN (they are not observations).
G5 deterministic: same inputs, same mask, byte for byte.
G6 the overlay is a separate pure function: it never edits its input, never touches a VALID pixel, and with alpha 0 is the identity.
G7 RGB unchanged: render_tick's RGB equals the BASE (rv-splats 7e6c03e) output, pinned by sha256, with and without the mask
   request; with the overlay off no pixel differs; with it on only non-VALID pixels differ.
G8 exported per frame: main() writes masks/NNNN.png (values 0 / 1 / 2) next to frames/NNNN.png, and metrics carry the same counts.
"""
from __future__ import annotations

import hashlib
import json
import os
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

# sha256 of render_tick RGB (uint8 H x W x 3 C-order bytes) at the BASE head 7e6c03e on the synthetic clip of
# test_rv_far_preview (320 x 180 chase, ribbon green, ticks 3 / 4 / 5; memory primed with warm_memory(0, 3)).
BASE_ENH = {
    3: "29eaa546a1fa3b6f1c93bd9e66ace49a6648dcb7cfc60a199a99214dd3f2bece",
    4: "4d6f6410a7a1cc89f4476d49242aab3ac94c3972f6d1dab98f731649b6c5f74b",
    5: "676e50fac72dc76ba58b88108f3c4ab6666098a0c7d811bf67b1f5ca0897dc4a",
}
BASE_LEGACY = {
    3: "8f3e66355bac8ecf66eda850098d86c49c8904de69bc9a3e6b03e7610b17ab51",
    4: "b738650de72405abc53e355ce6ad6d807cf28470f50b9b759f0a62988823f1a3",
    5: "763550f41c268d19bdf532530aa3a0f2bc50721108905b366553ae0e2db8991d",
}
# Real-tick check (box-local data, skipped elsewhere): the base render of one real tick as a PNG, and the clip dir.
REAL_CLIP_ENV = "RV_VALIDMASK_CLIP"
REAL_BASE_PNG_ENV = "RV_VALIDMASK_BASE_PNG"
REAL_TICK_ENV = "RV_VALIDMASK_TICK"


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def test_state_set_and_transitions() -> None:
    from python.viz import rv_valid_mask as V

    # G1 closed set
    assert sorted(V.STATES) == [0, 1, 2] and len(set(V.STATES)) == 3
    assert V.UNKNOWN == 0 and set(V.STATE_NAMES) == set(V.STATES)
    assert set(V.STATE_NAMES.values()) == {"unknown", "memory", "valid"}
    s = V.new_state((7, 9))
    assert s.dtype == np.uint8 and s.shape == (7, 9) and (s == V.UNKNOWN).all(), "nothing observed yet = unknown"

    # G3 transitions: every (current, new) pair on its own pixel; a state never goes down; order independent
    cur_vals = np.array([V.UNKNOWN, V.MEMORY, V.VALID], np.uint8)
    for new in V.STATES:
        st = np.repeat(cur_vals[:, None], 2, axis=1)  # 3 x 2
        V.mark(st, np.ones(st.shape, bool), new)
        for r, cur in enumerate(cur_vals):
            want = max(int(cur), int(new))
            assert (st[r] == want).all(), (int(cur), new, st[r])
    a, b = V.new_state((4, 4)), V.new_state((4, 4))
    m1 = np.zeros((4, 4), bool)
    m1[:, :3] = True
    m2 = np.zeros((4, 4), bool)
    m2[:, 1:] = True
    V.mark(a, m1, V.VALID)
    V.mark(a, m2, V.MEMORY)
    V.mark(b, m2, V.MEMORY)
    V.mark(b, m1, V.VALID)
    assert np.array_equal(a, b), "marking order does not change the result"
    assert (a[:, :3] == V.VALID).all() and (a[:, 3] == V.MEMORY).all()
    # an empty mask changes nothing; mark returns the same array (in place)
    before = a.copy()
    assert V.mark(a, np.zeros((4, 4), bool), V.VALID) is a and np.array_equal(a, before)
    # mark rejects what is not a state / not a bool mask of the right shape
    for bad in (lambda: V.mark(a, m1, 3), lambda: V.mark(a, np.ones((4, 4), np.uint8), V.VALID),
                lambda: V.mark(a, np.ones((3, 4), bool), V.VALID), lambda: V.mark(a.astype(np.int32), m1, V.VALID)):
        try:
            bad()
        except (TypeError, ValueError):
            continue
        raise AssertionError("bad mark input was accepted")


def test_from_layers_total_exclusive_deterministic() -> None:
    from python.viz import rv_valid_mask as V

    rng = np.random.default_rng(7)
    obs = rng.random((40, 50)) < 0.4
    mem = rng.random((40, 50)) < 0.4  # overlaps obs on purpose: valid must win
    s = V.from_layers(obs, mem)
    assert s.dtype == np.uint8 and s.shape == obs.shape
    assert set(np.unique(s)) <= set(V.STATES)
    assert np.array_equal(s == V.VALID, obs)
    assert np.array_equal(s == V.MEMORY, mem & ~obs)
    assert np.array_equal(s == V.UNKNOWN, ~obs & ~mem)
    n = V.counts(s)
    assert n["valid"] + n["memory"] + n["unknown"] == obs.size == n["total"]
    assert abs(n["pct"]["valid"] + n["pct"]["memory"] + n["pct"]["unknown"] - 100.0) < 1e-6
    assert n["valid"] == int(obs.sum()) and n["memory"] == int((mem & ~obs).sum())
    assert V.from_layers(obs, mem).tobytes() == s.tobytes(), "deterministic"
    assert np.array_equal(V.from_layers(obs, None), np.where(obs, V.VALID, V.UNKNOWN).astype(np.uint8)), "no memory layer"
    try:
        V.counts(np.full((2, 2), 5, np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError("a value outside the closed set must be rejected")


def test_overlay_is_pure() -> None:
    from python.viz import rv_valid_mask as V

    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (20, 30, 3), dtype=np.uint8)
    st = rng.integers(0, 3, (20, 30)).astype(np.uint8)
    keep = img.copy()
    out = V.overlay(img, st)
    assert np.array_equal(img, keep), "the input image is never edited"
    assert out is not img and out.dtype == np.uint8 and out.shape == img.shape
    v = st == V.VALID
    assert np.array_equal(out[v], img[v]), "a VALID pixel is never touched"
    for state in (V.MEMORY, V.UNKNOWN):
        sel = st == state
        col = np.asarray(V.OVERLAY_RGB[state], np.float64)
        want = np.clip(np.rint(img[sel].astype(np.float64) * (1.0 - V.OVERLAY_ALPHA) + col * V.OVERLAY_ALPHA), 0, 255)
        assert np.array_equal(out[sel], want.astype(np.uint8)), state
    assert V.OVERLAY_RGB[V.MEMORY] != V.OVERLAY_RGB[V.UNKNOWN]
    assert np.array_equal(V.overlay(img, st, alpha=0.0), img), "alpha 0 is the identity"
    assert V.overlay(img, st).tobytes() == out.tobytes(), "deterministic"


def _synthetic(tmp: Path):
    import test_rv_far_preview as T
    import rv_far_preview as P

    clip = P.Clip(T.build_clip(tmp))
    road = P.road_classes(clip.sem)
    return P, clip, road, P.make_chase(320, 180)


def _run(P, clip, road, chase, ticks, *, enh_on: bool, **kw):
    enh = None
    if enh_on:
        enh = P.make_enhance(clip)
        P.warm_memory(clip, enh, 0, 3, "all", road)
    out = {}
    for k in ticks:
        st: list = []
        img, m = P.render_tick(clip, k, chase, None, "all", road, "green", 10.0, enh=enh, state_out=st, **kw)
        out[k] = (img, m, st[0], None if enh is None else {a: b.copy() for a, b in enh.last.items()})
    return out


def test_render_tick_state_and_rgb_unchanged() -> None:
    from python.viz import rv_valid_mask as V

    tmp = Path(tempfile.mkdtemp())
    try:
        P, clip, road, chase = _synthetic(tmp)
        ticks = (3, 4, 5)
        on = _run(P, clip, road, chase, ticks, enh_on=True)
        leg = _run(P, clip, road, chase, ticks, enh_on=False)
        again = _run(P, clip, road, chase, ticks, enh_on=True)
        for k in ticks:
            img, m, st, L = on[k]
            # G7 RGB equals the base head's output; asking for the mask changed nothing
            assert sha(img) == BASE_ENH[k], ("RGB differs from base 7e6c03e (enhanced)", k)
            assert sha(leg[k][0]) == BASE_LEGACY[k], ("RGB differs from base 7e6c03e (legacy)", k)
            # G1 / G2 / G4 the state against the layer tags render_tick itself produced
            assert st.dtype == np.uint8 and st.shape == (180, 320)
            assert np.array_equal(st == V.VALID, L["observed"]), "VALID = the splat render's observed pixels"
            assert np.array_equal(st == V.MEMORY, L["memory"]), "MEMORY = fill_unobserved's filled pixels"
            for tag in ("hole", "sky", "shadow"):
                assert (st[L[tag]] == V.UNKNOWN).all(), tag + " fill is not an observation"
            assert (st[~(L["observed"] | L["memory"])] == V.UNKNOWN).all()
            n = V.counts(st)
            assert m["state_px"] == {"valid": n["valid"], "memory": n["memory"], "unknown": n["unknown"]}
            assert sum(m["state_px"].values()) == m["px_total"] == 320 * 180
            assert abs(sum(m["state_pct"].values()) - 100.0) < 0.01
            # G5 deterministic across a fresh run
            assert again[k][2].tobytes() == st.tobytes() and sha(again[k][0]) == sha(img)
            # legacy path: no memory layer, so no MEMORY pixel; valid = the splat render
            lst = leg[k][2]
            assert not (lst == V.MEMORY).any() and (lst == V.VALID).any()
            assert leg[k][1]["state_px"]["valid"] == int((lst == V.VALID).sum())
        assert any((on[k][2] == V.MEMORY).any() for k in ticks), "fixture has memory-filled pixels (test would be vacuous)"
        assert any((on[k][2] == V.UNKNOWN).any() for k in ticks)
        # G7 overlay off = nothing differs (state_overlay False is the default); on = only non-VALID pixels differ
        ov = _run(P, clip, road, chase, ticks, enh_on=True, state_overlay=True)
        for k in ticks:
            diff = (ov[k][0] != on[k][0]).any(axis=2)
            assert diff.any(), "the overlay is visible"
            assert not diff[on[k][2] == V.VALID].any(), "overlay never touches a VALID pixel"
            assert np.array_equal(ov[k][2], on[k][2]), "the mask itself does not depend on the overlay"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_export_per_frame() -> None:
    from python.viz import rv_valid_mask as V

    tmp = Path(tempfile.mkdtemp())
    try:
        import test_rv_far_preview as T
        import rv_far_preview as P

        clip_dir = T.build_clip(tmp)
        out = tmp / "out"
        P.main(["--clip", str(clip_dir), "--out", str(out), "--start", "3", "--frames", "3", "--stills", "0,2",
                "--width", "320", "--height", "180", "--memory-warmup", "3", "--target-fps", "1000"])
        frames = sorted((out / "frames").glob("*.png"))
        masks = sorted((out / "masks").glob("*.png"))
        assert len(frames) == len(masks) >= 2 and [f.name for f in frames] == [m.name for m in masks]
        metrics = json.loads((out / "metrics.json").read_text())["frames"]
        assert len(metrics) == len(masks)
        for mp, m in zip(masks, metrics):
            st = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            assert st is not None and st.dtype == np.uint8 and st.shape == (180, 320), "single-channel uint8 index PNG"
            assert set(np.unique(st)) <= set(V.STATES)
            n = V.counts(st)
            assert m["state_px"] == {"valid": n["valid"], "memory": n["memory"], "unknown": n["unknown"]}
        # the overlay flag changes the frames only where the mask is not VALID; the masks are identical
        out2 = tmp / "out2"
        P.main(["--clip", str(clip_dir), "--out", str(out2), "--start", "3", "--frames", "3", "--stills", "0,2",
                "--width", "320", "--height", "180", "--memory-warmup", "3", "--target-fps", "1000", "--state-overlay"])
        for fp, fp2, mp in zip(frames, sorted((out2 / "frames").glob("*.png")), masks):
            a = cv2.imread(str(fp))
            b = cv2.imread(str(fp2))
            st = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
            d = (a != b).any(axis=2)
            assert d.any() and not d[st == V.VALID].any()
            assert cv2.imread(str(out2 / "masks" / mp.name), cv2.IMREAD_UNCHANGED).tobytes() == st.tobytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_sheet_composes() -> None:
    import rv_state_sheet as S
    from python.viz import rv_valid_mask as V

    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (54, 96, 3), dtype=np.uint8)
    st = rng.integers(0, 3, (54, 96)).astype(np.uint8)
    keep = img.copy()
    sheet = S.compose([("plain", img), ("overlay", V.overlay(img, st))], st, "clip t0")
    assert sheet.dtype == np.uint8 and sheet.ndim == 3 and sheet.shape[1] >= 2 * 96
    assert np.array_equal(img, keep)
    lines = S.legend_lines(st)
    n = V.counts(st)
    for name in ("valid", "memory", "unknown"):
        assert any(name in ln and f"{n['pct'][name]:.2f}" in ln for ln in lines), (name, lines)


def test_real_tick_bit_identical_to_base() -> None:
    """Real clip tick through the whole CLI (main), overlay off, vs a PNG the BASE head wrote with the same arguments."""
    clip_dir, base_png = os.environ.get(REAL_CLIP_ENV), os.environ.get(REAL_BASE_PNG_ENV)
    if not clip_dir or not base_png or not Path(clip_dir).is_dir() or not Path(base_png).is_file():
        skip_check("real_tick_bit_identical_to_base", f"set {REAL_CLIP_ENV} / {REAL_BASE_PNG_ENV} / {REAL_TICK_ENV} (box-local clip data)")
        return
    import rv_far_preview as P
    from python.viz import rv_valid_mask as V

    tick = int(os.environ.get(REAL_TICK_ENV, "0"))
    tmp = Path(tempfile.mkdtemp())
    try:
        P.main(["--clip", clip_dir, "--out", str(tmp), "--start", str(tick), "--frames", "1", "--stills", "0", "--far-at-cap"])
        new = cv2.imread(str(tmp / f"still_tick{tick:05d}.png"))
        base = cv2.imread(base_png)
        assert new is not None and base is not None and new.shape == base.shape
        assert np.array_equal(new, base), "real-tick RGB differs from the base render"
        st = cv2.imread(str(tmp / "masks" / "0000.png"), cv2.IMREAD_UNCHANGED)
        assert st.shape == base.shape[:2] and set(np.unique(st)) <= set(V.STATES) and (st == V.VALID).any()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    assert cv2 is not None, "opencv needed"
    test_state_set_and_transitions()
    test_from_layers_total_exclusive_deterministic()
    test_overlay_is_pure()
    test_render_tick_state_and_rgb_unchanged()
    test_export_per_frame()
    test_sheet_composes()
    test_real_tick_bit_identical_to_base()
    print("test_rv_valid_mask: OK")


if __name__ == "__main__":
    main()


def test_driver() -> None:
    main()
