#!/usr/bin/env python3
"""``cam_strip.photometric_jitter`` on uint8 frames: identity params are the identity, uint8 is 0..255.

Main truncates the float result to uint8, so identity params (brightness 0, contrast 1, gamma 1)
change most levels (x.5 / float32 rounding leaves the value just under the integer), and the
scale 0..255 vs 0..1 was guessed from ``max() > 1.5``, so a near-black uint8 frame (max <= 1) was
read as a [0, 1] float frame and its brightness jitter was ~255 times too small.

Pinned here: edge values 0 and 255, x.5 rounding cases (exact ties: half-to-even), the jitter ranges (seeded), near-black uint8 frames, float frames
unchanged, and a derandomized hypothesis property (dtype, range, equals rint of the float result,
monotone in the grey level). Hypothesis is a dev-only dep; skipped visibly when it is missing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import skip_check  # noqa: E402
from python.train.cam_strip import photometric_jitter  # noqa: E402

try:
    from hypothesis import HealthCheck, given, settings
    from hypothesis import strategies as st
except ImportError:  # dev-only dep
    given = None


class _FixedRng:
    """Returns the given values in order for the three uniform() calls: brightness, contrast, gamma."""

    def __init__(self, vals):
        self.vals = list(vals)

    def uniform(self, a, b):
        return self.vals.pop(0)


IDENTITY = (0.0, 1.0, 1.0)


def _float_result(img: np.ndarray, b: float, c: float, g: float) -> np.ndarray:
    """Independent reference: the same float pipeline as photometric_jitter, with uint8 read as 0..255."""
    src = np.asarray(img)
    scale = 255.0 if src.dtype == np.uint8 or float(src.max()) > 1.5 else 1.0
    values = src.astype(np.float32) / scale
    values = values + float(b)
    values = (values - 0.5) * float(c) + 0.5
    values = np.clip(values, 0.0, 1.0) ** float(g)
    return np.clip(values * scale, 0.0, scale)


def check_identity_on_uint8_ramp() -> None:
    img = np.arange(256, dtype=np.uint8).reshape(16, 16, 1)
    out = photometric_jitter(img, _FixedRng(IDENTITY))
    diff = out.astype(int) - img.astype(int)
    bad = np.flatnonzero(diff)
    assert bad.size == 0, (f"brightness=0 contrast=1 gamma=1 changed {bad.size}/256 values, e.g. "
                           f"{img.ravel()[bad[:5]].tolist()} -> {out.ravel()[bad[:5]].tolist()}; mean shift {diff.mean():.3f} DN")


def check_edge_values_0_255() -> None:
    for v in (0, 255):
        img = np.full((2, 2, 3), v, np.uint8)
        out = photometric_jitter(img, _FixedRng(IDENTITY))
        assert int(out.min()) == int(out.max()) == v, f"identity params: constant frame {v} -> {out.ravel().tolist()}"
    # a frame whose max is 0 or 1 is still a 0..255 uint8 frame
    black = np.zeros((2, 2, 3), np.uint8)
    got = int(photometric_jitter(black, _FixedRng([0.08, 1.0, 1.0])).max())
    assert got >= 20, f"all-black uint8 frame, brightness +0.08 -> out max={got} (expected ~20 DN)"


def check_half_rounding_cases() -> None:
    img = np.full((2, 2, 1), 100, np.uint8)
    up = photometric_jitter(img, _FixedRng([0.55 / 255.0, 1.0, 1.0]))  # +0.55 DN: nearest 101
    down = photometric_jitter(img, _FixedRng([0.45 / 255.0, 1.0, 1.0]))  # +0.45 DN: nearest 100
    assert int(up.min()) == int(up.max()) == 101 and int(down.min()) == int(down.max()) == 100, (up.ravel(), down.ravel())
    # Exact .5 ties round half-to-even (np.rint), not half-up. Each case: (grey level, brightness, float result, expected).
    # The float result is an exact float32 tie (asserted first), so only the tie mode decides the output.
    for level, b, tie, want in ((100, -19.5 / 255.0, 80.5, 80), (101, -19.5 / 255.0, 81.5, 82),
                                (102, -19.5 / 255.0, 82.5, 82), (103, -19.5 / 255.0, 83.5, 84)):
        img = np.full((2, 2, 1), level, np.uint8)
        ref = _float_result(img, b, 1.0, 1.0)
        assert float(ref.min()) == float(ref.max()) == tie, (level, b, ref.ravel().tolist())  # guard: really a tie
        got = photometric_jitter(img, _FixedRng([b, 1.0, 1.0]))
        assert int(got.min()) == int(got.max()) == want, f"tie {tie} -> {got.ravel().tolist()}, half-to-even wants {want}"
    # The truncation bias: at identity params main loses up to ~1 DN on many levels (checked by the ramp test).


def check_near_black_uint8_is_0_255() -> None:
    img = np.ones((4, 4, 3), np.uint8)  # max == 1: main reads it as a [0, 1] float frame
    out = photometric_jitter(img, _FixedRng([0.08, 1.0, 1.0]))
    assert out.dtype == np.uint8 and int(out.max()) >= 20, int(out.max())  # +0.08 of 255 is ~20 DN


def check_float_frames_unchanged() -> None:
    f = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8, 1)
    assert np.allclose(photometric_jitter(f, _FixedRng(IDENTITY)), f, atol=1e-6)
    f = (np.arange(64, dtype=np.float32) * 4.0).reshape(8, 8, 1)  # a float frame in 0..252
    assert np.allclose(photometric_jitter(f, _FixedRng(IDENTITY)), f, atol=1e-3)
    f = np.full((2, 2, 1), 2.0, np.float32)  # max 2.0 > 1.5: a 0..255 float frame
    assert float(photometric_jitter(f, _FixedRng([0.08, 1.0, 1.0])).max()) > 20.0
    g = np.full((2, 2, 1), 1.0, np.float32)  # max 1.0 <= 1.5: a [0, 1] float frame, clipped
    assert float(photometric_jitter(g, _FixedRng([0.08, 1.0, 1.0])).max()) <= 1.0


def check_shape_dtype_range() -> None:
    rng = np.random.RandomState(0)
    for dt in (np.uint8, np.float32):
        img = (rng.rand(12, 16, 3) * (255 if dt == np.uint8 else 1)).astype(dt)
        out = photometric_jitter(img, np.random.RandomState(1))
        assert out.shape == img.shape and out.dtype == img.dtype
        assert out.min() >= 0 and out.max() <= (255 if dt == np.uint8 else 1)


class _RecordingRng:
    """Wraps a seeded RandomState and records every uniform() draw, in call order."""

    def __init__(self, seed):
        self.rs = np.random.RandomState(seed)
        self.draws = []

    def uniform(self, a, b):
        v = self.rs.uniform(a, b)
        self.draws.append(float(v))
        return v


def check_jitter_ranges_seeded() -> None:
    """Brightness offset stays in [-0.08, 0.08], contrast in [0.85, 1.15], gamma in [0.8, 1.2], over 2000 seeds.

    Pinned two ways: the recorded draws (and that they span most of the range, so a narrowed range also fails),
    and the output on a mid-grey frame, which must stay inside the band the documented ranges allow
    (corners of brightness x contrast x gamma through the reference pipeline). A doubled brightness range moves
    mid-grey about +-41 DN instead of +-20 DN and fails the band without reading the rng.
    """
    grey = np.full((2, 2, 1), 128, np.uint8)
    corners = [np.rint(_float_result(grey, b, c, g)).ravel()[0]
               for b in (-0.08, 0.08) for c in (0.85, 1.15) for g in (0.8, 1.2)]
    lo, hi = int(min(corners)), int(max(corners))
    bs, cs, gs = [], [], []
    for seed in range(2000):
        rng = _RecordingRng(seed)
        out = photometric_jitter(grey, rng)
        assert len(rng.draws) == 3, rng.draws
        b, c, g = rng.draws
        bs.append(b); cs.append(c); gs.append(g)
        assert -0.08 <= b <= 0.08 and 0.85 <= c <= 1.15 and 0.8 <= g <= 1.2, (seed, b, c, g)
        assert lo <= int(out.min()) and int(out.max()) <= hi, f"seed {seed}: mid-grey -> {int(out.min())}..{int(out.max())}, allowed {lo}..{hi}"
    assert min(bs) < -0.075 and max(bs) > 0.075, (min(bs), max(bs))
    assert min(cs) < 0.86 and max(cs) > 1.14 and min(gs) < 0.81 and max(gs) > 1.19


def check_uint8_property() -> None:
    if given is None:
        skip_check("uint8_property", "hypothesis not installed (dev-only dep; CI installs it)")
        return
    SET = settings(max_examples=300, deadline=None, derandomize=True, database=None,
                   suppress_health_check=[HealthCheck.too_slow])

    @SET
    @given(st.lists(st.integers(0, 255), min_size=1, max_size=64),
           st.floats(-0.08, 0.08), st.floats(0.85, 1.15), st.floats(0.8, 1.2))
    def prop(vals, b, c, g):
        img = np.asarray(vals, dtype=np.uint8).reshape(1, -1, 1)
        out = photometric_jitter(img, _FixedRng([b, c, g]))
        assert out.dtype == np.uint8 and out.shape == img.shape
        assert int(out.min()) >= 0 and int(out.max()) <= 255
        want = np.rint(_float_result(img, b, c, g)).astype(np.uint8)
        assert np.array_equal(out, want), (vals, b, c, g, out.ravel().tolist(), want.ravel().tolist())
        # monotone in the grey level
        ramp = np.arange(256, dtype=np.uint8).reshape(1, 256, 1)
        r = photometric_jitter(ramp, _FixedRng([b, c, g])).ravel().astype(int)
        assert (np.diff(r) >= 0).all()

    prop()


CHECKS = [check_identity_on_uint8_ramp, check_edge_values_0_255, check_half_rounding_cases, check_near_black_uint8_is_0_255,
          check_float_frames_unchanged, check_shape_dtype_range, check_jitter_ranges_seeded, check_uint8_property]


def main() -> None:
    for fn in CHECKS:
        fn()
        print(f"ok {fn.__name__}", flush=True)
    print("test_photometric_jitter: OK")


if __name__ == "__main__":
    main()
