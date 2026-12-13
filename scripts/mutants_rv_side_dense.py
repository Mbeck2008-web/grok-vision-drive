#!/usr/bin/env python3
"""Hand-rolled mutation pass over python/viz/rv_side_densify.py (Breaker, gvd/rv-side-depth-dense).

Each mutant is one textual change (must match exactly once). The mutated module is exec'd in-process and run against
scripts/test_rv_side_dense.py's checks (D1 metric, D2 seeded properties + edge cases, D3 RGB). Killed = any check raises.
Survivors are listed as survivors; none is called equivalent. Usage: python scripts/mutants_rv_side_dense.py
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import test_rv_side_dense as T  # noqa: E402

SRC = (ROOT / "python" / "viz" / "rv_side_densify.py").read_text()
MUTANTS = [
    ("(lo >= 0)", "(lo > 0)"),
    ("(hi < w)", "(hi <= w)"),
    ("ok &= gap <= max_gap", "ok &= gap < max_gap"),
    ("gap = hi - lo - 1", "gap = hi - lo"),
    ("np.abs(a - b) <= lim", "np.abs(a - b) < lim"),
    ("edge_rel * (gap + 1)", "edge_rel * gap"),
    ("np.minimum(edge_rel * (gap + 1), edge_max)", "(edge_rel * (gap + 1))"),
    ("* np.minimum(a, b)", "* np.maximum(a, b)"),
    ("t = (idx - lo) / np.maximum(hi - lo, 1)", "t = 0.5 + 0 * idx"),
    ("val = 1.0 / ((1.0 - t) / a + t / b)", "val = (1.0 - t) * a + t * b"),
    ("ok &= np.isfinite(val) & (val > 0)", "ok &= True"),
    ("use_col = cg < rg", "use_col = cg <= rg"),
    ("filled = ~valid & fm & (gap <= g)", "filled = ~valid & (gap <= g)"),
    ("filled = ~valid & fm & (gap <= g)", "filled = fm & (gap <= g)"),
    ("valid = np.isfinite(d) & (d > 0)", "valid = np.isfinite(d)"),
    ("valid = np.isfinite(d) & (d > 0)", "valid = np.isfinite(d) & (d >= 0)"),
    ("if d.ndim != 2:", "if False:"),
    ("if fm.shape != d.shape:", "if False:"),
    ("if d.size == 0:", "if False:"),
    ("    out = d.copy()", "    out = d"),
    ("np.minimum.accumulate(np.where(valid, idx, w)[:, ::-1], axis=1)[:, ::-1]", "np.minimum.accumulate(np.where(valid, idx, w), axis=1)"),
    ("np.maximum.accumulate(np.where(valid, idx, -1), axis=1)", "np.where(valid, idx, -1)"),
    ("cv, cg = cv.T, cg.T", "cv, cg = cv, cg"),
    ("val = np.where(use_col, cv, rv)", "val = rv"),
    ("gap = np.minimum(rg, cg)", "gap = rg"),
    ("DENSE_MAX_GAP_PX: int = 4", "DENSE_MAX_GAP_PX: int = 5"),
    ("DENSE_EDGE_REL: float = 0.15", "DENSE_EDGE_REL: float = 0.3"),
    ("DENSE_EDGE_MAX_REL: float = 0.35", "DENSE_EDGE_MAX_REL: float = 1.0"),
    ("if int(max_gap_px) < 0:", "if False:"),
    ("rv, rg = _row_fill(d, valid, g, float(edge_rel), float(edge_max_rel))", "rv, rg = np.full(d.shape, np.nan), np.full(d.shape, g + 1)"),
    ("out[filled] = val[filled].astype(np.float32)", "out[filled] = np.float32(1.0)"),
    ("np.take_along_axis(d, hic, axis=1)", "np.take_along_axis(d, loc, axis=1)"),
]


def run_checks(M) -> None:
    T.check_props(M, n=150)
    T.check_rgb(M)
    T.check_extra(M) if hasattr(T, "check_extra") else None
    m, _ = T.side_metric(densify=M.densify_depth)
    b, a, n = m["before"], m["after"], m["gt_observed_px"]
    assert a["hole_px"] <= T.HOLE_RATIO_MAX * b["hole_px"] and a["hole_px"] <= T.HOLE_FRAC_MAX * n
    assert a["bleed_px"] <= b["bleed_px"] and a["spurious_px"] <= b["spurious_px"]


def main() -> None:
    import contextlib
    import io
    killed, surv = 0, []
    for k, (old, new) in enumerate(MUTANTS):
        assert SRC.count(old) >= 1, f"mutant {k}: pattern not found: {old!r}"
        src = SRC.replace(old, new, 1)
        M = types.ModuleType(f"mut{k}")
        try:
            exec(compile(src, f"mut{k}", "exec"), M.__dict__)
            with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
                run_checks(M)
        except Exception as e:  # noqa: BLE001
            killed += 1
            print(f"KILLED  m{k:02d} {old!r} -> {new!r}: {type(e).__name__}: {str(e).splitlines()[0][:90] if str(e) else ''}")
        else:
            surv.append(k)
            print(f"SURVIVED m{k:02d} {old!r} -> {new!r}")
    print(f"mutants: killed {killed}/{len(MUTANTS)}, survived {len(surv)} {surv}")


if __name__ == "__main__":
    main()
