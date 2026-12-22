#!/usr/bin/env python3
"""Offline checks for the tunnel-fade measurement (scripts/rv_tunnel_fade.py), a few seconds, CPU only.

Default mode (what the offline suite runs): the CHECK itself on the synthetic tunnel, using controls built from the no-fade render.
  fail-first   the opaque no-fade control FAILS (a) (rc = 1); walls / sky are untouched so (b), (c) pass
  ideal fade   0.05 N + 0.95 B inside the cone passes (a), (b), (c) (rc = 0)
  delete       a render with the whole ceiling removed passes (a)-(c); informational (d) shows it (share ~ 0)
  walls dimmed (b) fails; sky removed (c) fails
  scene        every gated target has >= A_MIN_PIXELS ceiling pixels in its cone in the no-fade render; the scene is deterministic
It does NOT assert anything about #344's own fade: that is the explicit mode below, which FAILS on #344 9444f4a by design.

``--gate`` (explicit manual mode, NOT run by the suite): runs the check on this checkout's own ``render_far(fade=True)`` and exits 1
if any of (a) / (b) / (c) fails. Prints the per-check numbers.

    python scripts/test_rv_tunnel_fade.py --gate
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import rv_tunnel_fade as T  # noqa: E402


def _digest(ticks) -> str:
    h = hashlib.sha256()
    for tk in ticks:
        h.update(tk["rgb"].tobytes() + tk["depth"].tobytes() + tk["cls"].tobytes())
    return h.hexdigest()[:16]


def run_controls() -> None:
    ticks = T.build_ticks()
    assert _digest(ticks) == _digest(T.build_ticks()), "the synthetic tunnel is not deterministic"
    V = T.make_variants(ticks)
    M = {name: T.measure(V["N"], V["B"], V["NW"], V["NS"], T.control(V, name)) for name in ("nofade", "ideal", "delete", "darkwalls", "nosky")}

    n = M["nofade"]
    assert not n["ok"] and not n["a"]["ok"], "fail-first: the opaque no-fade control must FAIL the fade check"
    assert all(r["pass_rate"] == 0.0 for r in n["a"]["per_target"]), n["a"]
    assert n["b"]["ok"] and n["c"]["ok"], "the no-fade control leaves walls and sky untouched"
    assert all(r["px"] >= T.A_MIN_PIXELS for r in n["a"]["per_target"]), "the scene must exercise every gated target"
    assert n["b"]["px"] >= T.WALL_MIN_PIXELS and n["c"]["px"] >= T.SKY_MIN_PIXELS

    i = M["ideal"]
    assert i["ok"] and i["a"]["ok"] and i["b"]["ok"] and i["c"]["ok"], "an ideal fade passes all three"
    d = M["delete"]
    assert d["ok"], "deleting the ceiling passes (a)-(c) (the pre-registered checks cannot tell it from a fade)"
    assert d["d_info"]["share_alpha_ge_0p9"] < 0.05 and n["d_info"]["share_alpha_ge_0p9"] > 0.95, "(d) info tells delete from keep"
    w = M["darkwalls"]
    assert not w["b"]["ok"] and w["b"]["pass_rate"] < 0.1, "dimmed walls fail (b)"
    s = M["nosky"]
    assert not s["c"]["ok"] and s["c"]["pass_rate"] < 0.1, "removed sky fails (c)"
    assert s["b"]["ok"], "removing the sky leaves the walls unchanged"
    print("test_rv_tunnel_fade: controls OK "
          f"(no-fade a/b/c = {n['a']['ok']}/{n['b']['ok']}/{n['c']['ok']}, ideal = {i['ok']}, delete = {d['ok']}, dim walls b = {w['b']['ok']}, no sky c = {s['c']['ok']})")


def run_gate() -> int:
    return T.main(["--variant", "head"])


if __name__ == "__main__":
    if "--gate" in sys.argv[1:]:
        raise SystemExit(run_gate())
    run_controls()
    print("test_rv_tunnel_fade: the #344 gate did NOT run (explicit mode: python scripts/test_rv_tunnel_fade.py --gate)")
