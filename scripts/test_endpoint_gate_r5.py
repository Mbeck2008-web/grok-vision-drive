#!/usr/bin/env python3
"""#297 r5: bar endpoints and world position on the Michael frames, measured in the WORLD frame.

* World offset: the labelled bar's centre sits on its painted stroke's centre (|signed offset along the stroke normal|
  <= 0.3 m) at the decal ids. This is 0.000 by construction on a head that emits the decal's own chord; it fails on a
  head that emits no bars (0a678c0) or that sets a bar back from its paint (the +1 m setback mutant).
* Endpoint gate: both ends within 0.3 m of the approach's OWN two bounding lines and 0 m into any other lane. The own
  approach is the roads-fixture ribbon (tests/fixtures/roads/west_coast_usa.json.gz road_network) of lane scale
  (width <= 9 m) whose middle line passes within 1 m of the bar's middle at >= 70 deg; a ribbon edge counts as painted
  when a solid lane line crosses the bar within 1.2 m of the edge, and then THAT paint is the bounding line. A throat
  flare (width > 9 m) has no lane-scale ribbon: bounding lines are the paint that ends on the bar ends (f1 2268:
  centre 6619, near-edge 6621, named below). The crossing angle is not part of the gate (skewed mouths are fine).
Public API only (PaintedLanes, label_stoplines.label_row); ribbons go in as ``lanes=`` when the head accepts it, so the
same file runs on older heads for the fail-first record.
"""
from __future__ import annotations

import gzip
import inspect
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from python.debug.painted_lanes import PaintedLanes, _catmull_rom  # noqa: E402
import label_stoplines as ls  # noqa: E402
import test_michael_frames_r5 as m  # noqa: E402

END_M = 0.3           # end to its own bounding line
OFFSET_M = 0.3        # bar centre to painted stroke centre, along the approach
LANE_W_M = 9.0        # ribbons wider than this are junction-throat flares, not a lane
SNAP_M = 1.2          # painted line within this of the ribbon edge crossing is that edge's bounding line
OTHER_LANE_M = 0.3    # allowed intrusion into another lane's nominal ribbon (the gate tolerance)
SOLID = {"line_white", "m_line_white", "line_yellow", "m_line_yellow", "line_yellowblack", "line_dashed_short_yellow"}
OWN_LINES = {2268: (6619, 6621)}  # f1 2268: throat flare, no lane-scale ribbon; its centre and near-edge paint (roads 897257.0 / 897259.0)
_ROADS = None


def ribbons() -> list[dict]:
    global _ROADS
    if _ROADS is None:
        raw = json.load(gzip.open(ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz", "rt"))
        out = []
        for k, rn in raw["road_network"].items():
            ed = rn.get("edges") or []
            if len(ed) < 2:
                continue
            out.append({"id": k, "left": [e["left"][:3] for e in ed], "right": [e["right"][:3] for e in ed], "middle": [e["middle"][:3] for e in ed]})
        _ROADS = out
    return _ROADS


def _paint(decals) -> PaintedLanes:
    kw = {"lanes": ribbons()} if "lanes" in inspect.signature(PaintedLanes.__init__).parameters else {}
    return PaintedLanes(decals, **kw)


def _emitted(tag: str):
    """(fixture frame pieces, labeler stop_line bars) through the real labeler with the ribbons supplied."""
    fr, ids, decals, _p, p0, f, r = m._frame(tag)
    out = ls.label_row(_paint(decals), {"t": 0.0, "map": "west_coast_usa", "ego": {"pos": fr["pos"], "dir": fr["dir"]}})
    return fr, ids, decals, [b for b in out["bars"] if b.get("src") == "stop_line"], p0, f, r


def _hit(a, u, p, q):
    d = q - p
    den = u[0] * d[1] - u[1] * d[0]
    if abs(den) < 1e-12:
        return None
    t = ((p[0] - a[0]) * u[1] - (p[1] - a[1]) * u[0]) / den  # along p-q
    if not (0.0 <= t <= 1.0):
        return None
    pt = p + d * t
    return float((pt - a) @ u)


def world_offset(A, B, decal) -> float:
    """Signed longitudinal offset (m) of the bar centre from the decal stroke centre along the stroke normal (the
    approach direction up to sign; the sign is reported by the md, the gate is |offset|)."""
    n = np.asarray([q[:2] for q in decal["nodes"]], dtype=float)
    pa, pb = n[0], n[-1]
    w = (pb - pa) / np.hypot(*(pb - pa))
    nrm = np.asarray([-w[1], w[0]])
    return float((0.5 * (A + B) - 0.5 * (pa + pb)) @ nrm)


def own_ribbon(A, B):
    mid, L = 0.5 * (A + B), float(np.hypot(*(B - A)))
    u = (B - A) / L
    best = None
    for rb in ribbons():
        M = np.asarray([p[:2] for p in rb["middle"]])
        if float(np.min(np.hypot(*(M - mid).T))) > 8.0:
            continue
        d = m._poly_dist(mid, M)
        j = int(np.argmin(np.hypot(*(M - mid).T)))
        dv = M[min(len(M) - 1, j + 1)] - M[max(0, j - 1)]
        dv = dv / max(float(np.hypot(*dv)), 1e-9)
        ang = math.degrees(math.acos(min(1.0, abs(float(dv @ u)))))
        Lp, Rp = np.asarray([p[:2] for p in rb["left"]]), np.asarray([p[:2] for p in rb["right"]])
        width = float(np.hypot(*(Lp[j] - Rp[j])))
        if d <= 1.0 and ang >= 70.0 and width <= LANE_W_M and (best is None or d < best[0]):
            best = (d, rb, Lp, Rp)
    return best


def _bound(edge, A, u, L, decals, ids, skip):
    """(edge crossing s, painted bounding polyline snapped to it or None)."""
    hits = [h for p, q in zip(edge[:-1], edge[1:]) if (h := _hit(A, u, p, q)) is not None and -3.0 <= h <= L + 3.0]
    if not hits:
        return None, None
    s_e = min(hits, key=lambda h: min(abs(h), abs(h - L)))
    best = None
    for k, d in zip(ids, decals):
        if str(d.get("material") or "").lower() not in SOLID or k == skip:
            continue
        pp = _catmull_rom(d["nodes"])[:, :2]
        for p, q in zip(pp[:-1], pp[1:]):
            h = _hit(A, u, p, q)
            if h is not None and abs(h - s_e) <= SNAP_M and (best is None or abs(h - s_e) < best[0]):
                best = (abs(h - s_e), k, pp)
    return s_e, (best[1:] if best else None)


def gate_bar(A, B, decals, ids, gid):
    """Endpoint gate for one bar: dict(ribbon, lines, dA, dB) or dict(ribbon=None) when it has no lane-scale ribbon."""
    L = float(np.hypot(*(B - A)))
    u = (B - A) / L
    ro = own_ribbon(A, B)
    if ro is None:
        if gid in OWN_LINES:
            polys = {k: _catmull_rom(decals[ids.index(k)]["nodes"])[:, :2] for k in OWN_LINES[gid]}
            dA = min((m._poly_dist(A, p), k) for k, p in polys.items())
            dB = min((m._poly_dist(B, p), k) for k, p in polys.items())
            return {"ribbon": None, "A": dA, "B": dB}
        return {"ribbon": None}
    _, rb, Lp, Rp = ro
    edges = {}
    for nm, poly in (("left", Lp), ("right", Rp)):
        s_e, snap = _bound(poly, A, u, L, decals, ids, gid)
        edges[nm] = (snap[0] if snap else None, snap[1] if snap else poly, poly)
    res = {"ribbon": rb["id"]}
    for end, P in (("A", A), ("B", B)):
        nm = min(edges, key=lambda e: m._poly_dist(P, edges[e][1]))
        res[end] = (m._poly_dist(P, edges[nm][1]), edges[nm][0] if edges[nm][0] is not None else f"ribbon-{nm}")
    # 0 m into another lane: sampled points of the bar inside any other lane-scale ribbon
    worst = 0.0
    for rb2 in ribbons():
        if rb2["id"] == rb["id"]:
            continue
        Lq, Rq = np.asarray([p[:2] for p in rb2["left"]]), np.asarray([p[:2] for p in rb2["right"]])
        if min(float(np.min(np.hypot(*(Lq - A).T))), float(np.min(np.hypot(*(Lq - B).T)))) > 40.0:
            continue
        for s in np.arange(0.0, L + 1e-9, 0.05):
            P = A + u * s
            for i in range(len(Lq) - 1):
                if m._inside(P, np.asarray([Lq[i], Lq[i + 1], Rq[i + 1], Rq[i]])):
                    ins = min(m._poly_dist(P, Lq), m._poly_dist(P, Rq))
                    worst = max(worst, ins)
                    break
    res["other_lane_m"] = worst
    return res


def _check_bars(tag: str, bars, decals, ids, p0, f, r) -> list[tuple]:
    rows = []
    for b in bars:
        A, B = m._world(b, p0, f, r)
        st = m._painted_stroke(A, B, decals, ids)
        assert st is not None, (tag, "bar on no stop paint", b)
        gid = st[0]
        off = world_offset(A, B, decals[ids.index(gid)])
        assert abs(off) <= OFFSET_M, (tag, f"bar {gid} centre {off:+.3f} m from its paint centre")
        g = gate_bar(A, B, decals, ids, gid)
        if g["ribbon"] is not None:
            for end in ("A", "B"):
                assert g[end][0] <= END_M, (tag, f"bar {gid} end {end} {g[end][0]:.3f} m from its own bounding line {g[end][1]} (ribbon {g['ribbon']})")
            assert g["other_lane_m"] <= OTHER_LANE_M, (tag, f"bar {gid} {g['other_lane_m']:.3f} m into another lane")
        elif "A" in g:
            for end in ("A", "B"):
                assert g[end][0] <= END_M, (tag, f"bar {gid} end {end} {g[end][0]:.3f} m from own line {g[end][1]}")
        m._not_past_centre(tag, A, B, decals, ids)
        rows.append((gid, off, g))
    return rows


def check_f1_kept_bars_at_decal_ids() -> None:
    """f1 clip003 f204: the labeler keeps bars 2268 and 6622 at their decal ids, each on its paint centre. 6670 is
    on hold: not asserted kept or dropped; if it is emitted it must pass the endpoint gate (below)."""
    fr, ids, decals, bars, p0, f, r = _emitted("f1")
    got = {m._painted_stroke(*m._world(b, p0, f, r), decals, ids)[0]: b for b in bars}
    assert {2268, 6622} <= set(got), ("f1 kept bars missing", sorted(got))
    for gid in (2268, 6622):
        A, B = m._world(got[gid], p0, f, r)
        off = world_offset(A, B, decals[ids.index(gid)])
        assert abs(off) <= OFFSET_M, (gid, off)
    print(f"  f1 kept bars: 2268 and 6622 emitted at their decal ids (emitted: {sorted(got)}), centre offsets {[round(world_offset(*m._world(got[g], p0, f, r), decals[ids.index(g)]), 3) for g in (2268, 6622)]} m")


def check_endpoint_gate_f1() -> None:
    """f1: every emitted bar passes the endpoint gate against its OWN bounding lines (6670, if emitted, included)."""
    fr, ids, decals, bars, p0, f, r = _emitted("f1")
    assert bars, ("f1 no bars emitted: the endpoint gate has nothing to judge",)
    rows = _check_bars("f1", bars, decals, ids, p0, f, r)
    print("  f1 endpoint gate: " + "; ".join(f"{gid}: " + (f"ribbon {g['ribbon']} A {g['A'][0]:.3f} ({g['A'][1]}) B {g['B'][0]:.3f} ({g['B'][1]}) other-lane {g['other_lane_m']:.3f}" if g['ribbon'] else (f"own lines {OWN_LINES.get(gid)} A {g['A'][0]:.3f} ({g['A'][1]}) B {g['B'][0]:.3f} ({g['B'][1]})" if 'A' in g else 'no lane-scale ribbon')) for gid, _, g in rows))


def check_world_offset_and_gate_michael_frames() -> None:
    """f2-f6: every emitted bar sits on its paint centre (|offset| <= 0.3 m); bars with a lane-scale own ribbon pass
    the endpoint gate; no bar runs past a centre line."""
    n = 0
    for tag in ("f2", "f3", "f4", "f5", "f6"):
        fr, ids, decals, bars, p0, f, r = _emitted(tag)
        assert bars, (tag, "no bars emitted")
        n += len(_check_bars(tag, bars, decals, ids, p0, f, r))
    print(f"  f2-f6: {n} bars on their paint centre, ribbon-bars pass the endpoint gate")


def main() -> int:
    check_f1_kept_bars_at_decal_ids()
    check_endpoint_gate_f1()
    check_world_offset_and_gate_michael_frames()
    print("test_endpoint_gate_r5: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
