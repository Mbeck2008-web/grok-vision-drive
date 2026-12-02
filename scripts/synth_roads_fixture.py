"""Test helper: a roads dir for a synthetic map, so the stop-line CLI (which fails closed without lane ribbons) can run
on the synthetic straight-road scenes. One ribbon along +y, middle on x = 0, edges at x = -half / +half (the scenes'
painted lane lines), the shape of ``road_network`` in a real roads dump (tests/fixtures/roads/<map>.json.gz)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path


def ribbon(rid: str, middle: list[tuple[float, float]], half: float, z: float = 0.0) -> dict:
    """A road_network entry: straight-segment ribbon of width 2*half around ``middle`` (xy points)."""
    edges = []
    for k, (x, y) in enumerate(middle):
        p, q = middle[max(0, k - 1)], middle[min(len(middle) - 1, k + 1)]
        dx, dy = q[0] - p[0], q[1] - p[1]
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        lx, ly = -dy / n * half, dx / n * half
        edges.append({"left": [x + lx, y + ly, z], "middle": [x, y, z], "right": [x - lx, y - ly, z]})
    return {"edges": edges, "width": 2.0 * half, "oneWay": "0"}


def write_roads(dest: Path | str, *, map_name: str = "synth", half: float = 1.75, network: dict | None = None) -> Path:
    """Write ``<dest>/roads/<map_name>.json.gz``; return the roads dir. Default network: the straight synthetic road."""
    roads = Path(dest) / "roads"
    roads.mkdir(parents=True, exist_ok=True)
    if network is None:
        network = {"synth_road": ribbon("synth_road", [(0.0, float(y)) for y in range(-20, 101, 10)], half)}
    with gzip.open(roads / f"{map_name}.json.gz", "wt", encoding="utf-8") as fh:
        json.dump({"map": map_name, "road_network": network, "roads": {}}, fh)
    return roads
