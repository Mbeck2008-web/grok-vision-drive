"""Universal Drop-a-Pin Destination Router for any BeamNG map or custom mod-map.

Dynamically ingests any map's road network (BeamNG ``BeamNG road-network API`` /
``tests/fixtures/roads/*.json.gz`` payloads, explicit custom mod-map JSON graphs,
or ``route_intent`` level fixtures) with zero hardcoded map names.

Provides:
  - ``NavGraph``: validated directed road graph with spatial junction linking;
  - ``PinRouter``: vectorized point-to-edge snapping + A* shortest-path routing
    supporting one-way/two-way edges, loops, and ``time`` / ``length`` weights;
  - ``RouteTracker``: live ego polyline projection, remaining distance,
    ``python/sensors/route_intent.py``-compatible next-turn intent, arrival
    detection, and automatic off-route re-routing;
  - ``BeamNGNavGraphAdapter``: strict default-OFF live adapter hook (never
    imports ``beamngpy``).

Pure stdlib + NumPy (torch-free, 0 VRAM, Windows-safe, zero safety-path edits).
"""
from __future__ import annotations

import gzip
import heapq
import json
import math
import sys
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from python.sensors.route_intent import classify_turn, result_message

try:
    import resource as _resource
except ImportError:  # Windows (Desktop-IQU45)
    _resource = None  # type: ignore[assignment]

_EPS_LEN = 1e-6


class PinRouterError(ValueError):
    """Raised on invalid graphs, malformed coordinates/configs, or unreachable pins."""


def _current_rss_mb() -> float:
    """Return current process peak RSS in MiB (Linux, macOS, and Windows)."""
    if _resource is not None:
        ru = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(ru) / (1024.0 * 1024.0)
        return float(ru) / 1024.0
    if sys.platform == "win32":
        try:
            import ctypes

            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if fn is None:
                fn = ctypes.windll.psapi.GetProcessMemoryInfo
            if fn(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def _check_finite_float(val: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(val, bool):
        raise PinRouterError(f"{name} must be a finite number, got bool {val}")
    try:
        f = float(val)
    except (TypeError, ValueError) as exc:
        raise PinRouterError(f"{name} must be numeric, got {val!r}") from exc
    if not math.isfinite(f):
        raise PinRouterError(f"{name} must be finite, got {val!r}")
    if allow_zero:
        if f < 0.0:
            raise PinRouterError(f"{name} must be >= 0, got {f}")
    else:
        if f <= 0.0:
            raise PinRouterError(f"{name} must be > 0, got {f}")
    return f


def _check_xy(xy: Any, name: str) -> tuple[float, float]:
    if not isinstance(xy, (tuple, list, np.ndarray)) or len(xy) < 2:
        raise PinRouterError(f"{name} must be an (x, y) pair, got {xy!r}")
    x_raw, y_raw = xy[0], xy[1]
    if isinstance(x_raw, bool) or isinstance(y_raw, bool):
        raise PinRouterError(f"{name} coordinates must not be bool: {xy!r}")
    try:
        x, y = float(x_raw), float(y_raw)
    except (TypeError, ValueError) as exc:
        raise PinRouterError(f"{name} coordinates must be numeric: {xy!r}") from exc
    if not (math.isfinite(x) and math.isfinite(y)):
        raise PinRouterError(f"{name} coordinates must be finite: ({x}, {y})")
    return (x, y)


def _as_flag(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in {"1", "true", "yes", "on"}
    return False


@dataclass(frozen=True)
class PinRouterConfig:
    """Configuration for Universal Drop-a-Pin routing and live tracking."""

    enabled: bool = False
    junction_radius_m: float = 6.0
    min_drivability: float = 0.01
    off_road_warn_m: float = 15.0
    max_snap_dist_m: float | None = None
    off_route_threshold_m: float = 18.0
    arrival_radius_m: float = 10.0
    default_speed_mps: float = 15.0
    weight_mode: str = "time"
    lookahead_m: float = 80.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise PinRouterError(f"enabled must be bool, got {type(self.enabled).__name__}")
        _check_finite_float(self.junction_radius_m, "junction_radius_m", allow_zero=True)
        _check_finite_float(self.min_drivability, "min_drivability", allow_zero=True)
        _check_finite_float(self.off_road_warn_m, "off_road_warn_m", allow_zero=True)
        if self.max_snap_dist_m is not None:
            _check_finite_float(self.max_snap_dist_m, "max_snap_dist_m", allow_zero=False)
        _check_finite_float(self.off_route_threshold_m, "off_route_threshold_m", allow_zero=False)
        _check_finite_float(self.arrival_radius_m, "arrival_radius_m", allow_zero=False)
        _check_finite_float(self.default_speed_mps, "default_speed_mps", allow_zero=False)
        _check_finite_float(self.lookahead_m, "lookahead_m", allow_zero=False)
        if self.weight_mode not in {"time", "length"}:
            raise PinRouterError(f"weight_mode must be 'time' or 'length', got {self.weight_mode!r}")


@dataclass(frozen=True)
class NavEdge:
    """One navigable road segment between two graph nodes."""

    src: str
    dst: str
    length_m: float
    speed_limit_mps: float
    oneway: bool
    road_id: str = ""
    drivability: float = 1.0


@dataclass(frozen=True)
class SnapResult:
    """Projection of an arbitrary (x, y) point onto the nearest navigable road edge."""

    query_xy: tuple[float, float]
    snapped_xy: tuple[float, float]
    edge_index: int
    edge_src: str
    edge_dst: str
    edge_t: float
    nearest_node: str
    snap_dist_m: float
    is_off_road: bool
    road_id: str


@dataclass(frozen=True)
class RoutePlan:
    """Computed shortest-path route from snapped ego origin to snapped pin destination."""

    node_ids: tuple[str, ...]
    polyline_xy: np.ndarray
    cum_dist_m: np.ndarray
    total_length_m: float
    estimated_time_s: float
    origin_snap: SnapResult
    dest_snap: SnapResult
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class RouteProgress:
    """Live per-tick route tracking result with route_intent.py compatible turn intent."""

    ego_xy: tuple[float, float]
    projected_xy: tuple[float, float]
    lateral_error_m: float
    traveled_m: float
    remaining_m: float
    arrived: bool
    off_route: bool
    rerouted: bool
    reroute_count: int
    intent: dict[str, Any]


class NavGraph:
    """Validated road network graph with fast vectorized edge geometry & adjacency."""

    def __init__(self, nodes: Mapping[str, tuple[float, float]], edges: Sequence[NavEdge]) -> None:
        if not nodes:
            raise PinRouterError("graph must contain at least one node")
        if not edges:
            raise PinRouterError("graph must contain at least one edge")

        clean_nodes: dict[str, tuple[float, float]] = {}
        for nid, xy in nodes.items():
            key = str(nid)
            clean_nodes[key] = _check_xy(xy, f"node[{key}]")

        seen_directed: set[tuple[str, str]] = set()
        clean_edges: list[NavEdge] = []
        adj: dict[str, list[tuple[str, float, float, int]]] = {n: [] for n in clean_nodes}
        undirected_neighbors: dict[str, set[str]] = {n: set() for n in clean_nodes}

        for idx, e in enumerate(edges):
            if e.src not in clean_nodes or e.dst not in clean_nodes:
                raise PinRouterError(f"edge ({e.src!r} -> {e.dst!r}) references unknown node")
            if e.src == e.dst:
                raise PinRouterError(f"self-loop edge on node {e.src!r} is not allowed")
            ax, ay = clean_nodes[e.src]
            bx, by = clean_nodes[e.dst]
            length = math.hypot(bx - ax, by - ay)
            if not math.isfinite(length) or length <= _EPS_LEN:
                raise PinRouterError(f"zero-length edge ({e.src!r} -> {e.dst!r}): length={length}")
            spd = _check_finite_float(e.speed_limit_mps, f"edge[{idx}].speed_limit_mps")
            driv = _check_finite_float(e.drivability, f"edge[{idx}].drivability", allow_zero=True)

            if (e.src, e.dst) in seen_directed:
                raise PinRouterError(f"duplicate directed edge ({e.src!r} -> {e.dst!r})")
            seen_directed.add((e.src, e.dst))
            if not e.oneway:
                if (e.dst, e.src) in seen_directed:
                    raise PinRouterError(f"duplicate undirected/reverse edge ({e.dst!r} -> {e.src!r})")
                seen_directed.add((e.dst, e.src))

            ne = NavEdge(
                src=e.src,
                dst=e.dst,
                length_m=length,
                speed_limit_mps=spd,
                oneway=bool(e.oneway),
                road_id=str(e.road_id),
                drivability=driv,
            )
            e_idx = len(clean_edges)
            clean_edges.append(ne)
            adj[ne.src].append((ne.dst, ne.length_m, ne.speed_limit_mps, e_idx))
            if not ne.oneway:
                adj[ne.dst].append((ne.src, ne.length_m, ne.speed_limit_mps, e_idx))
            undirected_neighbors[ne.src].add(ne.dst)
            undirected_neighbors[ne.dst].add(ne.src)

        self.nodes: dict[str, tuple[float, float]] = clean_nodes
        self.edges: tuple[NavEdge, ...] = tuple(clean_edges)
        self.adj: dict[str, tuple[tuple[str, float, float, int], ...]] = {
            k: tuple(v) for k, v in adj.items()
        }
        self._undirected_neighbors: dict[str, frozenset[str]] = {
            k: frozenset(v) for k, v in undirected_neighbors.items()
        }
        self.max_speed_mps: float = max(e.speed_limit_mps for e in self.edges)

        # Precompute vectorized segment geometry for O(E) numpy snapping
        n_e = len(self.edges)
        self._ax = np.empty(n_e, dtype=np.float64)
        self._ay = np.empty(n_e, dtype=np.float64)
        self._dx = np.empty(n_e, dtype=np.float64)
        self._dy = np.empty(n_e, dtype=np.float64)
        self._len2 = np.empty(n_e, dtype=np.float64)
        for i, e in enumerate(self.edges):
            ax, ay = self.nodes[e.src]
            bx, by = self.nodes[e.dst]
            dx, dy = bx - ax, by - ay
            self._ax[i] = ax
            self._ay[i] = ay
            self._dx[i] = dx
            self._dy[i] = dy
            self._len2[i] = dx * dx + dy * dy

    def degree(self, node_id: str) -> int:
        return len(self._undirected_neighbors.get(node_id, ()))

    def junctions(self) -> frozenset[str]:
        return frozenset(n for n, nbrs in self._undirected_neighbors.items() if len(nbrs) >= 3)

    def connected_components(self) -> list[frozenset[str]]:
        """Return weakly connected components (undirected connectivity)."""
        visited: set[str] = set()
        comps: list[frozenset[str]] = []
        for start in self.nodes:
            if start in visited:
                continue
            comp: set[str] = set()
            q: deque[str] = deque([start])
            visited.add(start)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nxt in self._undirected_neighbors[cur]:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
            comps.append(frozenset(comp))
        return comps

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        *,
        junction_radius_m: float = 6.0,
        min_drivability: float = 0.01,
        default_speed_mps: float = 15.0,
        level: str | None = None,
    ) -> "NavGraph":
        p = Path(path)
        if not p.is_file():
            raise PinRouterError(f"road network file not found: {p}")
        try:
            if p.suffix == ".gz":
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    payload = json.load(f)
            else:
                with p.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
        except Exception as exc:
            raise PinRouterError(f"failed to read road network file {p}: {exc}") from exc
        return cls.from_payload(
            payload,
            junction_radius_m=junction_radius_m,
            min_drivability=min_drivability,
            default_speed_mps=default_speed_mps,
            level=level,
        )

    @classmethod
    def from_payload(
        cls,
        payload: Any,
        *,
        junction_radius_m: float = 6.0,
        min_drivability: float = 0.01,
        default_speed_mps: float = 15.0,
        level: str | None = None,
    ) -> "NavGraph":
        """Dynamically parse any supported road-network payload (zero hardcoded map names)."""
        _check_finite_float(junction_radius_m, "junction_radius_m", allow_zero=True)
        _check_finite_float(min_drivability, "min_drivability", allow_zero=True)
        _check_finite_float(default_speed_mps, "default_speed_mps", allow_zero=False)

        if not isinstance(payload, Mapping) or not payload:
            raise PinRouterError("road network payload must be a non-empty mapping")

        # Schema A: BeamNG fixture / BeamNG road-network API wrapper
        if "road_network" in payload and isinstance(payload["road_network"], Mapping):
            return cls._from_beamng_road_network(
                payload["road_network"],
                junction_radius_m=junction_radius_m,
                min_drivability=min_drivability,
                default_speed_mps=default_speed_mps,
            )

        # Schema B: explicit custom mod-map graph {"nodes": ..., "edges": ...}
        if "nodes" in payload and "edges" in payload:
            return cls._from_explicit_graph(payload, default_speed_mps=default_speed_mps)

        # Schema C: route_intent level fixture {"levels": {...}}
        if "levels" in payload and isinstance(payload["levels"], Mapping):
            lvls = payload["levels"]
            if not lvls:
                raise PinRouterError("levels mapping is empty")
            chosen = level if level is not None else next(iter(lvls))
            if chosen not in lvls:
                raise PinRouterError(f"level {chosen!r} not found in payload")
            return cls._from_explicit_graph(lvls[chosen], default_speed_mps=default_speed_mps)

        # Schema A (raw): {road_id: {"edges": [{"middle": ...}, ...]}}
        sample_val = next(iter(payload.values()))
        if isinstance(sample_val, Mapping) and "edges" in sample_val:
            return cls._from_beamng_road_network(
                payload,
                junction_radius_m=junction_radius_m,
                min_drivability=min_drivability,
                default_speed_mps=default_speed_mps,
            )

        raise PinRouterError(f"unrecognized road network payload keys: {sorted(payload.keys())[:10]}")

    @classmethod
    def _from_explicit_graph(
        cls,
        data: Mapping[str, Any],
        *,
        default_speed_mps: float,
    ) -> "NavGraph":
        raw_nodes = data.get("nodes")
        raw_edges = data.get("edges")
        if not isinstance(raw_edges, Sequence) or isinstance(raw_edges, (str, bytes)):
            raise PinRouterError("graph 'edges' must be a sequence")

        nodes: dict[str, tuple[float, float]] = {}
        if isinstance(raw_nodes, Mapping):
            for nid, xy in raw_nodes.items():
                nodes[str(nid)] = _check_xy(xy, f"nodes[{nid}]")
        elif isinstance(raw_nodes, Sequence) and not isinstance(raw_nodes, (str, bytes)):
            for i, item in enumerate(raw_nodes):
                if not isinstance(item, Mapping) or "id" not in item:
                    raise PinRouterError(f"nodes[{i}] must be a mapping with 'id'")
                nid = str(item["id"])
                if "xy" in item:
                    nodes[nid] = _check_xy(item["xy"], f"nodes[{nid}].xy")
                elif "x" in item and "y" in item:
                    nodes[nid] = _check_xy((item["x"], item["y"]), f"nodes[{nid}]")
                else:
                    raise PinRouterError(f"nodes[{nid}] missing coordinates")
        else:
            raise PinRouterError("graph 'nodes' must be a mapping or sequence")

        edges: list[NavEdge] = []
        for i, item in enumerate(raw_edges):
            if not isinstance(item, Mapping):
                raise PinRouterError(f"edges[{i}] must be a mapping")
            src = item.get("src", item.get("a", item.get("from")))
            dst = item.get("dst", item.get("b", item.get("to")))
            if src is None or dst is None:
                raise PinRouterError(f"edges[{i}] missing src/dst")
            oneway = _as_flag(item.get("oneway", item.get("oneWay", False)))
            spd_raw = item.get("speed_limit_mps", item.get("speed_mps", default_speed_mps))
            spd = _check_finite_float(spd_raw, f"edges[{i}].speed_limit_mps")
            driv_raw = item.get("drivability", 1.0)
            driv = _check_finite_float(driv_raw, f"edges[{i}].drivability", allow_zero=True)
            rid = str(item.get("road_id", f"e{i}"))
            edges.append(
                NavEdge(
                    src=str(src),
                    dst=str(dst),
                    length_m=1.0,  # recomputed from node geometry in __init__
                    speed_limit_mps=spd,
                    oneway=oneway,
                    road_id=rid,
                    drivability=driv,
                )
            )
        return cls(nodes, edges)

    @classmethod
    def _from_beamng_road_network(
        cls,
        road_network: Mapping[str, Any],
        *,
        junction_radius_m: float,
        min_drivability: float,
        default_speed_mps: float,
        max_z_diff_m: float = 3.0,
    ) -> "NavGraph":
        merge_eps = 1e-3  # merge coincident vertices (<= 1mm) into a single junction node

        def _extract_xyz(pt: Any, label: str) -> tuple[float, float, float | None]:
            x, y = _check_xy(pt, label)
            z: float | None = None
            if not isinstance(pt, Mapping) and len(pt) >= 3:
                try:
                    zv = float(pt[2])
                    if math.isfinite(zv):
                        z = zv
                except (TypeError, ValueError):
                    z = None
            elif isinstance(pt, Mapping) and "z" in pt:
                try:
                    zv = float(pt["z"])
                    if math.isfinite(zv):
                        z = zv
                except (TypeError, ValueError):
                    z = None
            return x, y, z

        def _z_compatible(za: float | None, zb: float | None) -> bool:
            if za is None or zb is None:
                return True
            return abs(za - zb) <= max_z_diff_m

        # Step 1: parse kept roads into raw polylines and segments
        road_meta: dict[str, tuple[bool, bool, float, float]] = {}  # rid -> (oneway, looped, spd, driv)
        segments: list[tuple[str, int, float, float, float | None, float, float, float | None]] = []
        road_segs: dict[str, list[int]] = {}
        road_endpoints: dict[str, list[tuple[float, float, float | None, int, float]]] = {}

        for rid_raw, rdata in road_network.items():
            if not isinstance(rdata, Mapping):
                continue
            rid = str(rid_raw)
            if _as_flag(rdata.get("hiddenInNavi", False)):
                continue
            driv_raw = rdata.get("drivability", 1.0)
            try:
                driv = float(driv_raw)
            except (TypeError, ValueError):
                driv = 1.0
            if not math.isfinite(driv) or driv < min_drivability:
                continue

            raw_es = rdata.get("edges") if "edges" in rdata else rdata.get("nodes")
            if not isinstance(raw_es, Sequence) or isinstance(raw_es, (str, bytes)) or len(raw_es) < 2:
                continue

            oneway = _as_flag(rdata.get("oneWay", False))
            flip = _as_flag(rdata.get("flipDirection", False))
            looped = _as_flag(rdata.get("looped", False))
            spd_raw = rdata.get("speed_limit_mps", rdata.get("speedLimit", default_speed_mps))
            try:
                spd = float(spd_raw)
                if not math.isfinite(spd) or spd <= 0.0:
                    spd = default_speed_mps
            except (TypeError, ValueError):
                spd = default_speed_mps

            pts: list[tuple[float, float, float | None]] = []
            for seg in raw_es:
                if isinstance(seg, Mapping):
                    if "middle" not in seg:
                        continue
                    xyz = _extract_xyz(seg["middle"], f"road[{rid}].middle")
                else:
                    xyz = _extract_xyz(seg, f"road[{rid}].node")
                if not pts or math.hypot(xyz[0] - pts[-1][0], xyz[1] - pts[-1][1]) > _EPS_LEN:
                    pts.append(xyz)
            if len(pts) < 2:
                continue
            if oneway and flip:
                pts.reverse()

            road_meta[rid] = (oneway, looped, spd, driv)
            seg_indices: list[int] = []
            seg_pairs: list[tuple[tuple[float, float, float | None], tuple[float, float, float | None]]] = [
                (pts[i], pts[i + 1]) for i in range(len(pts) - 1)
            ]
            if looped and len(pts) >= 3:
                if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > _EPS_LEN:
                    seg_pairs.append((pts[-1], pts[0]))

            for s_local, (pa, pb) in enumerate(seg_pairs):
                g_idx = len(segments)
                segments.append((rid, s_local, pa[0], pa[1], pa[2], pb[0], pb[1], pb[2]))
                seg_indices.append(g_idx)
            road_segs[rid] = seg_indices
            road_endpoints[rid] = [
                (pts[0][0], pts[0][1], pts[0][2], seg_indices[0], 0.0),
                (pts[-1][0], pts[-1][1], pts[-1][2], seg_indices[-1], 1.0),
            ]

        if not segments:
            raise PinRouterError("no navigable roads found in BeamNG road_network payload")

        # Step 2: spatial hash over all road segments for O(E) X-crossing + endpoint-to-edge linking
        seg_splits: dict[int, list[float]] = defaultdict(list)
        pending_links: list[tuple[int, float, int, float, float]] = []

        if len(road_segs) > 1:
            cell = max(junction_radius_m, 10.0)
            seg_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
            for g_idx, (_rid, _sl, ax, ay, _az, bx, by, _bz) in enumerate(segments):
                ix0 = int(math.floor(min(ax, bx) / cell))
                ix1 = int(math.floor(max(ax, bx) / cell))
                iy0 = int(math.floor(min(ay, by) / cell))
                iy1 = int(math.floor(max(ay, by) / cell))
                for gx in range(ix0, ix1 + 1):
                    for gy in range(iy0, iy1 + 1):
                        seg_grid[(gx, gy)].append(g_idx)

            # Pass A: mid-span X-crossings between different roads (proper 2D segment intersection)
            seen_pair: set[tuple[int, int]] = set()
            for bucket in seg_grid.values():
                if len(bucket) < 2:
                    continue
                for i in range(len(bucket)):
                    ga = bucket[i]
                    ra, _sla, ax1, ay1, az1, ax2, ay2, az2 = segments[ga]
                    dax, day = ax2 - ax1, ay2 - ay1
                    for j in range(i + 1, len(bucket)):
                        gb = bucket[j]
                        rb = segments[gb][0]
                        if ra == rb:
                            continue
                        pair = (ga, gb) if ga < gb else (gb, ga)
                        if pair in seen_pair:
                            continue
                        seen_pair.add(pair)
                        _rb, _slb, bx1, by1, bz1, bx2, by2, bz2 = segments[gb]
                        if max(ax1, ax2) < min(bx1, bx2) - _EPS_LEN or max(bx1, bx2) < min(ax1, ax2) - _EPS_LEN:
                            continue
                        if max(ay1, ay2) < min(by1, by2) - _EPS_LEN or max(by1, by2) < min(ay1, ay2) - _EPS_LEN:
                            continue
                        dbx, dby = bx2 - bx1, by2 - by1
                        denom = dax * dby - day * dbx
                        if abs(denom) <= 1e-9:
                            continue
                        qpx, qpy = bx1 - ax1, by1 - ay1
                        ta = (qpx * dby - qpy * dbx) / denom
                        tb = (qpx * day - qpy * dax) / denom
                        if -1e-7 <= ta <= 1.0 + 1e-7 and -1e-7 <= tb <= 1.0 + 1e-7:
                            ta_c = min(1.0, max(0.0, ta))
                            tb_c = min(1.0, max(0.0, tb))
                            za = None if (az1 is None or az2 is None) else (az1 + ta_c * (az2 - az1))
                            zb = None if (bz1 is None or bz2 is None) else (bz1 + tb_c * (bz2 - bz1))
                            if not _z_compatible(za, zb):
                                continue
                            if 1e-6 < ta_c < 1.0 - 1e-6:
                                seg_splits[ga].append(ta_c)
                            if 1e-6 < tb_c < 1.0 - 1e-6:
                                seg_splits[gb].append(tb_c)

            # Pass B: road endpoints -> nearest point on another road's segment within junction_radius_m
            if junction_radius_m >= 0.0:
                reach = int(math.ceil(junction_radius_m / cell)) if junction_radius_m > 0.0 else 1
                for rid, eps in road_endpoints.items():
                    spd_r = road_meta[rid][2]
                    for ex, ey, ez, ep_gseg, ep_t in eps:
                        cx = int(math.floor(ex / cell))
                        cy = int(math.floor(ey / cell))
                        best_by_road: dict[str, tuple[float, int, float]] = {}
                        checked: set[int] = set()
                        for gx in range(cx - reach, cx + reach + 1):
                            for gy in range(cy - reach, cy + reach + 1):
                                for cand_g in seg_grid.get((gx, gy), ()):
                                    if cand_g in checked:
                                        continue
                                    checked.add(cand_g)
                                    crid, _sl, ax, ay, az, bx, by, bz = segments[cand_g]
                                    if crid == rid:
                                        continue
                                    dx, dy = bx - ax, by - ay
                                    len2 = dx * dx + dy * dy
                                    t = 0.0 if len2 <= 1e-12 else ((ex - ax) * dx + (ey - ay) * dy) / len2
                                    t = min(1.0, max(0.0, t))
                                    px, py = ax + t * dx, ay + t * dy
                                    d = math.hypot(ex - px, ey - py)
                                    if d <= junction_radius_m:
                                        pz = None if (az is None or bz is None) else (az + t * (bz - az))
                                        if not _z_compatible(ez, pz):
                                            continue
                                        prev = best_by_road.get(crid)
                                        if prev is None or d < prev[0]:
                                            best_by_road[crid] = (d, cand_g, t)
                        for crid, (_d, tgt_g, tgt_t) in best_by_road.items():
                            if 1e-6 < tgt_t < 1.0 - 1e-6:
                                seg_splits[tgt_g].append(tgt_t)
                            pending_links.append((ep_gseg, ep_t, tgt_g, tgt_t, min(spd_r, road_meta[crid][2])))

        # Step 3: materialize split segments & merge coincident vertices (<= merge_eps) into shared nodes
        nodes: dict[str, tuple[float, float]] = {}
        node_z: dict[str, float | None] = {}
        merge_cell = merge_eps * 2.0
        merge_grid: dict[tuple[int, int], list[str]] = defaultdict(list)

        def _get_or_create_node(x: float, y: float, z: float | None, hint: str) -> str:
            cx, cy = int(math.floor(x / merge_cell)), int(math.floor(y / merge_cell))
            for gx in (cx - 1, cx, cx + 1):
                for gy in (cy - 1, cy, cy + 1):
                    for nid in merge_grid.get((gx, gy), ()):
                        nx, ny = nodes[nid]
                        if math.hypot(x - nx, y - ny) <= merge_eps and _z_compatible(z, node_z[nid]):
                            return nid
            nodes[hint] = (x, y)
            node_z[hint] = z
            merge_grid[(cx, cy)].append(hint)
            return hint

        seg_point_nodes: dict[int, list[tuple[float, str]]] = {}
        edges: list[NavEdge] = []
        seen_dir: set[tuple[str, str]] = set()

        for g_idx, (rid, s_local, ax, ay, az, bx, by, bz) in enumerate(segments):
            oneway, _looped, spd, driv = road_meta[rid]
            raw_ts = [0.0, 1.0] + seg_splits.get(g_idx, [])
            raw_ts.sort()
            ts: list[float] = []
            for t in raw_ts:
                if not ts or abs(t - ts[-1]) > 1e-6:
                    ts.append(t)
            pts_nids: list[tuple[float, str]] = []
            for k, t in enumerate(ts):
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                pz = None if (az is None or bz is None) else (az + t * (bz - az))
                hint = f"{rid}:{s_local}:{k}"
                nid = _get_or_create_node(px, py, pz, hint)
                pts_nids.append((t, nid))
            seg_point_nodes[g_idx] = pts_nids

            for (_, u), (_, v) in zip(pts_nids, pts_nids[1:]):
                if u == v:
                    continue
                ux, uy = nodes[u]
                vx, vy = nodes[v]
                if math.hypot(vx - ux, vy - uy) <= _EPS_LEN:
                    continue
                if (u, v) in seen_dir:
                    continue
                if not oneway and (v, u) in seen_dir:
                    continue
                seen_dir.add((u, v))
                if not oneway:
                    seen_dir.add((v, u))
                edges.append(
                    NavEdge(
                        src=u,
                        dst=v,
                        length_m=1.0,
                        speed_limit_mps=spd,
                        oneway=oneway,
                        road_id=rid,
                        drivability=driv,
                    )
                )

        def _node_at(g_idx: int, t: float) -> str:
            pts_nids = seg_point_nodes[g_idx]
            best_nid = pts_nids[0][1]
            best_dt = abs(pts_nids[0][0] - t)
            for pt_t, nid in pts_nids[1:]:
                dt = abs(pt_t - t)
                if dt < best_dt:
                    best_dt = dt
                    best_nid = nid
            return best_nid

        # Emit junction connector edges for non-coincident links (coincident links already merged into 1 node)
        for ep_g, ep_t, tgt_g, tgt_t, spd_j in pending_links:
            u = _node_at(ep_g, ep_t)
            v = _node_at(tgt_g, tgt_t)
            if u == v:
                continue
            ux, uy = nodes[u]
            vx, vy = nodes[v]
            if math.hypot(vx - ux, vy - uy) <= _EPS_LEN:
                continue
            if (u, v) in seen_dir or (v, u) in seen_dir:
                continue
            seen_dir.add((u, v))
            seen_dir.add((v, u))
            rid = segments[ep_g][0]
            edges.append(
                NavEdge(
                    src=u,
                    dst=v,
                    length_m=1.0,
                    speed_limit_mps=spd_j,
                    oneway=False,
                    road_id=f"jct:{rid}",
                    drivability=1.0,
                )
            )

        if not nodes or not edges:
            raise PinRouterError("no navigable roads found in BeamNG road_network payload")
        return cls(nodes, edges)

class PinRouter:
    """Snaps arbitrary (ego, pin) coordinates to a NavGraph and routes via A*."""

    def __init__(self, graph: NavGraph, config: PinRouterConfig | None = None) -> None:
        self.graph = graph
        self.config = config if config is not None else PinRouterConfig()

    def snap_point(self, xy: tuple[float, float] | Sequence[float]) -> SnapResult:
        """Project an arbitrary (x, y) onto the nearest navigable road edge."""
        qx, qy = _check_xy(xy, "query_xy")
        g = self.graph
        t = ((qx - g._ax) * g._dx + (qy - g._ay) * g._dy) / g._len2
        t = np.clip(t, 0.0, 1.0)
        px = g._ax + t * g._dx
        py = g._ay + t * g._dy
        dists = np.hypot(qx - px, qy - py)
        best_i = int(np.argmin(dists))
        best_d = float(dists[best_i])
        best_t = float(t[best_i])
        edge = g.edges[best_i]
        nearest_node = edge.src if best_t <= 0.5 else edge.dst

        if self.config.max_snap_dist_m is not None and best_d > self.config.max_snap_dist_m:
            raise PinRouterError(
                f"point ({qx:.2f}, {qy:.2f}) snap distance {best_d:.2f}m exceeds "
                f"max_snap_dist_m={self.config.max_snap_dist_m:.2f}m"
            )

        return SnapResult(
            query_xy=(qx, qy),
            snapped_xy=(float(px[best_i]), float(py[best_i])),
            edge_index=best_i,
            edge_src=edge.src,
            edge_dst=edge.dst,
            edge_t=best_t,
            nearest_node=nearest_node,
            snap_dist_m=best_d,
            is_off_road=best_d > self.config.off_road_warn_m,
            road_id=edge.road_id,
        )

    def _edge_cost(self, length_m: float, speed_mps: float, mode: str) -> float:
        return (length_m / speed_mps) if mode == "time" else length_m

    def route(
        self,
        ego_xy: tuple[float, float] | Sequence[float],
        pin_xy: tuple[float, float] | Sequence[float],
        *,
        weight_mode: str | None = None,
    ) -> RoutePlan:
        """Compute shortest path from ego_xy to pin_xy on the loaded NavGraph."""
        mode = self.config.weight_mode if weight_mode is None else weight_mode
        if mode not in {"time", "length"}:
            raise PinRouterError(f"weight_mode must be 'time' or 'length', got {mode!r}")

        orig = self.snap_point(ego_xy)
        dest = self.snap_point(pin_xy)
        warnings: list[str] = []
        if orig.is_off_road:
            warnings.append("origin_off_road")
        if dest.is_off_road:
            warnings.append("dest_off_road")

        g = self.graph
        e_orig = g.edges[orig.edge_index]
        e_dest = g.edges[dest.edge_index]

        # Fast-path: both snaps lie on the same edge in an allowed travel direction
        if orig.edge_index == dest.edge_index and ((not e_orig.oneway) or (orig.edge_t <= dest.edge_t + 1e-9)):
            seg_len = abs(dest.edge_t - orig.edge_t) * e_orig.length_m
            seg_time = seg_len / e_orig.speed_limit_mps
            poly = np.asarray([orig.snapped_xy, dest.snapped_xy], dtype=np.float64)
            cum = np.asarray([0.0, seg_len], dtype=np.float64)
            nids = (orig.nearest_node,) if orig.nearest_node == dest.nearest_node else (orig.nearest_node, dest.nearest_node)
            return RoutePlan(
                node_ids=nids,
                polyline_xy=poly,
                cum_dist_m=cum,
                total_length_m=float(seg_len),
                estimated_time_s=float(seg_time),
                origin_snap=orig,
                dest_snap=dest,
                warnings=tuple(warnings),
            )

        # Build entry states (exact endpoint when snapped at a node; partial-edge otherwise)
        entries: list[tuple[str, float, float, float]] = []
        if orig.edge_t <= 1e-9:
            entries.append((e_orig.src, 0.0, 0.0, 0.0))
        elif orig.edge_t >= 1.0 - 1e-9:
            entries.append((e_orig.dst, 0.0, 0.0, 0.0))
        else:
            rem_fwd = (1.0 - orig.edge_t) * e_orig.length_m
            entries.append((e_orig.dst, self._edge_cost(rem_fwd, e_orig.speed_limit_mps, mode), rem_fwd, rem_fwd / e_orig.speed_limit_mps))
            if not e_orig.oneway:
                rem_bwd = orig.edge_t * e_orig.length_m
                entries.append((e_orig.src, self._edge_cost(rem_bwd, e_orig.speed_limit_mps, mode), rem_bwd, rem_bwd / e_orig.speed_limit_mps))

        # Build exit targets (exact endpoint when snapped at a node; partial-edge otherwise)
        exits: dict[str, tuple[float, float, float]] = {}
        if dest.edge_t <= 1e-9:
            exits[e_dest.src] = (0.0, 0.0, 0.0)
        elif dest.edge_t >= 1.0 - 1e-9:
            exits[e_dest.dst] = (0.0, 0.0, 0.0)
        else:
            ex_fwd = dest.edge_t * e_dest.length_m
            exits[e_dest.src] = (self._edge_cost(ex_fwd, e_dest.speed_limit_mps, mode), ex_fwd, ex_fwd / e_dest.speed_limit_mps)
            if not e_dest.oneway:
                ex_bwd = (1.0 - dest.edge_t) * e_dest.length_m
                exits[e_dest.dst] = (self._edge_cost(ex_bwd, e_dest.speed_limit_mps, mode), ex_bwd, ex_bwd / e_dest.speed_limit_mps)

        dx_goal, dy_goal = dest.snapped_xy
        h_scale = (1.0 / g.max_speed_mps) if mode == "time" else 1.0

        def _heuristic(nid: str) -> float:
            nx, ny = g.nodes[nid]
            return math.hypot(dx_goal - nx, dy_goal - ny) * h_scale

        # A* with virtual goal "_GOAL"
        GOAL = "__PIN_GOAL__"
        g_cost: dict[str, float] = {}
        g_len: dict[str, float] = {}
        g_time: dict[str, float] = {}
        prev: dict[str, str | None] = {}
        heap: list[tuple[float, float, str]] = []

        for nid, c0, l0, t0 in entries:
            if c0 < g_cost.get(nid, math.inf):
                g_cost[nid] = c0
                g_len[nid] = l0
                g_time[nid] = t0
                prev[nid] = None
                heapq.heappush(heap, (c0 + _heuristic(nid), c0, nid))

        while heap:
            _f, cur_c, u = heapq.heappop(heap)
            if u == GOAL:
                break
            if cur_c > g_cost.get(u, math.inf) + 1e-12:
                continue

            if u in exits:
                ec, el, et = exits[u]
                nc = cur_c + ec
                if nc < g_cost.get(GOAL, math.inf):
                    g_cost[GOAL] = nc
                    g_len[GOAL] = g_len[u] + el
                    g_time[GOAL] = g_time[u] + et
                    prev[GOAL] = u
                    heapq.heappush(heap, (nc, nc, GOAL))

            for v, length_m, speed_mps, _eidx in g.adj[u]:
                step_c = self._edge_cost(length_m, speed_mps, mode)
                nc = cur_c + step_c
                if nc < g_cost.get(v, math.inf):
                    g_cost[v] = nc
                    g_len[v] = g_len[u] + length_m
                    g_time[v] = g_time[u] + (length_m / speed_mps)
                    prev[v] = u
                    heapq.heappush(heap, (nc + _heuristic(v), nc, v))

        if GOAL not in g_cost:
            raise PinRouterError(
                f"destination unreachable from {orig.nearest_node} (snap={orig.snap_dist_m:.1f}m) "
                f"to {dest.nearest_node} (snap={dest.snap_dist_m:.1f}m)"
            )

        # Reconstruct node path
        node_chain: list[str] = []
        cur = prev[GOAL]
        while cur is not None:
            node_chain.append(cur)
            cur = prev[cur]
        node_chain.reverse()

        # Build deduplicated polyline from exact origin_snap -> nodes -> exact dest_snap
        pts: list[tuple[float, float]] = [orig.snapped_xy]
        for nid in node_chain:
            xy = g.nodes[nid]
            if math.hypot(xy[0] - pts[-1][0], xy[1] - pts[-1][1]) > _EPS_LEN:
                pts.append(xy)
        if math.hypot(dest.snapped_xy[0] - pts[-1][0], dest.snapped_xy[1] - pts[-1][1]) > _EPS_LEN:
            pts.append(dest.snapped_xy)
        if len(pts) == 1:
            pts.append(dest.snapped_xy)

        poly = np.asarray(pts, dtype=np.float64)
        seg_lens = np.hypot(np.diff(poly[:, 0]), np.diff(poly[:, 1]))
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])

        return RoutePlan(
            node_ids=tuple(node_chain),
            polyline_xy=poly,
            cum_dist_m=cum,
            total_length_m=float(g_len[GOAL]),
            estimated_time_s=float(g_time[GOAL]),
            origin_snap=orig,
            dest_snap=dest,
            warnings=tuple(warnings),
        )


def _project_onto_polyline(
    qx: float,
    qy: float,
    poly: np.ndarray,
    cum: np.ndarray,
    *,
    ego_yaw_rad: float | None = None,
    off_route_threshold_m: float = 25.0,
) -> tuple[tuple[float, float], float, float, int]:
    """Return (projected_xy, lateral_error_m, traveled_m, seg_index).
    Uses ego_yaw_rad to prefer forward-aligned segments when overlapping/opposing
    legs are both within off_route_threshold_m."""
    if len(poly) < 2:
        px, py = float(poly[0, 0]), float(poly[0, 1])
        return (px, py), math.hypot(qx - px, qy - py), 0.0, 0
    ax = poly[:-1, 0]
    ay = poly[:-1, 1]
    dx = poly[1:, 0] - ax
    dy = poly[1:, 1] - ay
    len2 = dx * dx + dy * dy
    safe_len2 = np.where(len2 > 1e-12, len2, 1.0)
    t = np.where(len2 > 1e-12, ((qx - ax) * dx + (qy - ay) * dy) / safe_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    px = ax + t * dx
    py = ay + t * dy
    dists = np.hypot(qx - px, qy - py)
    i = int(np.argmin(dists))
    if ego_yaw_rad is not None and len(dists) > 1:
        seg_yaws = np.arctan2(dy, dx)
        diff = ego_yaw_rad - seg_yaws
        ang = np.abs(np.arctan2(np.sin(diff), np.cos(diff)))
        aligned_mask = (dists <= off_route_threshold_m) & (ang <= (math.pi * 0.5 + 1e-6)) & (len2 > 1e-12)
        if bool(np.any(aligned_mask)):
            masked_dists = np.where(aligned_mask, dists, np.inf)
            i = int(np.argmin(masked_dists))
    seg_len = float(math.sqrt(float(len2[i])))
    traveled = float(cum[i]) + float(t[i]) * seg_len
    return (float(px[i]), float(py[i])), float(dists[i]), traveled, i


class RouteTracker:
    """Tracks live ego pose along a RoutePlan, emitting route_intent.py-compatible intents
    and automatically re-routing when ego deviates past ``off_route_threshold_m``."""

    def __init__(
        self,
        router: PinRouter,
        origin_xy: tuple[float, float] | Sequence[float],
        destination_xy: tuple[float, float] | Sequence[float],
    ) -> None:
        self.router = router
        self.destination_xy = _check_xy(destination_xy, "destination_xy")
        self.active_plan: RoutePlan = router.route(origin_xy, self.destination_xy)
        self.reroute_count: int = 0

    def _compute_intent(self, plan: RoutePlan, traveled_m: float) -> dict[str, Any]:
        """Compute next-turn intent compatible with python/sensors/route_intent.py."""
        g = self.router.graph
        nids = plan.node_ids
        if len(nids) < 3:
            return result_message("none", None)

        # Cumulative distance from plan start to each interior node in node_ids
        cum_by_node: list[tuple[int, float]] = []
        running = math.hypot(
            g.nodes[nids[0]][0] - plan.origin_snap.snapped_xy[0],
            g.nodes[nids[0]][1] - plan.origin_snap.snapped_xy[1],
        )
        cum_by_node.append((0, running))
        for k in range(1, len(nids)):
            x0, y0 = g.nodes[nids[k - 1]]
            x1, y1 = g.nodes[nids[k]]
            running += math.hypot(x1 - x0, y1 - y0)
            cum_by_node.append((k, running))

        junctions = g.junctions()
        lookahead = self.router.config.lookahead_m
        for k, node_dist in cum_by_node[1:-1]:
            ahead = node_dist - traveled_m
            if ahead < -1.0:
                continue
            if ahead > lookahead:
                break
            nid = nids[k]
            if nid not in junctions:
                continue
            px, py = g.nodes[nids[k - 1]]
            cx, cy = g.nodes[nid]
            nx, ny = g.nodes[nids[k + 1]]
            h_in = math.atan2(cy - py, cx - px)
            h_out = math.atan2(ny - cy, nx - cx)
            turn = classify_turn(h_out - h_in)
            return result_message(turn, max(0.0, ahead))

        return result_message("none", None)

    def update(self, ego_x: float, ego_y: float, ego_yaw_rad: float) -> RouteProgress:
        """Update tracker with live ego pose (x, y, yaw_rad)."""
        ex, ey = _check_xy((ego_x, ego_y), "ego_xy")
        if isinstance(ego_yaw_rad, bool) or not math.isfinite(float(ego_yaw_rad)):
            raise PinRouterError(f"ego_yaw_rad must be finite, got {ego_yaw_rad!r}")

        cfg = self.router.config
        plan = self.active_plan
        yaw = float(ego_yaw_rad)
        proj_xy, lat_err, traveled, _seg = _project_onto_polyline(
            ex, ey, plan.polyline_xy, plan.cum_dist_m,
            ego_yaw_rad=yaw, off_route_threshold_m=cfg.off_route_threshold_m,
        )
        remaining = max(0.0, plan.total_length_m - traveled)

        sx, sy = plan.dest_snap.snapped_xy
        dist_to_snapped_dest = math.hypot(ex - sx, ey - sy)
        on_route = lat_err <= cfg.off_route_threshold_m
        arrived = on_route and (
            remaining <= cfg.arrival_radius_m
            or (
                dist_to_snapped_dest <= cfg.arrival_radius_m
                and remaining <= max(cfg.arrival_radius_m * 2.0, cfg.off_route_threshold_m)
            )
        )
        off_route = (not arrived) and (lat_err > cfg.off_route_threshold_m)
        rerouted = False

        if off_route:
            new_plan = self.router.route((ex, ey), self.destination_xy)
            self.active_plan = new_plan
            self.reroute_count += 1
            rerouted = True
            plan = new_plan
            proj_xy, lat_err, traveled, _seg = _project_onto_polyline(
                ex, ey, plan.polyline_xy, plan.cum_dist_m,
                ego_yaw_rad=yaw, off_route_threshold_m=cfg.off_route_threshold_m,
            )
            remaining = max(0.0, plan.total_length_m - traveled)

        intent = result_message("none", None) if arrived else self._compute_intent(plan, traveled)

        return RouteProgress(
            ego_xy=(ex, ey),
            projected_xy=proj_xy,
            lateral_error_m=lat_err,
            traveled_m=traveled,
            remaining_m=remaining,
            arrived=arrived,
            off_route=off_route,
            rerouted=rerouted,
            reroute_count=self.reroute_count,
            intent=intent,
        )


class BeamNGNavGraphAdapter:
    """Default-OFF live BeamNG navgraph hook (never imports ``beamngpy``)."""

    def __init__(self, *, enabled: bool = False, config: PinRouterConfig | None = None) -> None:
        if not isinstance(enabled, bool):
            raise PinRouterError(f"enabled must be bool, got {type(enabled).__name__}")
        self.enabled = enabled
        self.config = config if config is not None else PinRouterConfig(enabled=enabled)

    def fetch_graph(self, source: Any) -> NavGraph | None:
        """Build a NavGraph from a cached road-network mapping or zero-arg provider callable
        when enabled=True. Strict no-op (returns None) while enabled=False."""
        if not self.enabled:
            return None
        if isinstance(source, Mapping):
            payload = source
        elif callable(source):
            payload = source()
        else:
            raise PinRouterError(
                "source must be a road-network mapping or zero-arg callable provider"
            )
        return NavGraph.from_payload(
            payload,
            junction_radius_m=self.config.junction_radius_m,
            min_drivability=self.config.min_drivability,
            default_speed_mps=self.config.default_speed_mps,
        )
