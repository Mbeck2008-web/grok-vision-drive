"""P7 PR-2 backend wiring: opt-in GVD-BEVMem side channel for perception and the RV bundle saver.

Flag: ``GVD_P7_BEV_MEMORY`` (env) or an explicit ``enabled=`` argument. Default OFF.
With the flag off nothing here changes any output: ``attach_bev_memory`` leaves the
perception object untouched and ``with_bev_memory_v2`` returns the bundle unchanged.

The live tracker in ``python/perception/pipeline.py`` (checksum-pinned) is not edited.
Instead an unpinned caller wraps ``perc.tracker`` in ``BevMemTrackerTap``, which forwards
every tracker call unchanged and keeps a separate ``GvdBevMem`` fed on the sim clock
(``ego.sim_t``). The tap never alters tracks, so CIPV / AEB see the same values.

RV bundle saver: V2 snapshots ride in ``extra_meta["bev_memory_v2"]`` (JSON, schema
version 2). ``payload.npz`` and ``schema_version`` 1 are unchanged, so old readers load
new bundles and new readers load old bundles.

CPU-only, numpy-only. No safety-path imports.
"""
from __future__ import annotations
import dataclasses
import math
import os
from typing import Any, Mapping, Sequence
import numpy as np
from python.perception.bev_memory import BevMemoryError, BevMemorySnapshotV2, GvdBevMem
ENV_FLAG = 'GVD_P7_BEV_MEMORY'
SAVER_META_KEY = 'bev_memory_v2'
SAVER_META_VERSION = 2
_TRUE = frozenset({'1', 'true', 'yes', 'on'})
_FALSE = frozenset({'', '0', 'false', 'no', 'off'})

class BevMemWireError(ValueError):
    """Invalid wiring input or stored V2 memory."""

def bev_memory_v2_enabled(flag: bool | None=None) -> bool:
    """Resolve the opt-in flag. Explicit bool wins; otherwise the env var; default False."""
    if flag is not None:
        if not isinstance(flag, bool):
            raise BevMemWireError(f'bev_memory_v2 flag must be bool or None, got {flag!r}')
        return flag
    raw = os.environ.get(ENV_FLAG)
    if raw is None:
        return False
    val = raw.strip().lower()
    if val in _TRUE:
        return True
    if val in _FALSE:
        return False
    raise BevMemWireError(f'{ENV_FLAG} must be one of 1/0/true/false/yes/no/on/off, got {raw!r}')

def _finite(v: Any, name: str) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise BevMemWireError(f'{name} must be a finite number, got {v!r}')
    f = float(v)
    if not math.isfinite(f):
        raise BevMemWireError(f'{name} must be finite, got {v!r}')
    return f

def row_to_bev_inputs(row: Mapping[str, Any]) -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
    """Convert a recorded state.jsonl row to (sim_t, ego_pos, detections) for GvdBevMem.

    The clock is ``ego.sim_t`` only; a row without it is rejected (no wall-clock fallback).
    Traffic entries without a 3-number ``pos`` are skipped, matching the V1 bundle exporter.
    """
    if not isinstance(row, Mapping):
        raise BevMemWireError('row must be a mapping')
    ego = row.get('ego')
    if not isinstance(ego, Mapping) or 'sim_t' not in ego:
        raise BevMemWireError('row has no ego.sim_t; BEV memory runs on the sim clock only')
    t = _finite(ego['sim_t'], 'ego.sim_t')
    pos = ego.get('pos')
    if not isinstance(pos, (list, tuple)) or len(pos) < 2:
        raise BevMemWireError('row ego.pos must have at least 2 numbers')
    ego_pos = np.array([_finite(pos[0], 'ego.pos[0]'), _finite(pos[1], 'ego.pos[1]')], dtype=np.float64)
    traffic = row.get('traffic')
    items = [o for o in traffic if isinstance(o, Mapping)] if isinstance(traffic, list) else []
    P, V, L, Y, Z = ([], [], [], [], [])
    all_vel = True
    for o in items:
        p = o.get('pos')
        if not isinstance(p, (list, tuple)) or len(p) < 3:
            continue
        v = o.get('vel')
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            V.append([_finite(v[0], 'traffic.vel[0]'), _finite(v[1], 'traffic.vel[1]')])
        else:
            all_vel = False  # core R2: a missing vel_xy is unknown, not a measured 0 m/s
        d = o.get('dir')
        if isinstance(d, (list, tuple)) and len(d) >= 2:
            yaw = math.atan2(_finite(d[1], 'traffic.dir[1]'), _finite(d[0], 'traffic.dir[0]'))
        else:
            yaw = _finite(o.get('heading_rad', 0.0), 'traffic.heading_rad')
        P.append([_finite(p[0], 'traffic.pos[0]'), _finite(p[1], 'traffic.pos[1]')])
        L.append([max(0.5, _finite(o.get('length_m', 4.5), 'length_m')), max(0.5, _finite(o.get('width_m', 1.9), 'width_m')), max(0.5, _finite(o.get('height_m', 1.5), 'height_m'))])
        Y.append(yaw)
        Z.append(_finite(p[2], 'traffic.pos[2]'))
    m = len(P)
    dets = {'pos_xy': np.asarray(P, dtype=np.float64).reshape(m, 2)}
    if all_vel:
        dets['vel_xy'] = np.asarray(V, dtype=np.float64).reshape(m, 2)
    dets.update({'lwh': np.asarray(L, dtype=np.float64).reshape(m, 3), 'yaw_rad': np.asarray(Y, dtype=np.float64).reshape(m), 'pos_z': np.asarray(Z, dtype=np.float64).reshape(m), 'class_id': np.full(m, 5, dtype=np.int64)})
    return (t, ego_pos, dets)

class BevMemTrackerTap:
    """Pass-through wrapper around the pipeline tracker plus a GvdBevMem side channel."""

    def __init__(self, inner: Any, horizon_s: float=15.0) -> None:
        self.inner = inner
        self.memory = GvdBevMem(horizon_s=horizon_s)
        self._snap: BevMemorySnapshotV2 | None = None

    def update(self, dets: Any, now: Any) -> Any:
        return self.inner.update(dets, now)

    def as_dicts(self) -> Any:
        return self.inner.as_dicts()

    def __getattr__(self, name: str) -> Any:
        if name in ('inner', 'memory', '_snap'):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def observe(self, t_s: Any, ego_pos: Any, detections: Any=None) -> BevMemorySnapshotV2:
        snap = self.memory.update(t_s, ego_pos, detections)
        self._snap = snap
        return snap

    def observe_row(self, row: Mapping[str, Any]) -> BevMemorySnapshotV2:
        t, ego_pos, dets = row_to_bev_inputs(row)
        return self.observe(t, ego_pos, dets)

    def snapshot(self) -> BevMemorySnapshotV2 | None:
        return self._snap

def attach_bev_memory(perc: Any, enabled: bool | None=None) -> Any:
    """Wrap ``perc.tracker`` in a tap when the flag is on. Off: ``perc`` is left untouched."""
    if not bev_memory_v2_enabled(enabled):
        return perc
    if not isinstance(perc.tracker, BevMemTrackerTap):
        perc.tracker = BevMemTrackerTap(perc.tracker)
    return perc

def _check_snapshots(snaps: Any) -> list[BevMemorySnapshotV2]:
    if isinstance(snaps, (str, bytes)) or not isinstance(snaps, Sequence):
        raise BevMemWireError('snapshots must be a sequence of BevMemorySnapshotV2')
    out = []
    for i, s in enumerate(snaps):
        if not isinstance(s, BevMemorySnapshotV2):
            raise BevMemWireError(f'snapshots[{i})] must be BevMemorySnapshotV2, got {type(s).__name__}')
        out.append(BevMemorySnapshotV2.from_json(s.to_json()))
    return out

def with_bev_memory_v2(bundle: Any, snapshots: Sequence[BevMemorySnapshotV2], enabled: bool | None=None) -> Any:
    """Return a copy of an RvBundle carrying V2 snapshots in extra_meta. Off: returns ``bundle`` itself."""
    if not bev_memory_v2_enabled(enabled):
        return bundle
    meta = dict(getattr(bundle, 'extra_meta', {}) or {})
    if SAVER_META_KEY in meta:
        raise BevMemWireError(f'extra_meta already has {SAVER_META_KEY!r}; refusing to overwrite')
    snaps = _check_snapshots(snapshots)
    meta[SAVER_META_KEY] = {'schema_version': SAVER_META_VERSION, 'snapshots': [s.to_dict() for s in snaps]}
    return dataclasses.replace(bundle, extra_meta=meta)

def read_bev_memory_v2(bundle: Any) -> list[BevMemorySnapshotV2] | None:
    """Read V2 snapshots from an RvBundle's extra_meta. None when absent (old bundle)."""
    meta = getattr(bundle, 'extra_meta', None) or {}
    if SAVER_META_KEY not in meta:
        return None
    blob = meta[SAVER_META_KEY]
    if not isinstance(blob, Mapping):
        raise BevMemWireError(f'extra_meta.{SAVER_META_KEY} must be an object')
    ver = blob.get('schema_version')
    if isinstance(ver, bool) or not isinstance(ver, int) or ver != SAVER_META_VERSION:
        raise BevMemWireError(f'unsupported {SAVER_META_KEY} schema_version {ver!r}')
    snaps = blob.get('snapshots')
    if not isinstance(snaps, list):
        raise BevMemWireError(f'extra_meta.{SAVER_META_KEY}.snapshots must be a list')
    out = []
    for i, d in enumerate(snaps):
        try:
            out.append(BevMemorySnapshotV2.from_dict(d))
        except BevMemoryError as exc:
            raise BevMemWireError(f'extra_meta.{SAVER_META_KEY}.snapshots[{i}]: {exc}') from exc
    return out
