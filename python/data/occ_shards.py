"""Occupancy training shards: WebDataset-format tar files, stdlib ``tarfile`` only.

One sample is a run of tar members sharing a key (WebDataset convention):

* ``<key>.<cam>.png``   lossless RGB of each requested rig camera (held by ``cam_hold``,
  or zeros when it has no usable frame; see ``meta['cam_age_s']``)
* ``<key>.keys.npy``    int64 occupied cell keys (sparse labels)
* ``<key>.cls.npy``     uint8 coarse class per key
* ``<key>.free.npy``    float16 free-space points (ego frame)
* ``<key>.meta.json``   t, session, recovery flag, cameras, label cameras,
  per-camera frame age (``cam_hold``; -1 = black), rig source, map-label flag

Beside each shard, ``<shard>.idx.json`` stores member offsets so a reader
seeks straight to one sample. Shards are capped at ``SHARD_MAX_BYTES`` (under
the 4 GB FAT32 file limit; NVMe wants large sequential files, not 400k loose
PNGs an hour; see ``docs/specs/occ_sparse.md``).

The reader opens ``.tar`` files only. It never falls back to a recording's
loose ``raw/<cam>/*.png`` (``OccShardDataset`` refuses directories).
Building shards from a recording (``recording_to_shards``) is the one step
that reads loose frames, offline. Shards hold training-only labels; the live
path never imports this module.
"""
from __future__ import annotations

import io
import json
import os
import tarfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

SHARD_MAX_BYTES = 1 << 30
SHARD_PATTERN = "occ-{:06d}.tar"
INDEX_SUFFIX = ".idx.json"
INDEX_KIND = "gvd_occ_shard_index_1"
# Sample schema (``meta['shard_schema']``). 2 (#298 r3): every sample carries ``hid.npy``,
# uint8 per key: 0 seen, 1 hidden (beyond a ray's first depth hit), 2 out_of_view
# (``occ_labels.HID_*``). Readers that train refuse anything else (``ShardSchemaError``).
SHARD_SCHEMA = 2


class ShardSchemaError(ValueError):
    """A sample is not of ``SHARD_SCHEMA`` (old version, or no / bad ``hid`` field)."""


def check_hid(keys: np.ndarray, hid: Any) -> np.ndarray:
    """``hid`` aligned with ``keys`` and in {0, 1, 2}, else ``ShardSchemaError`` (never a default)."""
    if hid is None:
        raise ShardSchemaError("sample has no 'hid' field (per-key visibility, shard schema 2)")
    h = np.asarray(hid)
    if h.shape != np.asarray(keys).shape or (h.size and (h.dtype.kind not in "ui" or int(h.min()) < 0 or int(h.max()) > 2)):
        raise ShardSchemaError(f"'hid' {h.dtype}{h.shape} is not one of 0/1/2 per key {np.asarray(keys).shape}")
    return h.astype(np.uint8)


class ShardOnlyError(ValueError):
    """The loader was pointed at something that is not an occupancy tar shard."""


def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return buf.getvalue()


def _png_bytes(img: np.ndarray) -> bytes:
    import cv2

    ok, buf = cv2.imencode(".png", np.ascontiguousarray(img), [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        raise ValueError("png encode failed")
    return buf.tobytes()


def is_recovery(row: Mapping[str, Any] | None) -> bool:
    """Recovery tick: excursion phase ``recover`` / ``abort`` or the collector's ``recover`` tag."""
    if not isinstance(row, Mapping):
        return False
    tags = row.get("tags") if isinstance(row.get("tags"), Mapping) else row
    if bool(tags.get("recover")):
        return True
    exc = tags.get("excursion")
    phase = exc.get("phase") if isinstance(exc, Mapping) else exc
    return str(phase or "") in ("recover", "abort")


class ShardWriter:
    """Create-only tar shards in ``out_dir``. Never overwrites a shard."""

    def __init__(self, out_dir: Path | str, *, max_bytes: int = SHARD_MAX_BYTES) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = int(max_bytes)
        self._n = 0
        self._tar: tarfile.TarFile | None = None
        self._fh: Any = None
        self._path: Path | None = None
        self._index: list[dict[str, Any]] = []
        self.paths: list[Path] = []
        self.samples = 0

    def _open(self) -> None:
        while True:
            path = self.out_dir / SHARD_PATTERN.format(self._n)
            self._n += 1
            if not path.exists():
                break
        self._fh = open(path, "xb")
        self._tar = tarfile.open(fileobj=self._fh, mode="w", format=tarfile.USTAR_FORMAT)
        self._path = path
        self._index = []

    def _close_shard(self) -> None:
        if self._tar is None:
            return
        self._tar.close()
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        assert self._path is not None
        idx = {"kind": INDEX_KIND, "shard": self._path.name, "samples": self._index}
        with open(str(self._path) + INDEX_SUFFIX, "x", encoding="utf-8") as fh:
            json.dump(idx, fh)
        self.paths.append(self._path)
        self._tar = None

    def write(
        self,
        key: str,
        images: Mapping[str, np.ndarray],
        labels: Mapping[str, np.ndarray],
        meta: Mapping[str, Any],
    ) -> None:
        if "." in key or "/" in key:
            raise ValueError(f"shard key {key!r} may not contain '.' or '/'")
        members: list[tuple[str, bytes]] = []
        for cam, img in images.items():
            members.append((f"{key}.{cam}.png", _png_bytes(img)))
        members.append((f"{key}.keys.npy", _npy_bytes(np.asarray(labels["keys"], dtype=np.int64))))
        members.append((f"{key}.cls.npy", _npy_bytes(np.asarray(labels["cls"], dtype=np.uint8))))
        members.append((f"{key}.free.npy", _npy_bytes(np.asarray(labels["free"], dtype=np.float16))))
        members.append((f"{key}.hid.npy", _npy_bytes(check_hid(labels["keys"], labels.get("hid")))))
        if labels.get("vis") is not None:  # optional: camera-ray visibility keys (metric split only)
            members.append((f"{key}.vis.npy", _npy_bytes(np.asarray(labels["vis"], dtype=np.int64))))
        m = dict(meta)
        m["cams"] = sorted(images)
        m["shard_schema"] = SHARD_SCHEMA
        members.append((f"{key}.meta.json", json.dumps(m, sort_keys=True).encode("utf-8")))
        size = sum(len(b) + 1024 for _, b in members)
        if self._tar is None or (int(self._tar.offset) + size > self.max_bytes and self._index):
            self._close_shard()
            self._open()
        assert self._tar is not None
        entry: dict[str, Any] = {"key": key, "recovery": bool(m.get("recovery")), "members": {}}
        for name, payload in members:
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mode = 0o644
            header = len(info.tobuf(tarfile.USTAR_FORMAT, self._tar.encoding, self._tar.errors))
            data_at = int(self._tar.offset) + header
            self._tar.addfile(info, io.BytesIO(payload))
            entry["members"][name[len(key) + 1 :]] = [data_at, int(info.size)]
        self._index.append(entry)
        self.samples += 1

    def close(self) -> list[Path]:
        self._close_shard()
        return list(self.paths)

    def __enter__(self) -> "ShardWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def _scan_index(path: Path) -> list[dict[str, Any]]:
    """Rebuild the member index from the tar itself (no sidecar)."""
    out: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    with tarfile.open(path, mode="r:") as tar:
        for info in tar:
            if not info.isfile():
                continue
            key, _, rest = info.name.partition(".")
            if key not in out:
                out[key] = {"key": key, "recovery": False, "members": {}}
                order.append(key)
            out[key]["members"][rest] = [int(info.offset_data), int(info.size)]
            if rest == "meta.json":
                meta = json.loads(tar.extractfile(info).read().decode("utf-8"))
                out[key]["recovery"] = bool(meta.get("recovery"))
    return [out[k] for k in order]


def shard_paths(spec: Path | str | Sequence[Path | str]) -> list[Path]:
    """Expand a shard folder or list into ``.tar`` paths. A folder must hold shards."""
    items = [spec] if isinstance(spec, (str, Path)) else list(spec)
    out: list[Path] = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            tars = sorted(p.glob("*.tar"))
            if not tars:
                raise ShardOnlyError(f"{p} holds no .tar shards (loose recordings are not read; build shards first)")
            out.extend(tars)
        elif p.suffix == ".tar" and p.is_file():
            out.append(p)
        else:
            raise ShardOnlyError(f"{p} is not a .tar shard")
    return out


class OccShardDataset:
    """Random access over occupancy shards. Map-style; torch DataLoader friendly."""

    def __init__(self, shards: Path | str | Sequence[Path | str], *, cams: Sequence[str] | None = None) -> None:
        self.paths = shard_paths(shards)
        self.cams = tuple(cams) if cams else None
        self.items: list[tuple[int, dict[str, Any]]] = []
        for si, p in enumerate(self.paths):
            idx_path = Path(str(p) + INDEX_SUFFIX)
            if idx_path.is_file():
                payload = json.loads(idx_path.read_text(encoding="utf-8"))
                if payload.get("kind") != INDEX_KIND:
                    raise ShardOnlyError(f"{idx_path} is not a {INDEX_KIND} index")
                samples = payload["samples"]
            else:
                samples = _scan_index(p)
            self.items.extend((si, s) for s in samples)
        self._fh: dict[int, Any] = {}
        self._pid = os.getpid()

    def __len__(self) -> int:
        return len(self.items)

    def recovery_flags(self) -> np.ndarray:
        return np.array([bool(s["recovery"]) for _, s in self.items], dtype=bool)

    def _read(self, si: int, off: int, size: int) -> bytes:
        if self._pid != os.getpid():  # a forked DataLoader worker gets its own handles
            self._fh, self._pid = {}, os.getpid()
        fh = self._fh.get(si)
        if fh is None:
            fh = open(self.paths[si], "rb")
            self._fh[si] = fh
        fh.seek(off)
        data = fh.read(size)
        if len(data) != size:
            raise OSError(f"short read in {self.paths[si]} at {off}")
        return data

    def raw(self, i: int) -> dict[str, bytes]:
        si, s = self.items[i]
        return {name: self._read(si, off, size) for name, (off, size) in s["members"].items()}

    def __getitem__(self, i: int) -> dict[str, Any]:
        import cv2

        blobs = self.raw(i)
        meta = json.loads(blobs["meta.json"].decode("utf-8"))
        cams = self.cams or tuple(meta["cams"])
        images = {}
        for cam in cams:
            b = blobs.get(f"{cam}.png")
            if b is None:
                raise KeyError(f"sample {self.items[i][1]['key']} has no {cam} frame")
            img = cv2.imdecode(np.frombuffer(b, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"undecodable {cam} frame in {self.items[i][1]['key']}")
            images[cam] = img
        load = lambda n: np.load(io.BytesIO(blobs[n]), allow_pickle=False)  # noqa: E731
        out = {"images": images, "keys": load("keys.npy"), "cls": load("cls.npy"),
               "free": load("free.npy").astype(np.float32), "meta": meta}
        if "vis.npy" in blobs:
            out["vis"] = load("vis.npy")
        if "hid.npy" in blobs:
            out["hid"] = load("hid.npy")
        return out

    def close(self) -> None:
        for fh in self._fh.values():
            fh.close()
        self._fh = {}


# O11: the recorder staggers the rig (front cams every tick, pillars ~1/3,
# repeaters / rear ~1/5 of ticks). A tick is written when ``main`` has a frame
# on it; every other cam contributes its last EARLIER frame by the one shared
# rule ``python.data.cam_hold`` (trainer and live): ages quantised to 15 Hz, no
# look-ahead, black + age -1 past ``HOLD_CAP_S`` (1.5 s), memory reset at a
# session / segment / respawn boundary. A black sector is still a member of the
# sample (zeros) so every sample carries every rig cam.
# O12: no recorded rig (cameras.json nor config/cameras.yaml) fits the
# repeaters (best fit x +-1.2..1.8, y +2.25..2.5, z 0.9 at the search edge; see
# the gvd-visual-audit pass 2). Their depth is NOT turned into labels until the
# mount is measured; their RGB is still model input.
UNRELIABLE_DEPTH_CAMS = ("repeatL", "repeatR")
# O19: map roads within this plan distance of the ego feed the ground layer
# (grid corner is ~57 m away). Road points more than MAP_DZ_MAX_M above / below
# the ego are other decks (over/underpasses), not this ground layer. PROPOSED.
# MAP_DZ_MAX_M is this module's own pre-filter. It is NOT ``spawn_mix.DECK_DZ_M`` (4.0, main) nor
# ``gt_geom.DECK_DZ_M`` (1.5, #291): neither is imported or used here.
MAP_RADIUS_M = 70.0
MAP_DZ_MAX_M = 4.0
MAP_GROUND_Z = 0.2  # ego-frame road surface the camera sees on a flat road: depth on clip000 puts it at ~+0.1 m (z cell 5)
# The map's height is NOT a clip-fitted bias (#298 r2 Fix 4): every sample measures its
# own offset from its own camera surface (``occ_map_labels.surface_deck_roads``).

# Image pose (#298 r2 Fix 1, room ruling): the map is a world-frame truth, so it is put in
# the ego frame of the pose the car had when ``main`` was CAPTURED: the recorder's
# ``cams.main.cap_est`` in the clock it declares in ``cams.main.cap_clock``, interpolated
# between the two adjacent pose reads of one drive that bracket it, in the SAME clock
# (``perf``: the middle of ``ego.pc_before/pc_after``; ``sim_state``: ``ego.sim_t``).
# Never the row pose, never ``row.t`` / ``cams.<cid>.t``, never a fitted lag, never
# extrapolated, never two clocks joined. Anything else fails closed: no map labels on
# that sample (camera labels only, ``meta['map_pose']`` names the reason).
STAMP_FIELDS = ("cap_est", "cap_lo", "cap_hi", "cap_unc_s", "cap_clock")
STAMP_CLOCKS = ("perf", "sim_state")
MAP_POSE_MAX_BRACKET_S = 0.5   # two pose reads further apart than this do not bracket a stamp
MAP_POSE_SEARCH_ROWS = 6
# The stamp is only known to [cap_lo, cap_hi]. If the pose over that window moves the
# ground layer by more than half a voxel in z anywhere on the grid, the sample's map
# layer could be a voxel off: skipped (UNKNOWN), never guessed.
MAP_POSE_LAYER_TOL_M = 0.2


def _fin(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        out = float(v)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _pose_time(row: Mapping[str, Any], clock: str) -> float | None:
    ego = row.get("ego") if isinstance(row.get("ego"), Mapping) else {}
    if clock == "perf":
        a, b = _fin(ego.get("pc_before")), _fin(ego.get("pc_after"))
        return None if a is None or b is None or b < a else 0.5 * (a + b)
    if clock == "sim_state":
        return _fin(ego.get("sim_t"))
    return None


def _same_drive(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    from python.data.cam_hold import respawn_starts

    ia, ib = a.get("i"), b.get("i")
    if isinstance(ia, int) and isinstance(ib, int) and ib != ia + 1:
        return False
    return not respawn_starts(b, a)


def _vec3(v: Any) -> np.ndarray | None:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        return None
    out = [_fin(x) for x in v]
    return None if any(x is None for x in out) else np.asarray(out, np.float64)


def _pose_at(rows: Sequence[Mapping[str, Any]], k: int, t: float, clock: str) -> dict[str, Any] | None:
    """Ego pose at ``t`` (in ``clock``), lerp pos / nlerp dir+up between two adjacent reads of one drive."""
    lo = k
    while lo > 0 and k - lo < MAP_POSE_SEARCH_ROWS and _same_drive(rows[lo - 1], rows[lo]):
        lo -= 1
    hi = k
    while hi + 1 < len(rows) and hi - k < MAP_POSE_SEARCH_ROWS and _same_drive(rows[hi], rows[hi + 1]):
        hi += 1
    pairs = [(j, j) for j in range(lo, hi + 1) if _pose_time(rows[j], clock) == t]  # the stamp IS a pose read
    for j, j1 in pairs + [(j, j + 1) for j in range(lo, hi)]:
        ta, tb = _pose_time(rows[j], clock), _pose_time(rows[j1], clock)
        if ta is None or tb is None or not (ta <= t <= tb) or tb - ta > MAP_POSE_MAX_BRACKET_S:
            continue
        ea, eb = rows[j]["ego"], rows[j1]["ego"]
        pa, pb, da, db = _vec3(ea.get("pos")), _vec3(eb.get("pos")), _vec3(ea.get("dir")), _vec3(eb.get("dir"))
        if pa is None or pb is None or da is None or db is None:
            return None
        w = 0.0 if tb == ta else (t - ta) / (tb - ta)
        ua, ub = _vec3(ea.get("up")), _vec3(eb.get("up"))
        ua = np.array([0.0, 0.0, 1.0]) if ua is None else ua
        ub = np.array([0.0, 0.0, 1.0]) if ub is None else ub
        d, u = da + w * (db - da), ua + w * (ub - ua)
        if np.linalg.norm(d) < 1e-9 or np.linalg.norm(u) < 1e-9:
            return None
        return {"pos": (pa + w * (pb - pa)).tolist(), "dir": (d / np.linalg.norm(d)).tolist(),
                "up": (u / np.linalg.norm(u)).tolist()}
    return None


# Traffic (2 Hz rows, world frame) at main's capture stamp (#298 r3 hidden-cell rule 3): each car
# is lerped between the two traffic rows of one drive that bracket the stamp (pose clock), no
# more than this far apart; a car missing from either row, or no bracket: not boxed.
TRAFFIC_MAX_GAP_S = 0.6
TRAFFIC_SEARCH_ROWS = 24


def _traffic_of(row: Mapping[str, Any]) -> list[Any] | None:
    tags = row.get("tags") if isinstance(row.get("tags"), Mapping) else {}
    tr = tags.get("traffic")
    return list(tr) if isinstance(tr, (list, tuple)) else None


def _traffic_at(rows: Sequence[Mapping[str, Any]], k: int, t: float, clock: str) -> list[dict[str, Any]] | None:
    """World-frame traffic at ``t`` (``clock``), or None when no two traffic rows bracket it."""
    cand = [k]
    j = k
    while j > 0 and k - j < TRAFFIC_SEARCH_ROWS and _same_drive(rows[j - 1], rows[j]):
        j -= 1
        cand.append(j)
    j = k
    while j + 1 < len(rows) and j - k < TRAFFIC_SEARCH_ROWS and _same_drive(rows[j], rows[j + 1]):
        j += 1
        cand.append(j)
    a = b = None
    for j in cand:
        tj = _pose_time(rows[j], clock)
        if tj is None or _traffic_of(rows[j]) is None:
            continue
        if tj <= t and (a is None or tj > a[0]):
            a = (tj, j)
        if tj >= t and (b is None or tj < b[0]):
            b = (tj, j)
    if a is None or b is None or b[0] - a[0] > TRAFFIC_MAX_GAP_S:
        return None
    ta_list, tb_list = _traffic_of(rows[a[1]]), _traffic_of(rows[b[1]])
    if a[1] == b[1]:
        return [dict(c) for c in ta_list if isinstance(c, Mapping)]
    w = (t - a[0]) / (b[0] - a[0])
    by_name = {str(c.get("name")): c for c in tb_list if isinstance(c, Mapping) and c.get("name")}
    out = []
    for ca in ta_list:
        if not isinstance(ca, Mapping) or not ca.get("name"):
            continue
        cb = by_name.get(str(ca["name"]))
        pa, pb = _vec3(ca.get("pos")), _vec3(cb.get("pos")) if cb else None
        if cb is None or pa is None or pb is None:
            continue
        car = dict(ca)
        car["pos"] = (pa + w * (pb - pa)).tolist()
        da, db = _vec3(ca.get("dir")), _vec3(cb.get("dir"))
        if da is not None and db is not None and np.linalg.norm(da + w * (db - da)) > 1e-9:
            car["dir"] = (da + w * (db - da)).tolist()
        out.append(car)
    return out


def image_traffic(rows: Sequence[Mapping[str, Any]], k: int, pose: Mapping[str, Any] | None,
                  cam: str = "main") -> tuple[list[dict[str, Any]], str]:
    """Ego-frame traffic boxes at main's capture stamp, or [] (fail closed) and the reason."""
    from python.train.occ_labels import vehicles_in_ego

    if pose is None:
        return [], "no_image_pose"
    st = rows[k]["cams"][cam]
    tr = _traffic_at(rows, k, float(st["cap_est"]), st["cap_clock"])
    if tr is None:
        return [], "no_traffic_bracket"
    return vehicles_in_ego(tr, pose), f"stamped:{st['cap_clock']}"


def _layer_shift_z(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """Max |z| change of the ground layer's grid points (corners + centre at MAP_GROUND_Z) between ego frames a and b."""
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import world_to_ego

    xs, ys = (G.x_min, 0.0, G.x_max), (G.y_min, 0.0, G.y_max)
    pa = np.array([[x, y, MAP_GROUND_Z] for x in xs for y in ys])
    f = np.asarray(a["dir"], np.float64)
    u = np.asarray(a["up"], np.float64)
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    world = np.asarray(a["pos"], np.float64) + pa @ np.stack([r, f, u])
    pb = world_to_ego(world, b["pos"], b["dir"], b["up"])
    return float(np.abs(pb[:, 2] - pa[:, 2]).max())


def image_pose(rows: Sequence[Mapping[str, Any]], k: int, cam: str = "main") -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """(ego pose at ``rows[k]``'s ``cam`` capture stamp, or None; info). See STAMP_FIELDS / STAMP_CLOCKS."""
    cams = rows[k].get("cams") if isinstance(rows[k].get("cams"), Mapping) else {}
    st = cams.get(cam) if isinstance(cams, Mapping) else None
    st = st if isinstance(st, Mapping) else {}
    if _fin(st.get("cap_est")) is None:
        return None, {"map_pose": "no_cap_est"}
    clock = st.get("cap_clock")
    if clock not in STAMP_CLOCKS:
        return None, {"map_pose": "clock_mismatch"}
    est, c_lo, c_hi, unc = (_fin(st.get(f)) for f in ("cap_est", "cap_lo", "cap_hi", "cap_unc_s"))
    if c_lo is None or c_hi is None or unc is None or unc < 0 or not (c_lo <= est <= c_hi):
        return None, {"map_pose": "bad_bracket"}
    ego = _pose_at(rows, k, est, clock)
    if ego is None:
        return None, {"map_pose": "no_bracket"}
    info: dict[str, Any] = {"map_pose": f"stamped:{clock}", "map_cap_unc_s": unc}
    t_row = _pose_time(rows[k], clock)
    if t_row is not None:
        info["map_pose_lag_s"] = round(t_row - est, 6)  # row pose read minus capture: what the row pose would be off by
    shift = 0.0
    for t in (c_lo, c_hi):
        e2 = _pose_at(rows, k, t, clock)
        if e2 is None:
            return None, {"map_pose": "no_bracket_window"}
        shift = max(shift, _layer_shift_z(ego, e2))
    info["map_layer_shift_m"] = round(shift, 4)
    if shift > MAP_POSE_LAYER_TOL_M:
        return None, dict(info, map_pose="pose_uncertain")
    return ego, info


class RigError(ValueError):
    """The recording's rig is missing, empty or partial; shards are not built from a guess."""


def recording_rig(
    root: Path | str,
    cams_cfg: Mapping[str, Any] | None,
    *,
    allow_yaml_rig: bool = False,
    need: Sequence[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Rig geometry for one recording: its own ``cameras.json`` (what the recorder
    actually mounted). Fails closed:

    * no ``cameras.json``: ``RigError``, unless ``allow_yaml_rig`` (explicit; then
      the yaml ``cams_cfg`` is used and the source is ``"yaml_fallback"``);
    * a ``cameras.json`` that is empty, or lacks any camera in ``need`` (default:
      all 8 rig cams): ``RigError`` naming the missing ids. Never falls back to
      the yaml for a file that exists, never shrinks the rig.
    """
    import logging

    from python.perception.occ_geometry import cam_from_sidecar, rig_cams
    from python.sensors.cameras import CAM_IDS

    need = tuple(CAM_IDS if need is None else need)
    path = Path(root) / "cameras.json"
    if not path.is_file():
        if not allow_yaml_rig:
            raise RigError(f"{path} is missing: the recording's mounted rig is unknown. "
                           "Pass allow_yaml_rig=True (CLI --allow-yaml-rig) to project with the yaml rig instead.")
        if cams_cfg is None:
            raise RigError(f"{path} is missing and no yaml rig config was given")
        logging.getLogger(__name__).warning("%s has no cameras.json; projecting with the yaml rig (explicit)", root)
        geo = {c.cam_id: c for c in rig_cams(cams_cfg)}
        lost = [c for c in need if c not in geo]
        if lost:
            raise RigError(f"yaml rig lacks cameras {lost}")
        return geo, "yaml_fallback"
    payload = json.loads(path.read_text(encoding="utf-8"))
    recs = payload.get("cameras") if isinstance(payload, Mapping) else None
    if not isinstance(recs, list) or not recs:
        raise RigError(f"{path} lists no cameras")
    geo = {}
    for r in recs:
        if not isinstance(r, Mapping) or "id" not in r:
            raise RigError(f"{path} has a camera record without an id: {r!r}")
        if str(r["id"]) in CAM_IDS:
            geo[str(r["id"])] = cam_from_sidecar(r)
    lost = [c for c in need if c not in geo]
    if lost:
        raise RigError(f"{path} lacks rig cameras {lost} (has {sorted(geo)}); "
                       "build a smaller rig only explicitly, with rgb_cams")
    return geo, "cameras.json"


def recording_map_name(root: Path | str, rows: Sequence[Mapping[str, Any]] = ()) -> str | None:
    """Map of a recording: a row's ``map``, else ``clip_tags.json`` / ``collect.json`` ``map``."""
    for row in rows:
        name = row.get("map") if isinstance(row, Mapping) else None
        if isinstance(name, str) and name:
            return name
    for fname in ("clip_tags.json", "collect.json"):
        path = Path(root) / fname
        if path.is_file():
            try:
                name = json.loads(path.read_text(encoding="utf-8")).get("map")
            except (ValueError, AttributeError):
                continue
            if isinstance(name, str) and name:
                return name
    return None


def _seg_point_dist(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(S,) distance from the point ``pt`` (2,) to each segment a[i]->b[i]."""
    d = b - a
    L2 = np.maximum((d ** 2).sum(-1), 1e-12)
    t = np.clip(((pt[None, :] - a) * d).sum(-1) / L2, 0.0, 1.0)
    return np.hypot(*(a + t[:, None] * d - pt[None, :]).T)


def map_roads_near(polys: Sequence[Any], ego: Mapping[str, Any] | None) -> list[Any] | None:
    """World ``RoadPoly`` list -> ego-frame ``MapRoad`` runs near the ego on its deck.

    None when the row has no pose (no map labels for that tick)."""
    from python.train.occ_labels import world_to_ego
    from python.train.occ_map_labels import MapRoad

    if not isinstance(ego, Mapping) or ego.get("pos") is None or ego.get("dir") is None:
        return None
    pos = np.asarray(ego["pos"], dtype=np.float64)
    out = []
    for p in polys:
        xy = np.asarray(p.xy, dtype=np.float64).reshape(-1, 2)
        if xy.shape[0] < 2:
            continue
        zs = getattr(p, "z", None)
        z = np.array([np.nan if v is None else float(v) for v in zs]) if zs is not None else np.full(len(xy), np.nan)
        deck = np.isnan(z) | (np.abs(z - pos[2]) <= MAP_DZ_MAX_M)
        # keep a segment when the SEGMENT is near (not just an end): a long one can cross the grid with both ends outside
        near_seg = _seg_point_dist(pos[:2], xy[:-1], xy[1:]) <= MAP_RADIUS_M + float(p.width_m)
        seg = near_seg & deck[:-1] & deck[1:]
        if not seg.any():
            continue
        keep = np.zeros(len(xy), bool)
        keep[:-1] |= seg
        keep[1:] |= seg
        edges = np.flatnonzero(np.diff(np.concatenate([[0], keep.astype(np.int8), [0]])))
        for a, b in zip(edges[::2], edges[1::2]):
            if b - a < 2:
                continue
            zz = np.nan_to_num(z[a:b], nan=float(pos[2]))
            e = world_to_ego(np.concatenate([xy[a:b], zz[:, None]], 1), pos, ego["dir"], ego.get("up"))
            ez = np.where(np.isnan(z[a:b]), np.nan, e[:, 2])  # a point with no height stays unknown (not the ego's z)
            out.append(MapRoad(e[:, :2], float(p.width_m), None if np.isnan(ez).all() else ez))
    return out


def map_deck_roads(roads: Sequence[Any], surface: Any) -> list[Any]:
    """The map roads that are on the ego's deck, at the height THIS sample's camera sees.

    The ONE seam for the map's height source. Today: ``surface_deck_roads`` (each road's
    offset and band from the sample's own ``camera_surface``; a piece the camera does not
    support is not returned, so its cells are UNKNOWN, never drivable at a guess). #291's
    public ``gt_geom`` ground helper (centreline z, then past-pose slope) replaces the
    body here and nowhere else; the camera-support gate stays.
    """
    from python.train.occ_map_labels import surface_deck_roads

    return surface_deck_roads(roads, surface, ground_z=MAP_GROUND_Z)


def drop_free_in_labelled(free: Any, keys: Any) -> np.ndarray:
    """float16 ``free`` points (ego frame) minus those inside a labelled cell (``keys``), as in ``build_occ_labels``.

    Judged at the STORED precision (float16): a point on a cell boundary can move into
    the labelled cell on the cast, so the check must see the cast value."""
    from python.perception.occ_geometry import DEFAULT_GRID

    fr = np.asarray(free).astype(np.float16)
    if not fr.size:
        return fr
    return fr[~np.isin(DEFAULT_GRID.keys_of(fr.astype(np.float64)), np.asarray(keys, np.int64))]


def recording_to_shards(
    root: Path | str,
    out_dir: Path | str,
    cams_cfg: Mapping[str, Any] | None,
    *,
    rgb_cams: Sequence[str] | None = None,
    max_bytes: int = SHARD_MAX_BYTES,
    limit: int | None = None,
    label_skip_cams: Sequence[str] = UNRELIABLE_DEPTH_CAMS,
    map_labels: bool = True,
    roads: Sequence[Any] | None = None,
    allow_yaml_rig: bool = False,
) -> list[Path]:
    """Offline: one recording's loose frames + depth/sem/traffic -> shards.

    * Rig: the recording's ``cameras.json``, which must list every ``rgb_cams``
      camera (default all 8). Missing / empty / partial raises ``RigError``; the
      yaml ``cams_cfg`` is used only for a missing file and only with
      ``allow_yaml_rig`` (``meta['rig_source']`` says which).
    * A tick is written when ``main`` has a frame on it (``main`` is never held).
      Every other ``rgb_cams`` cam is picked by ``cam_hold`` (the live rule): its
      last earlier frame, age quantised to 15 Hz, no look-ahead, black past 1.5 s,
      forgotten at a session / segment / respawn. Every sample carries every cam;
      a black one is zeros with age -1. ``meta['cam_age_s']`` is the age (-1 =
      black), ``['cam_age_ticks']`` the rows since the source frame (-1 = black),
      ``['cams_black']`` the black cams.
    * Labels use only the ``<cam>_depth`` / ``<cam>_sem`` planes recorded on that
      tick (a held plane is from another pose), minus ``label_skip_cams``. A
      tick with no plane is not written.
    * ``map_labels``: the flat map ground layer (``occ_map_labels``), placed at the pose
      of main's capture stamp (``image_pose``; no stamp / bad clock / no bracket /
      pose uncertain over [cap_lo, cap_hi]: no map labels, ``meta['map_pose']`` says
      why), on the ego's deck at the height the sample's own depth measures
      (``map_deck_roads``), minus road pieces the image contradicts, minus cells a
      camera ray passes below (``map_visibility``); the camera wins every cell it
      labelled (``merge_targets_hid``). Everything dropped is UNKNOWN (not written).
    * Traffic boxes are placed at the same capture stamp (``image_traffic``); no
      stamp / no traffic bracket: no boxes (``meta['traffic_pose']``).
    * Every key carries ``hid`` (shard schema 2): 0 seen, 1 hidden (beyond a ray's
      first hit), 2 out_of_view (``occ_labels.ray_state``). ``roads`` overrides the road dump resolved from the recording's
      map. ``meta['map_labels']`` is False when it cannot be built.
    """
    import logging

    from python.data.cam_hold import HOLD_CAP_S, NO_FRAME_AGE, CamHold, respawn_starts, row_now
    from python.data.raw_frames import read_image_file
    from python.data.strip_writer import read_state_jsonl
    from python.perception.occ_geometry import DEFAULT_GRID
    from python.sensors.cameras import CAM_IDS
    from python.train.occ_labels import build_occ_labels
    from python.train.occ_map_labels import OTHER_REACH_M, build_map_labels, camera_surface, map_visibility, merge_targets_hid
    from python.train.sensor_aux import read_sem_classes

    log = logging.getLogger(__name__)
    root = Path(root)
    want = tuple(rgb_cams) if rgb_cams else tuple(CAM_IDS)
    geo, rig_source = recording_rig(root, cams_cfg, allow_yaml_rig=allow_yaml_rig, need=want)
    skip = tuple(c for c in label_skip_cams if c in geo)
    sem_classes = read_sem_classes(root)
    rows = read_state_jsonl(root / "state.jsonl")
    map_name = None
    if map_labels and roads is None:
        map_name = recording_map_name(root, rows)
        if map_name:
            from python.collect.road_dump import load_road_dump
            from python.collect.spawn_mix import spawn_roads_path

            path = spawn_roads_path(map_name)
            roads = load_road_dump(path)[0] if path else None
        if not roads:
            log.warning("%s: no road dump for map %r; shards carry camera labels only", root, map_name)
    hold = CamHold(tuple(dict.fromkeys(("main",) + want)))  # main's stamp is the tick's "now"
    prev: Mapping[str, Any] | None = None
    with ShardWriter(out_dir, max_bytes=max_bytes) as w:
        for k, row in enumerate(rows):
            if limit is not None and w.samples >= int(limit):
                break
            if respawn_starts(row, prev):
                hold.reset()  # a frame from before a respawn / new session is never shown after it
            prev = row
            files = row.get("cams") or {}
            def path_of(name: str) -> Path | None:
                ent = files.get(name)
                f = ent.get("file") if isinstance(ent, Mapping) else None
                return (root / f) if f else None
            def t_of(name: str) -> float | None:
                ent = files.get(name)
                t = ent.get("t") if isinstance(ent, Mapping) else None
                return float(t) if t is not None else (float(row["t"]) if row.get("t") is not None else None)
            for cam in hold.cams:
                p = path_of(cam)
                if cam in want:
                    img = read_image_file(p) if p else None
                    got = (k, img) if img is not None else None
                else:  # main outside rgb_cams: only its stamp matters
                    got = (k, None) if p else None
                if got is not None:
                    hold.note(cam, t_of(cam), got)
            picks = hold.pick(row_now(row))
            if picks["main"][0] is None:
                continue  # no main frame on this tick (main is never held): not written
            planes = {}
            for cam in geo:
                if cam in skip:
                    continue
                dp, sp = path_of(f"{cam}_depth"), path_of(f"{cam}_sem")
                d = read_image_file(dp) if dp else None
                if d is None:
                    continue
                s = read_image_file(sp) if sp else None
                planes[cam] = (d, s)
            if not planes:
                continue
            imgs, age_s, age_ticks, black = {}, {}, {}, []
            for cam in want:
                frame, age = picks[cam]
                if frame is None:
                    c = geo[cam]
                    imgs[cam], age_s[cam], age_ticks[cam] = np.zeros((int(c.height), int(c.width), 3), np.uint8), NO_FRAME_AGE, -1
                    black.append(cam)
                else:
                    imgs[cam], age_s[cam], age_ticks[cam] = frame[1], float(age), k - frame[0]
            pose, pinfo = image_pose(rows, k)  # the pose at main's capture stamp, or None (fail closed)
            veh, traffic_pose = image_traffic(rows, k, pose)  # traffic at that stamp too, never at row.t
            lab = build_occ_labels(planes, geo, sem_classes=sem_classes, vehicles=veh,
                                   rng=np.random.default_rng(int(row.get("i") or 0)))
            arrays = lab.as_arrays()
            meta = {"traffic_pose": traffic_pose, "traffic_boxes": len(veh),"t": row.get("t"), "i": row.get("i"), "session": row.get("session"),
                    "recovery": is_recovery(row), "label_cams": list(lab.cams), "label_cams_skipped": list(skip),
                    "rig_source": rig_source, "cam_age_s": age_s, "cam_age_ticks": age_ticks,
                    "cams_black": black, "hold_cap_s": HOLD_CAP_S, "map_labels": False, "map_name": map_name}
            near = None
            if map_labels and roads:
                meta.update(pinfo)
                near = map_roads_near(roads, pose) if pose is not None else None
            if near is not None:
                lplanes = {c: planes[c] for c in lab.cams}
                surf = camera_surface(lplanes, geo, sem_classes=sem_classes, ground_z=MAP_GROUND_Z)
                ml, ml_hid = map_visibility(build_map_labels(map_deck_roads(near, surf), ground_z=MAP_GROUND_Z,
                                                             reach_m=OTHER_REACH_M, caps=False), lplanes, geo)
                drv = ml.drivable_keys
                arrays["keys"], arrays["cls"], arrays["hid"] = merge_targets_hid(arrays["keys"], arrays["cls"], arrays["hid"],
                                                                                 ml, ml_hid)
                arrays["free"] = drop_free_in_labelled(arrays["free"], arrays["keys"])
                nx, ny, _ = DEFAULT_GRID.shape
                dh = ml_hid[ml.cls == 1]
                meta.update(map_labels=True, map_drivable=int(drv.size), map_cells=int(ml.keys.size),
                            map_unknown_cells=int(nx * ny - ml.keys.size),
                            map_drivable_hidden=int((dh == 1).sum()), map_drivable_out_of_view=int((dh == 2).sum()))
            w.write(f"{root.name.replace('.', '_')}_{int(row.get('i') or 0):08d}", imgs, arrays, meta)
    return w.paths


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m python.data.occ_shards <recording> <out_dir>``: offline shard build."""
    import argparse

    import yaml

    ap = argparse.ArgumentParser(description="recording (loose frames + depth/sem) -> occupancy tar shards")
    ap.add_argument("recording", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--cameras", type=Path, default=Path(__file__).resolve().parents[2] / "config" / "cameras.yaml",
                    help="yaml rig, read only with --allow-yaml-rig")
    ap.add_argument("--allow-yaml-rig", action="store_true",
                    help="a recording WITHOUT cameras.json is projected with the yaml rig (default: refuse)")
    ap.add_argument("--rgb-cams", default="", help="comma list; default all 8 rig cams")
    ap.add_argument("--max-mb", type=int, default=SHARD_MAX_BYTES // 2 ** 20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-map", action="store_true", help="camera labels only (no map ground layer)")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.cameras.read_text(encoding="utf-8")) if a.allow_yaml_rig else None
    rgb = [c for c in a.rgb_cams.split(",") if c] or None
    paths = recording_to_shards(a.recording, a.out_dir, cfg, rgb_cams=rgb, max_bytes=a.max_mb * 2 ** 20, limit=a.limit,
                                map_labels=not a.no_map, allow_yaml_rig=a.allow_yaml_rig)
    n = sum(len(_scan_index(p)) for p in paths) if paths else 0
    print(json.dumps({"shards": [str(p) for p in paths], "samples": n}))
    return 0 if paths else 1


if __name__ == "__main__":
    raise SystemExit(main())
