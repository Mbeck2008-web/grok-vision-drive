#!/usr/bin/env python3
"""8-camera rig calibration validator (pure NumPy + stdlib, offline, no torch / safety imports).

Audits a GVD ``cameras.json`` (optionally ``state.jsonl`` + raw frame dirs) for:

1. schema & finiteness: structure, bool-as-number, NaN/Inf, FOV / resolution ranges,
   unit + orthogonal ``direction``/``up``, right-handed basis, agreement with the
   repo's ``yaw_pitch_to_dir_up`` (``python/sensors/cameras.py``) and pinhole ``fy``;
2. L/R mirror symmetry of ``...L``/``...R`` pairs (lateral mirror, lon/up match,
   yaw sign mirror incl. wrap, pitch / FOV / resolution match, side placement);
3. exact 360 deg horizontal-coverage map by interval union (no binning): covered
   degrees, blind-spot intervals, adjacent seam overlaps / gaps, redundant cameras;
4. optional ``state.jsonl`` + frame audit: JSON validity, finite numbers, monotonic
   ``t``/``i``, camera dirs, PNG/JPEG/NPY header dimensions vs ``resolution``,
   per-row ``cams`` entries vs declared files / shape.

Conventions (verified on ``config/cameras.yaml`` + clip015 ``cameras.json``):
GVD vehicle frame ``+X right, +Y forward, +Z up`` (metres); ``yaw_deg`` positive =
clockwise seen from above (right), 0 = forward, rear = 180; ``pitch_deg`` positive =
up; ``fov_v`` is the VERTICAL FOV (BeamNGpy ``field_of_view_y``);
``direction = (sin y cos p, cos y cos p, sin p)``, ``up = (-sin y sin p, -cos y sin p, cos p)``.
``chase`` (``recording_only: true``) is not part of the rig: excluded from coverage
and its missing raw dir is not an error.

Usage::

    python python/sensors/cam_rig_validator.py <cameras.json> [--state-jsonl F] [--frames-dir D]
        [--json] [--strict] [--pos-tol M] [--angle-tol DEG] [--min-overlap DEG] [--max-blind DEG]

Exit codes: 0 pass, 1 validation failure, 2 IO / usage error.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCHEMA = "gvd_cam_rig_validator/1"
LAT, LON, UP = 0, 1, 2  # pos_m axes: +X right, +Y forward, +Z up
REQUIRED_RIG_IDS = ("narrow", "main", "wide", "pillarL", "pillarR", "repeatL", "repeatR", "rear")


# --------------------------------------------------------------------------- repo convention
def yaw_pitch_to_dir_up(yaw_deg: float, pitch_deg: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Exact copy of ``python/sensors/cameras.py:yaw_pitch_to_dir_up`` (kept local so the CLI
    runs standalone; the test suite cross-checks it against the repo function)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    dx = math.sin(yaw) * math.cos(pitch)
    dy = math.cos(yaw) * math.cos(pitch)
    dz = math.sin(pitch)
    ux = -math.sin(yaw) * math.sin(pitch)
    uy = -math.cos(yaw) * math.sin(pitch)
    uz = math.cos(pitch)
    return (dx, dy, dz), (ux, uy, uz)


def wrap180(a: float) -> float:
    """Wrap degrees into (-180, 180]. Non-finite input is returned unchanged (never raises)."""
    if not math.isfinite(a):
        return a
    w = math.fmod(a + 180.0, 360.0)
    if w <= 0.0:
        w += 360.0
    return w - 180.0


def hfov_from_vfov(vfov_deg: float, width: float, height: float) -> float:
    """Horizontal FOV for square pixels: 2*atan(tan(vfov/2) * W/H)."""
    return 2.0 * math.degrees(math.atan(math.tan(math.radians(vfov_deg) / 2.0) * (float(width) / float(height))))


# --------------------------------------------------------------------------- report types
@dataclass
class Issue:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    camera: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CameraSpec:
    id: str
    pos_m: tuple[float, float, float]
    yaw_deg: float
    pitch_deg: float
    fov_v: float
    width: int
    height: int
    hfov_deg: float
    recording_only: bool = False
    yaw_source: str = "yaw_deg"
    fov_source: str = "fov_v"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pos_m"] = list(self.pos_m)
        return d


@dataclass
class Tolerances:
    pos_tol_m: float = 0.01
    angle_tol_deg: float = 0.1
    unit_tol: float = 1e-3
    ortho_tol: float = 1e-3
    basis_tol_deg: float = 0.1
    cmp_eps: float = 1e-9  # float slack on "<= tolerance" comparisons
    intrinsics_rel_tol: float = 1e-3
    min_overlap_deg: float = 0.0  # seams with overlap <= this are degenerate
    max_blind_deg: float = 0.0  # blind spots wider than this fail
    eps_deg: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    source: str
    ok: bool = True
    issues: list[Issue] = field(default_factory=list)
    cameras: list[CameraSpec] = field(default_factory=list)
    symmetry: list[dict[str, Any]] = field(default_factory=list)
    unpaired_side_cameras: list[str] = field(default_factory=list)
    coverage: dict[str, Any] | None = None
    state_audit: dict[str, Any] | None = None
    frames_audit: dict[str, Any] | None = None
    tolerances: Tolerances = field(default_factory=Tolerances)
    strict: bool = False

    def add(self, severity: str, code: str, message: str, camera: str | None = None) -> None:
        self.issues.append(Issue(severity, code, message, camera))

    def finalize(self) -> "ValidationReport":
        bad = {"error", "warning"} if self.strict else {"error"}
        self.ok = not any(i.severity in bad for i in self.issues)
        return self

    def counts(self) -> dict[str, int]:
        out = {"error": 0, "warning": 0, "info": 0}
        for i in self.issues:
            out[i.severity] = out.get(i.severity, 0) + 1
        return out

    def codes(self, severity: str | None = None) -> list[str]:
        return [i.code for i in self.issues if severity is None or i.severity == severity]

    def to_dict(self) -> dict[str, Any]:
        return _json_safe({
            "schema": SCHEMA,
            "source": self.source,
            "ok": self.ok,
            "strict": self.strict,
            "counts": self.counts(),
            "issues": [i.to_dict() for i in self.issues],
            "cameras": [c.to_dict() for c in self.cameras],
            "symmetry": self.symmetry,
            "unpaired_side_cameras": self.unpaired_side_cameras,
            "coverage": self.coverage,
            "state_audit": self.state_audit,
            "frames_audit": self.frames_audit,
            "tolerances": self.tolerances.to_dict(),
        })


def _json_safe(v: Any) -> Any:
    """Replace non-finite floats with None so the report is always strict-JSON serialisable."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return v


class RigIOError(Exception):
    """File missing / unreadable (CLI exit 2)."""


# --------------------------------------------------------------------------- helpers
def _finite(v: Any) -> bool:
    try:
        return math.isfinite(float(v))
    except (OverflowError, ValueError):
        return False


def _bad_number_code(v: Any) -> str:
    """Error code for an invalid numeric field: type (bool/str/...), non_finite (NaN/Inf), else range."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return "type"
    if not _finite(v):
        return "non_finite"
    return "range"


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(rep: ValidationReport, v: Any, what: str, cam: str | None) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        rep.add("error", "type", f"{what} must be a number, got {type(v).__name__} {v!r}", cam)
        return None
    if not _finite(v):
        rep.add("error", "non_finite", f"{what} is not finite ({v!r})", cam)
        return None
    return float(v)


def _vec3(rep: ValidationReport, v: Any, what: str, cam: str | None) -> np.ndarray | None:
    if not isinstance(v, (list, tuple)) or len(v) != 3:
        rep.add("error", "type", f"{what} must be a 3-element list", cam)
        return None
    vals = [_num(rep, x, f"{what}[{k}]", cam) for k, x in enumerate(v)]
    if any(x is None for x in vals):
        return None
    return np.array(vals, dtype=np.float64)


def _angle_between_deg(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0 or not (math.isfinite(na) and math.isfinite(nb)):
        return float("nan")
    c = float(np.dot(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def load_json_file(path: str | Path) -> Any:
    p = Path(path)
    if not p.is_file():
        raise RigIOError(f"file not found: {p}")
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise RigIOError(f"cannot read {p}: {e}") from e
    # NaN / Infinity literals are kept as floats so the finiteness checks report them.
    return json.loads(text, parse_constant=lambda n: float(n))


# --------------------------------------------------------------------------- 1. schema
def _parse_camera(rep: ValidationReport, entry: Any, idx: int, tol: Tolerances) -> CameraSpec | None:
    if not isinstance(entry, dict):
        rep.add("error", "schema", f"cameras[{idx}] is not an object")
        return None
    cid = entry.get("id")
    if not isinstance(cid, str) or not cid:
        rep.add("error", "schema", f"cameras[{idx}] missing string 'id'")
        return None
    pos = _vec3(rep, entry.get("pos_m", entry.get("pos")), "pos_m", cid)

    res = entry.get("resolution", entry.get("live_res"))
    w = h = None
    if not isinstance(res, (list, tuple)) or len(res) != 2:
        rep.add("error", "schema", "resolution must be [width, height]", cid)
    else:
        ok = True
        for k, v in zip(("width", "height"), res):
            if isinstance(v, bool) or not isinstance(v, int):
                rep.add("error", "resolution", f"{k} must be an int, got {type(v).__name__} {v!r}", cid)
                ok = False
            elif v <= 0:
                rep.add("error", "resolution", f"{k} must be > 0, got {v}", cid)
                ok = False
        if ok:
            w, h = int(res[0]), int(res[1])

    direction = _vec3(rep, entry["direction"], "direction", cid) if "direction" in entry else None
    upv = _vec3(rep, entry["up"], "up", cid) if "up" in entry else None
    if "direction" not in entry:
        rep.add("warning", "missing_direction", "no 'direction'; yaw/pitch cross-check skipped", cid)
    if "up" not in entry:
        rep.add("warning", "missing_up", "no 'up'; basis check skipped", cid)

    yaw = pitch = None
    yaw_source = "yaw_deg"
    if "yaw_deg" in entry:
        yaw = _num(rep, entry["yaw_deg"], "yaw_deg", cid)
    if "pitch_deg" in entry:
        pitch = _num(rep, entry["pitch_deg"], "pitch_deg", cid)
    if ("yaw_deg" not in entry or "pitch_deg" not in entry) and direction is not None:
        n = float(np.linalg.norm(direction))
        if n > 0 and math.isfinite(n):
            d = direction / n
            horiz = math.hypot(float(d[0]), float(d[1]))
            if "yaw_deg" not in entry:
                yaw = math.degrees(math.atan2(float(d[0]), float(d[1])))
                yaw_source = "derived_from_direction"
                rep.add("info", "derived_yaw", f"yaw_deg missing; derived {yaw:.3f} from direction", cid)
            if "pitch_deg" not in entry:
                pitch = math.degrees(math.atan2(float(d[2]), horiz))
                rep.add("info", "derived_pitch", f"pitch_deg missing; derived {pitch:.3f} from direction", cid)
    if yaw is None and "yaw_deg" not in entry and direction is None:
        rep.add("error", "schema", "neither yaw_deg nor direction present", cid)
    if pitch is None and "pitch_deg" not in entry and direction is None:
        rep.add("error", "schema", "neither pitch_deg nor direction present", cid)

    fov = None
    fov_source = "fov_v"
    if "fov_v" in entry:
        fov = _num(rep, entry["fov_v"], "fov_v", cid)
    else:
        intr = entry.get("intrinsics")
        fy = intr.get("fy") if isinstance(intr, dict) else None
        if _is_number(fy) and _finite(fy) and fy > 0 and h:
            fov = 2.0 * math.degrees(math.atan((h / 2.0) / float(fy)))
            fov_source = "derived_from_intrinsics_fy"
            rep.add("info", "derived_fov", f"fov_v missing; derived {fov:.3f} from intrinsics.fy", cid)
        else:
            rep.add("error", "schema", "fov_v missing and not derivable from intrinsics.fy", cid)
    if fov is not None and not (0.0 < fov < 180.0):
        rep.add("error", "fov_range", f"fov_v must be in (0, 180), got {fov}", cid)
        fov = None

    if direction is not None:
        n = float(np.linalg.norm(direction))
        if abs(n - 1.0) > tol.unit_tol:
            rep.add("error", "dir_not_unit", f"|direction| = {n:.6f}, expected 1", cid)
        if n == 0.0:
            direction = None
    if upv is not None:
        n = float(np.linalg.norm(upv))
        if abs(n - 1.0) > tol.unit_tol:
            rep.add("error", "up_not_unit", f"|up| = {n:.6f}, expected 1", cid)
        if n == 0.0:
            upv = None
    if direction is not None and upv is not None:
        nd, nu = direction / np.linalg.norm(direction), upv / np.linalg.norm(upv)
        dot = float(np.dot(nd, nu))
        if abs(dot) > tol.ortho_tol:
            rep.add("error", "not_orthogonal", f"dot(direction, up) = {dot:.6f}, expected 0", cid)
        right = np.cross(nd, nu)  # image-right = direction x up in the GVD frame
        # (right, up, -forward): OpenCV-style camera axes expressed in a right-handed world frame
        det = float(np.linalg.det(np.stack([right, nu, -nd])))
        if not det > 0.0:
            rep.add("error", "left_handed", f"basis (right, up, -dir) has det {det:.6f} <= 0", cid)
        # image-right must point to the camera's right: horizontal part of (cos yaw, -sin yaw).
        # Catches a rolled-180 (up flipped) camera, which keeps det > 0 but is upside down.
        if yaw is not None and abs(dot) <= tol.ortho_tol:
            yr = math.radians(yaw)
            side = float(right[LAT]) * math.cos(yr) - float(right[LON]) * math.sin(yr)
            horiz = math.hypot(float(right[LAT]), float(right[LON]))
            if horiz > 1e-6 and side < -tol.ortho_tol:
                rep.add("error", "left_handed",
                        f"image-right axis points to the camera's left (side projection {side:.4f}); rolled 180?", cid)
        if abs(dot) <= tol.ortho_tol and abs(float(right[UP])) > 1e-3:
            rep.add("warning", "roll", f"camera right axis has Z component {right[UP]:.4f} (roll != 0)", cid)
    # cross-check whenever at least one of yaw_deg / pitch_deg was given; the other angle, if omitted,
    # is the value derived from direction, so the check reduces to the provided angle(s).
    if (direction is not None and yaw is not None and pitch is not None
            and ("yaw_deg" in entry or "pitch_deg" in entry)):
        ed, eu = yaw_pitch_to_dir_up(yaw, pitch)
        a = _angle_between_deg(direction, np.array(ed))
        if not (a <= tol.basis_tol_deg):
            rep.add("error", "dir_mismatch", f"direction is {a:.3f} deg from yaw_pitch_to_dir_up({yaw}, {pitch})", cid)
        if upv is not None:
            b = _angle_between_deg(upv, np.array(eu))
            if not (b <= tol.basis_tol_deg):
                rep.add("error", "up_mismatch", f"up is {b:.3f} deg from yaw_pitch_to_dir_up({yaw}, {pitch})", cid)

    intr = entry.get("intrinsics")
    if isinstance(intr, dict):
        for k in ("fx", "fy"):
            v = intr.get(k)
            if k == "fy" and fov_source == "fov_v":
                continue  # handled below (also compared with fov_v)
            if v is None:
                continue
            if not _is_number(v) or not _finite(v):
                rep.add("error", _bad_number_code(v), f"intrinsics.{k} invalid: {v!r}", cid)
            elif float(v) <= 0:
                rep.add("error", "range", f"intrinsics.{k} must be > 0, got {v}", cid)
        for k in ("cx", "cy"):
            v = intr.get(k)
            if v is not None and (not _is_number(v) or not _finite(v)):
                rep.add("error", _bad_number_code(v), f"intrinsics.{k} invalid: {v!r}", cid)
    if isinstance(intr, dict) and fov is not None and h and fov_source == "fov_v":
        fy = intr.get("fy")
        if _is_number(fy) and _finite(fy) and fy > 0:
            exp = (h / 2.0) / math.tan(math.radians(fov) / 2.0)
            if abs(float(fy) - exp) > tol.intrinsics_rel_tol * exp:
                rep.add("warning", "intrinsics_fov", f"intrinsics.fy {fy} != {exp:.4f} from fov_v/height", cid)
        elif fy is not None:
            rep.add("error", _bad_number_code(fy) if not (_is_number(fy) and _finite(fy)) else "range",
                    f"intrinsics.fy invalid: {fy!r}", cid)

    for k in ("near_m", "far_m"):
        if k in entry:
            v = _num(rep, entry[k], k, cid)
            if v is not None and v <= 0:
                rep.add("error", "range", f"{k} must be > 0, got {v}", cid)
    if all(_is_number(entry.get(k)) and _finite(entry.get(k)) for k in ("near_m", "far_m")):
        if float(entry["near_m"]) >= float(entry["far_m"]):
            rep.add("error", "range", "near_m must be < far_m", cid)

    rec_only = entry.get("recording_only", False)
    if not isinstance(rec_only, bool):
        rep.add("error", "type", f"recording_only must be bool, got {rec_only!r}", cid)
        rec_only = False
    if cid == "chase":
        rec_only = True

    if pos is None or yaw is None or pitch is None or fov is None or w is None or h is None:
        return None
    return CameraSpec(cid, (float(pos[0]), float(pos[1]), float(pos[2])), yaw, pitch, fov, w, h,
                      hfov_from_vfov(fov, w, h), bool(rec_only), yaw_source, fov_source)


def parse_cameras(rep: ValidationReport, data: Any) -> list[CameraSpec]:
    tol = rep.tolerances
    if isinstance(data, dict):
        if "cameras" not in data:
            rep.add("error", "schema", "top-level object has no 'cameras'")
            return []
        kind = data.get("kind")
        if kind is not None and kind != "gvd_raw_cameras":
            rep.add("warning", "kind", f"unexpected kind {kind!r}")
        cams = data["cameras"]
    elif isinstance(data, list):
        cams = data
    else:
        rep.add("error", "schema", f"top-level JSON must be object or list, got {type(data).__name__}")
        return []
    if isinstance(cams, dict):
        cams = [dict(v, id=v.get("id", k)) if isinstance(v, dict) else v for k, v in cams.items()]
    if not isinstance(cams, list):
        rep.add("error", "schema", "'cameras' must be a list")
        return []
    if not cams:
        rep.add("error", "schema", "'cameras' is empty")
        return []
    out: list[CameraSpec] = []
    seen: set[str] = set()
    for i, e in enumerate(cams):
        c = _parse_camera(rep, e, i, tol)
        cid = e.get("id") if isinstance(e, dict) else None
        if isinstance(cid, str):
            if cid in seen:
                rep.add("error", "duplicate_id", f"duplicate camera id {cid!r}", cid)
                continue
            seen.add(cid)
        if c is not None:
            out.append(c)
    missing = [c for c in REQUIRED_RIG_IDS if c not in seen]
    if missing:
        rep.add("warning", "incomplete_rig", f"missing rig cameras: {missing}")
    return out


# --------------------------------------------------------------------------- 2. symmetry
def find_lr_pairs(ids: Iterable[str]) -> tuple[list[tuple[str, str, str]], list[str]]:
    ids = list(ids)
    s = set(ids)
    pairs: list[tuple[str, str, str]] = []
    unpaired: list[str] = []
    for cid in ids:
        if len(cid) > 1 and cid.endswith("L"):
            if cid[:-1] + "R" in s:
                pairs.append((cid[:-1], cid, cid[:-1] + "R"))
            else:
                unpaired.append(cid)
        elif len(cid) > 1 and cid.endswith("R") and cid[:-1] + "L" not in s:
            unpaired.append(cid)
    return pairs, unpaired


def check_symmetry(rep: ValidationReport, cams: list[CameraSpec]) -> None:
    tol = rep.tolerances
    by = {c.id: c for c in cams}
    pairs, unpaired = find_lr_pairs([c.id for c in cams if not c.recording_only])
    rep.unpaired_side_cameras = unpaired
    for u in unpaired:
        rep.add("warning", "unpaired_side_camera", f"{u} has no L/R mate", u)
    for stem, lid, rid in pairs:
        L, R = by[lid], by[rid]
        checks = {
            "lateral_mirror_m": L.pos_m[LAT] + R.pos_m[LAT],
            "longitudinal_diff_m": L.pos_m[LON] - R.pos_m[LON],
            "vertical_diff_m": L.pos_m[UP] - R.pos_m[UP],
            "yaw_mirror_deg": wrap180(L.yaw_deg + R.yaw_deg),
            "pitch_diff_deg": L.pitch_deg - R.pitch_deg,
            "fov_diff_deg": L.fov_v - R.fov_v,
        }
        res: dict[str, Any] = {"pair": [lid, rid]}
        # overflow (e.g. pos 1e308 + 1e308 = inf) must never put inf/nan into the JSON report
        res.update({k: (round(v, 9) if math.isfinite(v) else None) for k, v in checks.items()})
        for k, v in checks.items():
            if not math.isfinite(v):
                rep.add("error", "sym_non_finite", f"{lid}/{rid}: {k} overflowed to a non-finite value", stem)
        res["resolution_match"] = (L.width, L.height) == (R.width, R.height)
        ok = all(math.isfinite(v) for v in checks.values())
        for key, code, t, unit in (
            ("lateral_mirror_m", "sym_lateral", tol.pos_tol_m, "m"),
            ("longitudinal_diff_m", "sym_longitudinal", tol.pos_tol_m, "m"),
            ("vertical_diff_m", "sym_vertical", tol.pos_tol_m, "m"),
            ("yaw_mirror_deg", "sym_yaw", tol.angle_tol_deg, "deg"),
            ("pitch_diff_deg", "sym_pitch", tol.angle_tol_deg, "deg"),
            ("fov_diff_deg", "sym_fov", tol.angle_tol_deg, "deg"),
        ):
            if not abs(checks[key]) <= t + tol.cmp_eps:
                ok = False
                rep.add("error", code, f"{lid}/{rid}: {key} = {checks[key]:.6g} {unit} exceeds tol {t}", stem)
        if not res["resolution_match"]:
            ok = False
            rep.add("error", "sym_resolution", f"{lid} {L.width}x{L.height} vs {rid} {R.width}x{R.height}", stem)
        # side placement: L on the left (-X) looking left (yaw < 0); catches L/R swapped as a whole
        if not L.pos_m[LAT] < -tol.pos_tol_m + tol.cmp_eps:
            ok = False
            rep.add("error", "sym_side_pos", f"{lid} lateral pos {L.pos_m[LAT]} is not on the left (-X)", lid)
        if not R.pos_m[LAT] > tol.pos_tol_m - tol.cmp_eps:
            ok = False
            rep.add("error", "sym_side_pos", f"{rid} lateral pos {R.pos_m[LAT]} is not on the right (+X)", rid)
        yl, yr = wrap180(L.yaw_deg), wrap180(R.yaw_deg)
        if abs(yl) > tol.angle_tol_deg and not yl < 0:
            ok = False
            rep.add("error", "sym_side_yaw", f"{lid} yaw {L.yaw_deg} does not look left (expected negative)", lid)
        if abs(yr) > tol.angle_tol_deg and not yr > 0:
            ok = False
            rep.add("error", "sym_side_yaw", f"{rid} yaw {R.yaw_deg} does not look right (expected positive)", rid)
        res["ok"] = ok
        rep.symmetry.append(res)


# --------------------------------------------------------------------------- 3. coverage
def _norm360(a: float) -> float:
    if not math.isfinite(a):
        return a
    x = math.fmod(a, 360.0)
    return x + 360.0 if x < 0 else x


def _contains(o_yaw: float, o_hf: float, s_yaw: float, s_hf: float, eps: float) -> bool:
    """Is span s inside span o on the circle?"""
    if o_hf >= 360.0 - eps:
        return True
    return abs(wrap180(s_yaw - o_yaw)) + s_hf / 2.0 <= o_hf / 2.0 + eps


def coverage_map(cams: list[CameraSpec], tol: Tolerances) -> dict[str, Any]:
    use = [c for c in cams if not c.recording_only]
    spans = [{"id": c.id, "yaw": c.yaw_deg, "hfov": min(c.hfov_deg, 360.0),
              "lo": c.yaw_deg - min(c.hfov_deg, 360.0) / 2.0, "hi": c.yaw_deg + min(c.hfov_deg, 360.0) / 2.0}
             for c in use]
    pieces: list[tuple[float, float]] = []
    for s in spans:
        if s["hfov"] >= 360.0 - tol.eps_deg:
            pieces.append((0.0, 360.0))
            continue
        a = _norm360(s["lo"])
        b = a + s["hfov"]
        if b <= 360.0:
            pieces.append((a, b))
        else:
            pieces.append((a, 360.0))
            pieces.append((0.0, b - 360.0))
    events = sorted({0.0, 360.0} | {p[0] for p in pieces} | {p[1] for p in pieces})
    covered = 0.0
    blind: list[list[float]] = []
    for a, b in zip(events, events[1:]):
        if b - a <= 0:
            continue
        mid = (a + b) / 2.0
        if any(p[0] <= mid <= p[1] for p in pieces):
            covered += b - a
        elif blind and abs(blind[-1][1] - a) <= 1e-12:
            blind[-1][1] = b
        else:
            blind.append([a, b])
    if len(blind) >= 2 and blind[0][0] <= 0.0 and blind[-1][1] >= 360.0:
        first = blind.pop(0)
        blind[-1][1] = first[1] + 360.0
    blind_out = []
    for a, b in blind:
        w = b - a
        if w <= tol.eps_deg:
            continue
        blind_out.append({"start_deg": round(wrap180(a), 6) if a > 180.0 else round(a if a != 360.0 else 0.0, 6),
                          "end_deg": round(wrap180(b), 6),
                          "start_360": round(a, 6), "end_360": round(b, 6),
                          "width_deg": round(w, 6)})

    redundant = []
    for s in spans:
        for o in spans:
            if o is s:
                continue
            bigger = o["hfov"] > s["hfov"] + tol.eps_deg or (abs(o["hfov"] - s["hfov"]) <= tol.eps_deg and o["id"] < s["id"])
            if bigger and _contains(o["yaw"], o["hfov"], s["yaw"], s["hfov"], tol.eps_deg):
                redundant.append({"id": s["id"], "inside": o["id"]})
                break

    # seams are computed on the coverage envelope: cameras whose span lies inside another
    # camera's span (e.g. narrow/main inside wide) never bound a seam.
    red_ids = {r["id"] for r in redundant}
    order = sorted([s for s in spans if s["id"] not in red_ids], key=lambda s: (_norm360(s["yaw"]), s["id"]))
    seams = []
    n = len(order)
    if n == 1:
        s = order[0]
        seams.append({"from": s["id"], "to": s["id"], "overlap_deg": round(s["hfov"] - 360.0, 6)})
    elif n > 1:
        for k in range(n):
            a, b = order[k], order[(k + 1) % n]
            ya = _norm360(a["yaw"])
            yb = _norm360(b["yaw"]) + (360.0 if k == n - 1 else 0.0)
            gap = (yb - b["hfov"] / 2.0) - (ya + a["hfov"] / 2.0)  # negative gap = overlap
            seams.append({"from": a["id"], "to": b["id"], "overlap_deg": round(-gap, 6)})

    return {
        "cameras_used": [s["id"] for s in spans],
        "excluded_recording_only": [c.id for c in cams if c.recording_only],
        "hfov_deg": {s["id"]: round(s["hfov"], 6) for s in spans},
        "spans_deg": {s["id"]: [round(s["lo"], 6), round(s["hi"], 6)] for s in spans},
        "covered_deg": round(covered, 6),
        "coverage_fraction": round(covered / 360.0, 9),
        "blind_spots": blind_out,
        "seams": seams,
        "redundant": redundant,
        "full_360": not blind_out,
    }


def check_coverage(rep: ValidationReport, cams: list[CameraSpec]) -> None:
    tol = rep.tolerances
    cov = coverage_map(cams, tol)
    rep.coverage = cov
    if not cov["cameras_used"]:
        rep.add("error", "no_rig_cameras", "no rig cameras available for coverage")
        return
    for b in cov["blind_spots"]:
        sev = "error" if b["width_deg"] > tol.max_blind_deg else "warning"
        rep.add(sev, "blind_spot", f"blind spot [{b['start_deg']}, {b['end_deg']}] width {b['width_deg']} deg")
    for s in cov["seams"]:
        if s["overlap_deg"] < -tol.eps_deg:
            continue  # gap: already reported as a blind spot
        if s["overlap_deg"] <= tol.min_overlap_deg + tol.eps_deg:
            rep.add("warning", "degenerate_seam",
                    f"seam {s['from']}->{s['to']} overlap {s['overlap_deg']} deg <= {tol.min_overlap_deg}")
    for r in cov["redundant"]:
        rep.add("info", "redundant_camera", f"{r['id']} horizontal span lies inside {r['inside']}", r["id"])


# --------------------------------------------------------------------------- image headers
def _npy_size(f: Any, head: bytes) -> tuple[int, int] | None:
    """(width, height) from an NPY header; None for any malformed / truncated / invalid header."""
    try:
        if len(head) < 10:
            return None
        major = head[6]
        if major == 1:
            f.seek(8)
            raw = f.read(2)
            if len(raw) < 2:
                return None
            hlen = struct.unpack("<H", raw)[0]
        elif major in (2, 3):
            f.seek(8)
            raw = f.read(4)
            if len(raw) < 4:
                return None
            hlen = struct.unpack("<I", raw)[0]
        else:
            return None
        if hlen > 1_000_000:
            return None
        d = ast.literal_eval(f.read(hlen).decode("latin1"))
        if not isinstance(d, dict):
            return None
        shape = d.get("shape", ())
        if not isinstance(shape, (tuple, list)) or len(shape) < 2:
            return None
        hgt, wid = shape[0], shape[1]
        for v in (hgt, wid):
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                return None
        return int(wid), int(hgt)
    except (OSError, ValueError, SyntaxError, TypeError, AttributeError, IndexError, OverflowError,
            struct.error, MemoryError, RecursionError):
        return None


def image_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from PNG / JPEG / NPY headers, stdlib only. None if unrecognised."""
    with open(path, "rb") as f:
        head = f.read(32)
        if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)
        if head[:6] == b"\x93NUMPY":
            return _npy_size(f, head)
        if head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                b = f.read(1)
                if not b:
                    return None
                if b != b"\xff":
                    continue
                marker = f.read(1)
                while marker == b"\xff":
                    marker = f.read(1)
                if not marker:
                    return None
                m = marker[0]
                if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                    continue
                if m in (0xD9, 0xDA):
                    return None
                seg = f.read(2)
                if len(seg) < 2:
                    return None
                ln = struct.unpack(">H", seg)[0]
                if ln < 2:
                    return None
                if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    data = f.read(5)
                    if len(data) < 5:
                        return None
                    h, w = struct.unpack(">HH", data[1:5])
                    return int(w), int(h)
                f.seek(ln - 2, 1)
    return None


# --------------------------------------------------------------------------- 4. state / frames
_IMG_EXT = (".png", ".jpg", ".jpeg", ".npy")


def _walk_numbers(v: Any, path: str, out: list[str]) -> None:
    if v is None or isinstance(v, (bool, str)):
        return
    if isinstance(v, (int, float)):
        if not _finite(v):
            out.append(path)
    elif isinstance(v, dict):
        for k, x in v.items():
            _walk_numbers(x, f"{path}.{k}", out)
    elif isinstance(v, list):
        for k, x in enumerate(v):
            _walk_numbers(x, f"{path}[{k}]", out)


def _find_cam_dir(frames_dir: Path, cid: str) -> Path | None:
    """Camera frame dir under frames_dir (or frames_dir/raw); None if absent or escaping frames_dir."""
    if not cid or "\x00" in cid:
        return None
    for cand in (frames_dir / cid, frames_dir / "raw" / cid):
        try:
            if cand.is_dir() and _inside(frames_dir, str(cand)) is not None:
                return cand
        except (OSError, ValueError):
            continue
    return None


def _list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in _IMG_EXT)


def _inside(base: Path, rel: str) -> Path | None:
    """Resolve rel under base; None if it escapes base (absolute / .. / symlink)."""
    try:
        p = (base / rel).resolve()
        p.relative_to(base.resolve())
    except (ValueError, OSError):
        return None
    return p


def audit_state_and_frames(rep: ValidationReport, cams: list[CameraSpec], clip_dir: Path,
                           state_jsonl: Path | None, frames_dir: Path | None) -> None:
    by = {c.id: c for c in cams}
    declared: dict[str, list[str]] = {}
    if state_jsonl is not None:
        if not state_jsonl.is_file():
            raise RigIOError(f"state.jsonl not found: {state_jsonl}")
        st: dict[str, Any] = {"path": str(state_jsonl), "rows": 0, "bad_lines": 0}
        rows = 0
        prev_t: float | None = None
        prev_i: int | None = None
        per_cam_rows: dict[str, int] = {}
        missing_files = nonfinite = nonmono_t = nonmono_i = shape_bad = escaped = 0
        drift: set[str] = set()
        missing_reported = {"warning": 0, "error": 0}
        try:
            state_text = state_jsonl.read_bytes().decode("utf-8")
        except UnicodeDecodeError as e:
            rep.add("error", "state_encoding", f"state.jsonl is not valid UTF-8: {e}")
            rep.state_audit = {**st, "encoding_error": True}
            state_text = None
        except OSError as e:
            raise RigIOError(f"cannot read {state_jsonl}: {e}") from e
        for ln, line in enumerate((state_text or "").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line, parse_constant=lambda n: float(n))
            except ValueError:
                row = None
            if not isinstance(row, dict):
                st["bad_lines"] += 1
                rep.add("error", "state_json", f"state.jsonl line {ln}: invalid JSON or not an object")
                continue
            rows += 1
            bad: list[str] = []
            _walk_numbers(row, "", bad)
            if bad:
                nonfinite += 1
                rep.add("error", "state_non_finite", f"state.jsonl line {ln}: non-finite {bad[:5]}")
            t = row.get("t")
            if _is_number(t) and _finite(t):
                if prev_t is not None and not float(t) > prev_t:
                    nonmono_t += 1
                    rep.add("error", "state_time_not_monotonic", f"state.jsonl line {ln}: t {t} <= previous {prev_t}")
                prev_t = float(t)
            else:
                rep.add("error", "state_time_missing", f"state.jsonl line {ln}: missing/invalid 't'")
            i = row.get("i")
            if isinstance(i, int) and not isinstance(i, bool):
                if prev_i is not None and not i > prev_i:
                    nonmono_i += 1
                    rep.add("error", "state_index_not_monotonic", f"state.jsonl line {ln}: i {i} <= previous {prev_i}")
                prev_i = i
            cams_row = row.get("cams")
            if not isinstance(cams_row, dict):
                continue
            for key, ent in cams_row.items():
                if key.endswith("_depth") or key.endswith("_sem") or not isinstance(ent, dict):
                    continue
                per_cam_rows[key] = per_cam_rows.get(key, 0) + 1
                if key not in by:
                    continue
                c = by[key]
                fp = ent.get("file")
                if isinstance(fp, str):
                    declared.setdefault(key, []).append(fp)
                    p = _inside(clip_dir, fp)
                    if p is None:
                        escaped += 1
                        rep.add("error", "state_file_escape", f"line {ln}: {key} file {fp!r} escapes clip dir", key)
                    elif not p.is_file():
                        missing_files += 1
                        sev = "warning" if c.recording_only else "error"
                        # cap per severity, so recording-only warnings can never hide rig-camera errors
                        if missing_reported[sev] < 5:
                            missing_reported[sev] += 1
                            rep.add(sev, "state_file_missing", f"line {ln}: {key} file {fp} not found", key)
                shp = ent.get("shape")
                if isinstance(shp, list) and len(shp) >= 2 and (
                        any(isinstance(x, bool) or not isinstance(x, int) for x in shp[:2])
                        or [shp[0], shp[1]] != [c.height, c.width]):
                    shape_bad += 1
                    if shape_bad <= 5:
                        rep.add("error", "state_shape_mismatch",
                                f"line {ln}: {key} shape {shp[:2]} != [H,W]=[{c.height},{c.width}]", key)
                for k in ("yaw_deg", "pitch_deg", "fov_v"):
                    v = ent.get(k)
                    if _is_number(v) and _finite(v) and abs(float(v) - getattr(c, k)) > 1e-6 and key not in drift:
                        drift.add(key)
                        rep.add("warning", "state_calib_drift",
                                f"line {ln}: {key} {k}={v} differs from cameras.json {getattr(c, k)}", key)
        st.update({"rows": rows, "non_finite_rows": nonfinite, "non_monotonic_t": nonmono_t,
                   "non_monotonic_i": nonmono_i, "rows_per_camera": per_cam_rows,
                   "declared_files_missing": missing_files, "declared_files_escaping": escaped,
                   "shape_mismatches": shape_bad})
        if rows == 0:
            rep.add("error", "state_empty", "state.jsonl has no valid rows")
        rep.state_audit = st

    if frames_dir is not None:
        if not frames_dir.is_dir():
            raise RigIOError(f"frames dir not found: {frames_dir}")
        fa: dict[str, Any] = {"path": str(frames_dir), "cameras": {}}
        for c in cams:
            info: dict[str, Any] = {}
            d = _find_cam_dir(frames_dir, c.id)
            if d is None:
                if c.recording_only:
                    rep.add("info", "frames_dir_missing_recording_only", f"no frame dir for recording-only {c.id}", c.id)
                else:
                    rep.add("error", "frames_dir_missing", f"no frame dir for camera {c.id} under {frames_dir}", c.id)
                info["dir"] = None
                fa["cameras"][c.id] = info
                continue
            imgs = _list_images(d)
            info.update({"dir": str(d), "files": len(imgs)})
            if not imgs:
                rep.add("info" if c.recording_only else "error", "frames_empty", f"no images in {d}", c.id)
            if len(imgs) <= 5:
                sample = imgs
            else:
                sample = [imgs[0], imgs[len(imgs) // 4], imgs[len(imgs) // 2], imgs[(3 * len(imgs)) // 4], imgs[-1]]
            dims: set[tuple[int, int]] = set()
            for p in sample:
                try:
                    sz = image_size(p)
                except (OSError, ValueError, SyntaxError, struct.error):
                    sz = None
                if sz is None:
                    rep.add("error", "frame_unreadable", f"cannot read image header {p}", c.id)
                    continue
                dims.add(sz)
                if sz != (c.width, c.height):
                    rep.add("error", "frame_dim_mismatch",
                            f"{p.name} is {sz[0]}x{sz[1]}, cameras.json says {c.width}x{c.height}", c.id)
            info["sampled_dims"] = sorted([list(x) for x in dims])
            if c.id in declared:
                info["declared_in_state"] = len(declared[c.id])
                if len(declared[c.id]) != len(imgs):
                    rep.add("warning", "frame_count_mismatch",
                            f"{c.id}: {len(imgs)} files on disk vs {len(declared[c.id])} declared in state.jsonl", c.id)
            fa["cameras"][c.id] = info
        rep.frames_audit = fa


# --------------------------------------------------------------------------- entry points
def validate_rig(cameras_json: str | Path, state_jsonl: str | Path | None = None,
                 frames_dir: str | Path | None = None, *, strict: bool = False,
                 tolerances: Tolerances | None = None) -> ValidationReport:
    rep = ValidationReport(source=str(cameras_json), tolerances=tolerances or Tolerances(), strict=strict)
    try:
        data = load_json_file(cameras_json)
    except json.JSONDecodeError as e:
        rep.add("error", "malformed_json", f"cameras.json is not valid JSON: {e}")
        return rep.finalize()
    except UnicodeDecodeError as e:
        rep.add("error", "malformed_json", f"cameras.json is not UTF-8: {e}")
        return rep.finalize()
    cams = parse_cameras(rep, data)
    rep.cameras = cams
    if cams:
        check_symmetry(rep, cams)
        check_coverage(rep, cams)
    if state_jsonl is not None or frames_dir is not None:
        audit_state_and_frames(rep, cams, Path(cameras_json).resolve().parent,
                               Path(state_jsonl) if state_jsonl is not None else None,
                               Path(frames_dir) if frames_dir is not None else None)
    return rep.finalize()


def format_text(rep: ValidationReport) -> str:
    lines = [f"cam_rig_validator: {rep.source}", f"result: {'PASS' if rep.ok else 'FAIL'} {rep.counts()}"]
    for c in rep.cameras:
        lines.append(f"  cam {c.id:8s} pos={list(c.pos_m)} yaw={c.yaw_deg} pitch={c.pitch_deg} "
                     f"fov_v={c.fov_v:.3f} res={c.width}x{c.height} hfov={c.hfov_deg:.3f}"
                     + (" [recording_only]" if c.recording_only else ""))
    for s in rep.symmetry:
        lines.append(f"  pair {s['pair']}: {'OK' if s['ok'] else 'BAD'} " +
                     " ".join(f"{k}={v}" for k, v in s.items() if k not in ("pair", "ok")))
    if rep.coverage:
        cv = rep.coverage
        lines.append(f"  coverage: {cv['covered_deg']} / 360 deg ({cv['coverage_fraction']:.4f}), blind={cv['blind_spots']}")
        lines.append("  seams: " + ", ".join(f"{s['from']}->{s['to']}:{s['overlap_deg']}" for s in cv["seams"]))
        if cv["redundant"]:
            lines.append(f"  redundant: {cv['redundant']}")
    if rep.state_audit:
        lines.append(f"  state: {rep.state_audit}")
    if rep.frames_audit:
        lines.append(f"  frames: {rep.frames_audit}")
    for i in rep.issues:
        lines.append(f"  [{i.severity}] {i.code}" + (f" ({i.camera})" if i.camera else "") + f": {i.message}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate a GVD 8-camera rig cameras.json (+ optional state.jsonl / frames).")
    p.add_argument("cameras_json")
    p.add_argument("--state-jsonl", default=None)
    p.add_argument("--frames-dir", default=None, help="clip dir or its raw/ dir")
    p.add_argument("--json", action="store_true", help="print the report as JSON")
    p.add_argument("--strict", action="store_true", help="treat warnings as failures")
    p.add_argument("--pos-tol", type=float, default=None, help="L/R position symmetry tolerance, m (default 0.01)")
    p.add_argument("--angle-tol", type=float, default=None, help="L/R angle symmetry tolerance, deg (default 0.1)")
    p.add_argument("--min-overlap", type=float, default=None, help="seam overlap <= this is degenerate (default 0)")
    p.add_argument("--max-blind", type=float, default=None, help="blind spots wider than this fail (default 0)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        a = parser.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    tol = Tolerances()
    for attr, name in (("pos_tol", "pos_tol_m"), ("angle_tol", "angle_tol_deg"),
                       ("min_overlap", "min_overlap_deg"), ("max_blind", "max_blind_deg")):
        v = getattr(a, attr)
        if v is not None:
            if not math.isfinite(v) or v < 0:
                print(f"usage error: --{attr.replace('_', '-')} must be a finite value >= 0", file=sys.stderr)
                return 2
            setattr(tol, name, v)
    try:
        rep = validate_rig(a.cameras_json, a.state_jsonl, a.frames_dir, strict=a.strict, tolerances=tol)
    except (RigIOError, OSError) as e:
        print(f"io error: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(rep.to_dict(), indent=2, allow_nan=False))
    else:
        print(format_text(rep))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
