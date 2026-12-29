"""Discover and load the nets GVD can actually run.

Shipped: ``models/yolox_nano.onnx`` (Megvii YOLOX-Nano detect @416, Apache-2.0).
Other ``*.onnx`` / ``*.pt`` stay gitignored. This catalog lists:

* Detector: any ``models/yolox*.onnx`` (``yolox_nano.onnx`` → ``yolox-nano-onnx``),
  plus optional YOLOv8 *detect* ONNX or Ultralytics ``.pt`` found under ``models/``
  (stems ``yolov8n`` / ``s`` / ``m`` / ``l`` / ``x``, plus any other ``yolov8*.onnx|pt``;
  those Ultralytics files and ``UltraYoloDetector`` are AGPL-3.0 and are not shipped).
  Missing files are omitted from the MODEL cycle.
  Always-available fallbacks: ``synthetic`` (smoke leads) and ``empty`` (no boxes).
* E2E: PilotNet-scale ONNX (``e2e*.onnx`` / ``config/control.yaml`` ``e2e.model``) or the
  numpy stub. Named feeds: main / wide 1x3x180x320 + kin 1x2. No trained E2E file is shipped.

Not loadable here: lane nets (Hough only), transformers / ViT / BEV, YOLO-seg,
Ultralytics YOLO-world, or anything that is not that detect/E2E contract.

The nerd MODEL tab cycles *available* ids only. Missing files do not appear.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
YOLO_STEMS = ("yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x")


@dataclass(frozen=True)
class ModelChoice:
    id: str
    role: str  # detector | e2e
    label: str
    kind: str
    path: Path | None = None
    hint: str = ""


def _e2e_yaml_path() -> Path:
    cfg = ROOT / "config" / "control.yaml"
    fallback = MODELS_DIR / "e2e_current.onnx"
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
        rel = str(((data.get("e2e") or {}).get("model")) or "").strip()
        if rel:
            p = Path(rel)
            return p if p.is_absolute() else (ROOT / p)
    except Exception:
        pass
    return fallback


def _yolo_files() -> list[tuple[str, Path, str]]:
    """Return (id, path, kind) for YOLOv8 weight files that exist."""
    if not MODELS_DIR.is_dir():
        return []
    found: dict[str, tuple[str, Path, str]] = {}
    stems = list(YOLO_STEMS)
    extra = sorted(
        p.stem
        for p in list(MODELS_DIR.glob("yolov8*.onnx")) + list(MODELS_DIR.glob("yolov8*.pt"))
        if p.stem not in stems
    )
    for stem in [*stems, *extra]:
        onnx = MODELS_DIR / f"{stem}.onnx"
        if onnx.is_file():
            found[f"{stem}-onnx"] = (f"{stem}-onnx", onnx, "yolo-onnx")
        pt = MODELS_DIR / f"{stem}.pt"
        if pt.is_file():
            found[f"{stem}-ultra"] = (f"{stem}-ultra", pt, "yolo-pt")
    return [found[k] for k in sorted(found)]


def yolox_catalog_id(path: Path) -> str:
    """``yolox_s.onnx`` / ``yolox-s.onnx`` → ``yolox-s-onnx``."""
    stem = path.stem.replace("_", "-")
    return stem if stem.endswith("-onnx") else f"{stem}-onnx"


def _yolox_files() -> list[tuple[str, Path, str]]:
    """Return (id, path, kind) for ``models/yolox*.onnx`` that exist."""
    if not MODELS_DIR.is_dir():
        return []
    found: dict[str, tuple[str, Path, str]] = {}
    for path in sorted(MODELS_DIR.glob("yolox*.onnx")):
        if not path.is_file():
            continue
        did = yolox_catalog_id(path)
        if did in found:
            prev = found[did][1]
            # Official Megvii stem uses underscore (yolox_s.onnx).
            if "_" in prev.name or "_" not in path.name:
                continue
        found[did] = (did, path, "yolox-onnx")
    return [found[k] for k in sorted(found)]


def _e2e_files() -> list[tuple[str, Path]]:
    if not MODELS_DIR.is_dir():
        files: list[Path] = []
    else:
        files = sorted(p for p in MODELS_DIR.glob("e2e*.onnx") if p.is_file())
    yaml_p = _e2e_yaml_path()
    out: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    if yaml_p.is_file():
        out.append((yaml_p.stem, yaml_p))
        seen.add(yaml_p.resolve())
    for p in files:
        key = p.resolve()
        if key in seen:
            continue
        seen.add(key)
        out.append((p.stem, p))
    return out


def detector_choices() -> list[ModelChoice]:
    """Ids the MODEL tab can cycle. Always includes auto / empty / synthetic."""
    rows = [
        ModelChoice("auto", "detector", "auto", "auto", hint="onnx then pt then synthetic/empty"),
    ]
    for did, path, kind in _yolo_files():
        rows.append(
            ModelChoice(
                did,
                "detector",
                did,
                kind,
                path=path,
                hint="YOLOv8 detect COCO",
            )
        )
    for did, path, kind in _yolox_files():
        rows.append(
            ModelChoice(
                did,
                "detector",
                did,
                kind,
                path=path,
                hint="YOLOX detect COCO Apache",
            )
        )
    rows.append(
        ModelChoice("synthetic", "detector", "synthetic", "synthetic", hint="smoke leads, no weights")
    )
    rows.append(ModelChoice("empty", "detector", "empty", "empty", hint="no boxes"))
    return rows


def e2e_choices() -> list[ModelChoice]:
    rows = [
        ModelChoice("auto", "e2e", "auto", "auto", hint="ONNX from control.yaml if present, else stub"),
        ModelChoice("stub", "e2e", "stub", "e2e-stub", hint="numpy PilotNet-scale MLP"),
    ]
    for eid, path in _e2e_files():
        rows.append(
            ModelChoice(
                eid,
                "e2e",
                eid,
                "e2e-onnx",
                path=path,
                hint="PilotNet-scale ONNX",
            )
        )
    return rows


def choices_for(role: str) -> list[ModelChoice]:
    if role == "e2e":
        return e2e_choices()
    if role == "geoflow":
        return geoflow_choices()
    return detector_choices()


def ids_for(role: str) -> list[str]:
    return [c.id for c in choices_for(role)]


def cycle_id(role: str, current: str, direction: int = 1) -> str:
    ids = ids_for(role)
    if not ids:
        return current or "auto"
    cur = str(current or ids[0])
    i = ids.index(cur) if cur in ids else 0
    step = 1 if direction >= 0 else -1
    return ids[(i + step) % len(ids)]


def load_detector(spec: str, *, allow_synthetic: bool = True) -> tuple[Any, list[str]]:
    """Load a detector by catalog id. Raises ValueError if the id is unknown or the file fails."""
    from python.perception.detect import (
        EmptyDetector,
        OnnxYoloDetector,
        OnnxYoloxDetector,
        SyntheticDetector,
        UltraYoloDetector,
        make_detector,
    )

    spec = (spec or "auto").strip()
    if spec in ("auto", ""):
        return make_detector(allow_synthetic=allow_synthetic)
    by_id = {c.id: c for c in detector_choices()}
    choice = by_id.get(spec)
    if choice is None:
        raise ValueError(f"unknown detector {spec!r}")
    if choice.kind == "synthetic":
        return SyntheticDetector(), ["yolo_weights"]
    if choice.kind == "empty":
        return EmptyDetector(), ["yolo_weights"]
    if choice.kind == "yolo-onnx":
        assert choice.path is not None
        return OnnxYoloDetector(choice.path), []
    if choice.kind == "yolox-onnx":
        assert choice.path is not None
        return OnnxYoloxDetector(choice.path), []
    if choice.kind == "yolo-pt":
        assert choice.path is not None
        return UltraYoloDetector(choice.path), []
    raise ValueError(f"unhandled detector kind {choice.kind}")


def load_e2e(spec: str) -> Any:
    from python.control.e2e import E2EPolicy, make_e2e

    spec = (spec or "auto").strip()
    if spec in ("auto", ""):
        return make_e2e(model_path=_e2e_yaml_path())
    if spec == "stub":
        return E2EPolicy(model_path=MODELS_DIR / "__gvd_no_e2e__.onnx")
    by_id = {c.id: c for c in e2e_choices()}
    choice = by_id.get(spec)
    if choice is None or choice.path is None:
        raise ValueError(f"unknown e2e {spec!r}")
    return make_e2e(model_path=choice.path)


@dataclass
class ModelRuntime:
    """Hot-swap detector / E2E when the nerd MODEL tab (or CLI) changes ids."""

    detector_id: str = "auto"
    e2e_id: str = "auto"
    geoflow_id: str = "off"
    last_note: str = ""

    def sync(self, opts: Any, perc: Any, e2e_policy: Any, *, allow_synthetic: bool = True) -> tuple[Any, Any, list[str]]:
        notes: list[str] = []
        want_d = str(getattr(opts, "detector_id", None) or "auto")
        if want_d != self.detector_id:
            try:
                allow = True if want_d == "synthetic" else allow_synthetic
                det, missing = load_detector(want_d, allow_synthetic=allow)
            except Exception as e:
                opts.detector_id = self.detector_id
                notes.append(f"detector {want_d} failed ({type(e).__name__}: {e}); kept {perc.detector.name}")
            else:
                perc.set_detector(det, missing)
                self.detector_id = want_d
                notes.append(f"detector -> {det.name}")
        want_e = str(getattr(opts, "e2e_id", None) or "auto")
        if want_e != self.e2e_id:
            try:
                pol = load_e2e(want_e)
            except Exception as e:
                opts.e2e_id = self.e2e_id
                notes.append(f"e2e {want_e} failed ({type(e).__name__}: {e}); kept {e2e_policy.name}")
            else:
                e2e_policy = pol
                self.e2e_id = want_e
                notes.append(f"e2e -> {pol.name}")
        if notes:
            self.last_note = notes[-1]
        return perc, e2e_policy, notes


GEOFLOW_BYPASS_SPEED_MPS: float = 0.8


@dataclass(frozen=True)
class GeoFlowTierSpec:
    """P6 PR 3 runtime camera/rate schedule for GVD-GeoFlow-FP32 (pure metadata, zero torch)."""

    id: str
    tier: str
    hz: float
    cameras: tuple[str, ...]
    resolutions: tuple[tuple[str, int, int], ...]
    ring_slots: int = 4
    bypass_speed_mps: float = GEOFLOW_BYPASS_SPEED_MPS
    co_res_budget_ms: float = 13.5
    vram_budget_gb: float = 1.45
    hint: str = ""


GEOFLOW_TIER_SPECS: dict[str, GeoFlowTierSpec] = {
    "off": GeoFlowTierSpec(
        id="off",
        tier="off",
        hz=0.0,
        cameras=(),
        resolutions=(),
        ring_slots=0,
        bypass_speed_mps=GEOFLOW_BYPASS_SPEED_MPS,
        co_res_budget_ms=0.0,
        vram_budget_gb=0.0,
        hint="GeoFlow disabled (opt-in default)",
    ),
    "tier-d-front3-20hz": GeoFlowTierSpec(
        id="tier-d-front3-20hz",
        tier="D",
        hz=20.0,
        cameras=("main", "narrow", "wide"),
        resolutions=(("main", 576, 768), ("narrow", 576, 768), ("wide", 360, 640)),
        ring_slots=4,
        bypass_speed_mps=GEOFLOW_BYPASS_SPEED_MPS,
        co_res_budget_ms=7.5,
        vram_budget_gb=1.45,
        hint="20 Hz staggered Tier D Front-3 (main/narrow 768p + wide 360p)",
    ),
    "tier-c-front5-10hz": GeoFlowTierSpec(
        id="tier-c-front5-10hz",
        tier="C",
        hz=10.0,
        cameras=("main", "narrow", "wide", "pillarL", "pillarR"),
        resolutions=(
            ("main", 720, 960),
            ("narrow", 720, 960),
            ("wide", 360, 640),
            ("pillarL", 480, 640),
            ("pillarR", 480, 640),
        ),
        ring_slots=4,
        bypass_speed_mps=GEOFLOW_BYPASS_SPEED_MPS,
        co_res_budget_ms=13.5,
        vram_budget_gb=1.45,
        hint="10 Hz all-8 Tier C Front-5 (+ pillarL/R 480p cross-traffic)",
    ),
    "tier-c-front3-10hz": GeoFlowTierSpec(
        id="tier-c-front3-10hz",
        tier="C",
        hz=10.0,
        cameras=("main", "narrow", "wide"),
        resolutions=(("main", 720, 960), ("narrow", 720, 960), ("wide", 360, 640)),
        ring_slots=4,
        bypass_speed_mps=GEOFLOW_BYPASS_SPEED_MPS,
        co_res_budget_ms=10.0,
        vram_budget_gb=1.45,
        hint="10 Hz all-8 Tier C Front-3 (main/narrow 960p + wide 360p)",
    ),
}

_GEOFLOW_TIER_ALIASES: dict[str, str] = {
    "off": "off",
    "none": "off",
    "tier_d": "tier-d-front3-20hz",
    "tier-d": "tier-d-front3-20hz",
    "front3": "tier-d-front3-20hz",
    "front-3": "tier-d-front3-20hz",
    "tier_c": "tier-c-front5-10hz",
    "tier-c": "tier-c-front5-10hz",
    "front5": "tier-c-front5-10hz",
    "front-5": "tier-c-front5-10hz",
}


def geoflow_tier_spec(spec: str = "tier-d-front3-20hz") -> GeoFlowTierSpec:
    """Resolve a P6 GeoFlow runtime tier specification by canonical id or alias."""
    key = str(spec or "off").strip().lower()
    canon = _GEOFLOW_TIER_ALIASES.get(key, key)
    resolved = GEOFLOW_TIER_SPECS.get(canon)
    if resolved is None:
        raise ValueError(f"unknown geoflow tier {spec!r}")
    return resolved


def geoflow_choices() -> list[ModelChoice]:
    """Catalog choices for P6 GeoFlow runtime tiers."""
    return [
        ModelChoice(
            spec.id,
            "geoflow",
            spec.id,
            f"geoflow-tier-{spec.tier.lower()}",
            hint=spec.hint,
        )
        for spec in GEOFLOW_TIER_SPECS.values()
    ]


def should_bypass_temporal_stereo(
    v_ego_mps: float | None,
    *,
    min_speed_mps: float = GEOFLOW_BYPASS_SPEED_MPS,
) -> bool:
    """Return True when ego speed is below min_speed_mps (default 0.8 m/s) or invalid.

    Bypassing Module [B] at stopped/near-stopped ego saves temporal-stereo latency while
    avoiding degenerate zero-baseline triangulation.
    """
    if isinstance(min_speed_mps, bool) or not math.isfinite(float(min_speed_mps)) or float(min_speed_mps) < 0.0:
        raise ValueError(f"min_speed_mps must be a finite float >= 0, got {min_speed_mps!r}")
    if v_ego_mps is None or isinstance(v_ego_mps, bool):
        return True
    try:
        v = float(v_ego_mps)
    except (TypeError, ValueError):
        return True
    if not math.isfinite(v):
        return True
    return v < float(min_speed_mps)


@dataclass
class GeoFlowRuntime:
    """Lightweight P6 PR 3 runtime scheduler (Tier D Front-3 @ 20 Hz / Tier C Front-5 @ 10 Hz)."""

    tier_id: str = "off"

    def spec(self) -> GeoFlowTierSpec:
        return geoflow_tier_spec(self.tier_id)

    def should_bypass(self, v_ego_mps: float | None) -> bool:
        sp = self.spec()
        if sp.tier == "off":
            return True
        return should_bypass_temporal_stereo(v_ego_mps, min_speed_mps=sp.bypass_speed_mps)

    def plan_tick(
        self,
        v_ego_mps: float | None,
        *,
        available_cameras: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Compute active cameras and bypass flags for one live tick.

        When v_ego < 0.8 m/s, temporal stereo is bypassed (stereo_bypassed=True)
        while Module [C] scene flow stays active (sceneflow_active=True) to detect
        moving cross-traffic.
        """
        sp = self.spec()
        if sp.tier == "off":
            return {
                "enabled": False,
                "tier_id": sp.id,
                "tier": sp.tier,
                "hz": 0.0,
                "cameras": (),
                "ring_slots": 0,
                "stereo_bypassed": True,
                "sceneflow_active": False,
                "co_res_budget_ms": 0.0,
                "vram_budget_gb": 0.0,
            }
        if available_cameras is not None:
            avail = set(available_cameras)
            cams = tuple(c for c in sp.cameras if c in avail)
        else:
            cams = sp.cameras
        bypassed = should_bypass_temporal_stereo(v_ego_mps, min_speed_mps=sp.bypass_speed_mps)
        return {
            "enabled": True,
            "tier_id": sp.id,
            "tier": sp.tier,
            "hz": sp.hz,
            "cameras": cams,
            "ring_slots": sp.ring_slots,
            "stereo_bypassed": bypassed,
            "sceneflow_active": len(cams) > 0,
            "co_res_budget_ms": sp.co_res_budget_ms,
            "vram_budget_gb": sp.vram_budget_gb,
        }
