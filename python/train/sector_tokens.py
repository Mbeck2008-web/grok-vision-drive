"""Opt-in per-camera spatial token preservation for SceneNet (--sector-tokens).

Default SceneNet averages height and collapses each camera sector into one 64-d
vector (512-d across 8 cameras). When enabled, each camera sector keeps a small
2D grid ``(gh, gw)`` of spatial tokens projected to ``token_dim`` floats with a
learned per-token positional embedding, concatenated in canonical ``STRIP_ORDER``
to feed the existing 15 s GRU + residual skip temporal stage.

Off by default so existing checkpoints, ONNX exports, and strip parity are untouched.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from python.data.strip_writer import STRIP_ORDER

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - torch-free config path
    torch = None
    nn = None

DEFAULT_BASE_GRID: tuple[int, int] = (2, 2)
DEFAULT_HI_GRID: tuple[int, int] = (2, 4)
DEFAULT_HI_CAMS: tuple[str, ...] = ("main", "narrow")
DEFAULT_TOKEN_DIM: int = 32

MAX_GRID_H: int = 12
MAX_GRID_W: int = 16
MAX_TOKEN_DIM: int = 256

ARCH_PREFIX: str = ":st="
_GRID_RE = re.compile(r"^(\d+)x(\d+)$")
_OFF_STRINGS = frozenset({"", "off", "none", "false", "0"})
_DEFAULT_STRINGS = frozenset({"default", "on", "true", "1"})


def _check_int(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {value!r}")
    if value < lo or value > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}], got {value}")
    return int(value)


def _check_grid(grid: Any, cam: str) -> tuple[int, int]:
    if not isinstance(grid, (tuple, list)) or len(grid) != 2:
        raise ValueError(f"grid for {cam!r} must be a (gh, gw) pair, got {grid!r}")
    gh = _check_int(grid[0], f"{cam}.gh", 1, MAX_GRID_H)
    gw = _check_int(grid[1], f"{cam}.gw", 1, MAX_GRID_W)
    return (gh, gw)


def _parse_grid_str(text: str, label: str) -> tuple[int, int]:
    m = _GRID_RE.match(text.strip().lower())
    if not m:
        raise ValueError(f"invalid grid {text!r} for {label}; expected '<H>x<W>' like '2x4'")
    gh = _check_int(int(m.group(1)), f"{label}.gh", 1, MAX_GRID_H)
    gw = _check_int(int(m.group(2)), f"{label}.gw", 1, MAX_GRID_W)
    return (gh, gw)


def _canonical_cams(cams: Iterable[str] | None) -> tuple[str, ...]:
    wanted = [str(c) for c in (cams or ())]
    if not wanted:
        return tuple(STRIP_ORDER)
    unknown = [c for c in wanted if c not in STRIP_ORDER]
    if unknown:
        raise ValueError(f"unknown camera {unknown[0]!r}")
    present = set(wanted)
    return tuple(c for c in STRIP_ORDER if c in present)


@dataclass(frozen=True)
class SectorTokenConfig:
    """Validated per-camera 2D token grid in canonical ``STRIP_ORDER``."""

    cams: tuple[str, ...]
    grids: tuple[tuple[int, int], ...]
    token_dim: int = DEFAULT_TOKEN_DIM

    def __post_init__(self) -> None:
        cams = _canonical_cams(self.cams)
        if tuple(self.cams) != cams:
            raise ValueError(f"cams must be in canonical STRIP_ORDER {cams}, got {self.cams}")
        if len(self.grids) != len(cams):
            raise ValueError(f"expected {len(cams)} grids, got {len(self.grids)}")
        checked = tuple(_check_grid(g, cam) for cam, g in zip(cams, self.grids))
        tdim = _check_int(self.token_dim, "token_dim", 1, MAX_TOKEN_DIM)
        object.__setattr__(self, "cams", cams)
        object.__setattr__(self, "grids", checked)
        object.__setattr__(self, "token_dim", tdim)

    @classmethod
    def from_mapping(
        cls,
        grids_by_cam: Mapping[str, tuple[int, int] | list[int]],
        *,
        cams: Iterable[str] | None = None,
        token_dim: int = DEFAULT_TOKEN_DIM,
        default_grid: tuple[int, int] = DEFAULT_BASE_GRID,
    ) -> "SectorTokenConfig":
        ordered = _canonical_cams(cams)
        unknown = [str(k) for k in grids_by_cam if str(k) not in STRIP_ORDER]
        if unknown:
            raise ValueError(f"unknown camera {unknown[0]!r} in sector token grids")
        base = _check_grid(default_grid, "default")
        grids = tuple(_check_grid(grids_by_cam.get(cam, base), cam) for cam in ordered)
        return cls(cams=ordered, grids=grids, token_dim=token_dim)

    def grid_for(self, cam: str) -> tuple[int, int]:
        try:
            idx = self.cams.index(cam)
        except ValueError as exc:
            raise ValueError(f"camera {cam!r} not in config {self.cams}") from exc
        return self.grids[idx]

    def tokens_for(self, cam: str) -> int:
        gh, gw = self.grid_for(cam)
        return gh * gw

    @property
    def total_tokens(self) -> int:
        return sum(gh * gw for gh, gw in self.grids)

    @property
    def total_dim(self) -> int:
        return self.total_tokens * self.token_dim

    def token_slices(self) -> dict[str, slice]:
        out: dict[str, slice] = {}
        cursor = 0
        for cam, (gh, gw) in zip(self.cams, self.grids):
            k = gh * gw
            out[cam] = slice(cursor, cursor + k)
            cursor += k
        return out

    def dim_slices(self) -> dict[str, slice]:
        out: dict[str, slice] = {}
        cursor = 0
        for cam, (gh, gw) in zip(self.cams, self.grids):
            width = gh * gw * self.token_dim
            out[cam] = slice(cursor, cursor + width)
            cursor += width
        return out

    def arch_token(self) -> str:
        grids_str = ",".join(f"{gh}x{gw}" for gh, gw in self.grids)
        return f"{ARCH_PREFIX}{self.token_dim}:{grids_str}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cams": list(self.cams),
            "grids": {cam: [gh, gw] for cam, (gh, gw) in zip(self.cams, self.grids)},
            "token_dim": int(self.token_dim),
        }


def default_sector_token_config(cams: Iterable[str] | None = None) -> SectorTokenConfig:
    """Default 8-camera spatial token layout: 2x4 on main/narrow, 2x2 on other 6 cameras, dim=32."""
    ordered = _canonical_cams(cams)
    hi = set(DEFAULT_HI_CAMS)
    grids = tuple(DEFAULT_HI_GRID if cam in hi else DEFAULT_BASE_GRID for cam in ordered)
    return SectorTokenConfig(cams=ordered, grids=grids, token_dim=DEFAULT_TOKEN_DIM)


def parse_arch_token(arch: str | None, cams: Iterable[str] | None = None) -> SectorTokenConfig | None:
    """Extract a ``SectorTokenConfig`` from a ``pause_arch`` string, or None if absent."""
    text = str(arch or "")
    pos = text.find(ARCH_PREFIX)
    if pos < 0:
        return None
    rest = text[pos + len(ARCH_PREFIX) :]
    colon = rest.find(":")
    if colon < 0:
        raise ValueError(f"malformed sector_tokens arch token in {text!r}")
    dim_part = rest[:colon]
    after = rest[colon + 1 :]
    # Stop at the next ':' token (e.g. ':route_cond=5').
    next_colon = after.find(":")
    grids_part = after if next_colon < 0 else after[:next_colon]
    if not dim_part.isdigit():
        raise ValueError(f"invalid token_dim {dim_part!r} in arch token {text!r}")
    token_dim = _check_int(int(dim_part), "token_dim", 1, MAX_TOKEN_DIM)
    ordered = _canonical_cams(cams)
    parts = [p for p in grids_part.split(",") if p]
    if len(parts) != len(ordered):
        raise ValueError(f"arch token has {len(parts)} grids for {len(ordered)} cameras")
    grids = tuple(_parse_grid_str(p, cam) for p, cam in zip(parts, ordered))
    return SectorTokenConfig(cams=ordered, grids=grids, token_dim=token_dim)


def parse_sector_tokens(
    spec: bool | SectorTokenConfig | Mapping[str, Any] | str | None,
    cams: Iterable[str] | None = None,
) -> SectorTokenConfig | None:
    """Parse ``sector_tokens`` option into a validated ``SectorTokenConfig`` or ``None`` (off).

    Accepted forms:
    - ``None``, ``False``, ``""``, ``"off"`` -> ``None``
    - ``True``, ``"default"`` -> ``default_sector_token_config(cams)``
    - ``SectorTokenConfig`` -> re-validated against ``cams``
    - ``Mapping`` -> ``{"grids": {...}, "token_dim": int, "default_grid": (h, w)}``
    - ``str`` -> comma-separated tokens, e.g. ``"2x2,main=2x4,narrow=2x4,dim=32"``
    """
    ordered = _canonical_cams(cams)
    if spec is None or spec is False:
        return None
    if spec is True:
        return default_sector_token_config(ordered)
    if isinstance(spec, SectorTokenConfig):
        if spec.cams != ordered:
            raise ValueError(f"SectorTokenConfig cams {spec.cams} do not match net cams {ordered}")
        return spec
    if isinstance(spec, Mapping):
        raw_grids = spec.get("grids")
        if not isinstance(raw_grids, Mapping):
            raise ValueError("sector_tokens mapping must contain a 'grids' mapping")
        tdim = spec.get("token_dim", DEFAULT_TOKEN_DIM)
        dgrid = spec.get("default_grid", DEFAULT_BASE_GRID)
        return SectorTokenConfig.from_mapping(raw_grids, cams=ordered, token_dim=tdim, default_grid=dgrid)
    if isinstance(spec, str):
        low = spec.strip().lower()
        if low in _OFF_STRINGS:
            return None
        if low in _DEFAULT_STRINGS:
            return default_sector_token_config(ordered)
        if spec.strip().startswith(ARCH_PREFIX):
            return parse_arch_token(spec.strip(), ordered)
        base_grid = DEFAULT_BASE_GRID
        token_dim = DEFAULT_TOKEN_DIM
        overrides: dict[str, tuple[int, int]] = {}
        seen_base = False
        for raw_item in spec.split(","):
            item = raw_item.strip()
            if not item:
                continue
            if "=" in item:
                key, val = item.split("=", 1)
                key = key.strip()
                val = val.strip()
                if key.lower() in ("dim", "d", "token_dim"):
                    try:
                        parsed_dim = int(val)
                    except ValueError as exc:
                        raise ValueError(f"invalid token_dim {val!r}") from exc
                    token_dim = _check_int(parsed_dim, "token_dim", 1, MAX_TOKEN_DIM)
                elif key in STRIP_ORDER:
                    overrides[key] = _parse_grid_str(val, key)
                else:
                    raise ValueError(f"unknown sector_tokens key {key!r}")
            else:
                if seen_base:
                    raise ValueError(f"duplicate base grid {item!r} in sector_tokens spec")
                base_grid = _parse_grid_str(item, "base")
                seen_base = True
        return SectorTokenConfig.from_mapping(
            overrides,
            cams=ordered,
            token_dim=token_dim,
            default_grid=base_grid,
        )
    raise ValueError(f"unsupported sector_tokens spec type: {type(spec).__name__}")


if torch is not None:

    class SectorTokenProjector(nn.Module):
        """Project per-camera spatial stem maps ``(B, C, H, W)`` into ordered spatial tokens.

        No BatchNorm and no dropout, so ``grad_ckpt`` recomputation is exact.
        """

        def __init__(self, in_channels: int, config: SectorTokenConfig) -> None:
            super().__init__()
            self.in_channels = _check_int(int(in_channels), "in_channels", 1, 4096)
            self.config = config
            self.proj = nn.Conv2d(self.in_channels, config.token_dim, kernel_size=1, bias=True)
            self.norm = nn.LayerNorm(config.token_dim)
            # Learned per-token (camera + spatial bin) positional embedding.
            self.pos_embed = nn.Parameter(torch.zeros(1, config.total_tokens, config.token_dim))
            self._token_slices = config.token_slices()

        def project_sector(self, cam_id: str, feat: Any) -> Any:
            """Project one camera's stem map ``(B, C, H, W)`` -> ``(B, k_cam, token_dim)``."""
            import torch.nn.functional as functional

            if cam_id not in self._token_slices:
                raise ValueError(f"unknown camera {cam_id!r} for projector cams {self.config.cams}")
            if not torch.is_tensor(feat) or feat.dim() != 4:
                raise ValueError(f"feat for {cam_id!r} must be 4D (B, C, H, W), got {getattr(feat, 'shape', None)}")
            if int(feat.shape[1]) != self.in_channels:
                raise ValueError(
                    f"feat for {cam_id!r} has {int(feat.shape[1])} channels, expected {self.in_channels}"
                )
            if int(feat.shape[2]) < 1 or int(feat.shape[3]) < 1:
                raise ValueError(f"feat for {cam_id!r} has empty spatial dim: {tuple(feat.shape)}")
            gh, gw = self.config.grid_for(cam_id)
            pooled = functional.adaptive_avg_pool2d(feat, (gh, gw))
            projected = self.proj(pooled)  # (B, D, gh, gw)
            tokens = projected.flatten(2).transpose(1, 2)  # (B, gh*gw, D)
            sl = self._token_slices[cam_id]
            return self.norm(tokens + self.pos_embed[:, sl, :])

        def forward(self, sector_feats: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> Any:
            """Return flattened frame token ``(B, total_dim)`` in canonical ``STRIP_ORDER``."""
            items = dict(sector_feats)
            parts = [self.project_sector(cam, items[cam]).flatten(1) for cam in self.config.cams]
            return torch.cat(parts, dim=-1)
