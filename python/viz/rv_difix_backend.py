"""Lazy live Difix3D+ (nvidia/difix & nvidia/difix_ref) offline rerender backend.

Imported lazily by `python.viz.rv_offline_rerender.build_difix_backend` ONLY when
`backend="difix"` runs in live mode. Never imported at module import time.
Enforces strict pure-FP32 (GTX 1080 Ti Pascal SM 6.1) and <= 11.0 GB offline VRAM cap.
Zero safety/actuation/heartbeat imports.
"""
from __future__ import annotations

import importlib
from typing import Any

import cv2
import numpy as np

from python.viz.rv_offline_rerender import (
    DIFIX_MODEL_SPECS,
    DifixConfig,
    RerenderInputFrame,
    RvRerenderError,
    validate_difix_vram_budget,
)


class DifixRuntimeUnavailableError(RvRerenderError):
    """Raised when torch, diffusers, CUDA, or Difix3D+ weights are unavailable."""


class DifixLiveBackend:
    """Live Hugging Face Diffusers backend for nvidia/difix and nvidia/difix_ref (pure FP32)."""

    def __init__(self, config: DifixConfig) -> None:
        config.validate()
        self.config = config
        self.spec = DIFIX_MODEL_SPECS[config.model_id]
        self._pipe: Any = None
        self._torch: Any = None

    def _ensure_loaded(self, width: int, height: int) -> float:
        est_gb = validate_difix_vram_budget(
            self.config.model_id,
            width,
            height,
            dtype=self.config.dtype,
            max_vram_gb=self.config.max_vram_gb,
            mode=self.config.mode,
        )
        if self._pipe is not None:
            return est_gb

        try:
            torch = importlib.import_module("torch")
        except Exception as exc:
            raise DifixRuntimeUnavailableError(
                f"live Difix backend requires PyTorch (use --backend difix_stub offline): {exc}"
            ) from exc

        try:
            diffusers = importlib.import_module("diffusers")
        except Exception as exc:
            raise DifixRuntimeUnavailableError(
                f"live Difix backend requires diffusers (use --backend difix_stub offline): {exc}"
            ) from exc

        if not bool(torch.cuda.is_available()):
            raise DifixRuntimeUnavailableError(
                "live Difix backend requires a CUDA GPU (use --backend difix_stub on CPU boxes)"
            )

        try:
            dev_idx = 0
            if ":" in self.config.device:
                dev_idx = int(self.config.device.split(":", 1)[1])
            props = torch.cuda.get_device_properties(dev_idx)
            total_gb = float(props.total_memory) / (1024.0 ** 3)
            if est_gb > total_gb:
                raise RvRerenderError(
                    f"estimated FP32 VRAM {est_gb:.2f} GB exceeds GPU total VRAM {total_gb:.2f} GB"
                )
        except RvRerenderError:
            raise
        except Exception as exc:
            raise DifixRuntimeUnavailableError(f"failed to query CUDA device {self.config.device!r}: {exc}") from exc

        pipe_cls = getattr(diffusers, "DifixPipeline", None) or getattr(diffusers, "DiffusionPipeline", None)
        if pipe_cls is None:
            raise DifixRuntimeUnavailableError("diffusers missing DifixPipeline / DiffusionPipeline")

        try:
            # Pure FP32 enforced for Pascal SM 6.1 (GTX 1080 Ti): never silently cast to FP16/BF16.
            pipe = pipe_cls.from_pretrained(
                self.config.model_id,
                torch_dtype=torch.float32,
                trust_remote_code=True,
            )
            pipe = pipe.to(self.config.device, dtype=torch.float32)
        except Exception as exc:
            raise DifixRuntimeUnavailableError(
                f"failed to load Difix3D+ model {self.config.model_id!r}: {exc}"
            ) from exc

        self._torch = torch
        self._pipe = pipe
        return est_gb

    def rerender_frame(
        self,
        frame: RerenderInputFrame,
        ref_rgb: np.ndarray | None = None,
    ) -> np.ndarray:
        frame.validate()
        h, w = frame.rgb.shape[:2]
        if self.spec.requires_ref:
            if ref_rgb is None:
                raise RvRerenderError(f"{self.config.model_id!r} requires a reference RGB frame (ref_rgb)")
            if not isinstance(ref_rgb, np.ndarray) or ref_rgb.shape != frame.rgb.shape or ref_rgb.dtype != np.uint8:
                raise RvRerenderError(
                    f"ref_rgb must be {frame.rgb.shape} uint8, got "
                    f"{getattr(ref_rgb, 'shape', None)} {getattr(ref_rgb, 'dtype', None)}"
                )

        self._ensure_loaded(w, h)
        try:
            pil_image = importlib.import_module("PIL.Image")
        except Exception as exc:
            raise DifixRuntimeUnavailableError(f"live Difix backend requires Pillow: {exc}") from exc

        img_in = pil_image.fromarray(frame.rgb, mode="RGB")
        kwargs: dict[str, Any] = {
            "prompt": self.config.prompt,
            "image": img_in,
            "num_inference_steps": self.spec.nfe_steps,
            "timesteps": [199],
            "guidance_scale": 0.0,
        }
        if self.spec.requires_ref and ref_rgb is not None:
            kwargs["ref_image"] = pil_image.fromarray(ref_rgb, mode="RGB")

        with self._torch.no_grad():
            res = self._pipe(**kwargs)
        out_img = res.images[0]
        out_np = np.asarray(out_img.convert("RGB"), dtype=np.uint8)
        if out_np.shape[:2] != (h, w):
            out_np = cv2.resize(out_np, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(out_np, dtype=np.uint8)
