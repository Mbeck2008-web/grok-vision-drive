"""LoRA checkpoints in the safetensors file format, with no dependency on the safetensors package.

Format (https://github.com/huggingface/safetensors): 8-byte little-endian header length N, N bytes of
JSON header {name: {dtype, shape, data_offsets: [begin, end]}, "__metadata__": {str: str}}, then the raw
tensor bytes. Files written here load with safetensors.torch.load_file / safe_open and vice versa (the
tests cross-check against the real package when it is installed). Reading validates the header and that
the offsets tile the data exactly, so a truncated or padded file raises ValueError.

Only adapter weights go in a checkpoint (see model.lora_state_dict); the base model is never saved.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
_NAMES = {v: k for k, v in _DTYPES.items()}
_MAX_HEADER = 16 * 1024 * 1024


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_lora_file(path: str | Path, state: dict[str, torch.Tensor], metadata: dict[str, str] | None = None) -> str:
    """Write state (name -> float tensor) atomically; returns the file's sha256."""
    if not state:
        raise ValueError("refusing to write an empty LoRA checkpoint")
    header: dict = {}
    blobs: list[bytes] = []
    off = 0
    for name in sorted(state):
        t = state[name].detach().cpu().contiguous()
        if t.dtype not in _NAMES:
            raise ValueError(f"{name}: unsupported dtype {t.dtype}")
        b = t.view(torch.uint8).numpy().tobytes() if t.numel() else b""
        header[name] = {"dtype": _NAMES[t.dtype], "shape": list(t.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(len(hb).to_bytes(8, "little"))
        f.write(hb)
        for b in blobs:
            f.write(b)
    os.replace(tmp, path)
    return file_sha256(path)


def load_lora_file(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """(state, metadata) from a safetensors file; ValueError on any structural problem."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: too short for a safetensors file")
    n = int.from_bytes(raw[:8], "little")
    if n > _MAX_HEADER or 8 + n > len(raw):
        raise ValueError(f"{path}: bad header length {n}")
    try:
        header = json.loads(raw[8:8 + n])
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{path}: header is not JSON ({e})") from e
    meta = header.pop("__metadata__", {})
    data = memoryview(raw)[8 + n:]
    spans, state = [], {}
    for name, ent in header.items():
        dt = _DTYPES.get(ent.get("dtype"))
        shape, (b, e) = ent.get("shape"), ent.get("data_offsets", (None, None))
        if dt is None or not isinstance(shape, list) or not isinstance(b, int) or not isinstance(e, int):
            raise ValueError(f"{path}: bad entry {name!r}")
        numel = 1
        for s in shape:
            numel *= int(s)
        if not 0 <= b <= e <= len(data) or e - b != numel * torch.empty(0, dtype=dt).element_size():
            raise ValueError(f"{path}: entry {name!r} offsets/size do not match its shape")
        spans.append((b, e))
        buf = bytearray(data[b:e])
        state[name] = (torch.frombuffer(buf, dtype=dt).reshape(shape).clone() if numel else torch.empty(shape, dtype=dt))
    spans.sort()
    pos = 0
    for b, e in spans:
        if b != pos:
            raise ValueError(f"{path}: tensor data has a gap or overlap at byte {pos}")
        pos = e
    if pos != len(data):
        raise ValueError(f"{path}: {len(data) - pos} stray bytes after the last tensor (truncated or padded file)")
    return state, {str(k): str(v) for k, v in meta.items()}
