#!/usr/bin/env python3
"""Perf A/B for the per-camera fetch (spec: shared-cache gvd-cam-fetch-parallel.md). Offline, CPU, stub cameras.

Times ``collect._poll_cameras`` (the camera part of the collector tick: read + BGR + sig +
train_gt decode for every camera) with ``time.perf_counter`` and reports mean / p50 / p95 /
n per mode, plus process RSS before/after each mode in the same run. Modes run interleaved
(round-robin) so box load hits them alike:

* ``legacy_t0`` / ``legacy_tN``: this head with origin/main's per-cam work put back (numpy
  RGBA->BGR, full-frame sha256 sig): main's --cam-fetch serial / parallel.
* ``new_t0`` / ``new_tN``: this head (fused cv2 BGR, strided sig), --cam-fetch-threads 0 / N.

Stub: 8 cameras from config/cameras.yaml at live_res (x GVD_AB_SCALE), train_gt as configured,
stream_raw returns zero-copy memoryviews (like beamngpy 1.36 shared memory), 30-class palette.
Not BeamNG, not a live Hz number: the whole 176 ms loop tick also has veh/traffic waits.

No arguments (the IQU45 lane's ``scripts:`` job passes none). Env: GVD_AB_TICKS (per mode per
round, default 100), GVD_AB_ROUNDS (3), GVD_AB_THREADS ("2,4,8"), GVD_AB_SCALE (1.0),
GVD_AB_JSON (also write the result there).
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np  # noqa: E402

PALETTE_N = 30


class StubCam:
    def __init__(self, cid: str, w: int, h: int, gt: bool, seed: int) -> None:
        self.name = f"gvd_collect_{cid}"
        self.resolution = (w, h)
        self.is_render_depth = gt
        self.is_render_annotations = gt
        self.near_far_planes = (0.05, 300.0)
        rng = np.random.default_rng(seed)
        cols = rng.choice(256 ** 3, size=PALETTE_N, replace=False)
        self.gvd_sem_palette = {f"c{i}": (int(c) >> 16 & 255, int(c) >> 8 & 255, int(c) & 255) for i, c in enumerate(cols)}
        # two pictures alternate, so the sig sees "changed" every tick
        self._colour = [bytearray(rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8).tobytes()) for _ in range(2)]
        self._depth = bytearray(rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32).tobytes())
        ann = np.zeros((h, w, 4), dtype=np.uint8)
        pal = list(self.gvd_sem_palette.values())
        for i in range(8):
            ann[i * h // 8 : (i + 1) * h // 8, :, :3] = pal[i % len(pal)]
        self._ann = bytearray(ann.tobytes())
        self.k = 0

    def stream_raw(self) -> dict[str, Any]:
        self.k ^= 1
        raw: dict[str, Any] = {"colour": memoryview(self._colour[self.k])}
        if self.is_render_depth:
            raw["depth"] = memoryview(self._depth)
        if self.is_render_annotations:
            raw["annotation"] = memoryview(self._ann)
        return raw


def build_rig(scale: float) -> dict[str, StubCam]:
    from python.sensors.cameras import CAM_IDS, load_camera_config

    cams: dict[str, StubCam] = {}
    for i, spec in enumerate(load_camera_config().get("cameras") or []):
        cid = str(spec.get("id") or "")
        if cid not in CAM_IDS:
            continue
        res = spec.get("live_res") or [640, 480]
        w, h = max(8, int(int(res[0]) * scale)), max(8, int(int(res[1]) * scale))
        cams[cid] = StubCam(cid, w, h, bool(spec.get("train_gt")), i)
    return cams


def rss_mb() -> tuple[float | None, float | None]:
    """(current RSS, peak RSS) in MB: psutil when present, else /proc (Linux)."""
    try:
        import psutil

        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)
        return mi.rss / 2**20, (peak / 2**20 if peak else None)
    except Exception:  # noqa: BLE001
        pass
    try:
        cur = peak = None
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                cur = int(line.split()[1]) / 1024
            elif line.startswith("VmHWM:"):
                peak = int(line.split()[1]) / 1024
        return cur, peak
    except Exception:  # noqa: BLE001
        return None, None


class Legacy:
    """Put origin/main's per-cam work back (numpy BGR, full sha256 sig) for the legacy modes."""

    def __init__(self) -> None:
        from python.data import capture_stamp
        from python.sensors import cameras

        self.cs, self.cam = capture_stamp, cameras
        self.real = (capture_stamp.frame_sig_strided, cameras._rgb_to_bgr_fused)

    def __enter__(self) -> None:
        self.cs.frame_sig_strided = lambda image, *a, **k: self.cs.frame_sig(image)
        self.cam._rgb_to_bgr_fused = lambda arr: None

    def __exit__(self, *exc: Any) -> None:
        self.cs.frame_sig_strided, self.cam._rgb_to_bgr_fused = self.real


def pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))]


def main() -> int:
    import scripts.collect_scene_lanes as collect

    ticks = int(os.environ.get("GVD_AB_TICKS", "100"))
    rounds = int(os.environ.get("GVD_AB_ROUNDS", "3"))
    scale = float(os.environ.get("GVD_AB_SCALE", "1.0"))
    tn = [int(x) for x in os.environ.get("GVD_AB_THREADS", "2,4,8").split(",") if x.strip()]
    cams = build_rig(scale)
    modes: list[tuple[str, bool, int]] = [("legacy_t0", True, 0), ("legacy_t8", True, 8), ("new_t0", False, 0)]
    modes += [(f"new_t{n}", False, n) for n in tn]
    times: dict[str, list[float]] = {m[0]: [] for m in modes}
    rss: dict[str, list[dict[str, Any]]] = {m[0]: [] for m in modes}
    rss0 = rss_mb()
    t_start = time.perf_counter()
    for r in range(rounds):
        for name, legacy, n in modes:
            ctx = Legacy() if legacy else None
            if ctx:
                ctx.__enter__()
            try:
                collect._CAP_PREV.clear()
                for _ in range(10):  # warm-up, not counted
                    collect._poll_cameras(cams, threads=n)
                    collect.take_train_gt()
                before = rss_mb()
                for _ in range(ticks):
                    t0 = time.perf_counter()
                    frames, _st, reasons = collect._poll_cameras(cams, threads=n)
                    collect.take_train_gt()
                    times[name].append((time.perf_counter() - t0) * 1000.0)
                    if reasons or len(frames) != len(cams):
                        print(f"ab ERROR {name}: reasons={reasons}", flush=True)
                        return 1
                after = rss_mb()
                rss[name].append({"round": r, "rss_before_mb": before[0], "rss_after_mb": after[0], "peak_mb": after[1]})
            finally:
                if ctx:
                    ctx.__exit__(None, None, None)
            collect._shutdown_fetch_pool()
    rss1 = rss_mb()
    res = {cid: list(c.resolution) for cid, c in cams.items()}
    out: dict[str, Any] = {
        "host": platform.node(), "platform": platform.platform(), "python": platform.python_version(),
        "cpus": os.cpu_count(), "cams": len(cams), "res": res, "train_gt": sum(c.is_render_depth for c in cams.values()),
        "palette": PALETTE_N, "ticks_per_round": ticks, "rounds": rounds, "scale": scale, "clock": "time.perf_counter",
        "wall_s": round(time.perf_counter() - t_start, 1), "rss_start_mb": rss0[0], "rss_end_mb": rss1[0],
        "peak_end_mb": rss1[1], "modes": {},
    }
    print(f"ab host={out['host']} platform={out['platform']} cpus={out['cpus']} cams={len(cams)} scale={scale} "
          f"train_gt={out['train_gt']} ticks/mode={ticks * rounds} (x{rounds} rounds interleaved) clock=perf_counter")
    base = statistics.fmean(times["legacy_t8"])
    for name, _l, _n in modes:
        xs = times[name]
        d_rss = [x["rss_after_mb"] - x["rss_before_mb"] for x in rss[name] if x["rss_after_mb"] is not None]
        row = {"n": len(xs), "mean_ms": statistics.fmean(xs), "p50_ms": pct(xs, 0.5), "p95_ms": pct(xs, 0.95),
               "max_ms": max(xs), "rss_delta_mb_per_round": d_rss, "rss": rss[name]}
        out["modes"][name] = row
        print(f"ab {name:10s} n={row['n']} mean={row['mean_ms']:.2f} p50={row['p50_ms']:.2f} p95={row['p95_ms']:.2f} "
              f"max={row['max_ms']:.2f} ms  vs legacy_t8(main default) {row['mean_ms'] - base:+.2f} ms  "
              f"rss_delta_mb={[round(v, 1) for v in d_rss]}")
    print(f"ab rss start={rss0[0]} end={rss1[0]} peak_end={rss1[1]} MB; wall {out['wall_s']} s")
    print("ab note: camera fetch part of the tick only (stub); not BeamNG, not the whole loop tick")
    dest = os.environ.get("GVD_AB_JSON", "").strip()
    if dest:
        Path(dest).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
