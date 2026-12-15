#!/usr/bin/env python3
"""--sim-stamp (default off): each camera frame gets a sim-time stamp (State.time clock) at capture.

Stub: a fake clock drives time.time / perf_counter / monotonic / sleep. The sim clock runs at a
per-tick rate drawn from U(0.55, 1.0) x a per-advance wobble U(0.95, 1.05) of wall time. Each camera
read takes 2-10 ms and paints the sim time it saw into the picture; the vehicle poll comes 0.10-0.30 s
after the camera reads (injected jitter), so wall ticks run ~0.12-0.34 s. Every 7th read of a camera
re-serves the previous picture (no re-render: the clip015 duplicate-frame pattern).

Checks:
* AC1 flag off is byte-identical to origin/main 4661094 on the same stub (golden sha256 below was
  produced by running this file's --golden mode on a base worktree).
* AC2 old-format rows (no sim_* / cap_* fields) load; the helper returns None (row pose fallback).
* AC3 flag on: max pose error <= 0.02 s-equivalent; row pose and a wall-clock mapping both fail it.
* repeat: a re-served picture carries the previous read's sim stamp, never the current tick's.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gvd_test_env import collect_root  # noqa: E402
import scripts.collect_scene_lanes as collect  # noqa: E402
import scripts.test_collect_tick as tick  # noqa: E402
from python.collect.auto_mode import stop_file  # noqa: E402
from python.data import capture_stamp as cs  # noqa: E402

V = 20.0  # m per sim second along +y
STATE_AHEAD_S = 0.667  # State.time = sim + 0.667 (as on the live fake in test_collect_stepped)
BOUND_S = 0.02
REPEAT_EVERY = 7
# sha256 of every deterministic output file of a flag-off stub run on origin/main 4661094 (seed 15, 24 polls).
# collect.json and ticks.jsonl differ between two base runs (real wall/cpu inside) and are not compared.
GOLDEN: dict[str, str] = {
    'STOP': '6c45cb72a36e63d522aa54ed8adbd7a29a989474f2f77e0458af8800564ef3cb',
    'cameras.json': '79c71ec7072aec99823d476dd070eca511d951ec40e41ea207ae8d35fded58e8',
    'gt.jsonl': '586c1aafe9dc508c3a63e63dd7fa6612100d9b03b2a9ae6963c83d113d694332',
    'raw/main/000/000000.png': 'cabb72e758156fe1e7a6981955be0f7fa6327cdd874151df90f44165d2376dde',
    'raw/main/000/000001.png': '853ac5642fd763eafeb554223b98296137a3d060525799b6ab3d23d46e637b10',
    'raw/main/000/000002.png': '7ee6ecd64df661279f92c5ff51e100bcc8c408d26a65be7dcedd9d633b6e2f0a',
    'raw/main/000/000003.png': '5581bf1bdc70c33f87604f0798926a4a8f1cd88db5969e14a9b081a82d498d12',
    'raw/main/000/000004.png': '990eef30c493e4d8b831a2ac049a4e35b4467e4ad443462a7329cf29501286e7',
    'raw/main/000/000005.png': '61cfdb2ced0038834cc119fbd73283c06329f4bab7dab9f8dda3b6a387eb6c29',
    'raw/main/000/000006.png': '61cfdb2ced0038834cc119fbd73283c06329f4bab7dab9f8dda3b6a387eb6c29',
    'raw/main/000/000007.png': '2a67d38f63cfcf7741dea7e4f7208415b15fc7e41048a0964aecefd0a5e7ac97',
    'raw/main/000/000008.png': 'df47aeae9ca8123b7b4791fea1fe72218c8fdf511df01117cfadeb1673651c8d',
    'raw/main/000/000009.png': '20de51c0ef3f0771a7b0312486bc96de2aa6f0e0799fda5777b8f1401df29edc',
    'raw/main/000/000010.png': 'aef4b1efb96acaabf60971dc32bd39adfebb760cb0500d9816a52c575fa82044',
    'raw/main/000/000011.png': '0c7484eeea812fe18643ab4c3c2ceb48e53c8e28852c88b322404a5ccae6b689',
    'raw/main/000/000012.png': '334975027d72041335024a6caf0db8ac8bfc85fdf542f6f663b67a7bb4f39e06',
    'raw/main/000/000013.png': '334975027d72041335024a6caf0db8ac8bfc85fdf542f6f663b67a7bb4f39e06',
    'raw/main/000/000014.png': '9e1ae4ee8b8bfb3a5c2e36bb9a5c96aae486eb9da6cc2482a43e984e7124c358',
    'raw/main/000/000015.png': '8ba2269043a08a0c15e1034ef41b353792ce61806d7ce7f7d6e15427f39727d6',
    'raw/main/000/000016.png': '4726970ddfed8c6ee24e87e8c9ef4dda37a16be354a38635bbc8c48e961bc736',
    'raw/main/000/000017.png': 'dddc48650fe4cdd60e203f1f4fc2cbe5b36f6e6355472d41b58584b3441d3ca3',
    'raw/main/000/000018.png': '50bd92f9cc6a4142dc8f423ebe889c5ad535b3e1fe071eb0a6f3aa5b5aee9a4b',
    'raw/main/000/000019.png': '4378e14d4f56d2f6bcc9613d3a4adf7d4ab4da3b7b77470c71475909fb1d7cf9',
    'raw/main/000/000020.png': '4378e14d4f56d2f6bcc9613d3a4adf7d4ab4da3b7b77470c71475909fb1d7cf9',
    'raw/main/000/000021.png': 'ec83c63dd20b6235b7d1271812888108eac1936a5985d19043ed4d56a1ad1d56',
    'raw/main/000/000022.png': '8caed26da75342136ed80b19b312e0a35ad05c3930956191b02c421940c2ce0d',
    'raw/main/000/000023.png': 'bfa11ca6bf9a809a89701d89b0049f4d0d5ba9b64074df29af6d333eaafb9363',
    'raw/pillarL/000/000001.png': 'efc8718d4df83ced5f0865d3d4812f8239a451fdd197cd6aa006900d87b49528',
    'raw/pillarL/000/000002.png': 'af46c3524f95dc2258d0ce58b3bb7e1b190418eef1849fef67425a77730f796d',
    'raw/pillarL/000/000003.png': '15a2b277eeac1d3775bbc75c400f8bef63e6cf5e08d91584b1c03c1d89ffd93d',
    'raw/pillarL/000/000004.png': 'df4a32c2537a99cc86f96daf849b7930455468b3f98a17c5a14237a685b972a4',
    'raw/pillarL/000/000005.png': '3b5933e80fc12ad46c5f1db506476cf742b289c2db3aedb0d16bf312e439f352',
    'raw/pillarL/000/000006.png': '3b5933e80fc12ad46c5f1db506476cf742b289c2db3aedb0d16bf312e439f352',
    'raw/pillarL/000/000007.png': '6da9fdb9710360eb489312f91334dfe4e94a1dea8deb0891e46369dfddcf2c5d',
    'raw/pillarL/000/000009.png': 'bcfc5b5e1bca66e697681d3e7fbb5137a4d993eeac24ce84d137f1103b4373cd',
    'raw/pillarL/000/000010.png': 'f69add2230863364afd891f50969e1e0ee7adb174683c8c90858f76e81dfea9b',
    'raw/pillarL/000/000011.png': '0814e1a0ac35440799293f0b82308073884a1ab25ee6eabd420de94ddbef137a',
    'raw/pillarL/000/000012.png': 'd43f4c964af74e5f61272bbd6557b222ef1b6ccb7c30e25e06ec26fbb6114e24',
    'raw/pillarL/000/000013.png': 'd43f4c964af74e5f61272bbd6557b222ef1b6ccb7c30e25e06ec26fbb6114e24',
    'raw/pillarL/000/000014.png': 'de0283414400486e021dc17593ff83e8e9f50f54dfa23e23d3b93f3f8de69f04',
    'raw/pillarL/000/000016.png': '43dbf7d7e27a0180fc54cac0f2e48db0f568df94f2c4668b89a9585d3ed34168',
    'raw/pillarL/000/000017.png': '5ca8f48a36bda7b050b7a5dfa19743c4a7afde36b2d83df3a7fa877a981cad09',
    'raw/pillarL/000/000018.png': '72e720d12cb4676e5c133e29d0742ee620ae66c289f867fb584b6981ed96a2ff',
    'raw/pillarL/000/000019.png': '6e5e8187729f996131d2d800f56fe8ac781585bfa9502a0961aa71a1a8b69e2a',
    'raw/pillarL/000/000020.png': '6e5e8187729f996131d2d800f56fe8ac781585bfa9502a0961aa71a1a8b69e2a',
    'raw/pillarL/000/000021.png': '52b2720c3b2ba8572f26d62e4725760126d1a69f7dcfaa4f64228ae775392ae2',
    'raw/pillarL/000/000022.png': '1257791e886643057b73345cabaddc8b311f0defa97ee065e7d37fa05c1076c0',
    'raw/pillarL/000/000023.png': '09e5d883d08d3f5743aa26cf10e1c6fb58f59b618af309e4fe60bcf2015e4b82',
    'raw_layout.json': '8c0cc5cb1646990f0e43472281289b46333c1e151d59d4f2aa3fc8b2bee9f611',
    'signals.jsonl': 'f94208dd16c09f105626f6f903028ebcffd29526c188dff422c2c909a32ca8a7',
    'state.jsonl': '74e8107ac231c1ede808535376277d45e6806e46a6d6f32cdf18765fd637b2cc',
}


class FakeClock:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.t = 5000.0
        self.sim = 0.0
        self.rate = 0.8
        self.tick_gaps: list[float] = []

    def advance(self, dt: float) -> None:
        dt = max(0.0, float(dt))
        self.sim += dt * self.rate * self.rng.uniform(0.95, 1.05)
        self.t += dt

    def new_tick_rate(self) -> None:
        self.rate = self.rng.uniform(0.55, 1.0)


class _Patch:
    """Swap the time module's clocks for the fake (the collector and its threads share one module)."""

    NAMES = ("time", "perf_counter", "monotonic", "sleep")

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.saved = {n: getattr(time, n) for n in self.NAMES}

    def __enter__(self):
        c = self.clock
        time.time = lambda: c.t  # type: ignore[assignment]
        time.perf_counter = lambda: c.t - 4000.0  # type: ignore[assignment]
        time.monotonic = lambda: c.t - 3000.0  # type: ignore[assignment]
        time.sleep = lambda s=0.0: c.advance(float(s or 0.0))  # type: ignore[assignment]
        return self

    def __exit__(self, *exc) -> None:
        for n, f in self.saved.items():
            setattr(time, n, f)


def encode(ms: int) -> np.ndarray:
    image = np.full((8, 8, 3), 50, dtype=np.uint8)
    image[0, 0] = ms % 256
    image[0, 1] = (ms // 256) % 256
    image[0, 2] = (ms // 65536) % 256
    return image


def decode(image: np.ndarray) -> float:
    px = np.asarray(image)[0]
    return (int(px[0][0]) + 256 * int(px[1][0]) + 65536 * int(px[2][0])) / 1000.0


class _Cam:
    def __init__(self, clock: FakeClock, cid: str) -> None:
        self.clock, self.cid, self.reads, self.last = clock, cid, 0, None
        self.truth: list[float] = []

    def poll(self) -> dict[str, np.ndarray]:
        c = self.clock
        c.advance(c.rng.uniform(0.002, 0.010))
        self.reads += 1
        if self.last is None or self.reads % REPEAT_EVERY != 0:
            self.last = encode(int(round(c.sim * 1000.0)))
        c.advance(c.rng.uniform(0.002, 0.010))
        return {"colour": self.last.copy()}


class _Vehicle(tick._Vehicle):
    def __init__(self, stop: Path, clock: FakeClock, stop_after: int) -> None:
        super().__init__(stop, stop_after)
        self.clock = clock
        self._last_t: float | None = None

    def poll_sensors(self) -> None:
        c = self.clock
        c.advance(c.rng.uniform(0.10, 0.30))  # work between the camera reads and the pose read
        if self._last_t is not None:
            c.tick_gaps.append(c.t - self._last_t)
        self._last_t = c.t
        super().poll_sensors()
        s = c.sim
        self.state["time"] = s + STATE_AHEAD_S
        self.state["pos"] = [0.4, 12.0 + V * s, 0.5]
        self.state["dir"] = [0.0, 1.0, 0.0]
        self.state["vel"] = [0.0, V * c.rate, 0.0]
        c.new_tick_rate()


def run(extra: list[str], *, seed: int = 15, polls: int = 24, keep_files: bool = False):
    """One collector run on the stub. Returns (rows, {relpath: bytes-sha256}, {relpath: picture sim}, clock, error)."""
    clock = FakeClock(seed)
    cams = {"main": _Cam(clock, "main"), "pillarL": _Cam(clock, "pillarL")}
    hashes: dict[str, str] = {}
    pictures: dict[str, float] = {}
    rows: list[dict] = []
    error = None
    with collect_root() as root:
        out = root / "scene"
        vehicle = _Vehicle(stop_file(out), clock, polls)
        bng = tick._Bng(vehicle)
        orig_cams = collect._attach_cameras
        import contextlib
        import io

        buf = io.StringIO()
        with _Patch(clock):
            try:
                def _open(*a, **k):
                    return bng

                import python.sensors.tech as tech
                import python.debug.gt_logger as gt_logger
                saved = (tech.open_tech_beamngpy, tech.widen_socket_timeout, tech.release_tech_beamngpy, gt_logger.load_road_polys)
                tech.open_tech_beamngpy = _open
                tech.widen_socket_timeout = lambda *a, **k: None
                tech.release_tech_beamngpy = lambda *a, **k: None
                gt_logger.load_road_polys = lambda s: ([tick.RoadPoly("r", [(0.0, 0.0), (0.0, 800.0)], 7.0)], "")
                collect._attach_cameras = lambda s, v, c: dict(cams)
                with contextlib.redirect_stdout(buf):
                    collect.main(["--minutes", "1", "--data-dir", str(root), "--out", str(out), "--host", "127.0.0.1",
                                  "--port", "1", "--rates", "main=10,pillarL=4"] + list(extra))
            except BaseException as exc:  # noqa: BLE001 - argparse SystemExit included; the caller checks it
                error = exc
            finally:
                collect._attach_cameras = orig_cams
                tech.open_tech_beamngpy, tech.widen_socket_timeout, tech.release_tech_beamngpy, gt_logger.load_road_polys = saved
        path = out / "state.jsonl"
        if path.is_file():
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
        for f in sorted(p for p in out.rglob("*") if p.is_file()):
            rel = f.relative_to(out).as_posix()
            hashes[rel] = hashlib.sha256(f.read_bytes()).hexdigest()
            if f.suffix == ".png" and rel.startswith("raw/"):
                import cv2

                im = cv2.imread(str(f), cv2.IMREAD_COLOR)
                if im is not None:
                    pictures[rel] = decode(im)
    return rows, hashes, pictures, clock, error, buf.getvalue()


def _cam_frames(rows, pictures):
    """(k, cid, truth sim in State clock) for every written frame whose picture decoded."""
    out = []
    for k, row in enumerate(rows):
        for cid, meta in (row.get("cams") or {}).items():
            f = str(meta.get("file") or "")
            if f in pictures:
                out.append((k, cid, pictures[f] + STATE_AHEAD_S))
    return out


def _pose_err_s(pose, truth_state_t):
    if pose is None:
        return None
    want = 12.0 + V * (truth_state_t - STATE_AHEAD_S)
    return abs(float(pose["pos"][1]) - want) / V


def _row_pose(row):
    return {"pos": row["ego"]["pos"]}


def check_flag_on_accuracy() -> dict:
    from python.data import sim_stamp

    rows, _h, pictures, clock, error, text = run(["--sim-stamp", "on"])
    assert error is None, (error, text[-800:])
    frames = _cam_frames(rows, pictures)
    assert len(frames) >= 15, (len(frames), text[-600:])
    gaps = clock.tick_gaps
    assert gaps and min(gaps) >= 0.10 and max(gaps) <= 0.40, (min(gaps), max(gaps))
    on, row_e, wall_e, perf_e, skipped = [], [], [], [], 0
    for k, cid, truth in frames:
        meta = rows[k]["cams"][cid]
        assert meta.get("sim_clock") == cs.CLOCK_SIM or meta.get("sim_how") == "none", meta
        pose = sim_stamp.pose_at_cam(rows, k, cid)
        e = _pose_err_s(pose, truth)
        if e is None:
            skipped += 1  # first read / no bracketing ego reads: row-pose fallback, declared
            assert meta.get("sim_est") is None or k <= 1, (k, cid, meta)
            continue
        on.append(e)
        row_e.append(_pose_err_s(_row_pose(rows[k]), truth))
        # wall mapping: pretend the sim runs at wall rate between the frame and the row
        tw = rows[k]["ego"]["sim_t"] - (rows[k]["t"] - meta["t"])
        wall_e.append(_pose_err_s(cs.ego_pose_at(rows, k, tw, cs.CLOCK_SIM), truth) if cs.ego_pose_at(rows, k, tw, cs.CLOCK_SIM) else _pose_err_s(_row_pose(rows[k]), truth))
        pb = cs.pose_bracket(rows, k, cid)
        if pb is not None and pb["how"] == "stamped":
            perf_e.append(_pose_err_s(pb["poses"][1], truth))
    assert len(on) >= 12 and skipped <= 4, (len(on), skipped)
    res = {"n": len(on), "skipped": skipped, "on_max": max(on), "on_p50": float(np.median(on)),
           "row_max": max(row_e), "row_p50": float(np.median(row_e)), "wall_max": max(wall_e), "wall_p50": float(np.median(wall_e)),
           "perf_bracket_max": max(perf_e) if perf_e else None, "perf_n": len(perf_e),
           "tick_gap_min": min(gaps), "tick_gap_max": max(gaps)}
    print("  accuracy", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
    assert res["on_max"] <= BOUND_S, res
    assert res["row_max"] > BOUND_S and res["wall_max"] > BOUND_S, res
    return res


def check_repeat_carries_previous_stamp() -> None:
    rows, _h, pictures, _c, error, text = run(["--sim-stamp", "on"])
    assert error is None, (error, text[-800:])
    reps = 0
    for k, row in enumerate(rows):
        for cid, meta in row["cams"].items():
            if meta.get("cap_how") == "repeat":
                reps += 1
                assert meta.get("sim_how") == "repeat", meta
                f = str(meta.get("file"))
                if f in pictures and meta.get("sim_est") is not None:
                    truth = pictures[f] + STATE_AHEAD_S
                    assert abs(meta["sim_est"] - truth) <= BOUND_S, (meta["sim_est"], truth)
                    assert meta["sim_est"] < row["ego"]["sim_t"] - 0.05, (meta, row["ego"]["sim_t"])
    assert reps >= 1, "stub served no repeat frame into a row"
    print(f"  repeat frames: {reps}, each carries the previous read's sim stamp")


def check_flag_on_fields() -> None:
    rows, _h, _p, _c, error, text = run(["--sim-stamp", "on"], polls=8)
    assert error is None, (error, text[-800:])
    assert rows, text[-600:]
    for row in rows:
        assert row["ego"].get("sim_pc") is not None, row["ego"]
        for cid, meta in row["cams"].items():
            for key in ("sim_lo", "sim_est", "sim_hi", "sim_how", "sim_clock"):
                assert key in meta, (cid, sorted(meta))
            assert "t" in meta  # wall clock stays its own field
            if meta["sim_est"] is not None:
                assert meta["sim_lo"] <= meta["sim_est"] <= meta["sim_hi"] <= row["ego"]["sim_t"] + 1e-9, (meta, row["ego"])
    print(f"  flag on: {len(rows)} rows carry sim_lo/est/hi/how/clock + ego.sim_pc; wall t kept")


def _deterministic(h: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in h.items() if k in GOLDEN}


def check_flag_off_byte_identical() -> None:
    assert GOLDEN, "no golden"
    for extra in ([], ["--sim-stamp", "off"]):
        if extra and not _flag_exists():
            raise AssertionError("--sim-stamp flag missing")
        rows, h, _p, _c, error, text = run(extra)
        assert error is None, (error, text[-800:])
        got = _deterministic(h)
        diff = sorted(k for k in GOLDEN if got.get(k) != GOLDEN[k])
        assert not diff, ("differs from base 4661094", diff[:6])
        assert all("sim_est" not in m for r in rows for m in r["cams"].values()), "flag off wrote sim fields"
        assert all("sim_pc" not in r["ego"] for r in rows)
    print(f"  flag off (default and explicit): {len(GOLDEN)} files byte-identical to base 4661094")


def _flag_exists() -> bool:
    return "--sim-stamp" in Path(collect.__file__).read_text(encoding="utf-8")


def check_old_clip_reads() -> None:
    from python.data import sim_stamp

    # clip015-format rows (pre-#299): no cap_*, no sim_*, ego.sim_t present.
    rows = []
    for i in range(4):
        rows.append({"t": 100.0 + 0.2 * i, "segment": 0, "ego": {"pos": [0.0, 2.0 * i, 0.0], "dir": [0.0, 1.0, 0.0], "sim_t": 50.0 + 0.1 * i},
                     "cams": {"main": {"file": "raw/main/000/%06d.png" % i, "t": 99.9 + 0.2 * i, "mono_before": 1.0, "mono_after": 1.0, "call_s": 4e-06, "dt_s": None}}})
    for k in range(len(rows)):
        assert sim_stamp.cam_sim_t(rows[k], "main") is None
        assert sim_stamp.pose_at_cam(rows, k, "main") is None
        assert cs.pose_bracket(rows, k, "main")["how"] == "unstamped"
    # and the real clip015 rows when present on this box
    p = Path("/workspace/rv-preview/v2src/clip015/state.jsonl")
    if p.is_file():
        real = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        n = sum(sim_stamp.pose_at_cam(real, k, c) is not None for k, r in enumerate(real) for c in r.get("cams", {}))
        assert n == 0, n
        print(f"  old clip: synthetic rows + clip015 ({len(real)} rows) read, every frame falls back to row pose")
    else:
        print("  old clip: synthetic rows read, fallback to row pose (clip015 not on this box)")


def golden() -> None:
    _rows, h, _p, _c, error, text = run([])
    assert error is None, (error, text[-800:])
    _rows2, h2, *_ = run([])
    det = {k: v for k, v in h.items() if h2.get(k) == v}
    print(json.dumps({"deterministic": det, "nondeterministic": sorted(set(h) - set(det))}, indent=1, sort_keys=True))


def check_flag_off_fails_bound() -> None:
    """Flag off (base behaviour): the row pose and a wall-clock mapping both miss the 0.02 s bound."""
    rows, _h, pictures, clock, error, text = run([])
    assert error is None, (error, text[-800:])
    frames = _cam_frames(rows, pictures)
    assert len(frames) >= 15, len(frames)
    row_e, wall_e = [], []
    for k, cid, truth in frames:
        if k < 1:
            continue
        meta = rows[k]["cams"][cid]
        row_e.append(_pose_err_s(_row_pose(rows[k]), truth))
        tw = rows[k]["ego"]["sim_t"] - (rows[k]["t"] - meta["t"])
        pw = cs.ego_pose_at(rows, k, tw, cs.CLOCK_SIM)
        wall_e.append(_pose_err_s(pw if pw else _row_pose(rows[k]), truth))
    print("  flag off: row pose max %.4f s p50 %.4f s; wall map max %.4f s p50 %.4f s (n=%d); tick gaps %.3f-%.3f s"
          % (max(row_e), float(np.median(row_e)), max(wall_e), float(np.median(wall_e)), len(row_e), min(clock.tick_gaps), max(clock.tick_gaps)))
    assert max(row_e) > BOUND_S and max(wall_e) > BOUND_S


CHECKS = [check_old_clip_reads, check_flag_off_byte_identical, check_flag_off_fails_bound, check_flag_on_fields, check_flag_on_accuracy, check_repeat_carries_previous_stamp]


def main() -> int:
    if "--golden" in sys.argv:
        golden()
        return 0
    import traceback

    bad = []
    for fn in CHECKS:
        try:
            fn()
            print(f"ok {fn.__name__}")
        except Exception:  # noqa: BLE001
            bad.append(fn.__name__)
            print(f"FAIL {fn.__name__}\n{traceback.format_exc()[-1500:]}")
    if bad:
        print("FAILED:", ", ".join(bad))
        return 1
    print("OK test_sim_stamp")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
