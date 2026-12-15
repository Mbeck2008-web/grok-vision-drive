#!/usr/bin/env python3
"""--sim-stamp (default off): each camera frame gets a sim-time stamp (State.time clock) at capture.

Stub: a fake clock drives time.time / perf_counter / monotonic / sleep. The sim clock runs at a
per-tick rate drawn from U(0.55, 1.0) x a per-advance wobble U(0.95, 1.05) of wall time. Each camera
read takes 2-10 ms and paints the sim time it saw into the picture; the vehicle poll comes 0.10-0.30 s
after the camera reads (injected jitter), so wall ticks run ~0.12-0.34 s. Every 7th read of a camera
re-serves the previous picture (no re-render: the clip015 duplicate-frame pattern). The 0.10-0.30 s work
gap sits between _poll_cameras and the ego read (outside both windows); the State read takes 4-12 ms with
the pose sampled in its middle. Helper-thread sleeps do not move the fake clock.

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
import threading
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
# collect.json and ticks.jsonl carry real wall/cpu time and differ between base runs: not compared.
GOLDEN: dict[str, str] = {
    'STOP': '6c45cb72a36e63d522aa54ed8adbd7a29a989474f2f77e0458af8800564ef3cb',
    'cameras.json': '79c71ec7072aec99823d476dd070eca511d951ec40e41ea207ae8d35fded58e8',
    'gt.jsonl': '612a0342e4e3fdf506aeb0ab961ed03d9506b673b795f0533662217568edcd4c',
    'raw/main/000/000000.png': 'cabb72e758156fe1e7a6981955be0f7fa6327cdd874151df90f44165d2376dde',
    'raw/main/000/000001.png': 'c35c7a98447a2c85869743c3981714ae900030f226e24f1085b0950ce911e435',
    'raw/main/000/000002.png': 'f69e5f45a8491db4ec082a12f20c7b86f70f39a20ddf3aabb5536a7eebb83e31',
    'raw/main/000/000003.png': '4f667925a550ca66c849254f2c60b30eeb836bb1796f8674d67addefa20c67ef',
    'raw/main/000/000004.png': 'd115fc8d25ce01700eaf333cd7dd28ce6d508f28e9bf40f67ae7293c88846e7b',
    'raw/main/000/000005.png': 'b10c4444d5bc74792a3c0cedf58f1b7f4159ae34dad417f08fc24775f69973bc',
    'raw/main/000/000006.png': 'b10c4444d5bc74792a3c0cedf58f1b7f4159ae34dad417f08fc24775f69973bc',
    'raw/main/000/000007.png': '26485fad9d4bd7d310c1d5a7402b262fe17e66eef192bfc5e20a9f169f211c29',
    'raw/main/000/000008.png': '7d00d47edc9da4ad00e3c8e4dac4b304774e16529f90ce13d7aef641c3d1c941',
    'raw/main/000/000009.png': '3f548d43fb44750b305e4eb8e4aa28270ebd4abae4567d8fd0d288572c944363',
    'raw/main/000/000010.png': '46461e0b06678d5b93c3d1abf0df69a56830facc782815599ada284fc7168397',
    'raw/main/000/000011.png': '39ff786604b0f3621a2eb13fb18210c59a7a30632cb2d09fbc5fa4fb72489a17',
    'raw/main/000/000012.png': '5d19e5d652e12d265ceb6d3887a3995733cd968915845a9a0a929a87e67842c8',
    'raw/main/000/000013.png': '5d19e5d652e12d265ceb6d3887a3995733cd968915845a9a0a929a87e67842c8',
    'raw/main/000/000014.png': '59af6e37382fd4a6b31925c980eb27c4e1f51334e277a93c7765c1683992f037',
    'raw/main/000/000015.png': 'c7a89365cb306543aae7968900e0bb7505190676ab971441a5764640a6cbd1e0',
    'raw/main/000/000016.png': 'd0d23a286f9c91b39ee5b77836e633b23fa4fc07492e37755a82496e8cbaeaa1',
    'raw/main/000/000017.png': '12ca397cc4ee83047a2f4c45ec48296160ef04323119d3333a9e292982e6a074',
    'raw/main/000/000018.png': 'c2d805560787078e485e7e3636063395f7c7e44ee6fd8538715f97c99cad66f6',
    'raw/main/000/000019.png': '89205f66c416ec36168274264ee70864280ebb47c291384ca84dc88d35594408',
    'raw/main/000/000020.png': '89205f66c416ec36168274264ee70864280ebb47c291384ca84dc88d35594408',
    'raw/main/000/000021.png': 'f567041c624fdfe29de2da5dc674f4319c55cdca015137e9ad36b079a7e0290e',
    'raw/main/000/000022.png': 'dc03dcbe7ccc5687735fc754739d663ec56b980d6e2c667fbdd59b88eaa38805',
    'raw/main/000/000023.png': '49e259a7608a7c050d24039871b7a3dbcd640cf31a5a4c6539a2ff551e5c1fa5',
    'raw/pillarL/000/000001.png': '70612f35aa3375ddc00493597cb898012b8c953b7466180560885006f21adfc2',
    'raw/pillarL/000/000002.png': '3d5d663b21aa18b9c6827cc99f58ceb6970b7262da8e360fb5e8b687fe71d60b',
    'raw/pillarL/000/000003.png': '9d3853efceab38154d9a2e3976665f2acdeb4cbc57460d7fd8902976f82920d8',
    'raw/pillarL/000/000004.png': '77e254194f1105e83c7d740db499a4622fd808a651d77589030b04594d7837fc',
    'raw/pillarL/000/000005.png': '831c54964a165ed878511f1b52b417da9d5b8b348562ef5e97108b322ac0c3d9',
    'raw/pillarL/000/000006.png': '831c54964a165ed878511f1b52b417da9d5b8b348562ef5e97108b322ac0c3d9',
    'raw/pillarL/000/000008.png': '5c0a339022aa3fd6b896623a7da22fc2c72842a4223e28d94302085bdf8b94f9',
    'raw/pillarL/000/000009.png': '036736e70fc5a498b23f5e89347f28207048d6e76fb386d928d802010ce460cd',
    'raw/pillarL/000/000010.png': '174f52c16f73f63f2dabfc7a04f64f2f164c0b454251be5cdb6dc4aabeb38b74',
    'raw/pillarL/000/000011.png': '2e70899f802c7f5a83cd26f8527261855549093c1b6d9b306875330cfb5394c5',
    'raw/pillarL/000/000012.png': '6e42030ce752eb28f0a069882b67d6fd4f7fb06c6f88f573ca287ab271c1388f',
    'raw/pillarL/000/000013.png': '6e42030ce752eb28f0a069882b67d6fd4f7fb06c6f88f573ca287ab271c1388f',
    'raw/pillarL/000/000014.png': '441910a7dc94e98a4d16804108f2ad5f390d4735cf86477ac8798e1ce2c37b0c',
    'raw/pillarL/000/000015.png': '5d3dcb26e04919a00fef8b9d3b05f1707770a913fa903f16c91bd67d0bcaeb87',
    'raw/pillarL/000/000016.png': '95b9a2d1a358d70abca7787ea69457917ed9d1415b2eca73657373f8ae6b559f',
    'raw/pillarL/000/000017.png': '69a72574e7f447ed7d7b4fa32dece75f32804680992b693b589e6bd0cef063b0',
    'raw/pillarL/000/000018.png': 'b34010c816db1f842241b01d83224f8413430389f602bdd3796ad2aeb95585a1',
    'raw/pillarL/000/000019.png': '2f49e5bc4702c9b26b0b00680c668f9199411bd0d69b3717ff38659f341f17bd',
    'raw/pillarL/000/000020.png': '2f49e5bc4702c9b26b0b00680c668f9199411bd0d69b3717ff38659f341f17bd',
    'raw/pillarL/000/000021.png': 'f0d0f0996708911f319d21e209c41f48c1f73d86bc0fcab275fd1d99cf1d6a72',
    'raw/pillarL/000/000022.png': 'd979f7d50f623851bae77d4655746f53d8211696a7002524acb99f23651c938d',
    'raw/pillarL/000/000023.png': '7c794e68437052e8057b4b8fa6b0bf06d69575721179855a28d028ca618d047a',
    'raw_layout.json': '8c0cc5cb1646990f0e43472281289b46333c1e151d59d4f2aa3fc8b2bee9f611',
    'signals.jsonl': '014101108b06bd3a3d0b65be9b80fe53c34c15e82932f78cc7a23d0b83e8222c',
    'state.jsonl': 'd15fdcb53371eeed4a948cdf07d8c8551fc4ec1913a87d2c771a82a56d75e038',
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
        real_sleep = self.saved["sleep"]

        def _sleep(s=0.0):
            # Only the collector loop's own sleeps move the fake clock; helper threads and library
            # wait loops (subprocess.wait polls with sleep) must not: their count depends on real timing.
            caller = sys._getframe(1).f_code.co_filename.replace("\\", "/")
            if threading.current_thread() is threading.main_thread() and caller.endswith("scripts/collect_scene_lanes.py"):
                c.advance(float(s or 0.0))
            else:
                real_sleep(min(float(s or 0.0), 0.001))

        time.sleep = _sleep  # type: ignore[assignment]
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
        c.advance(c.rng.uniform(0.002, 0.006))  # the State read itself; the pose is sampled mid-read
        if self._last_t is not None:
            c.tick_gaps.append(c.t - self._last_t)
        self._last_t = c.t
        super().poll_sensors()
        s = c.sim
        self.state["time"] = s + STATE_AHEAD_S
        self.state["pos"] = [0.4, 12.0 + V * s, 0.5]
        self.state["dir"] = [0.0, 1.0, 0.0]
        self.state["vel"] = [0.0, V * c.rate, 0.0]
        c.advance(c.rng.uniform(0.002, 0.006))
        c.new_tick_rate()


class _ClockView:
    def __init__(self, tick_gaps: list[float]) -> None:
        self.tick_gaps = tick_gaps


def run(extra: list[str], *, seed: int = 15, polls: int = 24):
    """One collector run on the stub, in a fresh interpreter (a second in-process run inherits module state
    and is not reproducible). Returns (rows, {relpath: sha256}, {relpath: picture sim}, clock view, error, stdout)."""
    import subprocess

    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps({"extra": list(extra), "seed": seed, "polls": polls})]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    marker = "@@SIMSTAMP@@"
    line = next((x for x in proc.stdout.splitlines() if x.startswith(marker)), None)
    if line is None:
        return [], {}, {}, _ClockView([]), RuntimeError(f"child rc={proc.returncode}: {proc.stderr[-800:]}"), proc.stdout
    d = json.loads(line[len(marker):])
    err = None if d["error"] is None else RuntimeError(d["error"])
    return d["rows"], d["hashes"], d["pictures"], _ClockView(d["tick_gaps"]), err, d["text"]


def _child(spec: dict) -> None:
    rows, hashes, pictures, clock, error, text = _run_inproc(spec["extra"], seed=int(spec["seed"]), polls=int(spec["polls"]))
    print("@@SIMSTAMP@@" + json.dumps({"rows": rows, "hashes": hashes, "pictures": pictures, "tick_gaps": clock.tick_gaps,
                                       "error": None if error is None else repr(error), "text": text[-4000:]}))


def _run_inproc(extra: list[str], *, seed: int = 15, polls: int = 24):
    """One collector run on the stub in this process."""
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
        orig_poll = collect._poll_cameras

        def _poll_then_work(*a, **k):
            got = orig_poll(*a, **k)
            clock.advance(clock.rng.uniform(0.10, 0.30))  # decode/other work between the camera reads and the pose read
            return got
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
                collect._poll_cameras = _poll_then_work
                with contextlib.redirect_stdout(buf):
                    collect.main(["--minutes", "1", "--data-dir", str(root), "--out", str(out), "--host", "127.0.0.1",
                                  "--port", "1", "--rates", "main=10,pillarL=4"] + list(extra))
            except BaseException as exc:  # noqa: BLE001 - argparse SystemExit included; the caller checks it
                error = exc
            finally:
                collect._attach_cameras = orig_cams
                collect._poll_cameras = orig_poll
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
        ego = row["ego"]  # the anchor is the middle of the ego read window (the pose's own read)
        assert abs(ego["sim_pc"] - 0.5 * (ego["pc_before"] + ego["pc_after"])) < 2e-6, ego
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


def check_map_window_units() -> None:
    """sim_stamp.map_window / SimStamper / cam_sim_t on hand values: exact lerp, never extrapolated."""
    from python.data import sim_stamp as ss

    prev, cur = (10.0, 100.0), (10.4, 100.2)  # sim at half wall rate
    f = ss.map_window(prev, cur, 10.1, 10.14)
    assert f["sim_how"] == "read" and f["sim_clock"] == cs.CLOCK_SIM, f
    assert abs(f["sim_lo"] - 100.05) < 1e-9 and abs(f["sim_hi"] - 100.07) < 1e-9 and abs(f["sim_est"] - 100.06) < 1e-9, f
    for args in ((None, cur, 10.1, 10.2), (prev, None, 10.1, 10.2), (prev, cur, 9.99, 10.1), (prev, cur, 10.3, 10.41),
                 (prev, cur, 10.2, 10.1), (prev, cur, None, 10.1), (prev, (10.4, 100.0), 10.1, 10.2), (prev, (10.4, 99.0), 10.1, 10.2),
                 ((10.0, 100.0), (11.2, 101.0), 10.5, 10.6)):  # outside, reversed, sim not advancing, > MAX_STAMP_AGE_S apart
        g = ss.map_window(*args)
        assert g["sim_how"] == "none" and g["sim_est"] is None and g["sim_clock"] is None, (args, g)
    st = ss.SimStamper()
    a = {"main": {"pc_before": 10.1, "pc_after": 10.14, "cap_how": "changed"}}
    assert st.tick({"main": {"pc_before": 9.9, "pc_after": 9.95}}, 9.98, 10.02, 100.0) == 10.0  # anchor = window middle
    assert st.tick(a, 10.38, 10.42, 100.2) == 10.4
    assert abs(a["main"]["sim_est"] - 100.06) < 1e-9 and a["main"]["sim_how"] == "read", a
    b = {"main": {"pc_before": 10.5, "pc_after": 10.52, "cap_how": "repeat"}}
    st.tick(b, 10.58, 10.62, 100.3)
    assert b["main"]["sim_how"] == "repeat" and b["main"]["sim_est"] == a["main"]["sim_est"], b
    row = {"cams": {"main": {"sim_est": 5.0, "sim_clock": "perf"}}}
    assert ss.cam_sim_t(row, "main") is None
    row["cams"]["main"]["sim_clock"] = cs.CLOCK_SIM
    assert ss.cam_sim_t(row, "main") == 5.0
    print("  map_window/SimStamper units ok")


CHECKS = [check_map_window_units, check_old_clip_reads, check_flag_off_byte_identical, check_flag_off_fails_bound, check_flag_on_fields, check_flag_on_accuracy, check_repeat_carries_previous_stamp]


def main() -> int:
    if "--child" in sys.argv:
        _child(json.loads(sys.argv[sys.argv.index("--child") + 1]))
        return 0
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
