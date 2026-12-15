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
# sha256 of EVERY output file of a flag-off stub run on origin/main 4661094 (seed 15, 24 polls), after normalised_sha (IGNORED_KEYS only).
GOLDEN: dict[str, str] = {
    'STOP': '6c45cb72a36e63d522aa54ed8adbd7a29a989474f2f77e0458af8800564ef3cb',
    'cameras.json': '79c71ec7072aec99823d476dd070eca511d951ec40e41ea207ae8d35fded58e8',
    'collect.json': 'norm:13bcaa0b7f88ea228941179e183cc61f156738e7878829369ea6df60627029fa',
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
    'ticks.jsonl': 'norm:d0d619a6cc1fdfdc48a993924fce0bdad99bec4e1bda6d8ad26d175e147d8ad0',
}


# A3: the only fields excluded from the flag-off comparison, per file, by name. A file is compared raw unless it holds one of
# its named keys; then those keys are deleted (at any depth) and the rest is compared as parsed JSON (sorted keys). No file is dropped.
# Derived from 6 base runs + 1 head flag-off run (logs/c017/discover_timekeys.py, disc_runs.json): these are the ONLY paths that differ between
# runs of the same code on the stub; every other byte of every file is equal.
#   ticks.jsonl  enc_s, commit_s  writer-thread wall seconds;  q  writer queue depth (thread timing)   -> time / thread timing
#                (commit_s was added after a flake under box load 47: 2/60 runs differed only in commit_s, logs/c017/loaddiff2.log;
#                 q_mb is NOT ignored: it is 0.0 on every stub tick, Amendment 4 B4)
#   collect.json argv, stop_detail  temp folder names (random per run);  code_sha, code_dirty  git state of the tree   -> run location / provenance (not time)
IGNORED_KEYS: dict[str, frozenset] = {
    "ticks.jsonl": frozenset({"enc_s", "commit_s", "q"}),
    "collect.json": frozenset({"argv", "stop_detail", "code_sha", "code_dirty"}),
}


def strip_named(obj, names):
    """Copy of a parsed JSON document without the TOP-LEVEL keys in names (depth 0 only). Nothing else is touched."""
    if isinstance(obj, dict):
        return {k: v for k, v in obj.items() if k not in names}
    return obj


def _has_named(obj, names) -> bool:
    return isinstance(obj, dict) and any(k in names for k in obj)


def normalised_sha(rel: str, data: bytes) -> str:
    names = IGNORED_KEYS.get(rel)
    if names and rel.endswith((".json", ".jsonl")):
        docs = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()] if rel.endswith(".jsonl") else [json.loads(data.decode("utf-8"))]
        if any(_has_named(d, names) for d in docs):
            text = "\n".join(json.dumps(strip_named(d, names), sort_keys=True, separators=(",", ":")) for d in docs)
            return "norm:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashlib.sha256(data).hexdigest()


class FakeClock:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.t = 5000.0
        self.sim = 0.0
        self.rate = 0.8
        self.tick_gaps: list[float] = []
        self.sample_pc: list[float] = []  # ground truth for traces: the perf instant State was sampled

    def advance(self, dt: float) -> None:
        dt = max(0.0, float(dt))
        self.sim += dt * self.rate * self.rng.uniform(0.95, 1.05)
        self.t += dt

    def new_tick_rate(self) -> None:
        self.rate = self.rng.uniform(STUB["rate_lo"], STUB["rate_hi"])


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
            self.last = encode(int(round((c.sim - STUB["render_lag"] * c.rate) * 1000.0)))
        c.advance(c.rng.uniform(0.002, 0.010))
        return {"colour": self.last.copy()}


PLACE = {"where": "pre_ego", "width": (0.10, 0.30)}
# Stub realism knobs (Amendment 4 B1); all 0 = fresh State and fresh frames (the original stub).
#   state_lag  : State is sampled this many perf seconds before the middle of the ego read (a cached State)
#   state_grid : State.time is quantised down to this grid (a cached 10 Hz State; 0.1 as on clip015)
#   render_lag : the picture was rendered this many perf seconds before its read
#   rate_lo/hi : the per-tick sim rate is drawn from U(rate_lo, rate_hi) (default 0.55-1.0; the F3 stress uses 0.15-2.5)
STUB = {"state_lag": 0.0, "state_grid": 0.0, "render_lag": 0.0, "rate_lo": 0.55, "rate_hi": 1.0}
# pre_ego : the 0.10-0.30 s work gap sits between _poll_cameras and the ego read (outside both windows)
# in_start: the gap is INSIDE the ego read window and State is sampled at its START
# in_end  : the gap is INSIDE the ego read window and State is sampled at its END (cdccd44's placement)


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
        where = PLACE["where"]
        w = c.rng.uniform(*PLACE["width"]) if where != "pre_ego" else 0.0
        if where == "in_end":
            c.advance(w)
        s = c.sim - STUB["state_lag"] * c.rate
        if STUB["state_grid"] > 0.0:
            g = STUB["state_grid"]
            s = math.floor((s + STATE_AHEAD_S) / g) * g - STATE_AHEAD_S
        c.sample_pc.append(c.t - 4000.0)
        self.state["time"] = s + STATE_AHEAD_S
        self.state["pos"] = [0.4, 12.0 + V * s, 0.5]
        self.state["dir"] = [0.0, 1.0, 0.0]
        self.state["vel"] = [0.0, V * c.rate, 0.0]
        if where == "in_start":
            c.advance(w)
        c.advance(c.rng.uniform(0.002, 0.006))
        c.new_tick_rate()


LAST: dict = {"norm": {}, "texts": {}}  # the last run's per-file normalised sha256 and the json/jsonl texts


class _ClockView:
    def __init__(self, tick_gaps: list[float]) -> None:
        self.tick_gaps = tick_gaps


def run(extra: list[str], *, seed: int = 15, polls: int = 24, where: str = "pre_ego", width: tuple = (0.10, 0.30), stub: dict | None = None):
    """One collector run on the stub, in a fresh interpreter (a second in-process run inherits module state
    and is not reproducible). Returns (rows, {relpath: sha256}, {relpath: picture sim}, clock view, error, stdout)."""
    import subprocess

    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", json.dumps({"extra": list(extra), "seed": seed, "polls": polls,
                                                                                   "where": where, "width": list(width), "stub": dict(stub or {})})]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=str(ROOT))
    marker = "@@SIMSTAMP@@"
    line = next((x for x in proc.stdout.splitlines() if x.startswith(marker)), None)
    if line is None:
        return [], {}, {}, _ClockView([]), RuntimeError(f"child rc={proc.returncode}: {proc.stderr[-800:]}"), proc.stdout
    d = json.loads(line[len(marker):])
    LAST["norm"], LAST["texts"] = d.get("norm", {}), d.get("texts", {})
    err = None if d["error"] is None else RuntimeError(d["error"])
    return d["rows"], d["hashes"], d["pictures"], _ClockView(d["tick_gaps"]), err, d["text"]


def _child(spec: dict) -> None:
    PLACE["where"], PLACE["width"] = spec.get("where", "pre_ego"), tuple(spec.get("width", (0.10, 0.30)))
    STUB.update({k: float(v) for k, v in (spec.get("stub") or {}).items()})
    rows, hashes, pictures, clock, error, text = _run_inproc(spec["extra"], seed=int(spec["seed"]), polls=int(spec["polls"]))
    print("@@SIMSTAMP@@" + json.dumps({"rows": rows, "hashes": hashes, "norm": LAST["norm"], "texts": LAST["texts"], "pictures": pictures, "tick_gaps": clock.tick_gaps,
                                       "error": None if error is None else repr(error), "text": text[-4000:]}))


def _run_inproc(extra: list[str], *, seed: int = 15, polls: int = 24):
    """One collector run on the stub in this process."""
    clock = FakeClock(seed)
    cams = {"main": _Cam(clock, "main"), "pillarL": _Cam(clock, "pillarL")}
    hashes: dict[str, str] = {}
    norm: dict[str, str] = {}
    texts: dict[str, str] = {}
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
            if PLACE["where"] == "pre_ego":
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
            data = f.read_bytes()
            hashes[rel] = hashlib.sha256(data).hexdigest()
            norm[rel] = normalised_sha(rel, data)
            if rel.endswith((".json", ".jsonl")):
                texts[rel] = data.decode("utf-8")
            if f.suffix == ".png" and rel.startswith("raw/"):
                import cv2

                im = cv2.imread(str(f), cv2.IMREAD_COLOR)
                if im is not None:
                    pictures[rel] = decode(im)
    LAST["norm"], LAST["texts"] = norm, texts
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

    rows, _h, pictures, clock, error, text = run(_flag_args())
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
            assert meta.get("sim_est") is None or k <= 1 or meta.get("sim_how") == "wide" or not meta.get("sim_probe_ref"), (k, cid, meta)  # wide, or no probe ref (N3): row-pose fallback, declared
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
    rows, _h, pictures, _c, error, text = run(_flag_args())
    assert error is None, (error, text[-800:])
    reps = 0
    for k, row in enumerate(rows):
        for cid, meta in row["cams"].items():
            if meta.get("cap_how") == "repeat":
                reps += 1
                assert meta.get("sim_how") in ("repeat", "wide"), meta  # a repeat of a wide stamp stays wide (chord term, N2: every stamp is wide)
                f = str(meta.get("file"))
                if f in pictures and meta.get("sim_est") is not None:
                    truth = pictures[f] + STATE_AHEAD_S
                    assert abs(meta["sim_est"] - truth) <= BOUND_S, (meta["sim_est"], truth)
                    assert meta["sim_est"] < row["ego"]["sim_t"] - 0.05, (meta, row["ego"]["sim_t"])
    assert reps >= 1, "stub served no repeat frame into a row"
    print(f"  repeat frames: {reps}, each carries the previous read's sim stamp")


def check_flag_on_fields() -> None:
    rows, _h, _p, _c, error, text = run(_flag_args(), polls=8)
    assert error is None, (error, text[-800:])
    assert rows, text[-600:]
    for row in rows:
        assert row["ego"].get("sim_pc") is not None, row["ego"]
        ego = row["ego"]  # the anchor is the middle of the ego read window (the pose's own read)
        assert abs(ego["sim_pc"] - 0.5 * (ego["pc_before"] + ego["pc_after"])) < 2e-6, ego
        for cid, meta in row["cams"].items():
            for key in ("sim_lo", "sim_est", "sim_hi", "sim_how", "sim_clock", "sim_unc_s", "sim_state_age_s", "sim_render_age_s", "sim_rate_max_s", "sim_probe_ref", "sim_probe_sha256"):
                assert key in meta, (cid, sorted(meta))
            assert "t" in meta  # wall clock stays its own field
            assert meta["sim_state_age_s"] == 0.0 and meta["sim_render_age_s"] == 0.0, meta  # the declared stub assumption is written next to each stamp
            assert meta["sim_probe_ref"] is None and meta["sim_probe_sha256"] is None, meta  # no --sim-probe-ref given
            assert meta["sim_rate_max_s"] == 1.1, meta  # the stub's declared sim-rate ceiling
            if meta["sim_est"] is not None:
                assert meta["sim_lo"] <= meta["sim_est"] <= meta["sim_hi"] <= row["ego"]["sim_t"] + 1e-9, (meta, row["ego"])
    print(f"  flag on: {len(rows)} rows carry sim_lo/est/hi/how/clock + ego.sim_pc; wall t kept")


def check_flag_off_byte_identical() -> None:
    """Every output file (and the file SET) equals the base 4661094 golden, after stripping only the named IGNORED_KEYS."""
    assert GOLDEN, "no golden"
    for extra in ([], ["--sim-stamp", "off"]):
        if extra and not _flag_exists():
            raise AssertionError("--sim-stamp flag missing")
        rows, _h, _p, _c, error, text = run(extra)
        assert error is None, (error, text[-800:])
        got = dict(LAST["norm"])
        missing, extra_files = sorted(set(GOLDEN) - set(got)), sorted(set(got) - set(GOLDEN))
        assert not missing and not extra_files, ("file set differs from base 4661094", missing[:6], extra_files[:6])
        diff = sorted(k for k in GOLDEN if got[k] != GOLDEN[k])
        assert not diff, ("differs from base 4661094", diff[:6])
        assert all("sim_est" not in m for r in rows for m in r["cams"].values()), "flag off wrote sim fields"
        assert all("sim_pc" not in r["ego"] for r in rows)
    print(f"  flag off (default and explicit): all {len(GOLDEN)} files + file set equal to base 4661094; stripped keys: "
          + json.dumps({k: sorted(v) for k, v in IGNORED_KEYS.items()}, sort_keys=True))


def check_normaliser_units() -> None:
    """Only the named keys of the named file are ignored; any other change, a missing or an extra file shows."""
    saved = dict(IGNORED_KEYS)
    try:
        IGNORED_KEYS.clear()
        IGNORED_KEYS["x.json"] = frozenset({"wall"})
        a = json.dumps({"wall": 1.0, "n": {"wall": 2, "v": 3}, "v": [{"wall": 4, "z": 5}]}).encode()
        b = json.dumps({"v": [{"z": 5, "wall": 4}], "n": {"v": 3, "wall": 2}, "wall": 8.5}).encode()
        assert normalised_sha("x.json", a) == normalised_sha("x.json", b)  # only the named key differs
        c = json.dumps({"wall": 1.0, "n": {"wall": 2, "v": 4}, "v": [{"wall": 4, "z": 5}]}).encode()
        assert normalised_sha("x.json", a) != normalised_sha("x.json", c)  # another value differs
        d = json.dumps({"wall": 1.0, "extra": 1, "n": {"wall": 2, "v": 3}, "v": [{"wall": 4, "z": 5}]}).encode()
        assert normalised_sha("x.json", a) != normalised_sha("x.json", d)  # an added key shows
        assert normalised_sha("y.json", a) != normalised_sha("y.json", b)  # not named for this file: raw compare
        # depth 0 only: a nested key with the same name is real data and must show
        n1 = json.dumps({"wall": 1, "n": {"wall": 2}}).encode()
        n2 = json.dumps({"wall": 9, "n": {"wall": 3}}).encode()
        assert normalised_sha("x.json", n1) != normalised_sha("x.json", n2), "a nested key was stripped"
        l1 = json.dumps({"v": [{"wall": 4}]}).encode()
        l2 = json.dumps({"v": [{"wall": 5}]}).encode()
        assert normalised_sha("x.json", l1) != normalised_sha("x.json", l2), "a key inside a list was stripped"
        assert normalised_sha("z.png", b"ab") == hashlib.sha256(b"ab").hexdigest()
    finally:
        IGNORED_KEYS.clear()
        IGNORED_KEYS.update(saved)
    print("  normaliser: strips only the named top-level keys of the named file")


def _flag_exists() -> bool:
    return "--sim-stamp" in Path(collect.__file__).read_text(encoding="utf-8")


FIXTURE = ROOT / "tests" / "fixtures" / "clip015_rows40.jsonl"


def check_old_clip_reads() -> None:
    """Old-format rows (no cap_*, no sim_*) read through the helper and the capture loader: synthetic rows and 40 REAL clip015 rows."""
    from python.data import sim_stamp

    rows = []
    for i in range(4):
        rows.append({"t": 100.0 + 0.2 * i, "segment": 0, "ego": {"pos": [0.0, 2.0 * i, 0.0], "dir": [0.0, 1.0, 0.0], "sim_t": 50.0 + 0.1 * i},
                     "cams": {"main": {"file": "raw/main/000/%06d.png" % i, "t": 99.9 + 0.2 * i, "mono_before": 1.0, "mono_after": 1.0, "call_s": 4e-06, "dt_s": None}}})
    for k in range(len(rows)):
        assert sim_stamp.cam_sim_t(rows[k], "main") is None
        assert sim_stamp.pose_at_cam(rows, k, "main") is None
        assert cs.pose_bracket(rows, k, "main")["how"] == "unstamped"
    assert FIXTURE.is_file(), f"fixture missing: {FIXTURE}"
    real = [json.loads(x) for x in FIXTURE.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert len(real) == 40 and all("sim_est" not in m and "cap_est" not in m for r in real for m in r["cams"].values())
    frames = [(k, c) for k, r in enumerate(real) for c in r["cams"]]
    assert len(frames) >= 60, len(frames)
    for k, c in frames:
        assert sim_stamp.cam_sim_t(real[k], c) is None and sim_stamp.pose_at_cam(real, k, c) is None
        assert cs.pose_bracket(real, k, c)["how"] == "unstamped"
    print(f"  old clip: 4 synthetic rows + {len(real)} real clip015 rows ({len(frames)} frames) read, every frame falls back to the row pose")


def golden() -> None:
    """Print this tree's per-file normalised sha256 and the json/jsonl texts (used on the BASE worktree to make GOLDEN)."""
    _rows, _h, _p, _c, error, text = run([])
    assert error is None, (error, text[-800:])
    print(json.dumps({"norm": LAST["norm"], "texts": LAST["texts"]}, sort_keys=True))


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
    f = ss.map_window(prev, cur, 10.1, 10.14, 0.0, 0.0)  # ages 0: the hand values below are the window-only bound
    assert f["sim_how"] == "read" and f["sim_clock"] == cs.CLOCK_SIM, f
    assert abs(f["sim_lo"] - 100.05) < 1e-9 and abs(f["sim_hi"] - 100.07) < 1e-9 and abs(f["sim_est"] - 100.06) < 1e-9, f
    for args in ((None, cur, 10.1, 10.2), (prev, None, 10.1, 10.2), (prev, cur, 9.99, 10.1), (prev, cur, 10.3, 10.41),
                 (prev, cur, 10.2, 10.1), (prev, cur, None, 10.1), (prev, (10.4, 100.0), 10.1, 10.2), (prev, (10.4, 99.0), 10.1, 10.2),
                 ((10.0, 100.0), (11.2, 101.0), 10.5, 10.6)):  # outside, reversed, sim not advancing, > MAX_STAMP_AGE_S apart
        g = ss.map_window(*args, 0.0, 0.0)
        assert g["sim_how"] == "none" and g["sim_est"] is None and g["sim_clock"] is None, (args, g)
    st = ss.SimStamper(0.0, 0.0, None)
    a = {"main": {"pc_before": 10.1, "pc_after": 10.14, "cap_how": "changed"}}
    assert st.tick({"main": {"pc_before": 9.9, "pc_after": 9.95}}, 9.99, 10.01, 100.0) == 10.0  # anchor = window middle
    assert st.tick(a, 10.39, 10.41, 100.2) == 10.4
    assert abs(a["main"]["sim_est"] - 100.06) < 1e-9 and a["main"]["sim_how"] == "read", a
    b = {"main": {"pc_before": 10.5, "pc_after": 10.52, "cap_how": "repeat"}}
    st.tick(b, 10.59, 10.61, 100.3)
    assert b["main"]["sim_how"] == "repeat" and b["main"]["sim_est"] == a["main"]["sim_est"], b
    row = {"cams": {"main": {"sim_est": 5.0, "sim_clock": "perf", "sim_how": "read", "sim_probe_ref": "/x/probe.json", "sim_probe_sha256": "0" * 64}}}
    assert ss.cam_sim_t(row, "main") is None
    row["cams"]["main"]["sim_clock"] = cs.CLOCK_SIM
    assert ss.cam_sim_t(row, "main") == 5.0
    row["cams"]["main"]["sim_how"] = "repeat"
    assert ss.cam_sim_t(row, "main") == 5.0
    for how in ("wide", "none", None):  # a wide stamp (or one with no how) is never used by the loader
        row["cams"]["main"]["sim_how"] = how
        assert ss.cam_sim_t(row, "main") is None, how
    # declared uncertainty = k * (max ego half-window + camera half-window); "wide" above the 0.02 s bar
    assert abs(f["sim_unc_s"] - 0.01) < 1e-9, f  # k 0.5, camera half-window 0.02
    lo_hw = ss.map_window((10.0, 100.0, 0.0198), (10.4, 100.2, 0.0), 10.1, 10.14, 0.0, 0.0)
    hi_hw = ss.map_window((10.0, 100.0, 0.0), (10.4, 100.2, 0.0202), 10.1, 10.14, 0.0, 0.0)
    assert lo_hw["sim_how"] == "read" and abs(lo_hw["sim_unc_s"] - 0.0199) < 1e-9, lo_hw
    assert hi_hw["sim_how"] == "wide" and abs(hi_hw["sim_unc_s"] - 0.0201) < 1e-9 and hi_hw["sim_est"] is not None, hi_hw
    # Amendment 4 B1: the declared State age and render age add to the bound; defaults are 0.1 + 0.1 (unproven -> wide)
    d = ss.map_window(prev, cur, 10.1, 10.14)
    assert d["sim_how"] == "wide" and abs(d["sim_unc_s"] - 0.5 * (0.1 + 0.02 + 0.1)) < 1e-9 and d["sim_state_age_s"] == 0.1 and d["sim_render_age_s"] == 0.1, d
    sa = ss.map_window(prev, cur, 10.1, 10.14, 0.01, 0.0)
    assert sa["sim_how"] == "read" and abs(sa["sim_unc_s"] - 0.5 * (0.01 + 0.02)) < 1e-9 and sa["sim_est"] == f["sim_est"], sa  # ages never shift the estimate
    ra = ss.map_window(prev, cur, 10.1, 10.14, 0.0, 0.02)
    assert ra["sim_how"] == "wide" and abs(ra["sim_unc_s"] - 0.5 * (0.02 + 0.02)) < 1e-9, ra
    for bad_age in (-0.01, float("nan"), float("inf"), None):
        for kw in ({"state_age_s": bad_age}, {"render_age_s": bad_age}):
            try:
                ss.map_window(prev, cur, 10.1, 10.14, **kw)
            except ValueError:
                continue
            raise AssertionError(("a bad age was accepted", kw))
    # Amendment 5b: a declared sim-rate ceiling joins the max (None = no ceiling)
    rc = ss.map_window(prev, cur, 10.1, 10.14, 0.0, 0.0, rate_max_s=2.0)
    assert rc["sim_how"] == "wide" and abs(rc["sim_unc_s"] - (2.0 * 0.02 + 2.0 * 0.4)) < 1e-9 and rc["sim_rate_max_s"] == 2.0, rc
    rl = ss.map_window(prev, cur, 10.1, 10.14, 0.0, 0.0, rate_max_s=0.1)  # below k: k still floors it; + chord term 0.1 * 0.4 (N2)
    assert rl["sim_how"] == "wide" and abs(rl["sim_unc_s"] - (0.01 + 0.1 * 0.4)) < 1e-9, rl
    for bad_rate in (0.0, -1.0, float("nan"), float("inf")):
        try:
            ss.map_window(prev, cur, 10.1, 10.14, 0.0, 0.0, rate_max_s=bad_rate)
        except ValueError:
            continue
        raise AssertionError(("a bad ceiling was accepted", bad_rate))
    assert ss.SimStamper().rate_max_s == 3.0 and ss.map_window(prev, cur, 10.1, 10.14)["sim_rate_max_s"] is None
    # the larger of the two interval rates bounds the anchors' sim-second offsets (the stale-State trace, logs/c017/trace_rate_bias.log)
    fast_prev = ss.map_window((10.0, 100.0, 0.0, 1.1), cur, 10.1, 10.14, 0.0, 0.0)
    assert fast_prev["sim_how"] == "wide" and abs(fast_prev["sim_unc_s"] - 1.1 * 0.02) < 1e-9, fast_prev  # k 0.5 alone would say 0.01 / read
    slow_prev = ss.map_window((10.0, 100.0, 0.0, 0.2), cur, 10.1, 10.14, 0.0, 0.0)
    assert slow_prev["sim_how"] == "read" and abs(slow_prev["sim_unc_s"] - 0.01) < 1e-9, slow_prev  # the current k is the floor
    s3 = ss.SimStamper(0.0, 0.0, None)
    s3.tick({}, 9.99, 10.01, 100.0)
    s3.tick({}, 10.19, 10.21, 100.2)  # interval rate 1.0
    c3 = {"main": {"pc_before": 10.3, "pc_after": 10.34, "cap_how": "changed"}}
    s3.tick(c3, 10.59, 10.61, 100.3)  # this interval 0.25, previous 1.0
    assert abs(c3["main"]["sim_unc_s"] - 1.0 * (0.01 + 0.02)) < 1e-6, c3
    st2 = ss.SimStamper(0.0, 0.0, None)
    st2.tick({"main": {"pc_before": 9.9, "pc_after": 9.95}}, 9.80, 10.20, 100.0)  # ego read window 0.4 s wide
    w = {"main": {"pc_before": 10.1, "pc_after": 10.14, "cap_how": "changed"}}
    st2.tick(w, 10.38, 10.42, 100.2)
    assert w["main"]["sim_how"] == "wide", w
    w2 = {"main": {"pc_before": 10.5, "pc_after": 10.52, "cap_how": "repeat"}}
    st2.tick(w2, 10.58, 10.62, 100.3)
    assert w2["main"]["sim_how"] == "wide" and w2["main"]["sim_unc_s"] == w["main"]["sim_unc_s"], w2  # a repeat of a wide stamp stays wide
    print("  map_window/SimStamper units ok")


def _ages_exist() -> bool:
    return "--sim-state-age-s" in Path(collect.__file__).read_text(encoding="utf-8")


def _rate_exists() -> bool:
    return "--sim-rate-max" in Path(collect.__file__).read_text(encoding="utf-8")



def _flag_args(state_age: float = 0.0, render_age: float = 0.0, rate_max: float = 1.1) -> list[str]:
    """--sim-stamp on; the stub's State and frames are fresh by construction, so its tests declare ages 0 (named assumption), and its sim rate is
    at most 1.0 x 1.05 wobble, so they declare a ceiling of 1.1 (Amendment 5b)."""
    if not _flag_exists():
        return []
    out = ["--sim-stamp", "on"]
    if _ages_exist():
        out += ["--sim-state-age-s", str(state_age), "--sim-render-age-s", str(render_age)]
    if _rate_exists():
        out += ["--sim-rate-max", str(rate_max)]
    return out


def _default_age_args() -> list[str]:
    """--sim-stamp on and NOTHING else: the recorder's own (conservative) age defaults."""
    return ["--sim-stamp", "on"] if _flag_exists() else []


def _best_pose(rows, k, cid):
    """The best pose the recording itself offers for this frame: sim stamp, else the perf cap_est bracket pose, else the row pose."""
    try:
        from python.data import sim_stamp
    except ImportError:
        sim_stamp = None  # type: ignore[assignment]
    if sim_stamp is not None:
        p = sim_stamp.pose_at_cam(rows, k, cid)
        if p is not None:
            return p, "sim"
    pb = cs.pose_bracket(rows, k, cid)
    if pb is not None and pb["how"] == "stamped":
        return pb["poses"][1], "perf"
    return _row_pose(rows[k]), "row"


def check_recorded_stamps_within_bar() -> None:
    """Behavioural (A4): the best pose each recorded frame carries is within 0.02 s-equivalent of where the car was at capture.

    On base 4661094 (no flag) that is the perf cap_est bracket pose: it fails this with numbers, not with an ImportError."""
    rows, _h, pictures, _clock, error, text = run(_flag_args())
    assert error is None, (error, text[-800:])
    frames = [f for f in _cam_frames(rows, pictures) if f[0] >= 1]
    errs, kinds = [], {"sim": 0, "perf": 0, "row": 0}
    for k, cid, truth in frames:
        pose, kind = _best_pose(rows, k, cid)
        kinds[kind] += 1
        if kind != "row":
            errs.append(_pose_err_s(pose, truth))
    print("  recorded stamps: frames %d by source %s; stamped max %.4f s p50 %.4f s (bar %.2f)"
          % (len(frames), kinds, max(errs) if errs else -1.0, float(np.median(errs)) if errs else -1.0, BOUND_S))
    assert errs and max(errs) <= BOUND_S, ("stamped pose error above the bar", round(max(errs), 4) if errs else None, kinds)
    assert kinds["row"] <= 0.1 * len(frames), ("too many frames without any capture stamp", kinds)


# Amendment 4b (GVD ruling 10:22 AM CT): placements x PREREGISTERED seeds, 40 polls each. Stamped share is report-only offline.
# Seeds 1-8 were fixed in Amendment 4b before the first run and RATIFIED by GVD (10:49 AM CT Dec 15) as the >= 5-seed set.
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
SEED_POLLS = 40
CASES = [
    ("P1 gap before the ego read", "pre_ego", (0.10, 0.30)),
    ("P2s narrow window, sampled at start", "in_start", (0.004, 0.03)),
    ("P2e narrow window, sampled at end", "in_end", (0.004, 0.03)),
    ("P2s wide window, sampled at start", "in_start", (0.10, 0.30)),
    ("P2e wide window, sampled at end", "in_end", (0.10, 0.30)),
]


def _classify(rows, pictures):
    """Per frame after row 0: resolved (loader gives a pose) -> its error; otherwise a fallback -> its stamp's declared bound vs the true error."""
    from python.data import sim_stamp

    frames = [f for f in _cam_frames(rows, pictures) if f[0] >= 1]
    res_e, fb_e, fb_viol, none_n, est_e = [], [], 0, 0, []
    for k, cid, truth in frames:
        meta = rows[k]["cams"][cid]
        p = sim_stamp.pose_at_cam(rows, k, cid)
        if p is not None:
            res_e.append(_pose_err_s(p, truth))
            continue
        est, unc = meta.get("sim_est"), meta.get("sim_unc_s")
        pe = None if est is None or unc is None else cs.ego_pose_at(rows, k, est, cs.CLOCK_SIM)
        if pe is None:
            none_n += 1  # fallback with no declared bound
            continue
        e = _pose_err_s(pe, truth)
        est_e.append(e)
        fb_e.append(e)
        if e > unc + 0.001:
            fb_viol += 1
    return {"n": len(frames), "resolved": len(res_e), "res_max": max(res_e) if res_e else None, "fb_n": len(fb_e), "fb_viol": fb_viol,
            "fb_max": max(fb_e) if fb_e else None, "none": none_n}


def check_gap_placements() -> None:
    """AC3 (GVD ruling): on 8 preregistered seeds x 5 placements, 100% of RESOLVED frames are <= 0.02 s and 100% of fallback frames
    carry a declared sim_unc_s that bounds their true error. The stamped share is reported per seed (not a pass/fail offline)."""
    tot = {"n": 0, "resolved": 0, "fb_n": 0, "fb_viol": 0, "none": 0}
    res_max, fb_max, wide_est = 0.0, 0.0, []
    bad_res, bad_fb, bad_none = [], [], []
    for label, where, width in CASES:
        shares = []
        for seed in SEEDS:
            rows, _h, pictures, _clock, error, text = run(_flag_args(), seed=seed, polls=SEED_POLLS, where=where, width=width)
            assert error is None, (label, seed, error, text[-800:])
            st = _classify(rows, pictures)
            assert st["n"] >= 40, (label, seed, st)
            shares.append(st["resolved"] / st["n"])
            for key in tot:
                tot[key] += st[key]
            if st["res_max"] is not None:
                res_max = max(res_max, st["res_max"])
                if st["res_max"] > BOUND_S:
                    bad_res.append((label, seed, st["res_max"]))
            if st["fb_max"] is not None:
                fb_max = max(fb_max, st["fb_max"])
                if where != "pre_ego" and width[1] > 0.1:
                    wide_est.append(st["fb_max"])
            if st["fb_viol"]:
                bad_fb.append((label, seed, st["fb_viol"], st["fb_n"]))
            if st["none"]:
                bad_none.append((label, seed, st["none"]))
        print("  %-38s stamped share per seed %s" % (label, " ".join("%.2f" % x for x in shares)))
    print("  AC3 over %d seeds x %d cases: frames %d, resolved %d (max err %.4f s, bar %.2f), fallback %d (max true err %.4f s, violations of declared unc %d), fallback without a declared bound %d"
          % (len(SEEDS), len(CASES), tot["n"], tot["resolved"], res_max, BOUND_S, tot["fb_n"], fb_max, tot["fb_viol"], tot["none"]))
    assert not bad_res, ("a frame the loader resolves is above the bar", bad_res[:5])
    assert not bad_fb, ("a fallback frame's true error is above its declared sim_unc_s", bad_fb[:5])
    assert not bad_none, ("a fallback frame carries no declared bound", bad_none[:5])
    assert tot["resolved"] > 0
    assert wide_est and max(wide_est) > BOUND_S, ("wide in-window sim_est would have met the bar: withdraw the wide-case statement", wide_est)


def _bound_stats(extra, stub, seeds=(1, 2, 3, 4, 5), where="pre_ego", width=(0.10, 0.30)):
    """Over seeds: frames with a sim_est whose true error exceeds sim_unc_s (+1 ms), resolved frames, and their max error."""
    n_est = viol = resolved = frames = 0
    res_max = 0.0
    worst = 0.0
    for seed in seeds:
        rows, _h, pictures, _c, error, text = run(extra, seed=seed, polls=SEED_POLLS, where=where, width=width, stub=stub)
        assert error is None, (stub, seed, error, text[-800:])
        for k, cid, truth in [f for f in _cam_frames(rows, pictures) if f[0] >= 1]:
            frames += 1
            meta = rows[k]["cams"][cid]
            est, unc = meta.get("sim_est"), meta.get("sim_unc_s")
            if est is not None and unc is not None:
                pe = cs.ego_pose_at(rows, k, est, cs.CLOCK_SIM)
                if pe is not None:
                    e = _pose_err_s(pe, truth)
                    n_est += 1
                    worst = max(worst, e - unc)
                    viol += e > unc + 0.001
            from python.data import sim_stamp

            p = sim_stamp.pose_at_cam(rows, k, cid)
            if p is not None:
                resolved += 1
                res_max = max(res_max, _pose_err_s(p, truth))
    return {"frames": frames, "stamped": n_est, "viol": viol, "resolved": resolved, "res_max": res_max, "worst_over_unc": worst}


STALE = [("State sampled 0.02 s before the read", {"state_lag": 0.02}), ("State sampled 0.05 s before the read", {"state_lag": 0.05}),
         ("State.time on a 0.1 s grid (cached 10 Hz)", {"state_grid": 0.1}), ("frame rendered 0.08 s before its read", {"render_lag": 0.08})]


def check_default_ages_bound_stale_state() -> None:
    """Behavioural fail-first (Amendment 4 B1): with the recorder's OWN defaults, sim_unc_s bounds the true error when the State is cached or the
    frame was rendered earlier than its read window; every frame the loader resolves is <= 0.02 s. (7258b11 declared only the window widths: fails.)"""
    bad = []
    for label, stub in STALE:
        st = _bound_stats(_default_age_args(), stub)
        print("  default ages, %-42s stamped %3d  under-declared %3d (worst %.4f s over its unc)  resolved %d (max %.4f s)"
              % (label, st["stamped"], st["viol"], st["worst_over_unc"], st["resolved"], st["res_max"]))
        assert st["stamped"] >= 40, (label, st)
        if st["viol"] or st["res_max"] > BOUND_S:
            bad.append((label, st))
    assert not bad, ("declared uncertainty under-reports with a stale State / early frame", bad[0])


def check_probe_ref_recorded() -> None:
    """Amendment 5 F1: --sim-probe-ref is recorded on every stamp (path + sha256 at record time); the recorder warns (does not refuse) on
    declared ages below the 0.1 s floor without it, and records the declared values as given."""
    import tempfile

    assert _ages_exist() and "--sim-probe-ref" in Path(collect.__file__).read_text(encoding="utf-8"), "--sim-probe-ref missing"
    with tempfile.TemporaryDirectory(prefix="c017probe-") as td:
        pf = Path(td) / "probe.json"
        pf.write_text(json.dumps({"schema": "c017_probe_v1", "source": "IQU45", "probes": {"P-A": {"state_age_max_s": 0.0, "n": 100}, "P-B": {"render_age_max_s": 0.0, "n": 100}, "P-R": {"sim_rate_max": 1.0, "n": 100}}}), encoding="utf-8")
        sha = hashlib.sha256(pf.read_bytes()).hexdigest()
        rows, _h, _p, _c, error, text = run(_flag_args() + ["--sim-probe-ref", str(pf)], polls=6)
        assert error is None, (error, text[-600:])
        stamped = [m for r in rows for m in r["cams"].values()]
        assert stamped and all(m["sim_probe_ref"] == str(pf) and m["sim_probe_sha256"] == sha for m in stamped), stamped[:2]
        assert all(m["sim_state_age_s"] == 0.0 and m["sim_render_age_s"] == 0.0 for m in stamped)  # declared values recorded as given
        assert "WARNING" not in text, text[:400]
        rows, _h, _p, _c, error, text = run(_flag_args(), polls=6)  # ages 0, no reference: warns, still records
        assert error is None and "WARNING" in text and "0.1" in text and "3.0" in text, (error, text[:600])
        assert all(m["sim_probe_ref"] is None and m["sim_state_age_s"] == 0.0 for r in rows for m in r["cams"].values())
        rows, _h, _p, _c, error, text = run(_default_age_args(), polls=6)  # the defaults: no warning
        assert error is None and "WARNING" not in text, (error, text[:400])
        _r, _h, _p, _c, error, text = run(_flag_args() + ["--sim-probe-ref", str(Path(td) / "nope.json")], polls=6)
        assert error is not None, "a missing probe file must stop the recorder, not be recorded"
        for bad in (["--sim-state-age-s", "-1"], ["--sim-rate-max", "0"], ["--sim-render-age-s", "nan"]):  # refused by argparse before anything starts
            _r, _h, _p, _c, error, text = run(_flag_args() + bad, polls=6)
            assert error is not None and "SystemExit" in repr(error), (bad, error)
    print("  probe reference: recorded on every stamp, warning below the floor, missing file refused")


def check_rate_stress() -> None:
    """Amendment 5 F3: the declared bound holds when the sim rate swings U(0.15, 2.5) per tick (the stub's default is U(0.55, 1.0))."""
    stub_rate = {"rate_lo": 0.15, "rate_hi": 2.5}
    bad = []
    for label, stub, age_kw in (("State 0.02 s early", {"state_lag": 0.02}, {"state_age": 0.02}), ("State 0.05 s early", {"state_lag": 0.05}, {"state_age": 0.05}),
                                ("State.time on a 0.1 s grid", {"state_grid": 0.1}, {"state_age": 0.1}), ("frame 0.08 s early", {"render_lag": 0.08}, {"render_age": 0.08}),
                                ("fresh State and frame", {}, {})):
        st = _bound_stats(_flag_args(**age_kw, rate_max=2.7), {**stub, **stub_rate})
        print("  rate stress U(0.15,2.5), %-28s stamped %3d  under-declared %3d (worst %.4f s over its unc)  resolved %3d (max %.4f s)"
              % (label, st["stamped"], st["viol"], st["worst_over_unc"], st["resolved"], st["res_max"]))
        if st["viol"] or st["res_max"] > BOUND_S:
            bad.append((label, st))
    tot = {"n": 0, "resolved": 0, "fb_n": 0, "fb_viol": 0, "none": 0}
    res_max = 0.0
    for label, where, width in CASES:
        for seed in SEEDS:
            rows, _h, pictures, _c, error, text = run(_flag_args(rate_max=2.7), seed=seed, polls=SEED_POLLS, where=where, width=width, stub=stub_rate)
            assert error is None, (label, seed, error, text[-600:])
            st = _classify(rows, pictures)
            for key in tot:
                tot[key] += st[key]
            res_max = max(res_max, st["res_max"] or 0.0)
            if (st["res_max"] or 0.0) > BOUND_S or st["fb_viol"] or st["none"]:
                bad.append((label, seed, st))
    print("  rate stress AC3 matrix: frames %d, resolved %d (max %.4f s), fallback %d (violations of declared unc %d), without a bound %d"
          % (tot["n"], tot["resolved"], res_max, tot["fb_n"], tot["fb_viol"], tot["none"]))
    assert not bad, ("the declared bound or the 0.02 s bar fails under a wide sim-rate swing", bad[:3])


def check_declared_ages() -> None:
    """Amendment 4 B1: the age args move the declared bound. Declared 0 with a stale State must under-declare (the stub sees it); declared >= the true
    lag bounds the error; a small declared age still lets frames resolve and they meet the bar; the defaults make every live stamp wide."""
    assert _ages_exist(), "--sim-state-age-s / --sim-render-age-s missing"
    under = _bound_stats(_flag_args(), {"state_lag": 0.05}, seeds=(1, 2, 3))
    assert under["viol"] > 0, ("declared age 0 with a 0.05 s stale State should under-declare", under)
    ok = _bound_stats(_flag_args(state_age=0.05), {"state_lag": 0.05}, seeds=(1, 2, 3))
    assert ok["viol"] == 0 and ok["stamped"] >= 20, ok
    under_r = _bound_stats(_flag_args(), {"render_lag": 0.08}, seeds=(1, 2, 3))
    assert under_r["viol"] > 0, ("declared render age 0 with a 0.08 s early frame should under-declare", under_r)
    ok_r = _bound_stats(_flag_args(render_age=0.08), {"render_lag": 0.08}, seeds=(1, 2, 3))
    assert ok_r["viol"] == 0 and ok_r["stamped"] >= 20, ok_r
    small = _bound_stats(_flag_args(state_age=0.004), {"state_lag": 0.004}, seeds=(1, 2, 3))
    assert small["viol"] == 0 and small["resolved"] >= 0.5 * small["frames"] and small["res_max"] <= BOUND_S, small
    dflt = _bound_stats(_default_age_args(), {}, seeds=(1, 2, 3))
    assert dflt["resolved"] == 0 and dflt["viol"] == 0 and dflt["stamped"] >= 20, ("defaults (0.1 s + 0.1 s) must leave every stamp wide", dflt)
    print("  declared ages: state0/lag0.05 under-declares %d of %d; state0.05 -> %d; render0/lag0.08 under-declares %d; render0.08 -> %d; "
          "0.004/0.004 resolves %d/%d (max %.4f s); defaults resolve %d of %d (all wide)"
          % (under["viol"], under["stamped"], ok["viol"], under_r["viol"], ok_r["viol"], small["resolved"], small["frames"], small["res_max"], dflt["resolved"], dflt["frames"]))


CHECKS = [check_normaliser_units, check_recorded_stamps_within_bar, check_gap_placements, check_default_ages_bound_stale_state, check_declared_ages, check_probe_ref_recorded, check_rate_stress, check_map_window_units, check_old_clip_reads, check_flag_off_byte_identical, check_flag_off_fails_bound, check_flag_on_fields, check_flag_on_accuracy, check_repeat_carries_previous_stamp]


def check_flag_off_collector_tests() -> None:
    """N1 (Skeptic 959a6ba): the flag-off recorder must still run the collector paths that use module-level math (weave guard).
    The stub run never enters the excursion block, so run the CI collector tests that do. Also: no function-local import may shadow a module-level import."""
    import ast
    import subprocess

    src = (ROOT / "scripts" / "collect_scene_lanes.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    mod = {a.asname or a.name.split(".")[0] for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    shadows = [(fn.name, n.lineno, nm) for fn in ast.walk(tree) if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
               for n in ast.walk(fn) if isinstance(n, (ast.Import, ast.ImportFrom)) for nm in [a.asname or a.name.split(".")[0] for a in n.names] if nm in mod]
    assert not shadows, ("function-local import shadows a module-level import", shadows)
    for t in ("test_collect_spawn_fix", "test_collect_speed_plan", "test_abort_aggression_reset", "test_excursion_gap"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{t}.py")], capture_output=True, text=True, timeout=900, cwd=str(ROOT))
        assert r.returncode == 0, (t, r.returncode, (r.stdout + r.stderr)[-800:])
    print("  flag-off collector tests (spawn_fix, speed_plan, abort_aggression_reset, excursion_gap) pass; no shadowing local import")


def check_n2_chord_bound() -> None:
    """N2 (Skeptic 959a6ba): the sim rate may change INSIDE an anchor interval. Hand case: anchors (0, 0), (0.4, 0.4); sim frozen for 0.2 s then
    runs at 2x; the true sim time at perf 0.3 is 0.2 while the chord says 0.3 (error 0.10 s). The declared sim_unc_s must cover 0.10 s."""
    from python.data import sim_stamp as ss

    f = ss.map_window((0.0, 0.0, 0.002), (0.4, 0.4, 0.002), 0.29, 0.31, 0.0, 0.0, 3.0)
    assert f["sim_est"] is not None and abs(f["sim_est"] - 0.3) < 1e-9, f
    err = abs(f["sim_est"] - 0.2)
    assert f["sim_unc_s"] is not None and f["sim_unc_s"] + 1e-9 >= err, ("declared bound below the in-interval chord error", err, f)
    assert f["sim_how"] == "wide", f
    print("  N2 chord hand case: error %.3f s, declared sim_unc_s %.4f, how %s" % (err, f["sim_unc_s"], f["sim_how"]))


def check_n3_loader_needs_probe_ref() -> None:
    """N3: the loader must not use a 'read'/'repeat' stamp from a recording made without --sim-probe-ref (ages 0/0 would otherwise load as exact)."""
    from python.data import sim_stamp as ss

    base = {"sim_est": 5.0, "sim_clock": cs.CLOCK_SIM, "sim_how": "read", "sim_state_age_s": 0.0, "sim_render_age_s": 0.0, "sim_rate_max_s": 1.1}
    row = {"cams": {"main": dict(base, sim_probe_ref=None, sim_probe_sha256=None)}}
    assert ss.cam_sim_t(row, "main") is None, "stamp without a probe reference was used by the loader"
    row = {"cams": {"main": dict(base, sim_how="repeat", sim_probe_ref=None, sim_probe_sha256=None)}}
    assert ss.cam_sim_t(row, "main") is None
    row = {"cams": {"main": dict(base, sim_probe_ref="/x/probe.json", sim_probe_sha256="0" * 64)}}
    assert ss.cam_sim_t(row, "main") == 5.0, "stamp with a probe reference should still load"
    print("  N3 loader: no probe reference -> not used; with reference -> used")


CHECKS.append(check_flag_off_collector_tests)
CHECKS.append(check_n2_chord_bound)
CHECKS.append(check_n3_loader_needs_probe_ref)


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
