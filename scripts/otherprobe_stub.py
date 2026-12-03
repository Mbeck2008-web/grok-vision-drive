#!/usr/bin/env python3
"""PROBE-ONLY stub run of the whole collector for the other_s probe (branch gvd/swarm2-otherprobe).

    otherprobe_stub.py WT OUTDIR NCAMS TICKS [--probe] [--rates-all10]

Runs WT's collect_scene_lanes.main against the fake BeamNG session from scripts/test_collect_tick.py with the
first NCAMS stub cameras (narrow, main, wide, pillarL, ...). ``--probe`` adds ``--other-probe`` (head only).
Copies the recorded scene dir to OUTDIR/scene and the ticks to OUTDIR/ticks.jsonl. CPU only; box timing is a
noise band, not perf evidence.
"""
import contextlib, io, json, os, shutil, sys, time
from pathlib import Path

wt, outdir, ncams, ticks = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
probe = "--probe" in sys.argv
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.path[:0] = [str(wt), str(wt / "scripts")]
import scripts.test_collect_tick as T
import scripts.collect_scene_lanes as collect
from scripts.profile_collect_tick import build_rig
from gvd_test_env import collect_root
from python.collect.auto_mode import stop_file
from python.debug.gt_geom import RoadPoly
import python.debug.gt_logger as gt_logger
import python.sensors.tech as tech

allcams = build_rig(1.0, 0.0)
cams = dict(list(allcams.items())[:ncams])
for c in cams.values():
    def mk(c=c):
        raw = {"colour": memoryview(c._colour)}
        if c.is_render_depth:
            raw["depth"] = memoryview(c._depth)
        if c.is_render_annotations:
            raw["annotation"] = memoryview(c._ann)
        return lambda: raw
    c.stream_raw = mk()
    c.gvd_transport = "shmem"

outdir.mkdir(parents=True, exist_ok=True)
with collect_root() as root:
    out = root / "scene"
    vehicle = T._Vehicle(stop_file(out), stop_after=ticks)
    bng = T._Bng(vehicle)
    tech.open_tech_beamngpy = lambda *a, **k: bng
    tech.widen_socket_timeout = lambda *a, **k: None
    tech.release_tech_beamngpy = lambda *a, **k: None
    gt_logger.load_road_polys = lambda s: ([RoadPoly("r", [(0.0, 0.0), (0.0, 80.0)], 7.0)], "")
    collect._attach_cameras = lambda s, v, c: cams
    rates = ",".join(f"{cid}=10" for cid in cams)
    argv = ["--minutes", "1", "--data-dir", str(root), "--out", str(out), "--host", "127.0.0.1", "--port", "1",
            "--no-excursions", "--smoke-s", "0", "--cam-fetch", "parallel", "--rates", rates]
    if probe:
        argv.append("--other-probe")
    buf = io.StringIO()
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(buf):
        code = collect.main(argv)
    wall = time.perf_counter() - t0
    print("exit", code, "wall_s", round(wall, 2), "polls", vehicle.polls, "ncams", len(cams), "probe", probe)
    (outdir / "stdout.txt").write_text(buf.getvalue())
    if (outdir / "scene").exists():
        shutil.rmtree(outdir / "scene")
    shutil.copytree(out, outdir / "scene")
    if (out / "ticks.jsonl").exists():
        shutil.copy(out / "ticks.jsonl", outdir / "ticks.jsonl")
    print(sorted(p.name for p in out.iterdir()))
