#!/usr/bin/env python3
"""Occupancy shards: WebDataset-format tar, read by seek, never loose PNGs.

* round trip: lossless RGB, labels and meta byte-equal; index sidecar offsets
  equal a fresh scan of the tar; a shard without its sidecar still reads.
* the loader refuses a recording folder / a PNG path / an empty folder, and
  reads every sample while any open() / np.fromfile / cv2.imread of a .png
  path raises (no loose-PNG fallback).
* shards roll over at ``max_bytes``; an existing shard name is never reused.
* ``recording_to_shards`` (offline, the one loose-frame reader) turns a tiny
  8-camera recording into shards with recovery flags and labels.
* O11: a staggered recording (front cams every tick, pillars / repeaters / rear
  every few ticks, as the recorder writes) yields one sample per front-cam
  tick; slower cams are held (last frame) with a per-camera age in meta, and
  labels use only the depth planes recorded on that tick.
* O12: the recording's own ``cameras.json`` rig projects the labels; the yaml
  is the logged fallback only when ``cameras.json`` is missing.
* O19: the map ground layer (drivable / other, map resolved from
  ``clip_tags.json`` when rows carry no map) is merged into the shard labels,
  so drivable keys exist beyond camera range; a row without a pose still
  writes camera labels with ``map_labels`` False.
"""
from __future__ import annotations

import builtins
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from python.data import occ_shards  # noqa: E402
from python.data.occ_shards import INDEX_SUFFIX, OccShardDataset, ShardOnlyError, ShardWriter, _scan_index, recording_to_shards  # noqa: E402
from python.perception.occ_geometry import rig_cams  # noqa: E402
from synthetic_occ import SEM_CLASSES, render  # noqa: E402

CFG = yaml.safe_load((ROOT / "config" / "cameras.yaml").read_text(encoding="utf-8"))


def _sample(rng, i):
    imgs = {"main": rng.integers(0, 255, (24, 32, 3), dtype=np.uint8), "rear": rng.integers(0, 255, (18, 32, 3), dtype=np.uint8)}
    lab = {"keys": np.sort(rng.choice(10 ** 6, 50, replace=False)).astype(np.int64), "cls": rng.integers(0, 3, 50).astype(np.uint8),
           "free": rng.normal(size=(40, 3)).astype(np.float32)}
    return imgs, lab, {"t": float(i), "recovery": i % 4 == 0}


def check_roundtrip(tmp: Path) -> None:
    rng = np.random.default_rng(0)
    out = tmp / "sh"
    samples = [_sample(rng, i) for i in range(6)]
    with ShardWriter(out) as w:
        for i, (im, lab, meta) in enumerate(samples):
            w.write(f"k{i:03d}", im, lab, meta)
    paths = w.paths
    assert len(paths) == 1 and paths[0].name == "occ-000000.tar", paths
    ds = OccShardDataset(out)
    assert len(ds) == 6
    assert ds.recovery_flags().tolist() == [True, False, False, False, True, False]
    for i, (im, lab, meta) in enumerate(samples):
        got = ds[i]
        for cam in im:
            assert np.array_equal(got["images"][cam], im[cam]), cam
        assert np.array_equal(got["keys"], lab["keys"]) and got["keys"].dtype == np.int64
        assert np.array_equal(got["cls"], lab["cls"])
        assert np.allclose(got["free"], lab["free"].astype(np.float16).astype(np.float32))
        assert got["meta"]["t"] == meta["t"] and got["meta"]["cams"] == ["main", "rear"]
    idx = json.loads(Path(str(paths[0]) + INDEX_SUFFIX).read_text())["samples"]
    assert idx == _scan_index(paths[0]), "sidecar offsets differ from the tar"
    Path(str(paths[0]) + INDEX_SUFFIX).unlink()
    ds2 = OccShardDataset([paths[0]])
    assert np.array_equal(ds2[3]["keys"], samples[3][1]["keys"]) and ds2.recovery_flags().tolist() == ds.recovery_flags().tolist()
    ds.close(); ds2.close()
    print("shards: lossless round trip; sidecar offsets == tar scan; no-sidecar read OK")


def check_no_loose_png(tmp: Path) -> None:
    rec = tmp / "rec"
    (rec / "raw" / "main").mkdir(parents=True)
    cv2.imwrite(str(rec / "raw" / "main" / "000000.png"), np.zeros((4, 4, 3), np.uint8))
    (tmp / "empty").mkdir()
    for bad in (rec, rec / "raw" / "main" / "000000.png", tmp / "empty", tmp / "missing.tar"):
        try:
            OccShardDataset(bad)
        except ShardOnlyError:
            continue
        raise AssertionError(f"loader accepted {bad}")
    rng = np.random.default_rng(1)
    with ShardWriter(tmp / "sh2") as w:
        for i in range(3):
            w.write(f"k{i}", *_sample(rng, i))
    real_open, real_fromfile, real_imread = builtins.open, np.fromfile, cv2.imread
    calls = []

    def guard(fn):
        def inner(path, *a, **k):
            if str(path).lower().endswith(".png"):
                calls.append(str(path))
                raise AssertionError(f"loose PNG read: {path}")
            return fn(path, *a, **k)
        return inner

    builtins.open, np.fromfile, cv2.imread = guard(real_open), guard(real_fromfile), guard(real_imread)
    try:
        ds = OccShardDataset(tmp / "sh2")
        for i in range(len(ds)):
            assert ds[i]["images"]["main"].shape == (24, 32, 3)
        ds.close()
    finally:
        builtins.open, np.fromfile, cv2.imread = real_open, real_fromfile, real_imread
    assert not calls, calls
    print("shards: folders/PNG paths refused; reads succeed with every .png open blocked OK")


def check_rollover(tmp: Path) -> None:
    rng = np.random.default_rng(2)
    out = tmp / "sh3"
    out.mkdir()
    (out / "occ-000000.tar").write_bytes(b"keep")  # must not be overwritten
    with ShardWriter(out, max_bytes=12_000) as w:
        for i in range(8):
            w.write(f"k{i}", *_sample(rng, i))
    assert (out / "occ-000000.tar").read_bytes() == b"keep"
    assert len(w.paths) >= 3 and all(p.name != "occ-000000.tar" for p in w.paths), w.paths
    ds = OccShardDataset(w.paths)
    assert len(ds) == 8 and [ds[i]["meta"]["t"] for i in range(8)] == [float(i) for i in range(8)]
    ds.close()
    try:
        ShardWriter(tmp / "sh4").write("bad.key", *_sample(rng, 0))
    except ValueError:
        pass
    else:
        raise AssertionError("a '.' in the key must be refused")
    print(f"shards: {len(w.paths)} shards at max_bytes, existing name kept; dotted key refused OK")


def check_recording(tmp: Path) -> None:
    cams = {c.cam_id: c.scaled(64) for c in rig_cams(CFG)}
    rec = tmp / "rec8"
    rows = []
    for i in range(4):
        files = {}
        for cid, cam in cams.items():
            d, s, bgr = render(cam)
            for kind, arr in (("", bgr), ("_depth", d), ("_sem", s)):
                rel = f"raw/{cid}{kind}/{i:06d}.png"
                (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(rec / rel), arr)
                files[f"{cid}{kind}"] = {"file": rel}
        tags = {"excursion": {"phase": "recover" if i == 2 else "cruise"}}
        rows.append({"i": i, "t": 0.1 * i, "cams": files, "tags": tags, "ego": {"pos": [0, 0, 0], "dir": [0, 1, 0]}})
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))
    cfg = dict(CFG)
    cfg["cameras"] = [dict(c, live_res=[64, 48] if c.get("live_res", [0, 0])[1] == 480 else [64, 36]) for c in CFG["cameras"]]
    paths = recording_to_shards(rec, tmp / "rec8_sh", cfg)
    ds = OccShardDataset(paths)
    assert len(ds) == 4 and ds.recovery_flags().tolist() == [False, False, True, False]
    s = ds[0]
    # O12: repeater depth is not used for labels (rig mismatch); their RGB still is input.
    assert sorted(s["images"]) == sorted(cams) and sorted(s["meta"]["label_cams"]) == sorted(set(cams) - {"repeatL", "repeatR"})
    assert sorted(s["meta"]["label_cams_skipped"]) == ["repeatL", "repeatR"], s["meta"]
    assert s["keys"].size > 50 and s["free"].shape[0] > 50
    ds.close()
    (tmp / "cams.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert occ_shards.main([str(rec), str(tmp / "rec8_cli"), "--cameras", str(tmp / "cams.yaml"), "--limit", "2"]) == 0
    cli = OccShardDataset(tmp / "rec8_cli")
    assert len(cli) == 2 and np.array_equal(cli[0]["keys"], s["keys"])
    cli.close()
    print(f"recording -> shards: 4 ticks x 8 cams, {s['keys'].size} cells, recovery flag kept, CLI same labels OK")


def _small_cfg() -> dict:
    cfg = dict(CFG)
    cfg["cameras"] = [dict(c, live_res=[64, 48] if c.get("live_res", [0, 0])[1] == 480 else [64, 36]) for c in CFG["cameras"]]
    return cfg


STAGGER = {"main": 1, "narrow": 1, "wide": 1, "pillarL": 3, "pillarR": 3, "repeatL": 5, "repeatR": 5, "rear": 5}


def _write_rec(rec: Path, cams: dict, ticks: int, *, every=None, ego=None, dt=0.2) -> None:
    """Loose-frame recording. ``every[cam]``: that cam (RGB + depth + sem) lands on ticks i % n == 0.
    The RGB of tick i is the rendered frame + i, so a held frame is identifiable."""
    base = {cid: render(cam) for cid, cam in cams.items()}
    rows = []
    for i in range(ticks):
        files = {}
        for cid in cams:
            if every and i % every.get(cid, 1):
                continue
            d, s, bgr = base[cid]
            for kind, arr in (("", (bgr.astype(np.int32) + i).clip(0, 255).astype(np.uint8)), ("_depth", d), ("_sem", s)):
                rel = f"raw/{cid}{kind}/{i:06d}.png"
                (rec / rel).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(rec / rel), arr)
                files[f"{cid}{kind}"] = {"file": rel, "t": 100.0 + dt * i}
        rows.append({"i": i, "t": 100.0 + dt * i, "cams": files, "ego": ego if ego is not None else {"pos": [0, 0, 0], "dir": [0, 1, 0]}})
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "sem_classes.json").write_text(json.dumps(SEM_CLASSES))


def check_stagger(tmp: Path) -> None:
    cfg = _small_cfg()
    cams = {c.cam_id: c for c in rig_cams(cfg)}
    rec = tmp / "stag"
    _write_rec(rec, cams, 10, every=STAGGER)
    paths = recording_to_shards(rec, tmp / "stag_sh", cfg, map_labels=False)
    ds = OccShardDataset(paths)
    assert len(ds) == 10, f"staggered recording: {len(ds)} samples for 10 front-cam ticks"
    by_i = {ds[k]["meta"]["i"]: ds[k] for k in range(len(ds))}
    s7 = by_i[7]
    m = s7["meta"]
    assert sorted(m["cams"]) == sorted(cams), m["cams"]  # held pillars/repeaters/rear present
    assert m["cam_age_ticks"] == {"main": 0, "narrow": 0, "wide": 0, "pillarL": 1, "pillarR": 1, "repeatL": 2, "repeatR": 2, "rear": 2}, m["cam_age_ticks"]
    want_s = {"main": 0.0, "narrow": 0.0, "wide": 0.0, "pillarL": 0.2, "pillarR": 0.2, "repeatL": 0.4, "repeatR": 0.4, "rear": 0.4}
    assert all(abs(m["cam_age_s"][c] - v) < 1e-6 for c, v in want_s.items()), m["cam_age_s"]
    rear5 = (render(cams["rear"])[2].astype(np.int32) + 5).clip(0, 255).astype(np.uint8)
    assert np.array_equal(s7["images"]["rear"], rear5), "rear on tick 7 must be the held tick-5 frame"
    assert sorted(m["label_cams"]) == ["main", "narrow", "wide"], f"labels from stale planes: {m['label_cams']}"
    assert sorted(by_i[6]["meta"]["label_cams"]) == ["main", "narrow", "pillarL", "pillarR", "wide"], by_i[6]["meta"]["label_cams"]
    ds.close()
    cut = OccShardDataset(recording_to_shards(rec, tmp / "stag_cut", cfg, map_labels=False, max_held_age_s=0.3))
    m7 = {cut[k]["meta"]["i"]: cut[k]["meta"] for k in range(len(cut))}[7]
    assert sorted(m7["cams"]) == ["main", "narrow", "pillarL", "pillarR", "wide"], m7["cams"]
    assert set(m7["cams_dropped_age"]) == {"repeatL", "repeatR", "rear"}, m7
    cut.close()
    print("stagger: 10/10 front-cam ticks written; held cams aged (ticks, s); labels from this tick's planes only; max-age drops OK")


def check_cameras_json(tmp: Path) -> None:
    from python.data.raw_frames import camera_sidecar
    from python.perception.occ_geometry import cam_from_sidecar
    from python.train.occ_labels import build_occ_labels

    cfg = _small_cfg()
    recs = [dict(r) for r in camera_sidecar(cfg)]
    for r in recs:  # the recording's rig: every cam 0.5 m higher than the yaml
        r["pos_m"] = [r["pos_m"][0], r["pos_m"][1], r["pos_m"][2] + 0.5]
    jcams = {r["id"]: cam_from_sidecar(r) for r in recs}
    ycams = {c.cam_id: c for c in rig_cams(cfg)}
    rec = tmp / "rigjson"
    _write_rec(rec, {k: jcams[k] for k in ("main", "narrow", "wide")}, 2)
    (rec / "cameras.json").write_text(json.dumps({"kind": "gvd_raw_cameras", "cameras": recs}))
    ds = OccShardDataset(recording_to_shards(rec, tmp / "rigjson_sh", cfg, rgb_cams=["main"], map_labels=False))
    planes = {c: render(jcams[c])[:2] for c in ("main", "narrow", "wide")}
    rng = lambda: np.random.default_rng(0)  # noqa: E731
    want = build_occ_labels(planes, jcams, sem_classes=SEM_CLASSES, rng=rng())
    wrong = build_occ_labels(planes, {c: ycams[c] for c in planes}, sem_classes=SEM_CLASSES, rng=rng())
    assert not np.array_equal(want.keys, wrong.keys)
    s = ds[0]
    assert s["meta"]["rig_source"] == "cameras.json", s["meta"].get("rig_source")
    assert np.array_equal(s["keys"], want.keys), "labels not projected with the recording's cameras.json"
    ds.close()
    (rec / "cameras.json").unlink()
    ds = OccShardDataset(recording_to_shards(rec, tmp / "rigyaml_sh", cfg, rgb_cams=["main"], map_labels=False))
    assert ds[0]["meta"]["rig_source"] == "yaml_fallback" and np.array_equal(ds[0]["keys"], wrong.keys)
    ds.close()
    print("rig: cameras.json projects the labels; yaml only as a flagged fallback OK")


def check_map_labels(tmp: Path) -> None:
    from python.collect.road_dump import load_road_dump
    from python.perception.occ_geometry import DEFAULT_GRID as G
    from python.train.occ_labels import OCC_CLASSES

    polys, _ = load_road_dump(ROOT / "tests" / "fixtures" / "roads" / "west_coast_usa.json.gz")
    road = max(polys, key=lambda p: len(p.xy))
    k = len(road.xy) // 2
    xy = np.asarray(road.xy, dtype=np.float64)
    z = float(road.z[k]) if road.z and road.z[k] is not None else 0.0
    d = xy[k + 1] - xy[k - 1]
    ego = {"pos": [float(xy[k, 0]), float(xy[k, 1]), z], "dir": [float(d[0]), float(d[1]), 0.0]}
    cfg = _small_cfg()
    cams = {c.cam_id: c for c in rig_cams(cfg) if c.cam_id in ("main", "narrow", "wide")}
    rec = tmp / "maprec"
    _write_rec(rec, cams, 2, ego=ego)
    rows = [json.loads(line) for line in (rec / "state.jsonl").read_text().splitlines()]
    rows[1]["ego"] = None  # no pose this tick: camera labels only
    (rec / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (rec / "clip_tags.json").write_text(json.dumps({"kind": "gvd_clip_tags", "map": "west_coast_usa"}))
    ds = OccShardDataset(recording_to_shards(rec, tmp / "map_sh", cfg, rgb_cams=["main"]))
    assert len(ds) == 2, len(ds)
    s0, s1 = ds[0], ds[1]
    assert s0["meta"]["map_labels"] is True and s0["meta"]["map_name"] == "west_coast_usa", s0["meta"]
    drv = OCC_CLASSES.index("drivable")
    ground = 5
    cells = G.cell_of_key(s0["keys"])
    behind = (cells[:, 2] == ground) & (s0["cls"] == drv) & (G.centers_of_keys(s0["keys"])[:, 1] < -2.0)
    assert behind.sum() > 50, f"map drivable behind the ego (beyond the front cams): {int(behind.sum())}"
    assert s0["meta"]["map_drivable_beyond_cam"] > 0
    assert s1["meta"]["map_labels"] is False and s1["keys"].size > 0
    cam_only = G.centers_of_keys(s1["keys"])[:, 1]
    assert (cam_only < -2.0).sum() == 0, "no-pose row must stay camera-only"
    ds.close()
    print(f"map: ground layer merged ({int(behind.sum())} drivable cells behind the ego, map from clip_tags); no-pose row camera-only OK")


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        check_roundtrip(tmp)
        check_no_loose_png(tmp)
        check_rollover(tmp)
        check_recording(tmp)
        check_stagger(tmp)
        check_cameras_json(tmp)
        check_map_labels(tmp)
    print("test_occ_shards: all OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
