#!/usr/bin/env python3
"""``stamp_accept_stopbar.py`` on a synthetic flat-road clip with a known stop bar.

The stub renders main colour / planar depth (cm) / sem from the ego pose of a
chosen sim time. Stamped on that time (cap_est == ego.sim_t, sim_state) the
along-path error is ~0 and the clip passes; an image 0.3 s older than its stamp
(the old recorder's lag) fails with err ~ +v*0.3; a missing or other-clock
stamp is never scored (fail closed).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import traceback
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

W, H, FOV_V, PITCH = 640, 480, 34.0, -6.0
POS_M = [0.0, 1.2, 1.26]
V = 8.0
X_BAR = 52.0  # world x of the bar centreline (frame 50 is 12 m short of it)
BAR_W = 0.5
N = 60


def _cam() -> dict:
    fy = (H / 2) / math.tan(math.radians(FOV_V / 2))
    p = math.radians(PITCH)
    return {"id": "main", "pos_m": POS_M, "resolution": [W, H], "fov_v": FOV_V,
            "direction": [0.0, math.cos(p), math.sin(p)], "up": [0.0, -math.sin(p), math.cos(p)],
            "intrinsics": {"fx": fy, "fy": fy, "cx": W / 2, "cy": H / 2}}


def _render(cam: dict, ego_x: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = cam["intrinsics"]
    cd, cu = np.asarray(cam["direction"]), np.asarray(cam["up"])
    cr = np.cross(cd, cu)
    vs, us = np.mgrid[0:H, 0:W]
    d = (cd[None, None] + ((us + 0.5 - k["cx"]) / k["fx"])[..., None] * cr
         + (-(vs + 0.5 - k["cy"]) / k["fy"])[..., None] * cu)
    t = np.where(d[..., 2] < -1e-6, -POS_M[2] / np.minimum(d[..., 2], -1e-6), 0.0)  # planar depth (d.cd == 1)
    hit = (t > 0) & (t < 200)
    fwd = POS_M[1] + t * d[..., 1]
    right = POS_M[0] + t * d[..., 0]
    wx, wy = ego_x + fwd, -right
    paint = hit & (np.abs(wx - X_BAR) <= BAR_W / 2) & (np.abs(wy) < 3.5)
    img = np.full((H, W, 3), 40, np.uint8)
    img[hit] = 90
    img[paint] = 230
    depth = np.where(hit, np.clip(np.rint(t * 100), 0, 65535), 0).astype(np.uint16)
    sem = np.where(hit, 2, 0).astype(np.uint8)
    return img, depth, sem


def _clip(root: Path, *, lag_rows: int = 0, stamp: str = "stepped") -> Path:
    cam = _cam()
    (root / "cameras.json").write_text(json.dumps({"cameras": [cam]}), encoding="utf-8")
    (root / "sem_classes.json").write_text(json.dumps({"classes": {"0": "unknown", "2": "ASPHALT"}}), encoding="utf-8")
    rows = []
    for i in range(N):
        sim_t = 10.0 + 0.1 * i
        files = {}
        if i >= 40:
            img, depth, sem = _render(cam, V * 0.1 * max(0, i - lag_rows))
            for sub, arr in (("main", img), ("main_depth", depth), ("main_sem", sem)):
                f = Path("raw") / sub / f"{i:06d}.png"
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(root / f), arr)
                files[sub] = str(f)
        meta = {"file": files.get("main")}
        if stamp == "stepped":
            meta.update(cap_lo=sim_t, cap_hi=sim_t, cap_est=sim_t, cap_unc_s=0.0, cap_how="stepped", cap_clock="sim_state")
        elif stamp == "timer":  # Timer seconds under the sim_state name: the 0.667 s mix-up
            t = sim_t - 0.667
            meta.update(cap_lo=t, cap_hi=t, cap_est=t, cap_unc_s=0.0, cap_how="stepped", cap_clock="sim_state")
        cams = {"main": meta} if files else {}
        if files:
            cams["main_depth"] = {"file": files["main_depth"]}
            cams["main_sem"] = {"file": files["main_sem"]}
        rows.append({"i": i, "segment": "s0", "map": "stub",
                     "ego": {"pos": [V * 0.1 * i, 0.0, 0.0], "dir": [1.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                             "sim_t": sim_t, "speed_mps": V},
                     "cams": cams})
    (root / "state.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root


DECALS = [{"material": "line_white", "nodes": [[X_BAR, -3.5, 0.0, BAR_W], [X_BAR, 3.5, 0.0, BAR_W]]}]


def check_stamped_clip_passes() -> None:
    from scripts.stamp_accept_stopbar import run

    with tempfile.TemporaryDirectory() as d:
        code, rep = run(_clip(Path(d)), decals=DECALS)
    assert code == 0, (rep["verdict"], rep["counts"], [f for f in rep["frames"] if f["verdict"] != "OK"][:3])
    assert rep["along_path_abs_err_m"]["max"] <= 0.3, rep["along_path_abs_err_m"]
    unc = rep["cap_unc"]["main"]
    assert unc["clocks"] == {"sim_state": N - 40} and unc["cap_unc_s"]["max"] == 0.0, unc
    print(f"  stamped: {rep['verdict']} err {rep['along_path_abs_err_m']}")


def check_lagged_image_fails() -> None:
    from scripts.stamp_accept_stopbar import run

    with tempfile.TemporaryDirectory() as d:
        code, rep = run(_clip(Path(d), lag_rows=3), decals=DECALS)
    assert code == 1, rep["verdict"]
    bad = [f for f in rep["frames"] if f["verdict"] == "BAD"]
    assert bad and all(abs(f["err_m"] - V * 0.3) < 0.4 for f in bad), [f.get("err_m") for f in bad]
    print(f"  image 0.3 s older than its stamp: {rep['verdict']} mean err {rep['along_path_abs_err_m']['mean_signed']} m")


def check_unstamped_or_other_clock_fails_closed() -> None:
    from scripts.stamp_accept_stopbar import run

    for stamp in ("none", "timer"):
        with tempfile.TemporaryDirectory() as d:
            code, rep = run(_clip(Path(d), stamp=stamp), decals=DECALS)
        assert code != 0 and rep["counts"].get("UNSTAMPED", 0) == N - 41, (stamp, rep.get("counts"), rep["verdict"])
        assert "OK" not in rep["counts"], rep["counts"]
    with tempfile.TemporaryDirectory() as d:
        code, rep = run(_clip(Path(d)), decals=[])
    assert code == 3 and rep["verdict"].startswith("UNPROVABLE"), rep["verdict"]
    print("  no stamp / Timer value under sim_state / no paint -> not scored, non-zero exit")


def main() -> int:
    failed = 0
    for check in (check_stamped_clip_passes, check_lagged_image_fails, check_unstamped_or_other_clock_fails_closed):
        try:
            check()
            print(f"ok   {check.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL {check.__name__}")
            traceback.print_exc(limit=3, file=sys.stdout)
    print("test_stamp_accept:", "OK" if not failed else f"{failed} FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
