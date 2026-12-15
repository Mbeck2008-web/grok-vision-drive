#!/usr/bin/env python3
"""REPORT-ONLY warp-ratio rerun on a real clip with the pose source swapped for CapturePoses(table) (rv-pose-at-capture, Tracer; moved into the repo from logs/rv_pose/measure_warp.py).
GVD ruling (8:53 AM CT, Dec 15): the clip015 warp ratio (<= 0.50) is report-only for #365 and the AC moves to c017; the pass/fail for #365 is scripts/rv_pose_synth_check.py.
On clip015 every table lag is 0 / unidentified, so the ratio is identical with and without the table BY CONSTRUCTION (0.6629 -> 0.6629); that is not a pass.

Needs the temporal warp + eval script of gvd/rv-diff-temporal (not in this branch): --temporal-root <checkout containing scripts/rv_diffuse_temporal_eval.py and gvd/rv_diffuse/temporal.py>.

  python scripts/rv_pose_warp_report.py --temporal-root DIR --table table.json|none --pairs-dir D --clip clip015=DIR --gt-depth clip015=DIR --out-dir OUT
Exit 0 after printing the numbers (nothing is judged here), 2 when the inputs are missing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # NOT put on sys.path: the temporal checkout's own python/ package must win (its rv_far_preview imports modules this branch lacks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--temporal-root", required=True)
    ap.add_argument("--table", required=True, help="table.json from rv_pose_table.py, or 'none' for the row poses")
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--clip", required=True, help="name=dir")
    ap.add_argument("--gt-depth", required=True, help="name=dir")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    tr = Path(a.temporal_root)
    if not (tr / "scripts" / "rv_diffuse_temporal_eval.py").is_file() or not (tr / "gvd" / "rv_diffuse" / "temporal.py").is_file():
        print(f"--temporal-root {tr}: no scripts/rv_diffuse_temporal_eval.py + gvd/rv_diffuse/temporal.py there (checkout of gvd/rv-diff-temporal needed)", file=sys.stderr)
        return 2
    if a.table != "none" and not Path(a.table).is_file():
        print(f"--table {a.table}: no such file", file=sys.stderr)
        return 2
    import importlib.util
    sys.path.insert(0, str(tr / "scripts"))
    sys.path.insert(0, str(tr))
    spec = importlib.util.spec_from_file_location("rv_pose_time_under_test", ROOT / "python" / "viz" / "rv_pose_time.py")  # this repo's module, loaded by path
    PT = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = PT
    spec.loader.exec_module(PT)
    import rv_diffuse_temporal_eval as E  # noqa: E402
    from gvd.rv_diffuse import temporal as T  # noqa: E402
    table = None if a.table == "none" else PT.PoseCorrection.load(a.table)
    cache: dict = {}

    def c2w(self, cam, row):
        cp = cache.setdefault(id(self), PT.CapturePoses(self.clip.rows, table))
        rot, pos = cp.pose(cam, row)
        c = self.clip.cams[cam]
        return T.cam_to_world(rot, pos, self.clip.ref, cam_pos_o=c["pos_m"], cam_dir_o=c["direction"], cam_up_o=c["up"])

    if table is not None:
        E.ClipGeo.c2w = c2w
    rc = E.main(["--pairs-dir", a.pairs_dir, "--clip", a.clip, "--gt-depth", a.gt_depth, "--out-dir", a.out_dir])
    s = json.loads((Path(a.out_dir) / "summary.json").read_text())["warp_validation"]
    print(f"eval exit {rc}; table {a.table}; median ratio warped/unwarped {s['median_ratio_warped_over_unwarped']} over {s['n_pairs_ratio']} pairs (REPORT-ONLY, not judged here)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
