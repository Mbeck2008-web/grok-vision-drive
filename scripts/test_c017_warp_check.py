#!/usr/bin/env python3
"""c017 W1 warp checker: NOT JUDGED (exit 3) until every gate holds; PASS/FAIL only on a real summary. Offline: synthetic clip dirs."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import scripts.c017_warp_check as W  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "clip015_rows40.jsonl"


def _head() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _stamped_rows(n: int = 10, how: str = "read") -> list[dict]:
    rows = []
    for i in range(n):
        cams = {"main": {"file": "m%d" % i}}
        for c in ("pillarL", "pillarR"):
            cams[c] = {"file": "%s%d" % (c, i), "sim_clock": "sim_state", "sim_est": 10.0 + 0.1 * i, "sim_how": how, "sim_unc_s": 0.01}
        rows.append({"t": 1.0 + i, "segment": 0, "ego": {"sim_t": 10.0 + 0.1 * i, "pos": [0, i, 0], "dir": [0, 1, 0]}, "cams": cams})
    return rows


def _clip(root: Path, rows, pin=True, sha=None, dirty=False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "state.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if pin:
        (root / "collect.json").write_text(json.dumps({"code_sha": sha or _head(), "code_dirty": dirty}), encoding="utf-8")
    return root


def _summary(path: Path, ratio, n=40) -> Path:
    path.write_text(json.dumps({"warp_validation": {"median_ratio_warped_over_unwarped": ratio, "n_pairs_ratio": n}}), encoding="utf-8")
    return path


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="c017warp-") as td:
        td = Path(td)
        good = _clip(td / "good", _stamped_rows())
        s = lambda name, r, n=40: _summary(td / name, r, n)  # noqa: E731
        # gates: each alone gives NOT JUDGED (exit 3)
        code, why, _ = W.judge(td / "missing", s("a.json", 0.3)); assert code == 3 and any("no recording" in x for x in why), why
        code, why, _ = W.judge(good, None); assert code == 3 and any("no temporal warp summary" in x for x in why), why
        code, why, _ = W.judge(good, td / "nope.json"); assert code == 3, why
        code, why, _ = W.judge(good, s("b.json", None)); assert code == 3 and any("numeric" in x for x in why), why
        code, why, _ = W.judge(good, s("c.json", 0.3, n=5)); assert code == 3 and any("ratio pairs" in x for x in why), why
        code, why, _ = W.judge(_clip(td / "nopin", _stamped_rows(), pin=False), s("d.json", 0.3)); assert code == 3 and any("collect.json missing" in x for x in why), why
        code, why, _ = W.judge(_clip(td / "dirty", _stamped_rows(), dirty=True), s("e.json", 0.3)); assert code == 3 and any("dirty" in x for x in why), why
        code, why, _ = W.judge(_clip(td / "oldsha", _stamped_rows(), sha="0" * 40), s("f.json", 0.3)); assert code == 3 and any("sim_stamp.py" in x for x in why), why
        code, why, _ = W.judge(_clip(td / "wide", _stamped_rows(how="wide")), s("g.json", 0.3)); assert code == 3 and any("usable sim stamps" in x for x in why), why
        code, why, _ = W.judge(_clip(td / "nostamp", _stamped_rows(how=None)), s("h.json", 0.3)); assert code == 3, why
        # clip015-format rows: never a pass
        old = [json.loads(x) for x in FIXTURE.read_text(encoding="utf-8").splitlines() if x.strip()]
        code, why, info = W.judge(_clip(td / "old", old, pin=False), s("i.json", 0.1))
        assert code == 3 and info["usable"] == 0 and info["side_frames"] > 0, (code, why, info)
        # only a fully gated clip with a real summary is judged: <= 0.50 passes, above fails (boundary exact)
        for ratio, want in ((0.4999, 0), (0.50, 0), (0.5001, 1), (0.6629, 1)):
            code, why, _ = W.judge(good, s("r.json", ratio)); assert code == want, (ratio, code, want, why)
        # CLI exit codes
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(td / "missing")], capture_output=True, text=True)
        assert r.returncode == 3 and "NOT JUDGED" in r.stdout, (r.returncode, r.stdout)
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "c017_warp_check.py"), str(good), "--summary", str(s("z.json", 0.2))], capture_output=True, text=True)
        assert r.returncode == 0 and "PASS" in r.stdout, (r.returncode, r.stdout)
    print("OK test_c017_warp_check")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
