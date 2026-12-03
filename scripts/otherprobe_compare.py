#!/usr/bin/env python3
"""PROBE-ONLY: compare two recorded stub scene dirs after dropping wall-clock fields.

    otherprobe_compare.py DIR_A DIR_B   (dirs written by otherprobe_stub.py: <dir>/scene/...)

Compares state.jsonl, gt.jsonl, signals.jsonl rows (time keys nulled), cameras.json, raw_layout.json,
sem_classes.json, and sha256 of every file under raw/. Prints a summary and exits 1 on any difference.
"""
import hashlib, json, sys
from pathlib import Path

TIME_KEYS = {"t", "dt_s", "pc_before", "pc_after", "mono_before", "mono_after", "call_s", "cap_lo", "cap_hi",
             "cap_est", "cap_unc_s", "tick_pc", "sensor_t", "cam_span_ms"}
# traffic is read on a wall-clock cadence (TRAFFIC_EVERY_S), so which rows carry it differs run to run even on the
# same code. Its presence is dropped; the set of distinct non-null payloads is compared instead.
PRESENCE_KEYS = {"traffic"}


def norm(x):
    if isinstance(x, dict):
        return {k: (None if k in TIME_KEYS and isinstance(v, (int, float)) else norm(v))
                for k, v in x.items() if k not in PRESENCE_KEYS}
    if isinstance(x, list):
        return [norm(v) for v in x]
    return x


def traffic_set(p):
    out = set()
    for line in p.read_text().splitlines():
        if line.strip():
            v = json.loads(line).get("traffic")
            if v is not None:
                out.add(json.dumps(v, sort_keys=True))
    return out


def rows(p):
    if not p.exists():
        return None
    return [norm(json.loads(line)) for line in p.read_text().splitlines() if line.strip()]


def drops(d):
    f = Path(d) / "stdout.txt"
    return sum(1 for line in f.read_text().splitlines() if "collect drop writer queue full" in line) if f.exists() else 0


def main(a, b):
    da, db = drops(a), drops(b)
    a, b = Path(a) / "scene", Path(b) / "scene"
    bad = 0
    print(f"writer-queue-full drops (load dependent, also happen on base): A={da} B={db}")
    for name in ("state.jsonl", "gt.jsonl", "signals.jsonl"):
        ra, rb = rows(a / name), rows(b / name)
        if ra is None or rb is None:
            print(name, "missing", ra is None, rb is None); bad += ra is None or rb is None; continue
        n = min(len(ra), len(rb))
        diff = [i for i in range(n) if ra[i] != rb[i]]
        print(f"{name}: rows {len(ra)} vs {len(rb)}, compared {n}, differing rows {len(diff)}" + (f" first={diff[:5]}" if diff else ""))
        bad += bool(diff) or (len(ra) + da != len(rb) + db)
        if name == "state.jsonl":
            ta, tb = traffic_set(a / name), traffic_set(b / name)
            print(f"state.jsonl traffic payload sets: {len(ta)} vs {len(tb)} distinct, {'same' if ta == tb else 'DIFFERENT'}")
            bad += ta != tb
    for name in ("cameras.json", "raw_layout.json", "sem_classes.json"):
        ja = json.loads((a / name).read_text()) if (a / name).exists() else None
        jb = json.loads((b / name).read_text()) if (b / name).exists() else None
        same = norm(ja) == norm(jb)
        print(f"{name}: {'same' if same else 'DIFFERENT'}")
        bad += not same
    def hashes(d):
        return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((d / "raw").rglob("*")) if p.is_file()}
    ha, hb = hashes(a), hashes(b)
    common = sorted(set(ha) & set(hb))
    diff = [k for k in common if ha[k] != hb[k]]
    print(f"raw files: {len(ha)} vs {len(hb)}, common {len(common)}, byte-different {len(diff)}" + (f" first={diff[:3]}" if diff else ""))
    bad += bool(diff) or (len(ha) != len(hb) and da + db == 0)
    print("RESULT", "IDENTICAL" if not bad else "DIFFERENT")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
