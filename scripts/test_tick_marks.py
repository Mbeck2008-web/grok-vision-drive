"""PROBE-ONLY tests for python/collect/tick_marks.py + the ob_resid_s field in TickLog (branch gvd/swarm2-otherprobe)."""
import gc
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from python.collect.tick_log import TickLog
from python.collect.tick_marks import TickMarks


def check_blocks_sum_to_elapsed() -> None:
    m = TickMarks()
    m.enable()
    t0 = time.perf_counter()
    m.begin(t0)
    time.sleep(0.01)
    m.mark("a")
    time.sleep(0.02)
    m.skip()  # a timed stage: not counted
    time.sleep(0.05)
    m.mark("b")
    f = m.fields()
    assert abs(f["ob_a_s"] - 0.01) < 0.008, f
    # skip() restarted the clock: the 0.02 s before it is not counted, the 0.05 s after it is block b
    assert f["ob_b_s"] >= 0.045 and f["ob_sum_s"] >= 0.055, f
    assert f["ob_cpu_s"] <= f["ob_sum_s"] + 0.01, f


def check_disabled_is_inert() -> None:
    m = TickMarks()
    m.begin(time.perf_counter())
    m.mark("a")
    m.skip()
    assert m._acc == {} and not m.on


def check_gc_pause_is_counted() -> None:
    m = TickMarks()
    m.enable()
    m.begin(time.perf_counter())
    gc.collect()
    f = m.fields()
    gc.callbacks.remove(m._gc_cb)
    assert f["ob_gc_n"] >= 1 and f["ob_gc_g2"] >= 1 and f["ob_gc_s"] > 0.0, f
    assert f["ob_gc_loop_s"] > 0.0, f


def check_resid_in_ticklog() -> None:
    with tempfile.TemporaryDirectory() as d:
        log = TickLog(Path(d) / "ticks.jsonl", 0.1)
        log.start(0.0)
        log.add("poll_s", 0.02)
        log.note(ob_sum_s=0.01)
        log.end(0.05)
        log.start(0.06)  # tick 0: dt 0.06, timed 0.02 + top 0.01 -> other 0.03, blocks 0.01 -> resid 0.02
        log.close()
        row = json.loads((Path(d) / "ticks.jsonl").read_text().splitlines()[0])
        assert abs(row["other_s"] - 0.03) < 1e-6, row
        assert abs(row["ob_resid_s"] - 0.02) < 1e-6, row
        log2 = TickLog(Path(d) / "t2.jsonl", 0.1)
        log2.start(0.0)
        log2.end(0.05)
        log2.start(0.06)
        log2.close()
        assert "ob_resid_s" not in json.loads((Path(d) / "t2.jsonl").read_text().splitlines()[0])


if __name__ == "__main__":
    check_blocks_sum_to_elapsed()
    check_disabled_is_inert()
    check_gc_pause_is_counted()
    check_resid_in_ticklog()
    print("tick_marks ok")
