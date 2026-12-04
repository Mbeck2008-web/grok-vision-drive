#!/usr/bin/env python3
"""--learned-lanes with a Trainer 2.0 export: lanes trained, curbs untrained.

The Trainer 2.0 recipe never trains the ``curbs`` head (``trainer2_recipe``
stage 7 heads omit it), so ``cam_strip.metadata_dict`` stamps ``curbs`` /
``curb_valid`` into ``gvd_outputs_untrained``. Those two outputs are random-init
and must never be read, but the trained lane heads must still drive:

  G1 lanes trained + curbs untrained: learned lanes are used, no Hough call,
     ``curbs_bev`` is empty (absent, never faked) and the status says
     ``curbs_untrained``. The random-init curb outputs are garbage here
     (valid=1.0, points far out of range); reading them would refuse the frame.
  G2 lanes (or lane_valid) untrained / missing: Hough fallback with a reason,
     as before.
  G3 fully trained model: telemetry and selection are what main produced
     (no new keys, no status).
  G4 every Hough fallback is logged at WARNING with its reason (once per
     change), never silent.

The model is a tiny real ONNX (Constant outputs) stamped with the real
``metadata_dict`` and loaded through the real ``SceneLaneRuntime``: no
hand-mocked session. Portable: temp dir only, no host paths.
"""
from __future__ import annotations

import logging
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from gvd_test_env import skip_check  # noqa: E402
from lane_fuzz_frames import painted  # noqa: E402
from python.perception import lane_select as ls  # noqa: E402
from python.perception.lanes import LaneResult  # noqa: E402

PAINTED = dict(horizon=0.45, half_bottom=0.45, half_top=0.06, shift=0.0, stripe_px=4, yellow_left=True)
LOGGER = "gvd.perception.lane_select"


def painted_frame(h: int = 240, w: int = 320) -> np.ndarray:
    return painted(h, w, **PAINTED)


def _onnx_ready() -> bool:
    try:
        import onnx  # noqa: F401  # type: ignore
        import onnxruntime  # noqa: F401  # type: ignore
    except ImportError:
        return False
    return True


def _lane_poly(x: float) -> list:
    ys = np.linspace(2.0, 40.0, ls.LANE_POINTS)
    return [[float(x), float(y)] for y in ys]


def make_model(path: Path, heads, *, garbage_curbs: bool = True, drop: tuple = ()) -> None:
    """Tiny ONNX with the SceneNet output names, stamped like a real export."""
    import onnx  # type: ignore
    from onnx import TensorProto, helper, numpy_helper  # type: ignore

    from python.data.strip_writer import CANVAS_H, CANVAS_W
    from python.debug.lane_targets import LANE_GT_DIM
    from python.train.cam_strip import STRIP_ORDER, metadata_dict, stamp_onnx_metadata

    lanes = np.zeros((1, ls.N_LANES, ls.LANE_POINTS, 2), dtype=np.float32)
    lane_valid = np.zeros((1, ls.N_LANES), dtype=np.float32)
    for i, x in enumerate((-1.75, 1.75)):
        lanes[0, i] = np.asarray(_lane_poly(x), dtype=np.float32)
        lane_valid[0, i] = 0.95
    curbs = np.zeros((1, ls.N_CURBS, ls.LANE_POINTS, 2), dtype=np.float32)
    curb_valid = np.zeros((1, ls.N_CURBS), dtype=np.float32)
    if garbage_curbs:
        # What a random-init, never-trained curb head can emit: confident and far outside the BEV box.
        curbs[...] = 9000.0
        curb_valid[...] = 1.0
    else:
        curbs[0, 0] = np.asarray(_lane_poly(-3.5), dtype=np.float32)
        curb_valid[0, 0] = 0.9
    lane_gt = np.zeros((1, LANE_GT_DIM), dtype=np.float32)
    lane_gt[0, -1] = 0.9
    values = {"lanes": lanes, "lane_valid": lane_valid, "curbs": curbs, "curb_valid": curb_valid, "lane_gt": lane_gt}
    outs, nodes = [], []
    for name, arr in values.items():
        if name in drop:
            continue
        nodes.append(helper.make_node("Constant", [], [name], value=numpy_helper.from_array(arr, name + "_c")))
        outs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, list(arr.shape)))
    strip = helper.make_tensor_value_info("strip", TensorProto.FLOAT, [1, 3, CANVAS_H, CANVAS_W])
    graph = helper.make_graph(nodes, "tiny_scene", [strip], outs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    props = metadata_dict(tuple(STRIP_ORDER), heads, height=CANVAS_H, width=CANVAS_W)
    assert stamp_onnx_metadata(str(path), props)


def stage7_heads() -> tuple:
    from python.train.trainer2_recipe import stage_train_kwargs

    return tuple(stage_train_kwargs("7")["heads"])


def live_strip() -> np.ndarray:
    from python.data.strip_writer import CANVAS_H, CANVAS_W

    return np.zeros((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)


class Tripwire:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, main_bgr, stitch_bgr=None) -> LaneResult:
        self.calls += 1
        return ls._empty()


class Capture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def with_capture():
    handler = Capture()
    lg = logging.getLogger(LOGGER)
    lg.addHandler(handler)
    lg.setLevel(logging.DEBUG)
    return handler, lg


def selector_for(path: Path, hough=None) -> ls.LearnedLaneSelector:
    return ls.LearnedLaneSelector(str(path), hough=hough or Tripwire())


def check_marked_untrained_like_trainer2() -> None:
    from python.train.cam_strip import metadata_dict, untrained_outputs

    heads = stage7_heads()
    assert "lanes" in heads and "curbs" not in heads, heads
    bad = untrained_outputs(metadata_dict(("main",), heads, height=192, width=256))
    assert {"curbs", "curb_valid"} <= set(bad) and not ({"lanes", "lane_valid", "lane_gt"} & set(bad)), bad
    print("trainer2 stage-7 heads mark exactly curbs/curb_valid untrained (of the lane outputs) OK")


def check_lanes_used_when_only_curbs_untrained() -> None:
    """G1, through the real SceneLaneRuntime and a real stamped ONNX."""
    handler, lg = with_capture()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "trainer2.onnx"
        make_model(path, stage7_heads())
        hough = Tripwire()
        sel = selector_for(path, hough)
        assert sel.ready, sel.describe()
        assert {"curbs", "curb_valid"} <= set(sel.runtime.untrained), sel.runtime.untrained
        out = sel.select(painted_frame(), strip=live_strip())
        assert hough.calls == 0, "Hough must not run: lane heads are trained"
        assert out.source == ls.SOURCE_LEARNED, (out.source, out.fallback_reason)
        assert out.fallback_reason == "" and not out.fallback, out.fallback_reason
        assert len(out.result.lanes_bev) == 2, out.result.lanes_bev
        assert out.curbs_bev == [], "untrained curbs are absent, never faked"
        assert out.curbs_status == "curbs_untrained", out.curbs_status
        tel = out.telemetry()
        assert tel["source"] == "learned" and tel["fallback"] is False and tel["reason"] == "none", tel
        assert tel["curbs"] == "curbs_untrained" and tel["curbs_n"] == 0, tel
        assert "curbs_untrained" in sel.describe(), sel.describe()
        lg.removeHandler(handler)
        assert any(r.levelno == logging.WARNING and "curbs_untrained" in r.getMessage() for r in handler.records)
    print("lanes trained + curbs untrained: learned lanes used, no Hough, curbs absent, status curbs_untrained OK")


def check_each_curb_output_alone_untrained() -> None:
    """Only curb_valid (or only curbs) untrained: still never read."""
    from python.train.cam_strip import metadata_dict, stamp_onnx_metadata

    with tempfile.TemporaryDirectory() as tmp:
        for only in ("curbs", "curb_valid"):
            path = Path(tmp) / f"{only}.onnx"
            make_model(path, stage7_heads())
            from python.data.strip_writer import CANVAS_H, CANVAS_W
            from python.train.cam_strip import STRIP_ORDER

            props = metadata_dict(tuple(STRIP_ORDER), None, height=CANVAS_H, width=CANVAS_W)
            props["gvd_outputs_untrained"] = only
            assert stamp_onnx_metadata(str(path), props)
            hough = Tripwire()
            out = selector_for(path, hough).select(painted_frame(), strip=live_strip())
            assert hough.calls == 0 and out.source == ls.SOURCE_LEARNED, (only, out.source, out.fallback_reason)
            assert out.curbs_bev == [] and out.curbs_status == "curbs_untrained", (only, out.curbs_bev)
    print("curbs alone / curb_valid alone untrained: never read, learned lanes used OK")


def check_lanes_untrained_falls_back_loudly() -> None:
    """G2 + G4."""
    handler, lg = with_capture()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            # Only curbs trained: the lane outputs are random-init -> Hough, with the reason.
            path = Path(tmp) / "curbs_only.onnx"
            make_model(path, ("curbs", "lane_gt"))
            hough = Tripwire()
            sel = selector_for(path, hough)
            out = sel.select(painted_frame(), strip=live_strip())
            assert hough.calls == 1 and out.source == ls.SOURCE_FALLBACK, (hough.calls, out.source)
            assert out.fallback_reason == "lanes_untrained: lanes", out.fallback_reason
            assert out.curbs_bev == [] and out.curbs_status == "", (out.curbs_bev, out.curbs_status)
            warns = [r for r in handler.records if r.levelno >= logging.WARNING]
            assert len(warns) == 1 and "lanes_untrained: lanes" in warns[0].getMessage(), [r.getMessage() for r in handler.records]
            assert "Hough" in warns[0].getMessage(), warns[0].getMessage()
            # Same reason again: no log flood. Recovery + a new reason: check_fallback_warn_rate_limit.
            sel.select(painted_frame(), strip=live_strip())
            assert len([r for r in handler.records if r.levelno >= logging.WARNING]) == 1
        handler.records.clear()
        with tempfile.TemporaryDirectory() as tmp:
            # lane_valid output missing from the graph: bad_shape, Hough, logged.
            path = Path(tmp) / "no_lane_valid.onnx"
            make_model(path, stage7_heads(), drop=("lane_valid",))
            hough = Tripwire()
            out = selector_for(path, hough).select(painted_frame(), strip=live_strip())
            assert hough.calls == 1 and out.source == ls.SOURCE_FALLBACK and out.fallback_reason, out.fallback_reason
            warns = [r for r in handler.records if r.levelno >= logging.WARNING and "unusable" in r.getMessage()]
            assert len(warns) == 1 and out.fallback_reason in warns[0].getMessage(), [r.getMessage() for r in handler.records]
        handler.records.clear()
        # Model file missing: warned once at construction, Hough every tick.
        missing = ls.LearnedLaneSelector(str(Path(tempfile.gettempdir()) / "gvd_no_such_trainer2.onnx"), hough=Tripwire())
        warns = [r for r in handler.records if r.levelno >= logging.WARNING]
        assert len(warns) == 1 and "model_missing" in warns[0].getMessage(), [r.getMessage() for r in handler.records]
        out = missing.select(painted_frame(), strip=live_strip())
        assert out.source == ls.SOURCE_FALLBACK and out.fallback_reason.startswith("model_missing")
    finally:
        lg.removeHandler(handler)
    print("lanes untrained / lane output missing / model missing: Hough + WARNING with reason, once per change OK")


def check_fully_trained_unchanged() -> None:
    """G3: all heads trained; curbs are read exactly as on main."""
    from python.data.strip_writer import CANVAS_H, CANVAS_W
    from python.train.cam_strip import STRIP_ORDER, metadata_dict, stamp_onnx_metadata

    handler, lg = with_capture()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.onnx"
            make_model(path, None, garbage_curbs=False)
            assert stamp_onnx_metadata(str(path), metadata_dict(tuple(STRIP_ORDER), None, height=CANVAS_H, width=CANVAS_W))
            hough = Tripwire()
            sel = selector_for(path, hough)
            out = sel.select(painted_frame(), strip=live_strip())
            assert hough.calls == 0 and out.source == ls.SOURCE_LEARNED and out.fallback_reason == ""
            assert len(out.curbs_bev) == 1 and out.curbs_status == "", (out.curbs_bev, out.curbs_status)
            tel = out.telemetry()
            assert set(tel) == {"mode", "source", "fallback", "reason", "learned_conf", "paint_px", "paint_gated", "curbs_n"}, tel
            assert tel["curbs_n"] == 1 and tel["reason"] == "none", tel
            assert "curbs_untrained" not in sel.describe()
            # Fully trained but garbage curbs still refuse the frame, as on main.
            bad = Path(tmp) / "full_garbage.onnx"
            make_model(bad, None, garbage_curbs=True)
            assert stamp_onnx_metadata(str(bad), metadata_dict(tuple(STRIP_ORDER), None, height=CANVAS_H, width=CANVAS_W))
            hough2 = Tripwire()
            out2 = selector_for(bad, hough2).select(painted_frame(), strip=live_strip())
            assert out2.source == ls.SOURCE_FALLBACK and out2.fallback_reason == ls.REASON_OUT_OF_RANGE, out2.fallback_reason
        assert not [r for r in handler.records if "curbs_untrained" in r.getMessage()]
    finally:
        lg.removeHandler(handler)
    print("fully trained: curbs read, telemetry keys unchanged, garbage curbs still refuse OK")


def check_parse_ignores_untrained_curbs() -> None:
    """Pure parse: curbs_trained=False never reads or validates the curb arrays."""
    lanes = np.zeros((ls.N_LANES, ls.LANE_POINTS, 2))
    valid = np.zeros(ls.N_LANES)
    lanes[0] = np.asarray(_lane_poly(-1.75))
    valid[0] = 0.95
    outs = {"lanes": lanes, "lane_valid": valid}
    off = ls.parse_learned_lanes(outs, 0.9, curbs_trained=False)
    assert off.result is not None and off.reason == "" and off.curbs_bev == [], off
    on = ls.parse_learned_lanes(outs, 0.9)
    assert on.result is None and on.reason == ls.REASON_BAD_SHAPE, on  # default stays strict, as on main
    nan_curbs = dict(outs, curbs=np.full((ls.N_CURBS, ls.LANE_POINTS, 2), np.nan), curb_valid=np.full(ls.N_CURBS, 7.0))
    assert ls.parse_learned_lanes(nan_curbs, 0.9, curbs_trained=False).result is not None
    # Lanes are still validated with curbs off.
    bad = dict(outs, lane_valid=np.full(ls.N_LANES, 2.0))
    assert ls.parse_learned_lanes(bad, 0.9, curbs_trained=False).reason == ls.REASON_OUT_OF_RANGE
    print("parse_learned_lanes(curbs_trained=False): curbs ignored, lanes still validated, default strict OK")


def _valid_outs(lane_p: float = 0.95) -> dict:
    lanes = np.zeros((ls.N_LANES, ls.LANE_POINTS, 2))
    valid = np.zeros(ls.N_LANES)
    for i, x in enumerate((-1.75, 1.75)):
        lanes[i] = np.asarray(_lane_poly(x))
        valid[i] = lane_p
    return {"lanes": lanes, "lane_valid": valid}


class UntrainedOutputError(Exception):
    """Name must match SceneLaneRuntime's so _learned can skip untrained curbs."""


class FakeUntrainedCurbsRuntime:
    """Ready runtime whose curb outputs raise UntrainedOutputError (no ONNX)."""

    def __init__(self, *, lane_p: float = 0.95, head_conf: float = 0.95) -> None:
        self.ready = True
        self.path = "fake-untrained-curbs.onnx"
        self.untrained = ("curbs", "curb_valid")
        self.reason = ""
        self.lane_p = lane_p
        self.head_conf = head_conf

    def observe(self, strip, dt):
        return np.zeros((1,), dtype=np.float32), self.head_conf

    def output(self, name):
        if name in self.untrained:
            raise UntrainedOutputError(name)
        outs = _valid_outs(self.lane_p)
        if name == "lanes":
            return outs["lanes"]
        if name == "lane_valid":
            return outs["lane_valid"]
        raise AssertionError(name)


def check_fallback_warn_rate_limit() -> None:
    """WARNING on a new reason immediately; same reason only again after 5 s.

    Clock is monkeypatched (no sleeps). Also asserts: a recovery tick is silent,
    then a new reason logs again.
    """
    handler, lg = with_capture()
    clock = {"t": 1000.0}
    real_mono = ls.time.monotonic

    def warn_msgs() -> list:
        return [
            r.getMessage()
            for r in handler.records
            if r.levelno >= logging.WARNING and "unusable" in r.getMessage()
        ]

    try:
        ls.time.monotonic = lambda: clock["t"]
        sel = ls.LearnedLaneSelector(
            str(Path(tempfile.gettempdir()) / "gvd_no_such_rate_limit.onnx"),
            hough=Tripwire(),
        )
        handler.records.clear()  # drop the ctor model_missing WARNING

        sel._warn_fallback("reason_A")
        sel._warn_fallback("reason_A")
        assert len(warn_msgs()) == 1 and "reason_A" in warn_msgs()[0], warn_msgs()

        # New reason immediately, no clock advance (kills M5b).
        sel._warn_fallback("reason_B")
        assert len(warn_msgs()) == 2 and "reason_B" in warn_msgs()[1], warn_msgs()

        # A recovery then a new reason logs again (same selector, through select).
        handler.records.clear()
        sel._warned_reason = "reason_A"
        sel._warned_at = clock["t"]
        recovered = ls.parse_learned_lanes(_valid_outs(), 0.9, curbs_trained=False)
        assert recovered.result is not None and recovered.reason == "", recovered
        new_fail = ls.LearnedParse(None, reason="reason_C", curbs_status=ls.STATUS_CURBS_UNTRAINED)
        seq = [recovered, new_fail]

        def next_learned(*_a, **_k):
            return seq.pop(0)

        sel._learned = next_learned  # type: ignore[method-assign]
        dummy = np.zeros((16, 16, 3), dtype=np.uint8)
        ok = sel.select(painted_frame(), strip=dummy)
        assert ok.source == ls.SOURCE_LEARNED and not ok.fallback, ok.telemetry()
        assert warn_msgs() == [], warn_msgs()
        nxt = sel.select(painted_frame(), strip=dummy)
        assert nxt.source == ls.SOURCE_FALLBACK and nxt.fallback_reason == "reason_C", nxt.telemetry()
        assert len(warn_msgs()) == 1 and "reason_C" in warn_msgs()[0], warn_msgs()

        # Same reason, clock + FALLBACK_WARN_EVERY_S: second WARNING (kills M5).
        n = len(warn_msgs())
        sel._warn_fallback("reason_C")
        assert len(warn_msgs()) == n, warn_msgs()
        clock["t"] += ls.FALLBACK_WARN_EVERY_S
        sel._warn_fallback("reason_C")
        assert len(warn_msgs()) == n + 1 and "reason_C" in warn_msgs()[-1], warn_msgs()
        clock["t"] += ls.FALLBACK_WARN_EVERY_S - 1e-9
        sel._warn_fallback("reason_C")
        assert len(warn_msgs()) == n + 1, warn_msgs()
    finally:
        ls.time.monotonic = real_mono
        lg.removeHandler(handler)
    print("fallback WARNING: A,A->1; A then B immediately->2; +5s same reason->2; recovery then new reason logs again OK")


def check_lane_head_log_carries_curbs_status() -> None:
    """[GVD] lane head: line and change key carry curbs=curbs_untrained (M8/M8b)."""
    lines: list[str] = []

    def rec(*a, **_k):
        lines.append(" ".join(str(x) for x in a))

    base = {"source": "learned", "reason": "none", "paint_gated": False, "learned_conf": 0.9}
    seen = ls.log_lane_head_change(None, dict(base), print_fn=rec)
    assert len(lines) == 1 and lines[0].startswith("[GVD] lane head:"), lines
    assert "curbs=" not in lines[0], lines[0]
    # Only the curbs field changes: must re-print, and the line must carry the status.
    seen = ls.log_lane_head_change(seen, dict(base, curbs="curbs_untrained"), print_fn=rec)
    assert len(lines) == 2, lines
    assert " curbs=curbs_untrained" in lines[1], lines[1]
    seen = ls.log_lane_head_change(seen, dict(base, curbs="curbs_untrained"), print_fn=rec)
    assert len(lines) == 2, lines
    seen = ls.log_lane_head_change(seen, dict(base, curbs="other"), print_fn=rec)
    assert len(lines) == 3 and " curbs=other" in lines[2], lines
    print("[GVD] lane head: change key carries curbs; line prints curbs=curbs_untrained OK")


def check_curbs_status_survives_low_conf_fallback() -> None:
    """low_conf return keeps curbs_status; fallback tick telemetry has curbs= (M13)."""
    parsed = ls.parse_learned_lanes(_valid_outs(0.3), curbs_trained=False)
    assert parsed.reason == ls.REASON_LOW_CONF and parsed.result is None, parsed
    assert parsed.curbs_status == ls.STATUS_CURBS_UNTRAINED, parsed
    parsed_h = ls.parse_learned_lanes(_valid_outs(0.95), 0.2, curbs_trained=False)
    assert parsed_h.reason == ls.REASON_LOW_CONF, parsed_h
    assert parsed_h.curbs_status == ls.STATUS_CURBS_UNTRAINED, parsed_h

    sel = ls.LearnedLaneSelector(
        "fake.onnx",
        runtime_factory=lambda _p: FakeUntrainedCurbsRuntime(lane_p=0.3),
        hough=Tripwire(),
    )
    assert sel.ready and sel.curbs_untrained
    out = sel.select(painted_frame(), strip=np.zeros((16, 16, 3), dtype=np.uint8))
    assert out.source == ls.SOURCE_FALLBACK and out.fallback_reason == ls.REASON_LOW_CONF, out.telemetry()
    assert out.curbs_status == ls.STATUS_CURBS_UNTRAINED, out
    tel = out.telemetry()
    assert tel.get("curbs") == "curbs_untrained" and tel["reason"] == ls.REASON_LOW_CONF, tel
    print("low_conf fallback tick keeps curbs_status / telemetry curbs=curbs_untrained OK")


def main() -> None:
    check_fallback_warn_rate_limit()
    check_lane_head_log_carries_curbs_status()
    check_curbs_status_survives_low_conf_fallback()
    if not _onnx_ready():
        skip_check("learned_lanes_untrained_curbs", "onnx / onnxruntime not installed")
        print("test_learned_lanes_untrained_curbs: SKIPPED (onnx/onnxruntime missing)")
        return
    check_marked_untrained_like_trainer2()
    check_parse_ignores_untrained_curbs()
    check_lanes_used_when_only_curbs_untrained()
    check_each_curb_output_alone_untrained()
    check_lanes_untrained_falls_back_loudly()
    check_fully_trained_unchanged()
    print("test_learned_lanes_untrained_curbs: OK")


if __name__ == "__main__":
    main()
