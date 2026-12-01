"""Monospace nerd overlay (toggle V). Tabs: LIVE / DRIVE / VIZ / MODEL / CAMS / keys."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from python.perception.road_model import suppress_lane_fan
from python.planning.path_predictor import path_length_m
from python.runtime.debug_opts import CAMS_DROP_HZ, DEBUG_ROWS, MODEL_ROWS, NERD_TABS, VIZ_ROWS, DebugOpts
from python.sensors.cameras import CAM_IDS
from python.viz.debug_draw import (
    CAMS_PREVIEW_COLS,
    CAMS_PREVIEW_DIM,
    CAMS_PREVIEW_ROWS,
    CAMS_PREVIEW_SLOTS,
    cam_slot_live,
    draw_cam_tiles,
)

BG = (16, 13, 12)
FG = (212, 204, 200)
ICE = (212, 196, 158)
DIM = (120, 120, 120)
# Hover sits on top of a drawn tab or row. Warm enough to read on the dark
# panel and on the ice selected tab.
HOVER_TINT = (48, 72, 110)
HOVER_EDGE = (190, 220, 255)

# Second-screen nerd type. OpenCV simplex at ~0.36 was unreadable at cabin distance.
NERD_WIDTH = 560
FONT = cv2.FONT_HERSHEY_SIMPLEX
FS_TITLE = 0.92
FS_TAB = 0.70
FS_BODY = 0.72
FS_DIM = 0.60
TH = 2
ROW_H = 32
TAB_H = 36
PAD_X = 16
# Shipped MODEL-tab detector ids that must fit the value column. VAL_COL_W is
# derived from their measured width after _text_size is defined.
SHIPPED_DETECTOR_IDS = ("yolox-nano-onnx",)
# DRIVE tab pedal history. Newest sample is the right edge. Path length uses a 40 m full scale.
PEDAL_TRACE_N = 60
PEDAL_GRAPH_H = 168
PATH_LENGTH_SCALE_M = 40.0
THR_COLOR = (212, 196, 158)       # actual throttle, 0–1
THR_PRED_COLOR = (40, 180, 230)   # predicted throttle = path length, meters
BRK_COLOR = (70, 70, 220)         # actual brake, 0–1
BRK_PRED_COLOR = (160, 120, 230)  # planner brake, 0–1


def scene_note(s: dict[str, Any]) -> str:
    """Honest lane/edge/sign tally for the OpenCV stage (and the nerd row)."""
    det = pred = stub = 0
    hide_fan = suppress_lane_fan(s)
    for ln in s.get("lanes_ext") or s.get("lanes") or []:
        if not isinstance(ln, dict):
            det += 1
            continue
        kind = str(ln.get("kind") or "detected")
        if hide_fan and kind == "predicted":
            continue
        if kind == "detected":
            det += 1
        elif kind == "stub":
            stub += 1
        else:
            pred += 1
    bits: list[str] = []
    if det or pred or stub:
        parts = []
        if det:
            parts.append(f"{det} seen")
        if pred:
            parts.append(f"{pred} pred")
        if stub:
            parts.append(f"{stub} stub")
        bits.append("lanes " + "+".join(parts))
    else:
        bits.append("no lane paint")
    edges = s.get("road_edges") or s.get("edges") or []
    if edges:
        only_pred = all(
            (not isinstance(e, dict)) or str(e.get("kind") or "predicted") != "detected"
            for e in edges
        )
        bits.append("edges pred" if only_pred else "edges")
    signs = poles = 0
    for item in s.get("signs") or []:
        if str(item.get("cls") or item.get("class") or "") == "pole":
            poles += 1
        else:
            signs += 1
    if signs:
        bits.append(f"{signs} sign" + ("" if signs == 1 else "s"))
    if poles:
        bits.append(f"{poles} pole" + ("" if poles == 1 else "s"))
    return " · ".join(bits)


def _text_size(text: str, scale: float, thick: int = TH) -> tuple[int, int]:
    (tw, th), _ = cv2.getTextSize(text or " ", FONT, scale, thick)
    return int(tw), int(th)


# Pad 16 px past the longest shipped id so an OpenCV bump cannot silently clip it.
# scripts/test_gvd_viz_stage.py keeps `<= VAL_COL_W - 4` (not loosened).
VAL_COL_W = max(_text_size(i, FS_BODY, TH)[0] for i in SHIPPED_DETECTOR_IDS) + 16


def _fit(text: str, max_w: int, scale: float, thick: int = TH) -> str:
    s = str(text or "")
    while s and _text_size(s, scale, thick)[0] > max_w:
        s = s[:-1]
    return s


def _put(img: np.ndarray, text: str, xy: tuple[int, int], scale: float, color, thick: int = TH) -> None:
    cv2.putText(img, text, xy, FONT, scale, color, thick, cv2.LINE_AA)


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _unit(value: Any) -> float:
    return max(0.0, min(1.0, _finite(value, 0.0)))


def pedal_sample(state: dict[str, Any] | None) -> dict[str, float]:
    """One DRIVE-tab sample.

    Actual throttle and brake are the positions commanded this tick (`ego`).
    Predicted throttle is the planned route length in meters, not a pedal guess.
    Predicted brake is the brake the path follower would send, in 0–1.
    Missing series are zeros.
    """
    state = state if isinstance(state, dict) else {}
    ego = state.get("ego") if isinstance(state.get("ego"), dict) else {}
    planner = state.get("planner") if isinstance(state.get("planner"), dict) else {}
    if "path_length_m" in planner:
        length = max(0.0, _finite(planner.get("path_length_m"), 0.0))
    else:
        length = path_length_m(state.get("path_ego"))
    return {
        "thr": _unit(ego.get("throttle")),
        "thr_pred_m": length,
        "brk": _unit(ego.get("brake")),
        "brk_pred": _unit(planner.get("pred_brake")),
    }


def _note_pedal_sample(ui: Any, sample: dict[str, float]) -> list[dict[str, float]]:
    if ui is None:
        return [sample]
    hist = getattr(ui, "pedal_trace", None)
    if not isinstance(hist, list):
        hist = []
        try:
            ui.pedal_trace = hist
        except Exception:
            return [sample]
    hist.append(dict(sample))
    if len(hist) > PEDAL_TRACE_N:
        del hist[: len(hist) - PEDAL_TRACE_N]
    return hist


def _spark(
    img: np.ndarray,
    samples: list[dict[str, float]],
    key: str,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    ymax: float,
) -> None:
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0 or ymax <= 0.0 or not samples:
        return
    pts = []
    last = max(1, len(samples) - 1)
    for i, sample in enumerate(samples):
        frac_x = i / last
        val = max(0.0, _finite(sample.get(key), 0.0))
        frac_y = max(0.0, min(1.0, val / ymax))
        pts.append((int(x0 + frac_x * (x1 - x0)), int(y1 - frac_y * (y1 - y0))))
    arr = np.array(pts, dtype=np.int32)
    if len(pts) == 1:
        cv2.circle(img, pts[0], 3, color, -1, cv2.LINE_AA)
    else:
        cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)


def _draw_pedal_graph(img: np.ndarray, samples: list[dict[str, float]], h: int, w: int) -> None:
    """Throttle actual vs path length, and brake actual vs planner brake, on the DRIVE tab."""
    hint_top = h - 16 - ROW_H
    bottom = hint_top - 8
    top = bottom - PEDAL_GRAPH_H
    if top < 40:
        return
    left, right = PAD_X, w - PAD_X
    cv2.rectangle(img, (left, top), (right, bottom), (28, 24, 22), -1)
    cv2.rectangle(img, (left, top), (right, bottom), (70, 64, 58), 1)
    mid = top + (bottom - top) // 2
    cv2.line(img, (left + 8, mid), (right - 8, mid), (48, 42, 38), 1)
    latest = samples[-1] if samples else pedal_sample({})
    length_scale = PATH_LENGTH_SCALE_M
    for sample in samples:
        length_scale = max(length_scale, _finite(sample.get("thr_pred_m"), 0.0))
    _put(
        img,
        _fit(
            f"thr {latest['thr']:.2f}   pred {latest['thr_pred_m']:.1f} m path",
            right - left - 12,
            FS_DIM,
        ),
        (left + 8, top + 18),
        FS_DIM,
        FG,
    )
    thr_box = (left + 8, top + 26, right - 8, mid - 6)
    _spark(img, samples, "thr", thr_box, THR_COLOR, 1.0)
    _spark(img, samples, "thr_pred_m", thr_box, THR_PRED_COLOR, length_scale)
    _put(
        img,
        _fit(
            f"brk {latest['brk']:.2f}   pred {latest['brk_pred']:.2f}",
            right - left - 12,
            FS_DIM,
        ),
        (left + 8, mid + 18),
        FS_DIM,
        FG,
    )
    brk_box = (left + 8, mid + 26, right - 8, bottom - 8)
    _spark(img, samples, "brk", brk_box, BRK_COLOR, 1.0)
    _spark(img, samples, "brk_pred", brk_box, BRK_PRED_COLOR, 1.0)


def render_panel(
    state: dict[str, Any],
    h: int = 720,
    w: int = NERD_WIDTH,
    show_help: bool = False,
    ui: Any = None,
    cam_frames: dict[str, Any] | None = None,
) -> np.ndarray:
    img = np.full((h, w, 3), BG, dtype=np.uint8)
    tab = "keys" if show_help else "live"
    opts = DebugOpts()
    sel = 0
    viz_sel = 0
    model_sel = 0
    hits: list[dict[str, Any]] = []
    if ui is not None:
        tab = str(getattr(ui, "nerd_tab", None) or tab)
        if getattr(ui, "show_help", False) and tab == "live":
            tab = "keys"
        opts = getattr(ui, "debug", None) or opts
        sel = int(getattr(ui, "debug_sel", 0) or 0)
        viz_sel = int(getattr(ui, "viz_sel", 0) or 0)
        model_sel = int(getattr(ui, "model_sel", 0) or 0)
        if getattr(ui, "nerd_width", 0):
            w = int(ui.nerd_width)
            if img.shape[1] != w:
                img = np.full((h, w, 3), BG, dtype=np.uint8)
    y = 34
    _put(img, "GVD  ·  VISION", (PAD_X, y), FS_TITLE, ICE)
    y = _draw_tabs(img, tab, w, y + 14, hits)
    try:
        trace = _note_pedal_sample(ui, pedal_sample(state))
    except Exception:
        trace = [{"thr": 0.0, "thr_pred_m": 0.0, "brk": 0.0, "brk_pred": 0.0}]
    live_limit = h - 28 - ROW_H
    record_top = h - 16 - ROW_H - (ROW_H * 4)
    if tab == "keys":
        lines = _help_lines()
        y += 10
        for line in lines:
            col = DIM if line.startswith(" ") or line.startswith("keys") else FG
            _put(img, _fit(line, w - PAD_X * 2, FS_BODY), (PAD_X, y), FS_BODY, col)
            y += ROW_H
            if y > live_limit:
                break
    elif tab == "drive":
        y = _draw_knob_tab(
            img, opts, sel, y + 8, h, w, hits, DEBUG_ROWS,
            intro="wires into live gates / actuators / AEB",
            extra_foot=PEDAL_GRAPH_H + ROW_H,
        )
        try:
            _draw_pedal_graph(img, trace, h, w)
        except Exception:
            # A bad sample must not take down the supervisor frame.
            pass
    elif tab == "viz":
        y = _draw_knob_tab(
            img, opts, viz_sel, y + 8, h, w, hits, VIZ_ROWS,
            intro="stage layers — occupancy is from tracks, not a net",
        )
    elif tab == "model":
        y = _draw_knob_tab(
            img, opts, model_sel, y + 8, h, w, hits, MODEL_ROWS,
            intro="YOLOX-Nano / E2E in models/; lanes stay Hough",
        )
    elif tab == "cams":
        y = _draw_cams_tab(img, state, y + 8, h, w, hits, cam_frames=cam_frames)
    elif tab == "auto":
        _draw_auto_tab(img, ui, y + 8, h, w, hits)
    else:
        y += 10
        for line in _lines(state):
            col = DIM if line.startswith(" ") else FG
            _put(img, _fit(line, w - PAD_X * 2, FS_BODY), (PAD_X, y), FS_BODY, col)
            y += ROW_H
            if y > record_top - 4:
                break
        _draw_record_block(img, ui, h, w, hits)
    _put(img, _fit("D drive  G viz  M model  A cams  U auto  [ ] tab", w - 24, FS_DIM), (12, h - 16), FS_DIM, DIM)
    if ui is not None:
        ui.nerd_hits = hits
        ui.nerd_tab = tab
        paint_hover(img, hits, getattr(ui, "hover", None))
    return img


def tab_layout(w: int, y: int = 0, labels: Any = None) -> list[tuple[str, str, tuple[int, int, int, int]]]:
    """Nerd tab boxes, wrapped so every rect stays inside ``w``.

    OpenCV Hershey ``getTextSize`` can differ by a couple of pixels across
    builds of the same version, so a single-row sum is not portable. The
    drawer already wraps when a tab would pass the right edge; this helper
    is that layout, shared with the test.
    """
    labels = tuple(labels) if labels is not None else NERD_TABS
    x, row_y = 12, int(y)
    last_bottom = int(y) + TAB_H
    out: list[tuple[str, str, tuple[int, int, int, int]]] = []
    for tid, label in labels:
        tw, _th = _text_size(label, FS_TAB)
        box_w = tw + 18
        if x + box_w > w - 8 and x > 12:
            x = 12
            row_y = last_bottom + 6
        rect = (x, row_y, x + box_w, row_y + TAB_H)
        out.append((str(tid), str(label), rect))
        x += tw + 26
        last_bottom = row_y + TAB_H
    return out


def _draw_tabs(
    img: np.ndarray, tab: str, w: int, y: int, hits: list[dict[str, Any]]
) -> int:
    last_bottom = y + TAB_H
    for tid, label, rect in tab_layout(w, y):
        on = tid == tab
        bg = ICE if on else (40, 36, 34)
        fg = (16, 13, 12) if on else FG
        cv2.rectangle(img, (rect[0], rect[1]), (rect[2], rect[3]), bg, -1)
        _put(img, label, (rect[0] + 8, rect[3] - 10), FS_TAB, fg)
        hits.append({"kind": "tab", "id": tid, "rect": rect})
        last_bottom = rect[3]
    return last_bottom + 8


def _cams_dropped(state: dict[str, Any]) -> bool:
    try:
        hz = float(state.get("loop_hz") or 0.0)
    except (TypeError, ValueError):
        return False
    return hz > 0 and hz < CAMS_DROP_HZ


def _draw_cams_tab(
    img: np.ndarray,
    state: dict[str, Any],
    y0: int,
    h: int,
    w: int,
    hits: list[dict[str, Any]],
    cam_frames: dict[str, Any] | None = None,
) -> int:
    """Nerd CAMS body: 3×3, empty center, eight feeds. Missing slots stay labelled."""
    y = y0
    dropped = _cams_dropped(state)
    intro = (
        f"grid dropped (loop < {CAMS_DROP_HZ:.0f} Hz) -- slots stay labelled"
        if dropped
        else "3x3 -- empty center; missed camera is an empty labelled slot"
    )
    _put(img, _fit(intro, w - PAD_X * 2, FS_DIM), (PAD_X, y), FS_DIM, DIM)
    y += ROW_H
    health = state.get("cam_health") if isinstance(state.get("cam_health"), dict) else {}
    foot = ROW_H * 2 + 8
    grid_h = max(72, h - y - foot)
    n = draw_cam_tiles(
        img,
        cam_frames,
        health,
        x0=PAD_X,
        y0=y,
        width=max(8, w - PAD_X * 2),
        height=grid_h,
        cols=CAMS_PREVIEW_COLS,
        rows=CAMS_PREVIEW_ROWS,
        ids=CAMS_PREVIEW_SLOTS,
        dropped=dropped,
        dim=CAMS_PREVIEW_DIM,
    )
    hits.append({"kind": "cams_grid", "n": n, "rect": (PAD_X, y, w - PAD_X, y + grid_h)})
    ok_n = sum(1 for cid in CAM_IDS if cam_slot_live(cam_frames, health, cid))
    miss_n = len(CAM_IDS) - ok_n
    if dropped:
        foot_txt = f"{ok_n}/8 health  blit dropped (<{CAMS_DROP_HZ:.0f} Hz)"
    else:
        foot_txt = f"{ok_n}/8 ok  {miss_n} missing"
    _put(img, _fit(foot_txt, w - PAD_X * 2, FS_DIM), (PAD_X, h - 16 - ROW_H), FS_DIM, DIM)
    return y + grid_h


def _draw_knob_tab(
    img: np.ndarray,
    opts: DebugOpts,
    sel: int,
    y0: int,
    h: int,
    w: int,
    hits: list[dict[str, Any]],
    rows: tuple,
    *,
    intro: str,
    extra_foot: int = 0,
) -> int:
    y = y0
    _put(img, _fit(intro, w - PAD_X * 2, FS_DIM), (PAD_X, y), FS_DIM, DIM)
    y += ROW_H
    n_ctrl = sum(1 for r in rows if r.get("kind") != "header")
    sel_i = (sel % n_ctrl) if n_ctrl else 0
    foot_reserve = ROW_H * 2 + 8 + max(0, int(extra_foot))
    max_lines = max(1, (h - y - foot_reserve) // ROW_H)
    lines_before = 0
    ctrl = 0
    for row in rows:
        if row.get("kind") == "header":
            lines_before += 1
            continue
        if ctrl == sel_i:
            break
        lines_before += 1
        ctrl += 1
    skip = max(0, lines_before - max_lines + 2)

    plus_box = 26
    minus_box = 26
    val_col = VAL_COL_W
    plus = (w - 14 - plus_box, 0, w - 12, 0)
    val_x = plus[0] - 8 - val_col
    minus_x0 = val_x - minus_box - 8
    label_max = max(40, minus_x0 - PAD_X - 8)

    vis_i = 0
    ctrl_i = 0
    for row in rows:
        kind = row.get("kind")
        is_header = kind == "header"
        if vis_i < skip:
            vis_i += 1
            if not is_header:
                ctrl_i += 1
            continue
        if y > h - foot_reserve:
            break
        if is_header:
            _put(img, _fit(str(row.get("label") or ""), w - PAD_X * 2, FS_BODY), (PAD_X, y), FS_BODY, ICE)
            y += ROW_H
            vis_i += 1
            continue
        chosen = ctrl_i == sel_i
        top, bot = y - ROW_H + 10, y + 8
        if chosen:
            cv2.rectangle(img, (10, top), (w - 10, bot), (42, 36, 32), -1)
        label = str(row.get("label") or row.get("id"))
        val = opts.format_value(row)
        col = ICE if chosen else FG
        _put(img, _fit(label, label_max, FS_BODY), (PAD_X, y), FS_BODY, col)
        minus = (minus_x0, top, minus_x0 + minus_box, bot)
        plus = (w - 14 - plus_box, top, w - 12, bot)
        val_rect = (val_x, top, plus[0] - 4, bot)
        row_rect = (10, top, w - 10, bot)
        _put(img, "-", (minus[0] + 6, y), FS_BODY, DIM)
        _put(img, _fit(val, val_col - 4, FS_BODY), (val_x, y), FS_BODY, col)
        _put(img, "+", (plus[0] + 4, y), FS_BODY, DIM)
        hits.append({"kind": "row", "i": ctrl_i, "part": "row", "rect": row_rect})
        hits.append({"kind": "row", "i": ctrl_i, "part": "minus", "rect": minus})
        hits.append({"kind": "row", "i": ctrl_i, "part": "value", "rect": val_rect})
        hits.append({"kind": "row", "i": ctrl_i, "part": "plus", "rect": plus})
        y += ROW_H
        vis_i += 1
        ctrl_i += 1
    hint_y = h - 16 - ROW_H
    _put(
        img,
        _fit("j/k select  h/l nudge  Enter toggle", w - PAD_X * 2, FS_DIM),
        (PAD_X, hint_y),
        FS_DIM,
        DIM,
    )
    return y


def hit_test(hits: list[dict[str, Any]] | None, x: int, y: int) -> dict[str, Any] | None:
    for item in reversed(hits or []):
        rect = item.get("rect") or (0, 0, 0, 0)
        if rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
            return item
    return None


def image_point_from_window_mouse(
    x: int,
    y: int,
    *,
    image_wh: tuple[int, int],
    window_rect: tuple[int, int, int, int] | None,
) -> tuple[int, int]:
    """Image pixel under the pointer, including after the window is resized.

    Highgui WINDOW_NORMAL already turns a client point into image pixels.
    Win32 multiplies by bitmap/client. Qt divides by the viewport ratio.
    That scale is what follows the resized window.

    ``window_rect`` is ``getWindowImageRect``: on Win32 the origin is the
    client position on the screen, and width/height are the resized client,
    not the image. Scaling the callback point by image/client a second time
    walks the hit off the item. The callback point is already the pixel.
    """
    img_w, img_h = int(image_wh[0]), int(image_wh[1])
    if img_w < 1 or img_h < 1:
        return int(x), int(y)
    if window_rect is not None:
        client_w, client_h = int(window_rect[2]), int(window_rect[3])
        if client_w < 1 or client_h < 1:
            return int(x), int(y)
    return int(x), int(y)


def _hover_matches(item: dict[str, Any], hover: dict[str, Any]) -> bool:
    if str(item.get("kind") or "") != str(hover.get("kind") or ""):
        return False
    kind = str(item.get("kind") or "")
    if kind == "tab":
        return str(item.get("id") or "") == str(hover.get("id") or "")
    if kind == "row":
        return int(item.get("i") or 0) == int(hover.get("i") or 0) and str(item.get("part") or "") == str(
            hover.get("part") or ""
        )
    if kind in ("record", "auto"):
        return str(item.get("id") or "") == str(hover.get("id") or "")
    return False


def _tint_rect(img: np.ndarray, rect: tuple[int, int, int, int], color: tuple[int, int, int], alpha: float) -> None:
    h, w = img.shape[:2]
    x0 = max(0, min(w, int(rect[0])))
    y0 = max(0, min(h, int(rect[1])))
    x1 = max(0, min(w, int(rect[2])))
    y1 = max(0, min(h, int(rect[3])))
    if x1 <= x0 or y1 <= y0:
        return
    roi = img[y0:y1, x0:x1]
    tint = np.empty_like(roi)
    tint[:] = color
    cv2.addWeighted(tint, float(alpha), roi, 1.0 - float(alpha), 0.0, roi)


def paint_hover(img: np.ndarray, hits: list[dict[str, Any]] | None, hover: dict[str, Any] | None) -> None:
    """Tint the tab or row under the pointer. Drawn on the nerd panel."""
    if not isinstance(hover, dict) or not hits:
        return
    kind = str(hover.get("kind") or "")
    if kind == "tab":
        item = next((h for h in hits if _hover_matches(h, hover)), None)
        if item is None:
            return
        rect = item.get("rect")
        if not rect:
            return
        _tint_rect(img, rect, HOVER_TINT, 0.28)
        cv2.rectangle(img, (int(rect[0]), int(rect[1])), (int(rect[2]), int(rect[3])), HOVER_EDGE, 2)
        return
    if kind in ("record", "auto"):
        item = next((h for h in hits if _hover_matches(h, hover)), None)
        if item is None or not item.get("rect"):
            return
        rect = item["rect"]
        _tint_rect(img, rect, HOVER_TINT, 0.35)
        cv2.rectangle(img, (int(rect[0]), int(rect[1])), (int(rect[2]), int(rect[3])), HOVER_EDGE, 2)
        return
    if kind != "row":
        return
    row = next(
        (
            h
            for h in hits
            if h.get("kind") == "row" and int(h.get("i") or 0) == int(hover.get("i") or 0) and h.get("part") == "row"
        ),
        None,
    )
    if row is None or not row.get("rect"):
        return
    rect = row["rect"]
    _tint_rect(img, rect, HOVER_TINT, 0.42)
    cv2.rectangle(img, (int(rect[0]), int(rect[1])), (int(rect[2]), int(rect[3])), HOVER_EDGE, 2)
    part = str(hover.get("part") or "row")
    if part == "row":
        return
    button = next((h for h in hits if _hover_matches(h, hover)), None)
    if button is None or not button.get("rect"):
        return
    b = button["rect"]
    _tint_rect(img, b, HOVER_TINT, 0.55)
    cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), HOVER_EDGE, 2)


def _help_lines() -> list[str]:
    return [
        "keys:",
        "  V  toggle this nerd panel",
        "  D  DRIVE tab (gates / actuators / AEB)",
        "  G  VIZ tab (overlay layers)",
        "  M  MODEL tab (detector / e2e nets)",
        "  A  CAMS tab (3x3, empty center; missing stays labelled)",
        "  [ ] cycle LIVE / DRIVE / VIZ / MODEL / CAMS / KEYS",
        "  j/k  select row   h/l nudge",
        "  Enter / click  toggle",
        "  0  clean cabin (stage only)",
        "  1  occupancy (from tracks)",
        "  2  detector boxes in PIP",
        "  3  lane polynomials",
        "  4  camera FOV wedges",
        "  5  planner cost samples",
        "  T  toggle BEV debug / chase 3/4 bird",
        "  C  manual clip",
        "  R  review capture (lanes, path, steer, engage, cameras)",
        "  LIVE  Start recording / Stop recording (engage leaves it running)",
        "  Free up space deletes that folder's strips only after Confirm",
        "  q  quit",
        "",
        "R writes Documents/GVD/review/<stamp>/tick_NNNNNN.json",
        "and tick_NNNNNN_<camera>.jpg. It does not stop BeamNG.tech.",
        "",
        "CAMS / camera strip drop the blit under 8 Hz (tiles stay labelled).",
        "DRIVE writes the command this tick.",
        "force engage is debug-only. Sim toy.",
    ]


REC_ON = (50, 180, 60)
REC_OFF = (50, 50, 190)


def _record_button(
    img: np.ndarray,
    label: str,
    x: int,
    y: int,
    hits: list[dict[str, Any]],
    ident: str,
    *,
    on: bool,
) -> int:
    tw, _th = _text_size(label, FS_DIM)
    rect = (x, y - 18, x + tw + 16, y + 6)
    bg = ICE if on else (42, 38, 36)
    fg = (16, 13, 12) if on else FG
    cv2.rectangle(img, (rect[0], rect[1]), (rect[2], rect[3]), bg, -1)
    _put(img, label, (x + 8, y), FS_DIM, fg)
    hits.append({"kind": "record", "id": ident, "rect": rect})
    return rect[2] + 8


def _auto_button(
    img: np.ndarray,
    label: str,
    x: int,
    y: int,
    hits: list[dict[str, Any]],
    ident: str,
    *,
    on: bool,
) -> int:
    tw, _th = _text_size(label, FS_DIM)
    rect = (x, y - 18, x + tw + 16, y + 6)
    bg = ICE if on else (42, 38, 36)
    fg = (16, 13, 12) if on else FG
    cv2.rectangle(img, (rect[0], rect[1]), (rect[2], rect[3]), bg, -1)
    _put(img, label, (x + 8, y), FS_DIM, fg)
    hits.append({"kind": "auto", "id": ident, "rect": rect})
    return rect[2] + 8


def _draw_auto_tab(
    img: np.ndarray,
    ui: Any,
    y: int,
    h: int,
    w: int,
    hits: list[dict[str, Any]],
) -> None:
    """Automatic Mode. Start and Stop drive the same raw collector as the CLI."""
    session = getattr(ui, "auto", None) if ui is not None else None
    opts = getattr(session, "options", None)
    running = bool(session.running()) if session is not None and hasattr(session, "running") else False
    _put(img, "AUTOMATIC MODE", (PAD_X, y), FS_BODY, ICE)
    y += ROW_H
    _put(img, _fit("BeamNG AI  driver=beamng_ai  E: data disk", w - PAD_X * 2, FS_DIM), (PAD_X, y), FS_DIM, DIM)
    y += ROW_H + 4
    x = _auto_button(img, "Start", PAD_X, y, hits, "start", on=running)
    _auto_button(img, "Stop", x, y, hits, "stop", on=not running)
    y += ROW_H
    map_name = str(getattr(opts, "map_name", "") or "current")
    route = str(getattr(opts, "route", "span") or "span")
    speed = f"{float(getattr(opts, 'speed_min', 8)):.0f}-{float(getattr(opts, 'speed_max', 17)):.0f}"
    if bool(getattr(opts, "until_disk", False)):
        duration = "until disk"
    else:
        duration = f"{float(getattr(opts, 'minutes', 45)):.0f} min"
    cams = str(getattr(opts, "cameras", "") or "all")
    traffic = "on" if bool(getattr(opts, "traffic", False)) else "off"
    weather = str(getattr(opts, "weather", "") or "sky")
    tod = str(getattr(opts, "time_of_day", "") or "sky")
    excursion = "on" if bool(getattr(opts, "excursions", True)) else "off"
    raw_maps = str(getattr(opts, "maps", "") or "")
    parts = [part for part in raw_maps.split(",") if part.strip()]
    maps = "current" if not parts else (parts[0] if len(parts) == 1 else f"{len(parts)} maps")
    rows = (
        ("map", f"map {map_name}"),
        ("maps", f"maps {maps}"),
        ("route", f"route {route}"),
        ("excursion", f"excursion {excursion}"),
        ("speed+", f"speed {speed} m/s"),
        ("disk", f"time {duration}"),
        ("cameras", f"cameras {cams}"),
        ("traffic", f"traffic {traffic}"),
        ("weather", f"weather {weather}"),
        ("time", f"time of day {tod}"),
    )
    for ident, label in rows:
        if y > h - ROW_H * 6:
            break
        _auto_button(img, label, PAD_X, y, hits, ident, on=False)
        y += ROW_H
    lines: list[str] = []
    if session is not None and hasattr(session, "status_lines"):
        try:
            lines = list(session.status_lines())
        except Exception:
            lines = ["error status unreadable"]
    else:
        lines = ["Automatic Mode  stopped", "driver=beamng_ai", "error none"]
    for line in lines:
        if y > h - 28:
            break
        _put(img, _fit(line, w - PAD_X * 2, FS_DIM), (PAD_X, y), FS_DIM, FG)
        y += ROW_H - 6


def _draw_record_block(
    img: np.ndarray,
    ui: Any,
    h: int,
    w: int,
    hits: list[dict[str, Any]],
) -> None:
    """LIVE strip recorder. Start and Stop are separate from Free up space."""
    rec = getattr(ui, "record", None) if ui is not None else None
    recording = bool(getattr(rec, "recording", False))
    armed = bool(getattr(rec, "free_space_armed", False))
    dest = str(getattr(rec, "destination", "") or "")
    if rec is not None and hasattr(rec, "status_text"):
        status = str(rec.status_text())
    else:
        status = "recording on" if recording else "recording off"
    if armed:
        status = status + "  confirm to delete"
    y = h - 16 - ROW_H - (ROW_H * 4) + 22
    mark = (PAD_X, y - 16, PAD_X + 18, y + 2)
    cv2.rectangle(img, (mark[0], mark[1]), (mark[2], mark[3]), REC_ON if recording else REC_OFF, -1)
    hits.append({"kind": "record", "id": "status", "rect": mark})
    _put(img, _fit(status, w - PAD_X * 2 - 28, FS_BODY), (PAD_X + 24, y), FS_BODY, FG)
    y += ROW_H
    x = _record_button(img, "Start recording", PAD_X, y, hits, "start", on=recording)
    _record_button(img, "Stop recording", x, y, hits, "stop", on=not recording)
    y += ROW_H
    shown = dest if dest else "(no folder)"
    path_rect = (PAD_X, y - 20, w - PAD_X, y + 6)
    _put(img, _fit(shown, w - PAD_X * 2, FS_DIM), (PAD_X, y), FS_DIM, ICE if dest else DIM)
    hits.append({"kind": "record", "id": "dest", "rect": path_rect})
    y += ROW_H
    x = _record_button(img, "Free up space", PAD_X, y, hits, "free", on=armed)
    _record_button(img, "Confirm", x, y, hits, "confirm", on=armed)


def _vehicle_line(s: dict[str, Any]) -> str:
    """Tech vehicle row; empty on retail so the panel stays one-cam honest."""
    veh = s.get("vehicle") if isinstance(s.get("vehicle"), dict) else {}
    cap = str(s.get("capture_backend") or "")
    if cap != "beamngpy" and not veh.get("connected") and not veh.get("vid"):
        return ""
    if not veh.get("connected"):
        note = veh.get("note") or "not connected"
        return f"vehicle {note}"
    dmg = veh.get("damage")
    dmg_s = f"{float(dmg):.2f}" if dmg is not None else "?"
    pose = "pose ok" if veh.get("pose_ok") else "pose missing"
    return (
        f"vehicle {veh.get('vid') or '?'} {veh.get('model') or ''} "
        f"dmg={dmg_s} {pose}"
    ).strip()


def _nav_line(s: dict[str, Any]) -> str:
    """Tech GPS row; empty on retail so the panel stays one-cam honest."""
    nav = s.get("nav") if isinstance(s.get("nav"), dict) else {}
    cap = str(s.get("capture_backend") or "")
    mode = str(nav.get("mode") or "missing")
    gps = nav.get("gps") if isinstance(nav.get("gps"), dict) else {}
    if mode != "hint" or not gps.get("ok"):
        if cap == "beamngpy":
            return "nav GPS missing"
        return ""
    try:
        loc = f"{float(gps.get('lat')):.5f},{float(gps.get('lon')):.5f}"
    except (TypeError, ValueError):
        loc = "?"
    bits = [f"nav hint {loc}"]
    pin = nav.get("pin") if isinstance(nav.get("pin"), dict) else None
    if pin:
        name = str(pin.get("name") or "pin")
        rng = nav.get("range_m")
        if rng is not None:
            try:
                bits.append(f"{name} {float(rng):.0f}m")
            except (TypeError, ValueError):
                bits.append(name)
        else:
            bits.append(name)
        rel = nav.get("bearing_rel_deg")
        if rel is not None:
            try:
                bits.append(f"brg {float(rel):+.0f}deg")
            except (TypeError, ValueError):
                pass
    turn = str(nav.get("turn") or "none")
    nxt = nav.get("next_jct_m")
    if turn in ("left", "right", "straight"):
        bits.append(f"intent {turn}")
        if nxt is not None:
            try:
                bits.append(f"{float(nxt):.0f}m")
            except (TypeError, ValueError):
                pass
    elif pin:
        bits.append("not routing")
    return " ".join(bits)


def _extras_line(s: dict[str, Any]) -> str:
    """IMU/GPS/LiDAR/radar/Foxglove bus; empty-ish if the block is absent."""
    extra = s.get("sensors") if isinstance(s.get("sensors"), dict) else {}
    if not extra:
        return ""
    imu = extra.get("imu") or "missing"
    gps = extra.get("gps") or "missing"
    lidar = extra.get("lidar") or "missing"
    radar = extra.get("radar") or "missing"
    fox = extra.get("foxglove") or "off"
    drive = extra.get("drive_uses") or "vision"
    return f"extras imu={imu} gps={gps} lidar={lidar} radar={radar} fox={fox} drive={drive}"


def _lines(s: dict[str, Any]) -> list[str]:
    ego = s.get("ego") or {}
    pl = s.get("planner") or {}
    cams = s.get("cam_health") or {}
    cam_s = " ".join(f"{k}:{str(v)[:1]}" for k, v in cams.items())
    cap = s.get("capture_backend") or "?"
    cap_note = s.get("capture_note") or ""
    v = ego.get("speed_mps")
    # Unknown ego speed is "na", never 0.
    ego_s = f"{float(v):.1f} m/s ({float(v) * 2.23694:.0f} mph)" if v is not None else "na m/s (na mph)"
    vt = pl.get("target_v")
    vt_s = f"{float(vt):.1f}" if vt is not None else "na"
    miss = s.get("missing_state_keys") or []
    lead = None
    for tr in s.get("tracks") or []:
        if str(tr.get("class", "vehicle")) == "vehicle" and float(tr.get("y", 0)) > 5:
            lead = tr
            break
    sel = []
    if lead:
        # miss distance stub at 1/2/3s along ego x=0 corridor
        for t in (1, 2, 3):
            pred_y = float(lead.get("y", 0)) + abs(float(lead.get("speed_mps", 0))) * t
            miss_m = abs(float(lead.get("x", 0)))
            sel.append(f"miss@{t}s={miss_m:.1f}m (lead y~{pred_y:.0f})")
    veh_line = _vehicle_line(s)
    nav_line = _nav_line(s)
    extras_line = _extras_line(s)
    return [
        f"policy: {s.get('policy', '?')}   engage: {s.get('engaged')}",
        f"disengage: {s.get('disengage_reason', 'none')}",
        f"refusal: {s.get('last_refusal_reason', 'none')}",
        f"loop {s.get('loop_hz', 0):.1f}Hz  cam {s.get('camera_hz', 0):.1f}Hz",
        f"infer {s.get('infer_ms', 0):.1f}ms  grab {s.get('grab_ms', 0):.1f}ms  viz {s.get('viz_ms', 0):.1f}ms  hb {s.get('heartbeat_ms', 0):.0f}ms",
        f"VRAM {s.get('gpu_vram_used_gb', 0):.1f}/{s.get('gpu_vram_total_gb', 11):.0f} GB  {s.get('gpu_name', '')}",
        f"cams {cam_s}",
        f"capture {cap} {cap_note}".rstrip(),
        f"rss {float(s.get('rss_mb') or 0):.0f} MB",
        f"lane {s.get('lane_conf', 0):.2f}  bev {s.get('bev_coverage', 0):.0%}  obj {s.get('objects_n', 0)}  trk {s.get('tracks_n', 0)}",
        f"ego {ego_s}  steer {ego.get('steer_deg', 0):.1f}",
        f"thr {ego.get('throttle', 0):.2f}  brk {ego.get('brake', 0):.2f}  yawr {ego.get('yaw_rate', 0):.2f}",
        f"planner w={pl.get('corridor_width', 0):.2f}  curv={pl.get('curvature', 0):.4f}  vt={vt_s}",
        f"TTC {pl.get('ttc_lead')}   AEB {pl.get('aeb')}",
        f"path_conf {s.get('path_conf', 0):.2f}  width {s.get('path_width', 0):.2f}  preview={s.get('path_debug_preview')}",
        f"scene {s.get('viz_scene_note') or scene_note(s)}",
        f"cmd {s.get('actuator', '?')} {s.get('cmd_reason', '?')} applied={s.get('cmd_applied')} ego={s.get('ego_source', '?')}",
        *([veh_line] if veh_line else []),
        *([nav_line] if nav_line else []),
        *([extras_line] if extras_line else []),
        f"clip {s.get('last_clip_trigger', 'none')}",
        *sel,
        *([_debug_line(s)] if _debug_line(s) else []),
        "missing: " + (", ".join(miss) if miss else "none"),
    ]


def _debug_line(s: dict[str, Any]) -> str:
    dbg = s.get("debug") if isinstance(s.get("debug"), dict) else None
    if not dbg:
        return ""
    cap = dbg.get("speed_cap")
    try:
        cap_s = f"{float(cap):.0f}"
    except (TypeError, ValueError):
        cap_s = "?"
    return (
        f"debug pol={dbg.get('policy')} det={dbg.get('detector_id')} e2e={dbg.get('e2e_id')} "
        f"preview={dbg.get('allow_preview')} aeb={dbg.get('aeb_on')} cap={cap_s}"
    )
