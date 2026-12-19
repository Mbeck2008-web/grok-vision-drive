"""Opt-in wall-clock stage timer for rv_far_view.render_splats (rv-render-speed).

rv_far_view imports nothing beyond its allow-list (test_rv_far_view default-off contract), so the clock lives here:
set rv_far_view.RENDER_STAGE_TIMER = StageTimer() to record per-stage seconds; leave it None (default) for no timing.
render_splats calls timer("begin") once at entry, then timer(stage) at the end of each stage; the time since the
previous call is added to stages[stage] (accumulated over calls until reset()).
"""
from __future__ import annotations

import time


class StageTimer:
    def __init__(self) -> None:
        self.stages: dict[str, float] = {}
        self._t = time.perf_counter()

    def __call__(self, stage: str) -> None:
        t = time.perf_counter()
        if stage != "begin":
            self.stages[stage] = self.stages.get(stage, 0.0) + (t - self._t)
        self._t = t

    def reset(self) -> None:
        self.stages.clear()
        self._t = time.perf_counter()
