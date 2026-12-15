"""Companion traffic must be placed and seen, or the run fails loudly.

Cars are placed only by the deck spawn (``_apply_spawn``), which a map rotation
(``--maps``) takes at every segment start. A single-level run (``--map X``, or
no map flag) never calls it, so ``--traffic 2`` there recorded zero cars with
exit 0 (IQU45 loopprof, 2026-12-02). Pure helpers, no BeamNG.
"""
from __future__ import annotations

# Done seconds after the first placed car in which a parsed traffic read must show a car.
TRAFFIC_SEEN_WITHIN_S = 10.0


def traffic_unplaceable_reason(traffic: int | None, map_names: tuple[str, ...]) -> str | None:
    """Why an explicit ``--traffic N`` (N > 0) cannot place cars in this run, else None.

    ``None`` (flag absent) keeps the old default: no change, no failure.
    """
    if traffic is None or int(traffic) <= 0 or map_names:
        return None
    return (
        f"--traffic {int(traffic)} places no cars without --maps: companion cars come from the deck spawn, "
        "which only a map rotation takes (--map X and a current-level run never do, so the run would "
        "record 0 cars). Use --maps <level> (for example --maps west_coast_usa), or --traffic 0."
    )


class TrafficGate:
    """Counts requested vs placed cars and whether a traffic read ever showed one."""

    def __init__(self, seen_within_s: float = TRAFFIC_SEEN_WITHIN_S) -> None:
        self.seen_within_s = float(seen_within_s)
        self.requested = 0
        self.placed = 0
        self.placements = 0  # deck spawns that asked for cars
        self.first_placed_s: float | None = None
        self.reads = 0  # parsed traffic reads (a null reply is not one)
        self.seen = 0  # parsed reads that listed at least one car

    def placement(self, requested: int, placed: int, done_s: float) -> None:
        """One deck spawn that asked for ``requested`` cars and queued ``placed``."""
        if requested <= 0:
            return
        self.requested += int(requested)
        self.placed += int(placed)
        self.placements += 1
        if placed > 0 and self.first_placed_s is None:
            self.first_placed_s = float(done_s)

    def first_placement_empty(self, requested: int, placed: int) -> bool:
        """True when this is the run's first asking spawn and it got no car."""
        return requested > 0 and placed <= 0 and self.placements == 1 and self.placed == 0

    def read(self, n_cars: int) -> None:
        """One parsed traffic read (``None`` replies are not passed in)."""
        self.reads += 1
        if n_cars > 0:
            self.seen += 1

    def unseen_reason(self, done_s: float) -> str | None:
        """Set once cars were placed, parsed reads came back, and none ever listed a car in time."""
        if self.first_placed_s is None or self.seen or self.reads < 1:
            return None
        if float(done_s) - self.first_placed_s < self.seen_within_s:
            return None
        return (
            f"traffic placed={self.placed} of requested={self.requested} but n_traffic stayed 0 on "
            f"{self.reads} traffic reads over {float(done_s) - self.first_placed_s:.1f}s"
        )
