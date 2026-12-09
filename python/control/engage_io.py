"""Engage readers that honor a pending forced disengage (#143).

``python/control/actuate.py`` is pinned by the hand-rule guard
(scripts/test_trainer2_stop_events.py), so the pending-disengage retry lives in
``python.runtime.state_io`` (its writers already call ``atomic_write_json``) and the
readers are wrapped here. Production code reads Alt+G and the bot latch through these,
never through ``actuate`` directly (scripts/test_engage_disengage_props.py checks).

While a forced disengage has not landed, Lua's stale ``engaged:true`` must not bring the
latch back: these report OFF and retry the write on every read until it lands.
"""

from __future__ import annotations

from python.control import actuate
from python.runtime import state_io

ENGAGE_FILE = "gvd_engage.json"
BOT_ENGAGE_FILE = "gvd_bot_engage.json"


def read_engage_flag(default: bool = False, *, now: float | None = None) -> bool:
    """``actuate.read_engage_flag``, but OFF while a disengage of gvd_engage.json is pending."""
    if state_io.flush_pending_disengage(ENGAGE_FILE):
        return False
    return actuate.read_engage_flag(default, now=now)


class BotEngage(actuate.BotEngage):
    """``actuate.BotEngage``, but OFF while a clear of gvd_bot_engage.json is pending."""

    def poll(self, now: float | None = None) -> bool:
        if state_io.flush_pending_disengage(BOT_ENGAGE_FILE):
            self.latched = False
            return False
        return super().poll(now)
