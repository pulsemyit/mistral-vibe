"""A snapshot whose `retrying` waits for the network names that wait in the loading label."""

from __future__ import annotations

import json

from e2e.app_server.config import FIXTURE_PATH
from e2e.app_server.events import SESSION_ID, TURN_ID, turn_started, user_msg
from e2e.app_server.scenario import AppServerEvent, Timeline


def _waiting() -> AppServerEvent:
    fixture = json.loads(FIXTURE_PATH.read_text())
    state = fixture["handshake"]["session/start"]["state"]
    state["history"] = None
    state["retrying"] = {
        "turnId": TURN_ID,
        "category": "connection",
        "detail": "Waiting for the network",
    }
    return {
        "method": "session/snapshot",
        "params": {"sessionId": SESSION_ID, "state": state},
    }


# The three events below plus the queue update the harness adds after `turn/started`.
timeline: Timeline = [
    "keep going\r",
    turn_started(),
    user_msg("keep going"),
    _waiting(),
    {"release": 4},
]
screen_contains = ("Waiting for the network",)
screen_excludes = ("Retrying",)
