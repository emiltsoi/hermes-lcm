"""E1: lcm_status must surface the process-wide clone-refusal ledger.

A lane whose ``clone_for_agent()`` is refused silently runs on the built-in
compressor with NO LCM memory. ``get_status()`` has carried the ledger
snapshot since the clone-sharing work, but the ``lcm_status`` TOOL builds its
own payload by hand and used to drop it, so the tool everyone actually calls
could not show a degraded sibling lane.
"""

import json

import pytest

from hermes_lcm import tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import CLONE_REFUSAL_LEDGER, LCMEngine


@pytest.fixture
def engine(tmp_path):
    config = LCMConfig()
    config.database_path = str(tmp_path / "lcm_status_clone_refusals.db")
    e = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes_home"))
    e._session_id = "test-session"
    e._conversation_id = "conv-1"
    e.update_model("gpt-test", 200000, provider="openai-test", api_mode="chat")
    try:
        yield e
    finally:
        e.shutdown()


def test_lcm_status_reports_clone_refusals_when_degraded(engine):
    CLONE_REFUSAL_LEDGER.reset()
    try:
        CLONE_REFUSAL_LEDGER.record(RuntimeError("simulated clone refusal"))
        status = json.loads(lcm_tools.lcm_status({}, engine=engine))

        assert "clone_refusals" in status, (
            "lcm_status dropped clone_refusals although get_status() carries it"
        )
        assert status["clone_refusals"] == CLONE_REFUSAL_LEDGER.snapshot()
        assert status["clone_refusals"]["degraded"] is True
        assert status["clone_refusals"]["refused_lane_count"] == 1
        assert status["clone_refusals"]["last_error_kind"] == "RuntimeError"
        assert "simulated clone refusal" in status["clone_refusals"]["last_error"]
    finally:
        CLONE_REFUSAL_LEDGER.reset()


def test_lcm_status_reports_zero_refusals_when_healthy(engine):
    CLONE_REFUSAL_LEDGER.reset()
    try:
        status = json.loads(lcm_tools.lcm_status({}, engine=engine))
        assert status["clone_refusals"] == CLONE_REFUSAL_LEDGER.snapshot()
        assert status["clone_refusals"]["degraded"] is False
        assert status["clone_refusals"]["refused_lane_count"] == 0
    finally:
        CLONE_REFUSAL_LEDGER.reset()


def test_lcm_status_clone_refusals_match_get_status(engine):
    """Parity with the engine surface the ledger was originally wired into."""
    CLONE_REFUSAL_LEDGER.reset()
    try:
        CLONE_REFUSAL_LEDGER.record(RuntimeError("parity probe"))
        status = json.loads(lcm_tools.lcm_status({}, engine=engine))
        full_status = engine.get_status()
        assert status["clone_refusals"] == full_status["clone_refusals"]
    finally:
        CLONE_REFUSAL_LEDGER.reset()
