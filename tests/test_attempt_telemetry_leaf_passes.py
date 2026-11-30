"""E4: engine-path attempt telemetry must report the leaf passes actually run.

On the LCM runtime this engine IS ``agent.context_compressor``. The host
(``agent/conversation_compression.py``) resets ``_compression_telemetry_seed``
on the compressor before dispatch and, at emit time, copies the
``_last_compression_telemetry`` dict into the per-attempt record when its
``attempt_id`` matches the seed's
(``agent/conversation_compression_telemetry.py``). Before this fix the plugin
wrote neither, so every engine-path attempt reported the core default
``chunk_count=0`` — "ran N leaf passes" was indistinguishable from "nothing
happened". These tests pin the seam shape from both sides: the dict the
engine publishes, and the record the core emitter builds from it.
"""

import json
import time

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.tokens import count_messages_tokens


@pytest.fixture
def engine(tmp_path):
    # Sweep config makes the backlog drain in several leaf passes, so the
    # count is provably more than a boolean.
    config = LCMConfig(
        fresh_tail_count=2,
        leaf_chunk_tokens=120,
        threshold_full_sweep_enabled=True,
        summary_prefix_target_tokens=10_000,
        database_path=str(tmp_path / "lcm_attempt_telemetry.db"),
    )
    e = LCMEngine(config=config, hermes_home=str(tmp_path / "hermes_home"))
    e._session_id = "test-session"
    e._conversation_id = "conv-attempt"
    e.update_model("gpt-test", 200000, provider="openai-test", api_mode="chat")
    e.threshold_tokens = 1
    try:
        yield e
    finally:
        e.shutdown()


def _seed_attempt(engine, attempt_id="attempt-under-test"):
    """Mirror exactly what the host's compress_context() sets before dispatch."""
    engine._compression_telemetry_seed = {
        "attempt_id": attempt_id,
        "session_id": "test-session",
        "trigger_source": "test",
    }
    engine._active_compression_telemetry = None
    engine._last_compression_telemetry = None
    return attempt_id


def _history():
    messages = [{"role": "system", "content": "system"}]
    for index in range(10):
        role = "user" if index % 2 == 0 else "assistant"
        messages.append({
            "role": role,
            "content": f"FACT-{index} " + (f"dense-{index} " * 35),
        })
    return messages


def _install_fake_leaf(engine):
    def fake_leaf(chunk, focus_topic=None, deadline=None):
        del focus_topic, deadline
        return chunk, count_messages_tokens(chunk), "retained facts", 1, 0
    engine._summarize_leaf_chunk_with_rescue = fake_leaf


def test_compress_publishes_real_leaf_pass_count(engine):
    attempt_id = _seed_attempt(engine)
    _install_fake_leaf(engine)
    messages = _history()

    engine.compress(messages, current_tokens=count_messages_tokens(messages))

    telemetry = engine._last_compression_telemetry
    assert isinstance(telemetry, dict), "engine published no attempt telemetry"
    assert telemetry["attempt_id"] == attempt_id
    assert telemetry["chunk_count"] == engine._last_leaf_passes
    assert telemetry["chunk_count"] >= 2, (
        "multi-pass compaction must publish its real pass count, not a constant"
    )
    assert telemetry["leaf_passes"] == telemetry["chunk_count"]
    assert telemetry["chunking"] is True
    assert telemetry["method"] == "lcm_leaf"


def test_noop_attempt_publishes_zero_count(engine):
    attempt_id = _seed_attempt(engine, "attempt-noop")

    engine.compress([])

    telemetry = engine._last_compression_telemetry
    assert isinstance(telemetry, dict)
    assert telemetry["attempt_id"] == attempt_id
    assert telemetry["chunk_count"] == 0
    assert telemetry["chunking"] is False
    assert telemetry["method"] == "none"


def test_direct_compress_without_host_attempt_does_not_publish(engine):
    """Direct callers (benchmarks, tests) own no host attempt: publish nothing."""
    engine._compression_telemetry_seed = None
    engine._active_compression_telemetry = None
    engine._last_compression_telemetry = None
    _install_fake_leaf(engine)
    messages = _history()

    engine.compress(messages, current_tokens=count_messages_tokens(messages))

    assert engine._last_compression_telemetry is None
    assert engine._active_compression_telemetry is None


def test_host_attempt_log_reports_engine_chunk_count(engine, monkeypatch):
    """End-to-end over the real core emitter: the attempt record carries N."""
    cct = pytest.importorskip("agent.conversation_compression_telemetry")
    attempt_id = _seed_attempt(engine, "attempt-emit")
    _install_fake_leaf(engine)
    messages = _history()
    engine.compress(messages, current_tokens=count_messages_tokens(messages))

    captured = []
    monkeypatch.setattr(cct, "_log_attempt_record", captured.append)
    monkeypatch.setattr(cct, "publish_attempt", lambda agent, payload: None)

    class FakeAgent:
        context_compressor = engine
        _compression_attempt_id = attempt_id
        session_id = "test-session"
        provider = "openai-test"
        model = "gpt-test"

    cct._emit_compression_attempt_telemetry(
        FakeAgent(),
        started_at=time.monotonic(),
        commit_status="committed",
        split_status="in_place_committed",
        attempt_seed={
            "attempt_id": attempt_id,
            "session_id": "test-session",
            "trigger_source": "test",
        },
    )

    assert captured, "core emitter never logged an attempt record"
    record = captured[-1]
    assert record["attempt_id"] == attempt_id
    assert record["chunk_count"] == engine._last_leaf_passes
    assert record["chunk_count"] >= 2
    assert record["chunking"] is True
    assert record["method"] == "lcm_leaf"
    assert record["event"] == "compression_attempt"
