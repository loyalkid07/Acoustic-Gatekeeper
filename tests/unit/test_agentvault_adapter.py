"""Contract tests for AgentVault structured-event translation."""

from __future__ import annotations

import pytest

from acoustic_gatekeeper.adapters.agentvault import AgentVaultEventAdapter
from acoustic_gatekeeper.events import (
    ToolCallFinished,
    ToolCallProgress,
    ToolCallStarted,
)


def adapter(*, strict: bool = True) -> AgentVaultEventAdapter:
    return AgentVaultEventAdapter(
        session_id="s1",
        turn_id="t1",
        generation_id="g1",
        strict=strict,
    )


def test_tool_call_translation_preserves_unique_identity_and_safe_context() -> None:
    translated = adapter().translate(
        {
            "type": "reasoning_step",
            "data": {
                "type": "tool_call",
                "tool_call_id": "call-1",
                "tool": "inventory_lookup",
                "safe_arguments": {"product": "blue model"},
                "user_visible_action": "checking current inventory",
                "filler": "Let me check that inventory",
            },
        }
    )
    assert isinstance(translated, ToolCallStarted)
    assert translated.tool_call_id == "call-1"
    assert translated.safe_arguments == {"product": "blue model"}


def test_raw_tool_arguments_do_not_cross_spoken_context_boundary() -> None:
    translated = adapter().translate(
        {
            "type": "reasoning_step",
            "data": {
                "type": "tool_call",
                "tool_call_id": "call-1",
                "tool": "database_query",
                "args": {"password": "must-not-leak"},
            },
        }
    )
    assert isinstance(translated, ToolCallStarted)
    assert translated.safe_arguments == {}
    assert translated.user_visible_action == "working on that request"


def test_progress_translation() -> None:
    translated = adapter().translate(
        {
            "type": "reasoning_step",
            "data": {
                "type": "tool_progress",
                "call_id": "call-1",
                "message": "comparing nearby warehouses",
            },
        }
    )
    assert isinstance(translated, ToolCallProgress)
    assert translated.message == "comparing nearby warehouses"


def test_native_event_id_is_preserved_for_idempotency() -> None:
    translated = adapter().translate(
        {
            "event_id": "agentvault-event-1",
            "type": "reasoning_step",
            "data": {
                "type": "tool_progress",
                "call_id": "call-1",
                "message": "checking cache",
            },
        }
    )
    assert isinstance(translated, ToolCallProgress)
    assert translated.event_id == "agentvault-event-1"


def test_telemetry_trace_translation() -> None:
    translated = adapter().translate_trace(
        tool_call_id="call-1",
        message="connected to inventory service",
        event_id="trace-1",
    )
    assert translated.message == "connected to inventory service"
    assert translated.event_id == "trace-1"


def test_result_translation() -> None:
    translated = adapter().translate(
        {
            "type": "reasoning_step",
            "data": {
                "type": "tool_result",
                "tool_call_id": "call-1",
            },
        }
    )
    assert isinstance(translated, ToolCallFinished)


def test_non_reasoning_event_is_not_consumed() -> None:
    assert adapter().translate({"type": "token", "data": {"delta": "Hi"}}) is None


def test_missing_call_id_is_rejected_in_strict_mode() -> None:
    with pytest.raises(ValueError, match="unique tool_call_id"):
        adapter().translate(
            {
                "type": "reasoning_step",
                "data": {"type": "tool_call", "tool": "lookup"},
            }
        )


def test_missing_call_id_can_be_ignored_in_lenient_mode() -> None:
    assert (
        adapter(strict=False).translate(
            {
                "type": "reasoning_step",
                "data": {"type": "tool_result", "tool": "lookup"},
            }
        )
        is None
    )
