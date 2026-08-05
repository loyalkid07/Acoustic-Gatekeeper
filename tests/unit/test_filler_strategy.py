"""Deterministic context, concurrency, progress, and recency filler tests."""

from __future__ import annotations

import asyncio

from acoustic_gatekeeper.fillers.base import FillerContext, FillerToolContext
from acoustic_gatekeeper.fillers.templates import TemplateFillerStrategy


def tool(
    call_id: str,
    action: str,
    *,
    progress: str | None = None,
    hint: str | None = None,
) -> FillerToolContext:
    return FillerToolContext(
        tool_call_id=call_id,
        tool_name="lookup",
        user_visible_action=action,
        safe_arguments={},
        latest_progress=progress,
        filler_hint=hint,
    )


def render(tools, recent=()):
    strategy = TemplateFillerStrategy()
    context = FillerContext(
        session_id="s",
        turn_id="t",
        generation_id="g",
        active_tools=tuple(tools),
        recent_fillers=tuple(recent),
    )
    return asyncio.run(strategy.render(context))


def test_no_active_tools_produces_no_filler() -> None:
    assert render([]) is None


def test_progress_has_priority_over_static_action() -> None:
    text = render(
        [tool("c1", "checking inventory", progress="comparing nearby warehouses")]
    )
    assert text == "I'm comparing nearby warehouses."


def test_concurrent_tools_are_clubbed_into_one_phrase() -> None:
    text = render(
        [
            tool("c1", "checking inventory"),
            tool("c2", "checking delivery options"),
        ]
    )
    assert text == "I'm checking inventory and checking delivery options."


def test_recent_phrase_selects_a_deterministic_alternative() -> None:
    first = "I'm checking inventory."
    assert render([tool("c1", "checking inventory")], recent=[first]) == (
        "I'm still checking inventory."
    )


def test_hint_can_override_generic_action() -> None:
    assert render(
        [tool("c1", "using lookup", hint="Let me check current inventory")]
    ) == "Let me check current inventory."
