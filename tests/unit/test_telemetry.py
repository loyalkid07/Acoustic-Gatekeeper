"""Threading, overflow, and timeout tests for telemetry progress pipes."""

from __future__ import annotations

import asyncio
from typing import get_type_hints

from acoustic_gatekeeper.pipeline.telemetry import (
    TelemetryContextPipe,
    make_pipe_factory,
)


def test_factory_type_hint_is_runtime_evaluable() -> None:
    hints = get_type_hints(make_pipe_factory)
    assert "return" in hints


def test_emit_trace_from_worker_thread_reaches_queue() -> None:
    async def scenario() -> None:
        pipe = TelemetryContextPipe()
        await asyncio.to_thread(pipe.emit_trace, "checking warehouse")
        assert await pipe.next_trace(wait_seconds=0.5) == "checking warehouse"

    asyncio.run(scenario())


def test_overflow_is_dropped_without_event_loop_exception() -> None:
    async def scenario() -> None:
        pipe = TelemetryContextPipe(maxsize=1)
        pipe.emit_trace("first")
        pipe.emit_trace("second")
        await asyncio.sleep(0)
        assert await pipe.next_trace(wait_seconds=0.1) == "first"
        assert await pipe.next_trace(wait_seconds=0.01) is None

    asyncio.run(scenario())


def test_factory_captures_loop_when_instance_is_created() -> None:
    async def scenario() -> None:
        factory = make_pipe_factory()
        pipe = factory()
        pipe.emit_trace("connected")
        assert await pipe.next_trace(wait_seconds=0.1) == "connected"

    asyncio.run(scenario())
