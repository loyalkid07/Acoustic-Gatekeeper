"""Tests for the optional bounded asyncio runtime."""

from __future__ import annotations

import asyncio

import pytest

from acoustic_gatekeeper.actions import StartAgentTurn
from acoustic_gatekeeper.engine import GatekeeperEngine
from acoustic_gatekeeper.events import SessionClosed, UserSpeechFinal
from acoustic_gatekeeper.runtime import AsyncGatekeeperRuntime


class RecordingHost:
    def __init__(self) -> None:
        self.actions = []

    async def execute(self, action) -> None:
        self.actions.append(action)


def test_runtime_processes_events_and_closes_sessions() -> None:
    async def scenario() -> None:
        engine = GatekeeperEngine()
        host = RecordingHost()
        runtime = AsyncGatekeeperRuntime(engine=engine, host=host, max_queue_size=2)

        await runtime.start()
        await runtime.start()  # idempotent
        await runtime.publish(UserSpeechFinal(session_id="s1", text="Hello"))
        await runtime.join()

        assert len(host.actions) == 1
        assert isinstance(host.actions[0], StartAgentTurn)
        assert engine.active_session_count == 1

        await runtime.stop()
        await runtime.stop()  # idempotent
        assert engine.active_session_count == 0

    asyncio.run(scenario())


def test_publish_before_start_is_rejected() -> None:
    async def scenario() -> None:
        runtime = AsyncGatekeeperRuntime(
            engine=GatekeeperEngine(),
            host=RecordingHost(),
        )
        with pytest.raises(RuntimeError, match="not started"):
            await runtime.publish(UserSpeechFinal(session_id="s1", text="Hello"))

    asyncio.run(scenario())


def test_explicit_session_close_is_not_replayed_during_runtime_stop() -> None:
    async def scenario() -> None:
        engine = GatekeeperEngine()
        host = RecordingHost()
        runtime = AsyncGatekeeperRuntime(engine=engine, host=host)
        await runtime.start()
        await runtime.publish(UserSpeechFinal(session_id="s1", text="Hello"))
        await runtime.publish(SessionClosed(session_id="s1"))
        await runtime.join()
        action_count = len(host.actions)
        await runtime.stop()
        assert len(host.actions) == action_count

    asyncio.run(scenario())


def test_runtime_surfaces_host_failure() -> None:
    class BrokenHost:
        async def execute(self, action) -> None:
            del action
            raise ValueError("host failed")

    async def scenario() -> None:
        runtime = AsyncGatekeeperRuntime(
            engine=GatekeeperEngine(),
            host=BrokenHost(),
        )
        await runtime.start()
        await runtime.publish(UserSpeechFinal(session_id="s1", text="Hello"))
        await asyncio.sleep(0)
        with pytest.raises(RuntimeError, match="runtime task failed"):
            await runtime.join()
        with pytest.raises(RuntimeError, match="runtime task failed"):
            await runtime.stop()

    asyncio.run(scenario())
