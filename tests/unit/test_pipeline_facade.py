"""The backward-named pipeline stays a thin event/action runtime façade."""

from __future__ import annotations

import asyncio

from acoustic_gatekeeper.actions import StartAgentTurn
from acoustic_gatekeeper.events import UserSpeechFinal
from acoustic_gatekeeper.pipeline import GatekeeperPipeline


class Host:
    def __init__(self) -> None:
        self.actions = []

    async def execute(self, action) -> None:
        self.actions.append(action)


def test_pipeline_context_manager_processes_normalized_events() -> None:
    async def scenario() -> None:
        host = Host()
        pipeline = GatekeeperPipeline(host=host)
        async with pipeline:
            assert pipeline.running
            await pipeline.publish(
                UserSpeechFinal(session_id="session", text="Hello agent")
            )
            await pipeline.join()
        assert not pipeline.running
        assert len(host.actions) == 1
        assert isinstance(host.actions[0], StartAgentTurn)

    asyncio.run(scenario())
