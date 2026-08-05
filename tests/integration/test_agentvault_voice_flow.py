"""Complete offline AgentVault → Gatekeeper → host action flow."""

from __future__ import annotations

import asyncio

from acoustic_gatekeeper import (
    AgentSpeechStarted,
    AgentTurnStarted,
    AsyncGatekeeperRuntime,
    ContinueSpeech,
    FlushAudio,
    GatekeeperEngine,
    IgnoreEvent,
    InterruptTurn,
    StartAgentTurn,
    StartFiller,
    StopFiller,
    UpdateFiller,
    UserSpeechFinal,
    UserSpeechPartial,
)
from acoustic_gatekeeper.adapters.agentvault import AgentVaultEventAdapter


class RecordingVoiceHost:
    def __init__(self) -> None:
        self.actions = []

    async def execute(self, action) -> None:
        self.actions.append(action)


def test_agentvault_tool_progress_backchannel_and_replacement_turn() -> None:
    async def scenario() -> None:
        host = RecordingVoiceHost()
        engine = GatekeeperEngine()
        runtime = AsyncGatekeeperRuntime(engine=engine, host=host)
        adapter = AgentVaultEventAdapter(
            session_id="session-1",
            turn_id="turn-1",
            generation_id="generation-1",
        )

        await runtime.start()
        await runtime.publish(
            AgentTurnStarted(
                session_id="session-1",
                turn_id="turn-1",
                generation_id="generation-1",
            )
        )
        await runtime.publish(
            AgentSpeechStarted(
                session_id="session-1",
                turn_id="turn-1",
                generation_id="generation-1",
            )
        )

        start = adapter.translate(
            {
                "event_id": "av-1",
                "type": "reasoning_step",
                "data": {
                    "type": "tool_call",
                    "tool_call_id": "inventory-call",
                    "tool": "inventory_lookup",
                    "user_visible_action": "checking current inventory",
                },
            }
        )
        assert start is not None
        await runtime.publish(start)

        progress = adapter.translate_trace(
            tool_call_id="inventory-call",
            message="comparing nearby warehouses",
            event_id="trace-1",
        )
        await runtime.publish(progress)

        await runtime.publish(
            UserSpeechPartial(
                session_id="session-1",
                text="mm-hmm, right",
                is_stable=True,
            )
        )
        await runtime.publish(
            UserSpeechFinal(
                session_id="session-1",
                text="Actually, check the blue model instead",
            )
        )

        late_result = adapter.translate(
            {
                "event_id": "av-late",
                "type": "reasoning_step",
                "data": {
                    "type": "tool_result",
                    "tool_call_id": "inventory-call",
                },
            }
        )
        assert late_result is not None
        await runtime.publish(late_result)
        await runtime.join()

        assert [type(action) for action in host.actions] == [
            StartFiller,
            UpdateFiller,
            ContinueSpeech,
            StopFiller,
            InterruptTurn,
            FlushAudio,
            StartAgentTurn,
            IgnoreEvent,
        ]
        assert host.actions[-1].reason == "stale_generation"

        await runtime.stop()

    asyncio.run(scenario())
