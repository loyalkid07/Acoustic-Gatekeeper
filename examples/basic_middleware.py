"""Credential-free end-to-end example of the event/action middleware."""

from __future__ import annotations

import asyncio

from acoustic_gatekeeper import (
    AgentSpeechStarted,
    AgentTurnStarted,
    AsyncGatekeeperRuntime,
    GatekeeperEngine,
    ToolCallProgress,
    ToolCallStarted,
    UserSpeechFinal,
    UserSpeechPartial,
)


class ConsoleHost:
    async def execute(self, action) -> None:
        print(type(action).__name__, action)


async def main() -> None:
    runtime = AsyncGatekeeperRuntime(
        engine=GatekeeperEngine(),
        host=ConsoleHost(),
    )
    await runtime.start()

    await runtime.publish(
        AgentTurnStarted(
            session_id="demo",
            turn_id="turn-1",
            generation_id="generation-1",
        )
    )
    await runtime.publish(
        AgentSpeechStarted(
            session_id="demo",
            turn_id="turn-1",
            generation_id="generation-1",
        )
    )
    await runtime.publish(
        ToolCallStarted(
            session_id="demo",
            turn_id="turn-1",
            generation_id="generation-1",
            tool_call_id="inventory-call",
            tool_name="inventory_lookup",
            user_visible_action="checking current inventory",
        )
    )
    await runtime.publish(
        ToolCallProgress(
            session_id="demo",
            turn_id="turn-1",
            generation_id="generation-1",
            tool_call_id="inventory-call",
            message="comparing nearby warehouses",
        )
    )
    await runtime.publish(
        UserSpeechPartial(
            session_id="demo",
            text="mm-hmm, right",
            is_stable=True,
        )
    )
    await runtime.publish(
        UserSpeechFinal(
            session_id="demo",
            text="Actually, check the blue model instead",
        )
    )

    await runtime.join()
    await runtime.stop()


if __name__ == "__main__":
    asyncio.run(main())
