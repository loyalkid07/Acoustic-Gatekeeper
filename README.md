# Acoustic Gatekeeper

Framework-neutral middleware that helps voice agents handle two common conversational failures:

1. **False barge-ins:** a listener saying "yeah" or "mm-hmm" should not automatically stop the agent.
2. **Tool-call dead air:** long-running work should produce short, context-aware fillers instead of silence.

Acoustic Gatekeeper sits between an existing voice/agent stack and its host application. It consumes normalized lifecycle events, applies conversational policy, and returns typed actions. It does **not** replace the agent framework, STT, TTS, media server, or telephony layer.

> **Status: public alpha.** The provider-neutral engine, bounded asyncio runtime, AgentVault adapter, classifiers, filler strategy, and offline contract tests are implemented. A live AgentVault voice integration and real latency/listening measurements remain pending.

## What it does

| Situation | Gatekeeper decision |
| --- | --- |
| User says "mm-hmm" while the agent speaks | Continue the current response |
| Partial transcript is not stable enough to classify | Wait for the final transcript |
| User says "actually, check the red one" | Cancel the active generation and flush queued audio |
| A tool starts running | Start a filler based on its safe, user-visible activity |
| Tool progress changes | Update the filler with current progress |
| The final active tool finishes | Stop the filler |
| A cancelled generation emits a late event | Ignore the stale event |

```text
STT speech events ---------+
                           |
Agent/tool events -------->+--> GatekeeperEngine --> typed actions --> host application
                                                         |               |
                                                         |               +-- cancel agent work
                                                         |               +-- flush queued audio
                                                         |               +-- synthesize filler
                                                         |               +-- continue speaking
                                                         |
                                                         +-- no direct provider calls
```

The host remains responsible for executing every action through its own framework and audio APIs.

## Why identities matter

Every event carries the identities needed to make asynchronous voice behavior safe:

- `session_id` isolates callers or conversations;
- `turn_id` identifies the conversational turn;
- `generation_id` identifies cancellable agent work;
- `tool_call_id` distinguishes concurrent calls, including calls to the same tool.

These identifiers let the engine make repeated events idempotent and reject late events from cancelled generations.

## Quick example

```python
import asyncio

from acoustic_gatekeeper import (
    AgentSpeechStarted,
    AgentTurnStarted,
    GatekeeperEngine,
    ToolCallProgress,
    ToolCallStarted,
    UserSpeechFinal,
)


async def main() -> None:
    engine = GatekeeperEngine()

    await engine.handle(
        AgentTurnStarted(
            session_id="session-1",
            turn_id="turn-1",
            generation_id="generation-1",
        )
    )
    await engine.handle(
        AgentSpeechStarted(
            session_id="session-1",
            turn_id="turn-1",
            generation_id="generation-1",
        )
    )

    print(
        await engine.handle(
            ToolCallStarted(
                session_id="session-1",
                turn_id="turn-1",
                generation_id="generation-1",
                tool_call_id="call-1",
                tool_name="inventory_lookup",
                user_visible_action="checking current inventory",
                safe_arguments={"product": "blue model"},
            )
        )
    )

    print(
        await engine.handle(
            ToolCallProgress(
                session_id="session-1",
                turn_id="turn-1",
                generation_id="generation-1",
                tool_call_id="call-1",
                message="comparing nearby warehouses",
            )
        )
    )

    print(
        await engine.handle(
            UserSpeechFinal(
                session_id="session-1",
                text="Actually, check the red model instead.",
            )
        )
    )


asyncio.run(main())
```

The engine returns actions such as `StartFiller`, `UpdateFiller`, `InterruptTurn`, and `FlushAudio`. It never calls a TTS provider or cancels an agent behind the host application's back.

## Event and action contract

Representative input events:

- `UserSpeechPartial` / `UserSpeechFinal`
- `AgentTurnStarted` / `AgentTurnFinished`
- `AgentSpeechStarted` / `AgentSpeechStopped`
- `FillerSpeechStarted` / `FillerSpeechStopped`
- `ToolCallStarted` / `ToolCallProgress` / `ToolCallFinished`
- `TurnCancelled` / `SessionClosed`

Representative output actions:

- `ContinueSpeech`
- `WaitForFinalTranscript`
- `StartAgentTurn`
- `InterruptTurn`
- `FlushAudio`
- `StartFiller` / `UpdateFiller` / `StopFiller`
- `IgnoreEvent`

See [the middleware contract](docs/MIDDLEWARE_CONTRACT.md) for event ordering, ownership, idempotency, and lifecycle rules.

## Integration model

`GatekeeperEngine.handle()` can be embedded directly. Applications that need bounded input buffering and ordered action execution can use `AsyncGatekeeperRuntime` with a small host adapter:

```python
from acoustic_gatekeeper import AsyncGatekeeperRuntime, GatekeeperEngine


class VoiceHost:
    async def execute(self, action) -> None:
        # Map each typed action to native agent, TTS, and audio operations.
        ...


runtime = AsyncGatekeeperRuntime(
    engine=GatekeeperEngine(),
    host=VoiceHost(),
    max_queue_size=128,
)
```

Framework support is intentionally adapter-based. AgentVault is the first adapter: AgentVault owns agent execution, tools, and streaming; Acoustic Gatekeeper supplies interruption and filler policy around its lifecycle events. Token deltas remain on the application's existing agent-to-TTS path.

See [the AgentVault integration guide](docs/AGENTVAULT_INTEGRATION.md) for required fields, cancellation mapping, safe telemetry, and the live acceptance scenario.

## Classification and fillers

The default `LexicalBackchannelClassifier` is deterministic and dependency-free. It handles normalized single- and multi-word backchannels such as `yeah`, `got it`, and `mm-hmm, right`.

An optional semantic classifier can be installed with:

```powershell
python -m pip install -e ".[semantic]"
```

Both classifier and filler behavior are replaceable through small async protocols. The default `TemplateFillerStrategy` combines active tool contexts, favors current progress, avoids immediate repetition, and returns text for the host to synthesize.

Only explicitly safe, user-visible tool information should be sent to Gatekeeper. Arbitrary tool arguments and results should never be exposed as filler text.

## Install and verify

Acoustic Gatekeeper requires Python 3.12 or newer.

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests examples scripts
python examples/basic_middleware.py
```

The current offline suite contains 79 passing tests covering interruption decisions, partial-to-final idempotency, concurrent tools, dynamic fillers, stale-event rejection, runtime backpressure and failures, AgentVault translation, telemetry behavior, and PCM transition helpers.

The bundled classifier dataset is a 20-case smoke fixture for exercising the evaluation harness:

```powershell
python scripts/evaluate_classifier.py
```

It is not a representative benchmark and must not be used to claim real-world accuracy.

## Repository map

```text
src/acoustic_gatekeeper/
|-- events.py                 # normalized framework-neutral inputs
|-- actions.py                # typed host-facing outputs
|-- state.py                  # isolated session and turn state
|-- engine.py                 # conversational policy engine
|-- runtime.py                # bounded asyncio runtime
|-- ports.py                  # host execution protocol
|-- classification/           # lexical and optional semantic classifiers
|-- fillers/                  # filler protocol and deterministic strategy
|-- adapters/agentvault.py    # AgentVault event translation
`-- pipeline/                 # facade, telemetry, and PCM helpers
```

## Current boundary

Implemented and offline-tested:

- framework-neutral events and actions;
- turn-aware backchannel and interruption policy;
- tool-start, progress, and completion fillers;
- cancellation, duplicate-event, and stale-event handling;
- bounded async event processing;
- strict AgentVault event translation;
- replaceable classifier and filler strategies.

Still needed before production-readiness claims:

- a live AgentVault + STT + TTS + media integration;
- end-to-end cancellation and audio-flush validation;
- latency measurements for interruption and filler onset;
- a reviewed, labeled classifier dataset;
- listening tests for transitions and filler naturalness;
- a second adapter demonstrating framework portability;
- a versioned public release and explicit license.

This repository currently demonstrates the middleware policy and integration contract. It does not claim to be a complete voice platform or a production-validated audio stack.
