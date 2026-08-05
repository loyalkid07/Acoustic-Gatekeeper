# Acoustic Gatekeeper

Framework-neutral middleware for semantic voice interruption and context-aware filler orchestration.

> **Alpha:** The provider-neutral engine, bounded asyncio runtime, AgentVault event translation, classifier/filler strategies, and offline contract suite are implemented. Live AgentVault + STT/TTS latency and listening evidence is still pending.

## The problem

Voice platforms can detect that a user spoke. That does not mean every utterance should stop the agent:

```text
“yeah”                         → keep speaking
“mm-hmm, right”                → keep speaking
“actually, check the blue one” → interrupt the active turn
```

Agent frameworks also tend to go silent while tools execute. Acoustic Gatekeeper converts structured tool activity into fillers that reflect the work in progress:

```text
inventory tool starts          → “I’m checking current inventory.”
shipping tool starts           → “I’m checking inventory and delivery options.”
tool reports progress          → “I’m comparing nearby warehouses.”
last tool finishes             → stop filler; resume the real response
```

Acoustic Gatekeeper does not replace an agent framework, STT, TTS, media server, or telephony stack. It consumes normalized events and emits typed actions that an existing host executes.

## How it fits

```text
Existing STT ── speech events ──┐
                               ▼
Agent/tool runtime ── events ─► GatekeeperEngine
                               │
                               ├── ContinueSpeech
                               ├── WaitForFinalTranscript
                               ├── InterruptTurn + FlushAudio
                               └── Start/Update/StopFiller
                                           │
                                           ▼
                            Existing host / TTS / media runtime
```

The core package has no runtime dependency on AgentVault, LangGraph, LiveKit, Pipecat, an STT/TTS vendor, or a model SDK.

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

    filler_actions = await engine.handle(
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
    print(filler_actions)

    progress_actions = await engine.handle(
        ToolCallProgress(
            session_id="session-1",
            turn_id="turn-1",
            generation_id="generation-1",
            tool_call_id="call-1",
            message="comparing nearby warehouses",
        )
    )
    print(progress_actions)

    interruption_actions = await engine.handle(
        UserSpeechFinal(
            session_id="session-1",
            text="Actually, check the red model instead.",
        )
    )
    print(interruption_actions)


asyncio.run(main())
```

The engine returns values; it does not call your TTS provider or cancel your agent behind your back. A host adapter executes the returned actions using its native APIs.

## Core contract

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

Events use explicit `session_id`, `turn_id`, `generation_id`, and `tool_call_id` values. This is how the engine distinguishes concurrent same-name tools, makes repeated events idempotent, and rejects late work from cancelled generations.

See [the middleware contract](docs/MIDDLEWARE_CONTRACT.md) for ordering and lifecycle rules.

## Async runtime

`GatekeeperEngine.handle()` can be called directly. Applications that want a bounded queue and sequential action execution can use `AsyncGatekeeperRuntime`:

```python
from acoustic_gatekeeper import AsyncGatekeeperRuntime, GatekeeperEngine


class MyHost:
    async def execute(self, action) -> None:
        # Map typed actions to native agent/audio/TTS operations.
        ...


runtime = AsyncGatekeeperRuntime(
    engine=GatekeeperEngine(),
    host=MyHost(),
    max_queue_size=128,
)
```

`GatekeeperPipeline` remains as a backward-named façade over this runtime. It no longer owns provider or transport infrastructure.

## AgentVault integration

`AgentVaultEventAdapter` translates structured AgentVault reasoning events into normalized tool lifecycle events. Token deltas stay on the application’s existing AgentVault-to-TTS path.

```python
from acoustic_gatekeeper.adapters.agentvault import AgentVaultEventAdapter

adapter = AgentVaultEventAdapter(
    session_id="session-1",
    turn_id="turn-1",
    generation_id="generation-1",
)

event = adapter.translate(
    {
        "type": "reasoning_step",
        "data": {
            "type": "tool_progress",
            "tool_call_id": "call-1",
            "message": "comparing nearby warehouses",
        },
    }
)
```

AgentVault tool events must include a unique `tool_call_id` or `call_id`. Falling back to tool names would corrupt state when the same tool is invoked concurrently, so strict mode rejects that input.

The intended combined story is narrow:

> AgentVault executes and streams the agent. Acoustic Gatekeeper adds conversational interruption and filler policy around those events.

See [the AgentVault integration contract](docs/AGENTVAULT_INTEGRATION.md) for required event fields, cancellation mapping, telemetry wiring, and the live acceptance scenario.

## Classification

The default `LexicalBackchannelClassifier` is deterministic and dependency-free. It normalizes case, punctuation, hyphens, and whitespace, and supports multi-word or repeated backchannels such as `"got it"` and `"mm-hmm, right"`.

`SemanticBackchannelClassifier` is optional:

```powershell
python -m pip install -e ".[semantic]"
```

Classifiers implement a small async protocol, so applications can inject locale-specific or model-based policies without changing the engine.

## Fillers

The default `TemplateFillerStrategy`:

- renders from safe, user-visible tool actions;
- clubs concurrent tool contexts into one phrase;
- prioritizes live progress over static descriptions;
- tracks recent outputs and avoids consecutive repetition;
- returns text only—the host owns synthesis and playback.

Applications may provide deterministic banks, callbacks, locale-specific renderers, or optional LLM strategies behind the same `FillerStrategy` protocol.

Only explicitly safe arguments/progress should be placed in Gatekeeper events. The engine intentionally does not expose arbitrary tool inputs or results in speech.

## Installation and tests

Requires Python 3.12 or newer.

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
```

Current offline verification:

```text
79 passed
```

Run the credential-free example:

```powershell
python examples/basic_middleware.py
```

The suite covers:

- idle first-turn behavior;
- stable/unstable and multi-word backchannels;
- ambiguous and genuine interruptions;
- partial-to-final interruption idempotency;
- same-name concurrent tools with unique call IDs;
- live tool-progress fillers;
- context removal and filler shutdown;
- stale and duplicate event rejection;
- bounded runtime lifecycle and host failure propagation;
- AgentVault translation;
- semantic fallback behavior;
- telemetry thread/overflow behavior;
- PCM zero-crossing and fade helpers;
- session and turn cleanup.

These are offline contract tests. They do not establish live provider latency, acoustic quality, or production readiness.

Run the classifier evaluation harness:

```powershell
python scripts/evaluate_classifier.py
```

The bundled 20-case JSON is explicitly a harness smoke fixture, not a representative benchmark. Replace it with a reviewed labeled dataset before publishing accuracy, false-interruption, or missed-command rates.

## Project structure

```text
src/acoustic_gatekeeper/
├── events.py                 # normalized framework-neutral inputs
├── actions.py                # typed host-facing outputs
├── state.py                  # isolated per-session/turn state
├── engine.py                 # conversational policy engine
├── runtime.py                # bounded asyncio event/action runtime
├── ports.py                  # host execution protocol
├── classification/           # lexical + optional semantic classifiers
├── fillers/                  # filler contracts + deterministic strategy
├── adapters/agentvault.py    # optional AgentVault event translation
└── pipeline/                 # runtime façade, telemetry, PCM helpers
```

## Scope and status

Built and offline-validated:

- framework-neutral event/action engine;
- explicit session/turn/generation/tool identities;
- idle-versus-agent/filler-speaking interruption behavior;
- deterministic and semantic classifier paths;
- dynamic tool start/progress/finish filler actions;
- recency-aware template filler strategy;
- cancellation and stale-event isolation;
- bounded asyncio runtime;
- strict AgentVault event adapter;
- telemetry and PCM helper tests.

Still required before broader readiness claims:

- live AgentVault cancellation wiring and end-to-end voice demo;
- one real host integration with STT, TTS, and transport;
- command-to-audio-stop and filler-start latency measurements;
- labeled classifier evaluation beyond unit fixtures;
- listening tests for interruption transitions and filler naturalness;
- a second framework adapter proving portability in practice;
- a successful remote CI run and an explicit project license;
- a versioned public alpha release after the live proof is recorded.

The detailed historical audit is in [CURRENT_IMPLEMENTATION_STATUS.md](CURRENT_IMPLEMENTATION_STATUS.md). Resume-oriented context and claim boundaries are in [RESUME_PROJECT_CONTEXT.md](RESUME_PROJECT_CONTEXT.md).
