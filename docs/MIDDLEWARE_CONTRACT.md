# Acoustic Gatekeeper Middleware Contract

This document defines the provider- and framework-neutral contract. Integrations translate native events into these inputs and execute the resulting typed actions using native agent, TTS, and transport APIs.

## Invariants

1. State is isolated by `session_id`.
2. A host assigns a unique `turn_id` and `generation_id` to each agent turn.
3. Every tool invocation has a unique `tool_call_id`, including concurrent calls to the same tool.
4. `event_id` is an idempotency key. Replaying the same event does not replay its side effects.
5. Events from a cancelled or replaced generation are stale and cannot mutate current state.
6. User speech only interrupts when interruptible agent or filler audio is active.
7. A stable command partial may stop the old generation early; the final transcript commits the replacement turn.
8. Acoustic Gatekeeper returns actions. The host owns their execution and resource lifecycle.

## Session lifecycle

```text
UserSpeechFinal while idle
    → StartAgentTurn

Host creates native agent run
    → AgentTurnStarted(turn_id, generation_id)

Host begins/ends interruptible audio
    → AgentSpeechStarted / AgentSpeechStopped

Host begins/ends filler audio
    → FillerSpeechStarted / FillerSpeechStopped

Agent completes
    → AgentTurnFinished

Connection/application session ends
    → SessionClosed
```

`AgentTurnStarted` must precede tool or speech events for that generation. A new turn cannot overwrite another turn that is still speaking or has active tools.

## Speech policy

### Unstable partial

Input:

```text
UserSpeechPartial(is_stable=False)
```

Output:

```text
IgnoreEvent(reason="unstable_partial")
```

### Stable backchannel during active audio

Output:

```text
ContinueSpeech(reason="backchannel")
```

### Stable ambiguous speech during active audio

Output:

```text
WaitForFinalTranscript
```

### Stable command during active audio

Output order:

```text
StopFiller        # only if filler is active
InterruptTurn
FlushAudio
```

The engine marks the generation cancelled before handling another event. Repeated command events cannot trigger a second interruption.

### Final command

If a stable partial did not already interrupt:

```text
StopFiller        # if active
InterruptTurn
FlushAudio
StartAgentTurn
```

If a stable partial already interrupted:

```text
StartAgentTurn
```

If no interruptible audio is active, a non-empty final transcript simply emits `StartAgentTurn`.

## Tool and filler lifecycle

### Tool start

The host or framework adapter emits:

```python
ToolCallStarted(
    session_id=...,
    turn_id=...,
    generation_id=...,
    tool_call_id=...,
    tool_name=...,
    user_visible_action=...,
    safe_arguments=...,
    filler_hint=...,
)
```

The engine adds the tool by unique ID, renders the full active context, and emits `StartFiller` or `UpdateFiller`.

### Progress

`ToolCallProgress` updates only its matching active call. The filler strategy receives all current tools plus the latest safe progress and recent filler history.

### Tool finish

- Unknown calls produce `IgnoreEvent` and do not decrement another tool.
- If tools remain, the engine renders `UpdateFiller` from the reduced context.
- If no tools remain, it emits `StopFiller`.

### Cancellation

Interruption clears active tool context and records the generation as cancelled. Late tool progress/results produce `IgnoreEvent(reason="stale_generation")`.

## Host execution contract

The minimum host protocol is:

```python
class GatekeeperHost(Protocol):
    async def execute(self, action: GatekeeperOutput) -> None: ...
```

The host maps actions to native behavior. After filler playback actually begins
or ends, it reports `FillerSpeechStarted` or `FillerSpeechStopped`; requesting a
filler and emitting audio are intentionally different facts.

| Gatekeeper action | Typical host operation |
|---|---|
| `StartAgentTurn` | Start framework run for committed user text |
| `InterruptTurn` | Cancel/close the matching framework generation |
| `FlushAudio` | Drop or invalidate queued audio for that generation |
| `StartFiller` | Submit filler text to the host TTS path |
| `UpdateFiller` | Replace or enqueue updated filler at a safe boundary |
| `StopFiller` | Cancel filler synthesis/playback for the generation |
| `ContinueSpeech` | No destructive action; retain current playback |
| `WaitForFinalTranscript` | Hold destructive action until final STT evidence |

The host must not implement `InterruptTurn` as output suppression alone. It should cancel native agent work when supported and ensure late native events retain the old generation ID.

## Ordering and concurrency

`GatekeeperEngine.handle()` mutates one event at a time. Callers invoking it directly must serialize events for the same engine instance. `AsyncGatekeeperRuntime` supplies a bounded queue and sequential execution.

For greater concurrency, use one runtime per session or add an integration-level dispatcher that preserves ordering within each `session_id`.

Host action execution is ordered. For a command during filler, `StopFiller` is executed before `InterruptTurn`, which is executed before `FlushAudio` and replacement-turn startup.

## Safety boundary for spoken tool context

Only place user-safe content in:

- `user_visible_action`;
- `safe_arguments`;
- `ToolCallProgress.message`;
- `filler_hint`.

Do not forward arbitrary tool arguments, credentials, internal hostnames, raw database rows, prompts, or exception text into speech events.

## Degradation

- Unstable or empty transcript input is ignored.
- Missing optional semantic dependencies should select a deterministic classifier rather than break core imports.
- A filler strategy may return `None`; silence is preferable to unsafe or repetitive filler.
- Invalid or stale tool events are ignored without corrupting active state.
- Host execution failures surface through `AsyncGatekeeperRuntime` and stop ordered processing rather than silently skipping actions.
