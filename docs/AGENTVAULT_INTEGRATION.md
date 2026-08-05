# AgentVault Integration Contract

This is the first reference integration for Acoustic Gatekeeper. AgentVault remains responsible for agent execution; Acoustic Gatekeeper remains responsible for conversational interruption and filler policy.

## Required AgentVault event fields

Every structured event should carry a stable native `event_id` when replay is possible. Tool lifecycle events must carry a unique `tool_call_id`:

```json
{
  "event_id": "event-42",
  "type": "reasoning_step",
  "data": {
    "type": "tool_call",
    "tool_call_id": "call-17",
    "tool": "inventory_lookup",
    "user_visible_action": "checking current inventory",
    "safe_arguments": {
      "product": "blue model"
    },
    "filler": "Let me check current inventory"
  }
}
```

Progress:

```json
{
  "event_id": "event-43",
  "type": "reasoning_step",
  "data": {
    "type": "tool_progress",
    "tool_call_id": "call-17",
    "message": "comparing nearby warehouses"
  }
}
```

Completion:

```json
{
  "event_id": "event-44",
  "type": "reasoning_step",
  "data": {
    "type": "tool_result",
    "tool_call_id": "call-17"
  }
}
```

Tool names are not call IDs. Two concurrent invocations of `inventory_lookup` must have different `tool_call_id` values.

## Safe spoken context

AgentVault must distinguish raw execution data from user-safe speech context:

- `args`: internal tool arguments; never forwarded automatically;
- `safe_arguments`: explicitly sanitized values allowed in filler strategies;
- `user_visible_action`: short present-participle description such as “checking inventory”;
- `message`: safe progress text, not raw logs or exception content;
- `filler`: optional pre-rendered hint.

Acoustic Gatekeeper ignores raw `args`. If `user_visible_action` is absent, the adapter uses the generic “working on that request” rather than exposing the internal tool name.

## Per-turn adapter

Create an adapter when AgentVault begins a generation:

```python
from acoustic_gatekeeper.adapters import AgentVaultEventAdapter

adapter = AgentVaultEventAdapter(
    session_id=session_id,
    turn_id=turn_id,
    generation_id=generation_id,
)
```

For every AgentVault structured event:

```python
gatekeeper_event = adapter.translate(agentvault_event)
if gatekeeper_event is not None:
    await runtime.publish(gatekeeper_event)
```

Token events are not consumed by this adapter. They continue through the application’s normal sentence/TTS path and retain the same `generation_id` at the host boundary.

## Tool-side telemetry

When a local AgentVault tool accepts a `TelemetryContextPipe`, the integration consumes its safe traces and attaches identity:

```python
trace = await pipe.next_trace(wait_seconds=0.25)
if trace is not None:
    event = adapter.translate_trace(
        tool_call_id=tool_call_id,
        message=trace,
        event_id=trace_event_id,
    )
    await runtime.publish(event)
```

The consuming task must be cancelled when the tool finishes or its generation is interrupted. Do not allow a telemetry consumer from an old generation to publish under a new adapter.

## Host action mapping

An AgentVault voice host implements `GatekeeperHost.execute()`.

### `StartAgentTurn`

1. Allocate a new `turn_id` and `generation_id`.
2. Publish `AgentTurnStarted`.
3. Start AgentVault’s structured event stream for the committed user text.
4. Tag all tokens, tools, telemetry, and audio with that generation.

### `InterruptTurn`

1. Cancel/close the matching AgentVault stream or task.
2. Cancel local telemetry consumers for that generation.
3. Ensure late native results retain the old generation ID.
4. Publish `TurnCancelled` only for host-originated cancellation; the engine already records generations it requested to interrupt.

Output suppression alone is insufficient. The host should stop actual AgentVault work when its execution API supports cancellation.

### `FlushAudio`

Invalidate queued audio tagged with the action’s `generation_id`. The Voice Media Server or host owns the mechanism; Acoustic Gatekeeper does not reach into its queue.

### `StartFiller` / `UpdateFiller`

Send the supplied text through the existing host TTS path using the current generation ID. Publish `FillerSpeechStarted` when playback actually begins. An update should replace or follow the current phrase only at a safe synthesis/playback boundary.

### `StopFiller`

Cancel pending filler synthesis/playback for the matching generation and publish `FillerSpeechStopped` after audio stops.

### Agent response lifecycle

Publish `AgentSpeechStarted` when real response audio begins, `AgentSpeechStopped` when it ends, and `AgentTurnFinished` when AgentVault has fully completed the generation.

## Cancellation correctness

The integration must prove:

1. A user command cancels the matching AgentVault generation.
2. The final transcript starts exactly one replacement turn.
3. Late token/tool/progress events remain labeled with the old generation.
4. Acoustic Gatekeeper ignores those stale events.
5. No old audio is emitted after `FlushAudio` completes.
6. Same-name concurrent tools remain distinct.
7. Session shutdown cancels AgentVault, telemetry, filler, and audio tasks.

## Minimum live acceptance scenario

1. Start an AgentVault turn that invokes inventory and shipping tools concurrently.
2. Confirm `StartFiller` then `UpdateFiller` reflects both calls.
3. Emit a live progress trace and confirm the filler updates.
4. Say “mm-hmm, right” during actual playback and confirm no cancellation.
5. Say “actually, check the blue model” and confirm cancellation plus flush.
6. Allow an old tool to return late and confirm it is ignored.
7. Confirm the replacement AgentVault turn completes and the session closes cleanly.

Record command-to-audio-stop and filler-start timestamps at the host boundary. Those measurements—not core unit tests—support realtime resume claims.
