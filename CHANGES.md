# Acoustic Gatekeeper — Changes

---

## 2026-08-05 — Framework-Neutral Middleware Refactor

- Added immutable normalized events and typed host actions.
- Added `GatekeeperEngine` with isolated session/turn/generation/tool state.
- Added deterministic lexical classification and pluggable classifier contract.
- Added context-aware, progress-aware, recency-aware filler strategy contract.
- Added bounded `AsyncGatekeeperRuntime` and host execution protocol.
- Replaced the provider-owning public `GatekeeperPipeline` with a thin runtime façade.
- Added strict AgentVault structured-event translation with unique tool-call IDs.
- Fixed duplicate/unmatched/stale tool handling and interruption cleanup.
- Fixed semantic ambiguity configuration, normalized fallback matching, and executor cleanup.
- Fixed PCM validation and fade endpoint/configuration behavior.
- Fixed telemetry thread emission, queue overflow, timeout reads, and type hints.
- Removed mandatory third-party dependencies from the core install.
- Made plain pytest work from the source checkout without an async pytest plugin.
- Replaced broad legacy coverage with 79 focused tests of the authoritative middleware architecture.
- Built wheel/sdist artifacts and verified the wheel through an isolated temporary install/import smoke test.
- Added a JSON-driven classifier evaluation harness with explicit smoke-fixture claim boundaries.
- Rewrote the README and added the authoritative middleware contract.

Older entries below describe the superseded provider-owning prototype and are retained as implementation history.

---

## Round 2 — Gap Remediation

### `src/acoustic_gatekeeper/pipeline/telemetry.py` — New
- **Created `TelemetryContextPipe`** per spec §4.3 (agentvault_gatekeeper_changes_spec). The injection was wired in `ToolRegistry.execute()` but the concrete class was never defined. Applications following the §8 startup sequence had nothing to import from `acoustic_gatekeeper`.
- **Added `make_pipe_factory()`** convenience constructor so the startup wiring is one line: `telemetry_pipe_factory=make_pipe_factory()`.
- In v1 `emit_trace()` buffers traces in an asyncio.Queue that nothing consumes. The queue exists so v2 can add Neural-Padding consumption without reopening `ToolRegistry` internals.

### `src/acoustic_gatekeeper/pipeline/state_machine.py` — Fix (Gap 2)
- **Fixed concurrent tool context update bug.** When a second tool fires during `TOOL_PADDING`, `tool_call_started()` now enqueues the current state even though the state doesn't change. This wakes up the lifecycle loop so it calls `update_contexts()` with the full expanded context dict. Without this, Neural-Padding would continue generating fillers for the first tool only, never seeing the second tool's context.

### `src/acoustic_gatekeeper/pipeline/gatekeeper.py` — Multi-turn refactor (Gap 4)
- **Replaced `agent_event_stream: AsyncGenerator` with `agent_fn: Callable[[str], AsyncGenerator]`.** The old parameter was a single-use generator constructed before the session started. After one turn (or after a barge-in), `_agent_response_loop` exited and the pipeline went permanently silent. A real voice session requires many turns on one connection.
- **Added `_utterance_queue: asyncio.Queue[str]`** to decouple the STT event loop (utterance producer) from the agent response loop (utterance consumer).
- **`_stt_event_loop` now pushes `FinalTranscript.text` to `_utterance_queue`** when the decision is `COMMAND`. This is the join point between the inbound (user speech) and outbound (agent response) paths.
- **`_agent_response_loop` is now an outer `while True` loop** that handles the full session lifetime: wait for utterance → call `agent_fn(text)` → process stream → repeat.
- **`_neural_padding_lifecycle_loop` extended** to handle the context-update case: when `TOOL_PADDING` arrives while already padding (second concurrent tool), calls `update_contexts()` instead of re-calling `start()`.

### `src/acoustic_gatekeeper/__init__.py` — Updated
- Added `TelemetryContextPipe` and `make_pipe_factory` to public API surface.

### `tests/unit/test_neural_padding.py` — New (Gap 3)
- 8 tests covering: lifecycle start/stop, `start()` idempotency (no double coroutine), `stop()` idempotency, critical regression guard that `tts.close()` is never called by the manager, `update_contexts()` propagation for the concurrent multi-tool scenario, and `update_contexts()` when not running (no-op).

---

## What to Check if Something Breaks

### Pipeline goes silent after first turn
- Symptom: agent responds once, then nothing.
- Look at: `_stt_event_loop` — confirm `FinalTranscript` events with `COMMAND` decision are pushing text to `_utterance_queue`. Check `classifier.classify()` is returning `COMMAND` for real user utterances.

### Concurrent tool padding shows wrong context
- Symptom: user hears single-tool filler even when two tools fire simultaneously.
- Look at: `state_machine.py tool_call_started()` — confirm the `TOOL_PADDING` branch enqueues a notification. Confirm `_neural_padding_lifecycle_loop` handles the `is_padding and was_padding` branch and calls `update_contexts()`.

### `ImportError: cannot import name 'TelemetryContextPipe' from 'acoustic_gatekeeper'`
- This was the pre-fix state. Confirm `pipeline/telemetry.py` exists and `__init__.py` imports from it.

---



## What Changed

### `src/acoustic_gatekeeper/pipeline/state_machine.py` — Full rewrite
- **Removed `LISTENING` state.** The spec defines exactly four states: `AGENT_SPEAKING`, `BACKCHANNEL_HALT`, `TOOL_PADDING`, `STREAM_TRANSITION`. `LISTENING` was an invention that diverged from the spec's transition matrix. The resting state between turns is `AGENT_SPEAKING`.
- **Replaced `asyncio.Event` pulse with `asyncio.Queue[GatekeeperState]`.** `Event.set()` followed by `Event.clear()` in `_set_state` is a pulse — any consumer that calls `wait()` after the pulse fires will block indefinitely. A `Queue`-based notification is level-triggered: each transition enqueues the new state once, consumers `get()` without races.
- **Removed `agent_started_speaking()` / `agent_stopped_speaking()`.** These methods have no equivalent in the spec's transition matrix. They were unused by the pipeline loops and existed only in the broken outbound loop logic.
- **Fixed `end_stream_transition()`.** Previously returned to `LISTENING` (non-existent). Now correctly returns to `AGENT_SPEAKING` and clears the `_is_flushing` circuit breaker.
- **Fixed `_exit_backchannel_halt()`.** Correctly routes to `TOOL_PADDING` if tools were queued during the halt, otherwise returns to `AGENT_SPEAKING`.
- **Added `get_active_tools()` read-only snapshot** for `NeuralPaddingManager`.

### `src/acoustic_gatekeeper/pipeline/gatekeeper.py` — Full rewrite
- **Added `audio_in: asyncio.Queue[bytes]` parameter** and `_audio_inbound_loop()` coroutine. Previously the `audio_in_queue` existed in `PipelineSession` but was never connected to the pipeline — PCM went straight to `stt.send_audio()`, bypassing the bounded queue entirely and voiding the backpressure contract.
- **Fixed `_audio_outbound_loop()` race condition.** Removed the broken `state_manager.state_changed.wait()` call. The outbound loop naturally blocks waiting at `_tts_queue.get()` — when `BACKCHANNEL_HALT` holds back new TTS synthesis, the queue drains to empty and the loop waits. No separate signalling needed.
- **Fixed `_neural_padding_lifecycle_loop()` race condition.** Removed the broken `state_changed.wait()` + `state_changed.clear()` pattern. Now consumes `state_manager.state_queue.get()` — race-free.
- **Added `STTProviderError` handling in `_stt_event_loop()`.** Previously, provider errors fell through silently. Now logged at `error` level with current state.
- **Added `pipeline.start()` method** to connect STT/TTS adapters before the task group launches.
- **Renamed `outbound_queue` → `audio_out`** parameter for consistency with `audio_in`.

### `src/acoustic_gatekeeper/pipeline/neural_padding.py` — Full rewrite
- **Removed `await self._tts_adapter.close()` from `finally` block.** The TTS adapter is shared with the main agent response path. Closing it in the padding finalizer killed the connection needed for the next utterance. Neural padding does not own the adapter; `GatekeeperPipeline` does.
- **Made `_run()` a continuous loop.** Previously it generated one phrase and stopped. Tool calls can take several seconds; one filler phrase (~1.5s) is insufficient. Now loops: generate phrase → stream PCM → generate next phrase → repeat until cancelled.
- **Added `update_contexts()` method.** Allows the lifecycle loop to push updated tool contexts into a running padding session when a second concurrent tool fires.
- **`start()` is idempotent on re-entry.** If called while already running, it updates `_tool_contexts` in place without restarting the coroutine.

### `src/acoustic_gatekeeper/pipeline/crossfader.py` — Additive
- **Added `apply_linear_fade(frame, fade_samples)`.** Fades a single PCM frame to silence. Required by the flush sequence when no zero-crossing is found and there is no target frame. Also required by tests (which were importing a non-existent function).
- **Fixed `Crossfader.splice_chunk()` fallback.** Now uses `apply_linear_fade` (fade to silence) instead of constructing a synthetic silence frame and calling `linear_crossfade` — the silence frame approach was functionally equivalent but semantically wrong per the spec's description of the flush sequence.

### `src/acoustic_gatekeeper/config.py` — Full rewrite
- **Switched from `pydantic.BaseModel` to `pydantic_settings.BaseSettings`.** Environment variables are now read automatically. No manual `os.getenv()` calls scattered through provider code.
- **Added missing fields:** `deepgram_api_key`, `elevenlabs_api_key`, `elevenlabs_model`, `elevenlabs_voice_id`, `stt_provider`, `tts_provider`, `deepgram_model`. These were absent but required by spec §13.

### `src/acoustic_gatekeeper/__init__.py` — New
Public API surface: exports `GatekeeperPipeline` and `GatekeeperConfig`.

### `src/acoustic_gatekeeper/pipeline/__init__.py` — New
### `src/acoustic_gatekeeper/stt/__init__.py` — New
### `src/acoustic_gatekeeper/tts/__init__.py` — New
### `src/acoustic_gatekeeper/classification/__init__.py` — New
### `src/acoustic_gatekeeper/adapters/__init__.py` — New
Package markers required for correct import resolution.

### `pyproject.toml`
Added `pydantic-settings>=2.0.0` dependency.

### `.env.example` — New
Documents all required and optional environment variables.

### `tests/` — Restructured
- Replaced broken `tests/test_gatekeeper.py` (imported non-existent `apply_linear_fade`; would fail at collection).
- Added `tests/unit/test_state_machine.py` — 17 test cases covering the full transition matrix, all forbidden transitions, concurrent tool counter, circuit breaker re-entry, and Queue notification correctness.
- Added `tests/unit/test_crossfader.py` — 11 test cases covering all three functions and the `Crossfader` class.
- Added `tests/unit/test_classifier.py` — 9 test cases covering lexicon fallback and semantic path with mock embeddings.

---

## Why

The previous implementation had six bugs that would produce incorrect runtime behaviour:
1. Wrong initial state (`LISTENING` → should be `AGENT_SPEAKING`) — transitions derived from the wrong resting state.
2. Race condition on `asyncio.Event` pulse in the outbound loop — could hang indefinitely after a state change.
3. Race condition on `asyncio.Event` pulse in the padding lifecycle loop — padding could fail to start or stop.
4. Neural padding closing the shared TTS adapter — killed the connection for the next turn.
5. Test file failing at collection (bad import).
6. `audio_in_queue` not wired into the pipeline — backpressure contract broken on the STT path.

---

## What to Check if Something Breaks

### Pipeline hangs after barge-in
- Symptom: audio stops, no new speech synthesised.
- Look at: `_audio_outbound_loop` — confirm `state_queue.get()` in the lifecycle loop is not blocking. Check `end_stream_transition()` is being called.

### Neural padding doesn't start
- Symptom: silence during tool calls instead of filler phrases.
- Look at: `_neural_padding_lifecycle_loop` — confirm `state_queue` is receiving `TOOL_PADDING`. Check `pipeline.start()` was called (adapters must be connected before `run()`).

### Neural padding crashes the TTS connection
- Symptom: no audio after tool completes.
- Look at: `neural_padding.py` `_run()` finally block — must NOT call `self._tts.close()`.

### Test collection fails
- Symptom: `ImportError` on `apply_linear_fade`.
- Look at: `tests/unit/test_crossfader.py` imports `apply_linear_fade` from `crossfader.py`. Confirm the function exists there.

---

## What Was Deliberately Not Changed

- `adapters/agentvault.py` — The `GatekeeperVoiceAdapter` and `sentence_chunks` implementations are correct. The local `sentence_chunks` duplicates `agentvault.voice.sentence_chunks` but the duplication is intentional to keep `acoustic_gatekeeper` independent of `agentvault` as a runtime dependency.
- `classification/semantic.py` — The semantic classifier logic is correct. The `ThreadPoolExecutor` with `max_workers=1` is intentional: the model is not thread-safe for concurrent inference.
- `stt/base.py` and `tts/base.py` — Abstract base classes are correct and complete per spec.
- Provider implementations (`deepgram.py`, `elevenlabs.py`) — Not changed; provider-level reconnect logic is out of scope for this audit.
