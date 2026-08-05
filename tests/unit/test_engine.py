"""Deterministic contract tests for the framework-neutral engine."""

from __future__ import annotations

import asyncio

from acoustic_gatekeeper.actions import (
    ContinueSpeech,
    FlushAudio,
    IgnoreEvent,
    InterruptTurn,
    StartAgentTurn,
    StartFiller,
    StopFiller,
    UpdateFiller,
    WaitForFinalTranscript,
)
from acoustic_gatekeeper.classification.base import BargeInDecision
from acoustic_gatekeeper.engine import GatekeeperEngine
from acoustic_gatekeeper.events import (
    AgentSpeechStarted,
    AgentSpeechStopped,
    AgentTurnFinished,
    AgentTurnStarted,
    FillerSpeechStarted,
    SessionClosed,
    ToolCallFinished,
    ToolCallProgress,
    ToolCallStarted,
    UserSpeechFinal,
    UserSpeechPartial,
)

SESSION = "session-1"
TURN = "turn-1"
GENERATION = "generation-1"


def handle(engine: GatekeeperEngine, event):
    return asyncio.run(engine.handle(event))


def begin_speaking(engine: GatekeeperEngine) -> None:
    assert handle(
        engine,
        AgentTurnStarted(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    ) == ()
    assert handle(
        engine,
        AgentSpeechStarted(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    ) == ()


def tool_started(
    *,
    call_id: str,
    action: str,
    event_id: str | None = None,
) -> ToolCallStarted:
    kwargs = {} if event_id is None else {"event_id": event_id}
    return ToolCallStarted(
        session_id=SESSION,
        turn_id=TURN,
        generation_id=GENERATION,
        tool_call_id=call_id,
        tool_name="lookup",
        user_visible_action=action,
        **kwargs,
    )


def test_first_final_starts_turn_without_interrupting() -> None:
    engine = GatekeeperEngine()
    actions = handle(
        engine,
        UserSpeechFinal(session_id=SESSION, text="Where is my order?"),
    )
    assert len(actions) == 1
    assert isinstance(actions[0], StartAgentTurn)


def test_empty_final_is_ignored() -> None:
    engine = GatekeeperEngine()
    actions = handle(engine, UserSpeechFinal(session_id=SESSION, text="  "))
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "empty_transcript"


def test_unstable_partial_is_ignored() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    actions = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="actually", is_stable=False),
    )
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "unstable_partial"


def test_backchannel_with_punctuation_continues_speech() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    actions = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="Yeah!", is_stable=True),
    )
    assert actions == (ContinueSpeech(session_id=SESSION, reason="backchannel"),)


def test_multiword_backchannel_continues_speech() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    actions = handle(
        engine,
        UserSpeechFinal(session_id=SESSION, text="Got it."),
    )
    assert isinstance(actions[0], ContinueSpeech)
    assert actions[0].reason == "final_backchannel"


def test_command_interrupts_once_and_flushes_generation() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    first = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="Stop and change that", is_stable=True),
    )
    assert [type(action) for action in first] == [InterruptTurn, FlushAudio]

    second = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="Stop", is_stable=True),
    )
    assert isinstance(second[0], ContinueSpeech)
    assert second[0].reason == "no_interruptible_audio"


def test_command_final_interrupts_and_starts_new_turn() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    actions = handle(
        engine,
        UserSpeechFinal(session_id=SESSION, text="Actually, check blue."),
    )
    assert [type(action) for action in actions] == [
        InterruptTurn,
        FlushAudio,
        StartAgentTurn,
    ]


def test_final_command_interrupts_active_generation_even_before_audio_starts() -> None:
    engine = GatekeeperEngine()
    handle(
        engine,
        AgentTurnStarted(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    )
    actions = handle(
        engine,
        UserSpeechFinal(session_id=SESSION, text="Change the request"),
    )
    assert [type(action) for action in actions] == [
        InterruptTurn,
        FlushAudio,
        StartAgentTurn,
    ]


def test_final_after_partial_interrupt_only_starts_replacement_turn() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    partial_actions = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="Actually stop", is_stable=True),
    )
    assert [type(action) for action in partial_actions] == [InterruptTurn, FlushAudio]

    final_actions = handle(
        engine,
        UserSpeechFinal(session_id=SESSION, text="Actually stop"),
    )
    assert len(final_actions) == 1
    assert isinstance(final_actions[0], StartAgentTurn)


class AmbiguousClassifier:
    async def classify(self, text, context=None):
        del text, context
        return BargeInDecision.AMBIGUOUS


def test_ambiguous_partial_waits_for_final() -> None:
    engine = GatekeeperEngine(classifier=AmbiguousClassifier())
    begin_speaking(engine)
    actions = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="okay but", is_stable=True),
    )
    assert actions == (WaitForFinalTranscript(session_id=SESSION),)


def test_tool_start_emits_contextual_filler() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    actions = handle(
        engine,
        tool_started(call_id="call-1", action="checking current inventory"),
    )
    assert len(actions) == 1
    assert isinstance(actions[0], StartFiller)
    assert "checking current inventory" in actions[0].text
    assert actions[0].tool_call_ids == ("call-1",)


def test_two_same_name_tools_are_tracked_by_unique_call_id() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    actions = handle(
        engine,
        tool_started(call_id="call-2", action="checking delivery options"),
    )
    assert isinstance(actions[0], UpdateFiller)
    assert actions[0].tool_call_ids == ("call-1", "call-2")
    assert "inventory" in actions[0].text
    assert "delivery" in actions[0].text


def test_duplicate_tool_call_is_ignored() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    actions = handle(
        engine,
        tool_started(call_id="call-1", action="checking inventory again"),
    )
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "duplicate_tool_call"


def test_progress_updates_filler_from_live_tool_context() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    actions = handle(
        engine,
        ToolCallProgress(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
            tool_call_id="call-1",
            message="comparing nearby warehouses",
        ),
    )
    assert isinstance(actions[0], UpdateFiller)
    assert "comparing nearby warehouses" in actions[0].text


def test_finishing_one_tool_removes_only_that_context() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    handle(engine, tool_started(call_id="call-2", action="checking delivery"))
    actions = handle(
        engine,
        ToolCallFinished(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
            tool_call_id="call-1",
        ),
    )
    assert isinstance(actions[0], UpdateFiller)
    assert actions[0].tool_call_ids == ("call-2",)
    state = engine.get_session_state(SESSION)
    assert state is not None
    assert tuple(state.active_tools) == ("call-2",)


def test_finishing_last_tool_stops_filler() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    actions = handle(
        engine,
        ToolCallFinished(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
            tool_call_id="call-1",
        ),
    )
    assert isinstance(actions[0], StopFiller)
    assert actions[0].reason == "all_tools_finished"


def test_unknown_tool_result_does_not_change_count() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    actions = handle(
        engine,
        ToolCallFinished(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
            tool_call_id="missing",
        ),
    )
    assert isinstance(actions[0], IgnoreEvent)
    state = engine.get_session_state(SESSION)
    assert state is not None
    assert tuple(state.active_tools) == ("call-1",)


def test_barge_in_during_filler_stops_filler_and_clears_tools() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    actions = handle(
        engine,
        UserSpeechFinal(session_id=SESSION, text="Check the blue one instead"),
    )
    assert [type(action) for action in actions] == [
        StopFiller,
        InterruptTurn,
        FlushAudio,
        StartAgentTurn,
    ]
    state = engine.get_session_state(SESSION)
    assert state is not None
    assert state.active_tools == ()


def test_stable_command_partial_interrupts_after_host_starts_filler_audio() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    handle(
        engine,
        FillerSpeechStarted(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    )
    actions = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="stop", is_stable=True),
    )
    assert [type(action) for action in actions] == [
        StopFiller,
        InterruptTurn,
        FlushAudio,
    ]


def test_late_tool_result_from_cancelled_generation_is_ignored() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, tool_started(call_id="call-1", action="checking inventory"))
    handle(engine, UserSpeechFinal(session_id=SESSION, text="Stop"))
    actions = handle(
        engine,
        ToolCallFinished(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
            tool_call_id="call-1",
        ),
    )
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "stale_generation"


def test_duplicate_event_id_is_idempotently_ignored() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    event = tool_started(
        call_id="call-1",
        action="checking inventory",
        event_id="same-event",
    )
    handle(engine, event)
    actions = handle(engine, event)
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "duplicate_event"


def test_stale_speech_event_cannot_reactivate_cancelled_generation() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(engine, UserSpeechFinal(session_id=SESSION, text="Stop"))
    actions = handle(
        engine,
        AgentSpeechStarted(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    )
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "stale_generation"


def test_speech_stop_makes_next_partial_non_interrupting() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(
        engine,
        AgentSpeechStopped(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    )
    actions = handle(
        engine,
        UserSpeechPartial(session_id=SESSION, text="stop", is_stable=True),
    )
    assert isinstance(actions[0], ContinueSpeech)
    assert actions[0].reason == "no_interruptible_audio"


def test_session_close_removes_all_state() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    assert engine.active_session_count == 1
    handle(engine, SessionClosed(session_id=SESSION))
    assert engine.active_session_count == 0


def test_turn_finished_clears_generation_state() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    handle(
        engine,
        AgentSpeechStopped(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    )
    assert handle(
        engine,
        AgentTurnFinished(
            session_id=SESSION,
            turn_id=TURN,
            generation_id=GENERATION,
        ),
    ) == ()
    state = engine.get_session_state(SESSION)
    assert state is not None
    assert state.active_turn_id is None
    assert state.active_generation_id is None


def test_new_turn_cannot_overwrite_active_speaking_turn() -> None:
    engine = GatekeeperEngine()
    begin_speaking(engine)
    actions = handle(
        engine,
        AgentTurnStarted(
            session_id=SESSION,
            turn_id="turn-2",
            generation_id="generation-2",
        ),
    )
    assert isinstance(actions[0], IgnoreEvent)
    assert actions[0].reason == "active_turn_not_finished"


def test_cancelled_generation_history_is_bounded() -> None:
    engine = GatekeeperEngine(cancelled_generation_limit=2)
    for index in range(3):
        turn_id = f"turn-{index}"
        generation_id = f"generation-{index}"
        handle(
            engine,
            AgentTurnStarted(
                session_id=SESSION,
                turn_id=turn_id,
                generation_id=generation_id,
            ),
        )
        handle(
            engine,
            AgentSpeechStarted(
                session_id=SESSION,
                turn_id=turn_id,
                generation_id=generation_id,
            ),
        )
        handle(
            engine,
            UserSpeechPartial(session_id=SESSION, text="stop", is_stable=True),
        )

    state = engine.get_session_state(SESSION)
    assert state is not None
    assert state.cancelled_generations == ("generation-1", "generation-2")
