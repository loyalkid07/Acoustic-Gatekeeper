"""Framework-neutral conversational policy engine.

The engine is deliberately side-effect free with respect to agent frameworks,
TTS, STT, and transport. It consumes normalized events and returns typed
actions for the host integration to execute.
"""

from __future__ import annotations

from acoustic_gatekeeper.actions import (
    ContinueSpeech,
    FlushAudio,
    GatekeeperOutput,
    IgnoreEvent,
    InterruptTurn,
    StartAgentTurn,
    StartFiller,
    StopFiller,
    UpdateFiller,
    WaitForFinalTranscript,
)
from acoustic_gatekeeper.classification.base import (
    BargeInClassifier,
    BargeInDecision,
    ConversationContext,
)
from acoustic_gatekeeper.classification.lexical import LexicalBackchannelClassifier
from acoustic_gatekeeper.events import (
    AgentSpeechStarted,
    AgentSpeechStopped,
    AgentTurnFinished,
    AgentTurnStarted,
    FillerSpeechStarted,
    FillerSpeechStopped,
    GatekeeperInput,
    SessionClosed,
    ToolCallFinished,
    ToolCallProgress,
    ToolCallStarted,
    TurnCancelled,
    UserSpeechFinal,
    UserSpeechPartial,
)
from acoustic_gatekeeper.fillers.base import FillerContext, FillerStrategy
from acoustic_gatekeeper.fillers.templates import TemplateFillerStrategy
from acoustic_gatekeeper.state import ActiveTool, SessionSnapshot, SessionState


class GatekeeperEngine:
    """Stateful middleware engine with isolated state per session."""

    def __init__(
        self,
        *,
        classifier: BargeInClassifier | None = None,
        filler_strategy: FillerStrategy | None = None,
        recent_filler_limit: int = 8,
        event_history_limit: int = 1024,
        cancelled_generation_limit: int = 256,
    ) -> None:
        if recent_filler_limit < 1:
            raise ValueError("recent_filler_limit must be >= 1")
        if event_history_limit < 1 or cancelled_generation_limit < 1:
            raise ValueError("history limits must be >= 1")
        self._classifier = classifier or LexicalBackchannelClassifier()
        self._filler_strategy = filler_strategy or TemplateFillerStrategy()
        self._recent_filler_limit = recent_filler_limit
        self._event_history_limit = event_history_limit
        self._cancelled_generation_limit = cancelled_generation_limit
        self._sessions: dict[str, SessionState] = {}

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    def get_session_state(self, session_id: str) -> SessionSnapshot | None:
        """Return an immutable diagnostic snapshot without exposing internals."""

        state = self._sessions.get(session_id)
        return state.snapshot() if state else None

    async def handle(self, event: GatekeeperInput) -> tuple[GatekeeperOutput, ...]:
        if isinstance(event, SessionClosed):
            return self._close_session(event)

        state = self._sessions.setdefault(
            event.session_id,
            SessionState(
                session_id=event.session_id,
                max_processed_event_ids=self._event_history_limit,
                max_cancelled_generations=self._cancelled_generation_limit,
            ),
        )
        state.recent_fillers = self._resize_recent_fillers(state)

        if not state.record_event(event.event_id):
            return (
                IgnoreEvent(
                    session_id=event.session_id,
                    event_id=event.event_id,
                    reason="duplicate_event",
                ),
            )

        if isinstance(event, UserSpeechPartial):
            return await self._on_partial(state, event)
        if isinstance(event, UserSpeechFinal):
            return await self._on_final(state, event)
        if isinstance(event, ToolCallStarted):
            return await self._on_tool_started(state, event)
        if isinstance(event, ToolCallProgress):
            return await self._on_tool_progress(state, event)
        if isinstance(event, ToolCallFinished):
            return await self._on_tool_finished(state, event)
        if isinstance(event, AgentSpeechStarted):
            return self._on_speech_started(state, event)
        if isinstance(event, AgentSpeechStopped):
            return self._on_speech_stopped(state, event)
        if isinstance(event, FillerSpeechStarted):
            return self._on_filler_speech_started(state, event)
        if isinstance(event, FillerSpeechStopped):
            return self._on_filler_speech_stopped(state, event)
        if isinstance(event, AgentTurnFinished):
            return self._on_turn_finished(state, event)
        if isinstance(event, TurnCancelled):
            return self._on_turn_cancelled(state, event)
        if isinstance(event, AgentTurnStarted):
            return self._on_turn_started(state, event)

        return (
            IgnoreEvent(
                session_id=event.session_id,
                event_id=event.event_id,
                reason="unsupported_event",
            ),
        )

    def _resize_recent_fillers(self, state: SessionState):
        if state.recent_fillers.maxlen == self._recent_filler_limit:
            return state.recent_fillers
        from collections import deque

        return deque(state.recent_fillers, maxlen=self._recent_filler_limit)

    async def _on_partial(
        self,
        state: SessionState,
        event: UserSpeechPartial,
    ) -> tuple[GatekeeperOutput, ...]:
        if not event.is_stable:
            return (
                IgnoreEvent(
                    session_id=event.session_id,
                    event_id=event.event_id,
                    reason="unstable_partial",
                ),
            )
        if not event.text.strip():
            return self._ignore(event, "empty_transcript")
        if not state.interruptible_audio_active:
            return (
                ContinueSpeech(
                    session_id=event.session_id,
                    reason="no_interruptible_audio",
                ),
            )

        decision = await self._classify(state, event.text, event.locale)
        if decision is BargeInDecision.BACKCHANNEL:
            return (
                ContinueSpeech(session_id=event.session_id, reason="backchannel"),
            )
        if decision is BargeInDecision.AMBIGUOUS:
            return (WaitForFinalTranscript(session_id=event.session_id),)
        return self._interrupt_actions(state, event.session_id)

    async def _on_final(
        self,
        state: SessionState,
        event: UserSpeechFinal,
    ) -> tuple[GatekeeperOutput, ...]:
        text = event.text.strip()
        if not text:
            return self._ignore(event, "empty_transcript")

        start = StartAgentTurn(
            session_id=event.session_id,
            utterance_id=event.utterance_id,
            text=text,
        )
        if not state.active_generation_running and not state.transition_in_progress:
            return (start,)
        if state.transition_in_progress:
            # A stable partial already interrupted the old generation. The
            # final transcript commits the replacement turn without emitting a
            # second interrupt/flush action.
            return (start,)

        decision = await self._classify(state, text, event.locale)
        if decision is not BargeInDecision.COMMAND:
            return (
                ContinueSpeech(
                    session_id=event.session_id,
                    reason="final_backchannel",
                ),
            )

        actions = list(self._interrupt_actions(state, event.session_id))
        if not any(isinstance(action, StartAgentTurn) for action in actions):
            actions.append(start)
        return tuple(actions)

    def _on_turn_started(
        self,
        state: SessionState,
        event: AgentTurnStarted,
    ) -> tuple[GatekeeperOutput, ...]:
        if state.active_generation_id == event.generation_id:
            return self._ignore(event, "turn_already_active")
        if state.interruptible_audio_active or state.filler_active or state.active_tools:
            return self._ignore(event, "active_turn_not_finished")
        state.start_turn(event.turn_id, event.generation_id)
        return ()

    def _on_turn_finished(
        self,
        state: SessionState,
        event: AgentTurnFinished,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        actions: list[GatekeeperOutput] = []
        if state.filler_active:
            actions.append(
                StopFiller(
                    session_id=event.session_id,
                    turn_id=event.turn_id,
                    generation_id=event.generation_id,
                    reason="turn_finished",
                )
            )
        state.finish_turn()
        return tuple(actions)

    def _on_speech_started(
        self,
        state: SessionState,
        event: AgentSpeechStarted,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        state.agent_speaking = True
        state.transition_in_progress = False
        return ()

    def _on_speech_stopped(
        self,
        state: SessionState,
        event: AgentSpeechStopped,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        state.agent_speaking = False
        return ()

    def _on_filler_speech_started(
        self,
        state: SessionState,
        event: FillerSpeechStarted,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        if not state.filler_active:
            return self._ignore(event, "filler_not_active")
        state.filler_speaking = True
        return ()

    def _on_filler_speech_stopped(
        self,
        state: SessionState,
        event: FillerSpeechStopped,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        state.filler_speaking = False
        return ()

    async def _on_tool_started(
        self,
        state: SessionState,
        event: ToolCallStarted,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        if event.tool_call_id in state.active_tools:
            return self._ignore(event, "duplicate_tool_call")

        state.active_tools[event.tool_call_id] = ActiveTool(
            tool_call_id=event.tool_call_id,
            tool_name=event.tool_name,
            turn_id=event.turn_id,
            generation_id=event.generation_id,
            user_visible_action=event.user_visible_action,
            safe_arguments=event.safe_arguments,
            filler_hint=event.filler_hint,
        )
        text = await self._render_filler(state)
        if text is None:
            return ()

        action_type = UpdateFiller if state.filler_active else StartFiller
        state.filler_active = True
        state.recent_fillers.append(text)
        return (
            action_type(
                session_id=event.session_id,
                turn_id=event.turn_id,
                generation_id=event.generation_id,
                text=text,
                tool_call_ids=tuple(state.active_tools),
            ),
        )

    async def _on_tool_progress(
        self,
        state: SessionState,
        event: ToolCallProgress,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        tool = state.active_tools.get(event.tool_call_id)
        if tool is None:
            return self._ignore(event, "unknown_tool_call")
        tool.latest_progress = event.message.strip()
        text = await self._render_filler(state)
        if text is None:
            return ()
        state.filler_active = True
        state.recent_fillers.append(text)
        return (
            UpdateFiller(
                session_id=event.session_id,
                turn_id=event.turn_id,
                generation_id=event.generation_id,
                text=text,
                tool_call_ids=tuple(state.active_tools),
            ),
        )

    async def _on_tool_finished(
        self,
        state: SessionState,
        event: ToolCallFinished,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        if state.active_tools.pop(event.tool_call_id, None) is None:
            return self._ignore(event, "unknown_tool_call")

        if not state.active_tools:
            if not state.filler_active:
                return ()
            state.filler_active = False
            state.filler_speaking = False
            return (
                StopFiller(
                    session_id=event.session_id,
                    turn_id=event.turn_id,
                    generation_id=event.generation_id,
                    reason="all_tools_finished",
                ),
            )

        text = await self._render_filler(state)
        if text is None:
            return ()
        state.recent_fillers.append(text)
        return (
            UpdateFiller(
                session_id=event.session_id,
                turn_id=event.turn_id,
                generation_id=event.generation_id,
                text=text,
                tool_call_ids=tuple(state.active_tools),
            ),
        )

    def _on_turn_cancelled(
        self,
        state: SessionState,
        event: TurnCancelled,
    ) -> tuple[GatekeeperOutput, ...]:
        if not state.is_current(event.turn_id, event.generation_id):
            return self._ignore(event, "stale_generation")
        actions: list[GatekeeperOutput] = []
        if state.filler_active:
            actions.append(
                StopFiller(
                    session_id=event.session_id,
                    turn_id=event.turn_id,
                    generation_id=event.generation_id,
                    reason=event.reason,
                )
            )
        state.clear_turn(cancelled=True)
        return tuple(actions)

    def _interrupt_actions(
        self,
        state: SessionState,
        session_id: str,
    ) -> tuple[GatekeeperOutput, ...]:
        if state.transition_in_progress:
            return (
                ContinueSpeech(
                    session_id=session_id,
                    reason="interruption_already_in_progress",
                ),
            )
        if not state.active_turn_id or not state.active_generation_id:
            return (
                ContinueSpeech(
                    session_id=session_id,
                    reason="no_active_generation",
                ),
            )

        turn_id = state.active_turn_id
        generation_id = state.active_generation_id
        actions: list[GatekeeperOutput] = []
        if state.filler_active:
            actions.append(
                StopFiller(
                    session_id=session_id,
                    turn_id=turn_id,
                    generation_id=generation_id,
                    reason="user_command",
                )
            )
        actions.extend(
            [
                InterruptTurn(
                    session_id=session_id,
                    turn_id=turn_id,
                    generation_id=generation_id,
                ),
                FlushAudio(session_id=session_id, generation_id=generation_id),
            ]
        )
        state.clear_turn(cancelled=True)
        return tuple(actions)

    async def _render_filler(self, state: SessionState) -> str | None:
        if not state.active_turn_id or not state.active_generation_id:
            return None
        tools = tuple(tool.as_filler_context() for tool in state.active_tools.values())
        context = FillerContext(
            session_id=state.session_id,
            turn_id=state.active_turn_id,
            generation_id=state.active_generation_id,
            active_tools=tools,
            recent_fillers=tuple(state.recent_fillers),
        )
        text = await self._filler_strategy.render(context)
        return text.strip() if text and text.strip() else None

    async def _classify(
        self,
        state: SessionState,
        text: str,
        locale: str | None,
    ) -> BargeInDecision:
        context = ConversationContext(
            agent_speaking=state.agent_speaking,
            filler_speaking=state.filler_speaking,
            transition_in_progress=state.transition_in_progress,
            active_tool_count=len(state.active_tools),
            locale=locale,
        )
        return await self._classifier.classify(text, context)

    def _close_session(self, event: SessionClosed) -> tuple[GatekeeperOutput, ...]:
        state = self._sessions.pop(event.session_id, None)
        if state is None:
            return self._ignore(event, "unknown_session")
        if state.filler_active and state.active_turn_id and state.active_generation_id:
            return (
                StopFiller(
                    session_id=event.session_id,
                    turn_id=state.active_turn_id,
                    generation_id=state.active_generation_id,
                    reason=event.reason,
                ),
            )
        return ()

    @staticmethod
    def _ignore(event: GatekeeperInput, reason: str) -> tuple[GatekeeperOutput, ...]:
        return (
            IgnoreEvent(
                session_id=event.session_id,
                event_id=event.event_id,
                reason=reason,
            ),
        )
