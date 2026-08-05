"""Internal per-session state for the framework-neutral engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from acoustic_gatekeeper.fillers.base import FillerToolContext


@dataclass(slots=True)
class ActiveTool:
    tool_call_id: str
    tool_name: str
    turn_id: str
    generation_id: str
    user_visible_action: str
    safe_arguments: Mapping[str, Any]
    filler_hint: str | None = None
    latest_progress: str | None = None

    def as_filler_context(self) -> FillerToolContext:
        return FillerToolContext(
            tool_call_id=self.tool_call_id,
            tool_name=self.tool_name,
            user_visible_action=self.user_visible_action,
            safe_arguments=self.safe_arguments,
            latest_progress=self.latest_progress,
            filler_hint=self.filler_hint,
        )


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    session_id: str
    active_turn_id: str | None
    active_generation_id: str | None
    agent_speaking: bool
    filler_active: bool
    filler_speaking: bool
    transition_in_progress: bool
    active_tools: tuple[str, ...]
    cancelled_generations: tuple[str, ...]
    recent_fillers: tuple[str, ...]


@dataclass(slots=True)
class SessionState:
    session_id: str
    active_turn_id: str | None = None
    active_generation_id: str | None = None
    agent_speaking: bool = False
    filler_active: bool = False
    filler_speaking: bool = False
    transition_in_progress: bool = False
    active_tools: dict[str, ActiveTool] = field(default_factory=dict)
    cancelled_generations: set[str] = field(default_factory=set)
    _cancelled_order: deque[str] = field(default_factory=deque)
    recent_fillers: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    processed_event_ids: set[str] = field(default_factory=set)
    _processed_order: deque[str] = field(default_factory=deque)
    max_processed_event_ids: int = 1024
    max_cancelled_generations: int = 256

    @property
    def interruptible_audio_active(self) -> bool:
        return self.agent_speaking or self.filler_speaking

    @property
    def active_generation_running(self) -> bool:
        return (
            self.active_generation_id is not None
            and self.active_generation_id not in self.cancelled_generations
        )

    def is_current(self, turn_id: str, generation_id: str) -> bool:
        return (
            self.active_turn_id == turn_id
            and self.active_generation_id == generation_id
            and generation_id not in self.cancelled_generations
        )

    def record_event(self, event_id: str) -> bool:
        """Return ``False`` for a duplicate; retain a bounded idempotency set."""

        if event_id in self.processed_event_ids:
            return False
        self.processed_event_ids.add(event_id)
        self._processed_order.append(event_id)
        while len(self._processed_order) > self.max_processed_event_ids:
            expired = self._processed_order.popleft()
            self.processed_event_ids.discard(expired)
        return True

    def clear_turn(self, *, cancelled: bool) -> None:
        generation_id = self.active_generation_id
        if cancelled and generation_id:
            self.mark_generation_cancelled(generation_id)
        self.agent_speaking = False
        self.filler_active = False
        self.filler_speaking = False
        self.transition_in_progress = cancelled
        self.active_tools.clear()

    def mark_generation_cancelled(self, generation_id: str) -> None:
        if generation_id in self.cancelled_generations:
            return
        self.cancelled_generations.add(generation_id)
        self._cancelled_order.append(generation_id)
        while len(self._cancelled_order) > self.max_cancelled_generations:
            expired = self._cancelled_order.popleft()
            self.cancelled_generations.discard(expired)

    def start_turn(self, turn_id: str, generation_id: str) -> None:
        self.active_turn_id = turn_id
        self.active_generation_id = generation_id
        self.agent_speaking = False
        self.filler_active = False
        self.filler_speaking = False
        self.transition_in_progress = False
        self.active_tools.clear()

    def finish_turn(self) -> None:
        self.active_turn_id = None
        self.active_generation_id = None
        self.agent_speaking = False
        self.filler_active = False
        self.filler_speaking = False
        self.transition_in_progress = False
        self.active_tools.clear()

    def snapshot(self) -> SessionSnapshot:
        return SessionSnapshot(
            session_id=self.session_id,
            active_turn_id=self.active_turn_id,
            active_generation_id=self.active_generation_id,
            agent_speaking=self.agent_speaking,
            filler_active=self.filler_active,
            filler_speaking=self.filler_speaking,
            transition_in_progress=self.transition_in_progress,
            active_tools=tuple(self.active_tools),
            cancelled_generations=tuple(sorted(self.cancelled_generations)),
            recent_fillers=tuple(self.recent_fillers),
        )
