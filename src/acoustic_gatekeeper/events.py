"""Framework-neutral events consumed by :class:`GatekeeperEngine`.

Framework adapters translate their native callbacks or stream events into these
small immutable value objects.  The core engine intentionally knows nothing
about AgentVault, LangGraph, LiveKit, Pipecat, STT vendors, or media transport.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any
from uuid import uuid4


def _event_id() -> str:
    return uuid4().hex


def _freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Return a shallow, immutable copy suitable for an event payload."""

    return MappingProxyType(dict(value or {}))


@dataclass(frozen=True, slots=True, kw_only=True)
class GatekeeperEvent:
    """Base event carrying session scope and an idempotency key."""

    session_id: str
    event_id: str = field(default_factory=_event_id)

    def __post_init__(self) -> None:
        if not self.session_id.strip():
            raise ValueError("session_id must not be empty")
        if not self.event_id.strip():
            raise ValueError("event_id must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class UserSpeechPartial(GatekeeperEvent):
    text: str
    is_stable: bool
    confidence: float | None = None
    locale: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class UserSpeechFinal(GatekeeperEvent):
    text: str
    utterance_id: str = field(default_factory=_event_id)
    confidence: float | None = None
    locale: str | None = None

    def __post_init__(self) -> None:
        super(UserSpeechFinal, self).__post_init__()
        if not self.utterance_id.strip():
            raise ValueError("utterance_id must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentTurnStarted(GatekeeperEvent):
    turn_id: str
    generation_id: str

    def __post_init__(self) -> None:
        super(AgentTurnStarted, self).__post_init__()
        if not self.turn_id.strip() or not self.generation_id.strip():
            raise ValueError("turn_id and generation_id must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSpeechStarted(AgentTurnStarted):
    """The host has begun emitting interruptible agent audio."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentSpeechStopped(AgentTurnStarted):
    """The host has stopped emitting agent audio for this generation."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentTurnFinished(AgentTurnStarted):
    """The host has fully completed this agent generation."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FillerSpeechStarted(AgentTurnStarted):
    """The host has begun emitting filler audio for this generation."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FillerSpeechStopped(AgentTurnStarted):
    """The host has stopped emitting filler audio for this generation."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallStarted(AgentTurnStarted):
    tool_call_id: str
    tool_name: str
    user_visible_action: str
    safe_arguments: Mapping[str, Any] = field(default_factory=dict)
    filler_hint: str | None = None

    def __post_init__(self) -> None:
        super(ToolCallStarted, self).__post_init__()
        if not self.tool_call_id.strip() or not self.tool_name.strip():
            raise ValueError("tool_call_id and tool_name must not be empty")
        if not self.user_visible_action.strip():
            raise ValueError("user_visible_action must not be empty")
        object.__setattr__(self, "safe_arguments", _freeze_mapping(self.safe_arguments))


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallProgress(AgentTurnStarted):
    tool_call_id: str
    message: str

    def __post_init__(self) -> None:
        super(ToolCallProgress, self).__post_init__()
        if not self.tool_call_id.strip() or not self.message.strip():
            raise ValueError("tool_call_id and message must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCallFinished(AgentTurnStarted):
    tool_call_id: str

    def __post_init__(self) -> None:
        super(ToolCallFinished, self).__post_init__()
        if not self.tool_call_id.strip():
            raise ValueError("tool_call_id must not be empty")


@dataclass(frozen=True, slots=True, kw_only=True)
class TurnCancelled(AgentTurnStarted):
    reason: str = "cancelled_by_host"


@dataclass(frozen=True, slots=True, kw_only=True)
class SessionClosed(GatekeeperEvent):
    reason: str = "session_closed"


GatekeeperInput = (
    UserSpeechPartial
    | UserSpeechFinal
    | AgentTurnStarted
    | AgentSpeechStarted
    | AgentSpeechStopped
    | AgentTurnFinished
    | FillerSpeechStarted
    | FillerSpeechStopped
    | ToolCallStarted
    | ToolCallProgress
    | ToolCallFinished
    | TurnCancelled
    | SessionClosed
)
