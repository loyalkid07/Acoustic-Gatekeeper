"""Typed, provider-neutral actions emitted by :class:`GatekeeperEngine`."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True, kw_only=True)
class GatekeeperAction:
    session_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ContinueSpeech(GatekeeperAction):
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class WaitForFinalTranscript(GatekeeperAction):
    reason: str = "ambiguous_partial"


@dataclass(frozen=True, slots=True, kw_only=True)
class StartAgentTurn(GatekeeperAction):
    """Ask the host agent runtime to begin a turn for a committed utterance."""

    utterance_id: str
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class InterruptTurn(GatekeeperAction):
    turn_id: str
    generation_id: str
    reason: str = "user_command"


@dataclass(frozen=True, slots=True, kw_only=True)
class FlushAudio(GatekeeperAction):
    generation_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class StartFiller(GatekeeperAction):
    turn_id: str
    generation_id: str
    text: str
    tool_call_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class UpdateFiller(GatekeeperAction):
    turn_id: str
    generation_id: str
    text: str
    tool_call_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class StopFiller(GatekeeperAction):
    turn_id: str
    generation_id: str
    reason: str


@dataclass(frozen=True, slots=True, kw_only=True)
class IgnoreEvent(GatekeeperAction):
    reason: str
    event_id: str | None = None


GatekeeperOutput = (
    ContinueSpeech
    | WaitForFinalTranscript
    | StartAgentTurn
    | InterruptTurn
    | FlushAudio
    | StartFiller
    | UpdateFiller
    | StopFiller
    | IgnoreEvent
)
