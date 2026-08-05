"""Classifier contract and shared decision/context types."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class BargeInDecision(StrEnum):
    BACKCHANNEL = "backchannel"
    AMBIGUOUS = "ambiguous"
    COMMAND = "command"


@dataclass(frozen=True, slots=True)
class ConversationContext:
    agent_speaking: bool
    filler_speaking: bool
    transition_in_progress: bool
    active_tool_count: int
    locale: str | None = None

    @property
    def interruptible_audio_active(self) -> bool:
        return self.agent_speaking or self.filler_speaking


class BargeInClassifier(Protocol):
    async def classify(
        self,
        text: str,
        context: ConversationContext | None = None,
    ) -> BargeInDecision:
        """Classify committed or stable user speech."""
        ...
