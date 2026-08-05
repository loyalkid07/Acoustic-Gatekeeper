"""Filler rendering contracts independent of TTS and agent frameworks."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class FillerToolContext:
    tool_call_id: str
    tool_name: str
    user_visible_action: str
    safe_arguments: Mapping[str, Any]
    latest_progress: str | None = None
    filler_hint: str | None = None


@dataclass(frozen=True, slots=True)
class FillerContext:
    session_id: str
    turn_id: str
    generation_id: str
    active_tools: tuple[FillerToolContext, ...]
    recent_fillers: tuple[str, ...]
    locale: str | None = None


class FillerStrategy(Protocol):
    async def render(self, context: FillerContext) -> str | None:
        """Return user-facing filler text, or ``None`` to remain silent."""
        ...
