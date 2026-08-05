"""AgentVault structured-event translation.

The adapter handles only tool lifecycle and progress. Token deltas remain on
the host application's normal AgentVault → TTS path.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from acoustic_gatekeeper.events import (
    GatekeeperInput,
    ToolCallFinished,
    ToolCallProgress,
    ToolCallStarted,
)

logger = logging.getLogger(__name__)


class AgentVaultEventAdapter:
    """Translate AgentVault structured events into core Gatekeeper events.

    A unique ``tool_call_id`` (or ``call_id``) is required so concurrent calls
    to the same tool cannot overwrite one another.
    """

    def __init__(
        self,
        *,
        session_id: str,
        turn_id: str,
        generation_id: str,
        strict: bool = True,
    ) -> None:
        self.session_id = session_id
        self.turn_id = turn_id
        self.generation_id = generation_id
        self.strict = strict

    def translate(self, event: Mapping[str, Any]) -> GatekeeperInput | None:
        if event.get("type") != "reasoning_step":
            return None
        data = event.get("data") or {}
        if not isinstance(data, Mapping):
            return self._invalid("AgentVault event data must be a mapping")

        step_type = data.get("type")
        event_kwargs = self._event_kwargs(event, data)
        if step_type == "tool_call":
            call_id = self._call_id(data)
            if call_id is None:
                return None
            tool_name = str(data.get("tool") or "").strip()
            if not tool_name:
                return self._invalid("tool_call event is missing tool name")
            action = str(
                data.get("user_visible_action")
                or data.get("action")
                or "working on that request"
            ).strip()
            # Raw tool arguments may contain secrets or internal identifiers.
            # Only an explicitly sanitized mapping crosses the speech boundary.
            raw_args = data.get("safe_arguments", {})
            safe_args = raw_args if isinstance(raw_args, Mapping) else {}
            filler = data.get("filler")
            return ToolCallStarted(
                session_id=self.session_id,
                turn_id=self.turn_id,
                generation_id=self.generation_id,
                tool_call_id=call_id,
                tool_name=tool_name,
                user_visible_action=action,
                safe_arguments=safe_args,
                filler_hint=str(filler).strip() if filler else None,
                **event_kwargs,
            )

        if step_type in {"tool_progress", "tool_trace"}:
            call_id = self._call_id(data)
            if call_id is None:
                return None
            message = str(data.get("message") or data.get("progress") or "").strip()
            if not message:
                return self._invalid("tool progress event is missing message")
            return ToolCallProgress(
                session_id=self.session_id,
                turn_id=self.turn_id,
                generation_id=self.generation_id,
                tool_call_id=call_id,
                message=message,
                **event_kwargs,
            )

        if step_type == "tool_result":
            call_id = self._call_id(data)
            if call_id is None:
                return None
            return ToolCallFinished(
                session_id=self.session_id,
                turn_id=self.turn_id,
                generation_id=self.generation_id,
                tool_call_id=call_id,
                **event_kwargs,
            )

        return None

    def translate_trace(
        self,
        *,
        tool_call_id: str,
        message: str,
        event_id: str | None = None,
    ) -> ToolCallProgress:
        """Translate a TelemetryContextPipe trace into a progress event."""

        if not tool_call_id.strip() or not message.strip():
            raise ValueError("tool_call_id and message must not be empty")
        kwargs = {"event_id": event_id} if event_id else {}
        return ToolCallProgress(
            session_id=self.session_id,
            turn_id=self.turn_id,
            generation_id=self.generation_id,
            tool_call_id=tool_call_id.strip(),
            message=message.strip(),
            **kwargs,
        )

    def _call_id(self, data: Mapping[str, Any]) -> str | None:
        value = data.get("tool_call_id") or data.get("call_id")
        if value is None or not str(value).strip():
            return self._invalid(
                "AgentVault tool events require a unique tool_call_id or call_id"
            )
        return str(value).strip()

    @staticmethod
    def _event_kwargs(
        event: Mapping[str, Any],
        data: Mapping[str, Any],
    ) -> dict[str, str]:
        event_id = event.get("event_id") or data.get("event_id")
        return {"event_id": str(event_id)} if event_id else {}

    def _invalid(self, message: str):
        if self.strict:
            raise ValueError(message)
        logger.warning("Ignoring invalid AgentVault event: %s", message)
        return None
