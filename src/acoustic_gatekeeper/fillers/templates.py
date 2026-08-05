"""Deterministic, context-aware filler rendering with repetition control."""

from __future__ import annotations

import re

from acoustic_gatekeeper.fillers.base import FillerContext, FillerToolContext

_TRAILING = re.compile(r"[\s.!?,;:]+$")


def _clean_fragment(value: str) -> str:
    return _TRAILING.sub("", value.strip())


def _sentence(fragment: str) -> str:
    fragment = fragment.strip()
    if not fragment:
        return fragment
    return fragment if fragment[-1] in ".!?" else f"{fragment}."


class TemplateFillerStrategy:
    """Render safe filler from current tool actions and progress.

    The strategy is intentionally deterministic so it is fast, testable, and
    available without an LLM.  A host may inject a different strategy when it
    wants model-generated or locale-specific language.
    """

    def __init__(
        self,
        *,
        fallback: str = "Let me work on that for a moment.",
        avoid_recent: int = 2,
    ) -> None:
        if avoid_recent < 0:
            raise ValueError("avoid_recent must be >= 0")
        self._fallback = _sentence(fallback)
        self._avoid_recent = avoid_recent

    async def render(self, context: FillerContext) -> str | None:
        if not context.active_tools:
            return None

        candidates = self._candidates(context.active_tools)
        excluded = (
            set(context.recent_fillers[-self._avoid_recent :])
            if self._avoid_recent
            else set()
        )
        for candidate in candidates:
            if candidate and candidate not in excluded:
                return candidate

        # Repetition is worse than a brief silence. A progress event or context
        # change will produce a new candidate later.
        return None

    def _candidates(self, tools: tuple[FillerToolContext, ...]) -> tuple[str, ...]:
        progress = [_clean_fragment(t.latest_progress or "") for t in tools]
        progress = [item for item in progress if item]
        hints = [_clean_fragment(t.filler_hint or "") for t in tools]
        hints = [item for item in hints if item]
        actions = [_clean_fragment(t.user_visible_action) for t in tools]
        actions = [item for item in actions if item]

        candidates: list[str] = []
        if progress:
            candidates.append(_sentence(f"I'm {self._join(progress)}"))
        if hints:
            candidates.append(_sentence(self._join(hints)))
        if actions:
            candidates.append(_sentence(f"I'm {self._join(actions)}"))
            candidates.append(_sentence(f"I'm still {self._join(actions)}"))
        candidates.append(self._fallback)
        return tuple(dict.fromkeys(candidates))

    @staticmethod
    def _join(fragments: list[str]) -> str:
        if len(fragments) == 1:
            return fragments[0]
        if len(fragments) == 2:
            return f"{fragments[0]} and {fragments[1]}"
        return f"{', '.join(fragments[:-1])}, and {fragments[-1]}"
