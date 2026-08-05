"""Fast deterministic classifier used by the zero-dependency core."""

from __future__ import annotations

import re

from acoustic_gatekeeper.classification.base import (
    BargeInDecision,
    ConversationContext,
)

DEFAULT_BACKCHANNELS: frozenset[str] = frozenset(
    {
        "ah",
        "alright",
        "cool",
        "got it",
        "hmm",
        "i see",
        "mhm",
        "mm hmm",
        "oh",
        "okay",
        "right",
        "sure",
        "uh huh",
        "wow",
        "yeah",
        "yep",
        "yes",
    }
)


_NON_WORD = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE = re.compile(r"\s+")


def normalize_utterance(text: str) -> str:
    """Normalize punctuation, hyphens, case, and repeated whitespace."""

    normalized = text.casefold().replace("-", " ").replace("’", "'")
    normalized = _NON_WORD.sub(" ", normalized)
    return _WHITESPACE.sub(" ", normalized).strip()


def is_backchannel_sequence(text: str, phrases: frozenset[str]) -> bool:
    """Return whether text can be segmented entirely into known phrases."""

    words = tuple(normalize_utterance(text).split())
    if not words:
        return False
    phrase_words = tuple(tuple(phrase.split()) for phrase in phrases if phrase)
    reachable = {0}
    for index in range(len(words)):
        if index not in reachable:
            continue
        for phrase in phrase_words:
            end = index + len(phrase)
            if words[index:end] == phrase:
                reachable.add(end)
    return len(words) in reachable


class LexicalBackchannelClassifier:
    """Conservative exact-phrase classifier with optional ambiguous phrases."""

    def __init__(
        self,
        backchannels: frozenset[str] = DEFAULT_BACKCHANNELS,
        ambiguous_phrases: frozenset[str] | None = None,
    ) -> None:
        self._backchannels = frozenset(normalize_utterance(x) for x in backchannels)
        self._ambiguous = frozenset(
            normalize_utterance(x) for x in (ambiguous_phrases or frozenset())
        )

    async def classify(
        self,
        text: str,
        context: ConversationContext | None = None,
    ) -> BargeInDecision:
        del context
        normalized = normalize_utterance(text)
        if not normalized:
            return BargeInDecision.COMMAND
        if is_backchannel_sequence(normalized, self._backchannels):
            return BargeInDecision.BACKCHANNEL
        if normalized in self._ambiguous:
            return BargeInDecision.AMBIGUOUS
        return BargeInDecision.COMMAND
