"""Backchannel classification contracts and built-in implementations."""

from acoustic_gatekeeper.classification.base import (
    BargeInClassifier,
    BargeInDecision,
    ConversationContext,
)
from acoustic_gatekeeper.classification.lexical import (
    LexicalBackchannelClassifier,
    normalize_utterance,
)

__all__ = [
    "BargeInClassifier",
    "BargeInDecision",
    "ConversationContext",
    "LexicalBackchannelClassifier",
    "SemanticBackchannelClassifier",
    "normalize_utterance",
]


def __getattr__(name: str):
    if name == "SemanticBackchannelClassifier":
        from acoustic_gatekeeper.classification.semantic import (
            SemanticBackchannelClassifier,
        )

        return SemanticBackchannelClassifier
    raise AttributeError(name)
