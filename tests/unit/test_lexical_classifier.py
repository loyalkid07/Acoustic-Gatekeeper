"""Normalization and segmentation tests for the zero-dependency classifier."""

from __future__ import annotations

import asyncio

from acoustic_gatekeeper.classification.base import BargeInDecision
from acoustic_gatekeeper.classification.lexical import (
    LexicalBackchannelClassifier,
    normalize_utterance,
)


def classify(text: str) -> BargeInDecision:
    return asyncio.run(LexicalBackchannelClassifier().classify(text))


def test_normalization_handles_case_punctuation_hyphens_and_whitespace() -> None:
    assert normalize_utterance("  MM-Hmm,   RIGHT! ") == "mm hmm right"


def test_multiword_phrase_is_backchannel() -> None:
    assert classify("I see.") is BargeInDecision.BACKCHANNEL


def test_multiple_backchannels_can_be_segmented() -> None:
    assert classify("mm-hmm, right") is BargeInDecision.BACKCHANNEL


def test_backchannel_plus_command_is_not_suppressed() -> None:
    assert classify("yeah stop") is BargeInDecision.COMMAND


def test_custom_ambiguous_phrase() -> None:
    classifier = LexicalBackchannelClassifier(
        ambiguous_phrases=frozenset({"okay but"})
    )
    result = asyncio.run(classifier.classify("Okay, but..."))
    assert result is BargeInDecision.AMBIGUOUS
