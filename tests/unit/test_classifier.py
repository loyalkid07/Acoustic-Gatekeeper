"""Unit tests for the semantic backchannel classifier.

The SentenceTransformer model is NOT loaded in unit tests — loading an
80MB model per test run is unacceptable CI latency. We test the two code
paths that don't require the model: the lexicon fallback and the
AMBIGUOUS band logic (with a mock embedding function).
"""

from unittest.mock import MagicMock, patch

import numpy as np

from acoustic_gatekeeper.classification.base import BargeInDecision
from acoustic_gatekeeper.classification.semantic import (
    FALLBACK_LEXICON,
    SemanticBackchannelClassifier,
)
from tests.unit._async import async_test

GatekeeperDecision = BargeInDecision

# ── Helpers ────────────────────────────────────────────────────────────

def make_classifier_no_model() -> SemanticBackchannelClassifier:
    """Classifier with model loading disabled — forces lexicon fallback path."""
    init_path = (
        "acoustic_gatekeeper.classification.semantic."
        "SemanticBackchannelClassifier.__init__"
    )
    with patch(init_path) as mock_init:
        mock_init.return_value = None
        clf = SemanticBackchannelClassifier.__new__(SemanticBackchannelClassifier)
        clf.threshold = 0.82
        clf.model_name = "all-MiniLM-L6-v2"
        clf._model = None
        clf._reference_embeddings = None
        from concurrent.futures import ThreadPoolExecutor
        clf._executor = ThreadPoolExecutor(max_workers=1)
    return clf


# ── Lexicon fallback (model = None) ───────────────────────────────────

@async_test
async def test_lexicon_fallback_single_token_backchannel():
    clf = make_classifier_no_model()
    result = await clf.classify("yeah")
    assert result == GatekeeperDecision.BACKCHANNEL


@async_test
async def test_lexicon_fallback_multi_token_all_backchannels():
    clf = make_classifier_no_model()
    result = await clf.classify("mm-hmm right")
    assert result == GatekeeperDecision.BACKCHANNEL


@async_test
async def test_lexicon_fallback_non_backchannel_is_command():
    clf = make_classifier_no_model()
    result = await clf.classify("what time is it")
    assert result == GatekeeperDecision.COMMAND


@async_test
async def test_lexicon_fallback_mixed_tokens_is_command():
    """All tokens must be in lexicon. One non-backchannel token → COMMAND."""
    clf = make_classifier_no_model()
    result = await clf.classify("yeah stop")
    assert result == GatekeeperDecision.COMMAND


@async_test
async def test_empty_string_returns_command():
    """Empty input is treated as a command (safe default)."""
    clf = make_classifier_no_model()
    result = await clf.classify("")
    assert result == GatekeeperDecision.COMMAND


# ── Semantic path (mock embeddings) ───────────────────────────────────

def make_classifier_with_mock_model(max_similarity: float) -> SemanticBackchannelClassifier:
    """Build a classifier whose model always returns a fixed max similarity."""
    clf = SemanticBackchannelClassifier.__new__(SemanticBackchannelClassifier)
    clf.threshold = 0.82
    clf.model_name = "all-MiniLM-L6-v2"

    # Mock model: encode returns a unit vector.
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([1.0, 0.0, 0.0])

    # Reference embeddings shaped (N, 3) such that the dot product with [1,0,0]
    # gives max_similarity.
    clf._reference_embeddings = np.array([[max_similarity, 0.0, 0.0]] * 5)
    clf._model = mock_model

    from concurrent.futures import ThreadPoolExecutor
    clf._executor = ThreadPoolExecutor(max_workers=1)

    return clf


@async_test
async def test_semantic_above_threshold_is_backchannel():
    clf = make_classifier_with_mock_model(max_similarity=0.90)
    result = await clf.classify("totally")
    assert result == GatekeeperDecision.BACKCHANNEL


@async_test
async def test_semantic_within_ambiguous_band_is_ambiguous():
    """0.74 <= sim < 0.82 → AMBIGUOUS (spec §6.2)."""
    clf = make_classifier_with_mock_model(max_similarity=0.78)
    result = await clf.classify("okay")
    assert result == GatekeeperDecision.AMBIGUOUS


@async_test
async def test_semantic_below_ambiguous_band_is_command():
    """sim < 0.74 → COMMAND."""
    clf = make_classifier_with_mock_model(max_similarity=0.50)
    result = await clf.classify("what is the weather")
    assert result == GatekeeperDecision.COMMAND


@async_test
async def test_fallback_lexicon_used_when_model_set_is_in_lexicon():
    """The FALLBACK_LEXICON is also the reference set for the model."""
    # Verify all reference tokens are present.
    assert "yeah" in FALLBACK_LEXICON
    assert "mm-hmm" in FALLBACK_LEXICON
    assert "uh-huh" in FALLBACK_LEXICON
