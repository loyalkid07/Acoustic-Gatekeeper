import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from acoustic_gatekeeper.classification.base import (
    BargeInDecision,
    ConversationContext,
)
from acoustic_gatekeeper.classification.lexical import (
    DEFAULT_BACKCHANNELS,
    is_backchannel_sequence,
    normalize_utterance,
)

logger = logging.getLogger(__name__)

# Hardcoded fallback lexicon for backchannels
FALLBACK_LEXICON: frozenset[str] = DEFAULT_BACKCHANNELS | frozenset(
    {"ok", "mm-hmm", "uh-huh"}
)
_NORMALIZED_FALLBACK = frozenset(normalize_utterance(x) for x in FALLBACK_LEXICON)

class SemanticBackchannelClassifier:
    """
    Classifies whether an incoming STT transcript is a semantic backchannel
    (e.g., "yeah", "mm-hmm") or a command/interruption.
    """
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        threshold: float = 0.82,
        ambiguous_band: float = 0.08,
    ):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if not 0.0 <= ambiguous_band <= threshold:
            raise ValueError("ambiguous_band must be between 0 and threshold")
        self.threshold = threshold
        self.ambiguous_band = ambiguous_band
        self.model_name = model_name
        
        # Load the sentence transformer model synchronously at instantiation.
        try:
            from sentence_transformers import SentenceTransformer
            self._model: SentenceTransformer | None = SentenceTransformer(model_name)
            logger.info(f"Loaded SentenceTransformer: {model_name}")
            
            # Pre-embed the reference lexicon to optimize runtime comparisons.
            # We normalize the embeddings so cosine similarity is just a dot product.
            raw_embeddings = self._model.encode(
                list(FALLBACK_LEXICON),
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            self._reference_embeddings = raw_embeddings
        except Exception as e:
            logger.warning(
                "Failed to load SentenceTransformer '%s': %s. "
                "Degraded to fallback lexicon lookup.",
                model_name,
                e,
            )
            self._model = None
            self._reference_embeddings = None

        # ThreadPoolExecutor to offload CPU-bound encode calls from the asyncio event loop.
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="SBC_Encoder")

    def _encode_text(self, text: str) -> np.ndarray:
        """Synchronously encodes text to a normalized numpy array."""
        if self._model is None:
            raise RuntimeError("Model is not loaded.")
        # encode single string returns a 1D numpy array
        emb = self._model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
        return emb

    async def classify(
        self,
        text: str,
        context: ConversationContext | None = None,
    ) -> BargeInDecision:
        """
        Asynchronously classifies if the text is a backchannel, ambiguous, or a command.
        """
        del context
        text_clean = normalize_utterance(text)
        if not text_clean:
            return BargeInDecision.COMMAND

        # If the model failed to load, fallback to exact string matching
        if self._model is None or self._reference_embeddings is None:
            if is_backchannel_sequence(text_clean, _NORMALIZED_FALLBACK):
                return BargeInDecision.BACKCHANNEL
            return BargeInDecision.COMMAND

        try:
            # Run the CPU-bound encoding off the event loop
            loop = asyncio.get_running_loop()
            text_embedding = await loop.run_in_executor(
                self._executor,
                self._encode_text,
                text_clean,
            )

            # Compute cosine similarity using dot product (since both are normalized)
            # text_embedding is (dim,), _reference_embeddings is (N, dim)
            # similarities will be an array of shape (N,)
            similarities = np.dot(self._reference_embeddings, text_embedding)
            max_sim = np.max(similarities)
            
            if max_sim >= self.threshold:
                return BargeInDecision.BACKCHANNEL
            elif max_sim >= self.threshold - getattr(self, "ambiguous_band", 0.08):
                return BargeInDecision.AMBIGUOUS
            else:
                return BargeInDecision.COMMAND
            
        except Exception as e:
            logger.error(f"Error during semantic classification: {e}. Falling back to lexicon.")
            if is_backchannel_sequence(text_clean, _NORMALIZED_FALLBACK):
                return BargeInDecision.BACKCHANNEL
            return BargeInDecision.COMMAND

    def close(self) -> None:
        """Release the classifier's worker thread when this instance owns it."""
        self._executor.shutdown(wait=True, cancel_futures=True)
