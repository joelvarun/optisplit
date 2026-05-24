"""Coherence scoring functions for boundary evaluation."""

from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class CoherenceScorer:
    """
    Base class for scoring coherence between text segments.
    Lower scores at a boundary indicate a natural topic shift (good split point).
    Higher scores indicate the text is coherent across the boundary (bad split point).
    """

    def score_boundaries(
        self, segments: List[str]
    ) -> np.ndarray:
        """
        Score coherence at each boundary between consecutive segments.
        Returns array of length len(segments)-1 with scores in [0, 1].
        Score of 1.0 means segments are highly coherent (bad place to split).
        Score of 0.0 means segments are incoherent (good place to split).
        """
        raise NotImplementedError


class TFIDFCoherenceScorer(CoherenceScorer):
    """
    Score coherence using TF-IDF cosine similarity between adjacent segments.
    Uses a sliding window to capture local topic context.
    """

    def __init__(self, window_size: int = 3):
        """
        Args:
            window_size: Number of segments on each side to include
                         in the local TF-IDF context window.
        """
        self.window_size = window_size

    def score_boundaries(self, segments: List[str]) -> np.ndarray:
        if len(segments) < 2:
            return np.array([])

        scores = np.zeros(len(segments) - 1)

        for i in range(len(segments) - 1):
            # Build left context (segments up to and including i)
            left_start = max(0, i - self.window_size + 1)
            left_text = " ".join(segments[left_start:i + 1])

            # Build right context (segments from i+1 onward)
            right_end = min(len(segments), i + 1 + self.window_size)
            right_text = " ".join(segments[i + 1:right_end])

            # Compute TF-IDF similarity between left and right context
            try:
                vectorizer = TfidfVectorizer(stop_words="english")
                tfidf_matrix = vectorizer.fit_transform([left_text, right_text])
                sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0, 0]
                scores[i] = float(sim)
            except ValueError:
                # Empty vocabulary (e.g., all stop words)
                scores[i] = 0.5

        return scores


class EmbeddingCoherenceScorer(CoherenceScorer):
    """
    Score coherence using pre-computed embeddings.
    Accepts a callable that maps text to vectors.
    """

    def __init__(self, embed_fn, window_size: int = 2):
        self.embed_fn = embed_fn
        self.window_size = window_size

    def score_boundaries(self, segments: List[str]) -> np.ndarray:
        if len(segments) < 2:
            return np.array([])

        embeddings = np.array([self.embed_fn(s) for s in segments])
        scores = np.zeros(len(segments) - 1)

        for i in range(len(segments) - 1):
            left_start = max(0, i - self.window_size + 1)
            right_end = min(len(segments), i + 1 + self.window_size)

            left_emb = embeddings[left_start:i + 1].mean(axis=0)
            right_emb = embeddings[i + 1:right_end].mean(axis=0)

            sim = np.dot(left_emb, right_emb) / (
                np.linalg.norm(left_emb) * np.linalg.norm(right_emb) + 1e-10
            )
            scores[i] = float(np.clip(sim, 0, 1))

        return scores
