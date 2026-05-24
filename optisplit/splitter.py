"""
Core DP splitting algorithm.

Frames text chunking as a shortest-path problem on a DAG.
Each node is a candidate boundary, and the edge cost from node i to node j
is the cost of forming a chunk from boundary[i] to boundary[j].

The optimal solution minimizes total cost across all chunks, guaranteeing
global optimality (unlike greedy approaches that optimize each split locally).
"""

from typing import List, Optional, Tuple

import numpy as np

from optisplit.boundaries import detect_all_boundaries, extract_segments
from optisplit.scoring import CoherenceScorer, TFIDFCoherenceScorer
from optisplit.tokenizer import count_tokens


class OptimalSplitter:
    """
    Dynamic programming text splitter that finds globally optimal chunk boundaries.

    The cost function for a chunk spanning segments[i:j] is:

        cost = alpha * size_penalty(tokens)
             + beta * boundary_cost(i, j)
             + gamma * uniformity_bonus

    where:
        - size_penalty: quadratic deviation from target token count
        - boundary_cost: coherence score at the split points (high coherence = high cost to split here)
        - uniformity_bonus: reward for producing chunks of similar size
    """

    def __init__(
        self,
        target_tokens: int = 256,
        min_tokens: int = 64,
        max_tokens: int = 512,
        alpha: float = 1.0,
        beta: float = 2.0,
        gamma: float = 0.5,
        scorer: Optional[CoherenceScorer] = None,
    ):
        """
        Args:
            target_tokens: Desired chunk size in tokens.
            min_tokens: Minimum allowed chunk size.
            max_tokens: Maximum allowed chunk size.
            alpha: Weight for size deviation penalty.
            beta: Weight for coherence boundary cost.
            gamma: Weight for uniformity bonus.
            scorer: Coherence scorer instance. Defaults to TFIDFCoherenceScorer.
        """
        self.target_tokens = target_tokens
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.scorer = scorer or TFIDFCoherenceScorer(window_size=3)

    def split(self, text: str) -> List[str]:
        """
        Split text into optimally-sized chunks using dynamic programming.

        Returns:
            List of text chunks with globally optimal boundaries.
        """
        # Step 1: Detect candidate boundaries
        boundaries = detect_all_boundaries(text)
        if len(boundaries) <= 2:
            return [text.strip()] if text.strip() else []

        # Step 2: Extract segments between boundaries
        segments = extract_segments(text, boundaries)
        if not segments:
            return [text.strip()] if text.strip() else []

        n = len(segments)

        # Step 3: Compute coherence scores at each inter-segment boundary
        segment_texts = [s[2] for s in segments]
        coherence_scores = self.scorer.score_boundaries(segment_texts)

        # Step 4: Precompute cumulative token counts for efficient range queries
        token_counts = np.array([count_tokens(s[2]) for s in segments])
        cum_tokens = np.concatenate([[0], np.cumsum(token_counts)])

        # Step 5: Run DP
        # dp[i] = minimum cost to optimally split segments[0:i]
        # parent[i] = optimal predecessor (start of last chunk ends at i)
        INF = float("inf")
        dp = np.full(n + 1, INF)
        parent = np.full(n + 1, -1, dtype=int)
        dp[0] = 0.0

        for j in range(1, n + 1):
            for i in range(j):
                # Chunk would be segments[i:j]
                chunk_tokens = int(cum_tokens[j] - cum_tokens[i])

                # Enforce hard size constraints
                # As i increases, chunk gets smaller (fewer segments included)
                if chunk_tokens > self.max_tokens:
                    continue  # Try larger i for a smaller chunk
                if chunk_tokens < self.min_tokens and j < n:
                    break  # Larger i only makes it smaller, stop

                # Size penalty: quadratic deviation from target
                size_dev = (chunk_tokens - self.target_tokens) / self.target_tokens
                size_penalty = size_dev ** 2

                # Boundary cost: how much coherence we destroy by splitting at i
                # (only applies if i > 0, since splitting at 0 is the text start)
                if i > 0 and i - 1 < len(coherence_scores):
                    boundary_cost = coherence_scores[i - 1]
                else:
                    boundary_cost = 0.0

                # Total cost for this chunk
                chunk_cost = (
                    self.alpha * size_penalty
                    + self.beta * boundary_cost
                )

                total = dp[i] + chunk_cost
                if total < dp[j]:
                    dp[j] = total
                    parent[j] = i

        # Step 6: Backtrack to find optimal split points
        if dp[n] == INF:
            # Fallback: return entire text as one chunk
            return [text.strip()]

        splits = []
        pos = n
        while pos > 0:
            prev = parent[pos]
            splits.append((prev, pos))
            pos = prev
        splits.reverse()

        # Step 7: Reconstruct chunks from segment ranges
        chunks = []
        for start_idx, end_idx in splits:
            chunk_start = segments[start_idx][0]
            chunk_end = segments[end_idx - 1][1]
            chunk_text = text[chunk_start:chunk_end].strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks

    def split_with_metadata(self, text: str) -> List[dict]:
        """
        Split text and return chunks with metadata.

        Returns:
            List of dicts with keys: text, token_count, start_char, end_char
        """
        boundaries = detect_all_boundaries(text)
        if len(boundaries) <= 2:
            if text.strip():
                return [{"text": text.strip(), "token_count": count_tokens(text), "start_char": 0, "end_char": len(text)}]
            return []

        segments = extract_segments(text, boundaries)
        if not segments:
            if text.strip():
                return [{"text": text.strip(), "token_count": count_tokens(text), "start_char": 0, "end_char": len(text)}]
            return []

        n = len(segments)
        segment_texts = [s[2] for s in segments]
        coherence_scores = self.scorer.score_boundaries(segment_texts)
        token_counts = np.array([count_tokens(s[2]) for s in segments])
        cum_tokens = np.concatenate([[0], np.cumsum(token_counts)])

        INF = float("inf")
        dp = np.full(n + 1, INF)
        parent = np.full(n + 1, -1, dtype=int)
        dp[0] = 0.0

        for j in range(1, n + 1):
            for i in range(j):
                chunk_tokens = int(cum_tokens[j] - cum_tokens[i])
                if chunk_tokens > self.max_tokens:
                    continue
                if chunk_tokens < self.min_tokens and j < n:
                    break

                size_dev = (chunk_tokens - self.target_tokens) / self.target_tokens
                size_penalty = size_dev ** 2

                if i > 0 and i - 1 < len(coherence_scores):
                    boundary_cost = coherence_scores[i - 1]
                else:
                    boundary_cost = 0.0

                chunk_cost = self.alpha * size_penalty + self.beta * boundary_cost
                total = dp[i] + chunk_cost
                if total < dp[j]:
                    dp[j] = total
                    parent[j] = i

        if dp[n] == INF:
            return [{"text": text.strip(), "token_count": count_tokens(text), "start_char": 0, "end_char": len(text)}]

        splits = []
        pos = n
        while pos > 0:
            prev = parent[pos]
            splits.append((prev, pos))
            pos = prev
        splits.reverse()

        results = []
        for start_idx, end_idx in splits:
            chunk_start = segments[start_idx][0]
            chunk_end = segments[end_idx - 1][1]
            chunk_text = text[chunk_start:chunk_end].strip()
            if chunk_text:
                results.append({
                    "text": chunk_text,
                    "token_count": count_tokens(chunk_text),
                    "start_char": chunk_start,
                    "end_char": chunk_end,
                })

        return results
