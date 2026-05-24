"""
optisplit: Dynamic programming optimal text chunking for RAG.

Finds globally optimal split points by minimizing a cost function that
balances internal coherence, target size conformity, and inter-chunk
distinctiveness. Inspired by the Knuth-Plass line-breaking algorithm.
"""

from optisplit.splitter import OptimalSplitter
from optisplit.scoring import CoherenceScorer, TFIDFCoherenceScorer
from optisplit.naive import FixedSizeSplitter, RecursiveSplitter

__version__ = "0.1.0"
__all__ = [
    "OptimalSplitter",
    "CoherenceScorer",
    "TFIDFCoherenceScorer",
    "FixedSizeSplitter",
    "RecursiveSplitter",
]
