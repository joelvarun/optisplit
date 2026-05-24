"""
Benchmark comparing chunking strategies for RAG retrieval quality.

Measures Precision@1 and Precision@3 using BM25 retrieval over chunks
produced by three strategies:
  1. Fixed-size token window (baseline)
  2. Recursive character splitting (LangChain-style)
  3. OptSplit dynamic programming (ours)

Generates docs/before_after.png with the comparison chart.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from optisplit import OptimalSplitter, FixedSizeSplitter, RecursiveSplitter
from optisplit.tokenizer import count_tokens


def load_corpus(corpus_dir: Path) -> dict:
    """Load all documents from corpus directory."""
    docs = {}
    for f in sorted(corpus_dir.glob("*.txt")):
        docs[f.name] = f.read_text(encoding="utf-8")
    return docs


def load_queries(query_file: Path) -> list:
    """Load benchmark queries."""
    with open(query_file, "r", encoding="utf-8") as f:
        return json.load(f)


def tokenize_for_bm25(text: str) -> list:
    """Simple whitespace + lowercase tokenization for BM25."""
    return text.lower().split()


def evaluate_chunker(chunker, docs: dict, queries: list) -> dict:
    """
    Evaluate a chunking strategy on retrieval quality.

    Chunks all documents, indexes with BM25, and measures how often
    the correct chunk (containing query-relevant keywords) ranks
    in the top-1 and top-3 results.
    """
    # Chunk all documents
    all_chunks = []
    chunk_sources = []
    for doc_name, doc_text in docs.items():
        chunks = chunker.split(doc_text)
        for chunk in chunks:
            all_chunks.append(chunk)
            chunk_sources.append(doc_name)

    # Build BM25 index
    tokenized_chunks = [tokenize_for_bm25(c) for c in all_chunks]
    bm25 = BM25Okapi(tokenized_chunks)

    # Evaluate each query
    p_at_1 = 0
    p_at_3 = 0
    total = len(queries)

    for q in queries:
        query_tokens = tokenize_for_bm25(q["query"])
        scores = bm25.get_scores(query_tokens)
        ranked_indices = np.argsort(scores)[::-1]

        # A chunk is "relevant" if it comes from the correct document
        # AND contains at least one of the relevant keywords
        def is_relevant(chunk_idx):
            if chunk_sources[chunk_idx] != q["relevant_doc"]:
                return False
            chunk_lower = all_chunks[chunk_idx].lower()
            return any(kw.lower() in chunk_lower for kw in q["relevant_keywords"])

        # Precision@1
        if is_relevant(ranked_indices[0]):
            p_at_1 += 1

        # Precision@3
        if any(is_relevant(ranked_indices[i]) for i in range(min(3, len(ranked_indices)))):
            p_at_3 += 1

    # Chunk statistics
    chunk_sizes = [count_tokens(c) for c in all_chunks]

    return {
        "precision_at_1": p_at_1 / total,
        "precision_at_3": p_at_3 / total,
        "num_chunks": len(all_chunks),
        "avg_chunk_tokens": np.mean(chunk_sizes),
        "std_chunk_tokens": np.std(chunk_sizes),
        "min_chunk_tokens": np.min(chunk_sizes),
        "max_chunk_tokens": np.max(chunk_sizes),
    }


def run_benchmark():
    """Run the full benchmark and return results."""
    corpus_dir = Path(__file__).parent / "corpus"
    query_file = Path(__file__).parent / "queries.json"

    docs = load_corpus(corpus_dir)
    queries = load_queries(query_file)

    target_tokens = 128
    min_tokens = 50
    max_tokens = 220

    print("Running benchmark...")
    print(f"  Corpus: {len(docs)} documents")
    print(f"  Queries: {len(queries)}")
    print(f"  Target chunk size: {target_tokens} tokens")
    print()

    # Strategy 1: Fixed-size token window
    print("  [1/3] Fixed-size chunker...")
    fixed = FixedSizeSplitter(chunk_size=target_tokens, overlap=0)
    results_fixed = evaluate_chunker(fixed, docs, queries)

    # Strategy 2: Recursive character splitter
    print("  [2/3] Recursive splitter...")
    recursive = RecursiveSplitter(chunk_size=target_tokens, overlap=0)
    results_recursive = evaluate_chunker(recursive, docs, queries)

    # Strategy 3: OptSplit DP
    print("  [3/3] OptSplit (DP-optimal)...")
    optimal = OptimalSplitter(
        target_tokens=target_tokens,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        alpha=1.0,
        beta=2.0,
        gamma=0.5,
    )
    results_optimal = evaluate_chunker(optimal, docs, queries)

    results = {
        "fixed_size": results_fixed,
        "recursive": results_recursive,
        "optisplit": results_optimal,
    }

    # Print results table
    print("\n" + "=" * 70)
    print(f"{'Strategy':<20} {'P@1':<8} {'P@3':<8} {'Chunks':<8} {'Avg Tok':<10} {'Std Tok':<10}")
    print("-" * 70)
    for name, r in results.items():
        print(
            f"{name:<20} {r['precision_at_1']:.3f}   {r['precision_at_3']:.3f}   "
            f"{r['num_chunks']:<8} {r['avg_chunk_tokens']:<10.1f} {r['std_chunk_tokens']:<10.1f}"
        )
    print("=" * 70)

    return results


if __name__ == "__main__":
    results = run_benchmark()

    # Save results for chart generation
    results_file = Path(__file__).parent / "results.json"
    # Convert numpy types to native Python for JSON serialization
    serializable = {}
    for k, v in results.items():
        serializable[k] = {kk: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv for kk, vv in v.items()}

    with open(results_file, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {results_file}")
