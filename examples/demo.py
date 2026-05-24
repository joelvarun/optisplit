"""
Demo: Compare chunking strategies on a sample document.

Shows how OptSplit produces semantically coherent chunks aligned to
topic boundaries, while naive approaches split mid-topic.
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from optisplit import OptimalSplitter, FixedSizeSplitter, RecursiveSplitter
from optisplit.tokenizer import count_tokens


SAMPLE_TEXT = """
Machine learning model deployment involves moving trained models from development environments into production systems where they serve real-time predictions. The deployment pipeline typically includes model serialization, containerization, API endpoint creation, and monitoring setup. Each stage introduces potential failure modes that must be handled gracefully.

Model serving infrastructure must balance latency, throughput, and cost. Batch inference processes large datasets offline and is cost-effective but introduces delay. Real-time inference responds to individual requests with low latency but requires always-on compute resources. A hybrid approach uses batch inference for non-urgent workloads while maintaining real-time endpoints for latency-sensitive requests.

Monitoring deployed models requires tracking both system metrics and model quality metrics. System metrics include request latency, error rates, throughput, and resource utilization. Model quality metrics include prediction accuracy, confidence distributions, and feature drift. Data drift detection compares the distribution of incoming features against the training distribution, alerting when the model's operating conditions have shifted.

A/B testing and canary deployments enable safe model updates in production. Canary deployments route a small percentage of traffic to the new model version while monitoring for degradation. If metrics remain healthy, traffic is gradually shifted to the new version. Shadow deployments run the new model alongside the old one without serving its predictions, enabling comparison without risk.

Model versioning and lineage tracking maintain reproducibility across the lifecycle. Each model version records its training data, hyperparameters, evaluation metrics, and deployment history. Feature stores provide consistent feature computation across training and serving, preventing training-serving skew. Model registries centralize model artifacts and metadata, enabling governance and rollback.
""".strip()


def display_chunks(chunks, strategy_name):
    print(f"\n{'=' * 70}")
    print(f"  {strategy_name}")
    print(f"  Chunks: {len(chunks)} | Total tokens: {sum(count_tokens(c) for c in chunks)}")
    print(f"{'=' * 70}")
    for i, chunk in enumerate(chunks):
        tokens = count_tokens(chunk)
        preview = chunk[:120].replace("\n", " ")
        if len(chunk) > 120:
            preview += "..."
        print(f"  [{i+1}] ({tokens} tok) {preview}")
    print()


def main():
    print("OptSplit Demo: Comparing Chunking Strategies")
    print(f"Document length: {count_tokens(SAMPLE_TEXT)} tokens\n")

    # Fixed-size baseline
    fixed = FixedSizeSplitter(chunk_size=150, overlap=0)
    chunks_fixed = fixed.split(SAMPLE_TEXT)
    display_chunks(chunks_fixed, "Fixed-Size (150 tokens, no overlap)")

    # Recursive splitter
    recursive = RecursiveSplitter(chunk_size=150, overlap=0)
    chunks_recursive = recursive.split(SAMPLE_TEXT)
    display_chunks(chunks_recursive, "Recursive (150 tokens, paragraph-aware)")

    # OptSplit
    optimal = OptimalSplitter(
        target_tokens=150,
        min_tokens=60,
        max_tokens=300,
        alpha=1.0,
        beta=2.5,
        gamma=0.5,
    )
    chunks_optimal = optimal.split(SAMPLE_TEXT)
    display_chunks(chunks_optimal, "OptSplit (target 150, DP-optimal boundaries)")

    # Summary
    print("\nSummary:")
    print(f"  Fixed-size:  {len(chunks_fixed)} chunks, "
          f"avg {sum(count_tokens(c) for c in chunks_fixed)/len(chunks_fixed):.0f} tokens")
    print(f"  Recursive:   {len(chunks_recursive)} chunks, "
          f"avg {sum(count_tokens(c) for c in chunks_recursive)/len(chunks_recursive):.0f} tokens")
    print(f"  OptSplit:    {len(chunks_optimal)} chunks, "
          f"avg {sum(count_tokens(c) for c in chunks_optimal)/len(chunks_optimal):.0f} tokens")
    print()
    print("Notice how OptSplit aligns chunk boundaries with topic transitions")
    print("(deployment, serving, monitoring, testing, versioning) rather than")
    print("splitting mid-paragraph at arbitrary token offsets.")


if __name__ == "__main__":
    main()
