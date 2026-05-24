"""
Generate before/after comparison chart from benchmark results.
Saves to docs/before_after.png.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def generate_chart():
    results_file = Path(__file__).parent / "results.json"
    output_file = Path(__file__).parent.parent / "docs" / "before_after.png"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(results_file, "r") as f:
        results = json.load(f)

    strategies = ["fixed_size", "recursive", "optisplit"]
    labels = ["Fixed-Size\n(baseline)", "Recursive\n(LangChain-style)", "OptSplit\n(DP-optimal)"]
    colors = ["#b0b0b0", "#7a9cc6", "#2d6a4f"]

    p_at_1 = [results[s]["precision_at_1"] for s in strategies]
    p_at_3 = [results[s]["precision_at_3"] for s in strategies]
    avg_tokens = [results[s]["avg_chunk_tokens"] for s in strategies]
    std_tokens = [results[s]["std_chunk_tokens"] for s in strategies]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("OptSplit: Retrieval Quality Comparison", fontsize=14, fontweight="bold", y=0.98)

    # Plot 1: Precision@1
    ax = axes[0]
    bars = ax.bar(labels, p_at_1, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Precision@1")
    ax.set_title("Top-1 Retrieval Accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=p_at_1[0], color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    for bar, val in zip(bars, p_at_1):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Plot 2: Precision@3
    ax = axes[1]
    bars = ax.bar(labels, p_at_3, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_ylabel("Precision@3")
    ax.set_title("Top-3 Retrieval Accuracy")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=p_at_3[0], color="gray", linestyle="--", alpha=0.5, linewidth=0.8)
    for bar, val in zip(bars, p_at_3):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.1%}", ha="center", va="bottom", fontsize=10, fontweight="bold")

    # Plot 3: Chunk size uniformity (lower std = more uniform)
    ax = axes[2]
    x = np.arange(len(strategies))
    width = 0.4
    bars1 = ax.bar(x - width/2, avg_tokens, width, color=colors, edgecolor="black",
                   linewidth=0.5, label="Mean tokens")
    bars2 = ax.bar(x + width/2, std_tokens, width, color=[c + "80" for c in colors],
                   edgecolor="black", linewidth=0.5, label="Std dev", alpha=0.6)
    ax.set_ylabel("Tokens")
    ax.set_title("Chunk Size Distribution")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(loc="upper right", fontsize=8)
    for bar, val in zip(bars1, avg_tokens):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"Chart saved to {output_file}")


if __name__ == "__main__":
    generate_chart()
