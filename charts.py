from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["figure.dpi"] = 300
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["font.sans-serif"] = "DejaVu Sans"

COLOR_A = "#2563EB"
COLOR_B = "#DC2626"
COLOR_SHARED = "#0D9488"


def _ensure_out_dir(out_dir: str | Path) -> Path:
    path = Path(out_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def plot_vocab_and_diversity(
    stats_a: Dict[str, float],
    stats_b: Dict[str, float],
    names: Tuple[str, str] = ("Rapper A", "Rapper B"),
    out_dir: str | Path = "charts",
) -> Path:
    out_path = _ensure_out_dir(out_dir) / "01_vocab_and_diversity.png"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle("Vocabulary Volume & Lexical Diversity", fontsize=14, fontweight="bold")

    categories = ["Total Words", "Unique Words"]
    vals_a = [stats_a["total_words"], stats_a["unique_words"]]
    vals_b = [stats_b["total_words"], stats_b["unique_words"]]
    x = np.arange(len(categories))
    width = 0.35

    rects_a = axes[0].bar(x - width / 2, vals_a, width, label=names[0], color=COLOR_A)
    rects_b = axes[0].bar(x + width / 2, vals_b, width, label=names[1], color=COLOR_B)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories)
    axes[0].set_ylabel("Word Count")
    axes[0].set_title("Word Counts")
    axes[0].legend()
    axes[0].bar_label(rects_a, padding=3, fontsize=9)
    axes[0].bar_label(rects_b, padding=3, fontsize=9)

    ld_vals = [stats_a["lexical_diversity"], stats_b["lexical_diversity"]]
    bars_ld = axes[1].bar(names, ld_vals, width=0.45, color=[COLOR_A, COLOR_B])
    axes[1].set_ylim(0, max(ld_vals + [10]) * 1.2)
    axes[1].set_ylabel("Lexical Diversity (%)")
    axes[1].set_title("Unique Vocabulary Ratio (%)")
    axes[1].bar_label(bars_ld, fmt="%.1f%%", padding=3, fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_top_words(
    freq_a: Sequence[Tuple[str, int]],
    freq_b: Sequence[Tuple[str, int]],
    names: Tuple[str, str] = ("Rapper A", "Rapper B"),
    top_n: int = 10,
    out_dir: str | Path = "charts",
) -> Path:
    out_path = _ensure_out_dir(out_dir) / "02_top_word_frequencies.png"
    top_a = list(reversed(freq_a[:top_n]))
    top_b = list(reversed(freq_b[:top_n]))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Top {top_n} Most Frequent Words (After Preprocessing)", fontsize=14, fontweight="bold")

    words_a, counts_a = zip(*top_a) if top_a else ([], [])
    words_b, counts_b = zip(*top_b) if top_b else ([], [])

    bars_a = axes[0].barh(words_a, counts_a, color=COLOR_A)
    axes[0].set_title(names[0])
    axes[0].set_xlabel("Occurrences")
    axes[0].bar_label(bars_a, padding=3, fontsize=9)

    bars_b = axes[1].barh(words_b, counts_b, color=COLOR_B)
    axes[1].set_title(names[1])
    axes[1].set_xlabel("Occurrences")
    axes[1].bar_label(bars_b, padding=3, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rhyme_metrics(
    rhyme_a: Dict[str, float],
    rhyme_b: Dict[str, float],
    names: Tuple[str, str] = ("Rapper A", "Rapper B"),
    out_dir: str | Path = "charts",
) -> Path:
    out_path = _ensure_out_dir(out_dir) / "03_rhyme_density_and_streak.png"
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    fig.suptitle("Rhyme Density & Longest Consecutive Streak", fontsize=14, fontweight="bold")

    density_vals = [rhyme_a["rhyme_density"], rhyme_b["rhyme_density"]]
    bars_d = axes[0].bar(names, density_vals, width=0.45, color=[COLOR_A, COLOR_B])
    axes[0].set_ylim(0, max(density_vals + [10]) * 1.2)
    axes[0].set_ylabel("Bars in Rhyme Groups (%)")
    axes[0].set_title("Rhyme Density (%)")
    axes[0].bar_label(bars_d, fmt="%.1f%%", padding=3, fontsize=10, fontweight="bold")

    streak_vals = [rhyme_a["max_rhyme_streak"], rhyme_b["max_rhyme_streak"]]
    bars_s = axes[1].bar(names, streak_vals, width=0.45, color=[COLOR_A, COLOR_B])
    axes[1].set_ylim(0, max(streak_vals + [2]) * 1.25)
    axes[1].set_ylabel("Consecutive Bars")
    axes[1].set_title("Longest Rhyme Streak")
    axes[1].bar_label(bars_s, fmt="%d bars", padding=3, fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_vocab_overlap(
    exclusive_a_count: int,
    shared_count: int,
    exclusive_b_count: int,
    names: Tuple[str, str] = ("Rapper A", "Rapper B"),
    out_dir: str | Path = "charts",
) -> Path:
    out_path = _ensure_out_dir(out_dir) / "04_vocabulary_overlap.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))

    labels = [f"Exclusive to\n{names[0]}", "Shared\nVocabulary", f"Exclusive to\n{names[1]}"]
    counts = [exclusive_a_count, shared_count, exclusive_b_count]
    colors = [COLOR_A, COLOR_SHARED, COLOR_B]

    bars = ax.bar(labels, counts, width=0.5, color=colors)
    ax.set_ylim(0, max(counts + [10]) * 1.2)
    ax.set_ylabel("Unique Word Count")
    ax.set_title("Vocabulary Overlap: Exclusive vs. Shared Words", fontsize=13, fontweight="bold")
    ax.bar_label(bars, padding=3, fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_rebuttal_similarity_heatmap(
    sim_matrix: np.ndarray,
    bars_a_labels: Optional[Sequence[str]] = None,
    bars_b_labels: Optional[Sequence[str]] = None,
    names: Tuple[str, str] = ("Rapper A", "Rapper B"),
    out_dir: str | Path = "charts",
) -> Path:
    out_path = _ensure_out_dir(out_dir) / "05_rebuttal_similarity_heatmap.png"
    fig, ax = plt.subplots(figsize=(9, 7))

    im = ax.imshow(
        sim_matrix,
        cmap="YlOrRd",
        aspect="auto",
        vmin=0,
        vmax=max(0.5, float(np.max(sim_matrix))),
    )
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("TF-IDF Cosine Similarity")

    ax.set_xlabel(f"{names[1]} Bars (Index)")
    ax.set_ylabel(f"{names[0]} Bars (Index)")
    ax.set_title("TF-IDF Cosine Similarity Between Bars (Potential Rebuttals)", fontsize=13, fontweight="bold")

    if bars_a_labels and len(bars_a_labels) <= 30:
        ax.set_yticks(np.arange(len(bars_a_labels)))
        ax.set_yticklabels(bars_a_labels, fontsize=8)

    if bars_b_labels and len(bars_b_labels) <= 30:
        ax.set_xticks(np.arange(len(bars_b_labels)))
        ax.set_xticklabels(bars_b_labels, rotation=45, ha="right", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path