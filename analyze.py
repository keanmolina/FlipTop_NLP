import html
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import nltk
import numpy as np
import pandas as pd
import pronouncing
from nltk.corpus import stopwords
from nltk.util import ngrams
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import charts

# Ensure NLTK stopwords are downloaded
try:
    EN_STOPWORDS = set(stopwords.words("english"))
except LookupError:
    nltk.download("stopwords", quiet=True)
    EN_STOPWORDS = set(stopwords.words("english"))

# Common Tagalog/Taglish function words & battle filler tokens
TL_STOPWORDS = {
    "ang", "ng", "sa", "na", "mga", "at", "ay", "ko", "mo", "ka", "siya", "niya",
    "yung", "ung", "lang", "naman", "pa", "ba", "po", "ho", "si", "ni", "kay",
    "kina", "nina", "kami", "tayo", "kayo", "sila", "ako", "ikaw", "ito", "iyan",
    "iyon", "yan", "yun", "dito", "diyan", "doon", "dun", "eto", "ayan", "ayun",
    "kung", "kapag", "pag", "para", "dahil", "kasi", "pero", "kaso", "subalit",
    "ngunit", "o", "eh", "oh", "ah", "ha", "yo", "yeah", "uh", "um", "bro", "man",
    "pre", "pare", "tol", "din", "rin", "daw", "raw", "pala", "kaya", "nga",
    "wala", "may", "meron", "nasa", "mula", "hanggang", "tungkol", "bilang",
    "isang", "isa", "dalawa", "lahat", "bawat", "ibang", "iba", "ganyan", "ganon",
    "ganun", "dito", "nang", "nong", "nung", "mag", "nag", "pag", "ka", "an", "in",
}

ALL_STOPWORDS = EN_STOPWORDS | TL_STOPWORDS

# ANSI terminal colors for rhyme scheme display
ANSI_COLORS = [
    "\033[91m", "\033[92m", "\033[93m", "\033[94m",
    "\033[95m", "\033[96m", "\033[33m", "\033[36m",
]
ANSI_RESET = "\033[0m"

HTML_COLORS = [
    "#ef4444", "#22c55e", "#eab308", "#3b82f6",
    "#a855f7", "#06b6d4", "#f97316", "#ec4899",
]


def load_bars(filepath: str | Path) -> List[str]:
    lines = Path(filepath).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


def tokenize_bar(bar: str, remove_stopwords: bool = True) -> List[str]:
    # Preserve apostrophes inside words (e.g., don't, 'di) while stripping punctuation
    tokens = re.findall(r"[a-zA-Z0-9']+", bar.lower())
    tokens = [t.strip("'") for t in tokens if t.strip("'")]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ALL_STOPWORDS and len(t) > 1]
    return tokens


def preprocess_bars(bars: List[str]) -> Dict:
    raw_tokens_per_bar = [tokenize_bar(b, remove_stopwords=False) for b in bars]
    clean_tokens_per_bar = [tokenize_bar(b, remove_stopwords=True) for b in bars]
    all_clean_tokens = [tok for bar_toks in clean_tokens_per_bar for tok in bar_toks]
    return {
        "bars": bars,
        "raw_tokens_per_bar": raw_tokens_per_bar,
        "clean_tokens_per_bar": clean_tokens_per_bar,
        "clean_tokens": all_clean_tokens,
    }


def analyze_vocabulary(clean_tokens: List[str], top_n: int = 10) -> Dict:
    total_words = len(clean_tokens)
    counts = Counter(clean_tokens)
    unique_words = len(counts)
    repeated_words = {w: c for w, c in counts.items() if c > 1}
    lexical_diversity = (unique_words / total_words * 100.0) if total_words else 0.0
    return {
        "total_words": total_words,
        "unique_words": unique_words,
        "repeated_word_types": len(repeated_words),
        "lexical_diversity": round(lexical_diversity, 2),
        "top_words": counts.most_common(top_n),
        "vocab_set": set(counts.keys()),
        "counter": counts,
    }


def get_rhyme_key(word: str) -> str:
    """
    Hybrid English + Tagalog phonetic rhyme key:
      1. Checks CMU Pronouncing Dictionary via `pronouncing` for stressed vowel + tail phones.
      2. Falls back to Tagalog vowel-equivalence ending (e/i -> I, o/u -> U) for Filipino words.
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""

    phones_list = pronouncing.phones_for_word(w)
    if phones_list:
        part = pronouncing.rhyming_part(phones_list[0])
        if part:
            # Strip stress digits so near-rhymes with matching vowel/consonant tails group cleanly
            return "EN:" + re.sub(r"\d", "", part)

    # Tagalog/Taglish fallback: normalize e->i and o->u, extract final vowel + trailing consonants
    norm = w.replace("e", "i").replace("o", "u")
    match = re.search(r"([aiu])([^aiu]*)$", norm)
    if match:
        vowel, coda = match.groups()
        # Keep vowel + simplified coda class
        return f"TL:{vowel}{coda[:1]}"
    return f"RAW:{norm[-2:]}"


def analyze_rhymes(bars: List[str], raw_tokens_per_bar: List[List[str]]) -> Dict:
    end_words = [toks[-1] if toks else "" for toks in raw_tokens_per_bar]
    rhyme_keys = [get_rhyme_key(w) for w in end_words]

    # Count occurrences of each rhyme key across the verse
    key_counts = Counter(k for k in rhyme_keys if k)

    # Assign A, B, C... labels to any rhyme key appearing >= 2 times
    key_to_label: Dict[str, str] = {}
    label_idx = 0
    for k in rhyme_keys:
        if k and key_counts[k] >= 2 and k not in key_to_label:
            letter = chr(65 + (label_idx % 26))
            suffix = "" if label_idx < 26 else str(label_idx // 26)
            key_to_label[k] = f"{letter}{suffix}"
            label_idx += 1

    bar_labels = [key_to_label.get(k, "-") for k in rhyme_keys]
    rhymed_bars = sum(1 for lbl in bar_labels if lbl != "-")
    rhyme_density = (rhymed_bars / len(bars) * 100.0) if bars else 0.0

    # Longest consecutive matching rhyme pattern
    max_streak = 0
    curr_streak = 0
    prev_key = None
    for k in rhyme_keys:
        if k and key_counts[k] >= 2 and k == prev_key:
            curr_streak += 1
        elif k and key_counts[k] >= 2:
            curr_streak = 1
            prev_key = k
        else:
            curr_streak = 0
            prev_key = None
        max_streak = max(max_streak, curr_streak)

    # Internal rhyme detection within each individual bar
    internal_rhymes = []
    for idx, (bar, toks) in enumerate(zip(bars, raw_tokens_per_bar), start=1):
        unique_toks = list(dict.fromkeys(t for t in toks if len(t) > 2))
        by_key: Dict[str, List[str]] = defaultdict(list)
        for t in unique_toks:
            rk = get_rhyme_key(t)
            if rk:
                by_key[rk].append(t)
        matched_groups = [grp for grp in by_key.values() if len(grp) >= 2]
        if matched_groups:
            internal_rhymes.append((idx, bar, matched_groups))

    return {
        "end_words": end_words,
        "rhyme_keys": rhyme_keys,
        "bar_labels": bar_labels,
        "rhyme_density": round(rhyme_density, 2),
        "max_rhyme_streak": max_streak,
        "internal_rhymes": internal_rhymes,
    }


def analyze_ngrams(clean_tokens: List[str], top_n: int = 8) -> Tuple[List, List]:
    bigrams = Counter(ngrams(clean_tokens, 2)).most_common(top_n)
    trigrams = Counter(ngrams(clean_tokens, 3)).most_common(top_n)
    return bigrams, trigrams


def detect_rebuttals(
    bars_a: List[str],
    bars_b: List[str],
    top_k: int = 8,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Uses TF-IDF + cosine similarity across individual bars from Rapper A and Rapper B
    to surface candidate rebuttals / shared topical callbacks.
    """
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=list(ALL_STOPWORDS),
        ngram_range=(1, 2),
    )
    all_bars = bars_a + bars_b
    tfidf_all = vectorizer.fit_transform(all_bars)
    tfidf_a = tfidf_all[: len(bars_a)]
    tfidf_b = tfidf_all[len(bars_a) :]

    sim_matrix = cosine_similarity(tfidf_a, tfidf_b)

    candidates = []
    for i in range(len(bars_a)):
        for j in range(len(bars_b)):
            score = float(sim_matrix[i, j])
            if score > 0.05:
                candidates.append(
                    {
                        "bar_a_idx": i + 1,
                        "bar_a": bars_a[i],
                        "bar_b_idx": j + 1,
                        "bar_b": bars_b[j],
                        "similarity": round(score, 4),
                    }
                )

    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    return sim_matrix, candidates[:top_k]


def save_color_coded_rhyme_html(
    rapper_sections: List[Tuple[str, List[str], Dict]],
    out_file: str | Path = "rhyme_schemes.html",
) -> Path:
    """Generates a clean HTML page showing color-coded rhyme patterns & ending words."""
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>FlipTop NLP - Color-Coded Rhyme Schemes</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;background:#0f172a;color:#f8fafc}",
        ".bar{padding:4px 8px;margin:2px 0;border-radius:4px;font-family:monospace;font-size:14px}",
        ".tag{display:inline-block;width:36px;font-weight:bold}</style></head><body>",
        "<h1>Color-Coded Rhyme Patterns & Ending Words</h1>",
    ]
    for name, bars, rhyme_data in rapper_sections:
        parts.append(f"<h2>{html.escape(name)} (Density: {rhyme_data['rhyme_density']}% | Max Streak: {rhyme_data['max_rhyme_streak']})</h2>")
        for idx, (bar, lbl, end_w) in enumerate(
            zip(bars, rhyme_data["bar_labels"], rhyme_data["end_words"]), start=1
        ):
            if lbl == "-":
                color = "#94a3b8"
                bg = "transparent"
            else:
                c_idx = (ord(lbl[0]) - 65) % len(HTML_COLORS)
                color = HTML_COLORS[c_idx]
                bg = "rgba(255,255,255,0.05)"
            parts.append(
                f"<div class='bar' style='background:{bg};border-left:4px solid {color}'>"
                f"<span class='tag' style='color:{color}'>[{lbl}]</span> "
                f"{html.escape(bar)} <strong style='color:{color}'>({html.escape(end_w)})</strong></div>"
            )
    parts.append("</body></html>")
    out_path = Path(out_file)
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def print_colored_rhymes(name: str, bars: List[str], rhyme_data: Dict, limit: int = 25) -> None:
    print(f"\n--- {name}: Color-Coded Rhyme Scheme (First {min(limit, len(bars))} Bars) ---")
    for idx, (bar, lbl, end_w) in enumerate(
        zip(bars[:limit], rhyme_data["bar_labels"][:limit], rhyme_data["end_words"][:limit]), start=1
    ):
        if lbl == "-":
            print(f"{idx:02d} [-] {bar}")
        else:
            c = ANSI_COLORS[(ord(lbl[0]) - 65) % len(ANSI_COLORS)]
            print(f"{idx:02d} {c}[{lbl}]{ANSI_RESET} {bar} {c}--> ({end_w}){ANSI_RESET}")


def main() -> None:
    name_a, path_a = "Charron", Path("transcripts/charron.txt")
    name_b, path_b = "Smugglaz", Path("transcripts/smugglaz.txt")

    bars_a = load_bars(path_a)
    bars_b = load_bars(path_b)

    prep_a = preprocess_bars(bars_a)
    prep_b = preprocess_bars(bars_b)

    vocab_a = analyze_vocabulary(prep_a["clean_tokens"])
    vocab_b = analyze_vocabulary(prep_b["clean_tokens"])

    rhyme_a = analyze_rhymes(bars_a, prep_a["raw_tokens_per_bar"])
    rhyme_b = analyze_rhymes(bars_b, prep_b["raw_tokens_per_bar"])

    bigrams_a, trigrams_a = analyze_ngrams(prep_a["clean_tokens"])
    bigrams_b, trigrams_b = analyze_ngrams(prep_b["clean_tokens"])

    shared_vocab = sorted(vocab_a["vocab_set"] & vocab_b["vocab_set"])
    excl_a = sorted(vocab_a["vocab_set"] - vocab_b["vocab_set"])
    excl_b = sorted(vocab_b["vocab_set"] - vocab_a["vocab_set"])

    sim_matrix, top_rebuttals = detect_rebuttals(bars_a, bars_b, top_k=8)

    # 1. Summary Comparison Table
    summary_df = pd.DataFrame(
        {
            "Metric": [
                "Total Bars (Lines)",
                "Total Words (Filtered)",
                "Unique Words",
                "Repeated Word Types",
                "Lexical Diversity (%)",
                "Rhyme Density (%)",
                "Longest Rhyme Streak",
                "Bars w/ Internal Rhymes",
                "Exclusive Vocabulary",
            ],
            name_a: [
                len(bars_a),
                vocab_a["total_words"],
                vocab_a["unique_words"],
                vocab_a["repeated_word_types"],
                vocab_a["lexical_diversity"],
                rhyme_a["rhyme_density"],
                rhyme_a["max_rhyme_streak"],
                len(rhyme_a["internal_rhymes"]),
                len(excl_a),
            ],
            name_b: [
                len(bars_b),
                vocab_b["total_words"],
                vocab_b["unique_words"],
                vocab_b["repeated_word_types"],
                vocab_b["lexical_diversity"],
                rhyme_b["rhyme_density"],
                rhyme_b["max_rhyme_streak"],
                len(rhyme_b["internal_rhymes"]),
                len(excl_b),
            ],
        }
    )
    print("\n================ NLP SUMMARY COMPARISON ================")
    print(summary_df.to_string(index=False))
    summary_df.to_csv("nlp_summary_table.csv", index=False)

    # 2. Top Frequencies & N-grams
    print(f"\nTop 10 Words ({name_a}): {vocab_a['top_words']}")
    print(f"Top 10 Words ({name_b}): {vocab_b['top_words']}")
    print(f"\nTop Bigrams ({name_a}): {bigrams_a[:5]}")
    print(f"Top Bigrams ({name_b}): {bigrams_b[:5]}")
    print(f"Top Trigrams ({name_a}): {trigrams_a[:5]}")
    print(f"Top Trigrams ({name_b}): {trigrams_b[:5]}")

    # 3. Vocabulary Overlap
    print(f"\nShared Vocabulary ({len(shared_vocab)} words): {shared_vocab[:25]}")

    # 4. Color-Coded Rhyme Schemes + Internal Rhymes
    print_colored_rhymes(name_a, bars_a, rhyme_a, limit=20)
    print_colored_rhymes(name_b, bars_b, rhyme_b, limit=20)

    print(f"\nSample Internal Rhymes ({name_a}):")
    for line_no, bar_txt, groups in rhyme_a["internal_rhymes"][:5]:
        print(f"  Line {line_no:02d}: {groups} -> \"{bar_txt}\"")

    print(f"\nSample Internal Rhymes ({name_b}):")
    for line_no, bar_txt, groups in rhyme_b["internal_rhymes"][:5]:
        print(f"  Line {line_no:02d}: {groups} -> \"{bar_txt}\"")

    # 5. Potential Rebuttals (TF-IDF Cosine Similarity)
    print("\n================ TOP POTENTIAL REBUTTALS (TF-IDF COSINE SIMILARITY) ================")
    for rank, item in enumerate(top_rebuttals, start=1):
        print(
            f"{rank}. Score: {item['similarity']:.4f}\n"
            f"   [{name_a} #{item['bar_a_idx']}]: {item['bar_a']}\n"
            f"   [{name_b} #{item['bar_b_idx']}]: {item['bar_b']}"
        )

    # 6. Export Color-Coded HTML & All 5 PNG Charts
    html_path = save_color_coded_rhyme_html(
        [(name_a, bars_a, rhyme_a), (name_b, bars_b, rhyme_b)]
    )
    charts.plot_vocab_and_diversity(vocab_a, vocab_b, (name_a, name_b))
    charts.plot_top_words(vocab_a["top_words"], vocab_b["top_words"], (name_a, name_b))
    charts.plot_rhyme_metrics(rhyme_a, rhyme_b, (name_a, name_b))
    charts.plot_vocab_overlap(len(excl_a), len(shared_vocab), len(excl_b), (name_a, name_b))
    charts.plot_rebuttal_similarity_heatmap(sim_matrix, names=(name_a, name_b))

    print(f"\nAll outputs generated:\n  - Summary CSV:  nlp_summary_table.csv\n  - Rhyme HTML:   {html_path}\n  - Charts folder: charts/*.png")


if __name__ == "__main__":
    main()