# Round 1 NLP Analysis Report: Smugglaz vs. Charron (FlipTop Ahon 14)

## 1. Introduction
- **Battle Selected:** *Smugglaz vs. Charron* (FlipTop Ahon 14, Day 1 — Filipino Conference), video URL: `https://youtu.be/CY2BTb2_g8w`.
- **Selection Rationale:** Modern FlipTop upload with clear timeline timestamps for Round 1 (`06:00`–`09:00` for Charron; `09:07`–`16:00` for Smugglaz), pairing an English-speaking battle rapper against a bilingual Tagalog/Taglish emcee within a focused Round 1 scope.

## 2. Data Collection & Preprocessing
- **Audio & Transcription:** Extracted Round 1 audio slices with `yt-dlp` and generated draft transcripts using `faster-whisper` (`small`, `int8` on CPU), followed by manual review and bar-by-bar formatting in `transcripts/charron.txt` and `transcripts/smugglaz.txt`.
- **Collection Challenges:** Crowd noise and reactions, Tagalog/Taglish code-switching and slang or proper names, and line-boundary segmentation where automatic splits needed review to match individual bars.
- **Preprocessing Steps:** Lowercased text and tokenized words with regex. Removed combined English (`nltk`) and Tagalog/filler stopwords for vocabulary counts, top words, N-grams, and TF-IDF similarity, while keeping raw un-filtered lines for rhyme scheme and internal rhyme checks so rhyme words were preserved.

## 3. NLP Methodology
- **Vocabulary, Lexical Diversity & N-Grams:** Computed total words, unique words, repeated word types, lexical diversity (`unique_words / total_words * 100`), top word frequencies, and bigrams/trigrams (`nltk.ngrams`) from stopword-filtered tokens.
- **Rhyme Scheme, Density, Streak & Internal Rhymes:** Mapped words to rhyme keys using `pronouncing` (CMU Pronouncing Dictionary rhyme parts) for English words with a Tagalog vowel-equivalence fallback (`e`/`i` and `o`/`u` normalization plus ending vowel/consonant pattern) to assign rhyme labels, calculate rhyme density and longest consecutive rhyme streak, and detect internal rhymes within individual bars.
- **Rebuttal Candidate Ranking:** Vectorized bars with `TfidfVectorizer` (`ngram_range=(1, 2)`, stopword removal) and computed `cosine_similarity` between Charron's bars and Smugglaz's bars to surface high-overlap candidate pairs.

## 4. Source Code & Live Demonstration Walkthrough
During the walkthrough, run `python analyze.py` to regenerate `nlp_summary_table.csv`, `rhyme_schemes.html`, and `charts/01_*.png` through `charts/05_*.png`, walk through `tokenize_bar`, `get_rhyme_key` / `analyze_rhymes`, and `detect_rebuttals`, and inspect the output files.

## 5. Findings & Discussion

### Three Linguistic Discoveries
1. **Language & Code-Switching Contrast:** Charron's top filtered tokens center on English battle and reference terms (`like`, `filipino`, `got`, `white`), whereas Smugglaz's top tokens reflect Tagalog/Taglish code-switching (`parang`, `kong`, `di`, `versus`, `english`, `charon`, `tagalog`).
2. **Rhyme Density & Streak Differences:** Smugglaz showed a higher rhyme density (`66.48%` vs. `27.59%`) and a longer consecutive rhyme streak (`3` vs. `1`), while both emcees maintained high lexical diversity (`82.74%` for Charron vs. `81.39%` for Smugglaz).
3. **Line Count & Vocabulary Overlap:** Smugglaz's longer Round 1 segment yielded more lines (`179` vs. `29` for Charron) and more exclusive vocabulary (`382` vs. `171` unique words), with `16` shared words (such as `like`, `white`, `got`, and `one`) across their filtered vocabularies.

### Three Rhyme Pattern Examples
- **Smugglaz `[D]` (`nose`):** `"I got an ugly nose"` (Line 07) and `"I got a big nose"` (Lines 10–11), illustrating repeated end-word/phonetic rhyme grouping in `rhyme_schemes.html`.
- **Smugglaz `[A]` (`said`):** `"He said"` (Line 01) and `"And he said"` (Line 06), grouped under matching rhyme label `A`.
- **Charron `[B]` (`you`):** `"jeeber you ain't got it you ain't got to yell it I'm about to bug out hope you"` (Line 09) and `"because they loved you verse Abra than cadaver you disappeared we thought you"` (Line 17), sharing end-rhyme label `B`.

### Internal Rhymes (1 True Match & 1 Noisy/Non-Exact Case)
- **True / Strong Internal Match:** Smugglaz Line 31 (`"Sigilang magmukaka jang tanga"`), where `magmukaka` and `tanga` match on ending vowel sound (`-a`).
- **Noisy / Slant Case:** Charron Line 01 (`"Hey what up flip top we go hand in hand I'll make you pay for this pussy"`), where `hey` and `pay` pair as a slant/assonance match rather than an exact rhyme.

### Two Potential Rebuttal Matches & Judgment
1. **Candidate 1 (Cosine Similarity `0.2670`):** Charron #29 (`"you got sun by the white like a Filipino flag"`) and Smugglaz #59 (`"White?"`). **Judgment:** Genuine topical/call-and-response overlap around the word `"white"`, with a moderate score due to short/sparse TF-IDF vectors.
2. **Candidate 2 (Cosine Similarity `0.2173`):** Charron #2 (`"Amsterdam saying he has bars it's like saying I have a tan the streets know I'm"`) and Smugglaz #48 (`"Beating me is like you saying you will be the new lead in Black Panther"`). **Judgment:** Structural/phrasing coincidence rather than a true rebuttal—both lines use `"like ... saying"` to frame a comparison rather than directly answering a specific punchline.

## 6. Validation, Limitations & Improvements
- **Validation & Limitations:** Spot-checking rhyme labels and top similarity pairs shows lexical TF-IDF catches exact or near-exact word/phrase overlap well, but Tagalog affixes/homophones and automatic line splitting can create noisy matches or miss semantic callbacks expressed in different words.
- **Proposed Improvement:** Incorporate Tagalog morphological normalization/stemming and compare TF-IDF rankings against semantic sentence embeddings to better separate true conceptual rebuttals from surface phrasing matches.

## 7. Conclusion
Round 1 of *Smugglaz vs. Charron* demonstrates clear measurable differences in language switching, rhyme density and streaks, and line segmentation, while confirming that automated NLP outputs are strongest when paired with human reading of context and punchline intent.