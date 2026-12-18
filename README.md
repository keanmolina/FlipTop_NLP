# FlipTop NLP Analysis

Individual NLP analysis of Round 1 from **FlipTop - Smugglaz vs Charron (Subtitle Battle)** (FlipTop Ahon 14, Day 1).

- **Battle Video:** https://youtu.be/CY2BTb2_g8w
- **Round 1 Segments:** Charron (`06:00` - `09:00`), Smugglaz (`09:07` - `16:00`)

## Project Structure

- `transcribe.py`: Downloads Round 1 audio clips with `yt-dlp` and generates draft transcripts via `faster-whisper`.
- `analyze.py`: Runs text preprocessing, vocabulary/lexical diversity analysis, N-grams, hybrid English/Tagalog rhyme scheme and internal rhyme detection, TF-IDF cosine similarity rebuttal candidate ranking, and chart/report generation.
- `charts.py`: Generates PNG charts saved under `charts/`.
- `transcripts/charron.txt` & `transcripts/smugglaz.txt`: Self-reviewed Round 1 bar transcripts (one bar per line).
- `nlp_summary_table.csv`: Summary comparison table of key metrics.
- `rhyme_schemes.html`: Color-coded rhyme pattern and end-word visualization.
- `charts/*.png`: Generated visualization charts.

## Setup & Dependencies

1. Ensure Python (3.11+ / tested on 3.14) and a virtual environment are set up and activated.
2. Install required packages:

```bash
'''pip install -U "yt-dlp[default,deno]" faster-whisper nltk scikit-learn matplotlib numpy pandas pronouncing av==18.1.0 imageio-ffmpeg

## How to Run

1. Transcribe Round 1 audio (optional if transcripts already exist):

```bash
python transcribe.py
```

2. Run NLP analysis and generate charts:

```bash
python analyze.py
```