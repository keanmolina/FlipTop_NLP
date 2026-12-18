import imageio_ffmpeg
import re
import subprocess
from pathlib import Path
from faster_whisper import WhisperModel

YOUTUBE_URL = "https://www.youtube.com/watch?v=CY2BTb2_g8w"

SEGMENTS = [
    ("charron", "06:00", "09:00", "en"),
    ("smugglaz", "09:07", "16:00", None),
]


def download_audio_clip(url: str, start: str, end: str, out_mp3: Path) -> None:
    if out_mp3.exists():
        print(f"Using existing audio: {out_mp3}")
        return
    print(f"Downloading {out_mp3.name} ({start} -> {end})...")
    cmd = [
        "yt-dlp",
        "--ffmpeg-location", imageio_ffmpeg.get_ffmpeg_exe(),
        "-x",
        "--audio-format", "mp3",
        "--download-sections", f"*{start}-{end}",
        url,
        "-o", str(out_mp3),
    ]
    subprocess.run(cmd, check=True)


def split_into_bars(segments) -> tuple[list[str], list[str]]:
    timestamped = []
    bars = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        timestamped.append(f"[{seg.start:06.2f}s -> {seg.end:06.2f}s] {text}")
        for chunk in re.split(r"(?<=[.!?])\s+|,\s+", text):
            cleaned = chunk.strip(" ,.-")
            if cleaned:
                bars.append(cleaned)
    return timestamped, bars


def main() -> None:
    audio_dir = Path("audio_logs")
    transcript_dir = Path("transcripts")
    audio_dir.mkdir(exist_ok=True)
    transcript_dir.mkdir(exist_ok=True)

    print("Loading Whisper 'small' model on CPU...")
    model = WhisperModel("small", device="cpu", compute_type="int8")

    for name, start, end, lang in SEGMENTS:
        mp3_path = audio_dir / f"{name}_r1.mp3"
        download_audio_clip(YOUTUBE_URL, start, end, mp3_path)

        print(f"Transcribing {name} Round 1...")
        segments, info = model.transcribe(
            str(mp3_path),
            language=lang,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )
        print(f"  Detected language: {info.language} ({info.language_probability:.2f})")

        ts_lines, draft_bars = split_into_bars(segments)

        (audio_dir / f"{name}_timestamped.txt").write_text("\n".join(ts_lines), encoding="utf-8")
        (transcript_dir / f"{name}.txt").write_text("\n".join(draft_bars), encoding="utf-8")
        print(f"  Saved {len(draft_bars)} draft bars to transcripts/{name}.txt\n")


if __name__ == "__main__":
    main()