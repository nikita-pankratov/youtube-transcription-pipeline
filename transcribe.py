#!/usr/bin/env python3
"""
Step 2: Transcribe audio files to JSON.

Usage:
    python transcribe.py

Configure settings in config.py before running.
Uses START_INDEX and MAX_VIDEOS to process in chunks (same as extract_audio.py).
Expects audio files to already exist in the download directory.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yt_dlp
from tqdm import tqdm

try:
    import torch
except ImportError as exc:
    raise SystemExit(
        "torch is required but not installed. "
        "Install it with the appropriate CUDA build for your GPU."
    ) from exc

try:
    from transformers import pipeline
    from transformers.utils import is_flash_attn_2_available
except ImportError as exc:
    raise SystemExit(
        "transformers is required but not installed. "
        "Install with `pip install transformers`."
    ) from exc

from config import (
    MODEL_NAME,
    BATCH_SIZE,
    CHUNK_LENGTH_S,
    OVERWRITE,
    DOWNLOAD_DIR,
    TRANSCRIPTS_DIR,
    START_INDEX,
    MAX_VIDEOS,
)


def ensure_dirs() -> None:
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)


def slugify_title(title: str) -> str:
    """Convert title to filesystem-safe underscore_case slug."""
    normalized = unicodedata.normalize("NFKD", title)
    ascii_str = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_str = ascii_str.lower()
    ascii_str = re.sub(r"[^a-z0-9]+", "_", ascii_str)
    ascii_str = re.sub(r"_+", "_", ascii_str)
    ascii_str = ascii_str.strip("_")
    return ascii_str or "video"


def fetch_video_metadata(video_id: str) -> Dict[str, str]:
    """Fetch metadata (title, url) for a single video id using yt-dlp."""
    ydl_opts: Dict[str, Any] = {
        "quiet": True,
        "skip_download": True,
        "ignoreerrors": True,
    }

    url = f"https://www.youtube.com/watch?v={video_id}"

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    if not info:
        return {"title": "", "url": url}

    return {
        "title": info.get("title") or "",
        "url": info.get("webpage_url") or url,
    }


def init_transcriber():
    """Initialize Whisper pipeline with GPU settings."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Ensure you have a working GPU + CUDA setup.")

    device_name = torch.cuda.get_device_name(0)
    print(f"✓ CUDA available. Using GPU: {device_name}")

    attn_impl = "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
    print(f"✓ Attention implementation: {attn_impl}")
    print(f"✓ Model: {MODEL_NAME}")
    print(f"✓ Batch size: {BATCH_SIZE}, Chunk length: {CHUNK_LENGTH_S}s")

    pipe = pipeline(
        "automatic-speech-recognition",
        model=MODEL_NAME,
        dtype=torch.float16,
        device="cuda:0",
        model_kwargs={"attn_implementation": attn_impl},
    )
    return pipe


def transcribe_file(
    transcriber,
    audio_path: Path,
    video_id: str,
    base_name: str,
    title: str,
    url: str,
) -> None:
    """Transcribe a single audio file and write JSON transcript."""
    output_path = TRANSCRIPTS_DIR / f"{base_name}.json"
    if output_path.exists() and not OVERWRITE:
        return

    outputs = transcriber(
        str(audio_path),
        chunk_length_s=CHUNK_LENGTH_S,
        batch_size=BATCH_SIZE,
        return_timestamps=True,
    )

    full_text = (outputs.get("text") or "").strip()

    segment_dicts: List[Dict[str, Any]] = []
    for chunk in outputs.get("chunks", []):
        ts = chunk.get("timestamp") or (None, None)
        start, end = ts
        if start is None or end is None:
            continue
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        segment_dicts.append({
            "start": float(start),
            "end": float(end),
            "text": text,
        })

    payload = {
        "id": video_id,
        "title": title,
        "url": url,
        "text": full_text,
        "segments": segment_dicts,
    }

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main() -> None:
    ensure_dirs()

    # Get all audio files, sorted alphabetically
    all_audio_files: List[Path] = sorted(DOWNLOAD_DIR.glob("*.mp3"))
    total_files = len(all_audio_files)

    if total_files == 0:
        print(f"No audio files found in {DOWNLOAD_DIR}")
        print("Run extract_audio.py first to download audio.")
        return

    # Apply START_INDEX and MAX_VIDEOS to select chunk
    start_idx = max(START_INDEX, 1) - 1  # Convert to 0-based
    end_idx = start_idx + MAX_VIDEOS
    selected_files = all_audio_files[start_idx:end_idx]

    print("=" * 60)
    print("TRANSCRIPTION")
    print("=" * 60)
    print(f"Audio directory: {DOWNLOAD_DIR}")
    print(f"Output directory: {TRANSCRIPTS_DIR}")
    print(f"Total audio files: {total_files}")
    print(f"Processing range: {START_INDEX}–{min(START_INDEX + MAX_VIDEOS - 1, total_files)} ({len(selected_files)} files)")
    print(f"Overwrite existing: {OVERWRITE}")
    print("=" * 60)
    print()

    if not selected_files:
        print(f"No files in range {START_INDEX}–{START_INDEX + MAX_VIDEOS - 1}")
        return

    # Build task list (only files that need transcription)
    Task = Tuple[Path, str, str, str, str]  # audio_path, video_id, base_name, title, url
    tasks: List[Task] = []

    print("Checking existing transcripts...")
    for audio_path in tqdm(selected_files, desc="Scanning", unit="file"):
        stem = audio_path.stem
        if "__" in stem:
            slug_part, video_id = stem.rsplit("__", 1)
            base_name = stem  # Already in correct format
        else:
            video_id = stem
            base_name = stem

        # Check if already transcribed
        output_path = TRANSCRIPTS_DIR / f"{base_name}.json"
        if output_path.exists() and not OVERWRITE:
            continue

        # Also check by video_id pattern (in case file was renamed differently)
        existing_jsons = list(TRANSCRIPTS_DIR.glob(f"*__{video_id}.json"))
        if existing_jsons and not OVERWRITE:
            continue

        # Get title from filename (already slugified) or fetch if needed
        if "__" in stem:
            # Title already in filename, just need URL
            title = ""  # Will fetch below
            url = f"https://www.youtube.com/watch?v={video_id}"
        else:
            title = ""
            url = f"https://www.youtube.com/watch?v={video_id}"

        tasks.append((audio_path, video_id, base_name, title, url))

    if not tasks:
        print(f"\n✓ All {len(selected_files)} files in this range already transcribed.")
        return

    # Initialize transcriber
    print(f"\nNeed to transcribe {len(tasks)} files. Initializing model...")
    transcriber = init_transcriber()

    # Transcribe with progress
    print()
    completed = 0
    for audio_path, video_id, base_name, title, url in tqdm(tasks, desc="Transcribing", unit="file"):
        # Fetch metadata if we don't have the title
        if not title:
            meta = fetch_video_metadata(video_id)
            title = meta.get("title", "")
            url = meta.get("url", url)

            # Update base_name if we got a title and it's not already formatted
            if title and "__" not in base_name:
                slug = slugify_title(title)
                base_name = f"{slug}__{video_id}"

        transcribe_file(
            transcriber=transcriber,
            audio_path=audio_path,
            video_id=video_id,
            base_name=base_name,
            title=title,
            url=url,
        )
        completed += 1

    print(f"\n✓ Done! Transcribed {completed} files.")
    print(f"  Transcripts saved to: {TRANSCRIPTS_DIR}")
    
    # Show progress hint
    next_start = START_INDEX + MAX_VIDEOS
    if next_start <= total_files:
        print(f"\n  Next batch: Set START_INDEX={next_start} in config.py")


if __name__ == "__main__":
    main()
