#!/usr/bin/env python3
"""
Step 1: Extract audio from YouTube channel/playlist.

Usage:
    python extract_audio.py

Configure settings in config.py before running.
"""

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict

import yt_dlp
from yt_dlp.utils import DownloadError

from config import (
    CHANNEL_URL,
    START_INDEX,
    MAX_VIDEOS,
    OVERWRITE,
    DOWNLOAD_DIR,
    BASE_DIR,
)


class DownloadLimitReached(Exception):
    """Raised when we've downloaded enough videos."""
    pass


# Global counter for tracking downloads
_download_count = 0


def ensure_dirs() -> None:
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


def slugify_title(title: str) -> str:
    """Convert title to filesystem-safe underscore_case slug."""
    normalized = unicodedata.normalize("NFKD", title)
    ascii_str = normalized.encode("ascii", "ignore").decode("ascii")
    ascii_str = ascii_str.lower()
    ascii_str = re.sub(r"[^a-z0-9]+", "_", ascii_str)
    ascii_str = re.sub(r"_+", "_", ascii_str)
    ascii_str = ascii_str.strip("_")
    return ascii_str or "video"


def rename_after_download(filepath_str: str) -> None:
    """
    Post-hook: Rename the downloaded file to slugified_title__video_id.mp3
    Called after each video is fully processed.
    """
    global _download_count
    
    filepath = Path(filepath_str)
    if not filepath.exists() or filepath.suffix != ".mp3":
        return

    # Extract video_id from filename
    video_id = filepath.stem

    # Skip if already renamed (contains __)
    if "__" in video_id:
        return

    # Fetch title from YouTube
    ydl_opts = {"quiet": True, "skip_download": True, "ignoreerrors": True}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=False)

    title = info.get("title", "") if info else ""

    # Build the new filename
    slug = slugify_title(title) if title else video_id
    new_name = f"{slug}__{video_id}.mp3"
    new_path = filepath.parent / new_name

    if filepath != new_path and not new_path.exists():
        filepath.rename(new_path)
        print(f"  → Renamed to: {new_name}")

    # Increment counter and check limit
    _download_count += 1
    print(f"  [{_download_count}/{MAX_VIDEOS}] completed")
    
    if _download_count >= MAX_VIDEOS:
        raise DownloadLimitReached(f"Downloaded {MAX_VIDEOS} videos, stopping.")


def download_audio_range(url: str, start: int, count: int) -> None:
    """
    Download audio from a channel/playlist using yt-dlp.
    Uses manual counting to enforce the limit across nested playlists.
    """
    global _download_count
    _download_count = 0  # Reset counter
    
    end = start + count - 1
    print(f"Downloading videos {start}–{end} (max {count} videos)...")

    ydl_opts: Dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": str(DOWNLOAD_DIR / "%(id)s.%(ext)s"),
        "ignoreerrors": True,
        "nooverwrites": not OVERWRITE,
        # playlist_items for range selection
        "playlist_items": f"{start}-{end}",
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
        # Rename each file and enforce limit
        "post_hooks": [rename_after_download],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        try:
            ydl.download([url])
        except DownloadLimitReached as e:
            print(f"\n✓ {e}")
        except DownloadError:
            pass  # Ignore individual download errors


def main() -> None:
    ensure_dirs()

    print("=" * 60)
    print("AUDIO EXTRACTION")
    print("=" * 60)
    print(f"Channel/Playlist: {CHANNEL_URL}")
    print(f"Output directory: {BASE_DIR}")
    print(f"Range: videos {START_INDEX} to {START_INDEX + MAX_VIDEOS - 1}")
    print(f"Overwrite existing: {OVERWRITE}")
    print("=" * 60)
    print()

    download_audio_range(CHANNEL_URL, START_INDEX, MAX_VIDEOS)

    # Show what we got
    audio_files = list(DOWNLOAD_DIR.glob("*.mp3"))
    print()
    print(f"✓ Done! {len(audio_files)} audio files total in {DOWNLOAD_DIR}")


if __name__ == "__main__":
    main()
