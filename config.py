"""
Shared configuration for the audio extraction and transcription pipeline.
Edit these values to control the pipeline behavior.
"""

from pathlib import Path

# =============================================================================
# YOUTUBE SOURCE
# =============================================================================
# Use /videos to get only regular videos (no shorts, no streams)
CHANNEL_URL = ""
START_INDEX = 300       # 1-based: which video to start from (1 = newest)
MAX_VIDEOS = 200      # how many videos to process from START_INDEX

# =============================================================================
# BEHAVIOR
# =============================================================================
OVERWRITE = False     # if True, re-download and re-transcribe existing files

# =============================================================================
# TRANSCRIPTION TUNING
# =============================================================================
MODEL_NAME = "openai/whisper-medium"  # or "openai/whisper-large-v2" for better quality
BATCH_SIZE = 12       # lower if you get OOM; 8-16 is safe on 4090
CHUNK_LENGTH_S = 30   # audio chunk size for transcription

# =============================================================================
# PATHS
# =============================================================================
DOWNLOADS_ROOT = Path.cwd() / "downloads"  # Parent folder for all channels


def _derive_channel_name(url: str) -> str:
    # Remove trailing slashes and split
    parts = url.rstrip("/").split("/")
    
    # Find the @handle part (skip /videos, /shorts, /streams suffixes)
    for part in parts:
        if part.startswith("@"):
            return part[1:]  # Remove the @ prefix
    
    # Fallback for playlist URLs
    if "list=" in url:
        return "playlist"
    
    # Last resort: use last path segment
    return parts[-1] or "youtube_channel"


CHANNEL_NAME = _derive_channel_name(CHANNEL_URL)
BASE_DIR = DOWNLOADS_ROOT / CHANNEL_NAME
DOWNLOAD_DIR = BASE_DIR / "audio"
TRANSCRIPTS_DIR = BASE_DIR / "transcripts"
