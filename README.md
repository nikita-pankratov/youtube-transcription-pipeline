# YouTube Audio Extractor & Transcriber

A Python pipeline to download audio from YouTube channels/playlists and transcribe them using OpenAI's Whisper model. Optimized for NVIDIA GPUs with CUDA support.

**Use cases:**
- Building datasets for RAG (Retrieval-Augmented Generation)
- Creating training data for LLM fine-tuning (LoRA)
- Generating searchable transcripts from video content

## Features

- 📥 **Batch download** audio from YouTube channels or playlists
- 🎯 **Range selection** — process specific chunks (e.g., videos 1–50, then 51–100)
- 🚀 **GPU-accelerated transcription** with Whisper (CUDA + Flash Attention 2)
- 📝 **Structured JSON output** with timestamps and segments
- 🔄 **Resume support** — skips already-processed files
- 📁 **Clean file naming** — `video_title__video_id.mp3`

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA support (tested on RTX 4090)
- FFmpeg (for audio extraction)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/youtube-audio-extractor.git
cd youtube-audio-extractor

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### FFmpeg

Make sure FFmpeg is installed:

```bash
# Ubuntu/Debian
sudo apt update && sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows (with Chocolatey)
choco install ffmpeg
```

## Configuration

Edit `config.py` to set your options:

```python
# YouTube source
CHANNEL_URL = "https://www.youtube.com/@YourChannel/videos"  # Use /videos for regular uploads only
START_INDEX = 1       # 1-based: which video to start from (1 = newest)
MAX_VIDEOS = 50       # how many videos to process

# Behavior
OVERWRITE = False     # re-process existing files?

# Transcription tuning (adjust based on your GPU)
MODEL_NAME = "openai/whisper-medium"  # or "openai/whisper-large-v3" for better quality
BATCH_SIZE = 12       # lower if you get OOM errors
CHUNK_LENGTH_S = 30   # audio chunk size for transcription
```

### URL formats

| URL Type | What it downloads |
|----------|-------------------|
| `@Channel/videos` | Regular videos only (recommended) |
| `@Channel/shorts` | Shorts only |
| `@Channel/streams` | Live streams only |
| `@Channel` | Everything (videos + shorts + streams) |
| `playlist?list=...` | Specific playlist |

## Usage

### Full pipeline (download + transcribe)

```bash
python main.py
```

### Step by step

```bash
# Step 1: Download audio only
python extract_audio.py

# Step 2: Transcribe audio to JSON
python transcribe.py
```

### Processing in chunks

For large channels, process in batches:

```python
# config.py - Batch 1
START_INDEX = 1
MAX_VIDEOS = 50
```

```bash
python main.py  # or python extract_audio.py && python transcribe.py
```

```python
# config.py - Batch 2
START_INDEX = 51
MAX_VIDEOS = 50
```

```bash
python main.py
```

## Output

### Directory structure

```
downloads/
└── ChannelName/
    ├── audio/
    │   ├── video_title_here__abc123xyz.mp3
    │   └── another_video__def456uvw.mp3
    └── transcripts/
        ├── video_title_here__abc123xyz.json
        └── another_video__def456uvw.json
```

### JSON format

```json
{
  "id": "abc123xyz",
  "title": "Original Video Title",
  "url": "https://www.youtube.com/watch?v=abc123xyz",
  "text": "Full transcript text concatenated...",
  "segments": [
    { "start": 0.0, "end": 5.2, "text": "First segment..." },
    { "start": 5.2, "end": 12.8, "text": "Second segment..." }
  ]
}
```

## Performance

Tested on RTX 4090 (24GB VRAM) with `whisper-medium`:

| Metric | Value |
|--------|-------|
| Speed | ~6x realtime (10 min video → ~90 sec) |
| VRAM usage | ~8-10 GB |
| Storage | ~20 MB per 15-min video (MP3) |

### Model comparison

| Model | Quality | Speed | VRAM |
|-------|---------|-------|------|
| `whisper-medium` | Good | Fast | ~8 GB |
| `whisper-large-v2` | Better | Slower | ~12 GB |
| `whisper-large-v3` | Best | Slowest | ~14 GB |

## Tips

### For RAG datasets
- 50–200 videos is usually sufficient
- Quality of retrieval matters more than quantity

### For LoRA fine-tuning
- 200–500+ videos recommended for strong style transfer
- Consider trimming intro/outro segments (repetitive catchphrases can skew training)

### Handling errors
- **Age-restricted videos**: Skipped automatically (use cookies if you need them)
- **JS runtime warnings**: Safe to ignore for audio downloads
- **OOM errors**: Lower `BATCH_SIZE` in config.py

## License

MIT

## Acknowledgments

- [yt-dlp](https://github.com/yt-dlp/yt-dlp) for YouTube downloading
- [OpenAI Whisper](https://github.com/openai/whisper) for speech recognition
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) for the pipeline
