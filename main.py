#!/usr/bin/env python3
"""
Full pipeline: Extract audio + Transcribe.

Usage:
    python main.py           # runs both steps
    python extract_audio.py  # only download audio
    python transcribe.py     # only transcribe existing audio

Configure settings in config.py before running.
"""

import extract_audio
import transcribe


def main() -> None:
    print()
    print("╔" + "═" * 58 + "╗")
    print("║" + " YOUTUBE AUDIO EXTRACTION & TRANSCRIPTION PIPELINE ".center(58) + "║")
    print("╚" + "═" * 58 + "╝")
    print()

    # Step 1: Extract audio
    extract_audio.main()

    print()
    print("-" * 60)
    print()

    # Step 2: Transcribe
    transcribe.main()


if __name__ == "__main__":
    main()
