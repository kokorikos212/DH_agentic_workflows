"""ASR pre-processing for this studio's ingestion layer.

This is ``talos_src.core.audio`` — **not** the vendored engine's
``core.audio`` package under ``engines/yt-media-pipeline`` (see
``docs/VENDORED.md``; the engine checkout is never modified from here).
It sits in front of that engine's ``transcribe_audio`` call: format
normalization, signal cleanup and long-pause removal, with an automatic
fallback to the original file on any failure.
"""

from .preprocessing import preprocess_audio

__all__ = ["preprocess_audio"]
