"""Resilient audio/media download and conversion via yt-dlp.

Rewrite of the legacy pytube-based Downloader with the known bugs fixed:

  - audio downloads ALWAYS re-encode through yt-dlp's FFmpegExtractAudio
    postprocessor (the legacy code renamed .webm files to .mp3 without
    converting them); mp4 downloads merge the best video+audio streams
    into a real mp4 container via ffmpeg;
  - each song stores its OWN video URL, not the playlist URL;
  - one failed video no longer aborts the whole playlist;
  - Songs/Artists/SongArtist are persisted through PlayerDatabase, which
    wires the many-to-many join table correctly.

No pytubefix/pytube dependency: all fetching and conversion go through the
native `yt_dlp.YoutubeDL` Python API.

This package is the public facade — ``from core.audio import
AudioDownloader, transcribe_audio`` keeps working exactly as it did when
this was a single module. The implementation is split by responsibility:

======================  ==================================================
``core/audio/downloader``  the yt-dlp stream engine: format negotiation,
                           JS-runtime binding, single-video fetching
``core/audio/playlist``    batch orchestration: playlists, links files,
                           channel sweeps (mixed into AudioDownloader)
``core/audio/metadata``    filenames, ID3 tags, schema-neutral metadata
                           extraction + the recording sinks
``core/audio/transcriber`` Whisper ASR: lazy import, thread-safe model
                           cache, transcription
======================  ==================================================

Import the submodules directly for the smaller pieces
(``from core.audio.metadata import MetadataRecorder``); the two names
below are the stable public API.
"""

from core.audio.downloader import AudioDownloader
from core.audio.transcriber import transcribe_audio

__all__ = ["AudioDownloader", "transcribe_audio"]
