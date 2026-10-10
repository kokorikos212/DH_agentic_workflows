"""Compatibility shim — the audio engine lives in ``core.audio``.

``AudioDownloader`` and ``transcribe_audio`` are implemented by the vendored
``core.audio`` package under ``engines/yt-media-pipeline`` (see
``docs/VENDORED.md``), and that is what every consumer in this repository
imports directly: ``talos_src.core.ingestion.service``,
``scripts/e2e_pipeline.py``, ``scripts/cli.py``,
``scripts/verify_backend_imports.py`` and the test suite all do
``from core.audio import ...``.

This module used to carry a private copy of that engine, which drifted out of
date with it. It was never imported under any reachable name — ``src.audio``
is Digital_Humanities' package on ``sys.path``, and this repository's own
package is loaded under the ``talos_src`` alias (see ``src/__init__.py`` and
the bootstrap in ``app.py``).

It is kept as a re-export so the local name resolves to the single canonical
implementation rather than to a stale fork. ``AudioDownloader`` keeps its full
surface: ``download_video`` / ``download_audio``, the batch operations
``download_playlist`` / ``download_links_file`` / ``download_channel_videos``
(via ``core.audio.playlist.PlaylistMixin``), and the ``sanitize_filename`` /
``tag_metadata`` helpers.
"""

from __future__ import annotations

try:
    from core.audio import AudioDownloader, transcribe_audio
except ImportError as exc:  # `core.*` resolves only with the engine on sys.path
    raise ImportError(
        "talos_src.audio re-exports the vendored yt-media-pipeline audio "
        "engine, so that package must be importable: add "
        "engines/yt-media-pipeline to sys.path first (src/paths.py's "
        "bind_engine_paths() does this on startup, as do app.py and "
        "tests/conftest.py)."
    ) from exc

__all__ = ["AudioDownloader", "transcribe_audio"]
