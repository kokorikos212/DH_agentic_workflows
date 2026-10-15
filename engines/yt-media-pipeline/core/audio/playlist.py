"""Batch and playlist orchestration for the audio subsystem.

Split out of the monolithic ``core/audio.py``. These are the *multi-item*
operations — a playlist, a links file, a whole channel — as opposed to the
single-stream fetching that lives in :mod:`core.audio.downloader`.

They are implemented as a mixin so that ``AudioDownloader.download_playlist``
and friends keep working for every existing caller (the GUI download queue,
the agent tools, the CLIs, the studio backend) while the code itself lives
in this module. The mixin relies on the host class providing:

``output_directory``, ``_recorder``, ``_last_song_id``, ``_js_runtimes``,
``_emit()``, ``sanitize_filename()`` and ``download_video()`` —
all of which :class:`~core.audio.downloader.AudioDownloader` provides.

Every loop here isolates individual failures: one unavailable, private or
crashing video is logged and skipped, and the remaining items still run.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from config.settings import get_settings
from core.audio.metadata import extract_playlist_metadata
from core.utils import get_youtube_video_link

logger = logging.getLogger(__name__)


class PlaylistMixin:
    """Multi-item download operations, mixed into ``AudioDownloader``."""

    #: yt-dlp JS-runtime opts, bound by the host class from the resolver in
    #: ``core.audio.downloader`` (Node ≥ 22 for YouTube's web client).
    _js_runtimes: Optional[dict] = None

    def download_playlist(self, url: str, fmt: str = "mp3",
                          proxy: str | dict | None = None) -> list[str]:
        """Download every video of a playlist into a per-playlist subfolder.

        Unavailable/private videos are skipped gracefully (one failed video
        logs an error and continues — it does not abort the playlist). Each
        song record stores its own video URL. When a player database is
        injected, the playlist itself is registered as a Playlists row and
        every successfully downloaded song is linked via SongPlaylist.
        """
        import yt_dlp  # lazy import

        self._emit(f"▶ Playlist: {url} (fmt={fmt})")
        flat_opts = {
            "quiet": True,
            "no_warnings": False,
            "extract_flat": True,
            "ignoreerrors": True,
        }
        if self._js_runtimes:
            flat_opts["js_runtimes"] = self._js_runtimes
        cookie_file = get_settings().cookies_file
        if cookie_file and Path(cookie_file).exists():
            flat_opts["cookiefile"] = str(cookie_file)
        try:
            with yt_dlp.YoutubeDL(flat_opts) as ydl:
                playlist_info = ydl.extract_info(url, download=False)
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to read playlist %s: %s", url, e,
                         exc_info=True)
            raise

        if playlist_info is None:
            logger.warning("Playlist unavailable or private: %s", url)
            return []

        playlist_meta = extract_playlist_metadata(playlist_info, url=url,
                                                  fmt=fmt)
        playlist_title = playlist_meta["title"]
        entries = playlist_info.get("entries") or []
        self._emit(f"Playlist '{playlist_title}': {len(entries)} entries")

        # Register the playlist itself BEFORE downloading: one Playlists row
        # per download event, with the count finalized after the loop.
        playlist_id: Optional[int] = self._recorder.record_playlist(playlist_meta)

        playlist_folder = self.output_directory / self.sanitize_filename(
            playlist_title)
        playlist_folder.mkdir(parents=True, exist_ok=True)

        downloaded: list[str] = []
        total = len(entries)
        # [VENDORED PATCH] Number the entries by their position in the
        # playlist. Files are named after their titles, so a folder listing
        # would otherwise be in title order — not the order the playlist
        # defines. Padded to the width of the largest position, because a
        # listing sorts as text and unpadded "10" lands between "1" and "2".
        # The number is the entry's position, so an entry that fails is
        # skipped rather than renumbering the ones after it: a gap in the
        # folder names the track of the playlist that is missing.
        width = max(2, len(str(total)))
        for idx, entry in enumerate(entries, 1):
            # Queue position + name for the live log: [idx/N] <title>.
            entry_title = entry.get("title") if entry else None
            entry_title = entry_title or (
                (entry or {}).get("id")) or "unknown entry"
            if not entry:
                self._emit(f"⚠️ Skipping [{idx}/{total}] {entry_title}: "
                           "empty entry", level=logging.WARNING)
                continue
            entry_url = entry.get("url") or (
                get_youtube_video_link(entry["id"]) if entry.get("id") else None
            )
            if not entry_url:
                self._emit(f"⚠️ Skipping [{idx}/{total}] {entry_title}: "
                           "no URL", level=logging.WARNING)
                continue
            self._emit(f"[{idx}/{total}] {entry_title}")
            try:
                result = self.download_video(
                    entry_url, custom_folder=playlist_folder, fmt=fmt,
                    proxy=proxy,
                    save_name=f"{idx:0{width}d}. {entry_title}",
                )
                if result:  # None = skipped (unavailable/private/failed)
                    downloaded.append(result)
                    if (playlist_id is not None
                            and self._last_song_id is not None):
                        self._recorder.link_song(self._last_song_id,
                                                 playlist_id)
            except Exception as e:  # noqa: BLE001 — continue with next video
                logger.error("Skipping video in playlist %s: %s",
                             url, e, exc_info=True)
                self._emit(f"⚠️ Skipping [{idx}/{total}] {entry_title}: {e}",
                           level=logging.ERROR)

        if playlist_id is not None:
            self._recorder.finalize_playlist(playlist_id, len(downloaded))
        self._emit(f"✅ Playlist download complete: {len(downloaded)}/"
                   f"{total} files ({playlist_title})")
        return downloaded

    def download_links_file(self, path: Path | str,
                            fmt: str = "mp3") -> list[str]:
        """Batch-download every URL in a text file (one link per line)."""
        path = Path(path)
        downloaded: list[str] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                link = line.strip()
                if not link or link.startswith("#"):
                    continue
                try:
                    kind = self.identify_link_type(link)
                    if kind == "Playlist":
                        downloaded.extend(self.download_playlist(link, fmt=fmt))
                    else:
                        result = self.download_video(link, fmt=fmt)
                        if result:  # None = skipped (unavailable/private)
                            downloaded.append(result)
                except Exception as e:  # noqa: BLE001 — keep going
                    logger.error("Failed to download %s: %s", link, e)
        return downloaded

    def download_channel_videos(self, channel_id: str, engine,
                                max_videos: int = 0) -> list[str]:
        """Download a channel's videos via the API engine.

        This wires the legacy 'Get Channel Videos' GUI capability directly
        into the engine.
        """
        videos = engine.get_channel_videos(channel_id, max_videos=max_videos)
        downloaded: list[str] = []
        for video in videos:
            video_id = video.get("video_youtube_id")
            if not video_id:
                continue
            try:
                result = self.download_video(get_youtube_video_link(video_id))
                if result:  # None = skipped (unavailable/private)
                    downloaded.append(result)
            except Exception as e:  # noqa: BLE001
                logger.error("Failed to download video %s: %s",
                             video_id, e)
        return downloaded
