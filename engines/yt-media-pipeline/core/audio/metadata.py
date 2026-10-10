"""File-name, ID3-tag and civic-metadata helpers for the audio subsystem.

Extracted from the monolithic ``core/audio.py``. The downloader no longer
knows about the legacy music-player tables (``Songs`` / ``Artists`` /
``SongArtist``): persistence goes through :class:`MetadataRecorder`, which
routes a *normalized* metadata record to whichever sink the caller
configured — an injected ``PlayerDatabase``, a generic ``on_metadata``
callback, or nothing at all.

The record itself is schema-neutral on purpose (``title`` / ``creator`` /
``published`` rather than music-player columns), so the same extraction
path can feed a civic-discourse document store — assembly recordings,
council acts, uploaded manifests — without the downloader changing.
"""

from __future__ import annotations

from datetime import datetime
import logging
from pathlib import Path
import re
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def sanitize_filename(filename: str) -> str:
    """Strip invalid filename characters, leading dots, and clamp length."""
    sanitized = re.sub(r'[\/:*?"<>|]', "", filename)
    sanitized = sanitized.lstrip(".")
    if not sanitized:
        sanitized = "invalid_filename"
    if len(sanitized) > 255:
        sanitized = sanitized[:255]
    return sanitized


def tag_metadata(mp3_path: Path, title: str, artist: str,
                 album: Optional[str] = None) -> None:
    """Write ID3v2 tags (title/artist/album) into an mp3 file."""
    from mutagen.id3 import ID3, TIT2, TPE1, TALB  # lazy import

    try:
        tags = ID3(str(mp3_path))
    except Exception:  # noqa: BLE001 — file may lack a tag header yet
        tags = ID3()
    tags["TIT2"] = TIT2(encoding=3, text=title)
    tags["TPE1"] = TPE1(encoding=3, text=artist)
    if album:
        tags["TALB"] = TALB(encoding=3, text=album)
    tags.save(str(mp3_path))


def _publish_date(upload_date: Any) -> str:
    """Normalize yt-dlp's YYYYMMDD stamp into YYYY-MM-DD (else passthrough)."""
    upload_date = str(upload_date or "")
    if len(upload_date) == 8 and upload_date.isdigit():
        return f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
    return upload_date


def extract_media_metadata(info: Optional[dict], *, url: str = "",
                           fallback_title: str = "") -> dict:
    """Normalize a yt-dlp info dict into a schema-neutral metadata record.

    Parameters
    ----------
    info : dict or None
        The ``info`` dict returned by ``YoutubeDL.extract_info``.
    url : str, optional
        Source URL to record (falls back to the info dict's own URL).
    fallback_title : str, optional
        Title to use when the info dict carries none (the saved file stem).

    Returns
    -------
    dict
        Keys: ``title``, ``creator``, ``channel``, ``video_id``, ``url``,
        ``views``, ``duration``, ``published``, ``description``.
    """
    info = info or {}
    return {
        "title": info.get("title") or fallback_title,
        "creator": (info.get("uploader") or info.get("artist")
                    or info.get("channel") or "unknown"),
        "channel": info.get("channel") or info.get("uploader") or "",
        "video_id": info.get("id") or "",
        "url": url or info.get("webpage_url") or "",
        "views": int(info.get("view_count") or 0),
        "duration": int(info.get("duration") or 0),
        "published": _publish_date(info.get("upload_date")),
        "description": str(info.get("description") or "")[:2000],
    }


def extract_playlist_metadata(info: Optional[dict], *, url: str = "",
                              fmt: str = "") -> dict:
    """Normalize a playlist info dict (same shape rules as media metadata)."""
    info = info or {}
    return {
        "title": info.get("title") or "playlist",
        "playlist_id": info.get("id") or "",
        "channel": info.get("uploader") or info.get("channel") or "",
        "url": url,
        "fmt": fmt,
        "total_entries": len(info.get("entries") or []),
        "downloaded_at": datetime.now().isoformat(timespec="seconds"),
    }


class MetadataRecorder:
    """Routes download metadata to the configured sinks.

    Two independent sinks, both optional:

    * ``player_db`` — a :class:`core.persistence.PlayerDatabase`; songs are
      written to the legacy ``Songs``/``Artists`` schema and playlist links
      to ``SongPlaylist``. This is the only place that schema is known.
    * ``on_metadata`` — a generic ``callable(record: dict)`` notified with
      every normalized record, whatever the sink. Lets an external store
      (civic documents, analytics, a log) observe downloads without the
      downloader importing anything about it.

    With neither configured every method is a no-op — exactly what CLI and
    agent callers get today.
    """

    def __init__(self, player_db: Any = None,
                 on_metadata: Optional[Callable[[dict], None]] = None):
        self.player_db = player_db
        self.on_metadata = on_metadata

    def _notify(self, record: dict) -> None:
        """Forward one record to the generic callback (best-effort: a broken
        listener must never break a download)."""
        if self.on_metadata is None:
            return
        try:
            self.on_metadata(record)
        except Exception:  # noqa: BLE001 — observer callback is best-effort
            logger.warning("on_metadata callback failed", exc_info=True)

    def record_video(self, record: dict) -> Optional[int]:
        """Persist one downloaded item; returns the player ``song_id`` (or
        None when no player database is attached)."""
        self._notify(record)
        if self.player_db is None:
            return None
        song_id, _artist_id = self.player_db.save_song(
            title=record["title"], author=record["creator"],
            views=record["views"], length=record["duration"],
            publish_date=record["published"], link=record["url"],
        )
        return song_id

    def record_playlist(self, record: dict) -> Optional[int]:
        """Register a playlist download; returns the ``playlist_id`` (or None
        when no player database is attached)."""
        self._notify(dict(record, kind="playlist"))
        if self.player_db is None:
            return None
        return self.player_db.save_playlist(
            title=record["title"], url=record["url"],
            playlist_youtube_id=record["playlist_id"],
            channel=record["channel"], fmt=record["fmt"],
            total_entries=record["total_entries"],
            downloaded_at=record["downloaded_at"],
        )

    def link_song(self, song_id: int, playlist_id: int) -> None:
        """Wire a downloaded song into the playlist join table."""
        if self.player_db is not None:
            self.player_db.link_song_to_playlist(song_id, playlist_id)

    def finalize_playlist(self, playlist_id: int,
                          downloaded_count: int) -> None:
        """Set the final downloaded_count for a playlist download."""
        if self.player_db is not None:
            self.player_db.update_playlist_download_count(
                playlist_id, downloaded_count)
