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
"""

from __future__ import annotations

from datetime import datetime
import logging
import os
from pathlib import Path
import re
import threading
from typing import Callable, Optional

from config.settings import get_settings
from core.persistence import PlayerDatabase
from core.utils import find_node_runtime, get_youtube_video_link

logger = logging.getLogger(__name__)

#: yt-dlp JS-runtime opts resolved once at import. Modern YouTube extraction
#: needs a JS runtime for the web client; without one yt-dlp falls back to
#: slower android/web_safari players (extra round-trips and SABR 403s on
#: some formats). Node is usually nvm-managed and only on PATH inside
#: interactive shells, so find_node_runtime() globs the nvm root as well.
_JS_RUNTIMES = None
_node_bin = find_node_runtime()
if _node_bin:
    _JS_RUNTIMES = {"node": {"path": _node_bin}}

#: Loaded Whisper models kept across transcribe_audio calls (see below).
_WHISPER_MODELS: dict = {}
_WHISPER_MODELS_LOCK = threading.Lock()


class AudioDownloader:
    """Downloads YouTube videos/playlists as audio or video via yt-dlp."""

    #: FFmpegExtractAudio `preferredquality` per output codec
    #: (None = not applicable for lossless codecs).
    FORMAT_QUALITY = {"mp3": "320", "m4a": "192", "wav": None}

    #: Container formats that keep the video stream (remuxed, not extracted).
    VIDEO_FORMATS = {"mp4"}

    def __init__(self, output_directory: Path | str = "downloads",
                 player_db: Optional[PlayerDatabase] = None,
                 on_event: Optional[Callable[[str], None]] = None):
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.player_db = player_db
        #: song_id of the most recent successful download (single-use:
        #: reset at the top of download_video so failures never leave a
        #: stale id behind for download_playlist to link).
        self._last_song_id: Optional[int] = None
        #: Full yt-dlp info dict of the most recent download_video call,
        #: so callers can register metadata without a second extraction.
        self.last_info: Optional[dict] = None
        #: Optional GUI-facing callback receiving user-facing progress
        #: lines ("[3/25] Title"); the queue attaches its log appender.
        #: None (default) keeps CLI/agent callers behaving exactly as before.
        self.on_event = on_event
        #: True once the progress hook has emitted the real video title
        #: for the current download_video call.
        self._hook_title_emitted = False
        self.logger = logging.getLogger(__name__)

    def _emit(self, msg: str, *, level: int = logging.INFO) -> None:
        """Log AND forward a user-facing line to the GUI callback (if any).

        The callback is best-effort: a broken listener must never break a
        download.
        """
        self.logger.log(level, "%s", msg)
        if self.on_event is not None:
            try:
                self.on_event(msg)
            except Exception:  # noqa: BLE001 — UI callback is best-effort
                pass

    def _progress_hook(self, d: dict) -> None:
        """Emit the real video title once, when the download actually starts.

        `info["title"]` is only known after extract_info returns, so this
        yt-dlp hook is the only way to surface the title live at the start
        of a single-video download.
        """
        if d.get("status") != "downloading" or self._hook_title_emitted:
            return
        info = d.get("info_dict") or {}
        title = info.get("title")
        if title:
            self._hook_title_emitted = True
            self._emit(f"⬇ Downloading: {title}")

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """Strip invalid filename characters, leading dots, and clamp length."""
        sanitized = re.sub(r'[\/:*?"<>|]', "", filename)
        sanitized = sanitized.lstrip(".")
        if not sanitized:
            sanitized = "invalid_filename"
        if len(sanitized) > 255:
            sanitized = sanitized[:255]
        return sanitized

    def identify_link_type(self, link: str) -> str:
        """Classify a URL as 'Video', 'Playlist' or 'unknown' (via yt-dlp)."""
        import yt_dlp  # lazy import

        try:
            opts = {"quiet": True, "no_warnings": True}
            if _JS_RUNTIMES:
                opts["js_runtimes"] = _JS_RUNTIMES
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(link, download=False)
            if info and (info.get("_type") == "playlist" or "entries" in info):
                return "Playlist"
            return "Video"
        except Exception:  # noqa: BLE001 — yt-dlp raises DownloadError & friends
            return "unknown"

    @staticmethod
    def _proxy_url(proxy: str | dict | None) -> Optional[str]:
        """Normalize a proxy argument into a single proxy URL string."""
        if not proxy:
            return None
        if isinstance(proxy, dict):
            return proxy.get("http") or proxy.get("https")
        return str(proxy)

    def _ydl_options(self, target_dir: str, fmt: str = "mp3",
                     proxy: str | dict | None = None,
                     save_name: Optional[str] = None) -> dict:
        """Build the yt-dlp options dict for audio extraction or video
        remuxing (mp4). `save_name` overrides the output base filename
        (the video title by default)."""
        if fmt not in self.FORMAT_QUALITY and fmt not in self.VIDEO_FORMATS:
            raise ValueError(
                f"Unsupported format '{fmt}'; choose one of "
                f"{sorted(set(self.FORMAT_QUALITY) | self.VIDEO_FORMATS)}"
            )

        # Optional custom base name for the output file (a trailing media
        # extension is stripped, then the name is sanitized).
        base = "%(title)s"
        if save_name:
            name = save_name.strip()
            if name.lower().endswith((".mp3", ".m4a", ".wav", ".mp4")):
                name = name[:-4]
            base = self.sanitize_filename(name)

        # Skip unavailable/private videos gracefully instead of raising.
        opts = {
            "outtmpl": os.path.join(target_dir, f"{base}.%(ext)s"),
            "ignoreerrors": True,
            "skip_download": False,
            "quiet": False,
            "no_warnings": False,
            "nocheckcertificate": True,
            # download_video handles ONE video; playlist URLs belong to
            # download_playlist.
            "noplaylist": True,
        }

        # Modern YouTube extraction requires a JS runtime (deno is the
        # yt-dlp default, which is rarely installed); use the system Node
        # when available so web-client formats resolve without SABR 403s.
        if _JS_RUNTIMES:
            opts["js_runtimes"] = _JS_RUNTIMES

        if fmt in self.VIDEO_FORMATS:
            # Video: merge the best separate video+audio streams (or the best
            # combined stream) into a real mp4 container via ffmpeg.
            opts["format"] = "bestvideo+bestaudio/best"
            opts["merge_output_format"] = fmt
        else:
            opts["format"] = "bestaudio/best"
            opts["postprocessors"] = [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": fmt,
            }]
            quality = self.FORMAT_QUALITY[fmt]
            if quality:
                opts["postprocessors"][0]["preferredquality"] = quality

        proxy_url = self._proxy_url(proxy)
        if proxy_url:
            opts["proxy"] = proxy_url

        # Optional cookie support: load a Netscape-format cookies file if
        # COOKIES_FILE is configured in the environment (.env).
        cookie_file = get_settings().cookies_file
        if cookie_file:
            if Path(cookie_file).exists():
                opts["cookiefile"] = str(cookie_file)
            else:
                self.logger.warning("COOKIES_FILE not found, ignoring: %s",
                                    cookie_file)

        # GUI-only: forward yt-dlp download-start events so the UI can show
        # the real video title live. CLI/agent callers (no callback) keep
        # the exact same options dict as before.
        if self.on_event is not None:
            opts["progress_hooks"] = [self._progress_hook]
        return opts

    @staticmethod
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

    # ------------------------------------------------------------------ #
    # Downloads
    # ------------------------------------------------------------------ #

    def download_video(self, url: str, custom_folder: str | Path | None = None,
                       fmt: str = "mp3",
                       proxy: str | dict | None = None,
                       save_name: Optional[str] = None) -> Optional[str]:
        """Download the content of a single URL as audio or video.

        The download is performed with a unified `yt_dlp.YoutubeDL` handler.
        Audio formats (mp3/m4a/wav) fetch the best audio stream and re-encode
        it through the FFmpegExtractAudio postprocessor (mp3 at 320 kbps by
        default) — files are never renamed in place. The mp4 format merges
        the best separate video+audio streams into a real mp4 container via
        ffmpeg. Unavailable/private videos are skipped gracefully
        (`ignoreerrors`); optional cookies can be supplied via the
        `COOKIES_FILE` environment variable (.env).

        Parameters
        ----------
        url : str
            A single YouTube video URL (playlist URLs belong to
            `download_playlist`).
        custom_folder : str or Path, optional
            Target directory; defaults to the downloader's output directory.
        fmt : str, optional
            Output format: mp3 (default), m4a, wav, or mp4 (video).
        proxy : str or dict, optional
            Proxy URL (or requests-style proxy dict) for the download.
        save_name : str, optional
            Custom base name for the saved file (extension added
            automatically); defaults to the video title.

        Returns
        -------
        str or None
            Path to the downloaded file, or None if the video was
            unavailable/private or the download failed.
        """
        import yt_dlp  # lazy import

        target_dir = custom_folder if custom_folder else self.output_directory
        target_dir = Path(target_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        # Reset the last-song bookmark so a failed download never links a
        # stale song id to a playlist.
        self._last_song_id = None
        # The progress hook emits the title once per download_video call.
        self._hook_title_emitted = False

        ydl_opts = self._ydl_options(str(target_dir), fmt=fmt, proxy=proxy,
                                     save_name=save_name)
        self._emit(f"⬇ Downloading: {url} (fmt={fmt})")

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                self.last_info = info
                if info is None:
                    self.logger.warning(
                        "Skipped unavailable or private video: %s", url)
                    self._emit(f"⚠️ Skipped unavailable or private video: "
                               f"{url}", level=logging.WARNING)
                    return None
                filename = ydl.prepare_filename(info)

            # Account for the postprocessor extension change
            # (.webm/.m4a -> .mp3/.m4a/.wav, or the merged .mp4 container).
            base_filename, _ = os.path.splitext(filename)
            final_path = Path(f"{base_filename}.{fmt}")
            if not final_path.exists():
                if Path(filename).exists():
                    self.logger.warning(
                        "Postprocessor output not found; keeping original: %s",
                        filename,
                    )
                    final_path = Path(filename)
                else:
                    raise FileNotFoundError(
                        f"Neither {final_path} nor {filename} exists after "
                        "download."
                    )

            # Persist metadata (each song stores its OWN url).
            title = info.get("title") or final_path.stem
            artist = (info.get("uploader") or info.get("artist")
                      or info.get("channel") or "unknown")
            views = int(info.get("view_count") or 0)
            length = int(info.get("duration") or 0)
            upload_date = info.get("upload_date") or ""
            publish_date = (
                f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                if len(upload_date) == 8 else upload_date
            )
            if self.player_db is not None:
                song_id, _artist_id = self.player_db.save_song(
                    title=title, author=artist, views=views, length=length,
                    publish_date=publish_date, link=url,
                )
                self._last_song_id = song_id
            if fmt == "mp3":
                self.tag_metadata(final_path, title, artist)

            self.logger.info("Media saved to %s", final_path)
            self._emit(f"✅ Media saved to {final_path}")
            return str(final_path)

        except Exception as e:  # noqa: BLE001 — log and skip gracefully
            self.logger.error("Error processing %s: %s", url, e, exc_info=True)
            self._emit(f"⚠️ Error processing {url}: {e}",
                       level=logging.ERROR)
            return None

    def download_audio(self, url: str, custom_folder: str | Path | None = None,
                       fmt: str = "mp3",
                       proxy: str | dict | None = None,
                       save_name: Optional[str] = None) -> Optional[str]:
        """Backward-compatible alias for :meth:`download_video` (audio
        extraction stays the default — `fmt` defaults to mp3)."""
        return self.download_video(url, custom_folder=custom_folder, fmt=fmt,
                                   proxy=proxy, save_name=save_name)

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
        if _JS_RUNTIMES:
            flat_opts["js_runtimes"] = _JS_RUNTIMES
        cookie_file = get_settings().cookies_file
        if cookie_file and Path(cookie_file).exists():
            flat_opts["cookiefile"] = str(cookie_file)
        try:
            with yt_dlp.YoutubeDL(flat_opts) as ydl:
                playlist_info = ydl.extract_info(url, download=False)
        except Exception as e:  # noqa: BLE001
            self.logger.error("Failed to read playlist %s: %s", url, e,
                              exc_info=True)
            raise

        if playlist_info is None:
            self.logger.warning("Playlist unavailable or private: %s", url)
            return []

        playlist_title = playlist_info.get("title") or "playlist"
        entries = playlist_info.get("entries") or []
        self._emit(f"Playlist '{playlist_title}': {len(entries)} entries")

        # Register the playlist itself BEFORE downloading: one Playlists row
        # per download event, with the count finalized after the loop.
        playlist_id: Optional[int] = None
        if self.player_db is not None:
            playlist_id = self.player_db.save_playlist(
                title=playlist_title,
                url=url,
                playlist_youtube_id=playlist_info.get("id") or "",
                channel=(playlist_info.get("uploader")
                         or playlist_info.get("channel") or ""),
                fmt=fmt,
                total_entries=len(entries),
                downloaded_at=datetime.now().isoformat(timespec="seconds"),
            )

        playlist_folder = self.output_directory / self.sanitize_filename(
            playlist_title)
        playlist_folder.mkdir(parents=True, exist_ok=True)

        downloaded: list[str] = []
        total = len(entries)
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
                )
                if result:  # None = skipped (unavailable/private/failed)
                    downloaded.append(result)
                    if (playlist_id is not None
                            and self._last_song_id is not None):
                        self.player_db.link_song_to_playlist(
                            self._last_song_id, playlist_id)
            except Exception as e:  # noqa: BLE001 — continue with next video
                self.logger.error("Skipping video in playlist %s: %s",
                                  url, e, exc_info=True)
                self._emit(f"⚠️ Skipping [{idx}/{total}] {entry_title}: {e}",
                           level=logging.ERROR)

        if playlist_id is not None:
            self.player_db.update_playlist_download_count(
                playlist_id, len(downloaded))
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
                    self.logger.error("Failed to download %s: %s", link, e)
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
                self.logger.error("Failed to download video %s: %s",
                                  video_id, e)
        return downloaded


def transcribe_audio(audio_path: Path | str, model_name: str = "base",
                     language: Optional[str] = "el") -> str:
    """Transcribe an audio file with OpenAI Whisper.

    Whisper is imported lazily so the rest of the pipeline works without the
    optional `openai-whisper` package installed. Loaded models are cached in
    the module so repeated calls (e.g. channel ingestion) load once.

    Parameters
    ----------
    audio_path : Path or str
        Path to the audio file (mp3/webm/m4a/wav).
    model_name : str, optional
        Whisper model size: tiny, base, small, medium, large (default base).
    language : str, optional
        ISO language code hint (default "el" for Greek).

    Returns
    -------
    str
        The transcribed text.
    """
    try:
        import whisper
    except ImportError as e:
        raise ImportError(
            "openai-whisper is required for transcription. "
            "Install it with: pip install openai-whisper"
        ) from e

    logger = logging.getLogger(__name__)
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")
    logger.info("Transcribing '%s' with Whisper model '%s'",
                audio_path, model_name)
    # Cache the loaded model across calls: channel ingestion transcribes
    # many files per run and reloading the model per file costs seconds
    # each time. The lock only guards the (rare) concurrent first load.
    with _WHISPER_MODELS_LOCK:
        model = _WHISPER_MODELS.get(model_name)
        if model is None:
            model = whisper.load_model(model_name)
            _WHISPER_MODELS[model_name] = model
    # fp16=False: whisper falls back to FP32 on CPU anyway, so passing it
    # explicitly skips the wasted conversion attempt and its warning.
    result = model.transcribe(str(audio_path), language=language, fp16=False)
    return str(result["text"])
