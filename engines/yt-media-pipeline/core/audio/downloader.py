"""Core yt-dlp stream engine: format negotiation and single-video fetching.

Split out of the monolithic ``core/audio.py``. This module owns exactly two
things:

  * **format negotiation** — audio formats (mp3/m4a/wav) are always
    re-encoded through yt-dlp's ``FFmpegExtractAudio`` postprocessor (the
    legacy code renamed ``.webm`` files to ``.mp3`` without converting
    them); ``mp4`` merges the best separate video+audio streams into a real
    mp4 container via ffmpeg;
  * **runtime environment binding** — the Node binary yt-dlp needs for
    YouTube's web client (see ``_JS_RUNTIMES`` below).

Multi-item operations (playlists, links files, channels) live in
:mod:`core.audio.playlist` and are mixed into :class:`AudioDownloader`;
Whisper ASR lives in :mod:`core.audio.transcriber`.

No pytubefix/pytube dependency: all fetching and conversion go through the
native ``yt_dlp.YoutubeDL`` Python API.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import time
from typing import Callable, Optional

from config.settings import get_settings
from core.audio.metadata import (
    MetadataRecorder,
    extract_media_metadata,
    sanitize_filename,
    tag_metadata,
)
from core.audio.playlist import PlaylistMixin
from core.persistence import PlayerDatabase
from core.utils import find_node_runtime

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


class AudioDownloader(PlaylistMixin):
    """Downloads YouTube videos/playlists as audio or video via yt-dlp."""

    #: FFmpegExtractAudio `preferredquality` per output codec
    #: (None = not applicable for lossless codecs).
    FORMAT_QUALITY = {"mp3": "320", "m4a": "192", "wav": None}

    #: Container formats that keep the video stream (remuxed, not extracted).
    VIDEO_FORMATS = {"mp4"}

    #: Exposed to the playlist mixin (download_playlist's flat extraction
    #: needs the same JS runtime binding).
    _js_runtimes = _JS_RUNTIMES

    def __init__(self, output_directory: Path | str = "downloads",
                 player_db: Optional[PlayerDatabase] = None,
                 on_event: Optional[Callable[[str], None]] = None,
                 on_metadata: Optional[Callable[[dict], None]] = None):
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
        #: Human-readable reason the most recent download_video call returned
        #: None (unavailable/private, missing ffmpeg, postprocessing failure).
        #: Callers that report per-track status can surface the real cause
        #: instead of guessing "unavailable".
        self.last_error: str = ""
        #: Optional GUI-facing callback receiving user-facing progress
        #: lines ("[3/25] Title"); the queue attaches its log appender.
        #: None (default) keeps CLI/agent callers behaving exactly as before.
        self.on_event = on_event
        #: True once the progress hook has emitted the real video title
        #: for the current download_video call.
        self._hook_title_emitted = False
        #: Last percentage the hook reported for the current download_video
        #: call; progress is emitted in 5% steps, not once per chunk.
        self._hook_last_pct = 0
        #: Persistence sink(s): the player database above and/or a generic
        #: `on_metadata(record)` observer. Keeping the routing in one place
        #: means this class never touches the Songs/Artists schema itself.
        self._recorder = MetadataRecorder(player_db=player_db,
                                          on_metadata=on_metadata)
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
        """Emit the real video title once, then coarse download percentages.

        `info["title"]` is only known after extract_info returns, so this
        yt-dlp hook is the only way to surface the title live at the start
        of a single-video download. It is also the only source of
        byte-level progress: the job bar used to sit at its stage entry
        value until the file was already saved.
        """
        if d.get("status") != "downloading":
            return
        info = d.get("info_dict") or {}
        title = info.get("title")
        if title and not self._hook_title_emitted:
            self._hook_title_emitted = True
            self._emit(f"⬇ Downloading: {title}")

        # [VENDORED PATCH] Report progress in 5% steps so a listener can move
        # a progress bar without the log turning into one line per chunk.
        # Consumers ignore these for playlists, where the queue count is the
        # better measure; the event stays harmless for every other caller.
        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
        done = d.get("downloaded_bytes") or 0
        if total:
            pct = int(done * 100 / total)
            if pct >= self._hook_last_pct + 5:
                self._hook_last_pct = pct
                self._emit(f"⬇ Progress: {pct}%")

    # ------------------------------------------------------------------ #
    # Utilities
    # ------------------------------------------------------------------ #

    #: Delegates to core.audio.metadata; kept as a staticmethod so callers
    #: (and tests) can keep patching AudioDownloader.sanitize_filename.
    sanitize_filename = staticmethod(sanitize_filename)
    tag_metadata = staticmethod(tag_metadata)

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

    # [VENDORED PATCH] See the playlist guard in download_video. yt-dlp marks
    # a playlist result with `_type`; the `entries` check also catches the
    # multi-entry dicts produced without it, while a single video — which
    # carries `ext` — is never mistaken for one.
    @staticmethod
    def _is_playlist_result(info: dict) -> bool:
        """True when yt-dlp answered a download with a whole playlist."""
        if info.get("_type") == "playlist":
            return True
        return isinstance(info.get("entries"), list) and not info.get("ext")

    @staticmethod
    def _playlist_entry_count(info: dict) -> int:
        """Number of entries yt-dlp reported (playlist results only)."""
        return len([e for e in (info.get("entries") or []) if e])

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
        self.last_error = ""
        # The progress hook emits the title once per download_video call.
        self._hook_title_emitted = False
        self._hook_last_pct = 0

        ydl_opts = self._ydl_options(str(target_dir), fmt=fmt, proxy=proxy,
                                     save_name=save_name)
        self._emit(f"⬇ Downloading: {url} (fmt={fmt})")

        try:
            _t0 = time.monotonic()
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                self.logger.info(
                    "extracting info + downloading (fmt=%s) — this includes "
                    "the ffmpeg [ExtractAudio] conversion step…", fmt)
                info = ydl.extract_info(url, download=True)
                self.last_info = info
                self.logger.info(
                    "extract + download + postprocess finished in %.1fs",
                    time.monotonic() - _t0)
                if info is None:
                    self.last_error = "unavailable or private video"
                    self.logger.warning(
                        "Skipped unavailable or private video: %s", url)
                    self._emit(f"⚠️ Skipped unavailable or private video: "
                               f"{url}", level=logging.WARNING)
                    return None
                # [VENDORED PATCH] A playlist-only URL is expanded by yt-dlp
                # even with `noplaylist` above (the flag only applies when the
                # URL *also* names a video — extractor/common.py::_yes_playlist
                # returns early when there is no video id), so this single-file
                # entry point can be handed a whole playlist. The result is then
                # a *playlist* dict, whose %(ext)s is absent and renders as the
                # literal "NA": the path check below would look for
                # "<playlist title>.NA", fail, and be swallowed into a bare
                # None — reporting "no path" for a run that had in fact saved
                # every entry. Name the real cause and the folder instead.
                if self._is_playlist_result(info):
                    title = info.get("title") or url
                    entries = self._playlist_entry_count(info)
                    message = (
                        f"'{title}' is a playlist with {entries} entries, not a "
                        f"single video: download_video() saves one file and "
                        f"cannot report it. The entries were saved to "
                        f"{target_dir} — use download_playlist() to download a "
                        f"playlist under its own folder."
                    )
                    self.last_error = message
                    self.logger.error("%s (url=%s)", message, url)
                    self._emit(f"⚠️ {message}", level=logging.ERROR)
                    return None
                filename = ydl.prepare_filename(info)

            # Account for the postprocessor extension change
            # (.webm/.m4a -> .mp3/.m4a/.wav, or the merged .mp4 container).
            base_filename, _ = os.path.splitext(filename)
            final_path = Path(f"{base_filename}.{fmt}")
            if not final_path.exists():
                original = Path(filename)
                if (original.exists()
                        and original.suffix.lower() == f".{fmt.lower()}"):
                    # Already in the requested container: nothing to convert.
                    final_path = original
                else:
                    # [VENDORED PATCH] Never report success with the wrong
                    # container. The old fallback kept the .webm and returned
                    # its path, so a missing ffmpeg looked like a completed
                    # mp3 download. Remove the unconverted artifact so a retry
                    # cannot mistake it for a finished track, and raise so the
                    # caller records a failure.
                    if original.exists():
                        original.unlink(missing_ok=True)
                    raise FileNotFoundError(
                        f"yt-dlp produced {original.suffix or 'no extension'} "
                        f"but {fmt} was requested; ffmpeg/ffprobe are "
                        "required for conversion. Install ffmpeg or add it "
                        "to PATH."
                    )

            # Persist metadata (each song stores its OWN url). The record is
            # schema-neutral; the recorder decides where — if anywhere — it
            # lands (player DB row and/or a generic on_metadata observer).
            meta = extract_media_metadata(info, url=url,
                                          fallback_title=final_path.stem)
            song_id = self._recorder.record_video(meta)
            if song_id is not None:
                self._last_song_id = song_id
            if fmt == "mp3":
                self.tag_metadata(final_path, meta["title"], meta["creator"])

            self.logger.info("Media saved to %s", final_path)
            self._emit(f"✅ Media saved to {final_path}")
            return str(final_path)

        except Exception as e:  # noqa: BLE001 — log and skip gracefully
            self.last_error = str(e)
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
