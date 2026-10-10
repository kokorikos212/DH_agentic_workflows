"""Channel-wide playlist download: enumerate a channel's playlists, download
every playlist's videos, and register the results in both databases.

Staged proposal — see ``PROPOSAL.md`` next to this file. Promoted with
``python cli.py promote-proposal <folder> agent/channel_playlists.py``.

Four things are worth knowing before reading the code:

* **Enumeration is reused, not reimplemented.** ``core.engine.YouTubePlaylist``
  already paginates ``playlists`` / ``playlistItems`` (``nextPageToken`` and
  all); this module calls it. Only ``channel-input normalization`` is new.
* **Two databases, two schemas.** The political store (``db/political.db``:
  Channels / Playlists / Vids / video_comments) is written through
  ``core.engine.DataSaver``; the player store (``db/player.db``: Songs /
  Artists / SongArtist / SongPlaylist) is written by the downloader's own
  ``core.audio.metadata.MetadataRecorder``.
* **Idempotency without a schema change.** Neither ``Playlists`` nor ``Vids``
  carries a UNIQUE index, so ``INSERT OR IGNORE`` there dedupes nothing
  (verified on the live DB: 261 rows for 226 distinct playlist ids). Rows are
  therefore guarded by a SELECT-before-INSERT while the inserts themselves
  still go through the shared helpers — one write path per table.
* **The filesystem, not the database, decides what to skip.** ``harvest``
  writes ``Vids`` rows without downloading anything, so a row is no evidence
  that media exists; and deleting ``downloads/`` should genuinely re-fetch.

Errors are recovered by hooking the downloader's *own* logger
(``core.audio.downloader``): yt-dlp does not use the stdlib ``logging``
module at all (it writes to its own ``_out_files`` streams), so a handler on
a ``"yt-dlp"`` logger would capture nothing. ``AudioDownloader`` re-emits
every failure through ``self.logger``, which is what :func:`download_one`
listens to.

Known limits, accepted rather than worked around:

* ``YouTubePlaylist.get_playlist_items`` returns ``[]`` both for an empty
  playlist and for a failed fetch, so the two are indistinguishable here.
* ``DataSaver`` links rows to ``MAX(Channels.relational_channel_id)`` — the
  newest channel, not necessarily this one. The run verifies and warns.
* ``DataSaver.save_video_data`` always inserts a ``video_comments`` row (with
  an empty blob); ``query_database`` filters blank text, so this is cosmetic.
* Only ``viewCount`` and ``duration`` come back from yt-dlp; the like /
  favourite / comment counts in the ``Vids`` row stay at their -1 sentinel.
"""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Optional
from urllib.parse import urlparse

from agent.codebase_writer import PROJECT_ROOT
from agent.registry import tool
from config.settings import get_settings

logger = logging.getLogger(__name__)

#: Output containers the repo's downloader understands.
VALID_FORMATS = ("mp3", "m4a", "wav", "mp4")

#: Attempts per video before it is reported as failed.
DEFAULT_MAX_RETRIES = 3

#: Exponential backoff base: attempt *n* waits ``base * 2**n`` seconds.
RETRY_BACKOFF_SECONDS = 1.0

#: Run manifests live under the downloads root (gitignored), one JSON per run.
MANIFEST_DIRNAME = "manifests"

#: Channel ids are exactly "UC" plus 22 url-safe characters.
CHANNEL_ID_RE = re.compile(r"^UC[\w-]{22}$")

#: Hosts accepted when normalizing a channel URL.
_YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
}

# --------------------------------------------------------------------------- #
# Mock fixtures (used only when use_mock=True)
# --------------------------------------------------------------------------- #

#: "UC" + 22 characters, built rather than typed so the length cannot drift.
MOCK_CHANNEL_ID = "UC" + "mock" + "0" * 18
MOCK_CHANNEL_TITLE = "Mock Channel"

#: Two playlists of three videos each. ``mockVidA2`` appears in BOTH playlists
#: — the duplicate the already-present check must skip instead of re-fetching —
#: and ``mockVidB3`` always fails, exercising "one dead video does not abort
#: its playlist".
MOCK_PLAYLISTS = (
    {
        "playlist_id": "PLmock000000000000001",
        "title": "Mock Playlist Alpha",
        "videos": ("mockVidA1", "mockVidA2", "mockVidA3"),
    },
    {
        "playlist_id": "PLmock000000000000002",
        "title": "Mock Playlist Beta",
        "videos": ("mockVidA2", "mockVidB2", "mockVidB3"),
    },
)

#: Videos the mock downloader refuses to serve, and the reason it reports.
MOCK_FAILURES = {"mockVidB3": "Video unavailable"}

MOCK_TITLES = {
    "mockVidA1": "Mock Alpha One",
    "mockVidA2": "Mock Shared Two",
    "mockVidA3": "Mock Alpha Three",
    "mockVidB2": "Mock Beta Two",
}


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #

def _resolve_path(path: Path | str) -> Path:
    """Anchor a settings-relative path to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _json_result(payload: dict) -> str:
    """Render a tool result the way every other harness tool does."""
    return json.dumps(payload, ensure_ascii=False, default=str, indent=2)


def _media_record(info: Optional[dict], *, url: str,
                  fallback_title: str) -> dict:
    """Lazy seam onto ``core.audio.metadata.extract_media_metadata``."""
    from core.audio.metadata import extract_media_metadata
    return extract_media_metadata(info, url=url, fallback_title=fallback_title)


def _recorder(player_db: Any) -> Any:
    """Lazy seam onto ``core.audio.metadata.MetadataRecorder``."""
    from core.audio.metadata import MetadataRecorder
    return MetadataRecorder(player_db=player_db)


def _zero_registrations() -> dict:
    """Counters for the rows ONE run creates, across both schemas.

    Every key means "this run inserted this row" — never "this row exists".
    A re-run that finds everything already present therefore reports all
    zeros, which is what makes the counter a usable idempotency signal.
    """
    return {
        "channels": 0,
        "playlists": 0,
        "videos": 0,
        "player_playlists": 0,
        "songs": 0,
        "links": 0,
    }


def _row_exists(db: Any, table: str, column: str, value: Any) -> bool:
    """SELECT-before-INSERT guard.

    ``table``/``column`` are module-internal literals — never caller input —
    so the interpolation below has no injection surface. The guard exists
    because neither ``Playlists`` nor ``Vids`` has a UNIQUE index: an
    ``INSERT OR IGNORE`` there would happily accept the same row twice.
    """
    if value in (None, ""):
        return False
    row = db.conn.execute(
        f"SELECT 1 FROM {table} WHERE {column} = ? LIMIT 1", (value,)
    ).fetchone()
    return row is not None


def _playlist_slug(playlist: dict) -> str:
    """Filesystem-safe folder name for one playlist, falling back to its id."""
    from core.audio.metadata import sanitize_filename
    title = sanitize_filename(str(playlist.get("playlist_title") or ""))
    slug = re.sub(r"\s+", "_", title).strip("._")
    return slug or str(playlist.get("playlist_youtube_id") or "playlist")


def _media_index(out_root: Path, fmt: str) -> dict[str, Path]:
    """Map ``<video_id> -> existing file`` for this run's container format.

    Paths are deterministic because every download passes
    ``save_name=<video_id>``. The index is suffix-specific on purpose:
    switching ``fmt`` must re-download rather than skip a file that exists in
    another container. It spans the whole downloads root, so a video already
    fetched for a different channel or playlist is skipped too — YouTube video
    ids are globally unique, and re-downloading would only burn quota.
    """
    if not out_root.exists():
        return {}
    return {path.stem: path for path in out_root.rglob(f"*.{fmt}")}


# --------------------------------------------------------------------------- #
# Channel input normalization
# --------------------------------------------------------------------------- #

def _resolve_channel_via_api(api: Any, extra_params: dict,
                             source: str) -> tuple[Optional[str], Optional[str]]:
    """Resolve a handle/username to a channel id through ``channels.list``."""
    params = {"part": "id", "key": api.api_key}
    params.update(extra_params)
    data, status = api.make_api_call(
        f"{api.base_url}/channels", logger,
        f"Resolve channel {source}", params=params)
    if data is None:
        return None, (f"YouTube API error {status} while resolving "
                      f"'{source}'.")
    items = data.get("items") or []
    if not items:
        return None, f"No YouTube channel matches '{source}'."
    channel_id = items[0].get("id")
    if not channel_id:
        return None, f"YouTube returned no channel id for '{source}'."
    return channel_id, None


def normalize_channel_id(raw: str,
                         api: Any) -> tuple[Optional[str], Optional[str]]:
    """Resolve any accepted channel input to a ``UC…`` channel id.

    Accepts a bare ``UC…`` id, ``youtube.com/channel/UC…``, a
    ``youtube.com/@handle`` URL, a legacy ``youtube.com/user/<name>`` URL and
    a bare ``@handle``. Only the handle/username forms cost an API call —
    ``channels.list`` with ``forHandle`` / ``forUsername`` — and that call
    goes through the client's own ``make_api_call``, so timeouts and error
    mapping stay shared with the rest of the engine. ``/c/<name>`` custom
    URLs are rejected by name: resolving them needs a page scrape the Data
    API cannot do.

    Returns ``(channel_id, None)`` or ``(None, error_message)``.
    """
    text = (raw or "").strip()
    if not text:
        return None, ("No channel given: pass a channel id (UC…), a channel "
                      "URL, or an @handle.")

    if text.startswith("@"):
        return _resolve_channel_via_api(api, {"forHandle": text}, text)

    if CHANNEL_ID_RE.match(text):
        return text, None

    parsed = urlparse(text if "://" in text else f"https://{text}")
    if (parsed.hostname or "").lower() not in _YOUTUBE_HOSTS:
        return None, (f"'{text}' is not a YouTube channel id, URL or @handle.")

    parts = [part for part in parsed.path.split("/") if part]
    if not parts:
        return None, f"'{text}' is a YouTube URL but names no channel."
    head, rest = parts[0], parts[1:]

    if head == "channel":
        if rest and CHANNEL_ID_RE.match(rest[0]):
            return rest[0], None
        return None, (f"'{text}' carries no valid channel id after "
                      "/channel/ (expected UC followed by 22 characters).")
    if head == "c":
        return None, (f"'{text}' is a /c/ custom URL, which the Data API "
                      "cannot resolve; use the channel's UC… id or its "
                      "@handle instead.")
    if head == "user":
        if not rest:
            return None, f"'{text}' names no user."
        return _resolve_channel_via_api(
            api, {"forUsername": rest[0]}, text)
    if head.startswith("@"):
        return _resolve_channel_via_api(api, {"forHandle": head}, text)
    if CHANNEL_ID_RE.match(head):
        return head, None
    return None, (f"'{text}' does not name a channel (expected /channel/UC…, "
                  "/@handle or /user/name).")


def _fetch_channel_title(api: Any, channel_id: str) -> Optional[str]:
    """Best-effort channel title, for the Channels row and the report."""
    data, _status = api.make_api_call(
        f"{api.base_url}/channels", logger, "Fetch channel title",
        params={"part": "snippet", "id": channel_id, "key": api.api_key})
    if data is None:
        return None
    items = data.get("items") or []
    if not items:
        return None
    return (items[0].get("snippet") or {}).get("title")


# --------------------------------------------------------------------------- #
# Enumeration
# --------------------------------------------------------------------------- #

def list_channel_playlists(api: Any,
                           channel_id: str) -> tuple[list[dict], Optional[str]]:
    """Enumerate a channel's playlists; returns ``(playlists, error)``.

    ``get_channel_playlists`` returns a bare int status code instead of a list
    when the API call cannot be recovered from (403 quota, 404, network), so
    the two return shapes are separated here rather than at every call site.
    """
    result = api.get_channel_playlists(channel_id)
    if isinstance(result, int):
        suffix = " (quota exceeded)" if result == 403 else ""
        return [], (f"YouTube API error {result}{suffix} while listing the "
                    f"playlists of '{channel_id}'.")
    return list(result or []), None


def list_playlist_videos(api: Any, playlist_id: str) -> list[str]:
    """Enumerate a playlist's video ids.

    An empty list means *either* an empty playlist or a failed fetch —
    ``get_playlist_items`` cannot tell the two apart. A failed playlist is
    therefore reported as an empty one, not as an error.
    """
    return list(api.get_playlist_items(playlist_id) or [])


def _select_playlists(playlists: list[dict],
                      include_playlists: Optional[list[str]],
                      max_playlists: Optional[int]) -> list[dict]:
    """Apply the allow-list then the cap, preserving channel order.

    ``include_playlists`` matches playlist ids *or* titles, case-insensitively;
    an empty list means "no restriction", which is what an LLM emitting ``[]``
    intends.
    """
    selected = list(playlists)
    if include_playlists:
        wanted = {str(item).strip().lower()
                  for item in include_playlists if str(item).strip()}
        selected = [
            pl for pl in selected
            if (pl.get("playlist_youtube_id") or "").lower() in wanted
            or (pl.get("playlist_title") or "").lower() in wanted
        ]
    if max_playlists is not None:
        selected = selected[:max(0, max_playlists)]
    return selected


def _cap(videos: list[str], limit: Optional[int]) -> list[str]:
    """Apply ``max_videos_per_playlist`` (None = keep every entry)."""
    return videos if limit is None else videos[:max(0, limit)]


# --------------------------------------------------------------------------- #
# Downloading
# --------------------------------------------------------------------------- #

class _Throttle:
    """Optional requests-per-minute pacing between download attempts."""

    def __init__(self, requests_per_minute: Optional[int]) -> None:
        if requests_per_minute and requests_per_minute > 0:
            self.interval = 60.0 / requests_per_minute
        else:
            self.interval = 0.0
        self._last: Optional[float] = None

    def wait(self) -> None:
        if not self.interval:
            return
        now = time.monotonic()
        if self._last is not None:
            remaining = self.interval - (now - self._last)
            if remaining > 0:
                time.sleep(remaining)
        self._last = time.monotonic()


class _CaptureHandler(logging.Handler):
    """Collect the WARNING+ records one download emits.

    Its level (not the logger's) does the filtering, so attaching it changes
    nothing about what the rest of the process logs: no logger level is
    raised or lowered for the duration of the call.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.messages.append(record.getMessage())
        except Exception:  # noqa: BLE001 — a broken record must not break a download
            pass

    @property
    def last_message(self) -> Optional[str]:
        return self.messages[-1] if self.messages else None


def download_one(video_id: str, fmt: str, out_dir: Path | str, *,
                 downloader: Any = None,
                 save_name: Optional[str] = None,
                 ) -> tuple[Optional[str], Optional[str]]:
    """Download ONE video; return ``(path, None)`` or ``(None, reason)``.

    The positional signature is the one the feature spec asked for; the
    downloader is a keyword-only injectable so the helper is testable without
    yt-dlp. ``AudioDownloader.download_video`` returns ``Optional[str]`` and
    swallows its own failures, so on a ``None`` the reason is recovered from
    the downloader's logger — the channel every failure is re-emitted through.
    """
    from core.utils import get_youtube_video_link

    if downloader is None:
        from core.audio import AudioDownloader
        downloader = AudioDownloader(output_directory=out_dir)

    url = get_youtube_video_link(video_id)
    capture = _CaptureHandler()
    target = downloader.logger
    target.addHandler(capture)
    try:
        path = downloader.download_video(
            url, custom_folder=out_dir, fmt=fmt,
            save_name=save_name or video_id)
    except Exception as e:  # noqa: BLE001 — reported, never fatal
        return None, f"{type(e).__name__}: {e}"
    finally:
        target.removeHandler(capture)

    if path:
        return str(path), None
    return None, capture.last_message or "download failed (no reason logged)"


def _is_permanent_failure(reason: Optional[str]) -> bool:
    """True for failures no retry can fix (YouTube will never serve them)."""
    text = (reason or "").lower()
    return "unavailable or private" in text or "private video" in text


def _download_with_retries(video_id: str, fmt: str, out_dir: Path | str, *,
                           downloader: Any, throttle: _Throttle,
                           max_retries: int = DEFAULT_MAX_RETRIES,
                           ) -> tuple[Optional[str], Optional[str]]:
    """Attempt one video up to ``max_retries`` times, backing off each time.

    At least one attempt is always made (``max_retries=0`` is treated as 1).
    A failure the downloader itself calls permanent is not retried: three
    attempts at a video YouTube will never serve costs quota and time for
    nothing. The video is abandoned, never the playlist.
    """
    attempts = max(1, max_retries)
    reason = "no attempt made"
    for attempt in range(attempts):
        throttle.wait()
        path, reason = download_one(video_id, fmt, out_dir,
                                    downloader=downloader)
        if path is not None:
            return path, None
        if _is_permanent_failure(reason):
            break
        if attempt + 1 < attempts:
            time.sleep(RETRY_BACKOFF_SECONDS * (2 ** attempt))
    return None, reason


def build_video_stats(info: Optional[dict], video_id: str) -> dict:
    """Adapt a yt-dlp info dict to the shape ``DataSaver.save_video_data``
    expects (it reads ``statistics.viewCount`` and ``duration_seconds``)."""
    from core.utils import get_youtube_video_link

    meta = _media_record(info, url=get_youtube_video_link(video_id),
                         fallback_title=video_id)
    return {
        "title": meta["title"],
        "video_youtube_id": video_id,
        "duration_seconds": meta["duration"],
        "publish_date": meta["published"],
        "statistics": {"viewCount": meta["views"]},
    }


# --------------------------------------------------------------------------- #
# Offline doubles (use_mock=True)
# --------------------------------------------------------------------------- #

@lru_cache(maxsize=1)
def _mock_api_class() -> type:
    """Build (once) the offline transport for ``YouTubePlaylist``.

    Only ``make_api_call`` is overridden, so the real pagination and parsing
    code in ``get_channel_playlists`` / ``get_playlist_items`` runs in mock
    mode. Pages are served one playlist / two videos at a time so the
    ``nextPageToken`` loop is genuinely exercised rather than short-circuited.
    Built lazily because subclassing ``YouTubePlaylist`` imports pandas, and
    the agent imports this module on startup.
    """
    from core.engine import YouTubePlaylist

    class _MockPlaylistAPI(YouTubePlaylist):
        """Offline ``YouTubePlaylist``: fixtures in, no sockets out."""

        PAGE_SIZE_PLAYLISTS = 1
        PAGE_SIZE_ITEMS = 2
        BASE_URL = "https://mock.invalid/youtube/v3"

        def __init__(self) -> None:
            super().__init__(api_key="mock", base_url=self.BASE_URL,
                             timeout=5)
            #: Every (url, params) the real engine asked for.
            self.calls: list[tuple[str, dict]] = []

        def make_api_call(self, url, logger, action_description, params=None):
            params = dict(params or {})
            self.calls.append((url, params))
            if url.endswith("/playlists"):
                items = [
                    {
                        "id": pl["playlist_id"],
                        "snippet": {
                            "title": pl["title"],
                            "description": "mock fixture",
                            "publishedAt": "2026-01-01T00:00:00Z",
                        },
                        "contentDetails": {"itemCount": len(pl["videos"])},
                    }
                    for pl in MOCK_PLAYLISTS
                ]
                return self._page(items, params, self.PAGE_SIZE_PLAYLISTS)
            if url.endswith("/playlistItems"):
                playlist_id = params.get("playlistId")
                videos = next(
                    (pl["videos"] for pl in MOCK_PLAYLISTS
                     if pl["playlist_id"] == playlist_id), ())
                items = [{"contentDetails": {"videoId": vid}} for vid in videos]
                return self._page(items, params, self.PAGE_SIZE_ITEMS)
            if url.endswith("/channels"):
                return {
                    "items": [{
                        "id": params.get("id") or MOCK_CHANNEL_ID,
                        "snippet": {"title": MOCK_CHANNEL_TITLE},
                    }],
                }, None
            return None, 404

        @staticmethod
        def _page(items: list, params: dict,
                  size: int) -> tuple[dict, None]:
            start = int(params.get("pageToken") or 0)
            data: dict = {"items": items[start:start + size]}
            if start + size < len(items):
                data["nextPageToken"] = str(start + size)
            return data, None

    return _MockPlaylistAPI


def _make_mock_api() -> Any:
    """A fresh offline API client (each run gets its own call log)."""
    return _mock_api_class()()


class _MockDownloader:
    """Offline stand-in for ``core.audio.AudioDownloader``.

    Writes placeholder files and REAL player-database rows (through
    ``MetadataRecorder``), and reports failures through a logger named
    ``core.audio.downloader`` — the very object the real downloader uses — so
    mock mode exercises the production error-capture path rather than a
    look-alike. ``downloads`` records every video id it was asked to fetch,
    the observable proof that a duplicate is never fetched twice (the tool
    builds its own downloader, so the test proves it on the filesystem).
    """

    def __init__(self, output_directory: Path | str,
                 player_db: Any = None) -> None:
        self.output_directory = Path(output_directory)
        self.output_directory.mkdir(parents=True, exist_ok=True)
        self.player_db = player_db
        self.logger = logging.getLogger("core.audio.downloader")
        self.last_info: Optional[dict] = None
        self._last_song_id: Optional[int] = None
        self._recorder = _recorder(player_db)
        self.downloads: list[str] = []

    def download_video(self, url: str, custom_folder: Path | str | None = None,
                       fmt: str = "mp3",
                       save_name: Optional[str] = None) -> Optional[str]:
        from core.utils import get_yt_id

        video_id = save_name or get_yt_id(url) or "mockVideo"
        self._last_song_id = None
        self.last_info = None

        if video_id in MOCK_FAILURES:
            # Same wording, same logger, same level as the real downloader —
            # so download_one's capture path is exercised for real — with the
            # fixture's own reason appended.
            self.logger.warning("Skipped unavailable or private video: %s (%s)",
                                url, MOCK_FAILURES[video_id])
            return None

        target = Path(custom_folder or self.output_directory)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{video_id}.{fmt}"
        path.write_bytes(b"mock media file")
        self.downloads.append(video_id)

        info = {
            "id": video_id,
            "title": MOCK_TITLES.get(video_id, f"Mock video {video_id}"),
            "uploader": MOCK_CHANNEL_TITLE,
            "channel": MOCK_CHANNEL_TITLE,
            "view_count": 100,
            "duration": 30,
            "upload_date": "20260101",
            "description": "mock fixture",
        }
        self.last_info = info
        self._last_song_id = self._recorder.record_video(
            _media_record(info, url=url, fallback_title=path.stem))
        return str(path)


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def _plan_playlists(api: Any, playlists: list[dict],
                    include_playlists: Optional[list[str]],
                    max_playlists: Optional[int],
                    max_videos_per_playlist: Optional[int],
                    ) -> list[tuple[dict, list[str]]]:
    """Pair each selected playlist with the video ids it will attempt."""
    return [
        (playlist, _cap(list_playlist_videos(api, playlist["playlist_youtube_id"]),
                        max_videos_per_playlist))
        for playlist in _select_playlists(playlists, include_playlists,
                                          max_playlists)
    ]


def _warn_if_channel_is_not_the_newest(db: Any, channel_id: str) -> None:
    """Flag the row-attribution wart instead of mis-linking silently.

    ``DataSaver`` derives ``relational_channel_id`` from
    ``MAX(Channels.relational_channel_id)``, so on a database holding several
    channels every new playlist/video row is attributed to the newest one —
    which is this channel only when the run just inserted it.
    """
    row = db.conn.execute(
        "SELECT relational_channel_id FROM Channels WHERE channel_id = ?",
        (channel_id,)).fetchone()
    newest = db.conn.execute(
        "SELECT MAX(relational_channel_id) FROM Channels").fetchone()
    if row and newest and newest[0] is not None and row[0] != newest[0]:
        logger.warning(
            "Channel %s is relational_channel_id=%s, but the newest channel "
            "in the database is %s: DataSaver will attribute this run's "
            "playlist and video rows to that one.",
            channel_id, row[0], newest[0])


def _register_player_playlist(recorder: Any, player_db: Any,
                              playlist: dict, video_count: int,
                              fmt: str,
                              channel_title: str,
                              ) -> tuple[Optional[int], bool]:
    """Find or create this playlist's player row.

    Returns ``(playlist_id, created)`` — ``(None, False)`` when no player
    database is attached. Created before the video loop so downloaded songs
    can be linked to it, and guarded by a SELECT first: the player
    ``Playlists`` table has no UNIQUE index either, so an unguarded re-run
    would add a duplicate row every time.
    """
    from core.audio.metadata import extract_playlist_metadata

    if player_db is None:
        return None, False
    youtube_id = playlist["playlist_youtube_id"]
    existing = player_db.conn.execute(
        "SELECT playlist_id FROM Playlists WHERE playlist_youtube_id = ? "
        "ORDER BY playlist_id LIMIT 1", (youtube_id,)).fetchone()
    if existing:
        return existing[0], False
    # extract_playlist_metadata reads the entry count off the entries list, so
    # an empty placeholder list of the right length is what carries it here.
    meta = extract_playlist_metadata(
        {
            "id": youtube_id,
            "title": playlist.get("playlist_title"),
            "uploader": channel_title,
            "entries": [None] * max(0, video_count),
        },
        url=f"https://www.youtube.com/playlist?list={youtube_id}",
        fmt=fmt,
    )
    return recorder.record_playlist(meta), True


def _run_channel(channel_id: str, channel_title: str, fmt: str,
                 plan: list[tuple[dict, list[str]]], out_root: Path,
                 settings: Any, use_mock: bool, max_retries: int,
                 requests_per_minute: Optional[int],
                 playlists_found: int) -> dict:
    """Walk the plan, downloading and registering; returns the run report."""
    from core.engine import DataSaver
    from core.persistence import Database, PlayerDatabase

    political_db = Database(_resolve_path(settings.database_path))
    player_db = PlayerDatabase(_resolve_path(settings.player_database_path))
    try:
        data_saver = DataSaver(political_db)
        registrations = _zero_registrations()
        # Checked before the insert because Channels.channel_id is UNIQUE and
        # save_channel_info uses INSERT OR IGNORE: afterwards the row looks
        # the same whether this run created it or an earlier one did.
        if not _row_exists(political_db, "Channels", "channel_id",
                           channel_id):
            data_saver.save_channel_info({"channelId": channel_id,
                                          "title": channel_title})
            registrations["channels"] = 1
        _warn_if_channel_is_not_the_newest(political_db, channel_id)

        recorder = _recorder(player_db)
        if use_mock:
            downloader: Any = _MockDownloader(out_root, player_db=player_db)
        else:
            from core.audio import AudioDownloader
            downloader = AudioDownloader(output_directory=out_root,
                                         player_db=player_db)

        index = _media_index(out_root, fmt)
        throttle = _Throttle(requests_per_minute)
        per_playlist: list[dict] = []
        totals = {"downloaded": 0, "failed": 0, "skipped": 0}

        for playlist, videos in plan:
            entry = {
                "playlist_id": playlist["playlist_youtube_id"],
                "title": playlist.get("playlist_title"),
                "video_count": len(videos),
                "downloaded": 0,
                "failed": 0,
                "skipped": 0,
                "files": [],
                "errors": [],
            }

            # Political schema: Playlists row (SELECT-before-INSERT — no
            # UNIQUE index exists, so INSERT OR IGNORE would not dedupe).
            if not _row_exists(political_db, "Playlists",
                               "playlist_youtube_id", entry["playlist_id"]):
                data_saver.save_playlists_data([playlist])
                registrations["playlists"] += 1

            # Player schema: Playlists row, created before the loop so the
            # songs downloaded below can be linked to it.
            player_playlist_id, created = _register_player_playlist(
                recorder, player_db, playlist, len(videos), fmt,
                channel_title)
            if created:
                registrations["player_playlists"] += 1

            playlist_folder = out_root / channel_id / _playlist_slug(playlist)

            for video_id in videos:
                if video_id in index:
                    entry["skipped"] += 1
                    totals["skipped"] += 1
                    continue

                path, reason = _download_with_retries(
                    video_id, fmt, playlist_folder, downloader=downloader,
                    throttle=throttle, max_retries=max_retries)
                if path is None:
                    entry["failed"] += 1
                    entry["errors"].append(f"{video_id}: {reason}")
                    totals["failed"] += 1
                    continue

                entry["downloaded"] += 1
                entry["files"].append(path)
                totals["downloaded"] += 1
                index[video_id] = Path(path)

                song_id = getattr(downloader, "_last_song_id", None)
                if song_id is not None:
                    registrations["songs"] += 1
                    if player_playlist_id is not None:
                        recorder.link_song(song_id, player_playlist_id)
                        registrations["links"] += 1

                # Political schema: Vids row for this freshly downloaded file.
                if not _row_exists(political_db, "Vids", "video_youtube_id",
                                   video_id):
                    data_saver.save_video_data(
                        build_video_stats(getattr(downloader, "last_info", None),
                                          video_id),
                        [],
                        playlist_youtube_id=entry["playlist_id"],
                    )
                    registrations["videos"] += 1

            # Never zero out a previous run's count: only a run that
            # downloaded something owns the final number.
            if player_playlist_id is not None and entry["downloaded"]:
                recorder.finalize_playlist(player_playlist_id,
                                           entry["downloaded"])
            per_playlist.append(entry)

        videos_total = sum(entry["video_count"] for entry in per_playlist)
        if not per_playlist:
            status = "empty"
        elif totals["failed"]:
            status = "partial"
        else:
            status = "ok"

        report = {
            "status": status,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "channel_id": channel_id,
            "channel_title": channel_title,
            "fmt": fmt,
            "dry_run": False,
            "playlists_found": playlists_found,
            "playlists_processed": len(per_playlist),
            "videos_total": videos_total,
            "videos_downloaded": totals["downloaded"],
            "videos_failed": totals["failed"],
            "skipped_already_present": totals["skipped"],
            "per_playlist": per_playlist,
            "db_registrations": registrations,
            "manifest_path": None,
        }
        # The path is fixed before the file is written so the manifest records
        # its own location instead of a null.
        report["manifest_path"] = str(_manifest_path(out_root, channel_id))
        _write_manifest(Path(report["manifest_path"]), report)
        return report
    finally:
        political_db.close()
        player_db.close()


def _manifest_path(out_root: Path, channel_id: str) -> Path:
    """Where this run's manifest goes: ``downloads/manifests/`` (gitignored)."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_channel = re.sub(r"[^\w.-]", "_", channel_id)[:64] or "channel"
    return out_root / MANIFEST_DIRNAME / (
        f"channel_playlists_{safe_channel}_{stamp}.json")


def _write_manifest(path: Path, report: dict) -> None:
    """Write the JSON run manifest for one sweep."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")


# --------------------------------------------------------------------------- #
# The tool
# --------------------------------------------------------------------------- #

@tool()
def download_channel_playlists(channel_id: str, fmt: str = "mp3",
                               max_playlists: Optional[int] = None,
                               max_videos_per_playlist: Optional[int] = None,
                               include_playlists: Optional[list[str]] = None,
                               dry_run: bool = False,
                               use_mock: bool = False,
                               max_retries: int = DEFAULT_MAX_RETRIES,
                               requests_per_minute: Optional[int] = None) -> str:
    """Download every playlist of a YouTube channel as audio or video files.

    One call does the whole sweep: the channel is enumerated into playlists,
    each playlist into video ids, and every video is downloaded into
    `downloads/<channel_id>/<playlist title>/<video_id>.<fmt>` with yt-dlp +
    ffmpeg (`fmt`: mp3 default, m4a, wav, mp4). `channel_id` accepts a UC…
    channel id, a youtube.com channel URL, or an @handle. Results are
    registered in both databases (political: Channels/Playlists/Vids; player:
    Playlists/Songs/SongPlaylist) and a JSON run manifest is written to
    `downloads/manifests/`.

    Re-running is safe: videos already on disk are skipped, and no duplicate
    database rows are created. One unavailable video is reported in
    `errors`/`videos_failed` and does not abort its playlist. `dry_run=True`
    enumerates and counts without downloading or touching the databases.
    `use_mock=True` runs the whole flow offline against built-in fixtures (2
    playlists, one duplicated video, one failing video) — use it to try the
    tool without spending API quota or bandwidth. `max_playlists`,
    `max_videos_per_playlist` and `include_playlists` (playlist ids or
    titles) narrow the sweep; `max_retries` and `requests_per_minute` pace
    and retry the downloads. Returns a JSON report."""
    settings = get_settings()

    if fmt not in VALID_FORMATS:
        return _json_result({
            "status": "error",
            "error": f"Unsupported format '{fmt}'; choose one of "
                     f"{list(VALID_FORMATS)}.",
        })

    if not use_mock and not str(getattr(settings, "api_key", "") or "").strip():
        return _json_result({
            "status": "error",
            "error": "API_KEY is not configured: set it in .env before "
                     "downloading a real channel (or pass use_mock=True).",
        })

    if use_mock and not (channel_id or "").strip():
        channel_id = MOCK_CHANNEL_ID

    try:
        if use_mock:
            api = _make_mock_api()
        else:
            from core.engine import YouTubePlaylist
            api = YouTubePlaylist(
                api_key=settings.api_key,
                timeout=getattr(settings, "request_timeout_seconds", 30))

        resolved, error = normalize_channel_id(channel_id, api)
        if error:
            return _json_result({"status": "error", "channel_id": channel_id,
                                 "error": error})
        channel_id = resolved
        channel_title = _fetch_channel_title(api, channel_id) or channel_id

        playlists, error = list_channel_playlists(api, channel_id)
        if error:
            return _json_result({"status": "error", "channel_id": channel_id,
                                 "error": error})

        plan = _plan_playlists(api, playlists, include_playlists,
                               max_playlists, max_videos_per_playlist)

        if dry_run:
            return _json_result({
                "status": "ok",
                "dry_run": True,
                "channel_id": channel_id,
                "channel_title": channel_title,
                "playlists_found": len(playlists),
                "playlists_processed": len(plan),
                "videos_total": sum(len(videos) for _, videos in plan),
                "videos_downloaded": 0,
                "videos_failed": 0,
                "skipped_already_present": 0,
                "per_playlist": [
                    {
                        "playlist_id": playlist["playlist_youtube_id"],
                        "title": playlist.get("playlist_title"),
                        "video_count": len(videos),
                        "downloaded": 0,
                        "failed": 0,
                        "skipped": 0,
                        "files": [],
                        "errors": [],
                    }
                    for playlist, videos in plan
                ],
                "db_registrations": _zero_registrations(),
                "manifest_path": None,
            })

        report = _run_channel(
            channel_id=channel_id,
            channel_title=channel_title,
            fmt=fmt,
            plan=plan,
            out_root=_resolve_path(settings.output_dir),
            settings=settings,
            use_mock=use_mock,
            max_retries=max_retries,
            requests_per_minute=requests_per_minute,
            playlists_found=len(playlists),
        )
    except Exception as e:  # noqa: BLE001 — surfaced to the model, not raised
        logger.error("Channel playlist run failed for %s", channel_id,
                     exc_info=True)
        return _json_result({"status": "error", "channel_id": channel_id,
                             "error": f"{type(e).__name__}: {e}"})

    return _json_result(report)


__all__ = [
    "build_video_stats",
    "download_channel_playlists",
    "download_one",
    "list_channel_playlists",
    "list_playlist_videos",
    "normalize_channel_id",
]
