"""Registered tools for the agentic harness.

Every core operation of the unified pipeline is exposed here as a typed,
validated tool:

  harvest          -> core.engine (YouTube API crawling / mock engine)
  video_comments   -> core.engine (single-video comment fetching)
  download_video   -> core.audio (single-video mp3/m4a/wav/mp4 download)
  download_playlist-> core.audio (playlist mp3/m4a/wav/mp4 download)
  query_database   -> read-only SQL over the SQLite/DuckDB stores
  list_directory   -> project structure inspection
  propose_feature  -> staged proposals for human review (agent/proposal_writer)
  analyze          -> analytics.sentiment (Greek BERT inference)
  export_obsidian  -> exporters.obsidian (markdown knowledge graph)
  export_rdf       -> exporters.rdf (Turtle triples)
  download_channel_playlists -> agent.channel_playlists (a channel's
                      playlists, every video downloaded, registered + manifest)

plus the self-modification tools (read_file, write_file, apply_edit,
run_tests, rollback) backed by CodebaseWriter.

Importing this module registers everything on the default registry::

    import agent.tools  # noqa: F401
    from agent.registry import registry
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Any, Optional

from agent.codebase_writer import CodebaseWriter, PROJECT_ROOT
from agent.registry import tool
from config.settings import effective_channel_ids, get_settings

# Register the proposal staging tool (import triggers its @tool()).
from agent.proposal_writer import propose_feature  # noqa: F401

# Register the channel-wide playlist downloader (import triggers its @tool()).
from agent.channel_playlists import download_channel_playlists  # noqa: F401

logger = logging.getLogger(__name__)

# Shared self-modification engine for the code-editing tools.
_writer = CodebaseWriter()


def _resolve_settings_path(path: Path | str) -> Path:
    """Anchor a settings-relative path to the project root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _json_result(payload: Any) -> str:
    """Serialize a tool result for the LLM harness."""
    return json.dumps(payload, ensure_ascii=False, default=str, indent=2)


# ---------------------------------------------------------------------- #
# Pipeline tools
# ---------------------------------------------------------------------- #

@tool()
def harvest(channel_ids: Optional[list[str]] = None,
            with_comments: bool = True,
            max_videos_per_channel: int = 0,
            resume: bool = False,
            use_mock: bool = False) -> str:
    """Harvest YouTube channel metadata, video stats and comments into the
    database. `channel_ids` overrides the configured channel roster;
    `use_mock=True` runs offline against canned data (no API quota)."""
    from core.engine import (
        CheckpointManager,
        Crawler,
        DataSaver,
        MockEngine,
        YouTubeAPIClient,
        YouTubePlaylist,
    )
    from core.persistence import Database

    settings = get_settings()
    channel_ids = channel_ids or effective_channel_ids(settings)
    if not channel_ids:
        return _json_result({"error": "No channel IDs configured."})

    db = Database(_resolve_settings_path(settings.database_path))
    data_saver = DataSaver(db)

    if use_mock:
        client = MockEngine(_resolve_settings_path(settings.mock_data_path))
        playlist_extractor = None
    else:
        if not settings.api_key:
            return _json_result({
                "error": "YOUTUBE_API_KEY is not set; configure .env or use "
                         "use_mock=True.",
            })
        client = YouTubeAPIClient(
            settings.api_key,
            timeout=settings.request_timeout_seconds,
            db_manager=db,
        )
        playlist_extractor = YouTubePlaylist(settings.api_key)

    checkpoint = CheckpointManager(_resolve_settings_path(
        settings.checkpoint_path))
    crawler = Crawler(
        client=client,
        data_saver=data_saver,
        channel_ids=channel_ids,
        playlist_extractor=playlist_extractor,
        checkpoint=checkpoint,
        max_videos_per_channel=max_videos_per_channel,
    )
    stats = crawler.run(resume=resume, with_comments=with_comments)
    db.close()
    return _json_result({
        "status": "ok",
        "channel_ids": channel_ids,
        "mock": use_mock,
        "stats": stats,
    })


@tool()
def video_comments(video_id_or_url: str,
                   top_n: Optional[int] = None,
                   use_mock: bool = False) -> str:
    """Fetch the comments (top-level + replies) of a single YouTube video.

    Accepts an 11-character video ID or a full watch/youtu.be URL. The
    comments are returned in YouTube's order — the first entry is the top
    comment. `top_n` limits the result to the first N comments; with no API
    key configured, `use_mock=True` serves canned comments from the mock
    dataset instead."""
    from core.engine import MockEngine, YouTubeAPIClient
    from core.utils import get_yt_id

    settings = get_settings()

    raw = (video_id_or_url or "").strip()
    if "http" in raw:
        video_id = get_yt_id(raw)
    elif re.fullmatch(r"[\w-]{11}", raw):
        video_id = raw
    else:
        return _json_result({
            "error": f"'{raw}' is neither a YouTube URL nor an 11-char "
                     "video ID.",
        })
    if not video_id:
        return _json_result({
            "error": f"Could not extract a video ID from '{raw}'.",
        })

    if use_mock:
        client = MockEngine(_resolve_settings_path(settings.mock_data_path))
    else:
        if not settings.api_key:
            return _json_result({
                "error": "YOUTUBE_API_KEY is not set; configure .env or use "
                         "use_mock=True.",
            })
        client = YouTubeAPIClient(
            settings.api_key,
            timeout=settings.request_timeout_seconds,
        )

    comments = client.get_all_video_comments(video_id)
    if top_n:
        comments = comments[:top_n]

    note = None
    if not comments:
        # Distinguish "video missing/inaccessible" from "comments off/none".
        stats = client.get_video_stats(video_id)
        if isinstance(stats, dict) and "error" in stats:
            note = f"No comments returned; video lookup says: {stats['error']}"
        elif stats is None:
            note = "No comments returned; video metadata unavailable."
        else:
            note = ("No comments returned; the video exists but comments may "
                    "be disabled or empty.")

    return _json_result({
        "status": "ok",
        "video_id": video_id,
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
        "mock": use_mock,
        "comment_count": len(comments),
        "first_comment": comments[0] if comments else None,
        "note": note,
        "comments": comments,
    })


@tool()
def download_video(url: str, fmt: str = "mp3",
                   output_dir: Optional[str] = None,
                   save_name: Optional[str] = None) -> str:
    """Download a single YouTube video as an audio or video file.

    Accepts a full watch/youtu.be URL or an 11-character video ID and
    downloads it with yt-dlp + ffmpeg: `fmt="mp3"` (default), `"m4a"` or
    `"wav"` extracts the best audio stream, while `fmt="mp4"` merges the
    best video+audio streams into a real mp4 container. Playlist URLs are
    rejected — download one video at a time. Files are written to
    `output_dir` (project-relative or absolute; default: the configured
    downloads/ folder) and named after the video title, or `save_name`
    when given (the extension is added automatically). The downloaded song
    is registered in the player database (db/player.db). Returns the saved
    file path."""
    from core.audio import AudioDownloader
    from core.persistence import PlayerDatabase
    from core.utils import get_youtube_video_link

    settings = get_settings()
    valid = {"mp3", "m4a", "wav", "mp4"}
    if fmt not in valid:
        return _json_result({
            "error": f"Unsupported format '{fmt}'; choose one of "
                     f"{sorted(valid)}.",
        })

    raw = (url or "").strip()
    if re.fullmatch(r"[\w-]{11}", raw):
        raw = get_youtube_video_link(raw)

    downloader = AudioDownloader(
        output_directory=_resolve_settings_path(
            output_dir or settings.output_dir),
        player_db=PlayerDatabase(
            _resolve_settings_path(settings.player_database_path)))
    kind = downloader.identify_link_type(raw)
    if kind == "Playlist":
        return _json_result({
            "error": "Playlist URLs are not supported; pass a single "
                     "video URL.",
        })
    if kind != "Video":
        return _json_result({
            "error": f"'{raw}' is not a downloadable YouTube video URL.",
        })

    path = downloader.download_video(raw, fmt=fmt, save_name=save_name)
    if path is None:
        return _json_result({
            "status": "error",
            "error": "Download failed or the video is unavailable/private.",
        })
    return _json_result({"status": "ok", "format": fmt, "file": str(path)})


@tool()
def download_playlist(url: str, fmt: str = "mp3",
                      output_dir: Optional[str] = None) -> str:
    """Download every video in a YouTube playlist as audio or video files.

    Accepts a full YouTube playlist URL and downloads each entry with
    yt-dlp + ffmpeg into a per-playlist folder: `fmt="mp3"` (default),
    `"m4a"` or `"wav"` extracts the best audio stream, while `fmt="mp4"`
    merges the best video+audio streams. One unavailable/private video is
    skipped without aborting the playlist. Files are written to `output_dir`
    (project-relative or absolute; default: the configured downloads/
    folder). The playlist (Playlists) and every downloaded song (Songs +
    SongPlaylist) are registered in the player database (db/player.db).
    Returns the downloaded file paths."""
    from core.audio import AudioDownloader
    from core.persistence import PlayerDatabase

    settings = get_settings()
    valid = {"mp3", "m4a", "wav", "mp4"}
    if fmt not in valid:
        return _json_result({
            "error": f"Unsupported format '{fmt}'; choose one of "
                     f"{sorted(valid)}.",
        })

    raw = (url or "").strip()
    downloader = AudioDownloader(
        output_directory=_resolve_settings_path(
            output_dir or settings.output_dir),
        player_db=PlayerDatabase(
            _resolve_settings_path(settings.player_database_path)),
    )
    kind = downloader.identify_link_type(raw)
    if kind != "Playlist":
        return _json_result({
            "error": f"'{raw}' is not a YouTube playlist URL.",
        })
    try:
        files = downloader.download_playlist(raw, fmt=fmt)
    except Exception as e:  # noqa: BLE001 — surfaced to the model
        return _json_result({
            "status": "error",
            "error": f"Playlist download failed: {e}",
        })
    return _json_result({
        "status": "ok",
        "format": fmt,
        "downloaded": len(files),
        "files": files,
    })


@tool()
def query_database(sql: str, db_path: Optional[str] = None,
                   filter_blank_text: bool = True) -> str:
    """Execute a READ-ONLY SQL query (SELECT only) against a project
    database. `db_path` accepts: `political` (default — Channels/Playlists/
    Vids/video_comments), `player` (Songs/Artists/SongArtist), `duckdb`
    (analytics store), or any custom .db/.sqlite/.duckdb file path
    (project-relative or absolute). `filter_blank_text=True` (default) drops
    rows whose first text column is empty/whitespace — so sampling text
    never returns blank rows. Result is a markdown table (first 50 rows)."""
    from core.persistence import DuckDBBackend, SqliteBackend

    settings = get_settings()
    raw = (db_path or "political").strip()
    aliases = {
        "political": settings.database_path,
        "player": settings.player_database_path,
        "duckdb": settings.duckdb_path,
    }
    if raw in aliases:
        target = _resolve_settings_path(aliases[raw])
    else:
        target = _resolve_settings_path(Path(raw))

    if not target.exists():
        return _json_result({
            "error": f"Database file not found at '{target}'.",
        })

    # Restrict to read-only statements (keyword blacklist + prefix check).
    upper = sql.upper().lstrip()
    forbidden = ("INSERT", "UPDATE", "DELETE", "DROP",
                 "ALTER", "CREATE", "ATTACH")
    if any(keyword in upper for keyword in forbidden) or not (
            upper.startswith("SELECT") or upper.startswith("WITH")):
        return _json_result({
            "error": "Security policy violation: only SELECT queries are "
                     "permitted in query_database.",
        })

    try:
        use_duckdb = target.suffix.lower() == ".duckdb"
        backend = (DuckDBBackend(target) if use_duckdb
                   else SqliteBackend(target))
        df = backend.query_df(sql)
        backend.close()
    except Exception as e:  # noqa: BLE001 — surfaced to the model
        return _json_result({"error": f"Database query failed: {e}"})

    total = len(df)
    if df.empty:
        return "Query returned 0 rows."

    # --- Blank-text filtering (default on) -------------------------------
    rows_dropped = 0
    if filter_blank_text and total:
        # pandas 3.x reports SQLite TEXT as the `str` dtype (older pandas
        # used `object`/`string`) — accept all three names.
        text_cols = [col for col in df.columns
                     if df[col].dtype.name in ("object", "string", "str")
                     and df[col].notna().any()]
        if text_cols:
            first_text = text_cols[0]
            keep = (df[first_text].notna()
                    & (df[first_text].astype(str).str.strip() != ""))
            rows_dropped = int((~keep).sum())
            df = df[keep]

    truncated = len(df) > 50
    if truncated:
        df = df.head(50)
    try:
        table = df.to_markdown(index=False)
    except ImportError:  # tabulate not installed — plain text fallback
        table = df.to_string(index=False)
    notes = [f"target={raw}"]
    if rows_dropped:
        notes.append(f"blank_rows_dropped={rows_dropped}")
    if truncated:
        notes.append("truncated to first 50 rows")
    return f"{', '.join(notes)}\n{table}"


@tool()
def list_directory(relative_path: str = ".") -> str:
    """List the files and directories under a path relative to the project
    root. Inspection only — never reads file contents, and refuses paths
    that escape the project."""
    target = (PROJECT_ROOT / relative_path).resolve()
    root = PROJECT_ROOT.resolve()
    if target != root and root not in target.parents:
        return _json_result({
            "error": f"Path '{relative_path}' escapes the project root.",
        })
    if not target.exists():
        return _json_result({
            "error": f"Path '{relative_path}' does not exist.",
        })
    if not target.is_dir():
        return _json_result({
            "error": f"Path '{relative_path}' is not a directory.",
        })

    entries = sorted(
        target.iterdir(),
        key=lambda p: (p.is_file(), p.name.lower()),
    )
    lines = []
    for entry in entries:
        if entry.name in {".git", "__pycache__"}:
            continue
        if entry.is_dir():
            lines.append(f"[DIR]  {entry.name}/")
        else:
            lines.append(f"[FILE] {entry.name} ({entry.stat().st_size} bytes)")
    return "\n".join(lines) or "(empty directory)"


@tool()
def analyze(model_path: Optional[str] = None,
            device: str = "auto",
            limit: Optional[int] = None) -> str:
    """Run the Greek BERT sentiment classifier over comments stored in the
    database and save per-comment results to an xlsx in data/. Returns the
    positive-share summary."""
    from analytics.sentiment import SentimentAnalyzer, load_comments_from_db
    from core.persistence import Database, DatabaseHandler

    settings = get_settings()
    model_path = model_path or str(settings.model_path)
    db_path = _resolve_settings_path(settings.database_path)
    if not Path(db_path).exists():
        return _json_result({"error": f"Database not found: {db_path}"})

    try:
        analyzer = SentimentAnalyzer(model_path, device=device)
    except (ImportError, OSError) as e:
        return _json_result({
            "error": f"Could not load sentiment model from '{model_path}': {e}",
        })

    db = Database(db_path)
    handler = DatabaseHandler(db)
    comments = load_comments_from_db(handler)
    db.close()
    if not comments:
        return _json_result({"error": "No comments found in the database."})
    if limit:
        comments = comments[:limit]

    results = analyzer.analyze_comments(comments)
    out_path = PROJECT_ROOT / "data" / "comments_with_sentiments_harness.xlsx"
    results.to_excel(out_path, index=False, engine="openpyxl")

    positive = results["sentiment"].isin(("positive", "1", 1))
    summary = {
        "status": "ok",
        "model_path": model_path,
        "comments_analyzed": int(len(results)),
        "positive_share": round(float(positive.mean()), 4),
        "mean_confidence": round(float(results["confidence"].mean()), 4),
        "output": str(out_path),
    }
    return _json_result(summary)


@tool()
def export_obsidian(vault_path: Optional[str] = None,
                    sentiment_by_video: Optional[dict] = None) -> str:
    """Export the processed database into an Obsidian vault of markdown
    notes with YAML frontmatter and [[wikilinks]]. Returns the written note
    paths."""
    from core.persistence import DatabaseHandler, SqliteBackend
    from exporters.obsidian import ObsidianExporter

    settings = get_settings()
    vault_path = Path(vault_path) if vault_path else _resolve_settings_path(
        settings.obsidian_vault_path)
    db_path = _resolve_settings_path(settings.database_path)
    if not Path(db_path).exists():
        return _json_result({"error": f"Database not found: {db_path}"})

    handler = DatabaseHandler(SqliteBackend(db_path))
    exporter = ObsidianExporter(vault_path)
    notes = exporter.export_vault(handler, sentiment_by_video=sentiment_by_video)
    handler.close()
    return _json_result({
        "status": "ok",
        "vault_path": str(vault_path),
        "notes_written": len(notes),
        "notes": [str(p) for p in notes],
    })


@tool()
def export_rdf(output_path: Optional[str] = None,
               sentiment_by_video: Optional[dict] = None) -> str:
    """Export the processed database as RDF/Turtle triples
    (schema.org + ytm: namespace). Returns the written .ttl path."""
    from core.persistence import DatabaseHandler, SqliteBackend
    from exporters.rdf import RDFExporter

    settings = get_settings()
    output_path = Path(output_path) if output_path else _resolve_settings_path(
        settings.rdf_output_path)
    db_path = _resolve_settings_path(settings.database_path)
    if not Path(db_path).exists():
        return _json_result({"error": f"Database not found: {db_path}"})

    try:
        exporter = RDFExporter()
    except ImportError as e:
        return _json_result({"error": str(e)})

    handler = DatabaseHandler(SqliteBackend(db_path))
    written = exporter.export_graph(
        handler, output_path=output_path,
        sentiment_by_video=sentiment_by_video)
    handler.close()
    return _json_result({
        "status": "ok",
        "output": str(written),
        "triples": len(exporter.graph),
    })


# ---------------------------------------------------------------------- #
# Self-modification tools
# ---------------------------------------------------------------------- #

@tool()
def read_file(path: str, with_line_numbers: bool = False) -> str:
    """Read a project file's contents. `with_line_numbers=True` prefixes
    each line with its 1-based line number."""
    return _writer.read_file(path, with_line_numbers=with_line_numbers)


@tool()
def write_file(path: str, content: str) -> str:
    """Create or overwrite a project file. The previous content (if any) is
    backed up and can be restored with `rollback`."""
    record = _writer.write_file(path, content)
    return _json_result({"status": "ok", "path": record.path,
                         "backup": record.backup_path})


@tool()
def apply_edit(path: str, old_string: str, new_string: str) -> str:
    """Replace one exact occurrence of `old_string` with `new_string` in a
    project file. Refuses ambiguous or absent matches."""
    try:
        record = _writer.apply_edit(path, old_string, new_string)
    except ValueError as e:
        return _json_result({"status": "error", "error": str(e)})
    return _json_result({"status": "ok", "path": record.path,
                         "backup": record.backup_path})


@tool()
def run_tests(test_path: Optional[str] = None,
              rollback_on_failure: bool = True) -> str:
    """Run the project's pytest suite (or a single test path) and report
    pass/fail. With `rollback_on_failure`, the most recent code edit is
    reverted when tests fail."""
    result = _writer.run_tests(test_path=test_path)
    restored: list[str] = []
    if rollback_on_failure and not result.passed:
        restored = [str(p) for p in _writer.rollback_last_failed(result)]
    return _json_result({
        "passed": result.passed,
        "exit_code": result.exit_code,
        "test_path": result.test_path,
        "output": result.output,
        "rolled_back": restored,
    })


@tool()
def rollback(count: int = 1) -> str:
    """Restore the most recent `count` file mutations from their backups."""
    restored = _writer.rollback(count=count)
    return _json_result({"status": "ok",
                         "restored": [str(p) for p in restored]})


__all__ = [
    "analyze",
    "apply_edit",
    "download_playlist",
    "download_video",
    "export_obsidian",
    "export_rdf",
    "harvest",
    "list_directory",
    "propose_feature",
    "query_database",
    "read_file",
    "rollback",
    "run_tests",
    "video_comments",
    "write_file",
]
