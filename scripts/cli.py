#!/usr/bin/env python3
"""CLI for running the yt-media-pipeline execution pipelines.

.. note::
   **Vendored.** This file is a byte-identical copy of
   ``yt-media-pipeline/cli.py``; that repository is its canonical home and
   where changes belong. It lives here so the acquisition pipelines can be
   driven from the studio's checkout without a second terminal in a second
   repository. The only edit is the path binding below, which points at the
   vendored engine under ``engines/`` instead of assuming this file *is* the
   repo root, and names this repository as the data owner.

Usage::

    python scripts/cli.py ingest --mock              # harvest channels -> SQLite
    python scripts/cli.py analyze --limit 500        # Greek BERT sentiment
    python scripts/cli.py metrics --json             # channel/video aggregates
    python scripts/cli.py export-obsidian            # markdown knowledge graph
    python scripts/cli.py export-rdf                 # RDF/Turtle triples
    python scripts/cli.py download URL...            # audio download (yt-dlp)
    python scripts/cli.py transcribe file.mp3        # Whisper transcription
    python scripts/cli.py pipeline --mock            # ingest -> analyze -> export
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Optional

# The commands below import `config.*` and `core.*` from the vendored
# yt-media-pipeline engine (see docs/VENDORED.md), so its root — not this
# directory — is what belongs on sys.path. PROJECT_ROOT is this repository,
# which owns the data: TALOS_PROJECT_ROOT is what tells the engine so.
# Mirrors `bind_engine_paths()` in src/paths.py, which this script cannot
# import (it would claim the bare name `src` before the engine is bound).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
YT_ROOT = PROJECT_ROOT / "engines" / "yt-media-pipeline"
os.environ.setdefault("TALOS_PROJECT_ROOT", str(PROJECT_ROOT))
if str(YT_ROOT) not in sys.path:
    sys.path.insert(0, str(YT_ROOT))

import typer

from config.settings import effective_channel_ids, get_settings, setup_logging

app = typer.Typer(
    name="ytm",
    help="YT-Media-Pipeline: harvest, analyse and export Greek political "
         "YouTube data.",
    no_args_is_help=True,
)


def _project_path(path: Path) -> Path:
    """Anchor a settings-relative path to this repository root.

    ``settings`` already hands back absolute paths under TALOS_PROJECT_ROOT
    (the vendored ``Settings`` validator), so this is only the fallback for a
    value that is still relative — and the root it falls back to is the
    repository that owns the data, not the engine that reads it.
    """
    return path if path.is_absolute() else PROJECT_ROOT / path


def _load_sentiment_lookup(sentiment_json: Optional[Path]) -> dict:
    """Load a {video_link: score} mapping from a JSON file."""
    if not sentiment_json:
        return {}
    with open(sentiment_json, encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise typer.BadParameter(
            f"{sentiment_json} must contain a JSON object.")
    return {str(k): float(v) for k, v in payload.items()}


@app.callback()
def _main() -> None:
    """All commands read configuration from .env / the environment."""
    setup_logging()


# ---------------------------------------------------------------------- #
# Ingest
# ---------------------------------------------------------------------- #

@app.command()
def ingest(
    channel_ids: Optional[list[str]] = typer.Option(
        None, "--channel", "-c", help="Channel ID(s); overrides the roster."),
    max_videos: int = typer.Option(
        0, "--max-videos", help="Cap videos per channel (0 = unlimited)."),
    resume: bool = typer.Option(
        False, "--resume", help="Continue from the last checkpoint."),
    mock: bool = typer.Option(
        False, "--mock", help="Run offline against data/moke.json."),
) -> None:
    """Harvest channel metadata, videos and comments into SQLite."""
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
        typer.echo("No channel IDs configured (.env or data/channel_ids.json).")
        raise typer.Exit(code=1)

    db = Database(_project_path(settings.database_path))
    data_saver = DataSaver(db)

    if mock:
        client = MockEngine(_project_path(settings.mock_data_path))
        playlist_extractor = None
    else:
        if not settings.api_key:
            typer.echo("YOUTUBE_API_KEY is not set. Configure .env or use --mock.")
            raise typer.Exit(code=1)
        client = YouTubeAPIClient(
            settings.api_key, timeout=settings.request_timeout_seconds)
        playlist_extractor = YouTubePlaylist(settings.api_key)

    crawler = Crawler(
        client=client,
        data_saver=data_saver,
        channel_ids=channel_ids,
        playlist_extractor=playlist_extractor,
        checkpoint=CheckpointManager(_project_path(settings.checkpoint_path)),
        max_videos_per_channel=max_videos,
    )
    stats = crawler.run(resume=resume)
    db.close()
    typer.echo(json.dumps(stats, indent=2, default=str))


# ---------------------------------------------------------------------- #
# Analyze
# ---------------------------------------------------------------------- #

@app.command()
def analyze(
    model_path: Optional[Path] = typer.Option(
        None, "--model-path", help="Local Greek BERT directory (default: "
                                   "settings.model_path)."),
    device: str = typer.Option("auto", "--device", help="auto|cpu|cuda"),
    limit: Optional[int] = typer.Option(
        None, "--limit", help="Cap on comments to classify."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output xlsx path."),
) -> None:
    """Run Greek BERT sentiment inference over stored comments."""
    from analytics.sentiment import SentimentAnalyzer, load_comments_from_db
    from core.persistence import Database, DatabaseHandler

    settings = get_settings()
    model_path = model_path or settings.model_path
    db_path = _project_path(settings.database_path)
    if not db_path.exists():
        typer.echo(f"Database not found: {db_path} — run `ingest` first.")
        raise typer.Exit(code=1)

    try:
        analyzer = SentimentAnalyzer(model_path, device=device)
    except (ImportError, OSError) as e:
        typer.echo(f"Could not load sentiment model from '{model_path}': {e}")
        raise typer.Exit(code=1)

    db = Database(db_path)
    handler = DatabaseHandler(db)
    comments = load_comments_from_db(handler)
    db.close()
    if not comments:
        typer.echo("No comments found in the database.")
        raise typer.Exit(code=1)
    if limit:
        comments = comments[:limit]

    results = analyzer.analyze_comments(comments)
    out_path = _project_path(output or Path("data/comments_with_sentiments.xlsx"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_excel(out_path, index=False, engine="openpyxl")

    positive_share = results["sentiment"].isin(("positive", "1", 1)).mean()
    typer.echo(
        f"Analysed {len(results)} comments; positive share "
        f"{positive_share:.2%}; saved to {out_path}"
    )


# ---------------------------------------------------------------------- #
# Metrics
# ---------------------------------------------------------------------- #

@app.command()
def metrics(
    channel_id: Optional[int] = typer.Option(
        None, "--channel-rel-id", help="Restrict to one channel's row id."),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON."),
) -> None:
    """Print per-channel video metrics from the database."""
    from analytics.metadata import channel_metrics
    from core.persistence import Database, DatabaseHandler

    settings = get_settings()
    db_path = _project_path(settings.database_path)
    if not db_path.exists():
        typer.echo(f"Database not found: {db_path} — run `ingest` first.")
        raise typer.Exit(code=1)

    db = Database(db_path)
    handler = DatabaseHandler(db)
    table = channel_metrics(handler, channel_rel_id=channel_id)
    db.close()

    if json_out:
        typer.echo(table.to_json(orient="records", indent=2))
    else:
        typer.echo(table.to_string(index=False))


# ---------------------------------------------------------------------- #
# Exporters
# ---------------------------------------------------------------------- #

@app.command("export-obsidian")
def export_obsidian(
    vault_path: Optional[Path] = typer.Option(
        None, "--vault", help="Vault directory (default: settings)."),
    sentiment_json: Optional[Path] = typer.Option(
        None, "--sentiment-json",
        help="JSON mapping video link/id -> sentiment score."),
) -> None:
    """Export the database to Obsidian markdown notes."""
    from core.persistence import DatabaseHandler, SqliteBackend
    from exporters.obsidian import ObsidianExporter

    settings = get_settings()
    vault_path = vault_path or _project_path(settings.obsidian_vault_path)
    db_path = _project_path(settings.database_path)
    if not db_path.exists():
        typer.echo(f"Database not found: {db_path} — run `ingest` first.")
        raise typer.Exit(code=1)

    handler = DatabaseHandler(SqliteBackend(db_path))
    notes = ObsidianExporter(vault_path).export_vault(
        handler, sentiment_by_video=_load_sentiment_lookup(sentiment_json))
    handler.close()
    typer.echo(f"Wrote {len(notes)} notes to {vault_path}")


@app.command("export-rdf")
def export_rdf(
    output_path: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Destination .ttl file."),
    sentiment_json: Optional[Path] = typer.Option(
        None, "--sentiment-json",
        help="JSON mapping video link/id -> sentiment score."),
) -> None:
    """Export the database as RDF/Turtle triples."""
    from core.persistence import DatabaseHandler, SqliteBackend
    from exporters.rdf import RDFExporter

    settings = get_settings()
    output_path = output_path or _project_path(settings.rdf_output_path)
    db_path = _project_path(settings.database_path)
    if not db_path.exists():
        typer.echo(f"Database not found: {db_path} — run `ingest` first.")
        raise typer.Exit(code=1)

    try:
        exporter = RDFExporter()
    except ImportError as e:
        typer.echo(str(e))
        raise typer.Exit(code=1)

    handler = DatabaseHandler(SqliteBackend(db_path))
    written = exporter.export_graph(
        handler, output_path=output_path,
        sentiment_by_video=_load_sentiment_lookup(sentiment_json))
    handler.close()
    typer.echo(f"Wrote {len(exporter.graph)} triples to {written}")


# ---------------------------------------------------------------------- #
# Media
# ---------------------------------------------------------------------- #

@app.command()
def download(
    urls: list[str] = typer.Argument(..., help="Video/playlist URLs."),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", help="Download directory."),
    fmt: str = typer.Option("mp3", "--format", help="Output format."),
) -> None:
    """Download audio for one or more YouTube URLs."""
    from core.audio import AudioDownloader
    from core.persistence import PlayerDatabase

    settings = get_settings()
    downloader = AudioDownloader(
        output_directory=output_dir or _project_path(settings.output_dir),
        player_db=PlayerDatabase(
            _project_path(settings.player_database_path)),
    )
    for url in urls:
        kind = downloader.identify_link_type(url)
        if kind == "Playlist":
            files = downloader.download_playlist(url, fmt=fmt)
        else:
            files = [downloader.download_audio(url, fmt=fmt)]
        for file in files:
            if file:
                typer.echo(f"Downloaded: {file}")


@app.command()
def comments(
    video: str = typer.Argument(..., help="YouTube video ID or URL."),
    top: Optional[int] = typer.Option(
        None, "--top", help="Only show the first N comments."),
    mock: bool = typer.Option(
        False, "--mock", help="Serve canned comments from data/moke.json."),
) -> None:
    """Fetch the comments of a single YouTube video (first is the top)."""
    from core.engine import MockEngine, YouTubeAPIClient
    from core.utils import get_yt_id

    settings = get_settings()

    raw = video.strip()
    if "http" in raw:
        video_id = get_yt_id(raw)
    else:
        video_id = raw
    if not video_id:
        typer.echo(f"Could not extract a video ID from '{raw}'.")
        raise typer.Exit(code=1)

    if mock:
        client = MockEngine(_project_path(settings.mock_data_path))
    else:
        if not settings.api_key:
            typer.echo("YOUTUBE_API_KEY is not set. Configure .env or use --mock.")
            raise typer.Exit(code=1)
        client = YouTubeAPIClient(
            settings.api_key, timeout=settings.request_timeout_seconds)

    comments_list = client.get_all_video_comments(video_id)
    if top:
        comments_list = comments_list[:top]
    if not comments_list:
        typer.echo("No comments returned (disabled or none found).")
        return
    typer.echo(
        json.dumps({
            "video_id": video_id,
            "comment_count": len(comments_list),
            "first_comment": comments_list[0],
            "comments": comments_list,
        }, ensure_ascii=False, indent=2, default=str))


# ---------------------------------------------------------------------- #
# Proposal staging
# ---------------------------------------------------------------------- #

def _proposals_root() -> Path:
    """Project-rooted proposals directory (helper for tests/CLI)."""
    return _project_path(Path("proposals"))


def _project_root() -> Path:
    """Absolute project root (helper so tests can redirect it)."""
    return Path(__file__).resolve().parent


@app.command("list-proposals")
def list_proposals() -> None:
    """List all pending agent-generated feature proposals."""
    proposals_dir = _proposals_root()
    if not proposals_dir.exists() or not any(proposals_dir.iterdir()):
        typer.echo("No pending proposals found.")
        return
    for entry in sorted(proposals_dir.iterdir()):
        if not entry.is_dir():
            continue
        status = ""
        doc = entry / "PROPOSAL.md"
        if doc.exists():
            for line in doc.read_text(encoding="utf-8").splitlines():
                if line.startswith("**Status:**"):
                    status = f" — {line.split('**Status:**', 1)[1].strip()}"
                    break
        typer.echo(f"📦 {entry.name}{status}")


@app.command("promote-proposal")
def promote_proposal(
    proposal_folder: str = typer.Argument(..., help="proposals/ subfolder."),
    target_module_path: Path = typer.Argument(
        ..., help="Destination module, relative to the project root."),
    with_tests: bool = typer.Option(
        False, "--with-tests",
        help="Also copy test_proposal.py into tests/."),
) -> None:
    """Promote an approved proposal into the primary codebase.

    Copies proposals/<folder>/implementation.py to <target_module_path>.
    Refuses targets outside the project root and asks before overwriting.
    """
    proposals_dir = _proposals_root()
    source_impl = proposals_dir / proposal_folder / "implementation.py"
    if not source_impl.exists():
        typer.echo(f"Error: proposal implementation not found at {source_impl}")
        raise typer.Exit(code=1)

    target = _project_path(target_module_path)
    project_root = _project_root()
    if project_root not in target.resolve().parents:
        typer.echo(f"Error: target '{target_module_path}' escapes the project.")
        raise typer.Exit(code=1)

    if target.exists() and not typer.confirm(
            f"Target {target_module_path} exists. Overwrite?"):
        typer.echo("Aborted.")
        raise typer.Exit(code=1)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source_impl.read_text(encoding="utf-8"), encoding="utf-8")
    typer.echo(f"✅ Promoted `{proposal_folder}` -> `{target_module_path}`")

    if with_tests:
        source_test = proposals_dir / proposal_folder / "test_proposal.py"
        if source_test.exists():
            tests_dir = project_root / "tests"
            tests_dir.mkdir(parents=True, exist_ok=True)
            dest_test = tests_dir / f"test_{proposal_folder}.py"
            dest_test.write_text(source_test.read_text(encoding="utf-8"),
                                 encoding="utf-8")
            typer.echo(f"✅ Tests copied -> `tests/{dest_test.name}`")


@app.command()
def transcribe(
    audio_path: Path = typer.Argument(..., help="Audio file to transcribe."),
    model: str = typer.Option("base", "--model", help="Whisper model size."),
    language: str = typer.Option("el", "--language", help="Language hint."),
) -> None:
    """Transcribe an audio file with Whisper."""
    from core.audio import transcribe_audio

    text = transcribe_audio(audio_path, model_name=model, language=language)
    typer.echo(text)


# ---------------------------------------------------------------------- #
# End-to-end pipeline
# ---------------------------------------------------------------------- #

@app.command()
def pipeline(
    mock: bool = typer.Option(False, "--mock", help="Offline ingest."),
    skip_analyze: bool = typer.Option(
        False, "--skip-analyze", help="Skip the sentiment step."),
    max_videos: int = typer.Option(0, "--max-videos"),
) -> None:
    """Run ingest -> analyze -> export-obsidian -> export-rdf in sequence."""
    ingest_cmd = typer.main.get_command(app).commands["ingest"]
    ctx = typer.Context(ingest_cmd)
    ctx.invoke(ingest_cmd, mock=mock, max_videos=max_videos)

    if not skip_analyze:
        analyze_cmd = typer.main.get_command(app).commands["analyze"]
        ctx = typer.Context(analyze_cmd)
        ctx.invoke(analyze_cmd, limit=None)

    for name in ("export-obsidian", "export-rdf"):
        cmd = typer.main.get_command(app).commands[name]
        ctx = typer.Context(cmd)
        ctx.invoke(cmd)


if __name__ == "__main__":
    app()
