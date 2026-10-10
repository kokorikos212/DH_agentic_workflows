"""Obsidian vault exporter.

Iterates over processed channel/video/comment records from the political
database and constructs one Markdown note per channel and per video, with
YAML frontmatter and ``[[wikilinks]]`` wiring the knowledge graph together.

Note format (per project spec)::

    ---
    id: "VIDEO_ID"
    title: "VIDEO_TITLE"
    channel: "CHANNEL_NAME"
    sentiment_score: 0.85
    tags: [political_nlp, greek_politics]
    ---
    # {{ title }}
    [[{{ channel }}]]
    ## Transcript & Analysis
    ...

This module is dependency-free (pure stdlib): DataFrames are converted to
plain row dicts by the caller via ``df.to_dict("records")``.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_TAGS = ["political_nlp", "greek_politics"]

_FRONTMATTER_ESCAPE = re.compile(r'["\\\n\r]')


class ObsidianExporter:
    """Builds an Obsidian vault of channel and video notes."""

    def __init__(self, vault_path: Path | str = "exports/vault"):
        self.vault_path = Path(vault_path)
        self.vault_path.mkdir(parents=True, exist_ok=True)
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ #
    # Formatting helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def slugify(name: str) -> str:
        """Turn a title into a filesystem-safe note filename."""
        slug = re.sub(r'[\\/:*?"<>|#^\[\]]', "", name).strip().lstrip(".")
        return slug[:120] or "untitled"

    @staticmethod
    def yaml_string(value: str) -> str:
        """Escape and quote a string for YAML frontmatter."""
        escaped = _FRONTMATTER_ESCAPE.sub(
            lambda m: {"\"": "\\\"", "\\": "\\\\",
                       "\n": "\\n", "\r": "\\r"}[m.group(0)],
            str(value),
        )
        return f'"{escaped}"'

    @staticmethod
    def frontmatter(fields: dict) -> str:
        """Render YAML frontmatter for a note."""
        lines = ["---"]
        for key, value in fields.items():
            if isinstance(value, (list, tuple)):
                inner = ", ".join(str(v) for v in value)
                lines.append(f"{key}: [{inner}]")
            elif isinstance(value, (int, float)):
                lines.append(f"{key}: {value}")
            elif isinstance(value, bool):
                lines.append(f"{key}: {str(value).lower()}")
            else:
                lines.append(f"{key}: {ObsidianExporter.yaml_string(value)}")
        lines.append("---")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # Note builders
    # ------------------------------------------------------------------ #

    def _video_note(self, video: dict, channel_title: str,
                    comments: Iterable[dict],
                    sentiment: Optional[float],
                    wikilinks: bool = True) -> Path:
        """Write one video note and return its path.

        Parameters
        ----------
        video : dict
            A Vids row: title, video_youtube_id, video_youtube_link,
            viewCount, likeCount, commentCount, publish_date, video_length.
        channel_title : str
            Title of the owning channel (becomes the wikilink).
        comments : iterable of dict
            Parsed comments with `comment` and `likes` keys.
        sentiment : float, optional
            Average sentiment score in 0..1 for this video.
        wikilinks : bool, optional
            Emit ``[[wikilinks]]`` when True, plain text otherwise.
        """
        video_id = str(video.get("video_youtube_id") or "")
        title = str(video.get("title") or "Untitled")
        link = str(video.get("video_youtube_link") or "")
        views = video.get("viewCount") or 0
        likes = video.get("likeCount") or 0
        comment_count = video.get("commentCount") or 0
        publish_date = video.get("publish_date") or ""
        duration = video.get("video_length") or 0

        note_path = self.vault_path / f"{self.slugify(title)}.md"
        body = [
            self.frontmatter({
                "id": video_id,
                "title": title,
                "channel": channel_title,
                "sentiment_score": round(float(sentiment), 4)
                if sentiment is not None else "null",
                "tags": DEFAULT_TAGS,
            }),
            f"# {title}",
            f"[[{channel_title}]]" if wikilinks else f"Channel: {channel_title}",
            "",
            "## Metrics",
            f"- **Views:** {views}",
            f"- **Likes:** {likes}",
            f"- **Comments:** {comment_count}",
            f"- **Duration (s):** {duration}",
            f"- **Published:** {publish_date}",
            f"- **Link:** {link}",
            "",
            "## Transcript & Analysis",
            "> Transcript not yet generated. Run `ytm transcribe` to populate.",
            "",
            "### Top Comments",
        ]
        for comment in comments:
            text = str(comment.get("comment", "")).strip().replace("\n", " ")
            if not text:
                continue
            body.append(f"- ({comment.get('likes', 0)} likes) {text}")
        body.append("")
        note_path.write_text("\n".join(body), encoding="utf-8")
        self.logger.info("Wrote video note '%s'", note_path.name)
        return note_path

    def _channel_note(self, channel: dict, videos: Iterable[dict],
                      wikilinks: bool = True) -> Path:
        """Write one channel note linking to all its video notes."""
        title = str(channel.get("title") or channel.get("channel_id") or "Unknown")
        channel_id = str(channel.get("channel_id") or "")
        note_path = self.vault_path / f"{self.slugify(title)}.md"
        body = [
            self.frontmatter({
                "id": channel_id,
                "title": title,
                "type": "channel",
                "tags": DEFAULT_TAGS,
            }),
            f"# {title}",
            "",
            "## Channel Info",
            f"- **Subscribers:** {channel.get('subscribers_count') or 0}",
            f"- **Videos:** {channel.get('video_count') or 0}",
            f"- **Views:** {channel.get('view_count') or 0}",
            f"- **Created:** {channel.get('published_at') or ''}",
            "",
            "## Videos",
        ]
        for video in videos:
            video_title = str(video.get("title") or "Untitled")
            body.append(f"- [[{video_title}]]" if wikilinks else f"- {video_title}")
        body.append("")
        note_path.write_text("\n".join(body), encoding="utf-8")
        self.logger.info("Wrote channel note '%s'", note_path.name)
        return note_path

    # ------------------------------------------------------------------ #
    # Full vault export
    # ------------------------------------------------------------------ #

    def export_vault(self, db_handler,
                     sentiment_by_video: Optional[dict] = None,
                     max_comments_per_video: int = 10,
                     wikilinks: bool = True,
                     ) -> list[Path]:
        """Export the whole database into an Obsidian vault.

        Parameters
        ----------
        db_handler : DatabaseHandler
            Pandas read layer over the political-schema database.
        sentiment_by_video : dict, optional
            Video link/id -> sentiment score (0..1). Comes from the
            sentiment pipeline output.
        max_comments_per_video : int, optional
            Cap on the number of comments rendered per video note.
        wikilinks : bool, optional
            Emit ``[[wikilinks]]`` between notes when True.

        Returns
        -------
        list of Path
            Paths of every note written.
        """
        from analytics.sentiment import parse_comment_blob  # lazy pandas import

        sentiment_by_video = sentiment_by_video or {}
        channels = db_handler.get_channel().to_dict("records")
        videos = db_handler.get_vids().to_dict("records")
        comment_blobs = db_handler.get_video_comments().to_dict("records")

        notes: list[Path] = []

        # Index comment blobs by their video link.
        blobs_by_link: dict[str, list[str]] = {}
        for blob in comment_blobs:
            link = str(blob.get("video_youtube_link") or "")
            text = str(blob.get("comments") or "")
            if link and text:
                blobs_by_link.setdefault(link, []).append(text)

        for channel in channels:
            channel_videos = [
                video for video in videos
                if video.get("related_channel_id") == channel.get("relational_channel_id")
            ]
            self._channel_note(channel, channel_videos, wikilinks=wikilinks)
            for video in channel_videos:
                link = str(video.get("video_youtube_link") or "")
                video_id = str(video.get("video_youtube_id") or "")
                sentiment = (sentiment_by_video.get(link)
                             or sentiment_by_video.get(video_id))
                comments: list[dict] = []
                for blob in blobs_by_link.get(link, []):
                    parsed = parse_comment_blob(blob).to_dict("records")
                    comments.extend(parsed)
                note = self._video_note(
                    video,
                    channel_title=str(channel.get("title") or "Unknown"),
                    comments=comments[:max_comments_per_video],
                    sentiment=sentiment,
                    wikilinks=wikilinks,
                )
                notes.append(note)
            notes.append(self.vault_path / f"{self.slugify(str(channel.get('title') or channel.get('channel_id') or 'unknown'))}.md")

        self.logger.info("Exported %d notes to '%s'", len(notes), self.vault_path)
        return notes
