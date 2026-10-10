"""SQL persistence helpers for the user project sandboxes.

Wraps the yt-media-pipeline ``core/persistence.py`` schema (Channels /
Playlists / Vids) with the per-project ``databases/`` folder convention.
"""

import logging
from pathlib import Path
from typing import Any, Dict

from ...paths import PROJECT_ROOT

logger = logging.getLogger("talos.core.ingestion.persistence")


def project_db_dir(user_id: str, project_id: str) -> Path:
    """The user project's ``databases`` folder (created on demand)."""
    from src.config import resolve_project_dir  # Digital_Humanities

    db_dir = resolve_project_dir(user_id, project_id) / "databases"
    db_dir.mkdir(parents=True, exist_ok=True)
    return db_dir


def register_yt_download(url: str, info: Dict[str, Any],
                         user_id: str = "", project_id: str = "") -> bool:
    """Register a harvested video in the user project's SQL DB
    (``<project>/databases/youtube_channels.db``, the yt-media-pipeline
    political schema). Mirrors ``core/persistence.py`` Database / Vids.
    """
    try:
        from core.persistence import Database

        # No project sandbox named: fall back to this repository's db/, the
        # same root the engine's own settings now resolve to.
        db_dir = project_db_dir(user_id, project_id) if user_id else PROJECT_ROOT / "db"
        _video_id = info.get("id") or url.rsplit("v=", 1)[-1]
        logger.info("[ingest:sql] registering video '%s' (%s) in %s",
                    info.get("title") or _video_id, _video_id,
                    db_dir / "youtube_channels.db")
        db = Database(str(db_dir / "youtube_channels.db"))
        upload_date = info.get("upload_date") or ""
        publish = (f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                   if len(upload_date) == 8 else upload_date)
        video_youtube_id = info.get("id") or url.rsplit("v=", 1)[-1]
        db.execute(
            "INSERT INTO Vids (title, viewCount, video_length, likeCount, "
            "commentCount, publish_date, video_youtube_id, video_youtube_link) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (info.get("title") or "",
             int(info.get("view_count") or 0),
             int(info.get("duration") or 0),
             int(info.get("like_count") or 0),
             int(info.get("comment_count") or 0),
             publish, video_youtube_id, url),
        )
        db.commit()
        db.close()
        logger.info("[ingest:sql] row committed")
        return True
    except Exception as exc:
        logger.warning("[ingest:sql] registration failed: %s", exc)
        return False
