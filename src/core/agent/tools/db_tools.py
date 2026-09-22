"""Database and sandbox-inspection agent tools."""

from pydantic import BaseModel, Field

from ...ingestion.persistence import project_db_dir
from ..base_tool import BaseAgentTool


class QueryDatabaseInput(BaseModel):
    sql: str = Field(description="SELECT query to run")
    db_path: str = Field(default="", description="'political' (default), 'player', or a file path")


class QueryDatabaseTool(BaseAgentTool):
    name = "query_database"
    description = ("Execute a READ-ONLY SQL SELECT query against the user "
                   "project's SQL database (Channels/Playlists/Vids/video_comments "
                   "schema). db_path: 'political' (default) or 'player'.")
    args_schema = QueryDatabaseInput

    def run(self, user: str, project: str, sql: str, db_path: str = "",
            filter_blank_text: bool = True) -> str:
        import agent.tools as yt_tools  # yt-media-pipeline

        db_dir = project_db_dir(user, project)
        if not db_path or db_path in ("political", "youtube", "youtube_channels"):
            db_path = str(db_dir / "youtube_channels.db")
        elif db_path == "player":
            db_path = str(db_dir / "player.db")
        elif db_path == "duckdb":
            db_path = str(db_dir / "analytics.duckdb")
        else:
            from pathlib import Path
            given = Path(str(db_path))
            db_path = str(given if given.is_absolute() else db_dir / given)
        return yt_tools.query_database(sql, db_path=db_path,
                                       filter_blank_text=bool(filter_blank_text))


class ListDirectoryInput(BaseModel):
    relative_path: str = Field(default=".",
                               description="Path relative to the project "
                                           "sandbox (default '.')")


class ListDirectoryTool(BaseAgentTool):
    name = "list_directory"
    description = ("List files and directories inside the user's project "
                   "sandbox. Inspection only.")
    args_schema = ListDirectoryInput

    def run(self, user: str, project: str, relative_path: str = ".") -> str:
        from src.config import resolve_project_dir  # Digital_Humanities

        sandbox = resolve_project_dir(user, project).resolve()
        rel = relative_path or "."
        target = (sandbox / rel).resolve()
        if not str(target).startswith(str(sandbox)):
            return "Error: path escapes the project sandbox."
        if not target.exists():
            return f"Path not found: {rel}"
        lines = []
        for child in sorted(target.iterdir()):
            kind = "DIR " if child.is_dir() else "FILE"
            lines.append(f"{kind}  {child.name}")
        return "\n".join(lines) if lines else "(empty directory)"
