"""Database, sandbox- and source-inspection agent tools."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ...ingestion.persistence import project_db_dir
from ..base_tool import BaseAgentTool
from .files_tools import (
    MAX_LIST_ENTRIES,
    is_denied_part,
    resolve_source_path,
    source_path_allowed,
    source_root,
)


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
            given = Path(str(db_path))
            db_path = str(given if given.is_absolute() else db_dir / given)
        return yt_tools.query_database(sql, db_path=db_path,
                                       filter_blank_text=bool(filter_blank_text))


class ListDirectoryInput(BaseModel):
    relative_path: str = Field(default=".",
                               description="Path relative to the selected "
                                           "scope root (default '.')")
    scope: Literal["project", "source"] = Field(
        default="project",
        description="'project' lists the user's project sandbox; 'source' "
                    "lists the application code and documentation that "
                    "define the available tools (read-only).")
    recursive: bool = Field(
        default=False,
        description="Walk subdirectories too (capped at "
                    f"{MAX_LIST_ENTRIES} entries). Default false lists one "
                    "level.")


def _walk_tree(root: Path, target: Path, allow) -> str:
    """Recursively list ``target``, pruning entries ``allow`` refuses."""
    lines: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(target):
        current = Path(dirpath)
        dirnames[:] = sorted(
            name for name in dirnames
            if allow((current / name).relative_to(root)))
        rel_dir = current.relative_to(root)
        for name in dirnames:
            lines.append(f"[DIR]  {(rel_dir / name).as_posix()}/")
            if len(lines) >= MAX_LIST_ENTRIES:
                truncated = True
                break
        if truncated:
            break
        for name in sorted(filenames):
            entry = current / name
            relative = entry.relative_to(root)
            if not allow(relative):
                continue
            try:
                size = entry.stat().st_size
                suffix = f" ({size:,} bytes)"
            except OSError:
                suffix = ""
            lines.append(f"[FILE] {relative.as_posix()}{suffix}")
            if len(lines) >= MAX_LIST_ENTRIES:
                truncated = True
                break
        if truncated:
            break
    text = "\n".join(lines) or "(empty directory)"
    if truncated:
        text += f"\n(truncated at {MAX_LIST_ENTRIES} entries)"
    return text


class ListDirectoryTool(BaseAgentTool):
    name = "list_directory"
    description = ("List files and directories. scope='project' (default) "
                   "lists the user's project sandbox (documents, notes, "
                   "graphs, collections, downloads, sources, databases). "
                   "scope='source' lists the application code and "
                   "documentation (src/, engines/, docs/, scripts/, tests/, "
                   "frontend/) so you can find the implementation of the "
                   "available tools. Inspection only; set recursive=true to "
                   "walk subdirectories.")
    args_schema = ListDirectoryInput

    def run(self, user: str, project: str, relative_path: str = ".",
            scope: str = "project", recursive: bool = False) -> str:
        if scope == "source":
            return self._list_source(relative_path or ".", recursive)
        if scope != "project":
            return f"Error: unknown scope '{scope}'; use 'project' or 'source'."
        return self._list_project(user, project, relative_path or ".",
                                  recursive)

    @staticmethod
    def _list_source(relative_path: str, recursive: bool) -> str:
        try:
            root = source_root()
            target = resolve_source_path(relative_path)
        except ValueError as exc:
            return f"Error: {exc}"
        if not target.exists():
            return f"Path not found: {relative_path}"
        if not target.is_dir():
            return f"Error: '{relative_path}' is not a directory."
        if recursive:
            return _walk_tree(root, target, source_path_allowed)
        lines = []
        for child in sorted(target.iterdir(),
                            key=lambda p: (p.is_file(), p.name.lower())):
            if not source_path_allowed(child.relative_to(root)):
                continue
            kind = "[DIR] " if child.is_dir() else "[FILE]"
            suffix = "/" if child.is_dir() else ""
            lines.append(f"{kind} {child.name}{suffix}")
        return "\n".join(lines) or "(empty directory)"

    @staticmethod
    def _list_project(user: str, project: str, relative_path: str,
                      recursive: bool) -> str:
        from src.config import resolve_project_dir  # Digital_Humanities

        sandbox = resolve_project_dir(user, project).resolve()
        target = (sandbox / relative_path).resolve()
        if target != sandbox and sandbox not in target.parents:
            return "Error: path escapes the project sandbox."
        if not target.exists():
            return f"Path not found: {relative_path}"
        if not target.is_dir():
            return f"Error: '{relative_path}' is not a directory."
        if recursive:
            return _walk_tree(
                sandbox, target,
                lambda rel: not any(is_denied_part(part)
                                    for part in rel.parts))
        lines = []
        for child in sorted(target.iterdir()):
            kind = "DIR " if child.is_dir() else "FILE"
            lines.append(f"{kind}  {child.name}")
        return "\n".join(lines) if lines else "(empty directory)"
