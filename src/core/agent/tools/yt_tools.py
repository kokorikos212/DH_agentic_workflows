"""YouTube-harvesting agent tools: download, channel harvest, comments.

Execution hooks wrap the yt-media-pipeline ``agent.tools`` API; downloads
also register a row in the project SQL database. ``download_channel_playlists``
wraps the engine module of the same name, which the human promotes from
``yt-media-pipeline/proposals/`` (the staged-proposal protocol), so its import
is deferred into ``run()`` and reported as an actionable error when the module
is not installed yet.
"""

from typing import List, Optional

from pydantic import BaseModel, Field

from ...ingestion.persistence import register_yt_download
from ..base_tool import BaseAgentTool


class DownloadVideoInput(BaseModel):
    url: str = Field(description="YouTube URL or video ID")
    fmt: str = Field(default="mp3", description="mp3 (default), m4a, wav, mp4")


class DownloadVideoTool(BaseAgentTool):
    name = "download_video"
    description = ("Download a single YouTube video (URL or 11-char ID) as "
                   "mp3/m4a/wav/mp4 into the project sandbox and register "
                   "it in the project SQL database.")
    args_schema = DownloadVideoInput

    def run(self, user: str, project: str, url: str, fmt: str = "mp3") -> str:
        import agent.tools as yt_tools  # yt-media-pipeline
        from src.config import resolve_project_dir  # Digital_Humanities

        out = str(resolve_project_dir(user, project) / "input" / "audio")
        result = yt_tools.download_video(url, fmt=fmt, output_dir=out)
        vid = (url.split("v=")[-1].split("&")[0] if "v=" in url
               else url if len(url) == 11 else "")
        register_yt_download(url, {"id": vid}, user, project)
        return result


class HarvestInput(BaseModel):
    channel_ids: Optional[List[str]] = None
    with_comments: bool = True
    max_videos_per_channel: int = 0
    use_mock: bool = False


class HarvestTool(BaseAgentTool):
    name = "harvest"
    description = ("Harvest YouTube channel metadata, video stats and "
                   "comments into the pipeline database. use_mock=True "
                   "runs offline against canned data.")
    args_schema = HarvestInput

    def run(self, user: str, project: str,
            channel_ids: Optional[List[str]] = None,
            with_comments: bool = True, max_videos_per_channel: int = 0,
            use_mock: bool = False) -> str:
        import agent.tools as yt_tools  # yt-media-pipeline

        return yt_tools.harvest(
            channel_ids=channel_ids,
            with_comments=bool(with_comments),
            max_videos_per_channel=int(max_videos_per_channel or 0),
            use_mock=bool(use_mock))


class VideoCommentsInput(BaseModel):
    video_id_or_url: str = Field(description="YouTube video ID or watch/youtu.be URL")
    top_n: Optional[int] = None
    use_mock: bool = False


class VideoCommentsTool(BaseAgentTool):
    name = "video_comments"
    description = ("Fetch the comments (top-level + replies) of a single "
                   "YouTube video. use_mock=True serves canned comments "
                   "without API credentials.")
    args_schema = VideoCommentsInput

    def run(self, user: str, project: str, video_id_or_url: str,
            top_n: Optional[int] = None, use_mock: bool = False) -> str:
        import agent.tools as yt_tools  # yt-media-pipeline

        return yt_tools.video_comments(
            video_id_or_url, top_n=top_n, use_mock=bool(use_mock))


class ChannelPlaylistsInput(BaseModel):
    channel_id: str = Field(
        description="YouTube channel: a UC… id, a /channel/UC… or /user/… "
                    "URL, or an @handle")
    fmt: str = Field(default="mp3", description="mp3 (default), m4a, wav, mp4")
    max_playlists: Optional[int] = Field(
        default=None, description="Cap on playlists processed (null = all)")
    max_videos_per_playlist: Optional[int] = Field(
        default=None, description="Cap on videos per playlist (null = all)")
    include_playlists: Optional[List[str]] = Field(
        default=None,
        description="Only these playlists, by id or title (null = all)")
    dry_run: bool = Field(
        default=False,
        description="Enumerate and report counts only; download nothing")
    use_mock: bool = Field(
        default=False,
        description="Run the whole flow offline against canned data")


class ChannelPlaylistsTool(BaseAgentTool):
    name = "download_channel_playlists"
    description = (
        "Download every video of every playlist on a YouTube channel: "
        "enumerate the channel's playlists, enumerate each playlist's videos, "
        "download them as mp3/m4a/wav/mp4, register them in the pipeline "
        "databases and write a JSON run manifest. Re-running skips files "
        "already downloaded. Files land under the engine's downloads/ tree "
        "(downloads/manifests/ holds the manifest). use_mock=True exercises "
        "the whole flow offline; dry_run=True reports counts and writes "
        "nothing.")
    args_schema = ChannelPlaylistsInput

    def run(self, user: str, project: str, channel_id: str, fmt: str = "mp3",
            max_playlists: Optional[int] = None,
            max_videos_per_playlist: Optional[int] = None,
            include_playlists: Optional[List[str]] = None,
            dry_run: bool = False, use_mock: bool = False) -> str:
        try:
            from agent.channel_playlists import (  # yt-media-pipeline
                download_channel_playlists,
            )
        except ImportError as exc:
            # The staged proposal is promoted by hand (python cli.py
            # promote-proposal …), so until then the module is simply absent.
            return ("Error: the engine module 'agent.channel_playlists' is not "
                    "installed yet — promote the staged proposal in "
                    "yt-media-pipeline (see its PROPOSAL.md) and add the import "
                    f"to agent/tools.py there. [{exc}]")

        return download_channel_playlists(
            channel_id=channel_id,
            fmt=fmt,
            max_playlists=max_playlists,
            max_videos_per_playlist=max_videos_per_playlist,
            include_playlists=include_playlists,
            dry_run=bool(dry_run),
            use_mock=bool(use_mock))
