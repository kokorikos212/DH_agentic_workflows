"""YouTube-harvesting agent tools: download, channel harvest, comments.

Execution hooks wrap the yt-media-pipeline ``agent.tools`` API; downloads
also register a row in the project SQL database.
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
