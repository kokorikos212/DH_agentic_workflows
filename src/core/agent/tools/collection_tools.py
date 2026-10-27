"""Agent tools for the composer-collection workflow.

Two deliberate phases, matching the operator's approval loop:

1. ``prepare_composer_collection`` researches and searches, writes the plan,
   and returns a compact pre-download report. It downloads nothing.
2. ``start_collection_download`` starts an approved plan as a managed
   background job and returns its id immediately, so the chat is free while
   the telemetry dock follows the run.

The split is also a safety boundary: the model can prepare as often as it
likes, but files only move after the operator says yes and the model calls the
second tool.
"""

from __future__ import annotations

import json
from typing import Any, Dict

from pydantic import BaseModel, Field

from ...collections.downloader import run_plan_job
from ...collections.planner import (
    build_plan,
    latest_plan,
    load_plan,
    save_plan,
)
from ...collections.text import human_duration
from ..base_tool import BaseAgentTool


def _project_dir(user: str, project: str):
    from src.config import resolve_project_dir  # Digital_Humanities
    if not user or not project:
        raise ValueError("select a workspace (user + project) first")
    return resolve_project_dir(user, project)


def _compact(payload: Dict[str, Any], limit: int = 3800) -> str:
    """Serialize, trimming the preview lists until the agent cap is met.

    The agent router truncates every tool result at 4 000 characters; a
    report cut mid-JSON is worse than a shorter report, so trim the previews
    here instead.
    """
    for key in ("albums", "works_preview", "unmatched_preview", "warnings"):
        while True:
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            if len(text) <= limit or not payload.get(key):
                break
            payload[key] = payload[key][:-1]
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _album_preview(album: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "title": (album.get("title") or "")[:90],
        "channel": (album.get("channel") or "")[:40],
        "tracks": int(album.get("track_count") or 0),
        "duration": human_duration(album.get("duration_seconds") or 0),
        "matched_works": len(album.get("matched_works") or []),
        "url": album.get("url", ""),
    }


class PrepareComposerCollectionInput(BaseModel):
    composer: str = Field(
        description="Composer name, e.g. 'Maurice Ravel'")
    max_albums: int = Field(
        default=12,
        description="Maximum albums to include in the plan (1–30)")


class PrepareComposerCollectionTool(BaseAgentTool):
    name = "prepare_composer_collection"
    description = (
        "Research a composer's complete work catalogue (Wikipedia), search "
        "YouTube for album-length playlists, match the albums to the works "
        "and write a download plan. It DOWNLOADS NOTHING. Returns a report "
        "with the plan id, the complete work count, a short work preview, "
        "the path of the full catalogue file (works.md), coverage "
        "statistics, album/track counts, total duration, estimated size and "
        "unmatched works. Present those stats to the operator and ask for "
        "approval; only then call start_collection_download with the plan "
        "id. Always include the plan id in your reply.")
    args_schema = PrepareComposerCollectionInput

    def run(self, user: str, project: str, composer: str,
            max_albums: int = 12) -> str:
        try:
            project_dir = _project_dir(user, project)
            plan = build_plan(composer, max_albums=max(1, min(int(max_albums), 30)))
            plan_path = save_plan(project_dir, plan)
            stats = plan["stats"]
            warnings = [str(item)[:160] for item in plan.get("warnings", [])]
            works = plan.get("works", [])
            payload = {
                "ok": True,
                "plan_id": plan["plan_id"],
                "composer": plan["composer"],
                "source": plan["source"],
                "stats": stats,
                "works_total": len(works),
                "works_preview": [str(work.get("title", ""))[:80]
                                  for work in works[:12]],
                "works_list_path": str(
                    (plan_path.parent / "works.md").relative_to(project_dir)),
                "albums": [_album_preview(album) for album in plan["albums"]],
                "unmatched_preview": [
                    title[:80] for title in plan.get("unmatched_works", [])[:10]],
                "unmatched_total": len(plan.get("unmatched_works", [])),
                "warnings": warnings[:5],
                "plan_path": str(plan_path.relative_to(project_dir)),
                "download_dir": plan["download_dir"],
                "next_step": (
                    "Present these statistics and works_list_path to the "
                    "operator and ask whether to start the download (and "
                    "whether they want safe-download checkpoints). Do not "
                    "download before they approve."),
            }
            return _compact(payload)
        except Exception as exc:
            return f"Error: prepare_composer_collection failed: {exc}"


class StartCollectionDownloadInput(BaseModel):
    plan_id: str = Field(
        default="",
        description="Plan id returned by prepare_composer_collection; empty "
                    "uses the newest plan for `composer`")
    composer: str = Field(
        default="",
        description="Composer name, used to find the newest plan when plan_id "
                    "is empty")
    safe_download: bool = Field(
        default=False,
        description="Pause at 25%, 50% and 75% and wait for continue/stop")
    fmt: str = Field(default="mp3", description="mp3 (default), m4a, wav, mp4")


class StartCollectionDownloadTool(BaseAgentTool):
    name = "start_collection_download"
    description = (
        "Start an APPROVED composer collection plan as a managed background "
        "job and return its job_id immediately. The telemetry dock follows "
        "progress; the operator can stop it at any time. safe_download=True "
        "pauses at 25/50/75% for a continue-or-stop decision. Call this only "
        "after the operator has approved the plan from "
        "prepare_composer_collection.")
    args_schema = StartCollectionDownloadInput

    def run(self, user: str, project: str, plan_id: str = "",
            composer: str = "", safe_download: bool = False,
            fmt: str = "mp3") -> str:
        try:
            project_dir = _project_dir(user, project)
            if fmt not in ("mp3", "m4a", "wav", "mp4"):
                return f"Error: unsupported format {fmt!r}."
            plan = (load_plan(project_dir, plan_id)
                    if plan_id and plan_id != "latest"
                    else latest_plan(project_dir, composer))
            if not plan.get("albums"):
                return ("Error: this plan has no albums to download. Prepare "
                        "the collection again or choose another source.")
            from ...ingestion.jobs import JOB_MANAGER

            selected_id = plan["plan_id"]
            selected_safe = bool(safe_download)
            selected_fmt = fmt

            def runner(state):
                run_plan_job(state, project_dir=project_dir,
                             plan_id=selected_id, fmt=selected_fmt,
                             safe_download=selected_safe)

            job_id = JOB_MANAGER.submit("collection_download", user, project,
                                       runner)
            stats = plan.get("stats", {})
            payload = {
                "ok": True,
                "job_id": job_id,
                "plan_id": selected_id,
                "composer": plan.get("composer", composer),
                "albums": stats.get("albums", len(plan.get("albums", []))),
                "tracks": stats.get("tracks", 0),
                "duration": stats.get("duration_human", ""),
                "estimated_size_mb": stats.get("estimated_size_mb"),
                "download_dir": plan.get("download_dir", ""),
                "safe_download": selected_safe,
                "message": (
                    "Download started. Use the job status/control endpoints to "
                    "follow or stop it."),
            }
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        except FileNotFoundError as exc:
            return (f"Error: {exc}. Run prepare_composer_collection first, or "
                    "pass the plan id it returned.")
        except Exception as exc:
            return f"Error: start_collection_download failed: {exc}"
