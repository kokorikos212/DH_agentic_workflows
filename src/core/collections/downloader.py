"""Background runner for an approved composer collection.

The planner stores a plan; this module turns it into files. It is deliberately
separate from the agent request:

* a collection is large and slow, so it runs on a managed job thread and the
  SPA polls it;
* the operator can stop a run at any track boundary;
* optional safe-download mode pauses at 25%, 50% and 75% and waits for a
  continue/stop decision.

Albums are re-enumerated at download time rather than trusting the plan's
track lists: playlists change, and the plan is an approval artifact, not a
snapshot of YouTube. Enumeration happens first for every album so the total
track count (and therefore the checkpoint positions) is known before the
first byte is fetched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .planner import load_plan
from .text import human_duration, slugify

#: Checkpoints for safe-download mode, as percentages of the track plan.
SAFE_CHECKPOINTS = (25, 50, 75)


def _album_folder_name(title: str, playlist_id: str, used: set) -> str:
    """A unique, filesystem-safe folder name for one album."""
    base = slugify(title or playlist_id or "album")
    candidate = base
    if candidate.casefold() in used:
        suffix = (playlist_id or "x")[:6]
        candidate = f"{base} ({suffix})"
    used.add(candidate.casefold())
    return candidate


def run_collection_download(
    state: Any,
    *,
    project_dir: Path | str,
    plan: Dict[str, Any],
    fmt: str = "mp3",
    safe_download: bool = False,
    playlist_info_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    downloader_factory: Optional[Callable[[Path], Any]] = None,
) -> Dict[str, Any]:
    """Execute *plan* as a managed job.

    ``state`` is a ``talos_src.core.ingestion.jobs.JobState``; the optional
    callables exist so the offline tests can replace yt-dlp and the media
    downloader without touching the network or ffmpeg.
    """
    if playlist_info_fn is None:
        from .youtube import playlist_info as playlist_info_fn  # type: ignore
    if downloader_factory is None:
        def downloader_factory(root: Path):
            from core.audio import AudioDownloader  # yt-media-pipeline
            return AudioDownloader(output_directory=root)

    composer = plan.get("composer", "Composer")
    composer_folder = slugify(composer)
    root = Path(project_dir) / "downloads" / composer_folder
    root.mkdir(parents=True, exist_ok=True)

    albums = plan.get("albums") or []
    state.log(f"Collection '{composer}': {len(albums)} album(s) → {root}")

    # ---- Phase 1: enumerate every album ---------------------------------
    state.update(stage="enumerating", detail="Reading album track lists…")
    jobs: List[Dict[str, Any]] = []
    used_folders: set = set()
    album_folders: Dict[int, Path] = {}
    enumeration_failures = 0
    empty_albums = 0
    for album_index, album in enumerate(albums, 1):
        if state.should_stop():
            break
        title = album.get("title") or album.get("playlist_id") or "album"
        state.log(f"[{album_index}/{len(albums)}] Inspecting {title}")
        try:
            info = playlist_info_fn(album["url"], max_items=1_000_000)
        except Exception as exc:  # a broken album must not sink the run
            enumeration_failures += 1
            state.log(f"⚠️ Could not inspect '{title}': {exc}")
            continue
        entries = info.get("tracks") or []
        if not entries:
            empty_albums += 1
            state.log(f"⚠️ '{title}' has no downloadable entries — skipping.")
            continue
        folder = root / _album_folder_name(title, album.get("playlist_id", ""),
                                           used_folders)
        album_folders[album_index] = folder
        for track_index, track in enumerate(entries, 1):
            url = (track.get("url")
                   or (f"https://www.youtube.com/watch?v={track['video_id']}"
                       if track.get("video_id") else ""))
            if not url:
                continue
            jobs.append({
                "album_index": album_index,
                "album_title": title,
                "folder": folder,
                "track_index": track_index,
                "title": (track.get("title") or track.get("video_id") or "track"),
                "url": url,
                "duration": track.get("duration") or 0,
            })

    total = len(jobs)
    if total == 0:
        cancelled = state.should_stop()
        if cancelled:
            status = "cancelled"
            detail = "Stopped before any album was enumerated."
        else:
            # An approved plan that yields nothing is a failure, not a
            # successful no-op: the operator asked for files. Say which way
            # it failed so a 429 / private playlist is diagnosable from the
            # job log instead of looking like a completed download.
            status = "failed"
            if not albums:
                detail = "The plan contains no albums."
            elif enumeration_failures == len(albums):
                detail = (f"None of the {len(albums)} albums could be "
                          "inspected (network error, rate limit or a private "
                          "playlist).")
            elif empty_albums:
                detail = ("The plan's albums returned no downloadable "
                          "tracks.")
            else:
                detail = "No tracks were available to download."
            state.error = detail
        result = {
            "plan_id": plan.get("plan_id", ""),
            "composer": composer,
            "download_dir": str(root),
            "albums": len(albums),
            "albums_enumerated": len(album_folders),
            "tracks_total": 0,
            "downloaded": 0,
            "skipped_existing": 0,
            "failed": 0,
            "cancelled": cancelled,
            "safe_download": bool(safe_download),
        }
        state.result = result
        state.update(status=status, progress=100,
                     stage="stopped" if cancelled else "failed",
                     detail=detail)
        state.log(("⏹ Stopped before any track was found." if cancelled
                   else f"❌ Collection failed: {detail}"))
        return result

    # ---- Phase 2: download track by track --------------------------------
    downloader = downloader_factory(root)
    checkpoint_at = {max(1, round(total * pct / 100)): pct
                     for pct in SAFE_CHECKPOINTS}
    checkpoint_at.pop(total, None)  # no pause at "done"
    passed_checkpoints: set = set()

    downloaded = skipped = failed = 0
    cancelled = False
    state.update(stage="downloading", progress=0,
                 detail=f"0/{total} tracks")
    for completed, job in enumerate(jobs, 1):
        if state.should_stop():
            cancelled = True
            break
        title = job["title"]
        folder: Path = job["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        save_name = f"{job['track_index']:02d}. {title[:120]}"

        # Only a finished file in the requested container counts as present.
        # A `.part` or an unconverted `.webm` left by a failed ffmpeg step
        # must not make the next run skip the track.
        wanted_suffix = f".{fmt.lower()}"
        existing = [path for path in folder.glob(f"{job['track_index']:02d}.*")
                    if path.is_file()
                    and path.suffix.lower() == wanted_suffix
                    and path.stat().st_size > 0]
        if existing:
            skipped += 1
            relative = existing[0].relative_to(root)
            state.log(f"[{completed}/{total}] already present: {relative}")
        else:
            state.log(f"[{completed}/{total}] {job['album_title']} — {title}")
            try:
                path = downloader.download_video(
                    job["url"], custom_folder=str(folder), fmt=fmt,
                    save_name=save_name)
            except Exception as exc:  # one bad track never aborts the album
                failed += 1
                state.log(f"⚠️ Failed: {title} — {exc}")
            else:
                if path:
                    downloaded += 1
                else:
                    failed += 1
                    reason = (getattr(downloader, "last_error", "")
                              or "unavailable, private, or conversion failed")
                    state.log(f"⚠️ Failed: {title} — {reason}")

        percent = completed * 100.0 / total
        state.update(progress=percent,
                     detail=f"{completed}/{total} tracks · {job['album_title']}")

        if (safe_download and completed in checkpoint_at
                and completed not in passed_checkpoints):
            passed_checkpoints.add(completed)
            if not state.wait_at_checkpoint(
                    checkpoint_at[completed],
                    f"{completed}/{total} tracks done — continue?"):
                cancelled = True
                break

    if state.should_stop():
        cancelled = True

    result = {
        "plan_id": plan.get("plan_id", ""),
        "composer": composer,
        "download_dir": str(root),
        "albums": len(albums),
        "albums_enumerated": len(album_folders),
        "tracks_total": total,
        "downloaded": downloaded,
        "skipped_existing": skipped,
        "failed": failed,
        "cancelled": cancelled,
        "safe_download": bool(safe_download),
    }
    state.result = result
    if cancelled:
        state.update(status="cancelled", stage="stopped",
                     detail=f"Stopped after {downloaded + skipped} of {total} tracks.")
        state.log(f"⏹ Collection stopped: {downloaded} downloaded, "
                  f"{skipped} already present, {failed} failed "
                  f"(of {total} planned tracks).")
    elif failed and downloaded == 0 and skipped == 0:
        # Every track failed (missing ffmpeg/yt-dlp, all videos private,
        # network down). A 0-file run must never report success.
        detail = f"All {failed} tracks failed to download."
        state.error = detail
        state.update(status="failed", stage="failed", detail=detail)
        state.log(f"❌ Collection failed: {detail} See the warnings above.")
    else:
        state.update(status="completed", stage="done",
                     detail=f"{downloaded} downloaded · {skipped} present · "
                            f"{failed} failed")
        state.log(f"✅ Collection complete: {downloaded} downloaded, "
                  f"{skipped} already present, {failed} failed "
                  f"({human_duration(sum(job['duration'] for job in jobs))} planned).")
    return result


def run_plan_job(state: Any, *, project_dir: Path | str, plan_id: str,
                 fmt: str = "mp3", safe_download: bool = False) -> Dict[str, Any]:
    """Load a stored plan and download it (the shape the job manager calls)."""
    plan = load_plan(project_dir, plan_id)
    return run_collection_download(state, project_dir=project_dir, plan=plan,
                                   fmt=fmt, safe_download=safe_download)
