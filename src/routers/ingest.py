"""Ingestion endpoints: stream harvest, multipart upload, channel ingest.

All business logic lives in core/ingestion/service.py; this router keeps
the HTTP contract only. Blocking work runs in FastAPI's threadpool (sync
endpoints) or is explicitly offloaded with run_in_threadpool, and long
pipelines run as managed background jobs (GET /api/jobs/{id} to poll).
"""

import logging
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException
from fastapi import Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from ..core.access import authorize_owner, current_user, host_only_user

from ..core.discourse_graph import health_fields, ttl_to_graph_json
from ..core.ingestion.service import (
    parse_channel_limit,
    persist_transcript,
    run_channel_sync,
    run_ocr,
    run_stream_pipeline,
    submit_channel_job,
    submit_stream_job,
    transcribe_local_audio,
)
from ..core.ingestion.jobs import JOB_MANAGER

logger = logging.getLogger("talos.routers.ingest")

router = APIRouter()


@router.post("/api/ingest")
def api_ingest(payload: Dict[str, Any] = Body(...),
               session_user: str = Depends(host_only_user)):
    mode = payload.get("mode", "audio")
    user_id = session_user
    project_id = payload.get("project_id", "assembly_deliberation")
    if mode == "stream":
        # Full ingestion pipeline: harvest (URL or bare YT ID) → SQL
        # registration → Whisper ASR → transcript persisted with provenance
        # → knowledge graph synthesis (Invariants I–V). Stage timings come
        # back in `stages` so the UI can show where the time went.
        #
        # With `background: true` the same pipeline runs as a managed job and
        # the response is its id: the Studio polls `GET /api/jobs/{id}` and
        # streams the downloader's live progress (queue size, current track,
        # completed count) into the telemetry dock.
        if bool(payload.get("background", False)):
            return submit_stream_job(
                payload.get("url", ""), payload.get("format", "mp3"),
                payload.get("language", "Auto-Detect"), user_id, project_id,
                download_only=bool(payload.get("download_only", False)))
        return run_stream_pipeline(
            payload.get("url", ""), payload.get("format", "mp3"),
            payload.get("language", "Auto-Detect"), user_id, project_id,
            # The Studio harvests download-only and hands the audio to the
            # transcription panel; API clients that want the full pipeline
            # (SQL → ASR → synthesis) simply omit the flag.
            download_only=bool(payload.get("download_only", False)))
    if mode == "audio":
        return transcribe_local_audio(payload.get("file_path", ""),
                                      payload.get("language", "Auto-Detect"),
                                      payload.get("model"))
    if mode == "ocr":
        # run_ocr already answers with the {"ok", "text"/"error"} contract.
        # Passing it straight through is what stops a failed OCR from being
        # re-labelled a success here.
        try:
            return run_ocr(payload.get("file_path", ""),
                           payload.get("ocr_mode", "Original"), user_id)
        except Exception as exc:
            return {"ok": False, "error": f"OCR failed: {exc}"}
    return {"ok": False, "error": f"Unknown ingest mode {mode!r}"}


@router.post("/api/ingest/upload")
async def api_ingest_upload(
    file: UploadFile = File(...),
    mode: str = Form("audio"),
    language: str = Form("Auto-Detect"),
    model: str = Form(""),
    ocr_mode: str = Form("Original"),
    user_id: str = Form("researcher_alpha"),
    project_id: str = Form("assembly_deliberation"),
    session_user: str = Depends(host_only_user),
):
    from ..core.ingestion.service import SandboxPathError, resolve_sandbox_path

    user_id = session_user
    # The uploaded filename is client-controlled: strip any directory parts
    # and run the destination through the shared sandbox containment guard.
    filename = Path(
        str(file.filename or "upload.bin").replace("\\", "/")).name
    if not filename or filename in (".", ".."):
        filename = "upload.bin"
    try:
        _root, target = resolve_sandbox_path(
            user_id, project_id, f"input/{filename}")
    except SandboxPathError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(await file.read())
    logger.info("[ingest:upload] mode=%s file=%s (%.1f KB) user=%s project=%s",
                mode, file.filename, target.stat().st_size / 1024,
                user_id, project_id)
    # Heavy branches run in the threadpool so a long OCR/parse/ASR job never
    # blocks the event loop (this endpoint stays async for the file upload).
    if mode == "scan":
        # run_ocr returns the result contract itself — see the note on the
        # "ocr" branch above.
        try:
            return await run_in_threadpool(run_ocr, str(target), ocr_mode, user_id)
        except Exception as exc:
            return {"ok": False, "error": f"OCR failed: {exc}"}
    if mode == "text":
        try:
            return {"ok": True, "text": target.read_text(encoding="utf-8", errors="replace")}
        except Exception as exc:
            return {"ok": False, "error": f"Could not read text file: {exc}"}
    if mode == "ttl":
        # Upload a Turtle graph for direct display in the visualization panel
        try:
            ttl_text = target.read_text(encoding="utf-8", errors="replace")
            graph_json = await run_in_threadpool(ttl_to_graph_json, ttl_text)
            return {"ok": True, "ttl": ttl_text,
                    "nodes": graph_json["nodes"], "edges": graph_json["edges"],
                    "health": health_fields(ttl_text)}
        except Exception as exc:
            return {"ok": False, "error": f"TTL parse failed: {exc}"}
    # Audio ASR (also the fallthrough for unrecognized modes). The transcript
    # is persisted into the sandbox documents/ dir here — local uploads used
    # to return text in the response body only, which left nothing on disk for
    # the Studio to stage. `rel_path` is the document handle the UI needs.
    res = await run_in_threadpool(transcribe_local_audio, str(target), language,
                                  model)
    if res.get("ok"):
        rel_path = persist_transcript(user_id, project_id, target.stem,
                                      res.get("text", ""))
        if rel_path:
            res["rel_path"] = rel_path
            logger.info("[ingest:upload] transcript persisted to %s (user=%s project=%s)",
                        rel_path, user_id, project_id)
    return res


@router.post("/api/ingest/channel")
def api_ingest_channel(payload: Dict[str, Any] = Body(...),
                       session_user: str = Depends(current_user)):
    """Register a whole YouTube channel in the SQL DB (channel + every video
    row, yt-media-pipeline persistence schema) and optionally run the full
    ingestion pipeline for up to `limit` videos (arbitrary scale — no clamp).

    With ``background=True`` the registration + processing run in a managed
    worker thread: the response returns a job id immediately and the UI polls
    ``GET /api/jobs/{job_id}`` for progress. Background jobs always reach
    100% progress and emit a terminal log line, success or failure.
    """
    channel = payload.get("channel", "").strip()
    user_id = session_user
    project_id = payload.get("project_id", "")
    process = bool(payload.get("process", False))
    background = bool(payload.get("background", False))
    limit = parse_channel_limit(payload.get("limit", payload.get("max_videos")))

    if not channel:
        return {"ok": False, "error": "Empty channel URL / ID / handle."}

    if background:
        return submit_channel_job(channel, user_id, project_id, limit,
                                  process=process)

    # Synchronous path (legacy contract — the SPA and terminal use jobs).
    return run_channel_sync(channel, user_id, project_id, limit,
                            process=process)


@router.get("/api/jobs/{job_id}")
def api_job_status(job_id: str, request: Request,
                   session_user: str = Depends(current_user)):
    """Poll a background job: progress, stage, logs, terminal status."""
    state = JOB_MANAGER.get(job_id)
    if state is None:
        return {"ok": False, "error": f"Unknown job {job_id}."}
    authorize_owner(request, state.user_id, session_user)
    return {"ok": True, "job": state.snapshot()}


@router.post("/api/jobs/{job_id}/control")
def api_job_control(job_id: str, request: Request,
                    payload: Dict[str, Any] = Body(...),
                    session_user: str = Depends(current_user)):
    """Stop a running job, or continue past a safe-download checkpoint.

    ``stop`` is cooperative: the worker finishes the track/video it is on and
    then stops, leaving already-written files in place. ``continue`` is only
    meaningful while the snapshot reports ``status == "paused"``.
    """
    state = JOB_MANAGER.get(job_id)
    if state is None:
        return {"ok": False, "error": f"Unknown job {job_id}."}
    authorize_owner(request, state.user_id, session_user)
    action = str(payload.get("action", "")).strip().lower()
    if action == "stop":
        changed = state.request_stop()
    elif action in ("continue", "resume"):
        changed = state.request_continue()
    else:
        return {"ok": False,
                "error": "action must be 'stop' or 'continue'."}
    logger.info("[jobs] control %s on %s → changed=%s", action, job_id, changed)
    return {"ok": True, "changed": changed, "job": state.snapshot()}


@router.get("/api/jobs")
def api_jobs_list(user_id: str = Query(""), project_id: str = Query(""),
                  active_only: bool = Query(False),
                  session_user: str = Depends(current_user)):
    """List background jobs (optionally filtered to user/project/active)."""
    return {"ok": True,
            "jobs": JOB_MANAGER.list_jobs(user_id=session_user,
                                          project_id=project_id,
                                          active_only=active_only)}
