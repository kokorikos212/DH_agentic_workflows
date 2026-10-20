"""Ingestion endpoints: stream harvest, multipart upload, channel ingest.

All business logic lives in core/ingestion/service.py; this router keeps
the HTTP contract only. Blocking work runs in FastAPI's threadpool (sync
endpoints) or is explicitly offloaded with run_in_threadpool, and long
pipelines run as managed background jobs (GET /api/jobs/{id} to poll).
"""

import logging
from typing import Any, Dict

from fastapi import APIRouter, Body, File, Form, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from ..core.discourse_graph import health_fields, ttl_to_graph_json
from ..core.ingestion.service import (
    parse_channel_limit,
    persist_transcript,
    run_channel_sync,
    run_ocr,
    run_stream_pipeline,
    submit_channel_job,
    transcribe_local_audio,
    transcribe_sandbox_audio,
)
from ..core.ingestion.jobs import JOB_MANAGER

logger = logging.getLogger("talos.routers.ingest")

router = APIRouter()


@router.post("/api/ingest")
def api_ingest(payload: Dict[str, Any] = Body(...)):
    mode = payload.get("mode", "audio")
    user_id = payload.get("user_id", "researcher_alpha")
    project_id = payload.get("project_id", "assembly_deliberation")
    if mode == "stream":
        # Harvest (URL or bare YT ID) → SQL registration, then either the
        # full pipeline (Whisper ASR → transcript persisted with provenance
        # → knowledge graph synthesis, Invariants I–V) or, with
        # `transcribe: false`, a download the Audio Speech panel will
        # transcribe on its own click. Stage timings come back in `stages`
        # so the UI can show where the time went.
        return run_stream_pipeline(
            payload.get("url", ""), payload.get("format", "mp3"),
            payload.get("language", "Auto-Detect"), user_id, project_id,
            transcribe=payload.get("transcribe", True))
    if mode == "transcribe":
        # The Audio Speech panel's click for a file the harvest already put
        # in the sandbox: ASR + persist, no synthesis. Filling the corpus
        # buffer from `text` is the caller's next stage, not this endpoint's.
        return transcribe_sandbox_audio(
            payload.get("rel_path", ""), payload.get("language", "Auto-Detect"),
            user_id, project_id)
    if mode == "audio":
        return transcribe_local_audio(payload.get("file_path", ""),
                                      payload.get("language", "Auto-Detect"))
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
    ocr_mode: str = Form("Original"),
    user_id: str = Form("researcher_alpha"),
    project_id: str = Form("assembly_deliberation"),
):
    from src.config import resolve_project_dir  # Digital_Humanities

    proj = resolve_project_dir(user_id, project_id)
    target = proj / "input" / (file.filename or "upload.bin")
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
    res = await run_in_threadpool(transcribe_local_audio, str(target), language)
    if res.get("ok"):
        rel_path = persist_transcript(user_id, project_id, target.stem,
                                      res.get("text", ""))
        if rel_path:
            res["rel_path"] = rel_path
            logger.info("[ingest:upload] transcript persisted to %s (user=%s project=%s)",
                        rel_path, user_id, project_id)
    return res


@router.post("/api/ingest/channel")
def api_ingest_channel(payload: Dict[str, Any] = Body(...)):
    """Register a whole YouTube channel in the SQL DB (channel + every video
    row, yt-media-pipeline persistence schema) and optionally run the full
    ingestion pipeline for up to `limit` videos (arbitrary scale — no clamp).

    With ``background=True`` the registration + processing run in a managed
    worker thread: the response returns a job id immediately and the UI polls
    ``GET /api/jobs/{job_id}`` for progress. Background jobs always reach
    100% progress and emit a terminal log line, success or failure.
    """
    channel = payload.get("channel", "").strip()
    user_id = payload.get("user_id", "")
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
def api_job_status(job_id: str):
    """Poll a background job: progress, stage, logs, terminal status."""
    state = JOB_MANAGER.get(job_id)
    if state is None:
        return {"ok": False, "error": f"Unknown job {job_id}."}
    return {"ok": True, "job": state.snapshot()}


@router.get("/api/jobs")
def api_jobs_list(user_id: str = Query(""), project_id: str = Query(""),
                  active_only: bool = Query(False)):
    """List background jobs (optionally filtered to user/project/active)."""
    return {"ok": True,
            "jobs": JOB_MANAGER.list_jobs(user_id=user_id,
                                          project_id=project_id,
                                          active_only=active_only)}
