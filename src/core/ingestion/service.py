"""Ingestion pipeline services shared by the REST routers and the terminal.

Multimodal harvest (yt-dlp AudioDownloader), Whisper ASR, document OCR,
sandbox file listing, the full single-video stream pipeline, and whole-
channel registration/processing — all wrapping the two vendored engines under
``engines/``. Long pipelines accept an optional ``job`` (JobState) and
broadcast deterministic progress into it.
"""

import logging
import re
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import pandas as pd

from ..audio.preprocessing import preprocess_audio
from ..discourse_graph import build_discourse_graph, ttl_to_graph_json
from .jobs import JOB_MANAGER, JobState
from .persistence import register_yt_download

logger = logging.getLogger("talos.core.ingestion.service")

LANG_MAP = {"Greek": "el", "English": "en", "Czech": "cs", "Auto-Detect": None}
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def normalize_yt_input(link: str) -> str:
    """Accept a bare YouTube video ID and expand it to a watch URL, stripping
    playlist/index query parameters so single-video flows never touch a mix."""
    link = link.strip()
    if _YT_ID_RE.match(link):
        return f"https://www.youtube.com/watch?v={link}"
    if "watch?v=" in link:
        vid = link.split("watch?v=")[1].split("&")[0]
        if _YT_ID_RE.match(vid):
            return f"https://www.youtube.com/watch?v={vid}"
    return link


def _is_playlist_only_url(url: str) -> bool:
    """True for a YouTube URL that names a playlist and no video.

    This is yt-dlp's own rule, read off the URL instead of asked of the
    network: ``extractor/common.py::_yes_playlist`` ignores ``noplaylist``
    exactly when the URL carries a ``list`` parameter *and no video id*, so
    such a URL always expands to the whole playlist and cannot yield a single
    file. Deciding it here costs no extraction — and, unlike the yt-dlp probe,
    it cannot fail: ``identify_link_type`` extracts the playlist for real with
    no ``ignoreerrors``, so one unavailable entry raises, the probe answers
    "unknown", and the album silently went back down the single-video path
    while the download itself (which does set ``ignoreerrors``) saved the rest.
    """
    parts = urlparse(url)
    host = parts.netloc.rsplit("@", 1)[-1].split(":")[0].lower()
    if host != "youtube.com" and not host.endswith(".youtube.com"):
        return False
    query = parse_qs(parts.query)
    return bool(query.get("list")) and not query.get("v")


def _classify_link(downloader: Any, url: str) -> str:
    """'Playlist', 'Video' or 'unknown' for a harvest initiator.

    A URL that answers the question on its own is not probed. Otherwise: one
    yt-dlp extraction, and a failure to classify is not a failure to download,
    so it answers 'unknown' and the caller attempts the single-video path
    exactly as it did before classification existed.
    """
    if _is_playlist_only_url(url):
        return "Playlist"
    try:
        return downloader.identify_link_type(url)
    except Exception as exc:  # noqa: BLE001 — classification is best-effort
        logger.warning("[ingest:stream] link classification failed for %s: %s",
                       url, exc)
        return "unknown"


def ingest_stream(url: str, fmt: str, user_id: str, project_id: str) -> Dict[str, Any]:
    """Harvest a video/audio stream via yt-media-pipeline AudioDownloader.

    A playlist initiator is routed to ``download_playlist``, which saves every
    entry under a folder named after the playlist and returns one path per
    file; a video (or an initiator that could not be classified) goes through
    ``download_video`` as before. The result carries ``kind: "playlist"`` with
    ``files``/``directory``/``playlist_title`` for the former.
    """
    from core.audio import AudioDownloader  # yt-media-pipeline
    from src.config import resolve_project_dir  # Digital_Humanities

    if not url.strip():
        return {"ok": False, "error": "Empty stream URL."}
    out_dir = resolve_project_dir(user_id, project_id) / "input" / "audio"
    logger.info("[ingest:stream] downloading '%s' as %s → %s (user=%s, project=%s)",
                url, fmt, out_dir, user_id, project_id)
    try:
        # on_event forwards every downloader status line to the server log
        # ("⬇ Downloading: <title>", "✅ Media saved to …") for live debugging.
        dl = AudioDownloader(output_directory=str(out_dir),
                             on_event=lambda msg: logger.info("[yt] %s", msg))
        _t0 = time.monotonic()
        # The initiator decides the entry point. Handing a playlist URL to
        # download_video() downloads every entry anyway — yt-dlp ignores
        # `noplaylist` when the URL names no video — and then answers with a
        # *playlist* dict, for which the single-file path check fails: the run
        # reported "downloader returned no path" after saving all of it.
        kind = _classify_link(dl, url)
        if kind == "Playlist":
            files = dl.download_playlist(url, fmt=fmt)
            directory = str(Path(files[0]).parent) if files else ""
            logger.info("[ingest:stream] playlist download finished in %.1fs → "
                        "%d file(s) in %s", time.monotonic() - _t0, len(files),
                        directory or "(nothing)")
            if not files:
                return {"ok": False,
                        "error": "Playlist download produced no files "
                                 "(unavailable, private or empty?)."}
            return {"ok": True, "kind": "playlist", "files": files,
                    "file_path": files[0], "directory": directory,
                    "playlist_title": Path(directory).name,
                    "detail": f"{len(files)} files → {directory}",
                    "message": f"Downloaded playlist '{Path(directory).name}'"}
        path = dl.download_video(url, fmt=fmt)
        logger.info("[ingest:stream] download+conversion finished in %.1fs → %s",
                    time.monotonic() - _t0, path)
        if not path:
            logger.warning("[ingest:stream] downloader returned no path (unavailable/private?)")
            return {"ok": False, "error": "Downloader returned no path (video unavailable?)."}
        # The Audio Speech panel stages this file by sandbox-relative path and
        # plays it back through /api/files/media. A handle the media route
        # would refuse is worse than none, so a downloader that wrote outside
        # the project reports None instead of an absolute host path.
        resolved = Path(path).resolve()
        try:
            audio_rel_path: Optional[str] = str(
                resolved.relative_to(resolve_project_dir(user_id, project_id).resolve()))
        except ValueError:
            audio_rel_path = None
        try:
            audio_size: Optional[int] = resolved.stat().st_size
        except OSError:
            audio_size = None
        # Reuse the info dict already extracted during the download so the
        # SQL-registration step doesn't hit YouTube a second time.
        return {"ok": True, "file_path": str(path),
                "audio_rel_path": audio_rel_path,
                # All three describe one addressable file: when the path is
                # not inside the sandbox, none of them is advertised.
                "audio_name": resolved.name if audio_rel_path else None,
                "audio_size": audio_size if audio_rel_path else None,
                "info": getattr(dl, "last_info", None) or {},
                "message": f"Harvested {url}"}
    except Exception as exc:
        return {"ok": False, "error": f"Stream harvest failed: {exc}"}


def transcribe_local_audio(file_path: str, language: str) -> Dict[str, Any]:
    """Whisper ASR via yt-media-pipeline/core/audio/transcriber.py.

    Audio is pre-processed first (``talos_src.core.audio.preprocessing``):
    decoded to 16 kHz mono, high-pass filtered, level-normalized and stripped
    of pauses longer than 0.5 s. If any of that fails — ffmpeg missing,
    undecodable file, no speech found — the original file is transcribed
    instead, so pre-processing never turns a working transcription into a
    failed one.
    """
    from core.audio import transcribe_audio  # yt-media-pipeline

    if not file_path:
        return {"ok": False, "error": "No audio file provided."}
    lang = LANG_MAP.get(language, "el")
    try:
        logger.info("[ingest:asr] transcribing %s (language=%s → %s, model=base)",
                    file_path, language, lang)
        _t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="talos-asr-") as work_dir:
            prepared = preprocess_audio(file_path, work_dir)
            if prepared.get("ok"):
                asr_path = prepared["path"]
                stats = prepared["stats"]
                logger.info("[ingest:asr] pre-processed audio: %.2fs → %.2fs "
                            "(removed %.2fs, gain %+.1f dB)",
                            stats.get("input_seconds", 0.0),
                            stats.get("output_seconds", 0.0),
                            stats.get("removed_seconds", 0.0),
                            stats.get("gain_db", 0.0))
            else:
                asr_path = file_path
                logger.warning("[ingest:asr] pre-processing skipped (%s) — "
                               "transcribing the original file",
                               prepared.get("error", "unknown error"))
            text = transcribe_audio(asr_path, model_name="base", language=lang)
        logger.info("[ingest:asr] finished in %.1fs → %d chars",
                    time.monotonic() - _t0, len(text))
        return {"ok": True, "text": text,
                "engine": "whisper (yt-media-pipeline/core/audio/transcriber.py)"}
    except ImportError as exc:
        return {"ok": False, "error": f"Whisper not installed ({exc}). Install openai-whisper to enable ASR."}
    except Exception as exc:
        return {"ok": False, "error": f"ASR failed: {exc}"}


def transcribe_sandbox_audio(rel_path: str, language: str, user_id: str,
                             project_id: str) -> Dict[str, Any]:
    """Whisper ASR for a file already inside the project sandbox.

    This is the Audio Speech panel's entry point for a harvested download:
    the bytes never leave the server, so the panel transcribes by the
    sandbox-relative path the harvest gave it. The resolver is the same
    traversal guard as ``read_sandbox_file`` and the media route, and only
    audio extensions are accepted.

    Returns ``{"ok": True, "text", "rel_path", "audio_rel_path", "engine"}``
    (``rel_path`` is the persisted transcript) or ``{"ok": False, "error"}``.
    """
    resolved = resolve_sandbox_file(user_id, project_id, rel_path)
    if not resolved["ok"]:
        return resolved
    if audio_media_type(resolved["rel_path"]) is None:
        return {"ok": False,
                "error": f"Not an audio file: {resolved['rel_path']}"}
    logger.info("[ingest:asr] transcribing sandboxed %s (language=%s)",
                resolved["rel_path"], language)
    asr = transcribe_local_audio(str(resolved["path"]), language)
    if not asr.get("ok"):
        return asr
    text = asr.get("text", "")
    doc_rel_path = persist_transcript(user_id, project_id,
                                      resolved["path"].stem, text)
    return {"ok": True, "text": text, "rel_path": doc_rel_path,
            "audio_rel_path": resolved["rel_path"],
            "engine": asr.get("engine")}


def run_ocr(image_path: str, ocr_mode: str, user_id: str) -> Dict[str, Any]:
    """Document OCR via Digital_Humanities/src/tools/transcription.py (HF VLM).

    Returns ``{"ok": True, "text": str}`` or ``{"ok": False, "error": str}``.

    The engine signals a failed OCR by *returning* a human-readable notice
    string, which a caller cannot tell apart from a real transcript — that is
    how an error notice once reached the Studio as a 117-character
    "transcript". It is therefore driven with ``raise_on_failure`` here and the
    failure is re-shaped into the result contract above.
    """
    if not image_path:
        return {"ok": False, "error": "Please upload a scan or PDF first."}

    from src.auth_keys import resolve_api_key  # Digital_Humanities
    from src.tools.transcription import OcrError, transcribe_document_image

    # The key name has to match what the Settings panel persists:
    # src/routers/auth.py maps the UI's "hf" to "HF_TOKEN" before writing
    # settings.json, so a lookup for "hf" here would always come back empty.
    api_key = resolve_api_key(user_id, "HF_TOKEN")
    try:
        text = transcribe_document_image(
            image_path, target_language=ocr_mode, user_id=user_id,
            api_key=api_key or None, raise_on_failure=True)
    except OcrError as exc:
        logger.warning("[ingest:ocr] %s (reason=%s, user=%s)",
                       exc, getattr(exc, "reason", "unknown"), user_id)
        return {"ok": False, "error": f"OCR failed: {exc}"}
    except Exception as exc:  # noqa: BLE001 — surfaced as a failed result
        logger.warning("[ingest:ocr] unexpected failure: %s", exc)
        return {"ok": False, "error": f"OCR failed: {exc}"}

    # A blank completion is a failure, not an empty transcript: the alternative
    # is staging a document in the sandbox that contains nothing.
    if not text.strip():
        return {"ok": False, "error": "OCR returned no text for this file."}
    return {"ok": True, "text": text}


def safe_list_dir(user_id: str, project_id: str,
                  rel_path: str = "") -> pd.DataFrame:
    """Sandbox file listing as a DataFrame (never raises).

    ``rel_path`` selects a subdirectory of the project sandbox (the default
    lists its root). The listing is not recursive, so callers that want the
    transcripts must ask for ``documents`` explicitly.
    """
    from src.tools.file_manager import list_project_directory

    try:
        return list_project_directory(user_id, project_id, rel_path)
    except Exception:
        return pd.DataFrame(columns=["Name", "Type", "Size", "Relative Path"])


# Upper bound on a served sandbox document. Transcripts run to a few hundred
# KB; the cap only exists so a stray binary can't be pulled into memory and
# shipped to the browser whole.
_MAX_DOC_BYTES = 5 * 1024 * 1024


_AUDIO_MEDIA_TYPES = {
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".oga": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".webm": "audio/webm",
}


def audio_media_type(rel_path: str) -> Optional[str]:
    """The media type for a sandbox audio path, or ``None`` for anything else.

    The media route feeds the Audio Speech preview player, so only the
    extensions the downloader and the upload picker produce are admitted;
    transcripts and scans share the same sandbox and must not be reachable
    through it.
    """
    return _AUDIO_MEDIA_TYPES.get(Path(rel_path).suffix.lower())


def resolve_sandbox_file(user_id: str, project_id: str, rel_path: str,
                         *, max_bytes: Optional[int] = None) -> Dict[str, Any]:
    """Resolve a regular file inside the project sandbox.

    ``rel_path`` is resolved against the project root and the result must stay
    inside it: ``..`` segments, absolute paths and symlinks pointing out of the
    sandbox are all rejected, so a crafted path can never reach the host
    filesystem. Only regular files are resolved — directories and, when
    ``max_bytes`` is given, oversized files are refused.

    Returns ``{"ok": True, "path": Path, "rel_path": str, "size": int}`` or
    ``{"ok": False, "error": str}``.
    """
    from src.config import resolve_project_dir  # Digital_Humanities

    if not user_id or not project_id:
        return {"ok": False, "error": "user_id and project_id are required."}
    rel_path = (rel_path or "").strip()
    if not rel_path:
        return {"ok": False, "error": "rel_path is required."}

    root = resolve_project_dir(user_id, project_id).resolve()
    # An anchored path would make `root / candidate` discard `root` entirely,
    # so it is refused before anything touches the filesystem.
    candidate = Path(rel_path)
    if candidate.is_absolute():
        return {"ok": False, "error": "rel_path must be relative to the project sandbox."}
    try:
        # resolve() collapses ".." and symlinks so the containment check below
        # sees the real destination.
        target = (root / candidate).resolve()
    except (OSError, ValueError) as exc:
        # pathlib raises rather than reporting a missing file for an embedded
        # NUL byte or an over-long name; that must not escape as a 500.
        return {"ok": False, "error": f"Invalid path ({exc})."}
    if not target.is_relative_to(root):
        logger.warning("[sandbox] rejected out-of-sandbox read: %r (user=%s project=%s)",
                       rel_path, user_id, project_id)
        return {"ok": False, "error": "Path escapes the project sandbox."}
    # Every filesystem call below can raise rather than merely report absence
    # (over-long names, permission errors), so they share one guard.
    try:
        if target.is_dir():
            return {"ok": False, "error": "rel_path points to a directory, not a file."}
        if not target.is_file():
            return {"ok": False, "error": f"No such file in the sandbox: {rel_path}"}
        size = target.stat().st_size
        if max_bytes is not None and size > max_bytes:
            return {"ok": False,
                    "error": f"File too large to serve ({size:,} B)."}
    except OSError as exc:
        return {"ok": False, "error": f"Could not read {rel_path}: {exc}"}
    return {"ok": True, "path": target,
            "rel_path": str(target.relative_to(root)), "size": size}


def read_sandbox_file(user_id: str, project_id: str,
                      rel_path: str) -> Dict[str, Any]:
    """Read a text file from inside the project sandbox.

    ``rel_path`` is resolved against the project root and the result must stay
    inside it: ``..`` segments, absolute paths and symlinks pointing out of the
    sandbox are all rejected, so a crafted path can never reach the host
    filesystem. Only regular files are served — directories and oversized
    files are refused rather than streamed.

    Returns ``{"ok": True, "content": str, "rel_path": str}`` or
    ``{"ok": False, "error": str}``.
    """
    resolved = resolve_sandbox_file(user_id, project_id, rel_path,
                                    max_bytes=_MAX_DOC_BYTES)
    if not resolved["ok"]:
        return resolved
    try:
        content = resolved["path"].read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {"ok": False, "error": f"Could not read {rel_path}: {exc}"}
    return {"ok": True, "content": content,
            "rel_path": resolved["rel_path"]}


def persist_transcript(user_id: str, project_id: str, filename: str,
                       text: str) -> Optional[str]:
    """Persist a transcript into the project sandbox, returning its rel path.

    Returns ``None`` when nothing was written — empty transcript, or a
    user/project the engine rejected — so callers advertise a document handle
    only when the file actually exists. This is the single place the naming
    convention lives: the engine's ``save_transcribed_document`` writes
    ``<stem>_transcript.md``, which is what makes the handle derivable here
    without changing that helper.
    """
    if not user_id or not project_id or not text.strip():
        return None
    from src.ingestion import save_transcribed_document  # Digital_Humanities

    save_transcribed_document(user_id, project_id, filename, text)
    return f"documents/{Path(filename).stem}_transcript.md"


# ── Full stream pipeline (single video) ──────────────────────────────────────


def run_stream_pipeline(url: str, fmt: str, language: str, user_id: str,
                        project_id: str,
                        job: Optional[JobState] = None,
                        *, transcribe: bool = True) -> Dict[str, Any]:
    """Harvest (URL or bare YT ID) → SQL registration → Whisper ASR →
    transcript persisted with provenance → knowledge graph synthesis
    (Invariants I–V).

    ``transcribe=False`` stops after the download and SQL registration and
    returns the audio handle instead; this is the Video/Stream Feed's
    download-only mode, which leaves the ASR click to the Audio Speech panel
    (``transcribe_sandbox_audio``). The default stays the full pipeline for
    callers that ask for it, such as the terminal's ingest command.

    Every stage is timed and returned in `stages`; when `job` is given
    (background mode), progress is broadcast 0→100 deterministically and
    per-stage lines land in the job log.
    """
    stages: List[Dict[str, Any]] = []
    _req_t0 = time.monotonic()

    def _stage(name: str, ok: bool, detail: str = "") -> None:
        stages.append({"stage": name, "ok": ok,
                       "seconds": round(time.monotonic() - _req_t0, 1),
                       "detail": detail})

    def _tick(pct: float, stage: str, what: str) -> None:
        if job is not None:
            job.update(status="running", progress=round(pct, 1),
                       stage=stage, detail=what)
            job.log(f"[ingest] {what}")

    link = normalize_yt_input(url)
    logger.info("[ingest] request mode=stream url=%s fmt=%s language=%s user=%s project=%s",
                link or url, fmt, language, user_id, project_id)
    if job is not None:
        job.log(f"[ingest] stream pipeline: {link or url} (fmt={fmt}, "
                f"language={language})")
    if not link.strip():
        return {"ok": False, "error": "Empty URL or video ID."}
    _tick(2, "downloading", f"downloading {link}")
    res = ingest_stream(link, fmt, user_id, project_id)
    _stage("download", res.get("ok", False),
           res.get("error") or res.get("detail") or res.get("file_path", ""))
    if not res.get("ok"):
        return {**res, "stages": stages}
    if res.get("kind") == "playlist":
        # A playlist initiator is a download-only harvest: every entry is saved
        # under a folder named after the playlist, and there is no single
        # stream to transcribe. SQL registration and the ASR → graph stages
        # would each have to pick one arbitrary track, so they are skipped and
        # the file list is returned instead.
        files = res.get("files") or []
        logger.info("[ingest] playlist harvest complete in %.1fs — %d file(s) "
                    "in %s", time.monotonic() - _req_t0, len(files),
                    res.get("directory"))
        _tick(100, "completed",
              f"playlist download complete ({len(files)} files)")
        return {"ok": True, "kind": "playlist", "files": files,
                "directory": res.get("directory"),
                "playlist_title": res.get("playlist_title"),
                "message": res.get("message"), "stages": stages}
    file_path = res["file_path"]
    _tick(40, "sql_registration", "SQL registration")

    # SQL registration (yt-media-pipeline political schema). The info dict
    # normally comes from the download itself (last_info); only re-extract
    # from YouTube when it wasn't returned.
    info: Dict[str, Any] = {}
    try:
        info = res.get("info") or {}
        if not info:
            logger.info("[ingest] no info dict from downloader — re-extracting metadata")
            import yt_dlp
            from core.utils import find_node_runtime
            _opts: Dict[str, Any] = {"quiet": True, "skip_download": True}
            _node = find_node_runtime()
            if _node:
                _opts["js_runtimes"] = {"node": {"path": _node}}
            with yt_dlp.YoutubeDL(_opts) as ydl:
                info = ydl.extract_info(link, download=False) or {}
    except Exception as exc:
        logger.warning("[ingest] metadata re-extraction failed: %s", exc)
        info = {}
    db_ok = register_yt_download(link, info, user_id, project_id)
    _stage("sql_registration", bool(db_ok),
           f"video {info.get('id') or '?'}" if db_ok else "registration failed")

    if not transcribe:
        # The Audio Speech panel owns the transcription click, so a
        # download-only harvest stops here: the file is on disk, the video is
        # registered, and the panel gets its address. ASR and synthesis run
        # only when the user asks for them there.
        _tick(100, "downloaded", "audio ready for the Audio Speech panel")
        logger.info("[ingest] download-only harvest complete in %.1fs — %s "
                    "(ASR deferred to the Audio Speech panel)",
                    time.monotonic() - _req_t0, res.get("audio_rel_path"))
        return {"ok": True, "kind": "download",
                "file_path": file_path,
                "audio_rel_path": res.get("audio_rel_path"),
                "audio_name": res.get("audio_name"),
                "audio_size": res.get("audio_size"),
                "video_id": info.get("id"), "db_registered": db_ok,
                "message": res.get("message"), "stages": stages}

    _tick(50, "asr", "Whisper ASR")
    asr = transcribe_local_audio(file_path, language)
    _stage("asr", asr.get("ok", False),
           f"{len(asr.get('text', ''))} chars" if asr.get("ok") else asr.get("error", ""))
    if not asr.get("ok"):
        return {**res, "asr_error": asr.get("error"), "db_registered": db_ok,
                "video_id": info.get("id"), "stages": stages}
    transcript = asr["text"]
    doc_rel_path = persist_transcript(user_id, project_id,
                                      Path(file_path).stem, transcript)
    logger.info("[ingest] transcript persisted to sandbox: %s",
                doc_rel_path or "(nothing written — empty transcript)")
    if job is not None:
        job.log(f"[ingest] transcript persisted to "
                f"{doc_rel_path or 'documents/ (nothing — empty transcript)'} "
                f"({len(transcript)} chars)")

    _tick(80, "synthesis", "graph synthesis")
    ttl, _html_doc, note = build_discourse_graph(transcript[:6000], user_id, project_id)
    _stage("synthesis", bool(ttl), note or "")
    try:
        graph_json = ttl_to_graph_json(ttl)
    except Exception:
        graph_json = {"nodes": [], "edges": []}
    _stage("canvas_json", bool(graph_json.get("nodes")),
           f"{len(graph_json.get('nodes', []))} nodes, "
           f"{len(graph_json.get('edges', []))} edges")
    _tick(100, "completed", "pipeline complete")
    logger.info("[ingest] pipeline complete in %.1fs — %s",
                time.monotonic() - _req_t0,
                " | ".join(f"{s['stage']}={s['seconds']}s" for s in stages))
    return {"ok": True, "file_path": file_path, "text": transcript,
            "transcript": transcript, "ttl": ttl,
            "nodes": graph_json["nodes"], "edges": graph_json["edges"],
            "note": note, "db_registered": db_ok,
            "video_id": info.get("id"), "engine": asr.get("engine"),
            # The downloaded audio, addressed the way the Audio Speech panel
            # stages it and the media route serves it. `rel_path` is the
            # transcript document, a different file.
            "audio_rel_path": res.get("audio_rel_path"),
            "audio_name": res.get("audio_name"),
            "audio_size": res.get("audio_size"),
            "rel_path": doc_rel_path, "stages": stages}


# ── Whole-channel pipeline (catalogue → SQL → optional processing) ────────────


def parse_channel_limit(raw: Any) -> Optional[int]:
    """User-selected processing bound: int ≥ 1, or None for 'all'.

    There is no hardcoded upper clamp — 100, 1000 and unbounded runs are all
    valid.
    """
    if raw is None or raw == "" or str(raw).strip().lower() == "all":
        return None
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return None


def _channel_link(channel: str) -> str:
    """Normalize a channel URL / @handle / UC id into a YouTube link."""
    if channel.startswith("@"):
        return f"https://www.youtube.com/{channel}"
    if channel.startswith("UC") and len(channel) == 24:
        return f"https://www.youtube.com/channel/{channel}"
    return channel


def extract_channel_catalogue(listing_link: str) -> Dict[str, Any]:
    """yt-dlp flat extraction of a channel's video catalogue.

    Returns ``{entries, channel_id, channel_title}`` or ``{"error": …}``.
    """
    try:
        import yt_dlp
        from core.utils import find_node_runtime
        _opts = {"quiet": True, "extract_flat": True, "skip_download": True}
        _node = find_node_runtime()
        if _node:
            _opts["js_runtimes"] = {"node": {"path": _node}}
        _t0 = time.monotonic()
        with yt_dlp.YoutubeDL(_opts) as ydl:
            info = ydl.extract_info(listing_link, download=False) or {}
        entries = [e for e in (info.get("entries") or []) if e]
        logger.info("[ingest:channel] catalogue extracted in %.1fs → %d entries from %s",
                    time.monotonic() - _t0, len(entries), listing_link)
        return {
            "entries": entries,
            "channel_id": info.get("channel_id") or info.get("uploader_id") or "",
            "channel_title": info.get("channel") or info.get("uploader")
                             or info.get("title") or listing_link,
        }
    except Exception as exc:
        logger.warning("[ingest:channel] extraction failed: %s", exc)
        return {"error": f"Channel extraction failed: {exc}"}


def register_channel_videos(user_id: str, project_id: str, channel_id: str,
                            channel_title: str,
                            entries: List[Dict[str, Any]]) -> tuple[int, List[Dict[str, Any]]]:
    """INSERT the channel row + every video row; returns (new_rows, videos)."""
    from core.persistence import Database  # yt-media-pipeline

    from .persistence import project_db_dir

    try:
        db_dir = project_db_dir(user_id, project_id)
        db = Database(str(db_dir / "youtube_channels.db"))
        if channel_id:
            existing = db.execute(
                "SELECT relational_channel_id FROM Channels WHERE channel_id = ?",
                (channel_id,))
            if not existing:
                db.execute(
                    "INSERT INTO Channels (channel_id, title, video_count) "
                    "VALUES (?, ?, ?)",
                    (channel_id, channel_title, len(entries)))
                db.conn.commit()
            rel_id = existing[0][0] if existing else db.execute(
                "SELECT relational_channel_id FROM Channels WHERE channel_id = ?",
                (channel_id,))[0][0]
        else:
            rel_id = None
        known_ids = {row[0] for row in db.execute(
            "SELECT video_youtube_id FROM Vids WHERE video_youtube_id IS NOT NULL")}
        registered = 0
        videos: List[Dict[str, Any]] = []
        for e in entries:
            vid = e.get("id")
            # Skip channel-tab pseudo-entries (their id equals the channel id)
            if not vid or vid in known_ids or vid == channel_id:
                continue
            upload_date = e.get("upload_date") or ""
            publish = (f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:]}"
                       if len(upload_date) == 8 else "")
            db.execute(
                "INSERT INTO Vids (title, video_length, viewCount, "
                "publish_date, video_youtube_id, video_youtube_link, "
                "related_channel_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (e.get("title") or vid, int(e.get("duration") or 0),
                 int(e.get("view_count") or 0), publish, vid,
                 f"https://www.youtube.com/watch?v={vid}", rel_id))
            videos.append({"id": vid, "title": e.get("title") or vid})
            registered += 1
        db.commit()
        db.close()
        logger.info("[ingest:channel] SQL registration: %d new rows for channel '%s'",
                    registered, channel_title)
        return registered, videos
    except Exception as exc:
        logger.warning("[ingest:channel] SQL registration failed: %s", exc)
        raise RuntimeError(f"SQL registration failed: {exc}") from exc


def process_channel_videos(videos: List[Dict[str, Any]], user_id: str,
                           project_id: str, limit: Optional[int],
                           job: Optional[JobState]) -> List[Dict[str, Any]]:
    """Run harvest → ASR → transcript persistence over up to `limit` videos.

    Generator-based iteration (islice over the video list) so unbounded
    runs stream one video at a time. Progress is broadcast into `job` when
    given; every video ends with a terminal log line and the job itself is
    guaranteed 100% by the JobManager invariant.
    """
    from itertools import islice

    total = len(videos) if limit is None else min(limit, len(videos))
    stream = islice(iter(videos), limit) if limit is not None else iter(videos)
    processed: List[Dict[str, Any]] = []

    def _tick(pct: float, stage: str, what: str) -> None:
        if job is not None:
            job.update(status="running", progress=round(pct, 1),
                       stage=stage, detail=what)
        logger.info("[ingest:channel] %d/%d [%s] %s",
                    min(i + 1, total), total, stage, what)

    for i, v in enumerate(stream):
        vid, title = v["id"], v["title"]
        logger.info("[ingest:channel] processing video %d/%d: '%s' (%s)",
                    i + 1, total, title, vid)
        try:
            _tick(i / total * 100, "downloading", f"downloading {vid}")
            res = ingest_stream(f"https://www.youtube.com/watch?v={vid}",
                                "mp3", user_id, project_id)
            if not res.get("ok"):
                if job is not None:
                    job.log(f"[{i + 1}/{total}] video {vid} download failed: "
                            f"{res.get('error')}")
                logger.warning("[ingest:channel] video %s download failed: %s",
                               vid, res.get("error"))
                continue
            _tick((i + 0.5) / total * 100, "transcribing", f"ASR {vid}")
            asr = transcribe_local_audio(res["file_path"], "Auto-Detect")
            if not asr.get("ok"):
                if job is not None:
                    job.log(f"[{i + 1}/{total}] video {vid} ASR failed: "
                            f"{asr.get('error')}")
                logger.warning("[ingest:channel] video %s ASR failed: %s",
                               vid, asr.get("error"))
                continue
            _tick((i + 0.8) / total * 100, "persisting", f"persisting {vid}")
            doc_rel_path = persist_transcript(user_id, project_id, vid,
                                              asr["text"])
            entry: Dict[str, Any] = {"id": vid, "title": title,
                                     "transcript_chars": len(asr["text"])}
            # The handle is only advertised when the document was actually
            # written, so the UI never offers synthesis on a missing file.
            if doc_rel_path:
                entry["rel_path"] = doc_rel_path
            processed.append(entry)
        except Exception as exc:
            if job is not None:
                job.log(f"[{i + 1}/{total}] video {vid} ERROR: {exc}")
            logger.warning("[ingest:channel] video %s raised: %s", vid, exc)
        finally:
            # Per-video invariant: advance progress and emit a terminal line
            # even when the video was skipped or crashed.
            _tick((i + 1) / total * 100, "processing", f"video {vid} finished")
            if job is not None:
                job.log(f"[ingest:channel] video {vid} finished ({i + 1}/{total})")
    return processed


def _log_channel_initiation(channel_title: str, channel_id: str, user_id: str,
                            project_id: str, entries: int,
                            limit: Optional[int], background: bool) -> None:
    logger.info("Initiating harvesting for mode [CHANNEL]: \"%s\" (%s) — "
                "user=%s project=%s entries=%d limit=%s background=%s",
                channel_title, channel_id or "no-id", user_id, project_id,
                entries, limit if limit is not None else "all", background)


def submit_channel_job(channel: str, user_id: str, project_id: str,
                       limit: Optional[int], process: bool = True) -> Dict[str, Any]:
    """Extract channel metadata FIRST, then run registration + processing as a
    managed background job. Returns the job handle (``job_id``) immediately.
    """
    link = _channel_link(channel)
    listing_link = link
    if "/videos" not in link and "/shorts" not in link and "/streams" not in link \
            and "/playlist" not in link:
        listing_link = link.rstrip("/") + "/videos"

    extracted = extract_channel_catalogue(listing_link)
    if "error" in extracted:
        return {"ok": False, "error": extracted["error"]}
    entries = extracted["entries"]
    channel_id = extracted["channel_id"]
    channel_title = extracted["channel_title"]
    _log_channel_initiation(channel_title, channel_id, user_id, project_id,
                            len(entries), limit, True)

    def _runner(job: JobState) -> None:
        job.update(status="running", progress=0.0, stage="registering",
                   detail=f'"{channel_title}" ({channel_id or "no-id"})')
        job.log(f"[ingest:channel] registering {len(entries)} catalogue "
                f"rows for \"{channel_title}\" ({channel_id})")
        registered, videos = register_channel_videos(
            user_id, project_id, channel_id, channel_title, entries)
        job.log(f"[ingest:channel] SQL registration: {registered} new rows")
        processed = process_channel_videos(videos, user_id, project_id,
                                           limit, job) if process else []
        job.update(status="completed", progress=100.0, stage="completed",
                   detail=f'"{channel_title}" ({channel_id})')
        job.result = {
            "channel_id": channel_id, "channel_title": channel_title,
            "videos_registered": registered, "videos": videos[:50],
            "processed_count": len(processed), "processed": processed[:50],
        }

    job_id = JOB_MANAGER.submit("channel_ingest", user_id, project_id, _runner)
    return {"ok": True, "job_id": job_id, "channel_id": channel_id,
            "channel_title": channel_title}


def run_channel_sync(channel: str, user_id: str, project_id: str,
                     limit: Optional[int], process: bool = True) -> Dict[str, Any]:
    """Synchronous channel pipeline (legacy contract — the SPA and terminal
    use the background job instead)."""
    link = _channel_link(channel)
    listing_link = link
    if "/videos" not in link and "/shorts" not in link and "/streams" not in link \
            and "/playlist" not in link:
        listing_link = link.rstrip("/") + "/videos"

    extracted = extract_channel_catalogue(listing_link)
    if "error" in extracted:
        return {"ok": False, "error": extracted["error"]}
    entries = extracted["entries"]
    channel_id = extracted["channel_id"]
    channel_title = extracted["channel_title"]
    _log_channel_initiation(channel_title, channel_id, user_id, project_id,
                            len(entries), limit, False)

    registered, videos = register_channel_videos(
        user_id, project_id, channel_id, channel_title, entries)
    processed: List[Dict[str, Any]] = []
    if process:
        processed = process_channel_videos(videos, user_id, project_id,
                                           limit, None)
    return {"ok": True, "channel_id": channel_id, "channel_title": channel_title,
            "videos_registered": registered, "videos": videos[:50],
            "processed": processed[:50]}
